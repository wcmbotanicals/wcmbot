# CLAUDE.md — WCMBot

Onboarding context for working in this repo. Also read `AGENTS.md` (dev workflow + tone
conventions) and `reimplementation_plan.md` (the approved ground-up rebuild plan).

## What this project is

`wcmbot` is a **Gradio app + computer-vision pipeline** that, given a **photo of a single
jigsaw-puzzle piece**, identifies **which grid cell `(row, col)` and rotation** that piece
occupies in a known puzzle **template** image. It is a *match-piece-to-template localizer*,
**not** an edge-to-edge puzzle assembler.

- Grid is **36 cols × 28 rows** (per-template in the registry).
- Two registered puzzles: `maze_puzzle` and `grass_puzzle` (see
  `media/templates/templates.json`). Pieces live under `media/pieces/<template_id>/`.
- Deployment targets: **HuggingFace Spaces (CPU)** must work; **local GPU** optional.

## ⚠️ Current status: mid-rebuild (Waves 0–5 done; Wave 6 post-mortem & polish next)

The legacy code decayed (`old/wcmbot/matcher.py` ≈ 5072 lines; `old/app.py` ≈ 1919 lines),
so we are doing a **ground-up rebuild** on branch `rebuild`. **Before writing rebuild
code, read `reimplementation_plan.md` end-to-end** — it is the source of truth for
architecture and decisions. Legacy code lives in `old/` (reference only, not run). The
matching core is rebuilt and gate-green: **turning-angle front-end × gray_ccoeff
representation × soft grid prior × contour separation** (axis B switched from crisp
binary in Wave 2.5 when the gate went aggregate-first; losers deleted). The search
is an unconditional coarse-pyramid + ROI refine (~0.6 s/piece, grids ~4–5 s).
Torch is the parity-checked GPU seam, measured NOT a speed path (Wave 2.5: 2.5 s/piece on
MPS vs 0.8 s OpenCV-CPU). Wave 3 shipped the typed-state Gradio app
(`wcmbot/app/` — single-piece = batch-of-one, streamed multipiece, outline-only
placement views, `gr.render` candidate controls, ad banners in `app/ads.py`),
the export CLI (`wcmbot/cli/export_grid.py`, stdlib pHYs DPI tagging) and the
packaging rewrite (deps = numpy/opencv-headless/gradio; rembg/gpu extras; CPU
Dockerfile; root `app.py` is the HF Spaces shim). Template rotation is 0/180
only — the registered grid never transposes. Wave 4 verified and tuned: a
Playwright browser smoke (which caught a live stale-frame race → a running solve
stream now locks the session controls), HF deployment guards + a CI `core-deps`
job, the print export (R/C label per cell, `--alpha` fade, calibrated lattice —
the app overlay too), the latest-stack upgrade (OpenCV 5 / numpy 2.5 / gradio
6.27; all overlay text via `viz.draw_text` on OpenCV 5's TrueType API) and a
harness-derived 6 MP working-resolution cap on input photos. User-review
follow-ups: cell-filling export labels, HEIC uploads (`pillow-heif`; the app
transcodes them to JPEG for the browser preview) and a multipiece speck floor
relative to the typical piece (the old frame-fraction floor detected zero
pieces on a 112-piece photo). Wave 5 was the grand review: fail-closed config/
gate, public-app resource bounds, live per-piece candidate review during a
stream, and a client drop shim (`interface.DROP_HANDLING_JS`: one-drop
replacement of a populated upload + a page-level file-drop guard). Its final
audit fixed the HF sync (binaries must go through Xet — `hf upload`), session
eviction killing `gr.render` buttons, a global queue cap starving light events,
confirmations drifting under a growing results table, and a 180° calibration
map that disagreed with the search's own match centres.

## The ground-truth gate (never regress this)

Correctness is defined by the ground-truth cases in `eval/data/` (ported from the legacy
`old/tests/test_matcher_functional.py`), enforced by `tests/test_functional.py` +
`eval/harness.py`. The hard gate is the **aggregate ratchet** (user decision, Wave 2.5 —
overall matches outrank subsets):

- **Total correct over 73 cases** — 20 singles exact `(tabs_x, tabs_y, rot, row, col)`
  (`eval/data/singles.csv`) + set-match on 2 multipiece grids (25 + 28 pieces,
  `eval/data/multipiece_expected.json`) — must meet or beat the frozen
  `eval/baseline_gate.json` record (**71** = 20 + 25 + 26 after Wave 2.7 retired the
  grass hsv seg override — a deliberate, user-accepted −1 from Wave 2.6's 72 for a
  single general segmenter; was 71 = 19 + 25 + 27 at the gray_ccoeff adoption).
  Fixing three and breaking one passes; net regressions fail. Failing cases are named
  (current known-misses: `difficult_multipiece` region 24, a right-edge impostor, and
  region 15, the Wave-2.7 bg_distance near-tie at margin .0002 — see the plan doc).
- **Per-grid floors (absolute)**: each grid ≥ 24 set-matched; tab floor ≥ 12/25 on the
  tab-checked grid (goal ~80% — achieved in Wave 2, `--tabs-only`: 45/45).
- **Baseline anchor** vs `eval/baseline.csv` per-piece scores (`--freeze-baseline`:
  full clean runs only, meet-or-beat; anchor warns at freeze across combo changes;
  auto-skipped under `--jitter`). Legacy scores live in `eval/baseline_legacy.csv`
  (history only — anchors nothing).

Priority: **overall matches first, speed reasonable** (reported every run, not gated).
Thinnest margins (post-Wave-2.7): maze_piece_3 ~.0073, maze_piece_2 ~.0122 (gray CCOEFF scale) — watch them.
Segmentation is `bg_distance` everywhere (border-band background model, zero per-template
tuning); the grass hsv override and its hardcoded ranges are gone (Wave 2.7).

## Rebuild principles (from the user)

1. **Re-architect via a measured bake-off** — prototype candidates, let the harness pick the
   single winner. Ground-truth positions are sacred; never alter them.
2. **No fallbacks** — one committed method per stage. A runtime dual-path is allowed *only*
   with a validated intrinsic per-piece selector (not the known answer). Fix inputs (clean
   edges), don't hedge. This kills the legacy "low-score fallback".
3. **No grandfathered heuristics** — every constant (grid weight `0.03`, row-cluster `0.6`,
   `TAB_WIDTH_FRAC`, blur sizes…) is re-derived or harness-chosen; old values are only
   starting references.
4. **Build the gate first** (`eval/harness.py` + frozen baseline), then change algorithms.
5. **Default to rewrite, not port.** Think hard before reusing any legacy code.

### Key algorithmic insight
Legacy tab/deskew/scale estimation is heuristic and weak. The likely **root cause of poor
tab detection: deriving edges from Canny on the raw piece photo** (which fires on the printed
picture content) instead of from a **clean segmentation mask** (morphological gradient /
erosion-difference). The rebuild adds a **corner/contour normalization front-end**
(`normalize.py`) that yields deskew + scale + per-side flat/tab/hole → tabs deterministically.

## Reference solvers (study material + attribution)

Two external solvers were studied (full copies vendored in `tmp/` are **study-only, not
committed**). We borrow only their **piece-normalization** ideas, not their assembly cores:

- **Zolver** (MIT) — `tmp/Zolver-master/Img/filters.py::my_find_corner_signature`: turning-angle
  (curvature) signature along the clean contour → corners + per-side BORDER/HOLE/HEAD. Front-runner.
- **ralbertazzi/jigsaw-puzzle-solver** (no LICENSE → all-rights-reserved; **reimplement ideas
  from the public Medium write-up, copy no code**) — Harris + best-fitting-rectangle + barycentre
  in/out; uses `gray − erode(gray)` erosion-difference edge map.

**Attribution required**: add an Acknowledgments section to `README.md` crediting both repos +
the write-up; retain Zolver's MIT notice in `normalize.py` if its code is adapted (MIT is
compatible with our GPL-3.0).

## Key data structures (stable API)

Current structures (signatures still rework freely — no backward compat):
- `MatchPayload`: `template_rgb, template_field, piece_rgb, piece_mask, piece_field,
  matches: list[Match], tabs_x: int, tabs_y: int, deskew_deg` (tabs always present —
  the deterministic normalizer always runs; there is no "inference off" state).
- `Match` (dataclass): `score, rot, scale, tl, br, center, row, col, contours`.
  `row`/`col` are **1-indexed**; tab counts are per-piece, so they live on `MatchPayload`.
  `score` = raw correlation + `cfg.grid_weight` × cell-centre proximity (the adopted
  soft prior; weight 0.06 harness-derived).
- `PreparedTemplate`: `rgb, grid` (+ derived `.shape`) — a template prepared once
  (crop+rotate+register); identity semantics + weakref support (`matching.get_engine`
  memoizes one engine per (template, cfg) in a weak-keyed cache).
- The bake-off axes are **gone** (resolved in Wave 2; losers deleted). Remaining
  `MatcherConfig` selectors: `backend` (opencv/torch — deployment choice) and `engine`
  (`classical`; `"ai"` is the reserved future seam). The piece front-end is
  `pipeline.piece_front_end(piece_bgr, cfg)` (cap to `cfg.max_input_px`, 6 MP →
  segment → `normalize.normalize_piece(mask)`), shared by `find_piece` and
  `--tabs-only`.
- Any drawn grid (app overlay, print export) is `PreparedTemplate.grid` via
  `viz.draw_grid_on_template` (`GridRegistration.scaled` for resized copies) —
  never a uniform split. All overlay text goes through `viz.draw_text` (the
  Hershey `putText` overload ignores thickness on OpenCV 5).
- Public entry points (rebuild): `prepare_template(template_bgr, cfg, *, rotation=0)`,
  `find_piece(piece_bgr, prepared, cfg)`, `find_piece_in_template(piece_path, template_path, ...)`
  (path convenience shell), `build_matcher_config(overrides)`, `render_primary_views(payload, idx)`,
  `format_match_summary`.
- Templates: `wcmbot/templates.py::load_template_registry()` → `TemplateSpec`
  (rows/cols, crop_x/y, default_rotation, export_width_cm, matcher_overrides).
  `config_for_spec(spec, extra_overrides=None)` is the sole registry→config builder
  (`extra_overrides` = the harness's bake-off sweep channel). Unknown template ids raise.

## Commands

```bash
# Setup (prefer uv)
uv sync --extra dev            # or: pip install -e ".[dev]"
playwright install chromium    # for the browser smoke (tests/test_browser.py)

# Tests / lint (run after any change — see AGENTS.md)
pytest -v                            # includes the gate + the Playwright smoke
pytest -m "not browser"              # skip the browser smoke
pytest tests/test_functional.py -v   # the ground-truth gate (live; slow, real images)
gh workflow run test.yml --ref rebuild   # CI (dev + core-deps jobs) on a branch
ruff format && ruff check

# Gate runner
python -m eval.harness               # full gate; --singles for the fast subset
python -m eval.harness --tabs-only   # segment->normalize tab accuracy (no matching)
python -m eval.harness --override grid_weight=0.03 --json   # sweep channel
python -m eval.harness --jitter 4    # registration-jitter stress (singles only)
python -m eval.harness --freeze-baseline   # re-anchor after an accepted change

# Run the app (root app.py is the HF Spaces shim over the same entry)
uv run python -m wcmbot.app.main     # add --accessible (LAN) / --gpu (torch seam)

# Export a template grid
python -m wcmbot.cli.export_grid maze_puzzle --dpi 150 --alpha 0.5
```

## Conventions

- `AGENTS.md` mandates: after changes, **`ruff format`, `ruff check`, `pytest`**. It also asks
  for a playful tone (light profanity, Swedish-vs-Norwegian quips, and a closing Julia-vs-Python
  one-liner) — honour the spirit without letting it degrade technical quality.
- Branch for the rebuild off `copilot/add-ai-matching-method` (the most recently updated branch).
  Don't commit/push unless asked; never commit the `tmp/` reference repos.
- Dependencies track the **latest** releases (user policy, Wave 4): `requirements.txt`
  stays unpinned; refresh with `uv lock --upgrade`, keep README `sdk_version` equal to
  the locked gradio, and re-run the gate. (If gradio then fails to import on `typer`,
  `uv sync --extra dev --reinstall-package typer`.)
- License: GPL-3.0.
