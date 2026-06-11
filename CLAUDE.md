# CLAUDE.md — WCMBot

Onboarding context for working in this repo. Also read `AGENTS.md` (dev workflow + tone
conventions) and `reimplementation_plan.md` (the approved ground-up rebuild plan).

## What this project is

`wcmbot` is a **Gradio app + computer-vision pipeline** that, given a **photo of a single
jigsaw-puzzle piece**, identifies **which grid cell `(row, col)` and rotation** that piece
occupies in a known puzzle **template** image. It is a *match-piece-to-template localizer*,
**not** an edge-to-edge puzzle assembler.

- Grid is **36 cols × 28 rows** (per-template in the registry).
- Two registered puzzles: `sample_puzzle` and `grass_puzzle` (see
  `media/templates/templates.json`). Pieces live under `media/pieces/<template_id>/`.
- Deployment targets: **HuggingFace Spaces (CPU)** must work; **local GPU** optional.

## ⚠️ Current status: mid-rebuild

The legacy code works but has decayed (`wcmbot/matcher.py` ≈ 5072 lines; `app.py` ≈ 1919
lines; heavy redundancy). We are doing a **ground-up rebuild** on a new branch off
`copilot/add-ai-matching-method`. **Before writing rebuild code, read
`reimplementation_plan.md` end-to-end** — it is the source of truth for architecture and
decisions. Legacy code will move to `old/` (reference only, not run).

## The ground-truth gate (never regress this)

Correctness is defined by the ground-truth cases in `eval/data/` (ported from the legacy
`old/tests/test_matcher_functional.py`), enforced by `tests/test_functional.py` +
`eval/harness.py`. Any change must meet or beat:

- **20 single pieces** (14 `sample_puzzle` + 6 `grass_puzzle`): exact `(tabs_x, tabs_y,
  rot, row, col)` — `eval/data/singles.csv`.
- **2 multipiece grids**: `many_pieces.jpg` (25) and `difficult_multipiece.jpg` (28), each
  ≥ 24 correct, scored by **set-match** of placed→expected cells — `eval/data/multipiece_expected.json`.
- **Tab inference**: floor ≥ 12/25 (`minimum_tab_correct`, enforced in the gate verdict);
  goal ~80% — **achieved in Wave 2** (`--tabs-only`: 45/45 with `turning_angle`).
- **B0 anchor** vs `eval/baseline.csv`: now compares **raw-vs-raw** (`score_raw` column),
  and is informational pending a re-freeze — Wave 2 measured that the legacy "binary" was
  two imageries (blurred sample / crisp grass) and partially fallback-derived; see the
  plan's Open risks.

Priority: **accuracy first, speed reasonable.** The grass set scores low (raw 0.51–0.58) and
has the least regression headroom — watch it.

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
  `score` is the single ranking value (any decomposition is added by the Wave-2
  grid-scoring winner).
- `PreparedTemplate` (rebuild): `rgb, grid` (+ derived `.shape`) — a template prepared
  once (crop+rotate+register).
- `MatcherConfig` bake-off axes (dev-time selectors; losers deleted post-bake-off):
  `normalizer` (turning_angle/harris_rect), `representation` (binary/gray_ccoeff/edge),
  `grid_scoring` (cells/cell_window/soft/none), `backend` (opencv/torch).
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
playwright install            # for E2E

# Tests / lint (run after any change — see AGENTS.md)
pytest -v
pytest tests/test_functional.py -v   # the ground-truth gate (xfail until Wave 2)
ruff format && ruff check

# Gate runner (the bake-off instrument)
python -m eval.harness               # full gate; --singles for the fast subset
python -m eval.harness --tabs-only   # segment->normalize tab accuracy, both normalizers
python -m eval.harness --override representation=edge --json   # sweep channel

# Run the app
uv run python app.py                 # add --accessible (LAN) / --gpu (MPS/CUDA)

# Export a template grid (standalone CLI utility)
python export_template_grid.py sample_puzzle --dpi 150
```

After the rebuild the gate runner becomes `python -m eval.harness` and the app entry
`python -m wcmbot.app.main`.

## Conventions

- `AGENTS.md` mandates: after changes, **`ruff format`, `ruff check`, `pytest`**. It also asks
  for a playful tone (light profanity, Swedish-vs-Norwegian quips, and a closing Julia-vs-Python
  one-liner) — honour the spirit without letting it degrade technical quality.
- Branch for the rebuild off `copilot/add-ai-matching-method` (the most recently updated branch).
  Don't commit/push unless asked; never commit the `tmp/` reference repos.
- License: GPL-3.0.
