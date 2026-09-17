# CLAUDE.md — WCMBot

@AGENTS.md

## What this project is

`wcmbot` is a **Gradio app + computer-vision pipeline** that, given a **photo of a
jigsaw-puzzle piece** (or a spread of pieces), identifies **which grid cell
`(row, col)` and rotation** each piece occupies in a known puzzle **template**
image. It is a *match-piece-to-template localizer*, **not** an edge-to-edge
assembler.

- Grid is **36 cols × 28 rows** (per-template in the registry).
- Two registered puzzles: `maze_puzzle` and `grass_puzzle`
  (`media/templates/templates.json`). Piece photos under `media/pieces/<template_id>/`
  are exactly the regression corpus (a deployment test enforces it).
- Deployment: **HuggingFace Spaces (CPU)** is the reference target; Docker CPU image
  too. Torch (`--gpu`) is a parity-checked seam, measured slower than OpenCV CPU.

`docs/architecture.md` is the technical reference (pipeline, ownership table,
contracts, gate semantics, measured decisions, app concurrency model, deployment,
open risks). `docs/rebuild-postmortem.md` is history only.

## Pipeline in one breath

6 MP input cap → `bg_distance` segmentation (border-band background model) →
turning-angle normalization on the mask (corners → deskew, core size → scale,
per-side flat/tab/hole → tabs) → `gray_ccoeff` correlation search (coarse 0.5×
pyramid → top-6 full-res ROI refine over 4 cardinals × tilt × scale ladder) →
score = correlation + 0.06 × cell-centre proximity on the **calibrated** grid
lattice → ranked `Match` candidates. Multipiece = external-contour detection +
the same per-piece solve, streamed to the UI.

Before re-opening any of these choices, read "Measured decisions" in
`docs/architecture.md` — the alternatives were measured and lost, and their code is
deleted (recover from git if new evidence appears).

## The ground-truth gate (never regress this)

- **Aggregate ratchet**: total correct over **73 cases** — 20 singles exact
  `(tabs_x, tabs_y, rot, row, col)` (`eval/data/singles.csv`) + 1:1 set-match on two
  multipiece grids (25 + 28, `eval/data/multipiece_expected.json`) — must meet or
  beat `eval/baseline_gate.json` (**71** = 20 + 25 + 26). Fixing three and breaking
  one passes; a net regression fails.
- **Per-grid floors** ≥ 24 set-matched; **tab floor** ≥ 12/25 (currently 45/45 on
  real pieces); **score anchor** vs `eval/baseline.csv`.
- One implementation of the semantics: `eval.harness.gate_verdict`.
- Known misses: `difficult_multipiece` regions 24 and 15. Thinnest passing margins:
  `maze_piece_3` ~.0073, `maze_piece_2` ~.0122 — watch margins, not just pass/fail.

## Key contracts

- `Match`: `score, rot, scale, tl, br, center, row, col, contours` (1-indexed row/col).
- `MatchPayload`: `template_rgb, template_field, piece_rgb, piece_mask, piece_field,
  matches, tabs_x, tabs_y, deskew_deg`.
- `PreparedTemplate`: `rgb, grid` — prepared once (crop → rotate → register);
  `matching.get_engine` memoizes one engine per (template, cfg).
- `MatcherConfig`: frozen/hashable; overrides only via `build_matcher_config(flat
  dict)` (`seg_` and `grid_cal_` prefixes); unknown keys/values raise; no env vars.
- Entry points: `prepare_template(template_bgr, cfg, *, rotation=0)`,
  `find_piece(piece_bgr, prepared, cfg)`, `find_piece_in_template(...)`,
  `pipeline.prepare_registered_template`, `templates.config_for_spec`.
- Template rotation is **0/180 only** (`geometry.TEMPLATE_ROTATIONS`); any drawn grid
  is `PreparedTemplate.grid` via `viz.draw_grid_on_template`; all overlay text goes
  through `viz.draw_text`.
- App: a running solve stream **owns its session** (queued lock step, unlock on
  `.then` and `.failure`); completed pieces' candidate controls stay live and write
  only their own piece. Read the app section of `docs/architecture.md` before
  touching event wiring, Gradio queue/state settings or `DROP_HANDLING_JS`.

## Commands

```bash
# Setup (prefer uv)
uv sync --extra dev            # or: pip install -e ".[dev]"
playwright install chromium    # for the browser tests (tests/test_browser.py)

# Tests / lint (run after any change)
pytest -v                            # includes the live gate + the Playwright suite
pytest -m "not browser"              # skip the browser tests
pytest tests/test_functional.py -v   # the ground-truth gate only (slow, real images)
ruff format && ruff check
gh workflow run test.yml --ref <branch>   # CI (test + core-deps jobs) on a branch

# Gate runner
python -m eval.harness               # full gate; --singles for the fast subset
python -m eval.harness --tabs-only   # segment->normalize tab accuracy (no matching)
python -m eval.harness --override grid_weight=0.03 --json   # sweep channel
python -m eval.harness --jitter 4    # registration-jitter stress
python -m eval.harness --freeze-baseline   # re-anchor after an accepted change

# Run the app (root app.py is the HF Spaces shim over the same entry)
uv run python -m wcmbot.app.main     # add --accessible (LAN) / --gpu (torch seam)

# Export a print-ready template grid
python -m wcmbot.cli.export_grid maze_puzzle --dpi 150 --alpha 0.5
```

## Conventions

- `main` is the default branch; work on a feature branch and open a PR (CI runs on
  PRs to `main`). Don't commit or push unless asked.
- Dependencies track the **latest** releases: `requirements.txt` stays unpinned
  (floors only), refresh with `uv lock --upgrade`, keep README `sdk_version` equal to
  the locked gradio, and re-run the gate. (If gradio then fails to import on `typer`,
  `uv sync --extra dev --reinstall-package typer`.) Re-verify the drop shim and the
  browser suite on Gradio upgrades.
- Releases: pushing a `v*` tag syncs the HF Space via `hf upload` (Xet); watch that
  run — it cannot be exercised before a tag.
- Modern typing only (PEP 585/604, `Literal`, `slots=True`), enforced by ruff
  `E,F,I,UP,B`. Typed dataclasses, never dict soup or wide tuples.
- Attribution: README Acknowledgments credit Zolver (MIT — notice kept in
  `normalize.py`) and ralbertazzi's write-up (unlicensed; ideas only, no code).
- The joke ad banners (`wcmbot/app/ads.py`) are a key feature — keep them.
- License: GPL-3.0.
