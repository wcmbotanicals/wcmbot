# WCMBot — Ground-Up Rebuild

## Context

`wcmbot` is a Gradio app + CV pipeline that, given a photo of a jigsaw piece, finds
its grid cell `(row, col)` and rotation in a puzzle template (36×28 grid; two
registered puzzles: `maze_puzzle`, `grass_puzzle`).

The legacy codebase decayed (`matcher.py` 5072 lines, `app.py` 1919 lines with
127-element callback tuples, env-var tuning, dead config, a bolt-on low-score
fallback, a barely-working AI matcher). We are rebuilding from scratch on branch
`rebuild`: clearer architecture, a re-architected (measured, not guessed) matching
core, and only the features that earn their place — **without regressing the proven
results**. Legacy code lives in `old/` (reference only, never run).

## Non-negotiable gate (ground truth — frozen, never altered)

Enforced by `python -m eval.harness` (exit 0 = pass) and `tests/test_functional.py`
(aggregate-shaped since Wave 2.5). Ground-truth positions never change;
`minimum_*`/ratchet values are gate *thresholds*, not ground truth. The hard
gate (user re-spec, Wave 2.5) is the **aggregate ratchet** — overall matches
outrank subsets:

- **Total correct (73 cases):** singles exact (20, `eval/data/singles.csv`) +
  multipiece set-match (25 + 28, `eval/data/multipiece_expected.json`) must
  meet or beat the frozen `eval/baseline_gate.json` record — **now 71** after
  Wave 2.7 retired the grass `hsv` seg override (20 + 25 + 26; a deliberate,
  user-accepted −1 from Wave 2.6's 72 — one difficult-grid near-tie traded for
  a single general segmenter; was 71 = 19 + 25 + 27 at the gray_ccoeff
  adoption, when `maze_piece_2` was the known-miss). A change fixing three cases and
  breaking one passes; any net regression fails. Failing cases are named in the
  report, never hidden (current known-misses: `difficult_multipiece` region 24,
  a right-edge impostor, and region 15, the Wave-2.7 near-tie — see Open
  risks/forensics). The singles component is *reported but not gated* on full
  runs (subsets never veto the aggregate); `--singles` runs, having no total,
  ratchet on the frozen singles count. One implementation of these semantics
  exists — `eval.harness.gate_verdict` — consumed by the report, `--json`,
  `--freeze-baseline`'s refusals and `tests/test_functional.py` alike
  (post-review fix: the gate briefly enforced an undocumented singles floor on
  full runs, and the pytest gate re-spelled the comparisons).
- **Per-grid floors (kept absolute):** each grid ≥ 24 correct by 1:1 set-match
  of placed → expected cells; tab floor ≥ 12/25 on the tab-checked grid
  (`minimum_tab_correct`; the ~80% goal was achieved in Wave 2 — 45/45).
- **Baseline anchor:** absolute per-piece score vs `eval/baseline.csv`, frozen
  by `--freeze-baseline` (full clean runs only — no `--singles`/`--jitter`/
  `--override`; must meet-or-beat the ratchet; anchor regressions *warn* at
  freeze, expected across a combo change and alarming otherwise). Skipped
  under `--jitter` (shifted content moves every score by construction). The
  legacy-matcher scores live on as `eval/baseline_legacy.csv` (history only).
  The top1-top2 **margin** is reported per piece as the confidence signal.

Priority: **overall matches first; speed reasonable** (reported per run, not gated).
Ground-truth `(row,col)` are sacred; a per-template grid *calibration* (Wave 2.6)
may remap pixels→cells to match the die-cut reality, but never edits the labels.

## Decisions (from requirements grilling)

| Question | Decision |
|---|---|
| Algorithm ambition | Re-architect via **measured bake-off**; ground truth sacred, no regression. |
| Deployment | **HF Spaces (CPU)** must work; local GPU optional (Torch backend, speed only). |
| Heavy subsystems | rembg optional (keep only if harness shows it helps); AI matching (vismatch) **dropped now**, clean pluggable `MatchEngine` seam for later. |
| Templates | Registry-based, abstracted so runtime/arbitrary uploads slot in later. **Future:** a runtime registry can auto-derive a template's crop / grid `GridCalibration` offset+pitch (and potentially matcher settings) from uploaded **corner / known-position pieces**, reusing the Wave-2.6 corner-anchored fitter — the calibration schema is already the storage format, the Stage-C least-squares fit the routine. |
| Features kept | Multipiece batch, diagnostic panels, deskew (reworked), `export_template_grid` CLI, **joke ad banners (KEY FEATURE — ported faithfully incl. Muspan/Schnakenberg/Julia gags + logo data-URI)**. |
| Dropped | AI matching, env-var tuning, dead config, template-clustering refinement, low-score fallback, manual tab overrides, `auto_align` toggles. |
| No fallbacks | One committed method per stage. Runtime dual-paths only with a validated **intrinsic** per-piece selector (never the known answer). Robustness comes from fixing inputs (clean mask-derived edges), not hedging. |
| No grandfathered heuristics | Every constant is re-derived or harness-chosen; legacy values are starting references only. Nothing is sacred except ground-truth positions. |

## Architecture

```
wcmbot/
  config.py          # MatcherConfig (frozen+slots, Literal enums) + build_matcher_config()
  payload.py         # Match, MatchPayload, MultipieceRegion, PreparedTemplate, format_match_summary()
  templates.py       # TemplateSpec/Registry, load_template_registry(), config_for_spec()
  imaging.py         # load/convert, pad, rotate (one CW sign convention), resize, crop_border
  segmentation.py    # Segmenter protocol; ClassicalSegmenter; optional RembgSegmenter; mask_boundary
  geometry.py        # GridRegistration (cell centres/edges, px<->cell, scaled), TEMPLATE_ROTATIONS
  normalize.py       # piece front-end: normalize_piece(mask) -> deskew/core_side_px/per-side flat|tab|hole -> tabs
  matching/          # GrayCCoeffRepresentation + CorrelationBackend + MatchEngine; search.py (soft-prior search)
  pipeline.py        # prepare_template() + find_piece() core; find_piece_in_template() path shell
  multipiece.py      # find_multipiece_regions, iter_region_crops, iter_multipiece_payloads
  viz.py             # outline-only placement rendering + view assembly (render_primary_views /
                     #   render_placement_pair / render_diagnostics); multipiece overview; the one
                     #   grid drawer (calibrated lattice, screen/print styles); draw_text; UI-agnostic
  app/               # Wave 3 (shipped): state (typed session) / views / callbacks / interface /
                     #   main + ads.py (the ported banners); root app.py = HF Spaces shim
  cli/               # export_grid.py: print sheet (R/C label per cell, --alpha fade, pHYs DPI)
eval/
  harness.py         # the gate runner — sweepable, JSON-able, --tabs-only diagnostic
  baseline.csv       # frozen adopted-combo scores (--freeze-baseline anchor)
  data/              # frozen ground truth (singles.csv, multipiece_expected.json)
tests/               # test_contracts.py (live pins), test_functional.py (the live gate), per-module
                     #   units, test_browser.py (Playwright smoke), test_deployment.py (HF guards)
```

### Key contracts (current — signatures still rework freely, no backward compat)

- **`Match`**: `score, rot, scale, tl, br, center, row, col, contours` (`row`/`col`
  1-indexed). `score` is the single ranking value: raw correlation +
  `grid_weight` × cell-centre proximity (the adopted soft prior).
- **`MatchPayload`**: `template_rgb, template_field, piece_rgb, piece_mask,
  piece_field, matches, tabs_x: int, tabs_y: int, deskew_deg`. Tabs are always
  present (normalize always runs — search needs deskew + `core_side_px` anyway);
  there is no "inference off" state. Viz treats `*_field` as opaque.
- **`MatcherConfig`** (frozen+slots, hashable — the engine cache keys on it):
  grid `(cols, rows)`, `crop_x`/`crop_y` (symmetric border crop applied **once**
  by `imaging.crop_border` at template load; geometry registers on the cropped
  image, its origin/pitch then corrected by `calibration`), `calibration`
  (nested `GridCalibration` — per-template die-cut grid offset+pitch, Wave 2.6,
  identity by default), `scale_window` (±refine around the corner-derived
  scale), `rotations`, `tilt_*`, `top_match_count`, `grid_weight` (soft-prior
  weight, harness-derived 0.06), `max_input_px` (working-resolution cap on
  input photos, harness-derived 6 MP — Wave 4), `engine` (future-AI seam),
  `backend` (opencv/torch — deployment choice, not a bake-off axis), plus
  `segmentation`.
  The former bake-off axes (`normalizer`/`representation`/`grid_scoring`) are
  deleted with their losers. Seg overrides go **only** through flat `seg_` keys
  and calibration through flat `grid_cal_` keys; unknown keys raise. Seg modes:
  `bg_distance`/`rembg` (no "auto" — it would imply a selector that doesn't
  exist). The per-template `hsv` mode was retired in Wave 2.7: `bg_distance`
  needs zero per-template tuning, so no template ships seg overrides any more.
- **`PieceNorm`** (from `normalize_piece(mask)` — the mask is the only input the
  geometry needs): `deskew_deg` (signed; level by warping with
  `imaging.rotate_expand_matrix(shape, -deskew)` — `pipeline._level_piece` is
  the one implementation), `core_side_px` (registration-free; → scale via
  `geometry.core_side_to_scale`), `tabs_x/tabs_y`, `core_corners` (TL,TR,BR,BL),
  `side_profiles` `[top,right,bottom,left]`, `confidence` (diagnostics only,
  **never** a fallback switch). A tab = outward protrusion; holes/flats count 0 —
  matches the frozen ground truth (hence `maze_piece_1` = (0,0)).
- **`PreparedTemplate{rgb, grid}`** (+ derived `.shape`; identity semantics +
  weakref support — see engine cache): all template-side work (border-crop →
  cardinal rotation → grid registration) resolved **once** by
  `pipeline.prepare_template(template_bgr, cfg, *, rotation=0)`; representation-
  independent (the engine builds its field from `rgb`). `template_rotation` is a
  boundary arg, not config: singles prepare at 0, multipiece at the registry
  `default_rotation`.
- **Entry points**: array core `find_piece(piece_bgr, prepared, cfg) ->
  MatchPayload` (its front-end — cap → segment → normalize — is
  `pipeline.piece_front_end`, shared with the harness `--tabs-only`); path shell `find_piece_in_template(piece_path, template_path, *,
  template_rotation=0, matcher_config=None)`; `build_matcher_config(overrides)`;
  `render_primary_views(payload, idx)` (lives in `viz` with its finer-grained
  siblings `render_placement_pair` / `render_diagnostics`; index clamping is
  `MatchPayload.clamp_index` — one spelling).
- **`MatchEngine`**: constructed with the `PreparedTemplate`; `get_engine(cfg,
  prepared)` memoizes one engine per (template, cfg) in a weak-keyed cache (the
  engine deliberately holds `grid` + `field`, never the template itself, so
  entries die with their template), killing the per-piece template-field rebuild
  in multipiece. `search(piece_rgb, piece_mask, norm, cfg)` takes piece-side
  inputs only. A future `AIEngine` implements the same protocol.
- **Strictness**: unknown template id raises (`TemplateRegistry.get`); a
  missing/unknown `default_template` in templates.json raises; no silent
  substitutions anywhere.

### Ownership boundaries (single source of truth)

- **Multipiece detect/crop** → `multipiece.iter_region_crops`; **crop+solve** →
  `iter_multipiece_payloads(image_bgr, prepared, cfg)` yielding `(idx, region,
  payload)` (region included so presentation never re-detects). Pad/min-area
  constants live only in `multipiece.py`. The harness owns only the set-match
  scorer.
- **Registry → config** → `templates.config_for_spec(spec, extra_overrides=None)`
  — the only `{rows, cols, crop_x, crop_y, **overrides}` merge; `extra_overrides`
  is the harness's sweep channel.
- **Image IO/colour/rotation** → `imaging.py` (positive rotation = clockwise in
  both `rotate_quadrant` and `rotate_expand`). No PIL/cvtColor detours elsewhere.
- **Foreground detection** → `segmentation.foreground_mask`, reused by
  multipiece. (The old `border_foreground_fraction` polarity guard died with
  `hsv` in Wave 2.7 — bg_distance defines foreground as far-from-border-
  background, so it cannot select the wrong side.)
- **Viz constants** stay module-level in `viz.py` (presentation ≠ config).
- **Drawn grids** → `viz.draw_grid_on_template(image, grid, style)` over the
  matcher's own `PreparedTemplate.grid` (`GridRegistration.scaled` for a
  resized copy) — app overlay and print export alike; never a uniform
  extent/count split (off by up to ~20% of a cell). The rotation set is
  `geometry.TEMPLATE_ROTATIONS = (0, 180)`.
- **Overlay text** → `viz.draw_text` (OpenCV 5 TrueType, ink-box placement,
  dilated-mask halo). The legacy Hershey `putText` overload is not used:
  OpenCV 5 ignores its stroke thickness.
- **Session ownership in the app** → a running solve stream owns its session:
  `interface.py`'s (queued) lock step disables upload/solve/template/rotation/
  grid controls and clears the session (stale candidate buttons re-render
  away); the unlock hangs off the solve step's `.then` AND `.failure`. Gradio
  cancellation is cooperative, so no frame change may interleave with a
  stream. Confirmations for completed pieces accumulate immediately and their
  candidate controls remain live; mid-stream those callbacks mutate the shared
  `PieceSolve` and write only that piece's image + details (the stream's next
  yield carries the choice into the table/template, and the unlock step
  redraws them from the final session). They never write the session: a
  queue-free follow-up re-writes the *current* one to refresh its idle
  expiry.
- **Template rotations** → `pipeline.prepare_template` enforces
  `geometry.TEMPLATE_ROTATIONS` (0/180) and the registry rejects any other
  `default_rotation`; consumers never re-check. **Registered template →
  (cfg, prepared)** → `pipeline.prepare_registered_template` (app runtime,
  export, harness).

## Reference solvers (attribution required)

Both [Zolver](https://github.com/Kawaboongawa/Zolver) (MIT) and
[ralbertazzi/jigsaw-puzzle-solver](https://github.com/ralbertazzi/jigsaw-puzzle-solver)
(no license — ideas reimplemented from the public
[write-up](https://medium.com/data-science/solving-jigsaw-puzzles-with-python-and-opencv-d775ba730660),
zero code copied) are edge-to-edge assemblers; we borrow only their
**piece-normalization front-ends**: Method Z = turning-angle curvature signature →
corners + per-side type; Method R = Harris + best-fitting-rectangle. Both derive
geometry from a **clean mask boundary**, never Canny-on-raw (which fires on printed
content — the root cause of the legacy weak tab detection). README has the
Acknowledgments; `normalize.py` carries the Zolver MIT notice. Study copies in
`tmp/` are never committed.

## No-fallbacks principle (user directive)

We ship the better approach, singular — no runtime A/B, no recovery pass. A runtime
dual-path is allowed only with (i) verified examples where each side wins, (ii) an
understanding of why, and (iii) a validated **intrinsic** per-piece selector. The
bake-off is a *dev-time* selector (the harness picks what ships; losers are
deleted) — that is method selection, not a shipped oracle.

## The bake-off (Wave 2 — RESOLVED; axis B re-resolved in Wave 2.5)

The shipped combo: **`turning_angle` front-end × `gray_ccoeff` representation ×
`soft` grid prior (weight 0.06) × external-contour multipiece separation ×
OpenCV backend** (Torch kept as the parity-checked optional GPU seam). Axis B
was re-measured and switched in Wave 2.5 when the gate's headline metric became
the aggregate (user decision) — see the B row below and Progress.

Measured verdicts (2026-06-11/12; full-gate = singles exact + multipiece
set-match + tab floor; jitter = `--jitter PX` template shift):

| Axis | Winner | Losers (deleted) — why |
|---|---|---|
| A normalizer | `turning_angle` (45/45 real-piece tabs) | `harris_rect`: 9/45 — Harris on a binary mask fires on tab/hole shoulders as readily as core corners. |
| B representation | **`gray_ccoeff`** — re-adopted Wave 2.5 under the aggregate gate + faithful prior: **71/73** (19/20 singles; 25/25 + 27/28 multi; 20/20 @ 2px AND 4px jitter) | crisp `binary` (the Wave-2 pick, when all-singles-exact was the hard gate): 69/73 — 20/20 singles but 24/25 + 25/28, sitting ON the per-grid floor; `edge`: 6/20. gray's known-miss maze_piece_2 loses to rot=270 (6,29) by .0028 clean yet places correctly under both jitters (forensics: Wave 2.5 phase 4). |
| D grid scoring | `soft` (20/20 clean, 20/20 @2px, 20/20 @4px at weight .06) | `cells`: 4/20 (samples off-peak); `cell_window`: 19/20 singles AND fails both multipiece grids (21/25, 23/28 < 24) + strictly worse under jitter; `none`: 19/20 (maze_piece_3 ties without the prior). |
| sep. method | `contours` (25/25 + 28/28 regions) | `watershed`: 17/28 regions on the crowded grid (distance peaks merge neighbours — a detection ceiling below the 24 minimum). |
| soft weight | **0.06** | swept {0, .015, .03, .06, .12}: 0/.015 fail maze_piece_3; .03 (the legacy value) passes clean but drops maze_piece_3 at 4px jitter; .12 overweights (drags toward shifted centres, fails grass_piece_3 @4px). 0.06 alone passes everything with the widest worst-case margin. |
| grass seg | ~~keep `hsv` registry override~~ → **`bg_distance` everywhere (Wave 2.7)** | The Wave-2 verdict (bg_distance dropped grass_piece_4 at margin .0015) no longer held when re-measured post-gray_ccoeff/calibration: grass_piece_4 survives at .042, and the cost had moved to one difficult-grid near-tie (region 15, margin .0002). User accepted the −1 (72→71) to retire the second classical mode and its hardcoded per-template ranges. |

Search (axis C, not config): single-pass position × 4 cardinals × ±2° tilt
refine × coarse-to-fine scale refine around the front-end estimate.

## Conventions

- Modern typing only (PEP 585/604, `Literal`, `slots=True`), enforced by ruff
  `lint.select = ["E","F","I","UP","B"]`.
- Typed dataclasses, never dict soup or wide tuples.
- One override channel (flat dict, `seg_` prefix for segmentation); unknown keys raise.
- After any change: `ruff format && ruff check`, `pytest`, `python -m eval.harness`.

## Development workflow (per wave)

1. Fix contracts first; parallel agents only against stable contracts.
2. Implement; 3. checkpoint commit when the gate is green; 4. run review subagents
(inertia/duplication + correctness, categories not pre-suspected instances);
5. fold findings; 6. commit & push; 7. update this doc (body, not changelog);
8. report + **pause for user sign-off** before the next wave.

## Waves

- **0 — Scaffold & gate: DONE.** Migration to `old/`, package skeleton, frozen
  contracts, `eval/` gate + baseline, attribution.
- **1 — Modules A–E: DONE.** segmentation, geometry, viz, multipiece, normalize
  (both methods), all unit-tested on synthetic fixtures; `knobs`→`tabs` rename.
- **1.5 — Spirit review + bake-off prep: DONE** (see Progress).
- **2 — Bake-off: DONE.** Front-end fixed (tabs 45/45), full correctness gate
  green, every axis measured (incl. jitter stress, soft-weight sweep,
  contours-vs-watershed, grass seg-mode check), ONE combo adopted and all
  losers deleted, engine cache added, baseline re-frozen under the adopted
  combo, functional tests fully live. See "The bake-off" table + Progress.
- **2.5 — Sweeping review follow-ups (speed + gate re-spec + axis-B switch):
  DONE** — harness instrumentation; threaded search (bit-identical);
  faithful full-map soft prior; aggregate-ratchet gate (user re-spec) +
  `gray_ccoeff` adoption (71/73); maze_piece_2/registration forensics;
  unconditional coarse-pyramid+ROI search (0.82 s/piece, grids ~4–5 s —
  from ~6 s/piece and ~90–110 s at wave start); torch on-device field cache
  (torch measured 2.5 s/piece on MPS — parity-checked seam, NOT a speed
  path). See Progress.
- **2.6 — Die-cut grid calibration: DONE.** Fit a per-template `GridCalibration`
  (grid origin offset + per-axis pitch) aligning the registered grid to the
  physical die-cut grid, resolving the maze_piece_2 known-miss. Independent anchors
  (grass: 4 corner pieces; maze: LOO over its 13 singles), leakage-free CV,
  wired through `config`/`geometry`/`templates.json`, gate re-frozen at **72**.
  See Progress + Open risks.
- **2.7 — hsv retirement: DONE.** Deleted the grass `hsv` seg override and the
  whole hsv mode (`bg_distance` is the sole classical segmenter; zero
  per-template seg tuning). Measured cost: one difficult-grid near-tie
  (region 15, margin .0002; tabs 45/45 unchanged) — a deliberate, user-accepted
  −1; gate re-frozen at **71**. See Progress.
- **3 — App & CLI: DONE.** `app/` (typed session state kills the 127-tuple;
  single-piece = batch-of-one; streamed multipiece; outline-only placement
  views; `gr.render` candidate controls; ad banners in `ads.py`),
  `cli/export_grid.py`, pyproject/docs/Dockerfile rewritten (deps pruned to
  numpy/opencv-headless/gradio; rembg/torch optional extras; CPU Dockerfile).
  Template rotation is 0/180 only (the grid never transposes). See Progress.
- **4 — Verify & tune: DONE.** Playwright browser smoke (found and fixed a live
  stale-frame race the Wave-3 `cancels=` fix did not close — stream lock);
  deployment guards + a CI `core-deps` job reproducing the HF install (found a
  broken release-sync version step); print export with per-cell R/C labels,
  `--alpha` fade and the calibrated lattice (app overlay too); latest-stack
  upgrade (OpenCV 5 / numpy 2.5 / gradio 6.27, user policy) with a TrueType
  text primitive; harness-derived 6 MP working-resolution cap (37.5 MP photo
  2.3 s/3.0 GiB → 0.48 s/0.40 GiB). Gate held at 71 throughout. User-review
  follow-ups: cell-filling export labels, HEIC uploads, a piece-relative
  multipiece speck floor (the frame-fraction floor capped pieces per photo).
  See Progress.
- **5 — Grand review: DONE.** Fresh-eyes multi-model report, one main-agent
  fix pass, then a final single-model audit and its folds; gate held at 71.
  See Progress.
- **6 — Post-mortem & polish:** plan-vs-shipped, lessons learned, README/FEATURES.
- **Merge (after 6) — keep a `legacy` branch (user note):** before merging
  `rebuild` into `main`, branch the pre-merge `main` as `legacy` and push it,
  so the legacy app/matcher stays one checkout away if anything is needed
  later (which also makes the in-tree `old/` reference copy deletable at
  merge time).

## Verification

- `python -m eval.harness` — full gate (aggregate ratchet + per-grid minima +
  tab floor + baseline anchor); `--singles` fast subset (ratchets on the
  singles component); `--override key=value` (repeatable) + `--json` (one
  parseable document incl. the gate verdict) for sweeps; `--jitter PX`
  registration stress (anchor auto-skipped); `--tabs-only` for
  segment→normalize tab accuracy on real pieces (no matching pipeline needed);
  `--freeze-baseline` to re-anchor after an accepted change (full clean runs
  only; meet-or-beat).
- `pytest` — contract pins + the live functional gate (`-m e2e` subset) +
  the Playwright browser smoke (`-m browser`; needs `playwright install
  chromium`) + deployment guards (`tests/test_deployment.py`).
- `ruff format && ruff check`.
- CI (`.github/workflows/test.yml`): the dev job (lock + extra dev, browser
  smoke included) and `core-deps` — the HF Spaces install reproduced (py3.12,
  unpinned `requirements.txt`, gradio == README `sdk_version`), running the
  non-browser suite incl. the live gate. Dispatch on a branch with
  `gh workflow run test.yml --ref <branch>`.

## Open risks

- **maze_piece_2 — RESOLVED (Wave 2.6 die-cut grid calibration).** Was the known-miss:
  a self-similar maze print gave a rot-90/270 impostor *pack* (clean top-5 all
  impostors within .0083, truth just below, correct only under jitter), sitting on
  a real registration offset — the die-cut grid is shifted from the registered
  full-extent grid by ~(+6,+2)px on maze / ~(−3.5,−2)px on grass. Wave 2.6 fit
  and shipped a per-template calibration (grid origin + per-axis pitch; see the
  Wave 2.6 note + `config.GridCalibration`), which aligns the soft prior to where
  truths land: maze_piece_2 now places correct **clean (margin .0122) AND at 2px/4px
  jitter**, and the thin singles margins *widened* (maze_piece_3 .0040→.0073, maze_piece_5
  .0041→.0196). This was an input fix, not weight-twiddling.
- **difficult grid — two misses (26/28).** (1) Region 24's true home is edge
  cell (9,35); it places at (17,12) with margin ~.06 — confidently wrong.
  Calibration *halved* the grid's residual RMS (5.40→2.61px) but did **not**
  flip it: a right-edge correlation/impostor problem (the wrong cell wins on
  raw match, not merely on the prior), so a grid shift alone can't recover it.
  (2) Region 15 (true home (26,4), places (20,18)) is the accepted Wave-2.7
  loss: under bg_distance its top-2 candidates tie at margin **.0002** — a
  coin-flip in the masked imagery, not a segmentation defect (tabs-only 45/45,
  identical to the retired hsv; morphology sweeps can't separate them). Any
  future matching-representation work should watch both.
- **Singles margins remain thinnish on the hard cases but improved** (post-Wave
  2.6: maze_piece_3 ~.0073 is the thinnest passing, then maze_piece_2 ~.0122; magnitudes
  are CCOEFF-scale ~0.19–0.26). Any future change must watch these, not just
  pass/fail.
- **maze has irreducible dewarp warp.** Maze is a manually polygon-cropped/
  dewarped photo: after the linear calibration, ~13px of vertical curvature
  remains over the row span (a linear grid cannot remove it) — maze's residual
  RMS floors at ~3px vs grass's ~2.6. A higher-order (bilinear) warp model is
  possible but overfit-risky at n=13; deferred. grass, a clean maker image, has
  no such floor.
- Multipiece has headroom (25/25 + 26/28 vs floors 24); the difficult grid
  misses two (regions 24 and 15, above).
- Per-piece runtime is **~0.6 s** mean on a dev laptop (p95 1.0 s; post-Wave-4
  cap — photo *size* had dominated the tail: full-res segmentation of a
  37.5 MP phone photo was 2.3 s + 3.0 GiB); a multipiece grid runs **~4–5 s**.
  HF free tier is 2 vCPU: capping both the search pool and OpenCV threads at 2
  on the laptop measured ~2× slower (median single ~1.2 s, 25-piece grid
  ~11 s; the search scales ~linearly with threads). HF's cores are slower, so
  treat those as lower bounds for the Space. The app streams
  per-piece results, reports elapsed time and locks its controls while a
  stream runs. (The maze_piece_2 jitter wobble noted in Wave 2.5 is gone since the
  Wave-2.6 calibration: 20/20 at 2 px and 4 px, re-checked in Wave 4.)
- The 6 MP cap has a measured floor: at ≤ 2 MP crowded-grid *detection*
  degrades (difficult grid 26 → 25 at 2 MP, → 0 at 1 MP). Very large
  multipiece spreads are capped for detection only; crops are cut from the
  full-res photo and capped per piece (never binding for a crop in practice).
  **Pieces per photo** (Wave-4 follow-up, mirror-tiled mosaics of the crowded
  grid — the gate has no photo with > 28 pieces): 6 MP detection finds all 112
  of a 26 MP 2×2 mosaic (12/24 MP identical, +0.3/+0.8 s, +0.7/+1.8 GiB); it
  starts dropping pieces only around 250 per photo (3×3, 59 MP: 106 recovered
  at 6 MP vs 171/189 at 12/24 MP — an upper bound muddied by the tiling, see
  below). If such photos become a use case, the fix is a detection working
  resolution chosen from the measured typical piece size (a second, finer
  pass only when pieces are small at 6 MP), not a higher global cap. The
  tiled crowded grid also matched only 41/112 end-to-end *uncapped*: tiling
  repeats its lighting gradient, which the border-band quadratic background
  model cannot fit (tile masks IoU 0.70 vs the original; the evenly lit
  many_pieces mosaic: 0.96 and 99/100) — a stress-test artefact, but a real
  ≥ 100-piece photo would be the first gate case worth adding.
- rembg/torch stayed out of the core deps in the Wave-3 packaging (optional
  extras; both import lazily at their config-selected call sites), so HF CPU
  never imports them — verified in Wave 4 (fresh-interpreter guard + a clean
  core-deps install running the suite, now a CI job).
- **Latest-stack policy (user, Wave 4):** dependencies track the latest
  releases — `requirements.txt` stays unpinned and `uv.lock` is upgraded to
  latest (`uv lock --upgrade`), so dev/CI and the Space resolve the same
  versions. The cost is exposure to upstream behaviour changes between lock
  refreshes: OpenCV 5 silently changed text rendering (Wave 4). The
  `core-deps` CI job resolves fresh latest versions and is the tripwire;
  refresh the lock and re-run the gate when it trips.
- Multipiece `expected_tabs` are keyed by 1-based region index; the gate and
  `--tabs-only` use the same (cosmetic) ordering — if region ordering ever
  changes, those keys must be re-verified against the frozen crops.

---

## Progress (summary — details live in git history)

**Waves 0–1 shipped** (`rebuild`, pushed): legacy moved to `old/`; typed contracts
+ slimmed config; gate data ported + baseline frozen; modules A–E implemented and
unit-tested on synthetic fixtures; three review passes (inertia ×2, correctness)
folded in; `knobs`→`tabs` rename; prepare-template-once/array-core refactor
(`PreparedTemplate` + `find_piece`; `find_piece_in_template_bgr` deleted).

**Wave 1.5 — spirit review + bake-off prep shipped:** a fresh review against the
ground-up/no-backward-compat spirit, then fixes:

- *Legacy ghosts deleted:* `cfg.infer_tabs` + `MatchPayload.tabs_inferred` (tabs
  always computed; now plain `int`), `PieceNorm.scale`/`orientation_deg`
  placeholders, `Match.score_raw`/`grid_score` (+ `grid_center_weight`) —
  pre-shaped D3 scoring the bake-off hadn't chosen — and
  `TemplateSpec.auto_align_default` (+ templates.json keys),
  `MatchPayload.template_shape` / stored `PreparedTemplate.shape` redundancy.
- *Silent fallbacks removed:* unknown template id and bad `default_template` now
  raise; `hsv` without ranges raises; the do-nothing "auto" seg mode collapsed
  into `threshold`.
- *Bake-off readiness:* `normalizer` + `grid_scoring` axes added to
  `MatcherConfig` (+ `get_normalizer`); harness runners take sweep `overrides`
  (via `config_for_spec(spec, extra)`), `--override`/`--json` CLI; tab floor
  (`minimum_tab_correct: 12`) added to the gate verdict; `--tabs-only` mode
  measures real-piece tab accuracy for both normalizers; multipiece yields
  `(idx, region, payload)` and `iter_region_crops` is the shared detect+crop
  half; `rotate_quadrant` unified to clockwise; `hsv_ranges` frozen to tuples.
- **Gotchas for Wave 2** (the payoff of `--tabs-only` — see Open risks): the
  front-end that the whole Wave-2 search leans on does **not** yet work on real
  photos (Z 3/45, R 11/45), with segmentation at fault on the maze set and
  cornering at fault on the grass set. Wave 2 must start by fixing mask
  construction + corner robustness, then run the bake-off.
- Housekeeping: `.python-version` pinned to 3.12 (uv otherwise grabs 3.14, which
  has no onnxruntime wheel).

**Wave 2 — DONE (bake-off resolved; adopted combo shipped, losers deleted).**

*Step 1 — front-end fixed: `--tabs-only` went 13/45 → **45/45***
(Z: singles 20/20, many_pieces 25/25; R trails → axis A decided for
`turning_angle`):

- Segmentation: `threshold` (Otsu-on-gray) replaced by **`bg_distance`** — a
  quadratic Lab trend surface fitted to the border band (absorbs lighting
  gradients/vignetting spatially) + Mahalanobis distance on the residual
  (channel weighting measured from the band covariance), Otsu on the distance
  map. No polarity guard needed (foreground = far-from-background).
- Method Z cornering: greedy top-4 NMS replaced by **combinatorial quad
  selection** over 16 candidate peaks — hard side-arc + net-turn filters (a
  true side nets ~0°; spanning a corner picks up ±90°), scored by area ×
  rectangularness × side-uniformity × chord-hug (low-quantile chord deviation,
  kills the all-tab "tip diamond" and hybrid quads). Deskew = circular mean of
  all 4 side angles (top-edge-only was ±3° noisy and cost real correlation).
- **Ground-truth correction (user-approved)**: `grass_piece_4` (0,0)→(1,0),
  `grass_piece_5` (1,1)→(2,1). Full-res photos show real printed tabs; the
  frozen values had been asserted from the legacy fill-ratio heuristic's own
  output (the legacy mask saw the tabs too — only its heuristic missed them).

*Step 2 — pipeline wired; the **full correctness gate passes** under B0-crisp
+ `soft`* (singles 20/20 exact; many_pieces detected 25/25, set-match 24/25,
tabs 25/25; difficult_multipiece detected 28/28, set-match 25/28; ~90 s per
grid). `cell_window` trails at 19/20 singles (`grass_piece_4` by 0.004 — see
Open risks). `grid_scoring` default switched to `soft` (the measured leader)
so the now-live functional tests run the leading combo:

- `representation.py`: B0 **crisp** binary (CLAHE→Otsu template / masked-median
  piece, re-threshold after every resize, no blur anywhere); B1 gray with
  masked-mean subtraction at finalize; B2 Scharr **at match scale** (gradients
  in `finalize`, after rotate/resize — full-res edges downscaled 30× measure
  0/20). `finalize(pattern, mask)` is the per-combo representation hook.
- `backend.py`: OpenCV `TM_CCORR_NORMED` (pattern pre-masked, legacy
  semantics); Torch conv-based equivalent, unit-parity-checked (atol 2e-4).
- `search.py` (`ClassicalEngine`): 4 cardinals × tilt refine (±2°, step 2) ×
  **coarse-to-fine scale** (6 coarse steps over `scale_window`, then the top 6
  (rot,tilt,scale) combos re-run at ±2.5%/5 fine steps — crisp correlation is
  ~1%-scale-sensitive, measured). All four D-axis scorers were implemented and
  measured; `soft` won (see the bake-off table) and the rest were deleted.
  `pipeline.find_piece`: segment → normalize → deskew-level (corners carried
  through the exact affine) → crop → engine. Unit tests in
  `tests/test_matching.py`.
- Harness: `--jitter PX` registration stress; `--freeze-baseline` (refuses
  unless all singles pass).
- Config: `scale_window` default (0.92, 1.12) — pieces are die-cut up to ~10%
  larger than their printed cell (measured); `tilt_range_deg`/`tilt_step_deg`
  reinstated — tilt covers **print-to-cut rotation tolerance** (~±2°), which
  contour deskew cannot observe by definition (measured on maze_piece_3).

*Discoveries (the struggles — read before re-litigating anything):*

1. **The legacy "binary" was two imageries.** The pre-rebuild grass
   `matcher_overrides` carried `binarize_blur_ksz: null, match_blur_ksz: null,
   resize_rethreshold: true` — grass ran crisp while maze ran blurred. Blurred
   patterns are "mush" that correlates 0.66–0.78 with any bright template
   region (all grass singles mis-place). Crisp-B0 is the promoted single form;
   blur experiments (B0′) measurably regress grass.
2. **The legacy could not place several grass singles without its low-score
   fallback** (verified by running `old/` directly, fallback disabled): the
   frozen grass baselines partially encoded fallback-path outputs — which is
   why `baseline.csv` was **re-frozen** under the adopted combo at gate-green
   (the legacy CSV survives as `baseline_legacy.csv`, history only).
3. maze_piece_2/maze_piece_3 (all-tab, self-similar maze print) were the hard pair across
   every representation: fixed by fine-scale refinement + the soft grid prior.
   High-pass field, colour CCORR, 2× field, masked matchTemplate, and
   core-only masks were all measured and did NOT help — don't re-litigate
   without new evidence (probe scripts in `tmp/wave2_diag/`).

*Step 3 — bake-off resolved (2026-06-12):* all sweep results in the bake-off
table above. The adopted combo is the **only** one passing the full hard gate
(B1 wins multipiece but loses a single; everything else loses outright). The
soft weight was re-derived by sweep (0.06, not the legacy 0.03 — it alone
holds 20/20 under 4px registration jitter). Loser code deleted across
`normalize`/`representation`/`search`/`multipiece`/config enums/harness/tests;
`normalize_piece(mask)` replaced the normalizer protocol+selector;
`get_engine` memoizes per (template, cfg) (weak-keyed; the engine holds
grid+field, never the template, to keep entries collectable); functional
tests' xfail scaffolding removed; baseline re-frozen via `--freeze-baseline`.

**Wave 2.5 — sweeping-review follow-ups (phases 0–3 shipped, 2026-07-02).**
A profiled review found the rebuild had dropped the legacy speed machinery
(threading, coarse pyramid, ROI refine): ~5.4–6.2 s/piece, ~93% in 102
full-res matchTemplates + per-eval argpartition. Mid-review the user re-set
the gate's headline metric to the **aggregate** and directed the axis-B
switch. Phases (one gate-green commit each):

- *Phase 0 — instrumentation:* singles runtime printed (mean/p95/total);
  `--json` emits ONE parseable document incl. the extracted `_gate_verdict`;
  pytest config unified into pyproject; orphaned `multipiece_baseline.csv`
  deleted.
- *Phase 1 — threading (bit-identical):* the 72+30 evals run on a
  ThreadPoolExecutor (cv2 releases the GIL; TM_CCORR_NORMED is internally
  single-threaded — measured); submission-order collection + pre-populated
  (rot,tilt) cache keep results byte-identical (full-gate `--json` diff +
  unit pin). Duplicate per-piece `piece_pattern` hoisted (engine `search` now
  takes its own imagery). 6.2→1.33 s/piece, grids 94/99→14/15 s.
- *Phase 2 — faithful prior:* `_score_soft` had applied the grid prior only
  to the raw-correlation top-12 (a live approximation at margin scale); the
  prior is now a vectorized full-map field (`_proximity_map`, bit-matching
  the scalar formula — unit-pinned) and top-k is taken on the combined map.
  Clean gate: every top-1 score identical; two runner-up margins tightened
  (honest now, optimistic before).
- *Phase 3 — aggregate gate + gray_ccoeff:* re-measured both representations
  under the faithful prior (tmp driver, package untouched until the verdict):
  gray_ccoeff **71/73** (19 + 25/25 + 27/28; 20/20 @ both jitters) vs binary
  69/73 (20 + 24 + 25). Adopted gray_ccoeff, deleted binary (recover:
  `e2f1701`). Gate re-specced to the ratchet (`baseline_gate.json`; freeze =
  full clean runs, meet-or-beat, anchor warns not refuses across combo
  changes; anchor auto-skipped under `--jitter`); `test_functional.py`
  reshaped to three aggregate tests (user request — a known-miss single must
  not redden the suite); baseline + record re-frozen (total 71).

- *Phase 5 — unconditional coarse pyramid + ROI refine:* the search is now
  two-level — coarse localization over a 0.5× field (all rot × tilt × scale
  combos), exactly the top-6 spatially-distinct (rot, location) candidates
  ALWAYS refined at full res in ±16 px-padded ROIs (all tilts × a ±3%/7-step
  scale ladder); no recovery branch. Constants harness-swept (verdicts in
  the `search.py` constants block: ±4% ladder span hands impostors fluke
  scales — maze_piece_5 flips; coarse tilt-0-only loses difficult-grid region 5;
  0.5/6/16 is the fastest all-green). **71/73 held**, jitter 2/4 ratchet-
  green (maze_piece_2's flip point moved to 2 px — see Open risks), baseline
  re-frozen (grass_piece_2 −.011 accepted: ladder anchoring, placement
  correct at margin .094). Singles **0.82 s mean** (was ~1.5 s), grids
  **4.1/5.0 s** (was 16/23 s); ~7×/20× vs the wave start.
- *Phase 6 — torch backend honesty:* device resolved once; the engine's two
  whole fields (full + coarse) cached on-device per backend instance
  (identity-keyed with a strong ref — aliasing-safe; ROI views below the
  size threshold never enter, so the cache is bounded at 2). Measured with
  the cache on MPS: 2.53 s/piece vs OpenCV-CPU's 0.82 s — the docstring now
  states plainly that torch is the parity-checked GPU seam, not a speed
  path; batching/pinned-memory deferred until a GPU deployment exists to
  measure on. Parity + cache-identity unit tests added; `--override
  backend=torch` singles run passes identically (19/20).
- *Phase 4 — forensics (no code change; findings above in Open risks):*
  probed maze_piece_2's top-5 provenance, per-piece registration residuals on all
  correct singles, a signed template-shift sweep, and the difficult grid's
  miss. Verdict: impostor-pack near-tie sitting on a real ~(+6,+2)px (maze)
  / ~(−3.5,−2)px (grass) print-to-cut registration offset; calibration
  deferred (leakage/overfit risk with n=13 — see Open risks). Neither
  template has printed grid lines, so no intrinsic template-only fit exists.

*Wave 2.5 discoveries:* (1) gray margins on grass are 2–3× binary's — the
switch bought multipiece headroom AND confidence; (2) maze_piece_2's miss is a
clean-template-only near-tie (correct under jitter) — root-caused in phase 4
as impostor pack × registration offset; (3) the harness `--json`/runtime
instrumentation paid for itself immediately (the bit-identity proof and this
table came straight from it); (4) the registered grid ≠ the die-cut grid —
a measurable, systematic offset exists per template, invisible to any
template-only registration.

**Wave 2.6 — die-cut grid calibration (DONE; 71→72, maze_piece_2 resolved).** Took the
Wave-2.5 phase-4 offset finding off the shelf and did it properly, addressing the
n=13 leakage risk head-on:

- *New concept:* `config.GridCalibration{offset_x, offset_y, pitch_x, pitch_y}`
  (identity by default), consumed by `geometry.register_grid` (origin += offset,
  cell size ×= pitch — one coherent object, so the soft prior AND the reported
  `(row,col)` shift together), routed via flat `grid_cal_` override keys mirroring
  the `seg_` idiom; per-template values in `templates.json`. Ground-truth labels
  untouched — calibration only remaps px→cell to physical reality.
- *Independent signal (the anti-leakage move):* grass gained **4 corner pieces**
  as temporary calibration anchors (structurally forced — two flat edges pin a
  corner; user-confirmed). A fit on those 4 corners **halved held-out
  residual RMS on all 58 gate pieces it never saw** (singles 5.79→2.77, many_pieces
  6.67→3.54, difficult 5.40→2.61) and matched the in-sample all-points fit — clean
  generalization. Maze has no non-gate pieces, so LOO over its 13 singles
  (held-out RMS 6.24→3.79); ~13px of residual dewarp curvature is its irreducible
  floor. The untested piece images, including the legacy `*_TLC` variants,
  were dropped so the shipped fixture set is exactly the regression corpus.
- *Result:* gate **72** (singles 20/20 — maze_piece_2 fixed at margin .0122; multipiece
  25/25 + 27/28 unchanged), PASS at clean + 2px + 4px jitter (maze_piece_2's old jitter
  wobble gone), thin margins widened (maze_piece_3 .0040→.0073, maze_piece_5 .0041→.0196),
  one benign anchor rewrite (grass_piece_6 −.011, placement solid at .117 margin).
  Baseline + record re-frozen. Diagnostics in `tmp/wave26_diag/` (never committed);
  difficult region 24 still misses (a right-edge correlation impostor, not a prior
  problem — grid shift alone can't recover it).
- *Discoveries:* (1) grass's offset is **almost purely a vertical crop/origin error**
  (~+4.5px; horizontal crop was already fine) — the user's "miscalibrated crop"
  hunch, confirmed; (2) corner pieces are the ideal calibration anchor on a
  featureless template — geometrically forced and maximal-leverage at the extremes,
  where the offset bites hardest; (3) maze's manual dewarp leaves genuine
  non-linear warp a linear grid can't touch, so its floor is real, not fit noise.

**Wave 2.7 — hsv retirement (DONE; 72→71 deliberate, one committed segmenter).**
The user challenged the grass `hsv` registry override (a second classical mode +
hardcoded per-template HSV ranges vs the no-fallbacks / zero-tuning ideal) and,
after measurement, accepted a one-piece regression to delete it:

- *Re-measurement (worktree, pre-rebase base):* forced `bg_distance` on grass =
  68/73 raw; the Wave-2 justification for hsv was **stale** — grass_piece_4 (the
  glare-washed piece that anchored the "keep hsv" verdict at margin .0015) now
  survives bg_distance at margin .042. The real cost had moved into the
  multipiece grids. Morphology sweeps (kernel/open/close, 6 variants) recovered
  to a hard plateau at −1; `--tabs-only` stayed **45/45, identical to hsv**, so
  the residual loss is a matching near-tie, not mask damage.
- *Post-Wave-2.6 interaction:* rebased onto the calibration and re-measured —
  still exactly −1 (71 = 20 + 25 + 26; maze_piece_2's fix unaffected). The pre-rebase
  sweep's `open_iters` 2→1 "optimum" evaporated post-calibration (ties at 71;
  margin deltas at noise) — it had been compensating for the registration error
  Wave 2.6 fixed at the root — so the accepted morphology defaults (7/2/2) stand
  unchanged. The named loss: difficult region 15 (true (26,4), places (20,18)),
  top-2 margin **.0002** under bg_distance.
- *Deleted:* `hsv` from `SegMode`; `_hsv_raw` + the mode branch in
  `foreground_mask`; `HsvRange`/`_freeze_hsv_ranges` + the `hsv_ranges` field;
  `border_foreground_fraction` + multipiece's polarity guard (existed only for
  hsv's wrong-side selections — bg_distance can't invert by construction);
  grass's `seg_mode`/`seg_hsv_ranges` registry override; the hsv tests.
  **No template ships seg overrides any more**; a new template needs zero
  segmentation tuning by default.
- *Gate:* ratchet deliberately re-frozen at **71** (20 + 25 + 26) with the user's
  explicit one-time sign-off; baseline.csv re-anchored (grass pieces now score
  under bg_distance). This is the documented exception to "never regress": a
  measured, named, single near-tie traded for method unification.

**Waves 2.5–2.7 fresh-eyes review + fixes (DONE; gate 71 held, singles scores
bit-identical).** A one-pass correctness/duplication/inertia review of
`74f7fc9..8577d09` produced 3 medium + 6 low findings; all nine fixed:

- *Rotation-blind calibration (medium, latent):* `GridCalibration` values are
  fit in the 0° post-crop frame, but maze_puzzle's registry
  `default_rotation` is 180 — preparing there applied the offsets unflipped
  (~(5, 3)px grid error, the maze_piece_2 class of bug re-imported; invisible today
  only because every gate case that uses maze prepares at 0°, but it would
  have bitten the Wave-3 app). Fixed at the root: `geometry.rotate_calibration`
  maps the calibration through the cardinal rotation inside `prepare_template`
  (exact 180° transform, invariance-tested; 90/270 with a fitted calibration
  raise — `register_grid` doesn't transpose the grid, so that mapping doesn't
  exist). The false "(0° for both shipped templates)" comments are gone.
- *Ratchet semantics (medium, instrument):* the gate enforced an undocumented
  singles floor on full runs (vetoing trades the aggregate-first re-spec
  allows) while `--freeze-baseline` skipped it despite its help text. One
  truth now: `gate_verdict` (public) implements aggregate-first — full runs
  gate on total + per-grid floors + anchor, `--singles` runs on the singles
  component — and the report, `--json`, the freeze refusals and
  `tests/test_functional.py` all consume it (the pytest gate no longer
  re-spells the comparisons).
- *Silent seg_mode fallback (medium):* `seg_mode="hsv"`/garbage was accepted
  and silently ran bg_distance (Literal is static-only; a Wave-2.7 hazard for
  stale overrides). `build_matcher_config` now validates mode *values* and
  `get_segmenter` raises on unknown modes, matching `get_backend`/`get_engine`.
- *Latent prepare/search mismatch:* prepare-time cfg fields (grid dims, crop,
  calibration) are baked into `PreparedTemplate`; a differing `find_piece` cfg
  silently did nothing. `prep_key` on the bundle + a guard in `find_piece` now
  raise; the engine cache deliberately keeps full-cfg keying (documented:
  duplicate engines are benign, subset keys risk stale reuse).
- *Inertia/duplication sweep:* geometry docstrings de-staled ("origin (0,0)"
  predates calibration); `ClassicalSegmenter`'s "Wave-1 starting references"
  claim updated (constants since harness-checked); the dead
  `_COARSE_TILTS_ALL` loser branch deleted (sweep verdict comment retains the
  knowledge); geometry gained the vectorized px<->cell primitives and the
  search's `_proximity_map` consumes them (single owner restored, still
  pinned bit-identical); README/FEATURES stale "binary correlation"/"blurred
  binary masks" bullets fixed and the dropped vismatch/AI-matching section
  removed (its config keys now raise).
- *Verified:* ruff clean; pytest 88 passed (10 new tests: calibration
  rotation invariance + maze-value regression, vectorized-accessor parity,
  seg_mode value strictness, prep-key guard); full gate PASS at 71 with
  **bit-identical** singles scores/margins vs pre-fix — the fixes are
  behaviour-neutral on the gate by construction (rotation-0 transforms are
  identity; the grid math refactor is the same float ops).

**Wave 3 — App & CLI (DONE; gate 71 held, matching untouched).** The legacy
1919-line app + 127-tuple callbacks rebuilt as `wcmbot/app/` on the typed
contracts, plus the export CLI and the packaging rewrite:

- *Views (outline-only, per the Wave-2.6 user directive):* `viz.py` gained
  `draw_match_outline` / `match_region_zoom` / `rotate_masked_piece` /
  `render_placement_pair` (rotated piece beside a tight outline-only region
  zoom at a common tile height) / `render_diagnostics` / `render_primary_views`
  (moved here from the pipeline stub) + a single RGB `PIECE_COLORS` palette;
  the legacy shaded `overlay_piece_on_template` (and with it the last
  `rotate_expand` consumer — the helper is deleted, `rotate_expand_matrix` is
  the one leveling spelling) is gone. Grid overlays are drawn *after* match
  outlines, so the margin translation needs zero coordinate bookkeeping.
- *App:* `state.py` (`SolveSession`/`PieceSolve`, `eq=False` identity
  semantics for Gradio change detection; single-piece = batch-of-one — ONE
  rendering path); `views.py` (pure state→image/markdown builders; colour-coded
  results table incl. rotation; lazy per-piece pair cache); `ads.py` (the
  faithfully ported banners, isolated so the E501 exemption covers only ported
  content); `callbacks.py` (streamed batch solve composing
  `iter_region_crops` + `find_piece` for a per-piece error boundary — the
  pipeline stays fail-loud; elapsed time reported per yield; one 10-field
  output contract); `interface.py` (`gr.render` per-piece candidate controls —
  no pre-allocated button pools); `main.py` (`--accessible`, `--gpu` with a
  launch-time fail-fast; no env vars) + root `app.py` HF Spaces shim.
  Dropped per settled decisions: auto-align toggle, seg-mode dropdown, manual
  piece rotation, plotly.
- *Template rotation is 0/180, all templates:* review caught that offering
  90/270 (uncalibrated case) would desynchronize the matcher's lattice from
  the numbered overlay — `register_grid` never transposes (and
  `rotate_calibration` raises at 90/270 for fitted calibrations). The app
  offers half-turns only; a quarter-turned layout means turning the photo.
- *CLI:* `cli/export_grid.py` ports the exporter onto the rebuilt primitives;
  DPI embedded by writing the PNG `pHYs` chunk directly (stdlib struct+zlib),
  killing the Pillow dependency. `--list`, `--rotation`, sizing math verified
  against the legacy output.
- *Packaging/docs:* deps pruned to numpy/opencv-python-headless/gradio
  (Pillow/plotly/onnxruntime/vismatch gone; `rembg`/`gpu` extras;
  requires-python 3.12 for `weakref_slot`); `requirements.txt` = the Spaces
  path; CPU Dockerfile (the CUDA/rembg image served the dropped AI-seg
  default); README/FEATURES/setup.sh/CLAUDE.md rewritten to shipped reality.
- *Review (correctness + inertia subagents) → all findings folded:* the
  confirmed **stale-frame race** (a solve stream outliving a mid-stream
  template/rotation change repainted old-frame placements over the reset)
  "fixed twice over" — `cancels=` on the frame-change events AND
  `render_outputs` pinning a session's views to its stored solved-in frame
  (**superseded in Wave 4**: the browser smoke showed cooperative
  cancellation still leaked a yield; replaced by the stream lock)
  (regression-tested); detection moved inside the solve error boundary;
  match-index clamping single-sourced as `MatchPayload.clamp_index`;
  `DIAGNOSTIC_KEYS`/`render_diagnostics` de-duplicated (the diagnostics panel
  no longer renders-and-discards full placement views); the speculative
  `regions=` seam reverted from `iter_multipiece_payloads` (the app's
  precomputed-regions path keeps it on `iter_region_crops` only); viz
  presentation literals named; stale `puzzle` ruff exclude + local debris
  dropped; Playwright docs softened to the Wave-4 smoke they await.
- *Verified:* ruff clean; pytest 113 passed (new: app state/views/runtime
  suite, export pHYs + sizing, stale-frame + rotation-choice regressions);
  full gate PASS at 71 with the baseline anchor green (app work is
  matching-neutral); live-server smoke; real solves through the callbacks —
  single piece hits the gate-known placement, the 25-piece grid streams 26
  updates in ~6 s. The one bug the smoke caught pre-review (first-yield
  IndexError in the batch summary) is regression-tested.
- *Deferred to Wave 4 (per plan):* Playwright browser smoke; a core-deps-only
  install check for HF CPU. (Both done — see Wave 4.)

**Wave 4 — Verify & tune (DONE; gate 71 held at every step).** Verification
found three real defects that no unit test could see, plus a stack upgrade (user
policy) and one harness-derived tune:

- *Browser smoke → live stale-frame race (the Wave-3 fix did not hold):*
  `tests/test_browser.py` boots exactly what `main` boots
  (`build_app`/`launch_kwargs`) and drives Chromium: page/ad/template load, a
  gate single's frozen truth + `gr.render` candidate cycling + diagnostics,
  the streamed 25-piece batch, and the stream lock. Its first run caught the
  race Wave 3 declared "fixed twice over": Gradio cancellation is cooperative
  — each generator step runs in a non-cancellable worker thread — so a
  cancelled stream's in-flight yield landed ~0.5 s *after* the frame reset,
  leaving an old-frame table stuck under the new rotation (any
  session-rendering event near a stream's end had the same hazard). Fix: a
  running stream owns its session — upload/solve/template/rotation/grid
  controls lock for the stream's lifetime, candidate buttons render inert
  until done, `cancels=` deleted (see the review folds below for the two
  holes the first lock still had). Template/pair images lost the default "Image" chip that covered the
  grid labels.
- *Deployment guards → broken release sync:* `hfsync.yml` resolved the version
  via `import wcmbot`, which since the rebuild pulls numpy/cv2 on a bare
  runner — the next tag push would have failed before reaching HF. Now
  `versioneer.get_version()`; `tests/test_deployment.py` runs the workflow's
  exact command with the runtime deps import-blocked (negative control fails
  the old command) and asserts the app boots + solves without importing
  torch/rembg/onnxruntime. CI: `--extra dev` (not `--all-extras`, which
  installed both onnxruntime flavours), `playwright install --with-deps`, and
  the `core-deps` job (py3.12 + `requirements.txt` + gradio == README
  `sdk_version`, non-browser suite incl. the live gate). The root `app.py`
  shim was also launched from a clean core-deps venv (HTTP 200).
- *Calibrated-lattice grids + print sheet (subagent, reviewed and merged):*
  both the export and the app's numbered overlay drew a uniform rows×cols
  split, not the matcher's lattice — up to 9 template px (≈4.1 mm/2.0 mm at
  66 cm, ~20% of a cell) off; the export docstring's "sub-millimetre" claim
  was wrong. `draw_grid_on_template(image, grid, style)` now draws
  `PreparedTemplate.grid` (`GridRegistration.scaled` after resizing to print
  resolution *first*, so text is crisp), sized in cell units with
  `SCREEN_GRID_STYLE`/`PRINT_GRID_STYLE`. The export adds an `R<row>`/`C<col>`
  label in every cell and `--alpha` template fade (default 0.5, chosen from
  renders at 0.35–1.0: at 0.5 the picture never gets darker than mid-gray, so
  the labels own the dark half of the range while the texture stays
  matchable). `geometry.TEMPLATE_ROTATIONS = (0, 180)` single-sources the
  rotation set; the CLI's leftover 90/270 choices are gone.
- *Latest-stack upgrade (user: "use the latest versions rather than pinning
  to old ones"):* the core-deps job exposed that the unpinned Space resolved
  OpenCV 5 / numpy 2.5 while the lock (and every gate measurement) was on
  4.11 / 1.26 — a first attempt pinned `requirements.txt` to the lock; the
  user redirected to upgrading instead. `uv lock --upgrade` (OpenCV 5.0,
  numpy 2.5.3, gradio 6.27 + `sdk_version`, torch 2.14, ruff 0.16): **gate
  scores identical to 4 dp**. The casualty was text — OpenCV 5 ignores the
  Hershey `putText` thickness, erasing the export's label halo and the app's
  piece-number outlines — so every overlay now draws through `viz.draw_text`
  on the TrueType API (ink-box placement because `getTextSize` returns the em
  line box; digit-height sizing keeps the tuned fractions; dilated-mask halo;
  cached glyph masks; semibold). Side win: pair headers render "—"/"°"
  instead of "??"; sheets render in ~0.5 s. ruff 0.16's formatter forced a
  lambda → `functools.partial` in the fine refine (scores identical). Local
  gotcha: the upgrade's uninstall of `typer-slim` deleted files shared with
  `typer` (gradio then fails to import) — `uv sync --reinstall-package typer`.
- *Tune — 6 MP working-resolution cap:* profiling the HF target found photo
  size, not the search, dominating the tail. `MatcherConfig.max_input_px`
  (`imaging.limit_pixels` in `pipeline.piece_front_end`; multipiece detects
  on a capped copy and maps regions back to full res; its unused mask return
  was dropped). Selection rule fixed before looking: gate ≥ 71 + tabs 45/45;
  no flips, thinnest margin unchanged, affected singles keep margin ≥ .02; of
  those, the largest cap within 10% of the fastest. Sweep: 24–6 MP pass; 4/3
  MP hold 71 but move maze_piece_5 .0196 → .0195/.0194 (fails the rule as written —
  noise, deliberately not amended); 2 MP 70; 1 MP 45 (crowded-grid detection
  collapses). 37.5 MP solve: none 2.29 s/+3.0 GiB → 6 MP 0.48 s/+0.40 GiB
  (4 MP would save only 0.11 s more). 6 MP passes 2/4 px jitter; singles mean
  0.98 → 0.59 s. Anchor re-frozen (grass_piece_6 .2723 → .2503, margin
  .152 → .120; the rest ≤ .0034 incl. the upgrade's 6th-decimal drift).
- *Discoveries:* (1) async UI fixes need a live event loop to verify —
  cooperative cancellation looked airtight in unit tests; (2) "deps pruned"
  is not "deploy verified": two deployment breakages (sync step, OpenCV 5
  text) only surfaced from a bare/unpinned install; (3) the drawn grid and the
  matcher's lattice had silently diverged since Wave 2.6 — any future
  lattice change must flow through `PreparedTemplate.grid` only; (4) phone
  photos are 12–50 MP, the gate's biggest is 37.5 MP — input size, not
  algorithmic cost, set the HF tail latency and memory.
- *Review (correctness + inertia subagents) → all findings folded:*
  correctness found two **live holes in the stream lock**, both reproduced in
  a browser and now pinned by browser tests that fail without the fix:
  (1) Gradio 6 skips `.then` after a failed step, so an upload its image
  preprocessing can't decode left every control disabled until a reload —
  the unlock now also hangs off `.failure`; (2) the previous session's
  candidate buttons stayed live during a new solve — the lock step now clears
  the session, and must be **queued**: a State written by a queue-free event
  does not fire `gr.render` (measured with a DOM-observer ordering test). Also
  folded: dependency **floors** (`opencv-python-headless>=5` — `draw_text`
  needs OpenCV 5's FontFace, and an existing venv would keep 4.x;
  `numpy>=2`, `gradio>=6.27`; requirements.txt mirrors pyproject, enforced by
  a test); a front-end cap test (deleting the cap previously passed
  everything, the anchor included); 0/180 enforced once at
  `prepare_template` + registry load (90/270 branches and tests deleted);
  `GridRegistration.scaled` fixed to the lattice's edge-coordinate convention
  (the half-pixel term belonged to the other convention; ≤ 0.2 mm on print).
  Inertia/duplication: the frame pin (+ `SolveSession.template_id/rotation`)
  deleted as unreachable; `MultipieceRegion.scaled` is the one region-scaling
  spelling (detection + overview); the glyph-mask `lru_cache` removed
  (measured 2 ms/overlay saving) with typed `TextHalo`/`TextPlate` options on
  `draw_text` (the overview's re-derived centring gone); one alpha validator,
  `DEFAULT_DPI`, resize-policy via `imaging.resize`, unused viz parameters
  dropped; `prepare_registered_template` replaces four spellings; stale docs
  (lazy-import claim, speed figures, stage lists, CI step numbers) fixed.
- *User-review follow-ups (gate 71, anchor green):* (1) **export labels**
  size to fit the cell (`viz._cell_label_height`: the two-line block, halo
  included, fills 80% of the binding cell side, from glyph widths measured on
  the actual labels) — 3.2 → 5.1 mm on grass, 3.7 → 5.3 mm on maze; a test
  pins "fills ≥ 70%" (fails at the old size). (2) **HEIC uploads**
  (`pillow-heif`, core dep): `imaging.load_bgr` decodes HEIF by container
  signature; the app registers the Pillow opener (Gradio preprocesses every
  upload with Pillow) and swaps a HEIC upload for a q95 JPEG copy before the
  solve, since Chrome/Firefox cannot preview HEIC. The swap step is the first
  to take the upload as input, so Gradio's preprocessing failure now lands
  there — whose only output shows no error — so its `.failure` reports "Could
  not read the upload" on the session (closing Wave 4's bare-"Error" gap);
  browser tests pin both (negative control: dropping that handler fails).
  (3) **Downscaling vs massive multipiece** (user question): matching already
  never sees a downscaled piece — only detection runs at the cap. Measuring
  the cap on tiled mosaics exposed the real cliff instead: the speck floor was
  0.2% *of the frame*, so a 112-piece photo (each piece ~0.1%) detected
  **zero** pieces at every resolution, uncapped included. Now
  `multipiece._drop_specks` keeps regions ≥ 0.25 × the area-weighted median
  region area (every repo photo: pieces 0.83–1.19×, the one speck 0.002× —
  any floor in [0.01, 0.8] is identical). Mosaic 2×2: 0 → 112/112 detected;
  the cap itself stays (see Open risks for the measured capacity).

**Wave 5 — Grand review (DONE; gate 71 held).** Core, app/deployment and
quality/release audits were reported before one main-agent fix pass; a final
single-model review then drove the last fail-closed and concurrency fixes:

- *Core contracts/correctness:* direct dataclass construction now enforces and
  canonicalizes every config domain (including hash-safe sequence/numpy
  scalars, finite values and bool rejection); `PreparedTemplate` and cached
  representation fields use genuinely immutable bytes-backed arrays, so an
  identity-keyed engine cannot silently go stale. Expanded arbitrary-angle
  rotation uses pixel-centre geometry + outward-rounded extents (negative
  angles included). (A 180° calibration switch to the pixel-index map
  `(x,y) -> (W-1-x,H-1-y)` was reverted in the final audit — see below.)
  Multipiece foreground detection now dispatches through the selected
  segmenter too — explicit `rembg` selection no longer silently runs the
  classical detector.
- *Public/multi-user app boundary:* uploads are capped at 25 MB / 50 MP before
  decode, HEIF preview transcodes are capped to the 6 MP working resolution,
  batches stop at 128 detected regions, errors are logged server-side but
  sanitized in the UI, and interrupted/timed-out streams become a finished
  retry/split-batch error rather than a permanent "Solving" state. All Gradio
  endpoints are private/queue-only; solve work has one global concurrency
  lane, a 180 s deadline and bounded thread/session/queue/cache settings
  (values re-derived in the final audit — see below). Browser tests pin the
  direct-HTTP rejection.
- *Placement review (user follow-up):* the focused-only confirmation was
  reverted. Confirmations accumulate as each piece finishes with no pagination
  or count limit; each candidate switcher and its score/details sit directly
  beneath that piece and remain usable while later pieces solve (see Session
  ownership for what those callbacks may write). The
  matched-region crop has zero decorative border, so both halves display at
  the same scale. The live browser test checks an in-progress candidate change
  and all 25 retained image sources.
- *Deployment/release hygiene:* Docker runs as an unprivileged user over a
  root-owned app tree and a strict allow-list context (host bytecode excluded).
  Wheels carry only the four runtime media assets and load them after
  relocation. HF sync no longer executes a network-fetched installer and
  scopes its token to the push step (its first rewrite pushed the images as
  plain Git blobs, which the Hub rejects — fixed in the final audit). CI now
  enforces
  formatting as well as lint; export DPI, setup examples and stale algorithm
  claims were corrected.
- *Gate fail-closed:* the score anchor now requires a present, exact-coverage,
  duplicate-free, finite baseline; current `ok` scores must be finite even
  when the anchor is deliberately skipped. Missing/invalid baselines are
  accepted only for an explicit full `--freeze-baseline` bootstrap; negative
  jitter is rejected. Contract tests cover each path.
- *Post-review UX and fixture cleanup:* a populated Gradio Image now accepts a
  replacement in one drop. Gradio 6.27 clears the preview and awaits a render
  tick before reading the drop, by which point Chromium has invalidated the
  native DataTransfer; a client shim (`interface.DROP_HANDLING_JS`) saves the
  files synchronously and feeds Gradio's hidden uploader. A native Chromium
  file-drag test proves the preview and solve both change (and fails with the
  shim disabled). `sample_puzzle` is now the descriptive `maze_puzzle`, with singles
  consistently named `maze_piece_N`; untested duplicate/legacy images and
  their obsolete calibration manifest were removed. A deployment contract
  keeps the shipped piece tree exactly equal to the single- and multipiece
  regression corpora.
- *Verified:* `ruff format` + `ruff check` clean; full pytest **196 passed, 1
  skipped** (including Playwright, relocatable-wheel and deployment tests);
  full harness **PASS 71** = 20/20 singles + 25/25 + 26/28 multipiece, tab
  floor and baseline anchor green (mean single 0.58 s; grids 4.7/5.2 s).
- *Final audit folds (single-model review; every item reproduced or measured,
  each new test fails against the pre-fix code):*
  - **Release sync:** the Hub rejects binary files pushed as plain Git blobs,
    whatever their size, so the next tag would have failed. `hfsync.yml` now
    uploads the snapshot with `hf upload --delete "*"` (Xet via PyPI's
    `huggingface_hub`, no install script; `.gitattributes` is always kept);
    a deployment test pins it.
  - **Session eviction:** `state_session_capacity=16` evicts LRU sessions and
    their `gr.render` event handlers — after 17 page loads an earlier
    visitor's Prev/Next failed server-side (`KeyError`). Now 2000 (an idle
    session measured ~110 KB; results are freed by the 15-minute State TTL,
    not eviction). That TTL counts from the last *write*, which clicks never
    made: a queue-free follow-up re-writes the current session (identity
    hash → no re-render), and an already-expired session answers with an
    explicit message instead of blanking the results.
  - **Queue cap:** Gradio's `max_size` counts every waiting event across all
    lanes (ads, lock steps, confirmation renders, clicks), so 3 starved page
    loads behind queued solves. Now 16, with the cache age raised to 1 h so a
    queued upload outlives its worst-case wait (a 28-piece batch caches
    ~25 MB).
  - **Stale session-wide views:** a click read the session at preprocess and
    rendered table/summary/template from it, so one in flight at the final
    yield left "Solving 28/28" stuck. Mid-stream clicks now write only their
    piece; the unlock step redraws the session-wide views from the final
    session. The pair cache is keyed by candidate index and each view reads
    the index once (a racing render could pair one candidate's pixels with
    another's header).
  - **Layout drift (desktop and phone):** the results table grew a row per
    piece above the confirmations, moving them ~1000 px during a 28-piece
    stream (799 px in the regression test's run). Batch mode fixes its height
    (320 px, scrolling); the browser test pins zero drift.
  - **Drop shim:** swallowing the drop left Gradio's drag highlight stuck, and
    a pasted (clipboard-source) image has no file input, so its replacement
    drop only cleared. The shim now re-dispatches a file-less drop through
    Gradio's own handler (clears, selects the upload source, resets the
    highlight) before feeding the saved files; exactly one upload is sent.
    A page-level guard refuses file drags nothing else accepts (e.g. the
    locked upload mid-stream), which a browser would otherwise open in the
    tab. Pinned in Chromium: replacement, pasted-image replacement, drop on
    the empty upload, highlight, refusal while locked. Mobile: drops never
    occur from touch, so phones use Gradio's tap-to-upload path unchanged.
  - **180° calibration:** reverted to the edge map `u -> extent - u`. The
    search places core centres by scaling an index-space point by `ws/pw`,
    so a mirrored placement lands at `extent - s - u` for match scale `s`
    (measured 0.03-0.1 on the maze singles): edge is within `s`, the
    pixel-index map `1 - s` (~1 px) off, skewing the 180° soft prior. The
    e2e test now checks lattice/centre coherence (fails with the index map).
  - **Smaller:** the results table's piece colours never rendered (the theme
    colours `<strong>`; the style now sits on it); Prev/Next are touch-sized
    (40 px, was 26); HEIC uploads transcode at full resolution (the 6 MP copy
    also fed the solve, so batch crops were downscaled); the fixture-corpus
    test compares `git ls-files` (an untracked `.DS_Store` failed it on
    macOS); docs corrected (CLAUDE.md status, FEATURES stream lock, README
    queue/expiry, a `sample`→`maze` rename that hit a verb in `search.py`).
