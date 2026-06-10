# WCMBot — Ground-Up Rebuild

## Context

`wcmbot` is a Gradio app + CV pipeline that, given a photo of a jigsaw piece, finds
its grid cell `(row, col)` and rotation in a puzzle template (36×28 grid; two
registered puzzles: `sample_puzzle`, `grass_puzzle`).

The legacy codebase decayed (`matcher.py` 5072 lines, `app.py` 1919 lines with
127-element callback tuples, env-var tuning, dead config, a bolt-on low-score
fallback, a barely-working AI matcher). We are rebuilding from scratch on branch
`rebuild`: clearer architecture, a re-architected (measured, not guessed) matching
core, and only the features that earn their place — **without regressing the proven
results**. Legacy code lives in `old/` (reference only, never run).

## Non-negotiable gate (ground truth — frozen, never altered)

Enforced by `python -m eval.harness` (exit 0 = pass) and `tests/test_functional.py`
(xfail until Wave 2 wires the pipeline). The hard gate is **correctness,
semantics-free** — ground-truth positions never change; `minimum_*` values in
`eval/data/` are gate thresholds, not ground truth:

- **Singles (20):** exact `(tabs_x, tabs_y, rot, row, col)` — `eval/data/singles.csv`.
- **Multipiece (2 grids, set-match):** `many_pieces.jpg` (25) and
  `difficult_multipiece.jpg` (28), each ≥ 24 correct by 1:1 set-match of placed →
  expected cells — `eval/data/multipiece_expected.json`.
- **Tab floor:** ≥ 12/25 on the tab-checked grid (`minimum_tab_correct`, part of the
  gate verdict). **Goal: ~80%** — the user-flagged weak point.
- **B0 anchor:** absolute per-piece score vs frozen `eval/baseline.csv` is enforced
  **only under `representation == "binary"`** (faithful-reproduction check). Across
  representations, score magnitudes are apples-to-oranges; the
  representation-invariant confidence signal is the **top1-top2 margin** (reported
  per piece).

Priority: **accuracy first; speed reasonable** (reported, not gated).

## Decisions (from requirements grilling)

| Question | Decision |
|---|---|
| Algorithm ambition | Re-architect via **measured bake-off**; ground truth sacred, no regression. |
| Deployment | **HF Spaces (CPU)** must work; local GPU optional (Torch backend, speed only). |
| Heavy subsystems | rembg optional (keep only if harness shows it helps); AI matching (vismatch) **dropped now**, clean pluggable `MatchEngine` seam for later. |
| Templates | Registry-based, abstracted so runtime/arbitrary uploads slot in later. |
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
  geometry.py        # GridRegistration (cell centres, px<->cell), core_side_to_scale
  normalize.py       # piece front-end: corners -> deskew/core_side_px/per-side flat|tab|hole -> tabs
  matching/          # Representation + CorrelationBackend + MatchEngine protocols; search.py (Wave 2)
  pipeline.py        # prepare_template() + find_piece() core; find_piece_in_template() path shell
  multipiece.py      # find_multipiece_regions, iter_region_crops, iter_multipiece_payloads
  viz.py             # grid/piece overlays, multipiece overview (UI-agnostic)
  app/               # Wave 3: interface/callbacks/state/views (typed state; ad banners in views)
  cli/               # Wave 3: export_grid.py
eval/
  harness.py         # the gate runner — sweepable, JSON-able, --tabs-only diagnostic
  baseline.csv       # frozen legacy scores (B0 anchor)
  data/              # frozen ground truth (singles.csv, multipiece_expected.json)
tests/               # test_contracts.py (live pins), test_functional.py (gate, xfail till Wave 2), per-module units
```

### Key contracts (current — signatures still rework freely, no backward compat)

- **`Match`**: `score, rot, scale, tl, br, center, row, col, contours` (`row`/`col`
  1-indexed). `score` is the single ranking value — whether it decomposes (raw +
  grid prior) is decided by the D-axis winner, which adds its own fields.
- **`MatchPayload`**: `template_rgb, template_field, piece_rgb, piece_mask,
  piece_field, matches, tabs_x: int, tabs_y: int, deskew_deg`. Tabs are always
  present (normalize always runs — search needs deskew + `core_side_px` anyway);
  there is no "inference off" state. Viz treats `*_field` as opaque.
- **`MatcherConfig`** (frozen+slots): grid `(cols, rows)`, `crop_x`/`crop_y`
  (symmetric border crop applied **once** by `imaging.crop_border` at template
  load; geometry registers on the cropped image at origin 0), `scale_window`
  (±refine around the corner-derived scale), `rotations`, `tilt_*`,
  `top_match_count`, and the **bake-off axes** `engine` / `normalizer` (Z
  `turning_angle` vs R `harris_rect`) / `representation` (B0/B1/B2) /
  `grid_scoring` (`cells`/`cell_window`/`soft`/`none`) / `backend`, plus
  `segmentation`. Seg overrides go **only** through flat `seg_` keys; unknown keys
  raise. Seg modes: `threshold`/`hsv`/`rembg` (no "auto" — it would imply a
  selector that doesn't exist); `hsv` without ranges raises (never degrades to
  Otsu); `hsv_ranges` are immutable nested tuples.
- **`PieceNorm`**: `deskew_deg` (signed; level via `rotate_expand(piece,
  -deskew)`), `core_side_px` (registration-free; → scale via
  `geometry.core_side_to_scale`), `tabs_x/tabs_y`, `core_corners` (TL,TR,BR,BL),
  `side_profiles` `[top,right,bottom,left]`, `confidence` (diagnostics only,
  **never** a fallback switch). A tab = outward protrusion; holes/flats count 0 —
  matches the frozen ground truth (hence `piece_1` = (0,0)).
- **`PreparedTemplate{rgb, grid}`** (+ derived `.shape`): all template-side work
  (border-crop → cardinal rotation → grid registration) resolved **once** by
  `pipeline.prepare_template(template_bgr, cfg, *, rotation=0)`; representation-
  independent (the engine builds its field from `rgb`). `template_rotation` is a
  boundary arg, not config: singles prepare at 0, multipiece at the registry
  `default_rotation`.
- **Entry points**: array core `find_piece(piece_bgr, prepared, cfg) ->
  MatchPayload`; path shell `find_piece_in_template(piece_path, template_path, *,
  template_rotation=0, matcher_config=None)`; `build_matcher_config(overrides)`;
  `render_primary_views(payload, idx)` (Wave 3).
- **`MatchEngine`**: constructed with the `PreparedTemplate` (`get_engine(cfg,
  prepared)`); builds the template field once; `search(piece_rgb, piece_mask,
  norm, cfg)` takes piece-side inputs only. A future `AIEngine` implements the
  same protocol.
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
- **Foreground detection** → `segmentation.foreground_mask` +
  `border_foreground_fraction` (polarity guard), reused by multipiece.
- **Viz constants** stay module-level in `viz.py` (presentation ≠ config).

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

## The bake-off (Wave 2 — ships ONE combo, deletes the rest)

Axes (all selectable via `MatcherConfig` / `eval.harness --override`):

- **A `normalizer`**: Z `turning_angle` (front-runner) vs R `harris_rect`.
- **B `representation`**: B0 `binary` (reproduce first — anchors the gate) vs B1
  `gray_ccoeff` vs B2 `edge` (targets the low-scoring grass set).
- **C search** (not an axis): single-pass position × 4 cardinals × tight
  scale/tilt refine around the front-end's deterministic estimates;
  coarse-to-fine internal.
- **D `grid_scoring`**: `cells` (sample only the 1008 cell centres) /
  `cell_window` (±tolerance argmax per cell) / `soft` (harness-tuned prior — the
  weight field is added only if D3 wins) / `none` (pure argmax, snap to cell).
  Stress all four against simulated registration/centre jitter, not just clean
  cases.

Protocol: (1) reproduce B0 + front-end + simple grid scorer, confirm the gate;
(2) sweep A×B×D on correctness + tab accuracy + margin + runtime +
jitter-resilience (`--json` per combo); (3) adopt the single best combo, delete the
losers. Torch backend is parity-checked (identical rankings, speed only).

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
- **2 — Bake-off (NEXT, paused for user sign-off):** wire `find_piece`
  (segment → normalize → engine.search), `search.py`, representations, backends;
  **first fix the real-piece front-end gaps found in 1.5 (see Open risks)**; sweep
  the matrix incl. jitter; adopt one combo, delete losers (incl. the watershed-vs-
  contours separation choice); functional xfails turn live; Torch parity.
- **3 — App & CLI:** `app/` (typed state kills the 127-tuple; ad banners in
  `views.py`), `cli/export_grid.py`, rewrite pyproject/docs/Dockerfile
  (vismatch dropped; rembg/torch optional extras, import-safe on HF CPU).
- **4 — Verify & tune:** full harness + pytest + ruff; Gradio/Playwright smoke.
- **5 — Grand review:** fresh-eyes multi-model review of the whole codebase.
- **6 — Post-mortem & polish:** plan-vs-shipped, lessons learned, README/FEATURES.

## Verification

- `python -m eval.harness` — full gate (singles exact, multipiece set-match + tab
  floor, B0 anchor under binary); `--singles` fast subset; `--override key=value`
  (repeatable) + `--json` for bake-off sweeps; `--tabs-only` for
  segment→normalize tab accuracy of **both** normalizers on real pieces (no
  matching pipeline needed).
- `pytest` — contract pins live throughout; functional gate xfail-until-Wave-2.
- `ruff format && ruff check`.
- App smoke (Wave 3+): `python -m wcmbot.app.main`, Playwright upload test.

## Open risks

- **Real-piece tab inference is currently far below the floor** (Wave-1.5
  `--tabs-only` measurement, segment→normalize only): Z 3/45, R 11/45 vs the
  12/25 legacy floor and ~80% goal. Two distinct failure modes confirmed:
  1. **Sample-piece masks are fragmentary** — Otsu-on-gray catches only the dark
     printed stripes, so the "clean mask" foundation doesn't exist yet for that
     set. Remedy is better mask construction (the root-cause insight), e.g.
     background-vs-foreground segmentation rather than global gray threshold.
  2. **Method Z cornering fails even on good masks** (grass set): tab tips win
     the curvature NMS over true corners → garbage quads (deskews of ±30–45° on
     near-level pieces are the tell). Known gaps: no spacing-validity check on
     picked peaks; `_order_quad` ambiguous near 45°.
  This is exactly what 1.5 was meant to surface **before** Wave 2 built on top.
  Per no-fallbacks, the remedy is better edges/corners, not a hedge.
- Grass singles score low under the legacy representation (0.51–0.58 raw) — least
  regression headroom; watch correctness + margin there during the bake-off.
- A new representation could pass singles yet drop a multipiece edge case below
  24 — the harness catches this before adoption.
- rembg/torch extras must import-degrade gracefully (HF CPU).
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
  photos (Z 3/45, R 11/45), with segmentation at fault on the sample set and
  cornering at fault on the grass set. Wave 2 must start by fixing mask
  construction + corner robustness, then run the bake-off.
- Housekeeping: `.python-version` pinned to 3.12 (uv otherwise grabs 3.14, which
  has no onnxruntime wheel).

**Next: Wave 2** — fix the front-end on real pieces, wire the pipeline, run the
bake-off, go green. **Paused for user sign-off.**
