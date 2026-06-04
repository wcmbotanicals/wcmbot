# WCMBot — Ground-Up Rebuild

## Context

`wcmbot` is a Gradio app + CV pipeline that, given a photo of a jigsaw piece, finds
its grid cell `(row, col)` and rotation in a puzzle template (36×28 grid; two
registered puzzles: `sample_puzzle`, `grass_puzzle`).

The codebase has decayed: `matcher.py` is **5072 lines** of incrementally-tuned CV
with scattered env-var knobs, dead constants (`CROP_*`, `RESIZE_RETHRESHOLD`), two
binarizers (one unused), parallel Torch/CPU paths, a convoluted "template clustering"
mask-refinement branch, and a bolt-on "low-score fallback". `app.py` is **1919 lines**,
monolithic, with **127-element return tuples** from every callback (its biggest
fragility). A barely-working AI feature-matcher (`vismatch`/LightGlue) adds a heavy
dependency for little gain. ~15k LOC total, much redundant.

We are rebuilding from scratch: clearer architecture, a re-architected (measured,
not guessed) matching core, and only the features that earn their place — **without
regressing the proven results**.

## Non-negotiable gate (ground truth — frozen, never altered)

The existing functional tests define correctness. The rebuild must meet or beat them:

- **Single pieces (20 cases):** exact match on `(knobs_x, knobs_y, rot, row, col)` for
  all 14 `sample_puzzle` + 6 `grass_puzzle` pieces. Cases are the `BASE_CASES` /
  `GRASS_CASES` tables in `tests/test_matcher_functional.py` (lines 46–72).
- **Multipiece (2 grids):** `many_pieces.jpg` (25) and `difficult_multipiece.jpg` (28) each
  ≥ 24 correct, scored by **1:1 set-match** of placed cells to the (unchanged, frozen) expected
  cell sets — detection order is no longer a correctness lever. Expected cells at lines 74–132.
- **Knob inference:** floor ≥ 12/25 (current), evaluated on the matched pairs. **Goal: push
  toward ≥ 20/25 (~80%)** — the user-flagged weak point.
- **Score no-regression:** per-piece weighted score must not drop below the frozen
  baseline (`tmp/matching_score_table.csv`) beyond a small epsilon.

Priority: **accuracy-first; speed reasonable** (not a hard gate, but report it).

## Decisions (from requirements grilling)

| Question | Decision |
|---|---|
| Algorithm ambition | Re-architect via **measured bake-off**; ground-truth positions are sacred, no regression. |
| Deployment | **HF Spaces (CPU)** must work + **local GPU** as optional accelerated backend. |
| Heavy subsystems | Evidence-driven. **GPU**: keep as optional correlation backend. **rembg**: make optional, keep only if harness shows it helps. **AI matching (vismatch)**: **drop now**, leave a clean pluggable interface for later. |
| Templates | Registry-based, but abstracted so **runtime/arbitrary uploads** slot in cleanly later. |
| Features kept | Multipiece batch, diagnostic panels, auto-align (reworked), `export_template_grid` CLI, **joke ad banners (KEY FEATURE — explicitly kept, ported faithfully incl. Muspan/Schnakenberg/Julia gags + logo data-URI)**. |
| Dropped | AI matching (vismatch), env-var tuning, dead config, template-clustering refinement, bolt-on low-score fallback. |
| No fallbacks (user directive) | One committed method per stage. Runtime dual-paths only with a validated **intrinsic** per-piece selector (not the known answer); otherwise pick the better approach and fix its inputs. Robustness via clean mask-derived edges, not hedging. |
| No grandfathered heuristics (user directive) | **Nothing is sacred except the ground-truth positions.** Every constant/heuristic (grid weight `0.03`, row-cluster `0.6`, `KNOB_WIDTH_FRAC`, blur sizes, thresholds…) is re-derived from first principles or chosen by the harness; old values are only starting references. |

## Target architecture (structure-first)

New package `wcmbot/` (old code moved to `old/` for reference — see Migration).

```
wcmbot/
  __init__.py        # public API re-exports + version
  config.py          # MatcherConfig (slimmed), defaults, build_matcher_config(), CLI/registry merge
  payload.py         # typed Match + MatchPayload dataclasses; format_match_summary()
  templates.py       # TemplateSpec, TemplateRegistry, load_template_registry() (registry abstracted)
  imaging.py         # low-level: load/convert (BGR/RGB), pad, rotate-with-expand, resize helpers
  segmentation.py    # Segmenter protocol; ClassicalSegmenter (HSV/threshold/auto); optional RembgSegmenter
  geometry.py        # grid registration (cell centres w/ crop offsets, non-uniform aspect), px<->cell, knob->scale
  normalize.py       # piece-normalization front-end (bake-off Method Z=Zolver turning-angle [MIT,
                     #   front-runner] vs Method R=Harris+best-rect [reimpl]): mask-derived clean
                     #   boundary -> 4 core corners -> deskew + scale + orientation + per-side
                     #   flat/tab/hole -> knobs_x/knobs_y. Attribution required (see README).
  matching/
    __init__.py      # MatchEngine protocol + registry; chooses representation+backend
    representation.py# Representation protocol: image -> correlation "field" (binary / grayscale-CCOEFF / edges)
    backend.py       # CorrelationBackend protocol: (field, pattern, mask) -> score map; OpenCV + Torch impls
    search.py        # single-pass search: position × 4 cardinals × tight scale/tilt refine; grid scoring (bake-off D1–D4); rank/dedup
  pipeline.py        # find_piece_in_template[_bgr]() orchestration: segment → normalize → search → MatchPayload
  multipiece.py      # piece separation (bake-off: contours vs distance-transform/watershed) + cosmetic ordering + iter_multipiece_payloads()
  viz.py             # grid overlay, piece overlay, diagnostic panels, multipiece overview (UI-agnostic)
  app/
    __init__.py
    main.py          # arg parse + launch
    interface.py     # Gradio layout/components only
    callbacks.py     # event handlers
    state.py         # typed SolveResult / BatchState (kills the 127-tuple)
    views.py         # assemble single + multipiece views from payloads/state
  cli/
    export_grid.py   # export_template_grid CLI
eval/
  harness.py         # runs all ground-truth cases -> accuracy, knob acc, scores, runtime; diff vs baseline
  baseline.csv       # frozen copy of tmp/matching_score_table.csv (the no-regression reference)
  data/              # correct_positions for multipiece (from tmp/correct_positions.txt)
tests/
  test_functional.py # ported ground-truth assertions (the gate) against new API
  test_<module>.py   # focused unit tests per module
```

### Key contracts (fix these first → enables parallel work)

- **`Match`** (per candidate): `score, score_raw, grid_score, rot, scale, knobs_x, knobs_y,
  tl, br, center, row, col, contours`. (Superset of current match dict; `row/col` 1-indexed.)
- **`MatchPayload`**: `template_rgb, template_field, piece_rgb, piece_mask, piece_field,
  matches: list[Match], template_shape, auto_align_deg, knobs_x, knobs_y, knobs_inferred`.
  (Replaces `template_bin`/`piece_bin` with the generic `*_field` chosen by the engine.)
- **`MatcherConfig`** (slimmed ~15 fields): grid `(cols, rows)`, `scale_window`,
  `rotations`, `tilt_search` (degrees+step), `top_match_count`, `grid_center_weight`,
  `engine`/`representation`/`backend` (`opencv`|`torch`), `segmentation` (mode + hsv ranges +
  kernel/iters), `infer_knobs`. **Dropped:** `crop_*`, `resize_rethreshold`,
  `template_cluster*`, `mask_shape_refine`, all `ai_*`, `low_score_*`, `preserve_edges_coarse`,
  env-var plumbing. Coarse-to-fine becomes an internal search detail, not config soup.
- **`Segmenter`**: `mask(image_bgr, cfg) -> uint8 mask {0,1}`.
- **`PieceNormalizer`**: `normalize(piece_bgr, mask, cfg) -> PieceNorm{ deskew_deg, scale, knobs_x,
  knobs_y, core_corners, side_profiles, confidence }`. The single committed front-end: clean
  mask → mask-derived closed boundary contour → core corners → deskew/scale/orientation +
  per-side tab/hole/flat. `confidence` is for **diagnostics/validation only, never a runtime
  fallback switch** (see "No fallbacks" principle).
- **`Representation`**: `template_field(rgb) -> ndarray`, `piece_pattern(rgb, mask) -> ndarray`.
- **`CorrelationBackend`**: `match(field, pattern, mask) -> score_map` (NCC-style); OpenCV & Torch.
- **`MatchEngine`**: ties Representation+Backend+search; future `AIEngine` implements the same
  protocol so feature-matching can be reintroduced without touching `pipeline.py`.
- **Public API preserved** (signatures stable so the app + tests are simple):
  `find_piece_in_template(piece_path, template_path, knobs_x=None, knobs_y=None,
  auto_align=False, infer_knobs=None, template_rotation=None, matcher_config=None) -> MatchPayload`
  plus `find_piece_in_template_bgr(...)`, `build_matcher_config(overrides)`,
  `render_primary_views(payload, idx)`, `format_match_summary(...)`.

## Reference solvers — techniques we borrow

Studied per request: **[Zolver](https://github.com/Kawaboongawa/Zolver)** and
**[ralbertazzi/jigsaw-puzzle-solver](https://github.com/ralbertazzi/jigsaw-puzzle-solver)**
([write-up](https://medium.com/data-science/solving-jigsaw-puzzles-with-python-and-opencv-d775ba730660)).
Both are full **edge-to-edge assembly** solvers — we deliberately **do not** adopt their
matching cores (we match each piece **to the template**, per the explicit constraint). What
*is* highly transferable is their **piece-normalization front-end**, which solves our three
weakest spots (knob inference, deskew, scale) more rigorously than the current heuristics.

Source now read in full (copies in `tmp/Zolver-master`, `tmp/jigsaw-puzzle-solver-master`).
Two concrete, complementary front-end methods for `normalize.py` to bake off:

- **Method Z — Zolver turning-angle signature** (`Img/filters.py::my_find_corner_signature`):
  from the clean external contour (`findContours RETR_EXTERNAL, CHAIN_APPROX_NONE`) compute a
  **curvature signature** — consecutive-point heading `atan2(-dy,dx)`, unwrap, `np.diff`, box-
  smooth `[0.33]*5` then Gaussian (sigma swept 5→15 until no side is UNDEFINED); detect peaks on
  the signature and its negative (`peak_detect.detect_peaks`, mph=0.3·max); then pick the 4
  boundary points that split the curve into 4 spacing-valid segments, scored by chord-distance
  (`flat/indent/outdent_score`). Each side is typed **BORDER(flat)/HOLE/HEAD(tab)** by peak
  count (`type_peak`). One holistic pass → corners **and** per-side type. **MIT-licensed.**
- **Method R — ralbertazzi Harris + best-rect** (`side_extractor.py::process_piece`): grayscale →
  `medianBlur(5)` → `threshold(130)` → square-canvas extract → largest connected component;
  `cornerHarris(blockSize=5, ksize=5, k=0.04)` on a 0.5-downscale → `get_corners`
  (max-filter, score≥0.2·max, minmax≥100); `get_best_fitting_rect_coords` (recursive depth-2
  search, `perp_angle_thresh≈30`, score = **area × Gaussian(rectangularness)**) → 4 core corners;
  deskew by the first-edge angle; **edge map = `gray − erode(gray, 3×3)`** (erosion-difference);
  assign edge pixels to the 4 corner-lines (`shape_classification`, distance + hysteresis); per-
  side **in/out** via **barycentre signed-distance half-plane** (`compute_inout`). **No LICENSE
  file → treat as all-rights-reserved: reimplement the idea from the public write-up, do NOT
  copy its code.**

**Both corroborate the root-cause fix:** geometry comes from a **clean mask boundary** —
Zolver fills holes + external contour; ralbertazzi uses the **erosion-difference** of the mask —
never Canny-on-raw. For us, classifying all 4 sides flat/tab/hole yields `knobs_x` (non-flat
count on the left+right sides) and `knobs_y` (top+bottom), plus deskew (corner angle) and scale
(corner spacing ≈ one grid cell) — the deterministic normalization that replaces our heuristics.

**Root-cause insight for our weak knob detection (matches the user's hypothesis):** both
solvers derive geometry from a **clean closed contour of the segmentation _mask_** — never
from Canny on the raw piece photo. Canny-on-raw fires on the *printed picture content* and
drowns the true silhouette, which is almost certainly why our current knob detection is poor.
**Fix:** build the boundary from the mask via a **morphological gradient / erosion-difference**
after `threshold → medianBlur → close(link broken edges) → largest-component → contour-smooth`.
That clean, closed boundary is the foundation that makes corner detection and tab/hole
turning-angle classification reliable — so we invest here instead of bolting on a fallback.

## No-fallbacks principle (user directive)

**An approach is either better or worse — we ship the better one, singular.** No A/B runtime
hedging, no "low-score fallback", no "try X then Y". This kills the current code's bolt-on
recovery pass and forbids the A0/A1 dual-path I previously sketched. A runtime dual-path is
allowed *only if all three hold*: (i) the bake-off produces **verifiable examples** where each
approach wins, (ii) we **understand why**, and (iii) there is an **intrinsic per-piece selector**
— a signal computable at runtime *without* the known answer — that we validate on held-out
pieces. Until that bar is met (we expect it won't need to be), every stage ships exactly one
method. Robustness comes from fixing the inputs (clean mask-derived edges), not from hedging.

The bake-off below is a **dev-time selector** that uses the gate to choose the single method to
ship — that is method *selection*, not a shipped oracle, and is fully consistent with the above.

## Algorithm re-architecture (the bake-off)

We re-architect two stages, keeping the match-to-template paradigm; each ships **one** winner.

**A. Normalization front-end** (`normalize.py`) — **committed** to corner/contour-based
   normalization, made reliable by mask-derived clean edges. The bake-off picks the single
   cornering method: **Method Z** (Zolver turning-angle signature — *front-runner*: MIT-licensed,
   and yields corners + per-side flat/tab/hole in one pass) vs **Method R** (Harris + best-fitting-
   rectangle — reimplemented from the public write-up, no copied code). Output: **deskew**
   (replaces Hough auto-align), **scale** (core side ≈ one grid cell — collapses the 11-wide
   scale sweep to a tight ±refine), **cardinal orientation**, and **per-side flat/tab/hole →
   `knobs_x/knobs_y`** (non-flat count on left+right vs top+bottom). This is the principled
   replacement for the fill-ratio knob heuristic. *No fill-ratio fallback ships.* If neither
   method clears the gate, the remedy is better edge construction (the root-cause fix), not a
   fallback — we'd revisit with data before shipping.

**B. Correlation representation** (swap behind `Representation`; bake-off picks the single
   winner, then the loser is deleted):
   - (B0) **binary median-threshold** — current baseline, reproduced first to anchor the gate.
   - (B1) **normalized grayscale `TM_CCOEFF_NORMED`** — mean-subtracted, illumination-robust.
   - (B2) **edge/gradient-magnitude correlation** — illumination-invariant, structure-focused
     (targets the low-scoring grass set).

**C. Unified search** over `position × rotation(4 cardinals) × tight scale/tilt refine`. With
   the front-end supplying scale/tilt/knobs deterministically, the search is small, single-pass,
   and coherent (coarse-to-fine pyramid internal for speed). No recovery pass.

**D. Grid scoring** (`search.py`; **prototype, not committed** — no grandfathered `0.03`). How
   the known 36×28 grid informs placement, bake-off candidates:
   - (D1) **grid as search space** — sample the correlation map only at the 1008 cell centres
     (aligned to the piece core centre), argmax → `(row,col)`. Elegant, weight-free *if robust*.
   - (D2) **cell-windowed argmax** — take the correlation max within a small ±tolerance window
     around each cell centre. Directly hedges the user's concern: **grid non-squareness,
     template-registration defects, and core-centre detection error** (lets the true centre
     deviate slightly from the ideal cell centre).
   - (D3) **soft prior, harness-tuned** — free-position peak + a grid-alignment bonus whose
     weight the harness chooses (not `0.03`).
   - (D4) **no prior** — pure-correlation argmax, snap to nearest cell (baseline to test if the
     prior even helps).
   **Resilience is an explicit scoring criterion**: the harness stresses D1–D4 against simulated
   registration/centre jitter, not just the clean cases.

**Bake-off protocol:** (1) reproduce B0 + new front-end + a simple grid scorer; confirm the gate
(20/20 exact, multipiece ≥24/≥24, no score regression); (2) measure cornering (Z vs R) × repr
(B0/B1/B2) × grid-scoring (D1–D4) on all 20 singles + both multipiece grids + **knob accuracy** +
runtime **+ jitter-resilience**; (3) **adopt the single best combination, delete the rest.**
Acceptance: meets the gate and improves accuracy (esp. knobs toward ~80%) without per-piece score
regression vs `baseline.csv`. GPU `Torch` backend is a drop-in correlation primitive (speed only —
rankings identical to OpenCV).

Note (user nuance — "edge detection may matter less in better algos"): if a strong
representation (B1/B2) makes placement robust, the front-end's knob precision needs only to be
good enough for correct scale; the harness tells us how precise it must actually be, and we
size the corner/turning-angle work to that evidence rather than gold-plating it.

## What we port vs rewrite (default = rewrite from scratch)

- **Port as data, not code:** `media/templates/templates.json`, ground-truth case tables,
  `tmp/correct_positions.txt`, `tmp/matching_score_table.csv` → `eval/`.
- **Rewrite cleanly, reusing only the math:** the core-side ≈ one-cell relation the front-end
  uses for scale; grid-overlay label geometry and piece-overlay alpha compositing in `viz.py`
  (fiddly — reuse the logic, retype it).
- **NOT grandfathered — open for redesign (old values are starting references only):** the
  grid-proximity weight (`0.03` → bake-off axis D); the multipiece row-clustering threshold
  (`median(h)*0.6` → ordering only, now cosmetic); the `KNOB_WIDTH_FRAC` scale-window (→ replaced
  by deterministic corner-derived scale). No constant ships unless re-derived or harness-justified.
- **Port faithfully (kept feature):** the **joke ad banners** (`get_random_ad`,
  Muspan/Schnakenberg/Julia gags, Muspan logo data-URI) into `app/views.py` as a small
  self-contained module — behaviour preserved, just relocated out of the monolith.
- **Attribution & licensing (user directive):** add an **Acknowledgments** section to `README.md`
  crediting [Zolver](https://github.com/Kawaboongawa/Zolver) (MIT) and
  [ralbertazzi/jigsaw-puzzle-solver](https://github.com/ralbertazzi/jigsaw-puzzle-solver) +
  its [write-up](https://medium.com/data-science/solving-jigsaw-puzzles-with-python-and-opencv-d775ba730660).
  If Method Z code is adapted, retain Zolver's **MIT copyright notice** in `normalize.py`'s
  header (MIT is compatible with our GPL-3.0). Method R is **reimplemented from scratch** (its
  repo has no license) — credit the blog, copy no code. The vendored repos in `tmp/` are
  study-only and are **not committed** (they'd land in `old/`/ignored, not the new tree).
- **Keep assets/build infra in place:** `media/`, `LICENSE`, `versioneer.py`/`_version.py`,
  `.gitignore`, `AGENTS.md`, `.env.example`.
- **Rewrite:** `pyproject.toml` (drop `vismatch`; make `rembg`/`torch` optional extras),
  `README.md`, `FEATURES.md`, `Dockerfile`, `requirements.txt`.

## Parallelization plan (subagent waves)

Contracts above are fixed in Wave 0 so later waves run in parallel against stable interfaces.

- **Wave 0 — Scaffold & gate (sequential, orchestrator):** create branch; move old code to
  `old/`; create package skeleton; write `payload.py`, `config.py`, `templates.py`,
  `imaging.py`, the `MatchEngine`/`Representation`/`Backend`/`Segmenter` protocol stubs; build
  **`eval/harness.py` + frozen baseline** so the gate exists before any algorithm work.
- **Wave 1 — Independent modules (parallel agents):**
  - A: `segmentation.py` — clean mask (threshold/HSV + medianBlur + close-to-link-edges +
    largest-component + contour-smooth) + **mask-derived boundary** helper + optional rembg + tests.
  - B: `geometry.py` (grid registration: cell centres w/ crop offsets + non-uniform aspect,
    px<->cell, core-side→scale) + tests.
  - C: `viz.py` (overlays, diagnostics, overview) + tests.
  - D: `multipiece.py` — piece separation **bake-off** (contours vs distance-transform/watershed
    for crowded `difficult_multipiece`) + cosmetic ordering + **set-match scorer** in the harness.
  - E: `normalize.py` — corner/contour front-end. Prototype **Method Z** (Zolver turning-angle,
    MIT) and **Method R** (Harris+best-rect, reimplemented) behind one interface; corners →
    deskew/scale/orientation + per-side flat/tab/hole → knobs. Tests vs the 20 singles' known knobs.
- **Wave 2 — Bake-off (parallel prototyping, orchestrator integrates → ships ONE combo):**
  cornering (Z vs R) × representation (B0/B1/B2) × grid-scoring (D1 grid-as-space / D2 cell-window /
  D3 soft-tuned / D4 none) behind the protocols; `search.py` single-pass (position × 4 cardinals ×
  tight refine). Run the harness over the matrix **including jitter-resilience** (registration /
  core-centre noise), **adopt the single best combo, delete the losers** (and unused method code).
  GPU backend parity-checked here.
- **Wave 3 — App & CLI (parallel agents):** `app/` (interface/callbacks/state/views — typed
  state replaces the 127-tuple; **ad banners ported into `views.py`**), `cli/export_grid.py`,
  rewrite `pyproject`/docs.
- **Wave 4 — Verify & tune (orchestrator):** full harness + pytest + ruff; tune to meet/beat
  gate; Gradio smoke test.

## Migration step (Wave 0 detail)

1. `git checkout copilot/add-ai-matching-method && git checkout -b rebuild`.
2. `git mv` into `old/`: `app.py`, `wcmbot/`, `export_template_grid.py`, `tests/`,
   `examples/`, `_will/`, `local/`, `tmp/` scripts, `bench_matcher.py`. Leave `media/`,
   build infra, `AGENTS.md` in place. Copy the four ground-truth/data files into `eval/`.
3. The vendored reference repos (`tmp/Zolver-master`, `tmp/jigsaw-puzzle-solver-master`) are
   **study-only**: do not commit them (gitignore or delete). We reimplement; we do not vendor —
   attribution lives in `README.md` (Zolver MIT notice retained in `normalize.py` if Method Z code
   is adapted).
4. Scaffold the new tree. Confirm `old/` still imports in isolation (reference only; not run).

## Verification

- **Gate:** `python -m eval.harness` → table of (expected vs got) per piece, knob accuracy,
  per-piece score vs `baseline.csv`, runtimes, and jitter-resilience. Must show 20/20 singles
  exact, multipiece ≥24/≥24 by **set-match**, knobs ≥ baseline (target ~80%), no score regression.
- **Tests:** `pytest tests/test_functional.py -v` (ground-truth assertions) + per-module units.
- **Lint/format:** `ruff format && ruff check` (per `AGENTS.md`).
- **App smoke:** launch Gradio (`python -m wcmbot.app.main`), one Playwright test: upload
  `piece_1.jpg`, confirm a Row/Col result renders.
- **CPU + GPU:** harness on CPU (HF parity) and, where available, Torch backend producing
  identical rankings.

## Open risks

- Grass set scores are low (0.51–0.58) — least headroom before regression; bake-off must
  watch these closely.
- A new representation could pass singles but shift a multipiece edge case below 24 — harness
  catches this before adoption.
- rembg/torch as optional extras must degrade gracefully when absent (HF CPU import safety).
- Corner/contour normalization can be noisy on photographed pieces with large tabs or occlusion.
  Per the no-fallbacks directive the remedy is **better edge construction** (mask-derived clean
  boundary, close-to-link, contour smoothing — the root-cause insight), not a runtime fallback.
  The gate is the safety net: nothing ships until the harness confirms 20/20 + multipiece +
  no score regression. If it can't clear the gate, we stop and revisit the approach with data
  before shipping — we do not bolt on the old heuristic.

---

## STATUS LOG

### Wave 0 — DONE (branch `rebuild`, pushed to `origin/rebuild`)

Implemented and verified (ruff clean; `pytest` = 13 passed, 22 xfailed; harness runs
end-to-end against stubs):

- **Branch + migration:** `rebuild` cut from `copilot/add-ai-matching-method`; legacy code
  `git mv`'d into `old/` (history preserved): `app.py`, `wcmbot/`, `tests/`, `examples/`,
  `export_template_grid.py`. Untracked scratch (`_will/`, `local/`) moved too. `old/` is
  reference-only (its imports are intentionally broken; not run, ruff-excluded).
- **New package contracts (frozen for parallel waves):** `payload.py` (typed `Match` /
  `MatchPayload` — no more `list[dict]`), `config.py` (slimmed `MatcherConfig` +
  `SegmentationConfig`; legacy soup dropped; unknown keys raise), `templates.py`, `imaging.py`,
  plus Protocol stubs: `segmentation.py`, `geometry.py`, `normalize.py` (+ `PieceNorm`),
  `viz.py`, `multipiece.py` (typed `MultipieceRegion`), `matching/{representation,backend,search}`,
  `pipeline.py` (stable public API: `find_piece_in_template[_bgr]`, `render_primary_views`).
- **Gate built first:** `eval/harness.py` runs all 20 singles + 2 multipiece grids; reports
  exact accuracy, set-match, knob accuracy, confidence margin, runtime. `tests/test_contracts.py`
  (13 live tests pin the Wave-0 interfaces) + `tests/test_functional.py` (the gate, xfails until
  Wave 2 wires the pipeline).
- **Attribution:** README Acknowledgments added (Zolver MIT, ralbertazzi write-up); Zolver MIT
  notice to be retained in `normalize.py` header when Method Z is adapted (Wave 1 E).

### Wave-0 deviations & amendments to the plan (read before Wave 1/2)

1. **Frozen baseline did NOT exist (plan assumed it did).** `tmp/matching_score_table.csv` and
   `tmp/correct_positions.txt` were never in the repo. The baseline was **regenerated from the
   legacy matcher before migration** and frozen at `eval/baseline.csv` (20/20 singles exact;
   `many_pieces` 24/25, `difficult_multipiece` 24/28 by set-match). Ground-truth tables ported to
   `eval/data/{singles.csv,multipiece_expected.json}` as data. ⇒ *Plan wording "port
   tmp/matching_score_table.csv" is obsolete; the file is generated, not ported.*

2. **Score no-regression semantics fixed (user concern i).** Absolute top-1 score is
   representation- AND pipeline-specific, so "new.score vs legacy.score" is apples-to-oranges
   once the bake-off swaps B0→B1/B2 or changes grid scoring — it would manufacture phantom
   regressions and mask real ones. **New gate design:** the *hard* gate is correctness
   (exact singles + set-match multipiece + knob accuracy) — semantics-free. Absolute score vs
   `baseline.csv` is demoted to a **B0 reproduction anchor**, enforced *only when
   `cfg.representation == "binary"`*. The durable, representation-invariant confidence signal is
   the **top1-top2 margin**, reported per piece. ⇒ *Supersedes the plan's flat "no score
   regression vs baseline beyond epsilon"; the Wave-2 bake-off must compare combos on
   correctness + knobs + margin + jitter-resilience, NOT absolute score.*

3. **`MatcherConfig.crop_x/crop_y` retained but re-scoped.** The plan says "drop `crop_*`", but
   the public API (`find_piece_in_template`) has no other channel to pass per-template grid
   offsets. They're kept as **grid-registration offsets** consumed by `geometry.register_grid`
   (NOT the legacy template-border-crop preprocessing). `templates.json` grass overrides were
   remapped to the slimmed schema (`seg_mode`/`seg_hsv_ranges`); all other legacy overrides
   dropped.

4. **`MatchEngine.search` signature note for Wave 2.** `pipeline` must build the
   `GridRegistration` (via `geometry.register_grid(template_shape, cfg)`) and pass it into the
   engine, since the engine needs grid geometry for D-axis scoring. (Current `ClassicalEngine`
   takes `grid` in its constructor — fine.)

5. **`PieceNorm.scale` vs measured size (Wave 1 E / Wave 2 friction — DECIDE EARLY).**
   `normalize(piece_bgr, mask, cfg)` has no `GridRegistration`, so it cannot compute the absolute
   piece→template scale factor (that needs the template cell size). Recommendation: have
   `normalize` populate a measured **`core_side_px`** on `PieceNorm` and let Wave-2 search convert
   it via `geometry.core_side_to_scale(reg)`; keep `PieceNorm.scale` as a placeholder/relative
   estimate. `PieceNorm` lives in `normalize.py`, so adding `core_side_px` is non-breaking.

6. **Functional test is xfail-until-implemented**, not skipped — assertions go live automatically
   when Wave 2 lands. Legacy mask-helper unit tests (`_fill_mask_holes`, `_mask_by_gradient`, …)
   were NOT ported — they tested legacy internals that no longer exist.

### Pending before Wave 1 (user-requested)

- **(ii) Inertia review — NOT YET DONE.** User asked for a *review subagent* to audit the new
  scaffold + contracts for places where legacy patterns were reused "out of inertia" when a
  better modern alternative exists. **Run this as the FIRST step of the next session** (read-only
  review of `wcmbot/` contracts + `eval/harness.py` + the port-vs-rewrite choices), fold its
  findings into the contracts, *then* launch the Wave-1 parallel agents (A segmentation,
  B geometry, C viz, D multipiece, E normalize). One self-flagged candidate already: the
  `config.build_matcher_config` "segmentation accepts dict OR SegmentationConfig" dual path is
  mild hedging — consider collapsing to one form.

- **Wave 1 dependency reality:** the five modules are not fully independent — E (normalize)
  consumes A (`segmentation.mask_boundary`) and B (`geometry.core_side_to_scale`); D (multipiece)
  consumes A. Mitigation for parallelism: agents code against the **published contracts** and
  unit-test in isolation with synthetic fixtures (E: synthetic masks with known tab/hole counts;
  D: synthetic multi-blob masks). Real cross-module data flow is wired at Wave-2 integration.
