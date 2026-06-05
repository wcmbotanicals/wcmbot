# WCMBot — Ground-Up Rebuild

## Context

`wcmbot` is a Gradio app + CV pipeline that, given a photo of a jigsaw piece, finds
its grid cell `(row, col)` and rotation in a puzzle template (36×28 grid; two
registered puzzles: `sample_puzzle`, `grass_puzzle`).

The codebase has decayed: `matcher.py` is **5072 lines** of incrementally-tuned CV
with scattered env-var tuning, dead constants (`CROP_*`, `RESIZE_RETHRESHOLD`), two
binarizers (one unused), parallel Torch/CPU paths, a convoluted "template clustering"
mask-refinement branch, and a bolt-on "low-score fallback". `app.py` is **1919 lines**,
monolithic, with **127-element return tuples** from every callback (its biggest
fragility). A barely-working AI feature-matcher (`vismatch`/LightGlue) adds a heavy
dependency for little gain. ~15k LOC total, much redundant.

We are rebuilding from scratch: clearer architecture, a re-architected (measured,
not guessed) matching core, and only the features that earn their place — **without
regressing the proven results**.

## Non-negotiable gate (ground truth — frozen, never altered)

The existing functional tests define correctness. The rebuild must meet or beat them.
The **hard gate is correctness — semantics-free** (ground-truth positions never change):

- **Single pieces (20 cases):** exact match on `(tabs_x, tabs_y, rot, row, col)` for
  all 14 `sample_puzzle` + 6 `grass_puzzle` pieces. Cases are the `BASE_CASES` /
  `GRASS_CASES` tables in `tests/test_matcher_functional.py` (lines 46–72), ported to
  `eval/data/singles.csv`.
- **Multipiece (2 grids):** `many_pieces.jpg` (25) and `difficult_multipiece.jpg` (28) each
  ≥ 24 correct, scored by **1:1 set-match** of placed cells to the (unchanged, frozen) expected
  cell sets — detection order is no longer a correctness lever. Expected cells ported to
  `eval/data/multipiece_expected.json`.
- **Tab inference:** floor ≥ 12/25 (current), evaluated on the matched pairs. **Goal: push
  toward ≥ 20/25 (~80%)** — the user-flagged weak point.

Absolute score is **not** part of the hard gate. Top-1 score magnitude is representation- and
pipeline-specific, so "new.score vs legacy.score" is apples-to-oranges once the bake-off swaps
representations or grid scoring — comparing them would manufacture phantom regressions and mask
real ones. Instead:

- **B0 reproduction anchor:** absolute per-piece score vs the frozen `eval/baseline.csv` is
  enforced **only when `cfg.representation == "binary"`** (the faithful-reproduction check); for
  other representations it is reported for context only.
- **Durable confidence signal:** the **top1-top2 margin** is representation-invariant and is
  reported per piece — a correct placement that wins by a healthy margin is robust regardless of
  absolute scale.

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
| No grandfathered heuristics (user directive) | **Nothing is sacred except the ground-truth positions.** Every constant/heuristic (grid weight `0.03`, row-cluster `0.6`, `TAB_WIDTH_FRAC`, blur sizes, thresholds…) is re-derived from first principles or chosen by the harness; old values are only starting references. |

## Target architecture (structure-first)

New package `wcmbot/` (old code moved to `old/` for reference — see Migration).

```
wcmbot/
  __init__.py        # public API re-exports + version
  config.py          # MatcherConfig (slimmed, frozen+slots), Literal enums, build_matcher_config(), CLI/registry merge
  payload.py         # typed Match + MatchPayload dataclasses; format_match_summary()
  templates.py       # TemplateSpec, TemplateRegistry, load_template_registry(), config_for_spec() (sole registry->config builder)
  imaging.py         # low-level: load/convert (BGR/RGB), pad, rotate-with-expand, resize, crop_border (template margin)
  segmentation.py    # Segmenter protocol; ClassicalSegmenter (HSV/threshold/auto); optional RembgSegmenter
  geometry.py        # grid registration (cell centres on the already-cropped template, non-uniform aspect), px<->cell, core_side->scale
  normalize.py       # piece-normalization front-end (bake-off Method Z=Zolver turning-angle [MIT,
                     #   front-runner] vs Method R=Harris+best-rect [reimpl]): mask-derived clean
                     #   boundary -> 4 core corners -> deskew + scale + orientation + per-side
                     #   flat/tab/hole -> tabs_x/tabs_y. Attribution required (see README).
  matching/
    __init__.py      # MatchEngine protocol + registry; chooses representation+backend
    representation.py# Representation protocol: image -> correlation "field" (binary / grayscale-CCOEFF / edges)
    backend.py       # CorrelationBackend protocol: (field, pattern, mask) -> score map; OpenCV + Torch impls
    search.py        # single-pass search: position × 4 cardinals × tight scale/tilt refine; grid scoring (bake-off D1–D4); rank/dedup
  pipeline.py        # find_piece_in_template[_bgr]() orchestration: load+border-crop template → segment → normalize → search → MatchPayload
  multipiece.py      # piece separation (bake-off) + iter_multipiece_payloads() — SOLE owner of multipiece crop+solve (in-mem BGR, no temp files)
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
  harness.py         # runs all ground-truth cases -> accuracy, tab acc, top1-top2 margin, runtime; B0 score anchor vs baseline
  baseline.csv       # legacy scores frozen pre-migration (the B0 reproduction anchor)
  data/              # ground truth as data: singles.csv + multipiece_expected.json (+ multipiece baseline)
tests/
  test_functional.py # ported ground-truth assertions (the gate) against new API; xfail until Wave 2 wires the pipeline
  test_contracts.py  # live unit tests pinning the Wave-0 interfaces (config/templates/imaging/payload)
  test_<module>.py   # focused unit tests per module (added by later waves)
```

### Key contracts (fixed — later waves build against these)

- **`Match`** (per candidate): `score, score_raw, grid_score, rot, scale, tl, br, center,
  row, col, contours`. (`row/col` 1-indexed.) Tab counts are a per-*piece* property, not
  per-placement — every candidate for a piece shares the same tabs — so they live on
  `MatchPayload`, **not** on `Match`.
- **`MatchPayload`**: `template_rgb, template_field, piece_rgb, piece_mask, piece_field,
  matches: list[Match], template_shape, auto_align_deg, tabs_x, tabs_y, tabs_inferred`.
  (Replaces `template_bin`/`piece_bin` with the generic `*_field` chosen by the engine. Viz/
  diagnostics consume `piece_rgb`/`piece_mask` for overlays and treat `*_field` as opaque, so a
  representation swap doesn't break the panels.)
- **`MatcherConfig`** (slimmed, `frozen=True, slots=True`): grid `(cols, rows)`, **`crop_x`/
  `crop_y`** (a **symmetric template-border crop**, px per side — the grass template's
  non-puzzle frame, e.g. 5/7; applied **once at template load** by `imaging.crop_border` in
  `pipeline`, before the correlation field, stored RGB, and grid registration, so it is baked
  into the cropped template and never threads through downstream as a parameter; `geometry`
  registers on the already-cropped image at origin 0; `sample_puzzle` = 0/0), `scale_window`, `rotations`, `tilt_*`,
  `top_match_count`, `grid_center_weight`, `engine`/`representation`/`backend` (`Literal`-typed
  closed enums), `torch_device`, `segmentation` (`SegmentationConfig`), `infer_tabs`.
  Segmentation is overridden **only** through flat `seg_`-prefixed keys (a single override
  channel — no dict/`SegmentationConfig` dual path); unknown keys raise. **Dropped:**
  `resize_rethreshold`, `template_cluster*`, `mask_shape_refine`, all `ai_*`, `low_score_*`,
  `preserve_edges_coarse`, env-var plumbing. Coarse-to-fine is an internal search detail.
- **`Segmenter`**: `mask(image_bgr, cfg) -> uint8 mask {0,1}`; plus a `mask_boundary(mask01)`
  helper (erosion-difference clean boundary — the edge map that replaces Canny-on-raw).
- **`PieceNormalizer`**: `normalize(piece_bgr, mask, cfg) -> PieceNorm{ deskew_deg, core_side_px,
  tabs_x, tabs_y, core_corners, side_profiles, scale, confidence, orientation_deg }`. The
  single committed front-end: clean mask → mask-derived closed boundary → core corners →
  deskew/orientation + per-side tab/hole/flat. Because `normalize` has no `GridRegistration` it
  **cannot** compute the absolute piece→template scale; it reports the registration-free
  **`core_side_px`**, which Wave-2 search converts via `geometry.core_side_to_scale(core_side_px,
  reg)`. `PieceNorm.scale` is only a relative placeholder. `confidence` is for
  **diagnostics/validation only, never a runtime fallback switch** (see "No fallbacks").
- **`Representation`**: `template_field(rgb) -> ndarray`, `piece_pattern(rgb, mask) -> (pattern, mask)`.
- **`CorrelationBackend`**: `match(field, pattern, mask) -> score_map` (NCC-style); OpenCV & Torch.
- **`MatchEngine`**: ties Representation+Backend+search. It is **constructed with the
  `PreparedTemplate`** it matches against: `get_engine(cfg, prepared)`. The engine builds its
  template-side correlation **field once** from `prepared.rgb` (via its Representation) and keeps
  `prepared.grid` for D-axis scoring, so `search(piece_rgb, piece_mask, norm, cfg)` takes only
  piece-side inputs — no `template_field`, no grid. A future `AIEngine` implements the same protocol,
  so feature-matching can be reintroduced without touching `pipeline.py`.
- **`PreparedTemplate` + `prepare_template` (functional core / imperative shell).** Disk IO lives
  only at the edges; the matching core takes arrays. `pipeline.prepare_template(template_bgr, cfg, *,
  rotation=0)` resolves all template-side, piece-independent work **once** — border-crop
  (`crop_x`/`crop_y`) → cardinal rotation → grid registration — into a `PreparedTemplate{rgb, grid,
  shape}`. It is **representation-independent** (the field is engine-owned), so the Wave-2 bake-off
  prepares the template once total. This kills the per-region template reload/recrop/rerotate the
  multipiece loop used to pay, and is why `template_rotation` is a `prepare_template` arg resolved at
  the boundary, not a per-match param (singles prepare at 0, multipiece at `default_rotation`).
- **Public API — signatures aggressively reworked with no interest in backward
  compatibility.** Nothing is preserved for legacy callers' sake (the legacy app
  lives in `old/`); names/signatures change freely whenever the rebuild is cleaner
  for it. The entry points are the **array core** `find_piece(piece_bgr, prepared, cfg) ->
  MatchPayload` + `prepare_template(template_bgr, cfg, *, rotation=0) -> PreparedTemplate`, with a
  thin path **convenience shell** `find_piece_in_template(piece_path, template_path, *,
  template_rotation=0, matcher_config=None)` (loads both + prepares + matches) for CLI/one-off use —
  plus `build_matcher_config(overrides)`, `render_primary_views(payload, idx)`,
  `format_match_summary(...)`. These keep evolving (e.g. `knobs`→`tabs` renamed wholesale; the
  inertia review **deleted** the preserved-API `tabs_x`/`tabs_y`/`auto_align`/`infer_tabs` params and
  renamed `MatchPayload.auto_align_deg`→`deskew_deg`; the array-core refactor **dropped
  `find_piece_in_template_bgr`** — the path/array split collapsed once the template became a prepared
  array bundle).

### Ownership boundaries (single source of truth — so parallel agents don't re-duplicate)

Each piece of logic lives in exactly one place; consumers call it, never re-implement it.

- **Multipiece crop + per-piece solve** → `multipiece.iter_multipiece_payloads(image_bgr, prepared,
  cfg)` only. The caller prepares the template **once** (`prepare_template`); this crops each region
  from the in-memory BGR array and solves via `find_piece` against that prepared bundle (no temp-file
  round-trips, no per-region template reload). The pad constants (`PAD_FRACTION`/`PAD_MIN_PX`) and the
  future min-area/clustering thresholds are defined once here (starting references; Wave-1 D may
  re-derive or promote to `MatcherConfig`). The harness/tests/app **consume** it; the harness owns
  only the set-match *scorer* (`set_match_count`).
- **Registry → `MatcherConfig`** → `templates.config_for_spec(spec)` only (the `{rows, cols,
  crop_x, crop_y, **overrides}` merge). App, harness, and gate all call it.
- **Image IO + colour conversion** → `imaging.py` (`load_bgr`, `to_bgr`, `rgb_to_bgr`,
  `crop_border`, …). No `PIL.Image.open(...).convert(...)` + `cv2.cvtColor(np.array(...))`
  detours in `eval/` or `tests/`.
- **Template-border crop** → `imaging.crop_border`, called once in `pipeline` at template load.
- **Viz constants** (grid margin, overlay alpha) stay as named module constants in `viz.py`
  (presentation, *not* `MatcherConfig`); Wave-3 callbacks reuse the names, never re-hardcode.

## Reference solvers — techniques we borrow

Studied per request: **[Zolver](https://github.com/Kawaboongawa/Zolver)** and
**[ralbertazzi/jigsaw-puzzle-solver](https://github.com/ralbertazzi/jigsaw-puzzle-solver)**
([write-up](https://medium.com/data-science/solving-jigsaw-puzzles-with-python-and-opencv-d775ba730660)).
Both are full **edge-to-edge assembly** solvers — we deliberately **do not** adopt their
matching cores (we match each piece **to the template**, per the explicit constraint). What
*is* highly transferable is their **piece-normalization front-end**, which solves our three
weakest spots (tab inference, deskew, scale) more rigorously than the current heuristics.

Source read in full (study copies in `tmp/Zolver-master`, `tmp/jigsaw-puzzle-solver-master`).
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
never Canny-on-raw. For us, classifying all 4 sides flat/tab/hole yields `tabs_x` (count of
outward **tab** sides — holes/flats excluded — on the left+right sides) and `tabs_y` (top+bottom),
plus deskew (corner angle) and scale
(corner spacing ≈ one grid cell) — the deterministic normalization that replaces our heuristics.

**Root-cause insight for our weak tab detection (matches the user's hypothesis):** both
solvers derive geometry from a **clean closed contour of the segmentation _mask_** — never
from Canny on the raw piece photo. Canny-on-raw fires on the *printed picture content* and
drowns the true silhouette, which is almost certainly why our current tab detection is poor.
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
   (replaces Hough auto-align), **scale** (via `core_side_px` → `geometry.core_side_to_scale`,
   collapsing the 11-wide scale sweep to a tight ±refine), **cardinal orientation**, and
   **per-side flat/tab/hole → `tabs_x/tabs_y`** (count of outward **tab** sides — holes/flats
   excluded — on left+right vs top+bottom).
   This is the principled replacement for the fill-ratio tab heuristic. *No fill-ratio fallback
   ships.* If neither method clears the gate, the remedy is better edge construction (the
   root-cause fix), not a fallback — we'd revisit with data before shipping.

**B. Correlation representation** (swap behind `Representation`; bake-off picks the single
   winner, then the loser is deleted):
   - (B0) **binary median-threshold** — current baseline, reproduced first to anchor the gate.
   - (B1) **normalized grayscale `TM_CCOEFF_NORMED`** — mean-subtracted, illumination-robust.
   - (B2) **edge/gradient-magnitude correlation** — illumination-invariant, structure-focused
     (targets the low-scoring grass set).

**C. Unified search** over `position × rotation(4 cardinals) × tight scale/tilt refine`. With
   the front-end supplying scale/tilt/tabs deterministically, the search is small, single-pass,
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
(20/20 exact, multipiece ≥24/≥24, B0 score anchor holds); (2) measure cornering (Z vs R) × repr
(B0/B1/B2) × grid-scoring (D1–D4) on all 20 singles + both multipiece grids on **correctness +
tab accuracy + top1-top2 margin + runtime + jitter-resilience** (registration / core-centre
noise) — **not absolute score**, which is representation-specific (the B0 anchor only applies under
the binary representation); (3) **adopt the single best combination, delete the rest.**
Acceptance: meets the hard correctness gate and improves accuracy (esp. tabs toward ~80%) with no
B0-anchor regression. GPU `Torch` backend is a drop-in correlation primitive (speed only —
rankings identical to OpenCV).

Note (user nuance — "edge detection may matter less in better algos"): if a strong
representation (B1/B2) makes placement robust, the front-end's tab precision needs only to be
good enough for correct scale; the harness tells us how precise it must actually be, and we
size the corner/turning-angle work to that evidence rather than gold-plating it.

## What we port vs rewrite (default = rewrite from scratch)

- **Port as data, not code:** `media/templates/templates.json`, the ground-truth case tables →
  `eval/data/singles.csv` + `eval/data/multipiece_expected.json`. The frozen `eval/baseline.csv`
  is **generated** from the legacy matcher *before* migration (the originally-assumed
  `tmp/matching_score_table.csv` never existed in the repo) — it is regenerated, not ported, and
  records 20/20 singles exact, `many_pieces` 24/25, `difficult_multipiece` 24/28 by set-match.
- **Rewrite cleanly, reusing only the math:** the core-side ≈ one-cell relation the front-end
  uses for scale; the **symmetric template-border crop** (kept as `imaging.crop_border` — the
  legacy slice `t[cy:h-cy, cx:w-cx]` is correctness-relevant for the bordered grass template);
  grid-overlay label geometry and piece-overlay alpha compositing in `viz.py` (fiddly — reuse the
  logic, retype it).
- **NOT grandfathered — open for redesign (old values are starting references only):** the
  grid-proximity weight (`0.03` → bake-off axis D); the multipiece row-clustering threshold
  (`median(h)*0.6` → ordering only, now cosmetic) and the min-area threshold (Wave-1-derived from
  `cfg`/first principles, not a constant smuggled into a signature); the `TAB_WIDTH_FRAC`
  scale-window (→ replaced by deterministic corner-derived scale). No constant ships unless
  re-derived or harness-justified.
- **Port faithfully (kept feature):** the **joke ad banners** (`get_random_ad`,
  Muspan/Schnakenberg/Julia gags, Muspan logo data-URI) into `app/views.py` as a small
  self-contained module — behaviour preserved, just relocated out of the monolith.
- **Attribution & licensing (user directive):** add an **Acknowledgments** section to `README.md`
  crediting [Zolver](https://github.com/Kawaboongawa/Zolver) (MIT) and
  [ralbertazzi/jigsaw-puzzle-solver](https://github.com/ralbertazzi/jigsaw-puzzle-solver) +
  its [write-up](https://medium.com/data-science/solving-jigsaw-puzzles-with-python-and-opencv-d775ba730660).
  If Method Z code is adapted, retain Zolver's **MIT copyright notice** in `normalize.py`'s
  header (MIT is compatible with our GPL-3.0). Method R is **reimplemented from scratch** (its
  repo has no license) — credit the blog, copy no code. The study copies in `tmp/` are
  **not committed**.
- **Keep assets/build infra in place:** `media/`, `LICENSE`, `versioneer.py`/`_version.py`,
  `.gitignore`, `AGENTS.md`, `.env.example`.
- **Rewrite (Wave 3):** `pyproject.toml` (drop `vismatch`; make `rembg`/`torch` optional extras;
  fix the `setuptools` package list to include subpackages), `README.md`, `FEATURES.md`,
  `Dockerfile`, `requirements.txt`.

## Coding conventions (set in Wave 0, enforced going forward)

- **Modern typing only:** PEP 585/604 builtins (`list`/`dict`/`tuple`, `X | None`), `Literal`
  for closed enums, `from __future__ import annotations` everywhere. Enforced by ruff
  `lint.select = ["E","F","I","UP","B"]` so later waves can't reintroduce the legacy `typing` soup.
- **Typed dataclasses, not dict soup:** result/value types are `@dataclass(slots=True)`; config
  types are `frozen=True, slots=True`. No `list[dict]` matches, no 127-element tuples.
- **One override channel:** config overrides are a flat dict with `seg_`-prefixed segmentation
  keys; unknown keys raise. No env-var or legacy-key tolerance, no dict-or-dataclass dual paths.

## Development workflow (per phase)

Each wave runs as a tight loop; the gate is green at every commit and `reimplementation_plan.md`
is the single living source of truth.

1. **Fix contracts first.** Freeze the interfaces the phase touches (dataclasses / protocols /
   config / ownership boundaries) before any parallel work. Parallel agents start only once the
   contracts are stable.
2. **Implement.** Make the changes — optionally fan out to parallel subagents, each owning one
   module and coding against the fixed contracts + synthetic fixtures.
3. **Checkpoint commit.** Commit once the gate is green: `ruff format && ruff check`, `pytest`,
   and `python -m eval.harness` runs end-to-end. Commit on `rebuild`; don't push yet.
4. **Review the committed diff (in the background).** Launch the review subagents — **(i) an
   inertia/duplication review** (logic + naming copied from `old/`, repeated code that should be
   owned in one place, magic/duplicated/grandfathered constants) and **(ii) a correctness review**
   (`/code-review` or a fresh-eyes agent). Describe the *categories* of smell, not pre-suspected
   instances, so the pass is unbiased; rotate the model/agent occasionally for fresh eyes. Draft
   the plan-doc update while they run.
5. **Apply feedback → further changes.** Fold findings into the contracts/code; re-run the gate.
   Contract-shaping (P1) findings must land before any downstream parallel work.
6. **Commit & push.** A second commit captures the review fixes (so history shows the review's
   effect), then push `rebuild`.
7. **Update the plan doc.** Fold contract/decision changes into the plan **body** (not a side
   changelog) and refresh the short Progress tracker. The originally-approved plan lives in the
   Claude plans store; this doc is the living source of truth.
8. **Report at end of phase & pause.** Summarize what shipped, gate numbers
   (singles/multipiece/tabs/margin), decisions + deleted alternatives, and open risks — then
   **stop for user sign-off before the next phase**, especially before spawning the next wave's
   parallel agents.

## Parallelization plan (subagent waves)

Contracts above are fixed in Wave 0 so later waves run against stable interfaces.

- **Wave 0 — Scaffold & gate (sequential, orchestrator):** create branch; move old code to
  `old/`; create package skeleton; write `payload.py`, `config.py`, `templates.py`,
  `imaging.py`, the `MatchEngine`/`Representation`/`Backend`/`Segmenter` protocol stubs; build
  **`eval/harness.py` + frozen baseline** so the gate exists before any algorithm work; run the
  inertia review and fold its findings into the contracts. *(Complete — see Progress.)*
- **Wave 1 — Independent modules (parallel agents):**
  - A: `segmentation.py` — clean mask (threshold/HSV + medianBlur + close-to-link-edges +
    largest-component + contour-smooth) + **mask-derived boundary** helper + optional rembg + tests.
  - B: `geometry.py` (grid registration: cell centres on the already-cropped template +
    non-uniform aspect, px<->cell, `core_side_to_scale`) + tests.
  - C: `viz.py` (overlays, diagnostics, overview) + tests. Viz constants stay module-level.
  - D: `multipiece.py` — piece separation **bake-off** (contours vs distance-transform/watershed
    for crowded `difficult_multipiece`); the crop+solve loop already lives in
    `iter_multipiece_payloads` (the sole owner — consumers call it), so D implements only
    `find_multipiece_regions` + cosmetic ordering. Pad/min-area thresholds stay single-sourced
    in `multipiece.py`. The **set-match scorer** stays in the harness.
  - E: `normalize.py` — corner/contour front-end. Prototype **Method Z** (Zolver turning-angle,
    MIT) and **Method R** (Harris+best-rect, reimplemented) behind one interface; corners →
    deskew/`core_side_px`/orientation + per-side flat/tab/hole → tabs. Tests vs the 20 singles' known tabs.

  *Dependency reality:* the five are **not** fully independent — E (normalize) consumes A
  (`segmentation.mask_boundary`) + B (`geometry.core_side_to_scale`), and D (multipiece) consumes
  A. To preserve parallelism, agents code against the **published contracts** and unit-test in
  isolation with synthetic fixtures (E: synthetic masks with known tab/hole counts; D: synthetic
  multi-blob masks). Real cross-module data flow is wired at Wave-2 integration.
- **Wave 2 — Bake-off (parallel prototyping, orchestrator integrates → ships ONE combo):**
  cornering (Z vs R) × representation (B0/B1/B2) × grid-scoring (D1 grid-as-space / D2 cell-window /
  D3 soft-tuned / D4 none) behind the protocols; `search.py` single-pass (position × 4 cardinals ×
  tight refine); `pipeline.py` orchestration wired (the functional test xfails turn live here).
  Run the harness over the matrix **including jitter-resilience**, **adopt the single best combo,
  delete the losers** (and unused method code). GPU backend parity-checked here.
- **Wave 3 — App & CLI (parallel agents):** `app/` (interface/callbacks/state/views — typed
  state replaces the 127-tuple; **ad banners ported into `views.py`**), `cli/export_grid.py`,
  rewrite `pyproject`/docs.
- **Wave 4 — Verify & tune (orchestrator):** full harness + pytest + ruff; tune to meet/beat
  gate; Gradio smoke test.
- **Wave 5 - Grand review:** comprehensive review of the entire codebase by multiple fresh pairs of
  eyes (rotate the model for a different perspective, if feasible); focus on correctness, clarity,
  maintainability, and adherence to the principles outlined here; fix any issues found; re-run the gate.
- **Wave 6 — Post-mortem & polish:** review the plan vs what shipped; document any deviations,
  surprises, or open risks; add a "Lessons learned" section reflecting on the process and how it
  might be improved for next time; update the README to reflect the new architecture and any user-facing
  changes, as well as FEATURES.md, agent instructions, doc strings, etc; polish the codebase based on the 
  grand review findings.

## Migration step (Wave 0 detail)

1. `git checkout copilot/add-ai-matching-method && git checkout -b rebuild`.
2. `git mv` into `old/`: `app.py`, `wcmbot/`, `export_template_grid.py`, `tests/`,
   `examples/`, scratch dirs (`_will/`, `local/`). Leave `media/`, build infra, `AGENTS.md`
   in place. Port the ground-truth tables into `eval/data/` as data.
3. **Generate the frozen baseline:** run the legacy matcher over all 20 singles + 2 multipiece
   grids *before* migration and freeze the per-piece scores at `eval/baseline.csv` (the
   originally-assumed `tmp/matching_score_table.csv` did not exist).
4. The study copies (`tmp/Zolver-master`, `tmp/jigsaw-puzzle-solver-master`) are **study-only**:
   not committed. We reimplement; we do not vendor — attribution lives in `README.md` (Zolver MIT
   notice retained in `normalize.py` if Method Z code is adapted).
5. Scaffold the new tree. Confirm `old/` still imports in isolation (reference only; not run).

## Verification

- **Gate:** `python -m eval.harness` → table of (expected vs got) per piece, tab accuracy,
  top1-top2 margin, runtimes, and (Wave 2+) jitter-resilience; B0 score anchor vs `baseline.csv`
  when `representation == binary`. Must show 20/20 singles exact, multipiece ≥24/≥24 by
  **set-match**, tabs ≥ baseline (target ~80%), no B0-anchor regression.
- **Tests:** `pytest` — `tests/test_contracts.py` (live interface pins, green throughout) +
  `tests/test_functional.py` (the ground-truth gate; **xfail-until-implemented**, so the suite is
  green during Waves 0–1 and the assertions turn live automatically once Wave 2 wires the
  pipeline). Legacy mask-helper unit tests (`_fill_mask_holes`, `_mask_by_gradient`, …) were **not**
  ported — they tested legacy internals that no longer exist.
- **Lint/format:** `ruff format && ruff check` (per `AGENTS.md`; `lint.select` includes `UP`).
- **App smoke:** launch Gradio (`python -m wcmbot.app.main`), one Playwright test: upload
  `piece_1.jpg`, confirm a Row/Col result renders.
- **CPU + GPU:** harness on CPU (HF parity) and, where available, Torch backend producing
  identical rankings.

## Open risks

- Grass set scores are low (0.51–0.58) — least headroom before regression; bake-off must
  watch these closely (via correctness + margin, since absolute score is representation-specific).
- A new representation could pass singles but shift a multipiece edge case below 24 — harness
  catches this before adoption.
- rembg/torch as optional extras must degrade gracefully when absent (HF CPU import safety).
- Corner/contour normalization can be noisy on photographed pieces with large tabs or occlusion.
  Per the no-fallbacks directive the remedy is **better edge construction** (mask-derived clean
  boundary, close-to-link, contour smoothing — the root-cause insight), not a runtime fallback.
  The gate is the safety net: nothing ships until the harness confirms 20/20 + multipiece +
  no B0-anchor regression. If it can't clear the gate, we stop and revisit the approach with data
  before shipping — we do not bolt on the old heuristic.

---

## Progress

**Wave 0 — DONE** (branch `rebuild`, pushed to `origin/rebuild`; ruff clean, `pytest` =
15 passed / 22 xfailed, harness runs end-to-end against stubs):

- **Branch + migration:** `rebuild` cut from `copilot/add-ai-matching-method`; legacy code
  `git mv`'d into `old/` (history preserved; imports intentionally broken; not run, ruff-excluded).
  Ground-truth ported to `eval/data/{singles.csv,multipiece_expected.json}`; baseline regenerated
  from the legacy matcher pre-migration and frozen at `eval/baseline.csv`. `templates.json` grass
  overrides remapped to the slimmed schema (`seg_mode`/`seg_hsv_ranges`).
- **Contracts frozen** (see "Key contracts"): typed `payload`, slimmed `config`, `templates`,
  `imaging`, and Protocol stubs for every module + `eval/harness.py` + `tests/test_contracts.py`
  (live) + `tests/test_functional.py` (the gate, xfail until Wave 2).
- **Attribution:** README Acknowledgments added (Zolver MIT, ralbertazzi write-up).
- **Inertia review pass 1 — folded into the contracts** (audit of the scaffold + `eval/harness.py`
  + port-vs-rewrite choices):
  - Collapsed the `build_matcher_config` segmentation dual-path to the single flat `seg_` channel.
  - Dropped per-candidate `tabs_x`/`tabs_y` from `Match` (tabs are per-piece → `MatchPayload`).
  - Added `PieceNorm.core_side_px` and demoted `PieceNorm.scale` to a relative placeholder (the
    absolute scale needs `geometry.core_side_to_scale`, which `normalize` cannot reach).
  - Made `get_engine(cfg, grid)` / the `MatchEngine` protocol self-consistent about who supplies
    `GridRegistration` (constructor, not `search`).
  - Modernized all typing to PEP 585/604 + `Literal` enums + `slots=True`, enforced by ruff
    `lint.select = ["E","F","I","UP","B"]`; removed the smuggled `min_area_frac` constant;
    registered the `e2e` pytest marker.
- **Inertia review pass 2 (duplication) — folded in:**
  - Multipiece crop+solve de-duplicated: the loop (was copied verbatim in the harness *and* the
    gate test, with a hardcoded pad + temp-PNG disk IO) now lives only in
    `multipiece.iter_multipiece_payloads` (in-memory BGR + `find_piece`); the harness
    and test consume it. Pad constants (`PAD_FRACTION`/`PAD_MIN_PX`) defined once there.
  - `templates.config_for_spec()` is now the sole registry→`MatcherConfig` builder; image loading
    goes through `imaging.load_bgr` (no `PIL.Image`/`cvtColor` detours).
  - **Template-border crop decided:** `crop_x`/`crop_y` are a symmetric crop applied once at load
    by `imaging.crop_border` (the grass template's 5/7-px non-puzzle frame), baked into the cropped
    template — *not* a geometry-only offset. Contracts/docstrings reconciled across config/imaging/
    geometry/plan (resolves the pass-3 P1 consistency flag).
- **Inertia review pass 3 (unbiased, no pre-supplied instances) — clean bill:** no code
  duplication; typing/contract hygiene uniformly modern; prior fixes held. Only actionable item
  (`eval/__init__.py` overselling the baseline comparison) fixed; the crop P1 it raised was the
  plan/code wording lag now reconciled above.

**Wave 1 — DONE** (branch `rebuild`, commits `44bf563` + `07eef6b`; ruff clean, `pytest` =
66 passed / 1 skipped (rembg) / 22 xfailed; harness runs end-to-end — pipeline still
`NotImplementedError` until Wave 2). Built **inline/sequential** (not parallel agents — user
preference for this wave), each module unit-tested against synthetic fixtures (the functional
gate stays xfail; real-piece behaviour is validated at Wave-2 integration):

- **A `segmentation.py`:** `ClassicalSegmenter` (foreground → largest-component → fill-holes →
  smooth), `mask_boundary` (erosion-difference), optional lazy `RembgSegmenter`. `foreground_mask`
  + `border_foreground_fraction` are the **single source** of foreground detection/polarity, reused
  by multipiece.
- **B `geometry.py`:** `register_grid` + cell math (non-uniform aspect, origin 0) +
  `core_side_to_scale` (mean cell side).
- **C `viz.py`:** grid overlay, in-place piece overlay (clip-correct), multipiece overview, vstack;
  ported from `old/` and retyped for `Match`/`MultipieceRegion`; reuses `imaging.rotate_expand` and
  the `imaging` RGB↔BGR helpers (no duplicate rotate/convert).
- **D `multipiece.py`:** `find_multipiece_regions` (contour separator shipped; watershed prototype
  behind `SEPARATION_METHOD` for the Wave-2 bake-off) + cosmetic ordering.
- **E `normalize.py`:** Method Z (turning-angle) + Method R (Harris+best-rect) behind one
  `PieceNormalizer`; shared corner-ordering + per-arc tab/hole/flat classification. **Tab semantics
  locked:** a tab is an outward protrusion; `tabs_x`/`tabs_y` count tab-sides per axis (holes/flats
  = 0) — confirmed against the ground truth + legacy scale/fill-ratio model (this is why
  `piece_1` is (0,0)).

**Rename:** `knobs`→`tabs` wholesale across code, eval data (headers/keys only; ground-truth
*values* untouched), tests, and docs (incl. the legacy `KNOB_WIDTH_FRAC` reference →
`TAB_WIDTH_FRAC`). The "stable/frozen public API" framing was **dropped** — signatures are reworked
freely (no backward-compatibility obligation; see Key contracts).

**Three reviews run + folded** (history shows each review's effect in its follow-up commit):
- *Review 1 — inertia/poor-rework (Sonnet, whole-rebuild scope, preserved-API as priority smell):*
  removed dead `pipeline._cfg`; **flagged the preserved-API per-call params** (`auto_align`,
  `tabs_x`/`tabs_y`, `infer_tabs` param vs `cfg.infer_tabs`) as an **open Wave-2 prune decision**
  (documented in `pipeline.py`); removed the watershed silent revert-to-contours (no-fallbacks);
  corrected the `crop_x/crop_y` ownership comment + annotated `scale_window`/`ROW_CLUSTER_FRAC`;
  pyproject now discovers subpackages; fixed stale CLAUDE.md gate paths + the README Zolver claim;
  added the Zolver MIT credit to `normalize.py`.
- *Review 2 — correctness (Opus):* no proven P1. Fixed latent issues before Wave 2: multipiece
  polarity now uses the **border-fraction** test (an area test would invert the dense 25/28-piece
  grass grids); `fill_holes` is corner-safe; turning-angle loop-closure follows the winding sign;
  **deskew convention pinned** (level via `rotate_expand(piece, -deskew)`); added signed-deskew,
  cardinal-rotation, empty-mask, corner-fill, and clipped-overlay tests.
- *Review 3 — inertia/rework (Opus, fresh-eyes two-pass: judge the new code first, then diff `old/`):*
  low residual inertia confirmed. Applied: **deleted the preserved-API params** (above) +
  `auto_align_deg`→`deskew_deg`; corrected a wrong provenance comment (`scale_window` was labelled the
  "legacy ±8% sweep" — the legacy sweep was actually ±20% `linspace(0.8,1.2,11)`; the ±8% refine is
  new); annotated the ported `SegmentationConfig` morphology defaults + `_RESAMPLE_N` as starting
  references at their definition sites; **moved `MultipieceRegion`→`payload.py`** so `viz` no longer
  transitively imports the solver via `multipiece`; dropped stale "stable signatures" wording in
  `__init__`/`pipeline`. Caught + rejected one review over-reach (folding `template_rotation` into
  config would have silently rotated the 14 sample singles 180°). Deferred to Wave 2: `_order_quad`
  hardening and deleting the watershed loser (both already tracked above).

**Preserved-API params deleted (inertia review, applied — no user sign-off needed):** the public
`find_piece_in_template[_bgr]` signatures dropped `tabs_x`/`tabs_y` (manual overrides, dead under
deterministic `normalize`), the `infer_tabs` param (duplicated `cfg.infer_tabs`), and `auto_align`
(deskew is intrinsic to `normalize`); `MatchPayload.auto_align_deg`→`deskew_deg` for the same reason.
There is no backward-compat obligation, so the rewrite just does the best thing here rather than
carrying a hedge. `template_rotation` is **kept** as a real input but resolved **once at the
boundary** by `prepare_template` (not folded into config, not threaded per match): the singles
prepare every template at rotation 0 while multipiece prepares at the template's `default_rotation`,
so a single shared `MatcherConfig` can't carry it — see the `PreparedTemplate` contract above.

**Array-core / prepare-once refactor (post-review, user-driven):** IO moved to the edges. The
template is loaded + prepared **once** into a `PreparedTemplate` (`prepare_template`), and the
matching core is the array-based `find_piece(piece_bgr, prepared, cfg)`; the path-based
`find_piece_in_template` is now a thin convenience shell and `find_piece_in_template_bgr` is gone.
This removes the per-region template reload/recrop/rerotate the multipiece loop paid (once per piece)
and the template-path/rotation threading; the harness/gate now prepare each template once and loop
`find_piece`. Negligible memory cost (one held template vs repeated alloc/free); a clear compute win.

**Known robustness limitations for the Wave-2 bake-off to stress:** Method Z corner detection can
let a hole-mouth near a corner displace a true corner under NMS (no spacing-validity check yet);
`_order_quad` is ambiguous for a ~45° diamond tilt.

**Next: Wave 2 — the bake-off** (cornering Z vs R × representation B0/B1/B2 × grid-scoring D1–D4),
`search.py` single-pass, `pipeline.py` wired (functional xfails turn live), jitter-resilience,
adopt one combo + delete losers. **Paused for user sign-off before starting.**
