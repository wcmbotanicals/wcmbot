# WCMBot architecture and design notes

The technical reference for working on WCMBot: how the pipeline and app fit
together, the correctness gate, the measured decisions behind the shipped
methods, and the known risks. User-facing docs are `README.md` and
`FEATURES.md`; the development workflow is in `AGENTS.md`/`CLAUDE.md`.

## What it does

Given a photo of one jigsaw piece (or a spread of pieces), WCMBot finds each
piece's grid cell `(row, col)` and rotation in a known puzzle template image
(36 × 28 grid; registered templates `maze_puzzle` and `grass_puzzle`). It is a
piece-to-template **localizer**, not an edge-to-edge assembler. The HF Spaces
CPU deployment is the reference target.

## Design principles

- **Ground-truth positions are sacred.** The labels in `eval/data/` are never
  edited to make a change pass. A grid *calibration* may remap pixels to cells
  to match the die-cut reality; it never touches the labels.
- **One committed method per stage — no fallbacks.** No runtime A/B, no
  low-score recovery pass, no "try X then Y". A runtime dual path is allowed
  only with (i) verified examples where each side wins, (ii) an understanding
  of why, and (iii) a validated **intrinsic** per-piece selector (computable
  without the answer). Robustness comes from fixing inputs, not hedging.
  Choosing between methods at dev time with the harness is method selection,
  not a fallback — the loser's code is deleted.
- **Every constant is measured.** Weights, thresholds and search parameters are
  harness-derived or measured, with the evidence recorded next to the constant
  (see `config.py`, `search.py`, `multipiece.py`). Recorded verdicts go stale
  when the combination around them changes: re-measure before designing
  around one.
- **Typed contracts.** Frozen/slotted dataclasses and `Literal` enums — never
  dict soup or wide positional tuples. One flat override channel; unknown keys
  and unknown enum values raise. No environment-variable tuning.
- **Fail loud.** Unknown template ids, bad registry values, mismatched
  prepare/search configs and missing optional dependencies raise; nothing
  silently substitutes a default.

## Pipeline

```
photo ─► working-resolution cap (6 MP) ─► bg_distance segmentation ─► mask
     ─► turning-angle normalization (corners → deskew, core size → scale, tabs)
     ─► level + crop ─► gray_ccoeff correlation search over the prepared template
        (coarse pyramid → full-res ROI refine; 4 cardinals × tilt × scale ladder)
     ─► soft grid prior + calibrated lattice ─► ranked Match candidates
```

1. **Cap** (`imaging.limit_pixels` in `pipeline.piece_front_end`): photos above
   `cfg.max_input_px` (6 MP) are INTER_AREA-downscaled before segmentation.
   Multipiece detection runs on a capped copy and maps regions back; crops are
   cut from the full-resolution photo.
2. **Segmentation** (`segmentation.py`, `bg_distance`): a quadratic Lab trend
   surface fitted to the photo's border band, Mahalanobis distance on the
   residual, Otsu on the distance map, morphology cleanup. Zero per-template
   tuning. `rembg` is an explicitly selected optional mode.
3. **Normalization** (`normalize.normalize_piece(mask)`): a turning-angle
   (curvature) signature on the clean mask contour → combinatorial selection of
   4 core corners → deskew (circular mean of the 4 side angles),
   `core_side_px`, per-side flat/tab/hole → `tabs_x`/`tabs_y`. The mask is the
   only input; printed imagery never enters (Canny on the raw photo fires on
   printed content).
4. **Search** (`matching/search.py`, `ClassicalEngine`): a coarse pass over a
   0.5× field for every rotation × tilt × scale combo, then exactly the top-6
   spatially distinct candidates refined at full resolution in ±16 px ROIs over
   all tilts × a ±3 %/7-step scale ladder. Unconditional — no recovery branch.
   Evaluations run on a thread pool (cv2 releases the GIL); results are
   bit-identical to serial.
5. **Scoring**: `score = correlation + grid_weight (0.06) × cell-centre
   proximity`, taken on the full combined map. `row`/`col` are the cell the
   piece *core centre* lands in (never the bbox centre).

### Module map and ownership

Each concern has one owner; consumers never re-spell it.

| Concern | Owner |
|---|---|
| Config + overrides (`seg_`/`grid_cal_` flat keys) | `config.build_matcher_config` |
| Registry → config | `templates.config_for_spec(spec, extra_overrides)` |
| Registered template → `(cfg, prepared)` | `pipeline.prepare_registered_template` |
| Image IO, colour, rotation (positive = clockwise), resize, border crop | `imaging.py` |
| Foreground masks (also multipiece detection) | `segmentation.foreground_mask` |
| px ↔ cell math, lattice edges/centres, `TEMPLATE_ROTATIONS = (0, 180)` | `geometry.py` |
| Template prep (crop → rotate → register, once) | `pipeline.prepare_template` |
| Piece front end (cap → segment → normalize) | `pipeline.piece_front_end` |
| Engine memoization (weak-keyed per template × cfg) | `matching.get_engine` |
| Multipiece detect/crop; crop + solve | `multipiece.iter_region_crops`; `iter_multipiece_payloads` |
| Survey photos (photo → footprint on a map; engine cache per template × `SurveyConfig`) | `survey.find_photo`, `survey.get_survey_engine` |
| Template kinds and per-kind UI wording | `templates.TEMPLATE_KINDS`; `app.views.UI_COPY` |
| Match index clamping | `MatchPayload.clamp_index` |
| Drawn grids (app overlay and print export) | `viz.draw_grid_on_template` over `PreparedTemplate.grid` |
| All overlay text | `viz.draw_text` (OpenCV 5 TrueType) |
| Gate semantics | `eval.harness.gate_verdict` |

### Key contracts

- **`Match`**: `score, rot, scale, tl, br, center, row, col, contours`
  (`row`/`col` 1-indexed), plus `angle_deg` for survey matches (any angle,
  clockwise; `rot` then holds the nearest quarter turn and `contours` the
  footprint: the frame's quad, or a shaped photo's outline).
- **`MatchPayload`**: `template_rgb, template_field, piece_rgb, piece_mask,
  piece_field, matches, tabs_x, tabs_y, deskew_deg, kind, gsd_m_per_px`. Tabs
  are always present (0 for survey photos); viz treats `*_field` as opaque.
  A survey photo's `piece_mask` is 255 over its opaque part (all of a photo
  without transparency).
  `kind` is `"jigsaw"` or `"survey"`; summaries, placement pairs and the app's
  wording branch on it.
- **`PreparedTemplate`**: `rgb, grid` (+ `.shape`, `prep_key`); immutable,
  identity semantics, weakref-able. `find_piece` raises if its cfg disagrees
  with the cfg the template was prepared with.
- **`MatcherConfig`**: frozen, hashable (the engine cache keys on it); grid,
  crop, nested `GridCalibration`, search window/tilt/top-k, `grid_weight`,
  `max_input_px`, `engine` (`classical`; `ai` is a reserved seam), `backend`
  (`opencv`; `torch` is the parity-checked GPU seam), `segmentation`.
- **Entry points**: `prepare_template(template_bgr, cfg, *, rotation=0)`,
  `find_piece(piece_bgr, prepared, cfg)`, `find_piece_in_template(...)` (path
  shell), `build_matcher_config(overrides)`, `viz.render_primary_views`,
  `format_match_summary`.

### Grid geometry and calibration

The lattice lives in **edge coordinates** over the border-cropped template:
`origin = calibration offset`, `cell = extent / count × pitch`. Each template's
`GridCalibration` (in `templates.json`) aligns the registered grid to the
physical die-cut grid, fit by least squares on known-position pieces — grass on
4 corner pieces (held-out residual RMS roughly halved on all 58 gate pieces it
never saw), maze by leave-one-out over its 13 singles. Values are fit in the
0° frame; `geometry.rotate_calibration` maps them for a 180° template with the
edge map `u → extent − u` (the search's mirrored core centres land within the
match scale of that; the pixel-index map is ~1 px off). Templates rotate 0/180
only: the grid never transposes, so a quarter-turned layout means turning the
photo. The drawn grid (app and print) is always this lattice — never a uniform
split, which was up to ~20 % of a cell off.

## The correctness gate

`python -m eval.harness` (exit 0 = pass) and `tests/test_functional.py` both
consume `eval.harness.gate_verdict`:

- **Aggregate ratchet (the hard gate):** total correct over 73 cases — 20
  singles exact on `(tabs_x, tabs_y, rot, row, col)` (`eval/data/singles.csv`)
  + 1:1 set-match on two multipiece grids (25 + 28,
  `eval/data/multipiece_expected.json`) — must meet or beat
  `eval/baseline_gate.json` (**71** = 20 + 25 + 26). Fixing three and breaking
  one passes; a net regression fails. Failing cases are always named.
- **Per-grid floors:** each grid ≥ 24 set-matched; tab floor ≥ 12/25 on the
  tab-checked grid (currently 45/45 real-piece tabs overall).
- **Score anchor:** per-piece scores vs `eval/baseline.csv` (exact coverage,
  finite). Skipped under `--jitter`.
- **Re-freezing** (`--freeze-baseline`): full clean runs only (no
  `--singles`/`--jitter`/`--override`), must meet the ratchet; anchor drops
  warn. Freeze only after a deliberately accepted change.

Modes: `--singles` (fast; ratchets on the singles count), `--tabs-only`
(segment → normalize tab accuracy, no matching), `--override key=value` +
`--json` (sweeps), `--jitter PX` (registration stress).

**Known misses** (both on `difficult_multipiece`): region 24 (true edge cell
(9,35), places (17,12) at margin ~.06 — a right-edge correlation impostor a
grid shift cannot fix) and region 15 (true (26,4), places (20,18); top-2 tie
at margin .0002 under `bg_distance`). **Thinnest passing single margins:**
`maze_piece_3` ~.0073, `maze_piece_2` ~.0122 (CCOEFF scale ~0.19–0.26) — watch
margins, not just pass/fail.

## Measured decisions

Don't re-open these without new evidence; recover deleted code from git.

| Decision | Shipped | Measured against |
|---|---|---|
| Normalizer | turning-angle signature (45/45 real-piece tabs) | Harris + best-fitting rectangle: 9/45 (Harris on a binary mask fires on tab/hole shoulders) |
| Representation | `gray_ccoeff` (71/73; 20/20 singles at 2 px and 4 px jitter) | crisp binary 69/73 (on the per-grid floor); Scharr edges 6/20 singles; any pre-correlate blur ("mush" correlating ~0.7 with any bright region) |
| Grid scoring | soft prior, weight 0.06 | cell-centre sampling 4/20; cell-windowed argmax 19/20 and fails both grids; no prior 19/20; weights 0/.015 fail `maze_piece_3`, .03 fails it at 4 px jitter, .12 fails `grass_piece_3` at 4 px |
| Multipiece separation | external contours (28/28 regions) | watershed 17/28 on the crowded grid |
| Segmentation | `bg_distance` everywhere | Otsu-on-gray (not luminance-separable); per-template HSV (+1 case, but hardcoded ranges — retired for −1, gate 72 → 71, accepted) |
| Search | coarse 0.5× / top-6 / ±16 px ROI / ±3 % 7-step ladder | ±4 % ladder flips `maze_piece_5`; tilt-0-only coarse loses a grid case; other factor/K/pad values: same correctness, slower |
| Input cap | 6 MP | ≤ 2 MP breaks crowded-grid detection; 3–4 MP nudge `maze_piece_5` below the .02 margin rule; 37.5 MP uncapped: 2.3 s + 3.0 GiB vs 0.48 s + 0.4 GiB |
| Speck floor | 0.25 × area-weighted median region | a frame-fraction floor detected zero pieces on a 112-piece photo |
| Torch backend | parity-checked seam, not default | 2.5 s/piece on MPS vs 0.8 s OpenCV CPU |
| Survey matching | local normalisation (σ 0.8 m) + masked CCOEFF, full-circle coarse sweep at half resolution over the declared photo-resolution range + full-resolution 1° refine: 36/36 synthetic farm photos within 0.5 m across a twofold range of flying heights, 2.5 s each. A shaped photo (alpha) masks both its normalisation and the match: 34/36 of the same photos cut to a jigsaw-piece shape | SIFT + MAGSAC on the photo resized to map scale (too few keypoints on round crowns, repeated rows); σ 0.5 m 27/36 vs 30/36 coarse-only; a shaped photo's transparent part read as image (35-63 m off), or masked in the match but not the normalisation (72-86 m off) |

Also measured and not helpful for the maze singles: high-pass fields, colour
CCORR, a 2× field, masked matchTemplate, core-only masks.

## The app (`wcmbot/app/`)

- `state.py`: `SolveSession`/`PieceSolve` (`eq=False` → identity-based Gradio
  change detection). A single piece is a batch of one: one rendering path.
- `views.py`: pure state → image/markdown; the lazy per-piece placement-pair
  cache keyed by candidate index. `ads.py`: the joke banners (key feature).
- `callbacks.py`: streamed solves with a per-piece error boundary, fixed
  output contracts (`OUTPUT_FIELDS`, `CANDIDATE_OUTPUT_FIELDS`).
- `interface.py`: layout, `gr.render` candidate controls, event wiring, public
  resource bounds, the drop shim. `main.py`: `--accessible`, `--gpu`,
  `--templates` (a registry subset; the picker hides when one template is
  left). Changing the template to another kind relabels the upload, button and
  headings (`views.UI_COPY`) and shows or hides the jigsaw-only controls and
  each survey template's examples. An example click feeds the same locked
  solve chain as an upload, and the lock hides the example galleries.

**Concurrency model (a running solve owns its session).** Gradio cancellation
is cooperative: a cancelled stream still delivers its in-flight yield. So a
*queued* lock step disables upload/solve/template/rotation/grid controls, hides
the example galleries (a gallery cannot be disabled) and clears the session
before a solve (a State written by a queue-free event does not fire
`gr.render`); the unlock hangs off both `.then` and `.failure` (Gradio skips
`.then` after a failed step). Candidate controls of already
solved pieces stay live mid-stream: they mutate that `PieceSolve` and write
only its image + details; the stream's next yield and the unlock step redraw
the table/template. Clicks never write the session; a queue-free follow-up
re-writes the current one to refresh its idle TTL (State TTL counts from the
last write).

**Public bounds** (`callbacks.py`/`interface.py`): uploads ≤ 25 MB / 50 MP
before decode; ≤ 128 regions per batch; one solve concurrency lane with a
180 s limit; queue `max_size` 16 (Gradio counts *every* waiting event, not
just solves); cache kept 1 h (> the worst-case queued wait); session State TTL
15 min; `state_session_capacity` 2000 (LRU eviction drops a session's
`gr.render` handlers — an idle session is ~110 KB). All endpoints are
private/queue-only; errors are logged server-side and sanitized in the UI.
HEIC uploads are transcoded to a full-resolution JPEG for browser previews.

**Drop shim** (`interface.DROP_HANDLING_JS`): Gradio 6.27 clears a populated
Image and awaits a render tick before reading a drop, by which time Chromium
has invalidated the DataTransfer. The shim copies the files synchronously,
re-dispatches a file-less drop through Gradio's own handler (clear, select
upload source, reset the drag highlight) and feeds the hidden file input.
A page-level guard refuses file drags nothing accepts (e.g. the locked upload)
so the browser never navigates to the file. Touch devices never drop; phones
use Gradio's tap-to-upload unchanged. Re-verify this shim on every Gradio
upgrade — it depends on Gradio's DOM (`aria-label="Remove Image"`, the hidden
file input, the clipboard source).

## Deployment

- **HF Spaces**: `app.py` shim + `requirements.txt` (core deps only; mirrors
  `pyproject.toml`, enforced by a test). README front matter `sdk_version` must
  equal the locked gradio. Pushing a `v*` tag runs `hfsync.yml`: `hf upload
  --delete "*"` of a cleaned snapshot with a pinned `_version.py` — binaries
  must go through Xet (the Hub rejects binary files pushed as plain Git
  blobs), and the snapshot's `.gitattributes` — which replaces the Space's —
  must track `media/**` with `filter=lfs`, or the Space checks the images out
  as pointer files. The token is scoped to the upload step only.
- **CI** (`test.yml`, on PRs to `main`, pushes to `main`, dispatch): `test`
  (uv lock + dev extra; ruff format/lint; full pytest incl. Playwright and the
  live gate) and `core-deps` (the Space install reproduced: Python 3.12,
  unpinned `requirements.txt`, gradio == `sdk_version`, non-browser suite).
  `core-deps` resolves the latest releases, so it is the upstream-change
  tripwire.
- **Docker**: CPU image, non-root user over a root-owned app tree, strict
  allow-list `.dockerignore`.
- **Wheels** carry the runtime media assets (templates, the ad logo and the
  survey example photos; `MANIFEST.in` and `setup.py` `RUNTIME_MEDIA`) and load
  them after relocation. A new asset is added in four places that tests keep in
  step: `.dockerignore`, `MANIFEST.in`, `RUNTIME_MEDIA` and
  `tests/test_deployment.py`.
- **Latest-stack policy**: dependencies are floors, not pins; refresh with
  `uv lock --upgrade` and re-run the gate. OpenCV 5 silently changed text
  rendering once — upgrades can change behaviour without failing imports.

## Open risks and future work

- **Difficult-grid misses** (regions 24 and 15, above): any representation
  work should watch both.
- **Maze dewarp curvature**: the maze template is a hand-dewarped photo with
  ~13 px of vertical curvature a linear grid cannot remove (residual RMS
  floors at ~3 px). A bilinear warp model is possible but overfit-prone at 13
  anchors.
- **Runtime on HF**: ~0.6 s/piece and ~4–5 s per 25–28-piece grid on a dev
  laptop; capping to 2 threads measured ~2× slower, and HF's cores are slower
  still.
- **Pieces per photo**: 6 MP detection finds all 112 pieces of a 26 MP mosaic
  but starts dropping around 250 per photo. If that becomes a use case, pick
  the detection resolution from the measured typical piece size rather than
  raising the global cap. A real ≥ 100-piece photo would be the first gate
  case worth adding.
- **Multipiece `expected_tabs`** are keyed by 1-based region index; if region
  ordering changes, re-verify those keys against the frozen crops.
- **Future seams**: an `AIEngine` implementing `MatchEngine`; runtime template
  uploads whose `GridCalibration` is fit from a few known-position (corner)
  pieces with the same least-squares routine; batched/pinned-memory Torch
  evaluation once a GPU deployment exists to measure on.

## Attribution

The normalizer's turning-angle cornering is reimplemented from the approach of
[Zolver](https://github.com/Kawaboongawa/Zolver) (MIT; notice retained in
`normalize.py`). The Harris/best-fitting-rectangle comparison was reimplemented
from the public write-up of
[ralbertazzi/jigsaw-puzzle-solver](https://github.com/ralbertazzi/jigsaw-puzzle-solver)
(unlicensed — no code copied). README carries the acknowledgments.
