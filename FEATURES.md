# WCMBot — Feature Documentation

## Overview

A Gradio web application + CV pipeline that identifies where a photographed
jigsaw piece sits in a known puzzle template: grid cell `(row, col)` and
rotation. One committed classical method per stage — no runtime fallbacks.
Architecture and the measured design decisions live in
[`docs/architecture.md`](docs/architecture.md).

## Core features

### 1. Matching pipeline

- **Working-resolution cap**: photos above 6 MP are downscaled before
  segmentation (harness-chosen: a 37.5 MP phone photo went from 2.3 s + 3 GiB
  to 0.5 s + 0.4 GiB with the gate unchanged)
- **Background-distance segmentation**: the background is modelled from the
  photo's border band (quadratic Lab trend surface + Mahalanobis distance on
  the residual) and thresholded — zero per-template colour tuning
- **Contour normalization front-end**: a turning-angle corner signature on the
  clean mask boundary yields corners, deskew, core size (→ scale) and per-side
  flat/tab/hole — tab counts come for free on every solve
- **Grayscale correlation search**: coarse-pyramid + ROI-refined masked CCOEFF
  correlation over 4 cardinal rotations × tilt refine × a scale ladder, plus a
  soft grid-cell-centre prior and per-template die-cut grid calibration
- **Ranked candidates**: top placements kept (with outlines) for UI review;
  the top1–top2 margin is the confidence signal
- **Performance**: ~0.6 s per piece on a laptop CPU (expect ~2× that or more
  on a 2-vCPU Space); a 25–28-piece grid solves in ~4–5 s
  (results stream into the UI as pieces finish, with elapsed time shown)

### 2. Gradio web interface

- **Auto-solve on upload** (drag & drop / clipboard), with a re-run button;
  dropping a new photo onto a shown one replaces it in a single drop;
  JPEG/PNG/WebP and iPhone **HEIC** photos (HEIC is converted to a
  full-resolution JPEG so every browser can preview it); an unreadable file
  says so instead of failing silently; a file dropped outside the upload box
  is ignored rather than opened by the browser
- **A running solve owns its session**: the upload, template/rotation and
  grid controls are locked until a stream finishes, so no re-frame or re-solve
  can interleave with it. Pieces already solved stay reviewable: their
  candidate buttons work mid-stream, and the table/template pick up the choice
  on the stream's next update
- **Single-piece and multipiece (batch) modes** sharing one rendering path
- **Numbered multipiece overview** of the detected pieces; specks are judged
  against the photo's own pieces (not the frame size), so a photo can hold
  100+ pieces
- **Placement confirmation views**: the piece rotated to its matched
  orientation beside a tight, outline-only zoom of the matched region (no
  shaded overlays obscuring the template)
- **Colour-coded results table** (row / col / rotation per piece), in a
  fixed-height scroll box during batches so the confirmations below never
  shift while you review them
- **Per-piece candidate cycling** (Prev/Next, touch-sized) built dynamically
  from typed session state
- **Grid overlay** with row/column labels; **template rotation** (0°/180° —
  the matching grid does not transpose, so quarter turns would desynchronize
  the numbered grid from the matcher's cells; turn the photo instead)
- **Diagnostic panels** (single-piece mode): piece crop, mask, and the
  correlation imagery for both piece and template
- **Joke ad banners**: Muspan, Schnakenberg kinetics, and Julia-compensation
  spots served randomly per session (a key feature)

### 3. Template grid export

`python -m wcmbot.cli.export_grid` renders a template with its grid overlay to
a print-ready PNG to lay pieces on:

- A large `R<row>`/`C<col>` label in every cell, sized to fill most of the
  cell (dark text with a light halo, legible on any template), plus
  row/column numbers in the margin
- Lines and labels follow the matcher's calibrated grid (the same lattice the
  app's overlay and reported row/column use), not a uniform split of the image
- Template fade toward white: `--alpha` = template opacity in (0, 1],
  default 0.5 (1 = unfaded)
- DPI-configurable (default 150), drawn at final print resolution and embedded
  in the PNG (`pHYs` chunk) so it prints crisp at true physical size from the
  registry's `export_width_cm`
- Rotation 0/180 (the matching grid does not transpose) and custom output
  paths; `--list` shows the registered templates

### 4. Survey mode

A survey template (`"kind": "survey"` in the registry) is an overhead map of a
site, and the uploads are close-up photos of it (for example from a drone
flying low over a field or plantation):

- **Any heading**: the photo is matched across the full circle, then refined
  to 1°
- **Declared scale**: the registry gives the map's ground resolution
  (`gsd_m_per_px`) and the photos' (`photo_gsd_m_per_px`): one value, searched
  within ±10 % (plus a ±5 % refine), or a `[min, max]` range for photos flown
  at different heights; the footprint size reports the height found
- **Lighting-robust**: grayscale local normalisation on both sides cancels
  exposure, white-balance and shading differences between an old survey and
  today's photos
- **Any shape**: a PNG or WebP with a transparent part is matched on its opaque
  part only (the normalisation and the match are both masked), and its
  footprint follows its outline
- **Metric output**: map position in metres and pixels, rotation, footprint
  size, and the lead over the next candidate; the footprint quad is drawn on
  the map
- **Example photos** under the upload (registry `example_photos`), placed by
  one click
- `--templates santa_farm` serves a survey-only app

The bundled `santa_farm` map is a synthetic Christmas-tree farm (140 × 95 m at
10 cm/px), and it is the template the app opens on. Its drone photos were flown
at different heights (0.36–0.74 cm/px, footprints from 8.6 × 5.7 m to
17.7 × 11.8 m) and it declares 0.3–0.8 cm/px. On 36 such photos the search
placed 36/36 within 0.5 m (median 0.10 m, angle error ≤ 1.3°, 2.5 s each on a
laptop CPU). Cut to a jigsaw-piece shape (54 % of each photo's area), 34/36
landed within 0.5 m; the two misses are the photos with the narrowest lead
uncut. `eval/data/surveys.csv` holds the ground truth for the shipped
examples. The jigsaw gate does not include survey photos.

### 5. Correctness gate

Ground truth (73 labelled cases: 20 singles + two multipiece grids) is frozen
under `eval/` and enforced by `python -m eval.harness` + `pytest`. The gate is
an aggregate ratchet with per-grid floors and a per-piece score anchor — see
[`docs/architecture.md`](docs/architecture.md) for the exact semantics.

## Configuration

- `media/templates/templates.json` — template registry: grid dims, border
  crop, default rotation, `export_width_cm`, and per-template
  `matcher_overrides` (e.g. the `grid_cal_*` die-cut calibration). Survey
  entries set `kind`, both ground resolutions and `example_photos` instead of
  a grid
- `wcmbot/config.py::MatcherConfig` — the typed matcher configuration; all
  overrides go through one flat dict channel (`build_matcher_config`), unknown
  keys raise. No environment-variable tuning exists.
- App flags: `--accessible` (LAN), `--gpu` (Torch correlation backend — the
  parity-checked GPU seam; measured slower than the OpenCV CPU path on
  current hardware), `--templates ID ...` (offer only these templates)

## Deployment

- **Local**: `python -m wcmbot.app.main` (or `python app.py`)
- **HuggingFace Spaces**: `app.py` + `requirements.txt`, CPU-only reference
  deployment
- **Docker**: CPU image (`docker build -t wcmbot . && docker run -p 7860:7860 wcmbot`)

## License

See LICENSE file for details.

## Support

For issues or questions, please open a GitHub issue.
