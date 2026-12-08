---
title: Wcmbot
emoji: 🌖
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: 6.27.0
python_version: "3.12"
app_file: app.py
pinned: false
license: gpl-3.0
short_description: It's the WCMBot
---

# 🧩 WCMBot

A Gradio web application that helps solve jigsaw puzzles: upload a photo of a
puzzle piece (or a spread of pieces) and WCMBot identifies each piece's grid
cell `(row, col)` and rotation in a known puzzle template image using computer
vision. It is a piece-to-template *localizer*, not an edge-to-edge assembler.

## Features

- **Upload piece photos** and automatically find their position in the template
- **Automatic tab counting, deskew and scale** inferred deterministically from
  the piece outline (no manual input)
- **Multipiece mode (batch)**: detect every piece in one upload and solve them
  in sequence, streamed as they finish
- **Placement confirmation views**: the piece rotated to its matched
  orientation beside an outline of its matched template region
- **Candidate cycling** per piece when several placements score closely
- **Grid overlay** with row/column numbers (toggleable), plus template rotation
- **Export template grids** to print-ready, DPI-tagged PNG via
  `python -m wcmbot.cli.export_grid`
- **Survey mode**: place a close-up photo (e.g. from a low-flying drone) on a
  coarser overhead map of the site, at any heading, with its map position and
  footprint in metres. A photo of any shape works too: the transparent part of
  a PNG or WebP is ignored. The bundled `santa_farm` template, which the app
  opens on, is a synthetic Christmas-tree farm with example drone photos flown
  at different heights
- **HuggingFace Spaces ready** (CPU-only deployment is the reference target)

## How it works

One committed classical method per stage (no fallbacks; an AI feature-matching
engine is a reserved future seam, not shipped):

1. **Working resolution** — photos above 6 MP are downscaled first (bounds
   time and memory on phone photos; harness-chosen, gate-neutral).
2. **Background-distance segmentation** — the background is modelled from the
   photo's border band (quadratic Lab trend surface + Mahalanobis distance) and
   thresholded; zero per-template colour tuning.
3. **Contour normalization** — a turning-angle corner signature on the clean
   mask boundary yields the piece's corners, deskew angle, core size (→ scale)
   and per-side flat/tab/hole classification.
4. **Grayscale correlation search** — a coarse-pyramid + ROI-refined,
   multi-rotation masked CCOEFF correlation over the template, combined with a
   soft grid-cell-centre prior and a per-template die-cut grid calibration.
5. **Ranked candidates** — the top placements (with outlines) are kept for
   review in the UI.

**Survey templates** (`"kind": "survey"`) skip stages 1–3: a drone photo
fills its frame, or carries its shape as transparency (an alpha channel), which
masks it. Both the map and the photo are locally normalised (Gaussian local
mean and standard deviation, over the opaque part of a shaped photo), the photo is
resized to map scale from the two declared ground resolutions, and a masked
CCOEFF sweep at half map resolution over the full circle (6° steps, scales 10 %
apart across the declared photo resolution or range) is refined at full
resolution, 1° and ±5 %, around the best distinct candidates. The result is the
photo's footprint on the map: its frame's quad, or a shaped photo's outline
(`wcmbot/survey.py`).

Correctness is pinned by a frozen ground-truth gate (73 labelled cases) run via
`python -m eval.harness`. The design, gate semantics and the measurements behind
each choice are documented in [`docs/architecture.md`](docs/architecture.md).

## Installation

### Prerequisites

- Python 3.12+
- Either `uv` (recommended) or `pip`

### Setup

```bash
git clone https://github.com/wcmbotanicals/wcmbot.git
cd wcmbot

# Recommended
uv sync --extra dev

# Or with pip
pip install -e ".[dev]"

# For the browser tests (tests/test_browser.py)
playwright install chromium
```

Optional extras: `rembg` (U²-Net segmentation mode), `gpu` (Torch correlation
backend — parity-checked, but measured *slower* than the OpenCV CPU path on
current hardware; it exists as the GPU seam for future deployments).

## Usage

### Running the Gradio app

```bash
uv run python -m wcmbot.app.main        # or: python app.py

# Make accessible on your LAN (binds 0.0.0.0)
uv run python -m wcmbot.app.main --accessible

# Torch backend (CUDA/MPS) — the GPU seam, not a speed switch
uv run python -m wcmbot.app.main --gpu

# Offer only some templates, e.g. a survey-only app
uv run python -m wcmbot.app.main --templates santa_farm
```

### Using the interface

1. **View the template** — displayed with a numbered grid overlay (toggle in
   Settings, along with template choice and rotation)
2. **Upload a photo** (JPEG/PNG/WebP, or HEIC straight from an iPhone) —
   matching runs automatically on upload (the button
   re-runs it); dropping a new photo onto a shown one replaces it in one go.
   Multipiece mode streams results piece by piece, and the upload,
   template/rotation and grid controls stay locked until the stream finishes
   (a running solve owns its results)
3. **Read the placement** — row/column/rotation per piece, with a colour-coded
   table and numbered outlines on the template in batch mode
4. **Confirm visually** — every piece appears as soon as it is solved, rotated
   next to a borderless, outline-only crop of its matched region
5. **Cycle candidates** — each piece's Prev/Next controls sit directly below
   its confirmation and step through the ranked alternatives, already while
   the rest of a batch is still solving; diagnostic panels (mask + correlation
   imagery) are available for single-piece mode

On a survey template the wording follows the map ("Upload a drone photo",
"Find photo location"). Example photos sit under the upload, and clicking one
places it. The result reads as a map position in metres plus a heading, and
the photo, turned to the map's orientation, appears beside its footprint. The
multipiece, rotation and grid controls are hidden there.

### Running with Docker

```bash
docker build -t wcmbot .
docker run -p 7860:7860 wcmbot
```

The image is CPU-only (the committed pipeline is OpenCV-on-CPU; ~1 s per
piece) and runs as a non-root user in accessible mode by default.

### Exporting template grids

```bash
# Export at default DPI (150), fade (--alpha 0.5) and the template's default rotation
python -m wcmbot.cli.export_grid maze_puzzle

# Custom DPI / template opacity / rotation (0 or 180) / output path
python -m wcmbot.cli.export_grid grass_puzzle --dpi 300 --alpha 0.65 --rotation 180 --output out.png

# List available templates
python -m wcmbot.cli.export_grid --list
```

The sheet is a placement reference: every cell carries an `R<row>`/`C<col>`
label sized to fill most of the cell (plus row/column numbers in the margin),
drawn on the matcher's own
calibrated grid, so a label names exactly the row/column the app reports for a
piece in that cell. `--alpha` is the template opacity in (0, 1]: lower values
fade the picture toward white so the lines and labels stand out (1 = unfaded).
The export is sized from the template's `export_width_cm` registry value,
drawn at the final print resolution (crisp text at any DPI), and embeds the
DPI in the PNG so it prints at true physical size.

### HuggingFace Spaces

Push the repository to a Space; `app.py` is the Spaces entry point and
`requirements.txt` the dependency list (core deps only — no extras). The CPU
pipeline is the reference deployment. Releases sync automatically: pushing a
`v*` tag runs `.github/workflows/hfsync.yml`, which uploads a snapshot with the
`hf` CLI (the Hub only accepts the template/piece images through its Xet
storage, not as plain Git blobs). CI's `core-deps` job reproduces the Space
install (Python 3.12, `requirements.txt`, gradio pinned to the README's
`sdk_version`) and runs the non-browser suite on it.

The public app accepts image uploads up to 25 MB / 50 megapixels and at most
128 detected regions per batch. Solves run one at a time (180 s limit each);
the shared event queue holds at most 16 waiting events of any kind, so
uploads and cached images are kept for an hour, longer than the worst-case
wait. A solve's results expire after 15 minutes without activity (reviewing
candidates counts as activity).

## Testing

```bash
pytest -v                      # everything: units, the live gate, the browser tests
pytest -m "not browser"        # skip the Playwright tests (they need `playwright install chromium`)
python -m eval.harness         # the frozen ground-truth gate (slow; real images)
ruff format && ruff check      # formatting + lint
```

## Project structure

```
wcmbot/
├── app.py                     # HuggingFace Spaces entry shim
├── docs/                      # Architecture/design notes + rebuild post-mortem
├── media/
│   ├── templates/             # Template images + registry (templates.json)
│   ├── pieces/                # Regression-corpus piece photos
│   └── surveys/               # Example photos for survey templates
├── wcmbot/
│   ├── config.py              # MatcherConfig + overrides
│   ├── segmentation.py        # bg-distance foreground masks
│   ├── normalize.py           # corner/tab/deskew front-end
│   ├── geometry.py            # grid registration + calibration
│   ├── matching/              # representation + backends + search
│   ├── pipeline.py            # prepare_template / find_piece
│   ├── multipiece.py          # multi-piece detection + iteration
│   ├── survey.py              # survey mode: photo -> footprint on an overhead map
│   ├── viz.py                 # rendering primitives + view assembly
│   ├── app/                   # Gradio app (state/views/callbacks/interface)
│   └── cli/                   # export_grid
├── eval/                      # ground-truth gate harness + frozen baselines
└── tests/                     # pytest suites
```

## Technology stack

- **OpenCV** (headless) — segmentation, geometry, correlation
- **NumPy** — array work
- **Gradio** — web interface
- **pytest / Playwright** — testing

The original (pre-rebuild) implementation lives on the `legacy` branch; see
[`docs/rebuild-postmortem.md`](docs/rebuild-postmortem.md) for how and why it
was rebuilt.

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure `ruff format`, `ruff check` and `pytest` pass — the ground-truth gate
   (`python -m eval.harness`) must not regress
5. Submit a pull request

Development expectations (for humans and AI agents alike) are in `AGENTS.md`;
read `docs/architecture.md` before changing the matching pipeline.

## License

See LICENSE file for details.

## Acknowledgments

- OpenCV for computer vision capabilities
- Gradio for the interactive interface
- HuggingFace for deployment platform

### Piece-normalization techniques

The piece-normalization front-end (`wcmbot/normalize.py`) borrows ideas from two
open jigsaw-puzzle solvers. We match each piece **to a known template** rather
than assembling edge-to-edge, so we adopt only their piece-normalization
front-ends (clean mask-derived boundary → corners → per-side flat/tab/hole),
not their assembly cores.

- **[Zolver](https://github.com/Kawaboongawa/Zolver)** (MIT License) — the
  turning-angle (curvature) corner signature in
  `Img/filters.py::my_find_corner_signature`. `wcmbot/normalize.py` reimplements
  this approach from the algorithm; no Zolver source is copied or vendored. Zolver is credited
  (MIT, © its authors) in the header of `wcmbot/normalize.py`, and MIT is
  compatible with this project's GPL-3.0 license.
- **[ralbertazzi/jigsaw-puzzle-solver](https://github.com/ralbertazzi/jigsaw-puzzle-solver)**
  and its [write-up](https://medium.com/data-science/solving-jigsaw-puzzles-with-python-and-opencv-d775ba730660)
  — the Harris-corner + best-fitting-rectangle approach and the
  erosion-difference edge map. That repository has no license, so this is a
  clean-room reimplementation from the public write-up; no code is copied.
