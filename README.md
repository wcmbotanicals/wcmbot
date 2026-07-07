---
title: Wcmbot
emoji: 🌖
colorFrom: gray
colorTo: red
sdk: gradio
sdk_version: 6.1.0
app_file: app.py
pinned: false
license: gpl-3.0
short_description: It's the WCMBot
---

# 🧩 WCMBot

A Gradio web application that helps solve jigsaw puzzles by identifying where individual pieces fit in a template image using computer vision techniques.

## Features

- **Upload puzzle piece images** and automatically find their position in the template
- **Multiple matching methods**: Choose between traditional template matching or AI-powered feature matching (SIFT-LightGlue, etc.)
- **Automatic tab/tab inference** (no manual input required)
- **Multi-match visualization** with the same diagnostic subplots as the CLI workflow
- **Zoomable/pannable plots** using Plotly for interactive exploration of match results
- **Confidence scoring** for match quality
- **Grid overlay on template** showing row and column numbers (enabled by default) with customizable display
- **Multipiece mode (batch)**: upload a photo containing multiple pieces and solve them in sequence
- **Export template grids** to high-quality PNG images with configurable DPI and rotation support
- **Template rotation** in 90° increments for different puzzle orientations
- **Interactive Gradio interface** with modern UI/UX
- **HuggingFace Spaces ready**
- **Fully tested** with Playwright E2E tests

## How It Works

The application uses an improved pipeline inspired by `1.py`:

1. **Background-distance segmentation**: Models the background colour from the photo's border band and thresholds each pixel's distance to it (plus morphological cleanup) — no per-template colour tuning
2. **Tab-aware scaling**: Estimates scale using puzzle grid cell sizes and inferred tab/tab counts
3. **Binary template matching**: Runs multi-scale, multi-rotation correlation on binary patterns with top-N ranking
4. **Interactive diagnostics**: Displays multi-panel plots directly in the web UI with next/previous navigation

## Installation

### Prerequisites

- Python 3.10 or higher
- Either:
	- `uv` (recommended), or
	- `pip`

### Setup

1. Clone the repository:
```bash
git clone https://github.com/wcmbotanicals/wcmbot.git
cd wcmbot
```

2. Install dependencies:
```bash
# Recommended
uv sync --extra dev

# Or with pip
pip install -e ".[dev]"
```

3. Install Playwright browsers (for testing):
```bash
playwright install
```

## Usage

### Running the Gradio App

Simply run:
```bash
uv run python app.py
```

Or, if you installed with pip:
```bash
python app.py
```

The app will launch the Gradio interface in your browser.

Optional flags:
```bash
# Make accessible on your LAN (binds 0.0.0.0)
uv run python app.py --accessible

# Enable Torch acceleration (uses MPS/CUDA if available)
uv run python app.py --gpu
```

### Running with Docker

The project includes a Dockerfile configured for GPU support. To build and run the Docker image:

1. **Build the Docker image**:
```bash
docker build -t wcmbot .
```

2. **Run the Docker container with GPU support**:
```bash
docker run --gpus all -p 7860:7860 wcmbot
```

This will:
- Enable all available GPUs with `--gpus all`
- Map port 7860 from the container to your host machine (access the app at `http://localhost:7860`)
- Run the app in accessible mode by default

**Prerequisites for Docker GPU support:**
- Docker with NVIDIA Container Toolkit installed ([installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html))
- NVIDIA GPU with CUDA support

### Using the Interface

1. **View the template** - The puzzle template is displayed on the right side with a grid overlay showing row and column numbers
2. **Toggle grid** - Enable/disable the grid overlay using the "Show Grid" checkbox in the Settings accordion
3. **Upload a piece** - Click the upload area or drag and drop a puzzle piece image
4. **Find the match** - Matching runs automatically after upload (or click "Find Piece Location")
5. **View results** - See the highlighted position on the template with confidence score
6. **Explore matches** - Use zoomable/pannable Plotly views to inspect match details and navigate between top matches
7. **Rotate template** - Use the template rotation control to view the puzzle in different orientations (90° increments)

Multipiece mode:
- Enable "Multipiece mode (batch)" to detect multiple pieces in one upload and solve them in sequence.
- Use the per-piece "Next candidate" controls to cycle candidate placements per detected piece.

### Exporting Template Grids

Use the `export_template_grid.py` script to export high-quality PNG images of puzzle templates with grids:

```bash
# Export a template at default DPI (150) with default rotation
python export_template_grid.py sample_puzzle

# Export with custom DPI
python export_template_grid.py sample_puzzle --dpi 100

# Export with rotation (0, 90, 180, or 270 degrees)
python export_template_grid.py sample_puzzle --rotation 90

# Export to a custom location
python export_template_grid.py sample_puzzle --output ~/my_templates/

# List all available templates
python export_template_grid.py --list
```

The script automatically calculates the physical dimensions based on the `export_width_cm` parameter in your template configuration.

### HuggingFace Spaces

To deploy to HuggingFace Spaces:

1. Create a new Space on HuggingFace
2. Push this repository to the Space
3. The `app.py` file will automatically be detected and run

## Testing

The project includes comprehensive E2E test coverage using Playwright:

### Run E2E Tests

```bash
pytest test_gradio.py -v
```

### Run All Tests

```bash
pytest -v
```

## Project Structure

```
wcmbot/
├── app.py                         # Gradio interface
├── export_template_grid.py        # Export templates with grids as PNG
├── media/
│   ├── templates/                 # Template images + registry
│   │   ├── templates.json
│   │   ├── sample_puzzle.png
│   │   └── grass_puzzle.png
│   └── pieces/                    # Sample piece images
│       ├── sample_puzzle/
│       └── grass_puzzle/
├── wcmbot/
│   ├── matcher.py                 # Matching pipeline
│   ├── solving.py                 # Reusable solve helpers
│   ├── multipiece.py              # Multipiece detection
│   ├── template_settings.py       # Template registry loader
│   └── viz.py                     # Rendering helpers
└── tests/                         # Pytest + Playwright tests
```

## Technology Stack

- **Gradio**: Web interface framework
- **OpenCV**: Computer vision and image matching
- **Pillow**: Image processing
- **NumPy**: Numerical operations
- **Plotly**: Interactive zoomable/pannable visualizations
- **pytest**: Testing framework
- **Playwright**: Browser automation for E2E tests
- **vismatch** (optional): AI-powered feature matching with 50+ deep learning models

## How the Matching Works

The matcher supports two methods: **template matching** (default) and **AI-powered feature matching** (optional).

### Template Matching (Default)

The template matcher mirrors the performant notebook script:

1. **Background-distance segmentation**: The background colour is modelled from the photo's border band; each pixel's distance to it is thresholded, followed by morphological cleanup and largest-component filtering (no per-template colour ranges)
2. **Tab-aware scaling**: Estimates the correct template scale from grid cell dimensions and tab counts
3. **Binary correlation**: Runs multi-scale, multi-rotation normalized cross-correlation on blurred binary masks with aggressive duplicate suppression
4. **Top-N ranking**: Keeps several high-confidence candidates, attaches contours, and prepares data for plotting

### AI-Powered Feature Matching (Optional)

The AI matcher uses deep learning models from the [vismatch](https://github.com/gmberton/vismatch) library to find correspondences between puzzle pieces and the template. This method can offer similar or better performance in some cases, especially for pieces with complex textures or when traditional template matching struggles.

**Features:**
- Uses state-of-the-art feature matching models like SIFT-LightGlue
- Automatically estimates piece location, rotation, and scale from keypoint matches
- Raises an error if matching fails (no silent fallback)

**Installation:**
```bash
# Install with AI matching support
pip install -e ".[ai]"

# Or for GPU acceleration
pip install -e ".[gpu]"  # includes vismatch
```

**Usage:**
```python
from wcmbot.matcher import build_matcher_config, find_piece_in_template

# Enable AI matching with SIFT-LightGlue
config = build_matcher_config(overrides={
    "use_ai_matching": True,
    "ai_model": "sift-lightglue",  # or other vismatch models
    "ai_device": "cpu",  # or "cuda" for GPU
})

payload = find_piece_in_template(
    "piece.jpg",
    "template.png",
    tabs_x=1,
    tabs_y=1,
    matcher_config=config,
)
```

**Available AI Models:**
The vismatch library supports 50+ models including:
- `sift-lightglue` (recommended starting point)
- `superpoint-lightglue`
- `disk-lightglue`
- `dedode`
- `loftr`
- And many more (see [vismatch documentation](https://github.com/gmberton/vismatch))

### Configuration

The matcher can be configured via these constants in `matcher.py`:
- `COLS`, `ROWS`: Grid dimensions (36x28)
- `EST_SCALE_WINDOW`: Scale factors to test around the tab-aware estimate
- `ROTATIONS`: Rotation angles to test
- `TOP_MATCH_COUNT`: How many best matches to keep for review
- `TAB_WIDTH_FRAC`: Contribution of each tab to the estimated full width/height

### Built-In Visual Debugging

The Gradio app renders the same diagnostic panels that the offline script produced (template, masks, zoom views, etc.) and lets you cycle through the ranked matches. There's no environment toggle needed—just upload a piece and use the on-screen arrows.

## Deployment

### Local Deployment

```bash
python app.py
```

### Docker (Optional)

Create a `Dockerfile`:
```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["python", "app.py"]
```

Build and run:
```bash
docker build -t jigsaw-puzzle .
docker run -p 7860:7860 jigsaw-puzzle
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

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
  `Img/filters.py::my_find_corner_signature`. Method Z reimplements this approach
  from the algorithm; no Zolver source is copied or vendored. Zolver is credited
  (MIT, © its authors) in the header of `wcmbot/normalize.py`, and MIT is
  compatible with this project's GPL-3.0 license.
- **[ralbertazzi/jigsaw-puzzle-solver](https://github.com/ralbertazzi/jigsaw-puzzle-solver)**
  and its [write-up](https://medium.com/data-science/solving-jigsaw-puzzles-with-python-and-opencv-d775ba730660)
  — the Harris-corner + best-fitting-rectangle approach and the
  erosion-difference edge map. That repository has no license, so this is a
  clean-room reimplementation from the public write-up; no code is copied.
