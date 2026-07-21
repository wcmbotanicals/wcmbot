#!/bin/bash
# Setup script for WCMBot

set -e

echo "🧩 Setting up WCMBot..."

# Install dependencies (prefer uv, fall back to pip)
if command -v uv &> /dev/null; then
    echo "📦 Installing dependencies with uv..."
    uv sync --extra dev
    RUN_PREFIX="uv run"
else
    echo "⚠️  uv not found; falling back to pip. (Install uv with: brew install uv)"
    echo "📦 Installing dependencies with pip..."
    python -m pip install -e ".[dev]"
    RUN_PREFIX=""
fi

# Install Playwright browsers (chromium; used by the Wave-4 browser smoke)
echo "🎭 Installing Playwright browsers..."
if [ -n "$RUN_PREFIX" ]; then
    $RUN_PREFIX playwright install chromium
else
    playwright install chromium
fi

echo ""
echo "✅ Setup complete!"
echo ""
run() { if [ -n "$RUN_PREFIX" ]; then echo "  $RUN_PREFIX $1"; else echo "  $1"; fi }
echo "To start the Gradio interface, run:"
run "python -m wcmbot.app.main"
echo ""
echo "To export template grids to PNG files, run:"
run "python -m wcmbot.cli.export_grid --help"
echo ""
echo "Examples:"
run "python -m wcmbot.cli.export_grid sample_puzzle"
run "python -m wcmbot.cli.export_grid grass_puzzle --dpi 150 --rotation 90"
echo ""
echo "To run tests and the ground-truth gate:"
run "python -m pytest -v"
run "python -m eval.harness"
echo ""
