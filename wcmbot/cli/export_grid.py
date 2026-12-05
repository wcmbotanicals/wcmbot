"""Export a puzzle template with its grid overlay to a print-ready PNG.

Usage:
    python -m wcmbot.cli.export_grid <template_id> [--dpi DPI] [--alpha ALPHA]
                                     [--rotation {0,180}] [--output PATH]
    python -m wcmbot.cli.export_grid --list

The sheet is the reference to lay physical pieces on: the template, faded
toward white paper (``--alpha`` = template opacity, default
:data:`~wcmbot.viz.PRINT_TEMPLATE_ALPHA`) so the grid and labels stand out,
with its grid lines, an ``R<row>``/``C<col>`` label in every cell and row/col
numbers in the margin.

The grid is the **matcher's own lattice** — ``prepare_template(...).grid``
for the chosen rotation, die-cut calibration included — so every label names
exactly the ``(row, col)`` the app reports for a piece in that cell. (A uniform
extent/count split is off by up to ~4 mm horizontally / ~2 mm vertically at
66 cm — about a fifth of a cell.) Rotation is 0/180 only
(:data:`~wcmbot.geometry.TEMPLATE_ROTATIONS`).

The template is resized to print resolution *first* and the overlay drawn at
final pixel size (sizes derive from the on-page cell pitch), so text is crisp
at any DPI. The template portion (excluding the label margins) prints at the
registry's ``export_width_cm``; the DPI is embedded in the PNG's ``pHYs``
chunk (written directly — nine bytes of stdlib ``struct`` + ``zlib.crc32`` —
so the CLI needs no Pillow dependency).
"""

from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

import cv2

from ..geometry import TEMPLATE_ROTATIONS
from ..imaging import resize, rgb_to_bgr
from ..pipeline import prepare_registered_template
from ..templates import TemplateRegistry, load_template_registry
from ..viz import (
    PRINT_GRID_STYLE,
    PRINT_TEMPLATE_ALPHA,
    check_alpha,
    draw_grid_on_template,
    fade_toward_white,
    grid_margin,
)

_CM_PER_INCH = 2.54
DEFAULT_DPI = 150
# PNG layout: 8-byte signature + IHDR chunk (4 length + 4 type + 13 data +
# 4 CRC). Ancillary chunks such as pHYs may appear anywhere after IHDR and
# before IDAT, so inserting at this fixed offset is always valid.
_PNG_PHYS_OFFSET = 8 + 25


def _png_with_dpi(png_bytes: bytes, dpi: int) -> bytes:
    """Insert a ``pHYs`` chunk (pixels-per-metre, unit=metre) after IHDR."""
    ppm = round(dpi / (_CM_PER_INCH / 100))
    data = struct.pack(">IIB", ppm, ppm, 1)
    chunk = (
        struct.pack(">I", len(data))
        + b"pHYs"
        + data
        + struct.pack(">I", zlib.crc32(b"pHYs" + data))
    )
    return png_bytes[:_PNG_PHYS_OFFSET] + chunk + png_bytes[_PNG_PHYS_OFFSET:]


def export_template_grid(
    template_id: str,
    *,
    dpi: int = DEFAULT_DPI,
    alpha: float = PRINT_TEMPLATE_ALPHA,
    output_path: str | Path | None = None,
    rotation: int | None = None,
    registry: TemplateRegistry | None = None,
) -> Path:
    """Render ``template_id``'s print sheet and write a DPI-tagged PNG.

    ``alpha`` is the template opacity in (0, 1] (1 = unfaded). ``rotation``
    (0 or 180) defaults to the template's registry ``default_rotation``.
    Returns the written path. Prints a physical-size report (the label margins
    are included in the totals).
    """
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError(f"dpi must be a positive integer, got {dpi!r}")
    registry = registry or load_template_registry()
    spec = registry.get(template_id)
    if spec.kind != "jigsaw":
        raise ValueError(
            f"Template {template_id!r} is a {spec.kind} map: it has no piece grid "
            "to export"
        )
    if rotation is None:
        rotation = spec.default_rotation

    _, prepared = prepare_registered_template(spec, rotation=rotation)
    template_h, template_w = prepared.shape
    pixels_per_cm = dpi / _CM_PER_INCH
    page_w = round(spec.export_width_cm * pixels_per_cm)
    page_h = round(template_h * page_w / template_w)

    print(
        f"Rendering {spec.rows}×{spec.cols} grid at {page_w}×{page_h} px "
        f"({dpi} DPI, rotation {rotation}°, template alpha {alpha:g})..."
    )
    # Fade at template resolution, where it is cheap (a per-pixel affine map
    # commutes with resampling up to rounding); then resize to print resolution
    # BEFORE drawing, carrying the lattice through the same resize.
    page = resize(
        fade_toward_white(prepared.rgb, alpha),
        (page_w, page_h),
        # LANCZOS4 for the usual upscale to print DPI, imaging's shrink default
        interpolation=cv2.INTER_LANCZOS4 if page_w > template_w else None,
    )
    grid = prepared.grid.scaled(page_w / template_w, page_h / template_h)
    sheet = draw_grid_on_template(page, grid, style=PRINT_GRID_STYLE)

    if output_path is None:
        out = Path("output") / f"{template_id}_grid_{dpi}dpi.png"
    else:
        out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ok, encoded = cv2.imencode(".png", rgb_to_bgr(sheet))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    out.write_bytes(_png_with_dpi(encoded.tobytes(), dpi))

    sheet_h, sheet_w = sheet.shape[:2]
    margin_cm = grid_margin(grid) / pixels_per_cm
    print(f"✓ Exported to: {out}")
    print(f"  Pixel size: {sheet_w}×{sheet_h} @ {dpi} DPI")
    print(
        f"  Template: {page_w / pixels_per_cm:.1f} cm × {page_h / pixels_per_cm:.1f} cm"
    )
    print(
        f"  With margins: {sheet_w / pixels_per_cm:.1f} cm × "
        f"{sheet_h / pixels_per_cm:.1f} cm (±{margin_cm:.1f} cm margins)"
    )
    return out


def _opacity(text: str) -> float:
    """argparse type for ``--alpha``: a template opacity in (0, 1]."""
    try:
        return check_alpha(float(text))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _positive_int(text: str) -> int:
    """argparse type for strictly positive integer values."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer") from None
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export a puzzle template with grid overlay to PNG"
    )
    parser.add_argument("template", nargs="?", help="Template ID (e.g. 'grass_puzzle')")
    parser.add_argument(
        "--dpi",
        type=_positive_int,
        default=DEFAULT_DPI,
        help=f"Dots per inch (default: {DEFAULT_DPI})",
    )
    parser.add_argument(
        "--alpha",
        type=_opacity,
        default=PRINT_TEMPLATE_ALPHA,
        help=(
            "Template opacity in (0, 1]: lower fades the picture toward white "
            "so labels and lines stand out; 1 = unfaded "
            f"(default: {PRINT_TEMPLATE_ALPHA})"
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file path (default: output/{template}_grid_{dpi}dpi.png)",
    )
    parser.add_argument(
        "--rotation",
        type=int,
        choices=TEMPLATE_ROTATIONS,
        help="Template rotation in degrees (default: the template's default_rotation)",
    )
    parser.add_argument("--list", action="store_true", help="List available templates")
    args = parser.parse_args(argv)

    try:
        registry = load_template_registry()
        if args.list:
            print("Available templates:")
            for spec in registry.templates.values():
                if spec.kind != "jigsaw":
                    continue  # survey maps have no grid to print
                print(f"  - {spec.template_id}: {spec.label}")
                print(
                    f"    ({spec.rows}×{spec.cols} grid, "
                    f"export width: {spec.export_width_cm} cm)"
                )
            return
        if args.template is None:
            parser.error("template is required unless --list is used")
        export_template_grid(
            args.template,
            dpi=args.dpi,
            alpha=args.alpha,
            output_path=args.output,
            rotation=args.rotation,
            registry=registry,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
