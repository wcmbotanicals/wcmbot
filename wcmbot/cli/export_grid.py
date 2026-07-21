"""Export a puzzle template with its grid overlay to a print-ready PNG.

Usage:
    python -m wcmbot.cli.export_grid <template_id> [--dpi DPI] [--output PATH]
                                     [--rotation {0,90,180,270}]
    python -m wcmbot.cli.export_grid --list

The export is sized so the *template portion* (excluding the label margins)
prints at the registry's ``export_width_cm`` at the requested DPI; the DPI is
embedded in the PNG's ``pHYs`` chunk (written directly — nine bytes of stdlib
``struct`` + ``zlib.crc32`` — so the CLI needs no Pillow dependency).

Display note: the grid drawn here is the uniform display grid, not the
die-cut :class:`~wcmbot.config.GridCalibration` lattice — calibration offsets
are a few template pixels (sub-millimetre at print scale) and belong to
matching, not to a printed reference sheet.
"""

from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

import cv2

from ..imaging import bgr_to_rgb, crop_border, load_bgr, rgb_to_bgr, rotate_quadrant
from ..templates import TemplateRegistry, load_template_registry
from ..viz import draw_grid_on_template

_CM_PER_INCH = 2.54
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
    dpi: int = 150,
    output_path: str | Path | None = None,
    rotation: int | None = None,
    registry: TemplateRegistry | None = None,
) -> Path:
    """Render ``template_id``'s grid overlay and write a DPI-tagged PNG.

    ``rotation`` defaults to the template's registry ``default_rotation``.
    Returns the written path. Prints a physical-size report (the margins added
    by the grid overlay are included in the totals).
    """
    registry = registry or load_template_registry()
    spec = registry.get(template_id)

    template_bgr = load_bgr(str(spec.template_path))
    cropped = crop_border(template_bgr, spec.crop_x, spec.crop_y)
    if rotation is None:
        rotation = spec.default_rotation
    rotated_rgb = bgr_to_rgb(rotate_quadrant(cropped, rotation))

    print(
        f"Applying grid overlay ({spec.rows} rows × {spec.cols} cols, "
        f"rotation: {rotation}°)..."
    )
    with_grid = draw_grid_on_template(
        rotated_rgb, spec.rows, spec.cols, rotation=rotation
    )

    # Scale so the template portion prints at export_width_cm; the label
    # margins ride along at the same scale.
    template_h, template_w = rotated_rgb.shape[:2]
    grid_h, grid_w = with_grid.shape[:2]
    pixels_per_cm = dpi / _CM_PER_INCH
    scale = (spec.export_width_cm * pixels_per_cm) / template_w
    target_w, target_h = round(grid_w * scale), round(grid_h * scale)

    print(f"Resizing to {target_w}×{target_h} pixels ({dpi} DPI)...")
    resized = cv2.resize(
        with_grid, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4
    )

    if output_path is None:
        out = Path("output") / f"{template_id}_grid_{dpi}dpi.png"
    else:
        out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ok, encoded = cv2.imencode(".png", rgb_to_bgr(resized))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    out.write_bytes(_png_with_dpi(encoded.tobytes(), dpi))

    template_height_cm = spec.export_width_cm * (template_h / template_w)
    total_width_cm = spec.export_width_cm * (grid_w / template_w)
    total_height_cm = template_height_cm * (grid_h / template_h)
    margin_cm = (total_width_cm - spec.export_width_cm) / 2
    print(f"✓ Exported to: {out}")
    print(f"  Pixel size: {target_w}×{target_h} @ {dpi} DPI")
    print(f"  Template: {spec.export_width_cm:.1f} cm × {template_height_cm:.1f} cm")
    print(
        f"  With margins: {total_width_cm:.1f} cm × {total_height_cm:.1f} cm "
        f"(±{margin_cm:.1f} cm margins)"
    )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Export a puzzle template with grid overlay to PNG"
    )
    parser.add_argument("template", nargs="?", help="Template ID (e.g. 'grass_puzzle')")
    parser.add_argument(
        "--dpi", type=int, default=150, help="Dots per inch (default: 150)"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file path (default: output/{template}_grid_{dpi}dpi.png)",
    )
    parser.add_argument(
        "--rotation",
        type=int,
        choices=[0, 90, 180, 270],
        help="Template rotation in degrees (default: the template's default_rotation)",
    )
    parser.add_argument("--list", action="store_true", help="List available templates")
    args = parser.parse_args(argv)

    try:
        registry = load_template_registry()
        if args.list:
            print("Available templates:")
            for spec in registry.templates.values():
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
            output_path=args.output,
            rotation=args.rotation,
            registry=registry,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
