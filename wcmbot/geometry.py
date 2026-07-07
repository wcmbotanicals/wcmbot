"""Grid registration and pixel<->cell mapping.

**Wave-1 (agent B).** Maps the known ``cols×rows`` grid onto the template. The
non-puzzle border is stripped **upstream** by ``imaging.crop_border`` (see
``config.crop_x``/``crop_y``), so this registers the grid over the full given
(already-cropped) extent — origin ``(0, 0)`` — honouring the template's
**non-uniform aspect** (cell width != cell height in general). Also exposes the
core-side -> scale relation the normalizer uses (one core side ≈ one grid cell).
``crop_*`` is NOT consumed here.

No grandfathered constants: any tolerance/weight is re-derived or harness-chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import MatcherConfig


@dataclass(frozen=True, slots=True)
class GridRegistration:
    """Resolved grid geometry for a specific template image."""

    cols: int
    rows: int
    cell_w: float  # px per column (template interior width / cols)
    cell_h: float  # px per row (template interior height / rows)
    origin_x: float  # grid origin x in (cropped) template px — normally 0
    origin_y: float

    def cell_center(self, row: int, col: int) -> tuple[float, float]:
        """1-indexed (row, col) -> (x, y) pixel centre."""
        x = self.origin_x + (col - 0.5) * self.cell_w
        y = self.origin_y + (row - 0.5) * self.cell_h
        return (x, y)

    def cell_centers(self) -> np.ndarray:
        """All cell centres as an (rows*cols, 2) float array of (x, y),
        row-major (row outer, col inner) so index ``(r-1)*cols + (c-1)`` is the
        centre of 1-indexed cell ``(r, c)``."""
        cols = np.arange(1, self.cols + 1, dtype=np.float64)
        rows = np.arange(1, self.rows + 1, dtype=np.float64)
        xs = self.origin_x + (cols - 0.5) * self.cell_w
        ys = self.origin_y + (rows - 0.5) * self.cell_h
        gx, gy = np.meshgrid(xs, ys)  # both (rows, cols)
        return np.stack([gx.ravel(), gy.ravel()], axis=1)

    def px_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Pixel -> 1-indexed (row, col) of the cell containing it, clamped to
        the grid."""
        col = int(np.floor((x - self.origin_x) / self.cell_w)) + 1
        row = int(np.floor((y - self.origin_y) / self.cell_h)) + 1
        col = min(max(col, 1), self.cols)
        row = min(max(row, 1), self.rows)
        return (row, col)


def register_grid(
    template_shape: tuple[int, int], cfg: MatcherConfig
) -> GridRegistration:
    """Build the grid registration for a (already border-cropped) template of
    shape (H, W). The naive cell size is the extent / (cols, rows) with origin
    ``(0, 0)`` — ``cfg.crop_x``/``crop_y`` are consumed upstream by
    ``imaging.crop_border``, not here.

    ``cfg.calibration`` (Wave 2.6) then applies a per-template die-cut correction:
    ``origin = (offset_x, offset_y)`` and ``cell *= (pitch_x, pitch_y)``. Identity
    by default, so an un-calibrated template registers exactly as before (naive
    division, origin 0). The correction is in *this* (post-crop, post-rotation)
    frame — the shipped calibrations were fit at each template's used rotation (0°).
    """
    h, w = int(template_shape[0]), int(template_shape[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"template_shape must be positive, got {template_shape}")
    if cfg.cols <= 0 or cfg.rows <= 0:
        raise ValueError(f"grid must be positive, got cols={cfg.cols} rows={cfg.rows}")
    cal = cfg.calibration
    return GridRegistration(
        cols=cfg.cols,
        rows=cfg.rows,
        cell_w=(w / cfg.cols) * cal.pitch_x,
        cell_h=(h / cfg.rows) * cal.pitch_y,
        origin_x=cal.offset_x,
        origin_y=cal.offset_y,
    )


def core_side_to_scale(core_side_px: float, reg: GridRegistration) -> float:
    """Convert a measured piece core-side length (px) to the scale factor that
    maps the piece into template space (core side ≈ one grid cell).

    The template cell is non-square in general, so the core (≈ one square cell of
    the printed puzzle) is matched against the mean cell side; the search then
    refines within ``cfg.scale_window`` around this estimate.
    """
    if core_side_px <= 0:
        raise ValueError(f"core_side_px must be positive, got {core_side_px}")
    template_cell = 0.5 * (reg.cell_w + reg.cell_h)
    return template_cell / float(core_side_px)
