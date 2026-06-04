"""Grid registration and pixel<->cell mapping.

**Wave-0 contract (Wave-1 agent B fills the bodies).**

Maps the known ``cols×rows`` grid onto the template. The non-puzzle border is
stripped **upstream** by ``imaging.crop_border`` (see ``config.crop_x``/``crop_y``),
so this registers the grid over the full given (already-cropped) extent — origin
normally ``(0, 0)`` — honouring the template's **non-uniform aspect** (cell width
!= cell height in general). Also exposes the core-side -> scale relation the
normalizer uses (one core side ≈ one grid cell). ``crop_*`` is NOT consumed here.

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
        raise NotImplementedError("Wave 1 B: GridRegistration.cell_center")

    def cell_centers(self) -> np.ndarray:
        """All cell centres as an (rows*cols, 2) float array of (x, y)."""
        raise NotImplementedError("Wave 1 B: GridRegistration.cell_centers")

    def px_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Pixel -> nearest 1-indexed (row, col), clamped to the grid."""
        raise NotImplementedError("Wave 1 B: GridRegistration.px_to_cell")


def register_grid(
    template_shape: tuple[int, int], cfg: MatcherConfig
) -> GridRegistration:
    """Build the grid registration for a (already border-cropped) template of
    shape (H, W).

    TODO(Wave 1 B): ``cell_w``/``cell_h`` from the extent / (cols, rows), origin
    ``(0, 0)``. ``cfg.crop_x``/``crop_y`` are consumed upstream by
    ``imaging.crop_border``, not here.
    """
    raise NotImplementedError("Wave 1 B: register_grid")


def core_side_to_scale(core_side_px: float, reg: GridRegistration) -> float:
    """Convert a measured piece core-side length (px) to the scale factor that
    maps the piece into template space (core side ≈ one grid cell)."""
    raise NotImplementedError("Wave 1 B: core_side_to_scale")
