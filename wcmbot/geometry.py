"""Grid registration and pixel<->cell mapping.

**Wave-0 contract (Wave-1 agent B fills the bodies).**

Maps the known ``cols×rows`` grid onto the (cropped) template: cell centres
honouring the ``crop_x``/``crop_y`` border offsets and the template's
**non-uniform aspect** (cell width != cell height in general). Also exposes the
core-side -> scale relation the normalizer uses (one core side ≈ one grid cell).

No grandfathered constants: any tolerance/weight is re-derived or harness-chosen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .config import MatcherConfig


@dataclass(frozen=True)
class GridRegistration:
    """Resolved grid geometry for a specific template image."""

    cols: int
    rows: int
    cell_w: float  # px per column (template interior width / cols)
    cell_h: float  # px per row (template interior height / rows)
    origin_x: float  # interior top-left x (crop offset) in template px
    origin_y: float

    def cell_center(self, row: int, col: int) -> Tuple[float, float]:
        """1-indexed (row, col) -> (x, y) pixel centre."""
        raise NotImplementedError("Wave 1 B: GridRegistration.cell_center")

    def cell_centers(self) -> np.ndarray:
        """All cell centres as an (rows*cols, 2) float array of (x, y)."""
        raise NotImplementedError("Wave 1 B: GridRegistration.cell_centers")

    def px_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        """Pixel -> nearest 1-indexed (row, col), clamped to the grid."""
        raise NotImplementedError("Wave 1 B: GridRegistration.px_to_cell")


def register_grid(
    template_shape: Tuple[int, int], cfg: MatcherConfig
) -> GridRegistration:
    """Build the grid registration for a template of shape (H, W).

    TODO(Wave 1 B): derive interior origin from ``cfg.crop_x``/``crop_y`` and
    ``cell_w``/``cell_h`` from the interior extent / (cols, rows).
    """
    raise NotImplementedError("Wave 1 B: register_grid")


def core_side_to_scale(core_side_px: float, reg: GridRegistration) -> float:
    """Convert a measured piece core-side length (px) to the scale factor that
    maps the piece into template space (core side ≈ one grid cell)."""
    raise NotImplementedError("Wave 1 B: core_side_to_scale")
