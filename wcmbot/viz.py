"""Visualization primitives (NumPy/OpenCV only, UI-agnostic).

**Wave-0 contract (Wave-1 agent C).** Port the fiddly geometry from
``old/wcmbot/viz.py`` (grid-overlay label placement, piece-overlay alpha
compositing, multipiece overview) — *reuse the math, retype the code* — and
adapt the overlay to the typed :class:`~wcmbot.payload.Match` (attribute access:
``match.tl``/``match.br``/``match.rot``) instead of the legacy dict.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .multipiece import MultipieceRegion
from .payload import Match

DEFAULT_GRID_MARGIN = 40


def draw_grid_on_template(
    image_rgb: np.ndarray,
    rows: int,
    cols: int,
    *,
    rotation: int = 0,
    margin: int = DEFAULT_GRID_MARGIN,
) -> np.ndarray:
    """Grid overlay with external row/col labels. TODO(Wave 1 C): port."""
    raise NotImplementedError("Wave 1 C: draw_grid_on_template")


def overlay_piece_on_template(
    template_bgr: np.ndarray,
    piece_bgr: np.ndarray,
    piece_mask: np.ndarray,
    match: Match,
    *,
    alpha: float = 0.85,
) -> None:
    """Alpha-composite a (rotated, resized) piece onto the template in-place.
    TODO(Wave 1 C): port, using ``match.tl``/``match.br``/``match.rot``."""
    raise NotImplementedError("Wave 1 C: overlay_piece_on_template")


def build_multipiece_overview(
    grid_bgr: np.ndarray,
    regions: List[MultipieceRegion],
    colors_bgr: List[Tuple[int, int, int]],
    *,
    max_dim: int = 1400,
) -> np.ndarray:
    """Diagnostic overview: detected contours + indices (uses ``region.contour``
    / ``region.bbox``). TODO(Wave 1 C): port."""
    raise NotImplementedError("Wave 1 C: build_multipiece_overview")


def stack_images_vertical(
    images: List[np.ndarray],
    *,
    gap: int = 8,
    background: int = 255,
    max_width: int = 0,
) -> Tuple[Optional[np.ndarray], List[int]]:
    """Stack RGB images vertically. TODO(Wave 1 C): port."""
    raise NotImplementedError("Wave 1 C: stack_images_vertical")
