"""Multipiece separation + iteration.

**Wave-0 contract (Wave-1 agent D, with a separation bake-off).**

Separate a photo of many pieces into per-piece regions, then yield a solved
``MatchPayload`` per piece. The separation method is a bake-off: simple external
contours vs distance-transform/watershed for the crowded ``difficult_multipiece``
grid. Region *ordering* is cosmetic only (the gate scores by **set-match**), so
the legacy ``median(h)*0.6`` row-clustering is demoted to presentation.

The harness owns the set-match scorer; this module just produces regions/payloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import numpy as np

from .config import MatcherConfig
from .payload import MatchPayload


@dataclass
class MultipieceRegion:
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    contour: np.ndarray
    area: float


def find_multipiece_regions(
    image_bgr: np.ndarray,
    cfg: MatcherConfig,
    *,
    min_area_frac: float = 0.002,
) -> Tuple[List[MultipieceRegion], np.ndarray]:
    """Detect per-piece regions. Returns (regions, mask01).

    TODO(Wave 1 D): segment via ``segmentation.get_segmenter``, then separate
    (bake-off: contours vs distance-transform/watershed). Re-derive
    ``min_area_frac`` and any clustering threshold; old values are references.
    """
    raise NotImplementedError("Wave 1 D: find_multipiece_regions")


def iter_multipiece_payloads(
    image_bgr: np.ndarray,
    template_image_path: str,
    cfg: MatcherConfig,
    *,
    template_rotation: Optional[int] = None,
) -> Iterator[Tuple[int, MatchPayload]]:
    """Yield (region_index, MatchPayload) for each detected piece.

    TODO(Wave 1 D / Wave 2): crop each region (with small pad) and run the
    single-piece pipeline; placement order is cosmetic.
    """
    raise NotImplementedError("Wave 1 D: iter_multipiece_payloads")
    yield  # pragma: no cover - makes this a generator for the type checker
