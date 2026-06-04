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

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .config import MatcherConfig
from .payload import MatchPayload


@dataclass(slots=True)
class MultipieceRegion:
    bbox: tuple[int, int, int, int]  # x, y, w, h
    contour: np.ndarray
    area: float


def find_multipiece_regions(
    image_bgr: np.ndarray,
    cfg: MatcherConfig,
) -> tuple[list[MultipieceRegion], np.ndarray]:
    """Detect per-piece regions. Returns (regions, mask01).

    TODO(Wave 1 D): segment via ``segmentation.get_segmenter``, then separate
    (bake-off: contours vs distance-transform/watershed). The min-area and any
    clustering threshold are Wave-1-derived (from ``cfg`` or first principles),
    not blessed constants smuggled into this signature — old values are
    references only.
    """
    raise NotImplementedError("Wave 1 D: find_multipiece_regions")


def iter_multipiece_payloads(
    image_bgr: np.ndarray,
    template_image_path: str,
    cfg: MatcherConfig,
    *,
    template_rotation: int | None = None,
) -> Iterator[tuple[int, MatchPayload]]:
    """Yield (region_index, MatchPayload) for each detected piece.

    TODO(Wave 1 D / Wave 2): crop each region (with small pad) and run the
    single-piece pipeline; placement order is cosmetic.
    """
    raise NotImplementedError("Wave 1 D: iter_multipiece_payloads")
    yield  # pragma: no cover - makes this a generator for the type checker
