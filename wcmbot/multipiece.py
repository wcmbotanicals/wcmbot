"""Multipiece separation + iteration.

**Wave-0 contract (Wave-1 agent D implements region separation).**

Separate a photo of many pieces into per-piece regions, then yield a solved
``MatchPayload`` per piece. The separation method is a bake-off: simple external
contours vs distance-transform/watershed for the crowded ``difficult_multipiece``
grid. Region *ordering* is cosmetic only (the gate scores by **set-match**), so
the legacy ``median(h)*0.6`` row-clustering is demoted to presentation.

**Ownership boundary (do not re-duplicate):** the crop-and-solve loop lives ONLY
here. ``iter_multipiece_payloads`` crops each region from the in-memory BGR array
and solves it via ``pipeline.find_piece_in_template_bgr`` — no temp-file
round-trips, and the pad math is defined once (below). Consumers (the eval
harness, the gate tests, the app) **call this**; they never re-implement region
cropping, the pad constant, or the per-piece solve. The harness owns only the
set-match *scorer*.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .config import MatcherConfig
from .payload import MatchPayload
from .pipeline import find_piece_in_template_bgr

# Padding around each detected region before solving, so a tight bbox doesn't
# clip tabs. Single source of truth — no consumer re-hardcodes these. Starting
# references only; Wave-1 D may re-derive or promote them to MatcherConfig.
PAD_FRACTION = 0.06
PAD_MIN_PX = 4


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


def _padded_region_crop(
    image_bgr: np.ndarray, bbox: tuple[int, int, int, int]
) -> np.ndarray:
    """In-memory crop of a region bbox with a small pad (no disk IO)."""
    x, y, w, h = bbox
    pad = max(PAD_MIN_PX, int(min(w, h) * PAD_FRACTION))
    img_h, img_w = image_bgr.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img_w, x + w + pad), min(img_h, y + h + pad)
    return image_bgr[y0:y1, x0:x1].copy()


def iter_multipiece_payloads(
    image_bgr: np.ndarray,
    template_image_path: str,
    cfg: MatcherConfig,
    *,
    template_rotation: int | None = None,
) -> Iterator[tuple[int, MatchPayload]]:
    """Yield ``(region_index, MatchPayload)`` for each detected piece.

    Detects regions, then for each crops the in-memory BGR array (padded) and
    runs the single-piece pipeline via ``find_piece_in_template_bgr``. This is
    the single home for multipiece crop+solve; ``region_index`` is 1-based and
    placement order is cosmetic.
    """
    regions, _ = find_multipiece_regions(image_bgr, cfg)
    for idx, region in enumerate(regions, start=1):
        crop_bgr = _padded_region_crop(image_bgr, region.bbox)
        payload = find_piece_in_template_bgr(
            crop_bgr,
            template_image_path,
            infer_knobs=True,
            auto_align=True,
            template_rotation=template_rotation,
            matcher_config=cfg,
        )
        yield idx, payload
