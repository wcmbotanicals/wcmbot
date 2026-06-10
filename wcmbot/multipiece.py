"""Multipiece separation + iteration.

**Wave-0 contract (Wave-1 agent D implements region separation).**

Separate a photo of many pieces into per-piece regions, then yield a solved
``MatchPayload`` per piece. The separation method is a bake-off: simple external
contours vs distance-transform/watershed for the crowded ``difficult_multipiece``
grid. Region *ordering* is cosmetic only (the gate scores by **set-match**), so
the legacy ``median(h)*0.6`` row-clustering is demoted to presentation.

**Ownership boundary (do not re-duplicate):** the crop-and-solve loop lives ONLY
here. ``iter_multipiece_payloads`` crops each region from the in-memory BGR array
and matches it via ``pipeline.find_piece`` against a template the caller prepared
**once** (``pipeline.prepare_template``) — no temp-file round-trips, no per-region
template reload, and the pad math is defined once (below). Consumers (the eval
harness, the gate tests, the app) **call this**; they never re-implement region
cropping, the pad constant, or the per-piece solve. The harness owns only the
set-match *scorer*.
"""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from .config import MatcherConfig
from .payload import MatchPayload, MultipieceRegion, PreparedTemplate
from .pipeline import find_piece
from .segmentation import border_foreground_fraction, foreground_mask

# Padding around each detected region before solving, so a tight bbox doesn't
# clip tabs. Single source of truth — no consumer re-hardcodes these. Starting
# references only; Wave-1 D may re-derive or promote them to MatcherConfig.
PAD_FRACTION = 0.06
PAD_MIN_PX = 4

# Piece-separation method (bake-off axis — Wave 2 measures "contours" vs
# "watershed" on the crowded difficult_multipiece grid, then deletes the loser).
# Both implementations live below; this constant selects the shipped one.
SEPARATION_METHOD = "contours"
# Minimum region area to count as a piece (not a speck): a fraction of the image
# area with an absolute floor. Single-sourced here (not a constant smuggled into
# a signature); Wave-1 references, may move to MatcherConfig.
MIN_AREA_FRACTION = 0.002
MIN_AREA_PX = 400
# Distance-transform peak threshold for the watershed separator, as a fraction of
# the per-image max distance. Single-sourced here; Wave-2 may re-derive.
WATERSHED_PEAK_FRAC = 0.5
# Row-clustering tolerance for cosmetic top-to-bottom / left-to-right ordering
# (fraction of median region height). This is the legacy median(h)*0.6 kept
# verbatim — but ordering is presentation only (the gate scores by set-match), so
# it is correctness-irrelevant and a low-priority re-derive candidate, not a
# grandfathered heuristic that affects placement.
ROW_CLUSTER_FRAC = 0.6


def _min_area(image_bgr: np.ndarray) -> int:
    """Speck floor: a fraction of the frame, but never below an absolute px floor."""
    image_area = int(image_bgr.shape[0] * image_bgr.shape[1])
    return max(MIN_AREA_PX, int(image_area * MIN_AREA_FRACTION))


def _multipiece_mask(image_bgr: np.ndarray, cfg: MatcherConfig) -> np.ndarray:
    """Foreground mask for a multi-piece photo. Reuses
    :func:`segmentation.foreground_mask` (the single source of truth for
    foreground detection), then applies a polarity guard: if the photo *border*
    (the table) came out as foreground, the wrong side was selected, so flip.

    This uses the border-fraction test (shared with the threshold path), NOT a
    frame-area ``mean > 0.5`` test — the multipiece grids are densely packed
    (``difficult_multipiece`` has 28 pieces), and an area test would invert a
    correct-but-crowded mask. The border stays background even when pieces fill
    the centre. It is the one polarity guard that also covers HSV mode, where
    ``foreground_mask`` does no border check."""
    mask01 = foreground_mask(image_bgr, cfg)
    if border_foreground_fraction(mask01) > 0.5:  # border selected => flip
        mask01 = (mask01 == 0).astype(np.uint8)
    return mask01


def _region_from_contour(cnt: np.ndarray) -> MultipieceRegion:
    x, y, w, h = cv2.boundingRect(cnt)
    return MultipieceRegion(
        bbox=(int(x), int(y), int(w), int(h)),
        contour=cnt,
        area=float(cv2.contourArea(cnt)),
    )


def _separate_contours(mask01: np.ndarray, min_area: int) -> list[MultipieceRegion]:
    """External-contour separation — fast and robust when pieces don't touch."""
    mask255 = (mask01 > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [_region_from_contour(c) for c in contours if cv2.contourArea(c) >= min_area]


def _separate_watershed(
    mask01: np.ndarray, image_bgr: np.ndarray, min_area: int
) -> list[MultipieceRegion]:
    """Distance-transform + watershed separation — the single committed method
    when ``SEPARATION_METHOD == "watershed"``. Distance peaks seed one marker per
    piece, so this also handles non-touching pieces (each gets its own peak); it
    does NOT silently revert to the contour method (no-fallbacks directive) — an
    empty/peakless mask yields no regions and the harness quantifies that."""
    mask255 = (mask01 > 0).astype(np.uint8) * 255
    dist = cv2.distanceTransform(mask255, cv2.DIST_L2, 5)
    if dist.max() <= 0:  # empty mask — nothing to separate
        return []
    _, peaks = cv2.threshold(dist, WATERSHED_PEAK_FRAC * dist.max(), 255, 0)
    peaks = peaks.astype(np.uint8)
    _, markers = cv2.connectedComponents(peaks)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(mask255, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, peaks)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image_bgr, markers)

    regions: list[MultipieceRegion] = []
    for label in range(2, int(markers.max()) + 1):
        comp = (markers == label).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) >= min_area:
            regions.append(_region_from_contour(cnt))
    return regions


def _order_regions(regions: list[MultipieceRegion]) -> list[MultipieceRegion]:
    """Cosmetic top-to-bottom, then left-to-right ordering. Presentation only —
    the gate scores multipiece by set-match, so order is not a correctness lever."""
    if not regions:
        return regions
    cys = [r.bbox[1] + r.bbox[3] / 2.0 for r in regions]
    heights = np.array([r.bbox[3] for r in regions], dtype=np.float32)
    row_thresh = float(np.median(heights) * ROW_CLUSTER_FRAC)

    rows: list[list[int]] = []  # each row is a list of region indices
    row_cys: list[float] = []
    for idx in sorted(range(len(regions)), key=lambda i: cys[i]):
        if rows and abs(cys[idx] - row_cys[-1]) <= row_thresh:
            rows[-1].append(idx)
            row_cys[-1] = float(np.mean([cys[i] for i in rows[-1]]))
        else:
            rows.append([idx])
            row_cys.append(cys[idx])

    ordered: list[MultipieceRegion] = []
    for row in rows:
        row.sort(key=lambda i: regions[i].bbox[0])
        ordered.extend(regions[i] for i in row)
    return ordered


def find_multipiece_regions(
    image_bgr: np.ndarray,
    cfg: MatcherConfig,
) -> tuple[list[MultipieceRegion], np.ndarray]:
    """Detect per-piece regions. Returns ``(regions, mask01)``.

    Segments via the shared foreground detector, separates pieces by the
    committed :data:`SEPARATION_METHOD` (contours vs distance-transform/
    watershed bake-off), filters specks by :func:`_min_area`, then applies
    cosmetic ordering.
    """
    mask01 = _multipiece_mask(image_bgr, cfg)
    min_area = _min_area(image_bgr)
    if SEPARATION_METHOD == "watershed":
        regions = _separate_watershed(mask01, image_bgr, min_area)
    else:
        regions = _separate_contours(mask01, min_area)
    return _order_regions(regions), mask01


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


def iter_region_crops(
    image_bgr: np.ndarray,
    cfg: MatcherConfig,
) -> Iterator[tuple[int, MultipieceRegion, np.ndarray]]:
    """Yield ``(region_index, region, padded_crop_bgr)`` for each detected piece.

    The detect+crop half of the multipiece loop, exposed so diagnostics (e.g.
    the harness's tabs-only mode) can reach per-piece crops without re-spelling
    the region detection or pad math. ``region_index`` is 1-based.
    """
    regions, _ = find_multipiece_regions(image_bgr, cfg)
    for idx, region in enumerate(regions, start=1):
        yield idx, region, _padded_region_crop(image_bgr, region.bbox)


def iter_multipiece_payloads(
    image_bgr: np.ndarray,
    template: PreparedTemplate,
    cfg: MatcherConfig,
) -> Iterator[tuple[int, MultipieceRegion, MatchPayload]]:
    """Yield ``(region_index, region, payload)`` for each detected piece.

    Detects regions (via :func:`iter_region_crops`), then matches each padded
    crop against the caller's already-prepared ``template`` via ``find_piece``
    (no per-region template reload). This is the single home for multipiece
    crop+solve; ``region_index`` is 1-based and placement order is cosmetic. The
    region is yielded alongside its payload so presentation (the overview
    overlay) never re-runs region detection to recover it.
    """
    for idx, region, crop_bgr in iter_region_crops(image_bgr, cfg):
        yield idx, region, find_piece(crop_bgr, template, cfg)
