"""Multipiece separation + iteration.

Separate a photo of many pieces into per-piece regions, then yield a solved
``MatchPayload`` per piece. The committed separation method is **external
contours** — the Wave-2 bake-off measured distance-transform/watershed against
it and watershed lost decisively (17/28 regions detected on the crowded
``difficult_multipiece`` grid vs contours' 28/28: its distance peaks merge
neighbouring pieces, a detection ceiling below the 24-correct gate minimum).
Region *ordering* is cosmetic only (the gate scores by **set-match**), so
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
from .imaging import limit_pixels
from .payload import MatchPayload, MultipieceRegion, PreparedTemplate
from .pipeline import find_piece
from .segmentation import foreground_mask

# Padding around each detected region before solving, so a tight bbox doesn't
# clip tabs. Single source of truth — no consumer re-hardcodes these.
PAD_FRACTION = 0.06
PAD_MIN_PX = 4

# Speck floor, relative to the photo's own pieces rather than its frame: a
# region counts as a piece if its area is at least SPECK_AREA_FRAC of the
# typical piece area (the area-weighted median over candidate regions — specks
# carry almost no area, so they cannot drag it down). The Wave-1 floor was a
# frame fraction (0.2%), which capped the pieces per photo: a 112-piece mosaic
# of the crowded gate grid (each piece ~0.1% of the frame) detected ZERO at
# every working resolution (Wave-4 follow-up). Measured on every repo photo
# (the 3 gate/ungated grids + 3 ungated multi-photos + all singles): whole
# pieces sit at 0.83-1.19x the typical area, the one real speck at 0.002x, so
# any floor in [0.01, 0.8] separates them identically; 0.25 leaves room for
# tab/hole-heavy pieces while still dropping frame-cut slivers too partial to
# place.
SPECK_AREA_FRAC = 0.25
# Absolute noise floor (working-resolution px), applied before the typical
# area is estimated.
MIN_AREA_PX = 400
# Row-clustering tolerance for cosmetic top-to-bottom / left-to-right ordering
# (fraction of median region height). This is the legacy median(h)*0.6 kept
# verbatim — but ordering is presentation only (the gate scores by set-match), so
# it is correctness-irrelevant and a low-priority re-derive candidate, not a
# grandfathered heuristic that affects placement.
ROW_CLUSTER_FRAC = 0.6


def _region_from_contour(cnt: np.ndarray) -> MultipieceRegion:
    x, y, w, h = cv2.boundingRect(cnt)
    return MultipieceRegion(
        bbox=(int(x), int(y), int(w), int(h)),
        contour=cnt,
        area=float(cv2.contourArea(cnt)),
    )


def _separate_contours(mask01: np.ndarray) -> list[MultipieceRegion]:
    """External-contour separation — fast and robust when pieces don't touch."""
    mask255 = (mask01 > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [
        _region_from_contour(c) for c in contours if cv2.contourArea(c) >= MIN_AREA_PX
    ]


def _drop_specks(regions: list[MultipieceRegion]) -> list[MultipieceRegion]:
    """Keep regions of at least :data:`SPECK_AREA_FRAC` of the typical piece
    area (area-weighted median), however many pieces share the frame."""
    if not regions:
        return regions
    areas = np.sort([r.area for r in regions])
    cumulative = np.cumsum(areas)
    typical = areas[np.searchsorted(cumulative, cumulative[-1] / 2)]
    return [r for r in regions if r.area >= SPECK_AREA_FRAC * typical]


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
    image_bgr: np.ndarray, cfg: MatcherConfig
) -> list[MultipieceRegion]:
    """Detect per-piece regions, in ``image_bgr``'s own (full-res) frame.

    Segments via the shared foreground detector at the working resolution
    (``cfg.max_input_px`` — detection only needs piece-scale blobs), separates
    pieces by external contours (the committed method — see module docstring
    for the watershed verdict), drops specks relative to the typical piece
    (:func:`_drop_specks`), maps the regions back to the full-res frame, then
    applies cosmetic ordering. Crops
    are cut from the full-res photo; each is capped again by ``find_piece``.
    No polarity guard is needed: the committed ``bg_distance`` mode defines
    foreground as far-from-border-background by construction, so the table
    border is always background (the retired ``hsv`` mode was the only one
    that could invert the selection).
    """
    work = limit_pixels(image_bgr, cfg.max_input_px)
    regions = _drop_specks(_separate_contours(foreground_mask(work, cfg)))
    if work is not image_bgr:
        sx = image_bgr.shape[1] / work.shape[1]
        sy = image_bgr.shape[0] / work.shape[0]
        regions = [r.scaled(sx, sy) for r in regions]
    return _order_regions(regions)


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
    *,
    regions: list[MultipieceRegion] | None = None,
) -> Iterator[tuple[int, MultipieceRegion, np.ndarray]]:
    """Yield ``(region_index, region, padded_crop_bgr)`` for each detected piece.

    The detect+crop half of the multipiece loop, exposed so diagnostics (e.g.
    the harness's tabs-only mode) can reach per-piece crops without re-spelling
    the region detection or pad math. ``region_index`` is 1-based. ``regions``
    reuses an already-run :func:`find_multipiece_regions` result (the app
    detects once up-front for its overview) instead of re-segmenting.
    """
    if regions is None:
        regions = find_multipiece_regions(image_bgr, cfg)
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
    (no per-region template reload). This is the fail-loud crop+solve
    composition (the eval harness's path); ``region_index`` is 1-based and
    placement order is cosmetic. The region is yielded alongside its payload so
    presentation (the overview overlay) never re-runs region detection to
    recover it. The app instead composes :func:`iter_region_crops` +
    ``find_piece`` itself — same halves, but with a per-piece error boundary
    (one bad crop must not abort a 28-piece batch).
    """
    for idx, region, crop_bgr in iter_region_crops(image_bgr, cfg):
        yield idx, region, find_piece(crop_bgr, template, cfg)
