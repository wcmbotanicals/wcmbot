"""Piece segmentation: photo -> clean binary foreground mask.

**Wave-1 (agent A).** The ``Segmenter`` protocol is the only thing downstream
code depends on. The committed pipeline uses a single classical segmenter;
``RembgSegmenter`` is an optional accelerator kept *only if the harness shows it
helps* (and must degrade gracefully when ``rembg`` is absent — HF CPU import
safety).

Root-cause insight driving this module: the boundary geometry that feeds
``normalize.py`` must come from a **clean mask** (bg-distance/HSV -> medianBlur ->
close-to-link-broken-edges -> largest-connected-component -> contour smoothing),
never from Canny on the raw photo (which fires on the printed picture content).
The ``mask_boundary`` helper turns that clean mask into a closed boundary via a
morphological gradient / erosion-difference — the foundation for reliable corner
and tab/hole detection.

Ownership boundary: foreground *detection* (the bg-distance/HSV + clean-up that is
common to single-piece and multipiece segmentation) lives once in
:func:`foreground_mask`. ``ClassicalSegmenter.mask`` adds single-piece component
selection on top; ``multipiece.find_multipiece_regions`` reuses
:func:`foreground_mask` and keeps *all* components. Neither re-spells the other.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from .config import MatcherConfig


@runtime_checkable
class Segmenter(Protocol):
    def mask(self, image_bgr: np.ndarray, cfg: MatcherConfig) -> np.ndarray:
        """Return a uint8 mask with values in {0, 1}, same H×W as the input."""
        ...


# --------------------------------------------------------------------------- #
# shared foreground detection (single source of truth — A owns it, D reuses it)
# --------------------------------------------------------------------------- #
def _odd(n: int) -> int:
    """Nearest odd integer >= 3 (kernel sizes for medianBlur must be odd)."""
    n = max(3, int(n))
    return n if n % 2 == 1 else n + 1


def border_foreground_fraction(mask01: np.ndarray) -> float:
    """Fraction of the 1px image border that is foreground. A clean piece/grid
    photo has a background border (the table), so a high value means the polarity
    was inverted (we selected the background). Used by multipiece's polarity
    guard (HSV ranges can select the wrong side) — a frame-area test (e.g.
    ``mask.mean() > 0.5``) wrongly inverts a *densely* packed but correct mask,
    whereas the border stays background even when pieces fill the centre. The
    bg-distance mode needs no guard: foreground is far-from-background by
    construction."""
    border = np.concatenate([mask01[0, :], mask01[-1, :], mask01[:, 0], mask01[:, -1]])
    return float(border.mean()) if border.size else 0.0


# Border band used to sample the background colour, as a fraction of the short
# image side (with an absolute floor). The piece sits in the frame interior, so
# the border band is background by construction.
_BG_BORDER_FRAC = 0.02
_BG_BORDER_MIN_PX = 8
# Covariance regularization floor (Lab units², ~sensor/JPEG noise) so a
# perfectly uniform background cannot produce a singular covariance.
_BG_COV_EPS = 1.0


def _border_band_mask(shape: tuple[int, int], band: int) -> np.ndarray:
    """Boolean mask selecting all pixels within ``band`` px of the border."""
    m = np.zeros(shape, dtype=bool)
    m[:band], m[-band:], m[:, :band], m[:, -band:] = True, True, True, True
    return m


def _quad_design(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Quadratic trend-surface design matrix [1, x, y, x², xy, y²] for
    normalized coordinates (stacked on the last axis)."""
    one = np.ones_like(xs)
    return np.stack([one, xs, ys, xs * xs, xs * ys, ys * ys], axis=-1)


def _bg_distance_raw(image_bgr: np.ndarray) -> np.ndarray:
    """Threshold on the distance to the border background colour.

    The Wave-1 Otsu-on-gray threshold failed on real photos (a blue piece on a
    beige table is colour-separable but not luminance-separable: Otsu latched
    onto the dark printed stripes). Instead the background is modelled from the
    border band — which is background by construction — in two parts:

      1. a **quadratic trend surface** per Lab channel (least-squares fit over
         the band, evaluated over the whole frame) absorbs lighting gradients
         and vignetting *spatially*, instead of letting them inflate the
         colour statistics (a global Gaussian whitens away any piece colour
         that resembles *any* border brightness);
      2. a **Mahalanobis distance** on the residual, whitened by the band's
         residual covariance, supplies the channel weighting from measurement
         (wood-grain texture counts less along its own axes) — no hand-picked
         channel weights to grandfather.

    Foreground = far-from-background by construction, so no polarity guard is
    needed. Returns 0/255 uint8 (pre-cleanup)."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    band = max(_BG_BORDER_MIN_PX, int(round(_BG_BORDER_FRAC * min(h, w))))
    in_band = _border_band_mask((h, w), band)
    bys, bxs = np.nonzero(in_band)
    # normalized coords keep the design matrix well-conditioned
    design = _quad_design(bxs / w, bys / h).astype(np.float32)
    band_px = lab[in_band]
    coef, *_ = np.linalg.lstsq(design, band_px, rcond=None)
    resid_band = band_px - design @ coef
    cov = np.cov(resid_band.T) + _BG_COV_EPS * np.eye(3)
    inv = np.linalg.inv(cov).astype(np.float32)

    gy, gx = np.meshgrid(
        np.arange(h, dtype=np.float32) / h,
        np.arange(w, dtype=np.float32) / w,
        indexing="ij",
    )
    trend = _quad_design(gx, gy) @ coef.astype(np.float32)  # (H, W, 3)
    d = [ch - trend[:, :, i] for i, ch in enumerate(cv2.split(lab))]
    dist_sq = sum(
        (inv[i, i] * d[i] * d[i] if i == j else 2.0 * inv[i, j] * d[i] * d[j])
        for i in range(3)
        for j in range(i, 3)
    )
    dist = np.sqrt(np.maximum(dist_sq, 0.0, out=dist_sq), out=dist_sq)
    dist_u8 = np.clip(dist, 0, 255).astype(np.uint8)
    _, th = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def _hsv_raw(
    image_bgr: np.ndarray,
    ranges: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...],
) -> np.ndarray:
    """Union of HSV inRange selections (0/255 uint8, pre-cleanup)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    out = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        out = cv2.bitwise_or(
            out, cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        )
    return out


def foreground_mask(image_bgr: np.ndarray, cfg: MatcherConfig) -> np.ndarray:
    """Detect foreground and clean it (no component selection).

    bg-distance/HSV (per ``cfg.segmentation.mode``) -> medianBlur (despeckle) ->
    morphological close (link broken edges) -> open (shave specks). Returns a
    {0,1} uint8 mask. This is the shared front step for both the single-piece
    segmenter and multipiece separation; ``rembg`` mode is handled by its own
    segmenter, not here.
    """
    seg = cfg.segmentation
    if seg.mode == "hsv":
        if not seg.hsv_ranges:
            # A config error, not a cue to degrade to Otsu — silently switching
            # method would be a hidden fallback (no-fallbacks directive).
            raise ValueError("seg_mode='hsv' requires non-empty seg_hsv_ranges")
        raw = _hsv_raw(image_bgr, seg.hsv_ranges)
    else:  # "bg_distance"
        raw = _bg_distance_raw(image_bgr)

    raw = cv2.medianBlur(raw, _odd(seg.kernel_size))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_odd(seg.kernel_size), _odd(seg.kernel_size))
    )
    if seg.close_iters > 0:
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel, iterations=seg.close_iters)
    if seg.open_iters > 0:
        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel, iterations=seg.open_iters)
    return (raw > 0).astype(np.uint8)


def keep_largest_component(mask01: np.ndarray) -> np.ndarray:
    """Keep only the largest 8-connected foreground component."""
    m = (mask01 > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def fill_holes(mask01: np.ndarray) -> np.ndarray:
    """Fill interior holes: flood the background inward, then OR back the
    complement (the unreached interior holes). A 1px background border is added
    before flooding so the seed is guaranteed background even when the piece
    touches an image corner (flooding only from (0,0) would otherwise fill the
    whole frame)."""
    mask = (mask01 > 0).astype(np.uint8) * 255
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    h, w = padded.shape
    ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff, (0, 0), 255)
    interior_holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return ((mask | interior_holes) > 0).astype(np.uint8)


# --------------------------------------------------------------------------- #
# segmenters
# --------------------------------------------------------------------------- #
class ClassicalSegmenter:
    """Bg-distance / HSV segmentation producing a clean single-piece mask:
    :func:`foreground_mask` -> keep-largest-component -> fill holes -> light
    contour smoothing. Kernel sizes/iters come from ``cfg.segmentation`` and are
    Wave-1 starting references (harness re-derives in Wave 2)."""

    def mask(self, image_bgr: np.ndarray, cfg: MatcherConfig) -> np.ndarray:
        fg = foreground_mask(image_bgr, cfg)
        fg = keep_largest_component(fg)
        fg = fill_holes(fg)
        # contour smoothing: a final close knocks off boundary jaggies that would
        # otherwise create spurious turning-angle peaks in normalize.py.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
        return (fg > 0).astype(np.uint8)


class RembgSegmenter:
    """Optional rembg/U^2-Net background removal -> mask.

    Lazily imports ``rembg`` and raises a clear error if it is unavailable, so a
    caller selects it at *config* time (not as a runtime fallback). The alpha
    matte is thresholded then cleaned with the same component/hole logic as the
    classical path."""

    def mask(self, image_bgr: np.ndarray, cfg: MatcherConfig) -> np.ndarray:
        try:
            from rembg import remove  # noqa: PLC0415 - lazy optional dependency
        except ImportError as exc:  # pragma: no cover - exercised only without rembg
            raise RuntimeError(
                "rembg is not installed; install the optional 'rembg' extra or "
                "select a classical segmentation mode (bg_distance/hsv)."
            ) from exc
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        cut = remove(rgb)
        if cut.ndim == 3 and cut.shape[2] == 4:
            alpha = cut[:, :, 3]
        else:  # some rembg versions return RGB on a black background
            alpha = cv2.cvtColor(cut[:, :, :3], cv2.COLOR_RGB2GRAY)
        fg = (alpha > 127).astype(np.uint8)
        fg = keep_largest_component(fg)
        return fill_holes(fg)


def mask_boundary(mask01: np.ndarray) -> np.ndarray:
    """Clean closed boundary of a {0,1} mask via erosion-difference.

    Returns the 1px internal morphological gradient (mask minus its erosion) as
    uint8 {0,1}. This is the edge map that replaces Canny-on-raw."""
    m = (mask01 > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(m, kernel)
    return (m - eroded).astype(np.uint8)


def get_segmenter(cfg: MatcherConfig) -> Segmenter:
    """Resolve the segmenter for ``cfg.segmentation.mode`` (selection, not
    fallback). ``rembg`` mode requires the optional dependency."""
    if cfg.segmentation.mode == "rembg":
        return RembgSegmenter()
    return ClassicalSegmenter()
