"""Piece segmentation: photo -> clean binary foreground mask.

**Wave-0 contract (Wave-1 agent A fills the bodies).**

The ``Segmenter`` protocol is the only thing downstream code depends on. The
committed pipeline uses a single classical segmenter; ``RembgSegmenter`` is an
optional accelerator kept *only if the harness shows it helps* (and must degrade
gracefully when ``rembg`` is absent — HF CPU import safety).

Root-cause insight driving this module: the boundary geometry that feeds
``normalize.py`` must come from a **clean mask** (threshold/HSV -> medianBlur ->
close-to-link-broken-edges -> largest-connected-component -> contour smoothing),
never from Canny on the raw photo (which fires on the printed picture content).
The ``mask_boundary`` helper turns that clean mask into a closed boundary via a
morphological gradient / erosion-difference — the foundation for reliable corner
and tab/hole detection.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from .config import MatcherConfig


@runtime_checkable
class Segmenter(Protocol):
    def mask(self, image_bgr: np.ndarray, cfg: MatcherConfig) -> np.ndarray:
        """Return a uint8 mask with values in {0, 1}, same H×W as the input."""
        ...


class ClassicalSegmenter:
    """HSV / threshold / auto segmentation producing a clean mask.

    TODO(Wave 1 A): implement threshold/HSV selection per ``cfg.segmentation``,
    then medianBlur -> close (link broken edges) -> keep-largest-component ->
    contour smoothing. Re-derive kernel sizes/iters; old values in
    ``old/wcmbot/matcher.py`` (``compute_piece_mask`` and friends) are starting
    references only.
    """

    def mask(self, image_bgr: np.ndarray, cfg: MatcherConfig) -> np.ndarray:
        raise NotImplementedError("Wave 1 A: ClassicalSegmenter.mask")


class RembgSegmenter:
    """Optional rembg/U^2-Net background removal -> mask.

    TODO(Wave 1 A): import rembg lazily; raise a clear error if unavailable so
    callers can fall back to ClassicalSegmenter at *selection* time (config), not
    as a runtime fallback.
    """

    def mask(self, image_bgr: np.ndarray, cfg: MatcherConfig) -> np.ndarray:
        raise NotImplementedError("Wave 1 A: RembgSegmenter.mask (optional)")


def mask_boundary(mask01: np.ndarray) -> np.ndarray:
    """Clean closed boundary of a {0,1} mask via erosion-difference.

    TODO(Wave 1 A): return the 1px morphological-gradient boundary (mask minus
    its erosion) as uint8 {0,1}. This is the edge map that replaces Canny-on-raw.
    """
    raise NotImplementedError("Wave 1 A: mask_boundary")


def get_segmenter(cfg: MatcherConfig) -> Segmenter:
    """Resolve the segmenter for ``cfg.segmentation.mode`` (selection, not
    fallback). ``rembg`` mode requires the optional dependency."""
    raise NotImplementedError("Wave 1 A: get_segmenter")
