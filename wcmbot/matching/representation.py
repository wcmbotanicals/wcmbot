"""Correlation representations (bake-off axis B — Wave 2 ships ONE).

An image -> "field" transform used by the correlation backend. Each
representation owns its *imagery*: the template field (built once per
engine), the piece's base pattern + mask (built once per piece), and the
per-combo ``finalize`` step applied after the search has rotated/scaled the
pattern (the geometry itself — rotate/resize/position — is the search's job).

  - B0 ``binary``      — median-threshold binary, kept **crisp** end to end:
    no pre-binarize or pre-correlate blur, and the pattern is re-thresholded
    after every resize so it stays hard 0/255. This is the legacy *grass*
    configuration (``binarize_blur_ksz: null, match_blur_ksz: null,
    resize_rethreshold: true``) promoted to the only binary form: blurring a
    fine-textured print at piece scale turns it into mid-gray mush that
    correlates ~0.7+ with any bright template region (measured — the legacy
    primary pass mis-placed every grass single under its blurred default,
    which is why those overrides existed). Crispness preserves the
    high-frequency texture that actually discriminates.
  - B1 ``gray_ccoeff`` — grayscale with the masked mean subtracted at
    ``finalize`` (a masked TM_CCOEFF: illumination-robust).
  - B2 ``edge``        — Scharr gradient magnitude, structure-focused
    (targets the low-scoring grass set; print content drives the match, so
    the mask is eroded to keep the piece's physical outline out of it).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import cv2
import numpy as np

# Blur used by the float representations (B1/B2) to soften resize jaggies.
_MATCH_BLUR = (3, 3)
# B2: erosion (px) applied to the mask so the segmentation outline's own edge
# response does not enter the pattern.
_EDGE_MASK_ERODE_PX = 5


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _clahe_gray(rgb: np.ndarray) -> np.ndarray:
    """Grayscale + CLAHE — the legacy pre-threshold contrast normalization."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(_gray(rgb))


@runtime_checkable
class Representation(Protocol):
    def template_field(self, template_rgb: np.ndarray) -> np.ndarray:
        """Template image -> float32 correlation field (built once)."""
        ...

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Piece image + {0,1} mask -> (base pattern float32, mask float32).

        Unrotated/unscaled; the search owns the geometry and calls
        :meth:`finalize` on each rotated/scaled copy."""
        ...

    def finalize(self, pattern: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Per-combo step after rotate/scale: return the masked float32
        pattern the backend correlates against the field."""
        ...


class BinaryRepresentation:
    """B0 — crisp median-threshold binary (see module docstring)."""

    def template_field(self, template_rgb: np.ndarray) -> np.ndarray:
        _, bw = cv2.threshold(
            _clahe_gray(template_rgb), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return bw.astype(np.float32)

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        gray = _clahe_gray(piece_rgb)
        masked = gray[piece_mask > 0]
        threshold = float(np.median(masked)) if masked.size else 127.0
        _, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        mask01 = (piece_mask > 0).astype(np.float32)
        return bw.astype(np.float32) * mask01, mask01

    def finalize(self, pattern: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # re-threshold so resize/tilt interpolation cannot soften the binary
        # (a soft pattern is "mush" that correlates with any bright region —
        # phase tolerance comes from the search's tilt refine, not from blur)
        return np.where(pattern > 127.0, 255.0, 0.0).astype(np.float32) * mask


class GrayCCoeffRepresentation:
    """B1 — grayscale, masked mean subtracted per combo (masked TM_CCOEFF)."""

    def template_field(self, template_rgb: np.ndarray) -> np.ndarray:
        return _gray(template_rgb).astype(np.float32)

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        mask01 = (piece_mask > 0).astype(np.float32)
        return _gray(piece_rgb).astype(np.float32) * mask01, mask01

    def finalize(self, pattern: np.ndarray, mask: np.ndarray) -> np.ndarray:
        weight = float(mask.sum())
        mean = float((pattern * mask).sum()) / weight if weight > 0 else 0.0
        return (pattern - mean) * mask


class EdgeRepresentation:
    """B2 — Scharr gradient magnitude (structure-focused).

    The piece's base pattern stays *gray*; the gradient is taken in
    ``finalize``, i.e. **after** the search has rotated and resized the
    pattern to match resolution. Extracting edges at full piece resolution
    and then downscaling ~20-30x averages the edge map into a featureless
    blur that cannot correlate with the template's match-scale gradients
    (measured: 0/20 singles in that form)."""

    @staticmethod
    def _edges(gray_f32: np.ndarray) -> np.ndarray:
        gx = cv2.Scharr(gray_f32, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(gray_f32, cv2.CV_32F, 0, 1)
        mag = cv2.magnitude(gx, gy)
        return cv2.GaussianBlur(mag, _MATCH_BLUR, 0)

    def template_field(self, template_rgb: np.ndarray) -> np.ndarray:
        return self._edges(_gray(template_rgb).astype(np.float32))

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # Erode the mask so the piece's physical outline (a segmentation
        # artefact, not printed content) stays out of the edge pattern.
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * _EDGE_MASK_ERODE_PX + 1,) * 2
        )
        eroded = cv2.erode((piece_mask > 0).astype(np.uint8), kernel)
        mask01 = eroded.astype(np.float32)
        return _gray(piece_rgb).astype(np.float32) * mask01, mask01

    def finalize(self, pattern: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # gradient at match scale; shrink the mask 1px so the gray->zero step
        # at the mask boundary cannot inject its own edge ring
        inner = cv2.erode((mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
        return self._edges(pattern) * inner.astype(np.float32)


_REGISTRY = {
    "binary": BinaryRepresentation,
    "gray_ccoeff": GrayCCoeffRepresentation,
    "edge": EdgeRepresentation,
}


def get_representation(name: str) -> Representation:
    try:
        return _REGISTRY[name]()
    except KeyError as exc:
        raise ValueError(f"Unknown representation: {name!r}") from exc
