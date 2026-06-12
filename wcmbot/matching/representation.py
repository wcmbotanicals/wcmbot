"""The correlation representation (bake-off axis B — resolved, ONE ships).

An image -> "field" transform used by the correlation backend. The
representation owns its *imagery*: the template field (built once per engine),
the piece's base pattern + mask (built once per piece), and the per-combo
``finalize`` step applied after the search has rotated/scaled the pattern (the
geometry itself — rotate/resize/position — is the search's job).

The committed representation is **crisp median-threshold binary**: no
pre-binarize or pre-correlate blur, and the pattern is re-thresholded after
every resize so it stays hard 0/255. This is the legacy *grass* configuration
(``binarize_blur_ksz: null, match_blur_ksz: null, resize_rethreshold: true``)
promoted to the only binary form: blurring a fine-textured print at piece
scale turns it into mid-gray mush that correlates ~0.7+ with any bright
template region (measured — the legacy primary pass mis-placed every grass
single under its blurred default, which is why those overrides existed).
Crispness preserves the high-frequency texture that actually discriminates.

Wave-2 bake-off verdicts on the deleted alternatives (measured — do not
re-litigate without new evidence; probe scripts lived in ``tmp/wave2_diag``):

  - B1 ``gray_ccoeff`` (gray, masked mean subtracted at finalize): 19/20
    singles (piece_2 mis-placed, margin 0.0009) — though notably *stronger on
    multipiece* (25/25 + 27/28 vs binary's 24/25 + 25/28). The hard gate
    requires every single exact, so it lost; if multipiece robustness ever
    becomes the priority, this is the first candidate to re-measure.
  - B2 ``edge`` (Scharr magnitude at match scale): 6/20 singles — weak.
"""

from __future__ import annotations

import cv2
import numpy as np


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _clahe_gray(rgb: np.ndarray) -> np.ndarray:
    """Grayscale + CLAHE — the legacy pre-threshold contrast normalization."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(_gray(rgb))


class BinaryRepresentation:
    """Crisp median-threshold binary (see module docstring)."""

    def template_field(self, template_rgb: np.ndarray) -> np.ndarray:
        """Template image -> float32 correlation field (built once)."""
        _, bw = cv2.threshold(
            _clahe_gray(template_rgb), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return bw.astype(np.float32)

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Piece image + {0,1} mask -> (base pattern float32, mask float32).

        Unrotated/unscaled; the search owns the geometry and calls
        :meth:`finalize` on each rotated/scaled copy."""
        gray = _clahe_gray(piece_rgb)
        masked = gray[piece_mask > 0]
        threshold = float(np.median(masked)) if masked.size else 127.0
        _, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        mask01 = (piece_mask > 0).astype(np.float32)
        return bw.astype(np.float32) * mask01, mask01

    def finalize(self, pattern: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Per-combo step after rotate/scale: return the masked float32
        pattern the backend correlates against the field.

        Re-threshold so resize/tilt interpolation cannot soften the binary
        (a soft pattern is "mush" that correlates with any bright region —
        phase tolerance comes from the search's tilt refine, not from blur).
        """
        return np.where(pattern > 127.0, 255.0, 0.0).astype(np.float32) * mask
