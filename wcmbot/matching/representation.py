"""The correlation representation (bake-off axis B — resolved, ONE ships).

An image -> "field" transform used by the correlation backend. The
representation owns its *imagery*: the template field (built once per engine),
the piece's base pattern + mask (built once per piece), and the per-combo
``finalize`` step applied after the search has rotated/scaled the pattern (the
geometry itself — rotate/resize/position — is the search's job).

The committed representation is **gray_ccoeff**: plain grayscale with the
masked mean subtracted per combo at ``finalize`` — a masked ``TM_CCOEFF``
(illumination-robust) over the ``TM_CCORR_NORMED`` backend. Adopted in Wave
2.5 when the gate's headline metric became the **aggregate** over all 73
ground-truth cases (user decision: overall matches outrank subsets),
re-measured under the faithful full-map prior + threaded search (2026-07-02):

  - ``gray_ccoeff``: **71/73** — singles 19/20 (piece_2 mis-placed on the
    clean template yet correct under BOTH 2 px and 4 px registration jitter —
    a razor-thin tie, see the plan doc's forensics), multipiece 25/25 + 27/28.
  - ``binary`` (crisp median-threshold, the Wave-2 pick): **69/73** —
    singles 20/20 but multipiece 24/25 + 25/28, sitting on the per-grid
    floor with no headroom. Deleted; recover from git (`e2f1701`, or Wave
    2.5 phase 3) if new evidence reopens the axis.
  - B2 ``edge`` (Scharr magnitude at match scale): 6/20 singles in the Wave-2
    bake-off — weak, long deleted.

The Wave-2 anti-blur findings still stand and apply to this imagery too: no
pre-correlate blur anywhere (blurred patterns are "mush" that correlates
~0.7+ with any bright region — measured), and phase tolerance comes from the
search's tilt refine, not from smoothing.
"""

from __future__ import annotations

import cv2
import numpy as np


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


class GrayCCoeffRepresentation:
    """Gray, masked mean subtracted per combo (see module docstring)."""

    def template_field(self, template_rgb: np.ndarray) -> np.ndarray:
        """Template image -> float32 correlation field (built once)."""
        return _gray(template_rgb).astype(np.float32)

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Piece image + {0,1} mask -> (base pattern float32, mask float32).

        Unrotated/unscaled; the search owns the geometry and calls
        :meth:`finalize` on each rotated/scaled copy."""
        mask01 = (piece_mask > 0).astype(np.float32)
        return _gray(piece_rgb).astype(np.float32) * mask01, mask01

    def finalize(self, pattern: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Per-combo step after rotate/scale: return the masked float32
        pattern the backend correlates against the field.

        Subtracting the masked mean HERE (after every rotate/resize) keeps
        the pattern zero-mean under the mask no matter what interpolation
        did to the histogram — that is what makes the CCORR backend behave
        as a masked CCOEFF."""
        weight = float(mask.sum())
        mean = float((pattern * mask).sum()) / weight if weight > 0 else 0.0
        return (pattern - mean) * mask

    def coarse_field(self, field: np.ndarray, factor: float) -> np.ndarray:
        """A pyramid level of the SAME imagery: INTER_AREA downscale of the
        gray field. One representation, one operator chain — the piece side
        at coarse scale is likewise just a smaller resize of the same gray
        pattern, so both sides of the coarse correlation degrade alike."""
        h, w = field.shape[:2]
        size = (max(1, round(w * factor)), max(1, round(h * factor)))
        return cv2.resize(field, size, interpolation=cv2.INTER_AREA)
