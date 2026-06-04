"""Typed result payloads for the matching pipeline.

These dataclasses are a **fixed Wave-0 contract**: later waves (and the app's
typed state) build against them, so field names/semantics here should not drift
without a coordinated update. They replace the legacy ``list[dict]`` matches and
the 127-element callback tuples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Match:
    """A single placement candidate for a piece within the template.

    Superset of the legacy match dict. ``row``/``col`` are **1-indexed** grid
    cells. ``rot`` is the cardinal rotation in degrees (0/90/180/270) applied to
    the piece to align it with the template. ``tl``/``br`` are the piece
    bounding box in template pixel coords; ``center`` is its centroid.
    """

    score: float
    score_raw: float
    grid_score: float
    rot: int
    scale: float
    knobs_x: Optional[int]
    knobs_y: Optional[int]
    tl: Tuple[int, int]
    br: Tuple[int, int]
    center: Tuple[float, float]
    row: int
    col: int
    contours: List[np.ndarray] = field(default_factory=list)


@dataclass
class MatchPayload:
    """Everything the UI/diagnostics need to render a solve.

    ``*_field`` are the generic correlation representations chosen by the active
    engine (binary / grayscale-CCOEFF / edges), replacing the legacy
    ``template_bin``/``piece_bin``. ``matches`` is ranked best-first.
    """

    template_rgb: np.ndarray
    template_field: np.ndarray
    piece_rgb: np.ndarray
    piece_mask: np.ndarray
    piece_field: np.ndarray
    matches: List[Match]
    template_shape: Tuple[int, int]
    auto_align_deg: float = 0.0
    knobs_x: Optional[int] = None
    knobs_y: Optional[int] = None
    knobs_inferred: bool = False


def format_match_summary(payload: MatchPayload, match_index: int) -> str:
    """Human-readable one-block summary for a given match index."""
    if not payload.matches:
        return "No matches available."
    idx = max(0, min(match_index, len(payload.matches) - 1))
    match = payload.matches[idx]
    lines = [
        f"Match #{idx + 1} / {len(payload.matches)}",
        f"Score: {match.score:.3f} | Rotation: {match.rot}° | Scale: {match.scale:.4f}",
        f"Grid position: row {match.row}, col {match.col}",
    ]
    if (
        payload.knobs_inferred
        and payload.knobs_x is not None
        and payload.knobs_y is not None
    ):
        lines.append(f"Tabs inferred: {payload.knobs_x} x {payload.knobs_y}")
    if abs(payload.auto_align_deg) >= 0.1:
        lines.append(f"Auto-align (cw): {payload.auto_align_deg:+.1f}°")
    return "  \n".join(lines)
