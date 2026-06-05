"""Typed result payloads for the matching pipeline.

These dataclasses are a **fixed Wave-0 contract**: later waves (and the app's
typed state) build against them, so field names/semantics here should not drift
without a coordinated update. They replace the legacy ``list[dict]`` matches and
the 127-element callback tuples.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import GridRegistration


@dataclass(slots=True)
class Match:
    """A single placement candidate for a piece within the template.

    ``row``/``col`` are **1-indexed** grid cells. ``rot`` is the cardinal
    rotation in degrees (0/90/180/270) applied to the piece to align it with the
    template. ``tl``/``br`` are the piece bounding box in template pixel coords;
    ``center`` is its centroid.

    Note: tab counts are a per-*piece* property, not per-placement, so they live
    on :class:`MatchPayload` (``tabs_x``/``tabs_y``), not here — every
    candidate for a given piece shares the same tabs.
    """

    score: float
    score_raw: float
    grid_score: float
    rot: int
    scale: float
    tl: tuple[int, int]
    br: tuple[int, int]
    center: tuple[float, float]
    row: int
    col: int
    contours: list[np.ndarray] = field(default_factory=list)


@dataclass(slots=True)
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
    matches: list[Match]
    template_shape: tuple[int, int]
    deskew_deg: float = 0.0
    tabs_x: int | None = None
    tabs_y: int | None = None
    tabs_inferred: bool = False


@dataclass(slots=True)
class MultipieceRegion:
    """A detected piece region in a multi-piece photo.

    A leaf data type shared by ``multipiece`` (producer) and ``viz`` (consumer);
    it lives here, not in ``multipiece``, so presentation code can render regions
    without importing the solver pipeline.
    """

    bbox: tuple[int, int, int, int]  # x, y, w, h
    contour: np.ndarray
    area: float


@dataclass(slots=True)
class PreparedTemplate:
    """A template prepared **once** for matching: border-cropped + cardinally
    rotated RGB plus its grid registration. Representation-independent — the
    correlation field is built by the engine from ``rgb``, so a bake-off over
    representations reuses one prepared template. Produced by
    ``pipeline.prepare_template``; consumed by ``find_piece`` / the engine /
    ``iter_multipiece_payloads``.
    """

    rgb: np.ndarray  # cropped + rotated template, RGB
    grid: GridRegistration
    shape: tuple[int, int]  # (H, W) of rgb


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
        payload.tabs_inferred
        and payload.tabs_x is not None
        and payload.tabs_y is not None
    ):
        lines.append(f"Tabs inferred: {payload.tabs_x} x {payload.tabs_y}")
    if abs(payload.deskew_deg) >= 0.1:
        lines.append(f"Deskew: {payload.deskew_deg:+.1f}°")
    return "  \n".join(lines)
