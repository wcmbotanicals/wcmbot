"""Typed result payloads for the matching pipeline.

These dataclasses are the pipeline's contract: the app's typed state, viz,
the harness and the tests all build against them, so field names/semantics
here should not drift without a coordinated update (typed dataclasses, never
dict soup or wide tuples).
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

    ``score`` is the single ranking value: raw correlation +
    ``cfg.grid_weight`` × cell-centre proximity (the adopted soft grid prior).

    Note: tab counts are a per-*piece* property, not per-placement, so they live
    on :class:`MatchPayload` (``tabs_x``/``tabs_y``), not here — every
    candidate for a given piece shares the same tabs.
    """

    score: float
    rot: int
    scale: float
    tl: tuple[int, int]
    br: tuple[int, int]
    center: tuple[float, float]
    row: int
    col: int
    contours: list[np.ndarray] = field(default_factory=list)
    # Survey matches only: the photo's rotation onto the map in degrees clockwise (any
    # angle; ``rot`` then holds the nearest cardinal, so quarter-turn consumers stay
    # valid).
    angle_deg: float | None = None


@dataclass(slots=True)
class MatchPayload:
    """Everything the UI/diagnostics need to render a solve.

    ``*_field`` are the engine's correlation imagery (the committed gray_ccoeff
    representation). Viz
    treats them as opaque. ``matches`` is ranked best-first.

    ``tabs_x``/``tabs_y`` are always present: the deterministic ``normalize``
    front-end runs for every piece (search needs its deskew + ``core_side_px``
    regardless), so tabs come for free — there is no "inference off" state.
    """

    template_rgb: np.ndarray
    template_field: np.ndarray
    piece_rgb: np.ndarray
    piece_mask: np.ndarray
    piece_field: np.ndarray
    matches: list[Match]
    tabs_x: int
    tabs_y: int
    deskew_deg: float = 0.0
    # "jigsaw" (a piece on a puzzle template) or "survey" (a photo on an overhead map;
    # see ``wcmbot.survey``). Survey payloads carry the map's ground resolution for
    # metric output.
    kind: str = "jigsaw"
    gsd_m_per_px: float | None = None

    def clamp_index(self, match_index: int) -> int:
        """``match_index`` clamped into ``matches``' range — THE index-clamping
        semantics for every consumer (summary, views, app state), spelled once.
        ``matches`` is non-empty by construction (the search raises rather than
        returning nothing)."""
        return max(0, min(match_index, len(self.matches) - 1))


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

    def scaled(self, sx: float, sy: float) -> MultipieceRegion:
        """This region in an image resized by ``(sx, sy)`` (edge coordinates,
        as the grid lattice: positions scale; the bbox is the enclosing box)."""
        x, y, w, h = self.bbox
        x0, y0 = int(np.floor(x * sx)), int(np.floor(y * sy))
        x1, y1 = int(np.ceil((x + w) * sx)), int(np.ceil((y + h) * sy))
        contour = np.rint(self.contour * np.array([sx, sy])).astype(np.int32)
        return MultipieceRegion(
            bbox=(x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
            contour=contour,
            area=self.area * sx * sy,
        )


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class PreparedTemplate:
    """A template prepared **once** for matching: border-cropped + cardinally
    rotated RGB plus its grid registration. Representation-independent — the
    correlation field is built by the engine from ``rgb``, so an experiment over
    representations reuses one prepared template. Produced by
    ``pipeline.prepare_template``; consumed by ``find_piece`` / the engine /
    ``iter_multipiece_payloads``.

    Identity semantics (``eq=False`` + weakref support): a prepared template is
    an identity-bearing bundle, not a value — that lets ``matching.get_engine``
    memoize one engine per (template, cfg) without keeping the template alive.

    ``prep_key`` records the cfg fields baked in at prepare time (grid dims,
    crop, calibration — set by ``pipeline.prepare_template``); ``find_piece``
    raises on a mismatch with its cfg, so a per-search override of a
    prepare-time field can never silently do nothing. ``None`` (hand-built
    synthetic bundles, e.g. unit tests) skips that guard.
    """

    rgb: np.ndarray  # cropped + rotated template, RGB
    grid: GridRegistration
    prep_key: tuple | None = None

    def __post_init__(self) -> None:
        # Matching engines are cached by this object's identity. Own an
        # immutable buffer so that identity cannot acquire stale pixels.
        source = np.ascontiguousarray(self.rgb)
        if source.dtype.hasobject:
            raise TypeError("PreparedTemplate.rgb cannot use an object dtype")
        # A bytes-backed ndarray cannot have WRITEABLE re-enabled, unlike an
        # owning array whose flag a caller can simply flip back to True.
        rgb = np.frombuffer(source.tobytes(), dtype=source.dtype).reshape(source.shape)
        object.__setattr__(self, "rgb", rgb)

    @property
    def shape(self) -> tuple[int, int]:
        """(H, W) of ``rgb`` — derived, not stored (single source of truth)."""
        h, w = self.rgb.shape[:2]
        return (h, w)


def format_match_summary(payload: MatchPayload, match_index: int) -> str:
    """Human-readable one-block summary for a given match index."""
    if not payload.matches:
        return "No matches available."
    idx = payload.clamp_index(match_index)
    match = payload.matches[idx]
    if payload.kind == "survey":
        return _format_survey_summary(payload, idx)
    lines = [
        f"Match #{idx + 1} / {len(payload.matches)}",
        f"Score: {match.score:.3f} | Rotation: {match.rot}° | Scale: {match.scale:.4f}",
        f"Grid position: row {match.row}, col {match.col}",
        f"Tabs: {payload.tabs_x} x {payload.tabs_y}",
    ]
    if abs(payload.deskew_deg) >= 0.1:
        lines.append(f"Deskew: {payload.deskew_deg:+.1f}°")
    return "  \n".join(lines)


def survey_position_m(
    payload: MatchPayload, match: Match
) -> tuple[float, float] | None:
    """A survey match's centre in metres from the map's top-left corner.

    None when the payload carries no ground resolution."""
    if payload.gsd_m_per_px is None:
        return None
    return (
        match.center[0] * payload.gsd_m_per_px,
        match.center[1] * payload.gsd_m_per_px,
    )


def _format_survey_summary(payload: MatchPayload, idx: int) -> str:
    match = payload.matches[idx]
    lines = [
        f"Match #{idx + 1} / {len(payload.matches)}",
        f"Score: {match.score:.3f} | Rotation: {match.angle_deg or 0:.0f}° | "
        f"Scale: {match.scale:.3f}",
    ]
    pos = survey_position_m(payload, match)
    px = f"(px {match.center[0]:.0f}, {match.center[1]:.0f})"
    if pos is not None:
        lines.append(f"Map position: x {pos[0]:.1f} m, y {pos[1]:.1f} m {px}")
        # The photo at map scale is ``piece_field``; the match's scale stretches it.
        ph, pw = payload.piece_field.shape[:2]
        metres = match.scale * payload.gsd_m_per_px
        lines.append(f"Footprint: {pw * metres:.1f} m x {ph * metres:.1f} m")
    else:
        lines.append(f"Map position: {px}")
    if idx == 0 and len(payload.matches) > 1:
        lead = match.score - payload.matches[1].score
        lines.append(f"Lead over next candidate: {lead:.3f}")
    return "  \n".join(lines)
