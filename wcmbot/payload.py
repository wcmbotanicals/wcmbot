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


@dataclass(slots=True)
class MatchPayload:
    """Everything the UI/diagnostics need to render a solve.

    ``*_field`` are the engine's correlation imagery (the committed gray_ccoeff
    representation), replacing the legacy ``template_bin``/``piece_bin``. Viz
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
    correlation field is built by the engine from ``rgb``, so a bake-off over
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
    lines = [
        f"Match #{idx + 1} / {len(payload.matches)}",
        f"Score: {match.score:.3f} | Rotation: {match.rot}° | Scale: {match.scale:.4f}",
        f"Grid position: row {match.row}, col {match.col}",
        f"Tabs: {payload.tabs_x} x {payload.tabs_y}",
    ]
    if abs(payload.deskew_deg) >= 0.1:
        lines.append(f"Deskew: {payload.deskew_deg:+.1f}°")
    return "  \n".join(lines)
