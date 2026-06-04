"""Piece-normalization front-end (corner/contour based).

**Wave-0 contract (Wave-1 agent E prototypes both methods; Wave-2 ships ONE).**

This is the principled replacement for the legacy heuristic deskew/scale/knob
estimation. From a *clean mask-derived boundary* (see ``segmentation.mask_boundary``)
we recover 4 core corners and per-side flat/tab/hole types, which deterministically
yield:
  - ``deskew_deg``   (replaces Hough auto-align)
  - ``scale``        (core side ≈ one grid cell -> collapses the scale sweep)
  - cardinal orientation
  - ``knobs_x``/``knobs_y``  (non-flat side count: left+right vs top+bottom)

Bake-off (one interface, two methods):
  - **Method Z** — Zolver turning-angle signature (MIT; front-runner). If its
    code is adapted, retain Zolver's MIT notice in this file's header and credit
    it in README. Study copy: ``tmp/Zolver-master/Img/filters.py``.
  - **Method R** — Harris + best-fitting-rectangle, **reimplemented** from the
    public write-up (the repo has no license — copy NO code). Study copy:
    ``tmp/jigsaw-puzzle-solver-master/side_extractor.py``.

``confidence`` is for diagnostics/validation ONLY — never a runtime fallback
switch (no-fallbacks directive).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from .config import MatcherConfig

# Per-side classification labels (closed set).
SideType = Literal["flat", "tab", "hole"]
FLAT: SideType = "flat"
TAB: SideType = "tab"  # outward knob (HEAD in Zolver terms)
HOLE: SideType = "hole"  # inward indent


@dataclass(slots=True)
class PieceNorm:
    """Output of the normalization front-end.

    ``core_side_px`` is the measured core-side length in piece pixels — the
    registration-free quantity the normalizer can actually produce. The absolute
    piece→template scale is **not** computable here (it needs the template cell
    size), so Wave-2 search converts ``core_side_px`` via
    :func:`geometry.core_side_to_scale`; ``scale`` is only a relative placeholder.
    """

    deskew_deg: float
    core_side_px: float  # measured core side length (px); registration-free
    knobs_x: int | None
    knobs_y: int | None
    core_corners: np.ndarray  # (4, 2) float, ordered
    side_profiles: list[SideType]  # length-4: FLAT/TAB/HOLE per side
    scale: float = 1.0  # relative placeholder; absolute via core_side_to_scale
    confidence: float = 0.0  # diagnostics only — NOT a fallback switch
    orientation_deg: int = 0  # cardinal orientation estimate (0/90/180/270)


@runtime_checkable
class PieceNormalizer(Protocol):
    def normalize(
        self, piece_bgr: np.ndarray, mask: np.ndarray, cfg: MatcherConfig
    ) -> PieceNorm: ...


class TurningAngleNormalizer:
    """Method Z — Zolver turning-angle signature (MIT, front-runner).

    TODO(Wave 1 E): clean external contour -> heading atan2(-dy,dx) -> unwrap ->
    diff -> box-smooth [0.33]*5 then Gaussian (sweep sigma until no side
    UNDEFINED) -> peak detection on signature & its negative -> pick 4
    spacing-valid corners scored by chord distance -> per-side BORDER/HOLE/HEAD
    by peak count. Retain Zolver's MIT notice here if code is adapted.
    """

    def normalize(
        self, piece_bgr: np.ndarray, mask: np.ndarray, cfg: MatcherConfig
    ) -> PieceNorm:
        raise NotImplementedError("Wave 1 E: TurningAngleNormalizer (Method Z)")


class HarrisRectNormalizer:
    """Method R — Harris corners + best-fitting rectangle (reimplemented).

    TODO(Wave 1 E): erosion-difference edge map of the mask -> Harris corners ->
    best-fitting rectangle (area × Gaussian(rectangularness)) -> 4 core corners
    -> deskew by first-edge angle -> assign edge pixels to corner-lines -> per-
    side in/out via barycentre signed-distance half-plane. Reimplement from the
    blog write-up; copy no code from the (unlicensed) repo.
    """

    def normalize(
        self, piece_bgr: np.ndarray, mask: np.ndarray, cfg: MatcherConfig
    ) -> PieceNorm:
        raise NotImplementedError("Wave 1 E: HarrisRectNormalizer (Method R)")
