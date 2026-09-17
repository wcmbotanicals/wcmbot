"""Slimmed matcher configuration.

This drops the legacy soup (``coarse_*``, ``resize_rethreshold``,
``template_cluster*``, ``mask_shape_refine``, all ``ai_*`` / ``low_score_*``,
``preserve_edges_coarse``, env-var plumbing). Coarse-to-fine is an internal
search detail, not config.

The Wave-2 bake-off is **resolved**: the harness measured the axes and ONE
combo ships (losing code deleted, per the no-fallbacks directive) —
**turning-angle normalizer × gray_ccoeff representation × soft grid prior ×
external-contour multipiece separation** (representation re-adopted in Wave
2.5 under the aggregate-first gate — see ``matching/representation.py``). The
former ``normalizer`` / ``representation`` / ``grid_scoring`` config axes are
gone with their losers;
``backend`` remains (a deployment choice — OpenCV is the CPU reference, Torch
the optional GPU accelerator with parity-checked rankings), as does ``engine``
(the future-AI seam).

No grandfathered constants ship: every default here was re-derived or
harness-chosen in Wave 2 (``scale_window``, ``tilt_*``, ``grid_weight``…).
Nothing is sacred except the ground-truth positions.

``crop_x``/``crop_y`` are a **symmetric template-border crop** (px per side): the
grass template carries a thin non-puzzle frame, so ``imaging.crop_border`` strips
it **once at template load** (in ``pipeline``), before the correlation field, the
stored RGB, and grid registration are built. The crop is baked into the cropped
template that flows downstream — it does **not** thread through the pipeline as a
parameter, and ``geometry`` registers the grid on the already-cropped image
(origin 0). Faithful to the legacy preprocessing; ``maze_puzzle`` uses ``0/0``.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass, field, fields, replace
from typing import Literal, get_args

# Grid defaults (per-template values come from the registry / overrides).
COLS = 36
ROWS = 28

# Closed enums — documented for the parallel agents, checked by type-checkers.
# NOTE: there is deliberately no "auto" seg mode — it would imply an intrinsic
# mode selector that does not exist (and a real one would have to clear the
# validated-selector bar of the no-fallbacks directive).
# "bg_distance" is the SOLE committed classical mode: it models the background
# from the border band (quadratic Lab trend surface + Mahalanobis distance), so
# it needs zero per-template tuning. It replaced the Wave-1 Otsu-on-gray
# "threshold" mode (real piece photos — blue piece on beige table — are
# colour-separable but not luminance-separable) and, in Wave 2.7, retired the
# per-template "hsv" mode: forcing bg_distance on grass cost one near-tie
# multipiece piece (tabs still 45/45 — clean geometry, a matching tie, not a bad
# mask), a measured, user-accepted trade (72 -> 71) for a single general
# segmenter with no hardcoded HSV ranges. "rembg" is the optional U^2-Net path
# (heavy; not a speed path).
SegMode = Literal["bg_distance", "rembg"]
EngineName = Literal["classical", "ai"]  # "ai" is the future feature-match engine
BackendName = Literal["opencv", "torch"]


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    """Inputs to the segmenter (``segmentation.py``)."""

    mode: SegMode = "bg_distance"
    # Morphology cleanup applied to the raw mask. Harness-checked at the Wave-2.7
    # hsv retirement: pre-calibration, ``open_iters`` 2 -> 1 recovered two
    # multipiece pieces, but that gain was compensating for the grid-registration
    # error Wave 2.6 fixed at the root — post-calibration the sweep ties (71
    # either way, margin deltas at noise level), so the accepted defaults stand.
    kernel_size: int = 7
    open_iters: int = 2
    close_iters: int = 2

    def __post_init__(self) -> None:
        if self.mode not in get_args(SegMode):
            raise ValueError(
                f"Unknown seg_mode: {self.mode!r} "
                f"(valid: {', '.join(get_args(SegMode))})"
            )
        for name, minimum in (
            ("kernel_size", 1),
            ("open_iters", 0),
            ("close_iters", 0),
        ):
            object.__setattr__(
                self,
                name,
                _require_int(name, getattr(self, name), minimum=minimum),
            )


@dataclass(frozen=True, slots=True)
class GridCalibration:
    """Per-template correction aligning the *registered* grid to the physical
    *die-cut* grid (Wave 2.6).

    ``offset_*`` shift the grid origin (px); ``pitch_*`` scale the cell size
    (multiplicative; 1.0 = the naive extent/count). Values are defined in the
    template's **0° post-crop frame** — the frame the registry fits were
    performed in. A template prepared at another cardinal rotation (maze's
    registry ``default_rotation`` is 180) gets the value transformed by
    ``geometry.rotate_calibration`` inside ``pipeline.prepare_template``; raw
    values are only frame-correct at 0°. Identity by default, so an
    un-calibrated template registers exactly as before.

    Derived by least-squares-fitting known-position pieces' matched core centres to
    their cells: grass on its 4 corner pieces (leakage-free, generalises to 58
    held-out interior pieces), maze on its 13 gate singles (LOO-validated; a
    residual ~13px dewarp curvature is irreducible under a linear grid). See
    ``reimplementation_plan.md`` Wave 2.6.
    """

    offset_x: float = 0.0
    offset_y: float = 0.0
    pitch_x: float = 1.0
    pitch_y: float = 1.0

    def __post_init__(self) -> None:
        for name in ("offset_x", "offset_y", "pitch_x", "pitch_y"):
            value = _require_finite_float(name, getattr(self, name))
            object.__setattr__(self, name, value)
        if self.pitch_x <= 0 or self.pitch_y <= 0:
            raise ValueError("grid calibration pitches must be positive")


@dataclass(frozen=True, slots=True)
class MatcherConfig:
    # --- grid registration ---
    cols: int = COLS
    rows: int = ROWS
    # symmetric template-border crop (px/side); consumed by imaging.crop_border at
    # template load — geometry registers on the already-cropped image, never sees it.
    crop_x: int = 0
    crop_y: int = 0
    # per-template die-cut grid calibration (Wave 2.6); identity = pre-calibration
    # behaviour. Consumed by geometry.register_grid. Set via flat ``grid_cal_`` keys.
    calibration: GridCalibration = field(default_factory=GridCalibration)
    # --- search (tight, deterministic; front-end supplies scale/deskew/tabs) ---
    # Refine window around the front-end's corner-derived scale. Asymmetric by
    # measurement (Wave 2): a physical piece is die-cut slightly *larger* than
    # its printed cell (cut tolerance) — measured optima sit at 1.00-1.12 of
    # the corner-derived estimate, never far below 0.95.
    scale_window: tuple[float, float] = (0.92, 1.12)
    rotations: tuple[int, ...] = (0, 90, 180, 270)
    # Small ± tilt refine (deg) around the deskew-leveled piece. This is NOT a
    # hedge: it covers print-to-cut rotation tolerance — the printed image can
    # sit rotated ~1-2° relative to the die-cut outline, which contour-based
    # deskew cannot see by definition (measured on maze_piece_3). 0 disables.
    tilt_range_deg: float = 2.0
    tilt_step_deg: float = 2.0
    top_match_count: int = 5
    # Weight of the soft cell-centre proximity prior added to the raw
    # correlation (the adopted soft prior). Harness-derived, not grandfathered:
    # swept {0, 0.015, 0.03, 0.06, 0.12} — 0/0.015 fail maze_piece_3 (its all-tab
    # maze print ties without the prior), 0.12 overweights (drags matches to
    # jitter-shifted cell centres, fails grass_piece_3 at 4px jitter); 0.06
    # alone passes clean + 2px + 4px jitter with the widest worst-case margin.
    grid_weight: float = 0.06
    # Working-resolution cap on input photos, in pixels (None = full
    # resolution): a larger photo is INTER_AREA-downscaled before segmentation
    # (pipeline.piece_front_end; multipiece detection maps its regions back to
    # the full-res frame). Harness-derived (Wave 4, latest stack) for the HF
    # CPU target — full-res bg_distance on a 37.5 MP phone photo cost 2.3 s +
    # 3.0 GiB peak per solve. Swept {none, 24, 12, 8, 6, 4, 3, 2, 1} MP: <=2 MP
    # breaks detection on the crowded grid (total 70, then 45); 3-12 MP hold 71
    # with tabs 45/45, no flips and the thinnest margin (.0073) untouched, but
    # 3/4 MP nudge maze_piece_5 below .02 (pre-set confidence rule); of the passing
    # caps 6 MP is fastest (0.48 s, +0.40 GiB on the 37.5 MP photo) and passes
    # 2/4 px jitter. Cost: grass_piece_6 (19 MP) margin .152 -> .120.
    max_input_px: int | None = 6_000_000
    engine: EngineName = "classical"  # MatchEngine registry key ("ai" = future seam)
    backend: BackendName = "opencv"  # CPU reference; "torch" = optional GPU speed
    torch_device: str | None = None
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)

    def __post_init__(self) -> None:
        for name, minimum in (("cols", 1), ("rows", 1), ("crop_x", 0), ("crop_y", 0)):
            object.__setattr__(
                self,
                name,
                _require_int(name, getattr(self, name), minimum=minimum),
            )

        if isinstance(self.scale_window, (str, bytes)):
            raise ValueError("scale_window must contain two finite numbers")
        try:
            scale_window = tuple(
                _require_finite_float("scale_window", value)
                for value in self.scale_window
            )
        except TypeError as exc:
            raise ValueError("scale_window must contain two finite numbers") from exc
        if (
            len(scale_window) != 2
            or not all(math.isfinite(v) for v in scale_window)
            or scale_window[0] <= 0
            or scale_window[0] > scale_window[1]
        ):
            raise ValueError(
                "scale_window must be two finite positive values in ascending order"
            )
        object.__setattr__(self, "scale_window", scale_window)

        raw_rotations: list[int] = []
        try:
            for value in self.rotations:
                if isinstance(value, bool):
                    raise TypeError
                raw_rotations.append(operator.index(value))
        except (TypeError, ValueError) as exc:
            raise ValueError("rotations must contain integer cardinal angles") from exc
        if not raw_rotations or any(value % 90 for value in raw_rotations):
            raise ValueError("rotations must contain one or more multiples of 90")
        rotations = tuple(dict.fromkeys(value % 360 for value in raw_rotations))
        object.__setattr__(self, "rotations", rotations)

        for name in ("tilt_range_deg", "tilt_step_deg", "grid_weight"):
            value = _require_finite_float(name, getattr(self, name))
            object.__setattr__(self, name, value)
        if self.tilt_range_deg < 0:
            raise ValueError("tilt_range_deg must be non-negative")
        if self.tilt_step_deg <= 0:
            raise ValueError("tilt_step_deg must be positive")
        if self.grid_weight < 0:
            raise ValueError("grid_weight must be non-negative")
        object.__setattr__(
            self,
            "top_match_count",
            _require_int("top_match_count", self.top_match_count, minimum=1),
        )
        if self.max_input_px is not None:
            object.__setattr__(
                self,
                "max_input_px",
                _require_int("max_input_px", self.max_input_px, minimum=1),
            )
        if self.engine not in get_args(EngineName):
            raise ValueError(f"Unknown engine: {self.engine!r}")
        if self.backend not in get_args(BackendName):
            raise ValueError(f"Unknown backend: {self.backend!r}")
        if self.torch_device is not None and not isinstance(self.torch_device, str):
            raise ValueError("torch_device must be a string or None")
        if not isinstance(self.calibration, GridCalibration):
            raise ValueError("calibration must be a GridCalibration")
        if not isinstance(self.segmentation, SegmentationConfig):
            raise ValueError("segmentation must be a SegmentationConfig")


def _require_int(name: str, value: object, *, minimum: int) -> int:
    """Validate an integer field without accepting bool as an integer."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        parsed = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return int(parsed)


def _require_finite_float(name: str, value: object) -> float:
    """Canonicalize a real-valued field without treating bool as numeric."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite, got {parsed!r}")
    return parsed


# Flat override keys that route into the nested SegmentationConfig.
_SEG_PREFIX = "seg_"
_SEG_FIELDS = {f.name for f in fields(SegmentationConfig)}
# ...and into the nested GridCalibration (same single-channel idiom).
_CAL_PREFIX = "grid_cal_"
_CAL_FIELDS = {f.name for f in fields(GridCalibration)}
# ``segmentation``/``calibration`` are configured ONLY through their flat
# prefixed keys — a single override channel, no dict-or-dataclass dual path — so
# they are excluded from the directly-settable top fields.
_TOP_FIELDS = {f.name for f in fields(MatcherConfig)} - {"segmentation", "calibration"}


def build_matcher_config(
    overrides: dict[str, object] | None = None,
) -> MatcherConfig:
    """Build a config from defaults + a flat override dict.

    Segmentation fields are passed flat with a ``seg_`` prefix, e.g.
    ``{"seg_mode": "rembg"}`` or ``{"seg_open_iters": 1}`` — that is the *only*
    channel for segmentation overrides (no dict / ``SegmentationConfig`` dual
    path). Unknown keys raise — there is no silent env-var or legacy-key
    tolerance — and so do unknown ``seg_mode`` *values*: ``Literal`` is
    static-only, and a retired mode (``"hsv"``) silently degrading to
    bg_distance would be a hidden fallback.
    """
    seg_kwargs: dict[str, object] = {}
    cal_kwargs: dict[str, object] = {}
    top_kwargs: dict[str, object] = {}
    for key, value in (overrides or {}).items():
        if key.startswith(_SEG_PREFIX):
            seg_key = key[len(_SEG_PREFIX) :]
            if seg_key not in _SEG_FIELDS:
                raise ValueError(f"Unknown segmentation override: {key}")
            if seg_key == "mode" and value not in get_args(SegMode):
                raise ValueError(
                    f"Unknown seg_mode: {value!r} "
                    f"(valid: {', '.join(get_args(SegMode))})"
                )
            seg_kwargs[seg_key] = value
        elif key.startswith(_CAL_PREFIX):
            cal_key = key[len(_CAL_PREFIX) :]
            if cal_key not in _CAL_FIELDS:
                raise ValueError(f"Unknown calibration override: {key}")
            cal_kwargs[cal_key] = float(value)  # type: ignore[arg-type]
        elif key in _TOP_FIELDS:
            top_kwargs[key] = value
        else:
            raise ValueError(f"Unknown matcher override: {key}")

    if seg_kwargs:
        top_kwargs["segmentation"] = replace(SegmentationConfig(), **seg_kwargs)
    if cal_kwargs:
        top_kwargs["calibration"] = replace(GridCalibration(), **cal_kwargs)

    return MatcherConfig(**top_kwargs)
