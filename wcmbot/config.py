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
(origin 0). Faithful to the legacy preprocessing; ``sample_puzzle`` uses ``0/0``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Literal

# Grid defaults (per-template values come from the registry / overrides).
COLS = 36
ROWS = 28

# Closed enums — documented for the parallel agents, checked by type-checkers.
# NOTE: there is deliberately no "auto" seg mode — it would imply an intrinsic
# mode selector that does not exist (and a real one would have to clear the
# validated-selector bar of the no-fallbacks directive).
# "bg_distance" replaced the Wave-1 Otsu-on-gray "threshold" mode: real piece
# photos (blue piece on beige table) are colour-separable but not
# luminance-separable, so the committed classical method thresholds the
# distance-to-border-background-colour map instead (Wave-2 front-end fix).
SegMode = Literal["bg_distance", "hsv", "rembg"]
EngineName = Literal["classical", "ai"]  # "ai" is the future feature-match engine
BackendName = Literal["opencv", "torch"]

# An HSV range pair: (lower, upper) bounds, each (H, S, V).
HsvBound = tuple[int, int, int]
HsvRange = tuple[HsvBound, HsvBound]


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    """Inputs to the segmenter (``segmentation.py``)."""

    mode: SegMode = "bg_distance"
    hsv_ranges: tuple[HsvRange, ...] | None = None
    # Morphology defaults — legacy starting references (7 / 2 / 2); the Wave-2
    # harness re-derives them. Nothing grandfathered.
    kernel_size: int = 7
    open_iters: int = 2
    close_iters: int = 2


@dataclass(frozen=True, slots=True)
class GridCalibration:
    """Per-template correction aligning the *registered* grid to the physical
    *die-cut* grid (Wave 2.6).

    ``offset_*`` shift the grid origin (px); ``pitch_*`` scale the cell size
    (multiplicative; 1.0 = the naive extent/count). Both live in the registration
    frame — i.e. after ``crop_border`` and the template rotation, at the rotation
    each template is actually used at (0° for both shipped templates). Identity by
    default, so an un-calibrated template registers exactly as before.

    Derived by least-squares-fitting known-position pieces' matched core centres to
    their cells: grass on its 4 corner pieces (leakage-free, generalises to 58
    held-out interior pieces), sample on its 13 gate singles (LOO-validated; a
    residual ~13px dewarp curvature is irreducible under a linear grid). See
    ``reimplementation_plan.md`` Wave 2.6.
    """

    offset_x: float = 0.0
    offset_y: float = 0.0
    pitch_x: float = 1.0
    pitch_y: float = 1.0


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
    # deskew cannot see by definition (measured on piece_3). 0 disables.
    tilt_range_deg: float = 2.0
    tilt_step_deg: float = 2.0
    top_match_count: int = 5
    # Weight of the soft cell-centre proximity prior added to the raw
    # correlation (the adopted soft prior). Harness-derived, not grandfathered:
    # swept {0, 0.015, 0.03, 0.06, 0.12} — 0/0.015 fail piece_3 (its all-tab
    # maze print ties without the prior), 0.12 overweights (drags matches to
    # jitter-shifted cell centres, fails grass_piece_3 at 4px jitter); 0.06
    # alone passes clean + 2px + 4px jitter with the widest worst-case margin.
    grid_weight: float = 0.06
    engine: EngineName = "classical"  # MatchEngine registry key ("ai" = future seam)
    backend: BackendName = "opencv"  # CPU reference; "torch" = optional GPU speed
    torch_device: str | None = None
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)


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


def _freeze_hsv_ranges(value: object) -> tuple[HsvRange, ...] | None:
    """Coerce JSON-shaped nested lists into the immutable ``HsvRange`` tuples
    the frozen config declares (honest typing; hashable config)."""
    if value is None:
        return None
    return tuple(
        (tuple(int(v) for v in lo), tuple(int(v) for v in hi))  # type: ignore[misc]
        for lo, hi in value  # type: ignore[union-attr]
    )


def build_matcher_config(
    overrides: dict[str, object] | None = None,
) -> MatcherConfig:
    """Build a config from defaults + a flat override dict.

    Segmentation fields are passed flat with a ``seg_`` prefix, e.g.
    ``{"seg_mode": "hsv", "seg_hsv_ranges": [...]}`` — that is the *only* channel
    for segmentation overrides (no dict / ``SegmentationConfig`` dual path).
    Unknown keys raise — there is no silent env-var or legacy-key tolerance.
    """
    seg_kwargs: dict[str, object] = {}
    cal_kwargs: dict[str, object] = {}
    top_kwargs: dict[str, object] = {}
    for key, value in (overrides or {}).items():
        if key.startswith(_SEG_PREFIX):
            seg_key = key[len(_SEG_PREFIX) :]
            if seg_key not in _SEG_FIELDS:
                raise ValueError(f"Unknown segmentation override: {key}")
            if seg_key == "hsv_ranges":
                value = _freeze_hsv_ranges(value)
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
