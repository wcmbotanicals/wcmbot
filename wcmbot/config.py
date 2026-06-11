"""Slimmed matcher configuration.

This is the **Wave-0 config contract**. It deliberately drops the legacy soup
(``coarse_*``, ``resize_rethreshold``, ``template_cluster*``, ``mask_shape_refine``,
all ``ai_*`` / ``low_score_*``, ``preserve_edges_coarse``, env-var plumbing).
Coarse-to-fine is an internal search detail, not config.

No grandfathered constants ship: defaults here are *starting references* for the
Wave-2 bake-off (``scale_window``, ``tilt_*``…). The harness re-derives or
chooses the final values; nothing is sacred except the ground-truth positions.

The bake-off axes (``normalizer``, ``representation``, ``grid_scoring``,
``backend``) are *dev-time selectors*: the Wave-2 harness sweeps them, ONE value
per axis ships, and the losing values (and their code) are deleted.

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
NormalizerName = Literal["turning_angle", "harris_rect"]  # bake-off axis (Z vs R)
RepresentationName = Literal["binary", "gray_ccoeff", "edge"]
GridScoringName = Literal["cells", "cell_window", "soft", "none"]  # axis D1-D4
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
class MatcherConfig:
    # --- grid registration ---
    cols: int = COLS
    rows: int = ROWS
    # symmetric template-border crop (px/side); consumed by imaging.crop_border at
    # template load — geometry registers on the already-cropped image, never sees it.
    crop_x: int = 0
    crop_y: int = 0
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
    # --- bake-off axes (dev-time selectors; one winner ships, losers deleted) ---
    engine: EngineName = "classical"  # MatchEngine registry key
    normalizer: NormalizerName = "turning_angle"  # axis A: Z (front-runner) vs R
    representation: RepresentationName = "binary"  # axis B (B0/B1/B2)
    grid_scoring: GridScoringName = "soft"  # axis D (D1-D4). Default = the
    # current measured leader (20/20 singles; `cells` measures 4/20 — it
    # samples off-peak). The bake-off finalizes this and deletes the losers.
    backend: BackendName = "opencv"
    torch_device: str | None = None
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)


# Flat override keys that route into the nested SegmentationConfig.
_SEG_PREFIX = "seg_"
_SEG_FIELDS = {f.name for f in fields(SegmentationConfig)}
# ``segmentation`` is configured ONLY through flat ``seg_`` keys — a single
# override channel, no dict-or-dataclass dual path — so it is excluded from the
# directly-settable top fields.
_TOP_FIELDS = {f.name for f in fields(MatcherConfig)} - {"segmentation"}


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
    top_kwargs: dict[str, object] = {}
    for key, value in (overrides or {}).items():
        if key.startswith(_SEG_PREFIX):
            seg_key = key[len(_SEG_PREFIX) :]
            if seg_key not in _SEG_FIELDS:
                raise ValueError(f"Unknown segmentation override: {key}")
            if seg_key == "hsv_ranges":
                value = _freeze_hsv_ranges(value)
            seg_kwargs[seg_key] = value
        elif key in _TOP_FIELDS:
            top_kwargs[key] = value
        else:
            raise ValueError(f"Unknown matcher override: {key}")

    if seg_kwargs:
        top_kwargs["segmentation"] = replace(SegmentationConfig(), **seg_kwargs)

    return MatcherConfig(**top_kwargs)
