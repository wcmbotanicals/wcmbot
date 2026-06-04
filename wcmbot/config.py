"""Slimmed matcher configuration.

This is the **Wave-0 config contract**. It deliberately drops the legacy soup
(``coarse_*``, ``resize_rethreshold``, ``template_cluster*``, ``mask_shape_refine``,
all ``ai_*`` / ``low_score_*``, ``preserve_edges_coarse``, env-var plumbing).
Coarse-to-fine is an internal search detail, not config.

No grandfathered constants ship: defaults here are *starting references* for the
Wave-2 bake-off (``grid_center_weight``, ``scale_window``, ``tilt_*``…). The
harness re-derives or chooses the final values; nothing is sacred except the
ground-truth positions.

``crop_x``/``crop_y`` are retained, but their meaning is narrowed to **grid
registration offsets** (the template's border inset, consumed by ``geometry.py``)
— not the legacy template-border-crop preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Tuple

# Grid defaults (per-template values come from the registry / overrides).
COLS = 36
ROWS = 28


@dataclass(frozen=True)
class SegmentationConfig:
    """Inputs to the segmenter (``segmentation.py``)."""

    mode: str = "auto"  # auto | threshold | hsv | rembg
    hsv_ranges: Optional[List[Tuple[List[int], List[int]]]] = None
    kernel_size: int = 7
    open_iters: int = 2
    close_iters: int = 2


@dataclass(frozen=True)
class MatcherConfig:
    # --- grid registration ---
    cols: int = COLS
    rows: int = ROWS
    crop_x: int = 0  # grid-registration border offset (px), used by geometry
    crop_y: int = 0
    # --- search (tight, deterministic; front-end supplies scale/tilt/knobs) ---
    scale_window: Tuple[float, float] = (0.92, 1.08)  # ± refine around est scale
    rotations: Tuple[int, ...] = (0, 90, 180, 270)
    tilt_degrees: float = 0.0  # ± tilt search range (0 = rely on deskew)
    tilt_step: float = 0.0
    top_match_count: int = 5
    grid_center_weight: float = 0.0  # bake-off axis D; 0 until harness-chosen
    # --- engine selection (bake-off picks the single winner) ---
    engine: str = "classical"  # MatchEngine registry key
    representation: str = "binary"  # binary (B0) | gray_ccoeff (B1) | edge (B2)
    backend: str = "opencv"  # opencv | torch
    torch_device: Optional[str] = None
    # --- behaviour ---
    infer_knobs: bool = True
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)


# Flat override keys that route into the nested SegmentationConfig.
_SEG_PREFIX = "seg_"
_SEG_FIELDS = {f.name for f in fields(SegmentationConfig)}
_TOP_FIELDS = {f.name for f in fields(MatcherConfig)}


def build_matcher_config(
    overrides: Optional[Dict[str, object]] = None,
) -> MatcherConfig:
    """Build a config from defaults + a flat override dict.

    Segmentation fields may be passed flat with a ``seg_`` prefix, e.g.
    ``{"seg_mode": "hsv", "seg_hsv_ranges": [...]}``. Unknown keys raise — there
    is no silent env-var or legacy-key tolerance.
    """
    seg_kwargs: Dict[str, object] = {}
    top_kwargs: Dict[str, object] = {}
    for key, value in (overrides or {}).items():
        if key.startswith(_SEG_PREFIX):
            seg_key = key[len(_SEG_PREFIX) :]
            if seg_key not in _SEG_FIELDS:
                raise ValueError(f"Unknown segmentation override: {key}")
            seg_kwargs[seg_key] = value
        elif key == "segmentation":
            if isinstance(value, SegmentationConfig):
                top_kwargs["segmentation"] = value
            elif isinstance(value, dict):
                seg_kwargs.update(value)
            else:
                raise ValueError(
                    "segmentation override must be a dict or SegmentationConfig"
                )
        elif key in _TOP_FIELDS:
            top_kwargs[key] = value
        else:
            raise ValueError(f"Unknown matcher override: {key}")

    if seg_kwargs:
        base_seg = top_kwargs.get("segmentation", SegmentationConfig())
        from dataclasses import replace

        top_kwargs["segmentation"] = replace(base_seg, **seg_kwargs)

    return MatcherConfig(**top_kwargs)
