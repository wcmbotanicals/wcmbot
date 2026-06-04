"""Single-piece orchestration: segment -> normalize -> search -> MatchPayload.

**Wave-0 contract (Wave-2 wiring).** These are the *stable public entry points*
the app and the gate call. Signatures are frozen here; the body is wired in
Wave 2 once segmentation/normalize/search land.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .config import MatcherConfig, build_matcher_config
from .imaging import load_bgr
from .payload import MatchPayload


def find_piece_in_template(
    piece_image_path: str,
    template_image_path: str,
    knobs_x: Optional[int] = None,
    knobs_y: Optional[int] = None,
    auto_align: bool = False,
    infer_knobs: Optional[bool] = None,
    template_rotation: Optional[int] = None,
    matcher_config: Optional[MatcherConfig] = None,
) -> MatchPayload:
    """Locate a single piece within the template. Public API (stable)."""
    piece_bgr = load_bgr(piece_image_path)
    return find_piece_in_template_bgr(
        piece_bgr,
        template_image_path,
        knobs_x=knobs_x,
        knobs_y=knobs_y,
        auto_align=auto_align,
        infer_knobs=infer_knobs,
        template_rotation=template_rotation,
        matcher_config=matcher_config,
    )


def find_piece_in_template_bgr(
    piece_bgr: np.ndarray,
    template_image_path: str,
    knobs_x: Optional[int] = None,
    knobs_y: Optional[int] = None,
    auto_align: bool = False,
    infer_knobs: Optional[bool] = None,
    template_rotation: Optional[int] = None,
    matcher_config: Optional[MatcherConfig] = None,
) -> MatchPayload:
    """Like :func:`find_piece_in_template` but takes a BGR array (avoids disk IO
    when solving multipiece grids). Public API (stable).

    TODO(Wave 2): segment -> normalize -> register grid -> engine.search ->
    assemble MatchPayload. One committed method per stage; no fallbacks.
    """
    _cfg = matcher_config or build_matcher_config()
    raise NotImplementedError("Wave 2: find_piece_in_template_bgr orchestration")


def render_primary_views(
    payload: MatchPayload, match_index: int
) -> Dict[str, np.ndarray]:
    """Assemble the diagnostic view dict for a given match. Public API (stable).
    TODO(Wave 3 app / Wave 1 C viz): build from payload + viz primitives."""
    raise NotImplementedError("Wave 3: render_primary_views")
