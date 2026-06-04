"""Single-piece orchestration: segment -> normalize -> search -> MatchPayload.

**Wave-0 contract (Wave-2 wiring).** These are the *stable public entry points*
the app and the gate call. Signatures are frozen here; the body is wired in
Wave 2 once segmentation/normalize/search land.
"""

from __future__ import annotations

import numpy as np

from .config import MatcherConfig, build_matcher_config
from .imaging import load_bgr
from .payload import MatchPayload


def find_piece_in_template(
    piece_image_path: str,
    template_image_path: str,
    knobs_x: int | None = None,
    knobs_y: int | None = None,
    auto_align: bool = False,
    infer_knobs: bool | None = None,
    template_rotation: int | None = None,
    matcher_config: MatcherConfig | None = None,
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
    knobs_x: int | None = None,
    knobs_y: int | None = None,
    auto_align: bool = False,
    infer_knobs: bool | None = None,
    template_rotation: int | None = None,
    matcher_config: MatcherConfig | None = None,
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
) -> dict[str, np.ndarray]:
    """Assemble the diagnostic view dict for a given match. Public API (stable).
    TODO(Wave 3 app / Wave 1 C viz): build from payload + viz primitives."""
    raise NotImplementedError("Wave 3: render_primary_views")
