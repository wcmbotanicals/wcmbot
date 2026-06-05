"""Single-piece orchestration: segment -> normalize -> search -> MatchPayload.

**Wave-0 scaffold (Wave-2 wiring).** These are the public entry points the app
and the gate call. Signatures are NOT frozen — they are reworked freely as the
rebuild improves (no backward-compatibility obligation; legacy is in ``old/``).
The body is wired in Wave 2 once segmentation/normalize/search land.

**Open Wave-2 contract decision (param vs ``MatcherConfig``):** before wiring the
body, decide the override semantics — and whether these legacy-shaped per-call
params should survive at all (they are preserved-API suspects):
  - ``infer_tabs`` (param) duplicates ``cfg.infer_tabs``: keep only one. Proposed:
    param overrides cfg when not ``None``; drop it if the override is never used.
  - ``tabs_x``/``tabs_y`` are legacy *manual* tab-count overrides that skip
    inference. With deterministic normalization they may be dead — candidate to
    delete unless an explicit escape-hatch is wanted.
  - ``auto_align``: deskew is now intrinsic to ``normalize`` (it *replaces* Hough
    auto-align), so a bool toggle may be vestigial — candidate to delete or fold
    into the reworked auto-align design.
"""

from __future__ import annotations

import numpy as np

from .config import MatcherConfig
from .imaging import load_bgr
from .payload import MatchPayload


def find_piece_in_template(
    piece_image_path: str,
    template_image_path: str,
    tabs_x: int | None = None,
    tabs_y: int | None = None,
    auto_align: bool = False,
    infer_tabs: bool | None = None,
    template_rotation: int | None = None,
    matcher_config: MatcherConfig | None = None,
) -> MatchPayload:
    """Locate a single piece within the template. Public API."""
    piece_bgr = load_bgr(piece_image_path)
    return find_piece_in_template_bgr(
        piece_bgr,
        template_image_path,
        tabs_x=tabs_x,
        tabs_y=tabs_y,
        auto_align=auto_align,
        infer_tabs=infer_tabs,
        template_rotation=template_rotation,
        matcher_config=matcher_config,
    )


def find_piece_in_template_bgr(
    piece_bgr: np.ndarray,
    template_image_path: str,
    tabs_x: int | None = None,
    tabs_y: int | None = None,
    auto_align: bool = False,
    infer_tabs: bool | None = None,
    template_rotation: int | None = None,
    matcher_config: MatcherConfig | None = None,
) -> MatchPayload:
    """Like :func:`find_piece_in_template` but takes a BGR array (avoids disk IO
    when solving multipiece grids). Public API.

    TODO(Wave 2): resolve config (``matcher_config or build_matcher_config()``);
    load + border-crop template -> segment -> normalize -> register grid ->
    engine.search -> assemble MatchPayload. One committed method per stage; no
    fallbacks. Settle the param-vs-config override semantics first (see module
    docstring).
    """
    raise NotImplementedError("Wave 2: find_piece_in_template_bgr orchestration")


def render_primary_views(
    payload: MatchPayload, match_index: int
) -> dict[str, np.ndarray]:
    """Assemble the diagnostic view dict for a given match. Public API (stable).
    TODO(Wave 3 app / Wave 1 C viz): build from payload + viz primitives."""
    raise NotImplementedError("Wave 3: render_primary_views")
