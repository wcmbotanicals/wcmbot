"""Single-piece orchestration: segment -> normalize -> search -> MatchPayload.

**Wave-0 scaffold (Wave-2 wiring).** These are the public entry points the app
and the gate call. Signatures are NOT frozen — they are reworked freely as the
rebuild improves (no backward-compatibility obligation; legacy is in ``old/``).
The body is wired in Wave 2 once segmentation/normalize/search land.

**Preserved-API params deleted (inertia review).** The legacy per-call knobs are
gone — nothing is kept for old callers:
  - ``tabs_x``/``tabs_y`` (manual tab-count overrides) — dead under deterministic
    ``normalize``, which derives tabs from the contour.
  - ``infer_tabs`` (param) — duplicated ``cfg.infer_tabs``; the config field is the
    single tab-inference channel.
  - ``auto_align`` (bool) — deskew is intrinsic to ``normalize`` (it *replaces* the
    legacy Hough auto-align), so the toggle was vestigial.

``template_rotation`` stays a per-call arg on purpose — it is NOT a config
constant. The singles solve every template at rotation 0 (sample_puzzle's registry
``default_rotation`` of 180 is a display default, not the single-piece ground-truth
orientation), while multipiece passes the template's ``default_rotation``. The same
``MatcherConfig`` serves both, so the orientation has to travel per call.
"""

from __future__ import annotations

import numpy as np

from .config import MatcherConfig
from .imaging import load_bgr
from .payload import MatchPayload


def find_piece_in_template(
    piece_image_path: str,
    template_image_path: str,
    *,
    template_rotation: int | None = None,
    matcher_config: MatcherConfig | None = None,
) -> MatchPayload:
    """Locate a single piece within the template. Public API."""
    piece_bgr = load_bgr(piece_image_path)
    return find_piece_in_template_bgr(
        piece_bgr,
        template_image_path,
        template_rotation=template_rotation,
        matcher_config=matcher_config,
    )


def find_piece_in_template_bgr(
    piece_bgr: np.ndarray,
    template_image_path: str,
    *,
    template_rotation: int | None = None,
    matcher_config: MatcherConfig | None = None,
) -> MatchPayload:
    """Like :func:`find_piece_in_template` but takes a BGR array (avoids disk IO
    when solving multipiece grids). Public API.

    TODO(Wave 2): resolve config (``matcher_config or build_matcher_config()``);
    load + border-crop template, apply ``template_rotation`` -> segment ->
    normalize -> register grid -> engine.search -> assemble MatchPayload. One
    committed method per stage; no fallbacks.
    """
    raise NotImplementedError("Wave 2: find_piece_in_template_bgr orchestration")


def render_primary_views(
    payload: MatchPayload, match_index: int
) -> dict[str, np.ndarray]:
    """Assemble the diagnostic view dict for a given match. Public API.
    TODO(Wave 3 app / Wave 1 C viz): build from payload + viz primitives."""
    raise NotImplementedError("Wave 3: render_primary_views")
