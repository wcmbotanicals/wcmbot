"""Single-piece orchestration: prepare the template once, then match pieces.

**Functional core, imperative shell.** Disk IO happens only at the edges; the
matching core works on in-memory arrays. The template is loaded + prepared
**once** (border-crop -> cardinal rotation -> grid registration) into a
:class:`~wcmbot.payload.PreparedTemplate`, and every piece then matches against
that bundle. This kills the per-piece template reload/recrop/rerotate the
multipiece loop used to pay (once per region) and removes template-path/rotation
threading from the matching API.

**Wave-0 scaffold (Wave-2 wiring).** ``prepare_template`` is real (its primitives
exist); the per-piece ``find_piece`` body + engine land in Wave 2. Public
signatures are NOT frozen — reworked freely (no backward-compat; legacy in ``old/``).

**Preserved-API params deleted (inertia review + spirit review).** The legacy
per-call knobs (``tabs_x``/``tabs_y``, ``infer_tabs``, ``auto_align``) are gone —
tabs + deskew are intrinsic to ``normalize``, which always runs (search needs its
deskew + ``core_side_px``), so there is no "inference off" state at all.
``template_rotation`` is resolved **once** at ``prepare_template`` (the boundary),
not threaded per match: singles prepare at rotation 0, multipiece at the
template's registry ``default_rotation``, so the same ``MatcherConfig`` serves both.
"""

from __future__ import annotations

import numpy as np

from .config import MatcherConfig, build_matcher_config
from .geometry import register_grid
from .imaging import bgr_to_rgb, crop_border, load_bgr, rotate_quadrant
from .payload import MatchPayload, PreparedTemplate


def prepare_template(
    template_bgr: np.ndarray,
    cfg: MatcherConfig,
    *,
    rotation: int = 0,
) -> PreparedTemplate:
    """Border-crop, cardinally rotate, and grid-register a template **once**.

    Resolves all template-side, piece-independent work at the boundary so every
    piece can match against the returned bundle without redoing it. ``rotation``
    is a cardinal multiple of 90 (singles use 0; multipiece passes the template's
    registry ``default_rotation``). The result is **representation-independent**
    (the correlation field is owned/built by the engine from ``rgb``), so a Wave-2
    bake-off over representations prepares the template only once.
    """
    cropped = crop_border(template_bgr, cfg.crop_x, cfg.crop_y)
    rgb = bgr_to_rgb(rotate_quadrant(cropped, rotation))
    return PreparedTemplate(rgb=rgb, grid=register_grid(rgb.shape[:2], cfg))


def find_piece(
    piece_bgr: np.ndarray,
    template: PreparedTemplate,
    cfg: MatcherConfig,
) -> MatchPayload:
    """Match one piece (BGR array) against an already-:func:`prepare_template`-d
    template. The array-based matching core — no disk IO, no template prep. Public API.

    TODO(Wave 2): segment -> normalize -> ``engine = get_engine(cfg, template)`` ->
    ``engine.search(piece_rgb, piece_mask, norm, cfg)`` -> assemble MatchPayload.
    One committed method per stage; no fallbacks.
    """
    raise NotImplementedError("Wave 2: find_piece orchestration")


def find_piece_in_template(
    piece_path: str,
    template_path: str,
    *,
    template_rotation: int = 0,
    matcher_config: MatcherConfig | None = None,
) -> MatchPayload:
    """Convenience shell over :func:`find_piece` for path inputs (CLI / one-off):
    load both images, prepare the template, match. Public API.

    For batch work that reuses one template (multipiece, the singles gate), call
    :func:`prepare_template` once and :func:`find_piece` per piece instead of
    paying the load + prepare cost on every call.
    """
    cfg = matcher_config or build_matcher_config()
    template = prepare_template(
        load_bgr(template_path), cfg, rotation=template_rotation
    )
    return find_piece(load_bgr(piece_path), template, cfg)


def render_primary_views(
    payload: MatchPayload, match_index: int
) -> dict[str, np.ndarray]:
    """Assemble the diagnostic view dict for a given match. Public API.
    TODO(Wave 3 app / Wave 1 C viz): build from payload + viz primitives."""
    raise NotImplementedError("Wave 3: render_primary_views")
