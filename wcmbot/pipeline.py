"""Single-piece orchestration: prepare the template once, then match pieces.

**Functional core, imperative shell.** Disk IO happens only at the edges; the
matching core works on in-memory arrays. The template is loaded + prepared
**once** (border-crop -> cardinal rotation -> grid registration) into a
:class:`~wcmbot.payload.PreparedTemplate`, and every piece then matches against
that bundle. This kills the per-piece template reload/recrop/rerotate the
multipiece loop used to pay (once per region) and removes template-path/rotation
threading from the matching API.

**Preserved-API params deleted (inertia review + spirit review).** The legacy
per-call knobs (``tabs_x``/``tabs_y``, ``infer_tabs``, ``auto_align``) are gone —
tabs + deskew are intrinsic to ``normalize``, which always runs (search needs its
deskew + ``core_side_px``), so there is no "inference off" state at all.
``template_rotation`` is resolved **once** at ``prepare_template`` (the boundary),
not threaded per match: singles prepare at rotation 0, multipiece at the
template's registry ``default_rotation``, so the same ``MatcherConfig`` serves both.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .config import MatcherConfig, build_matcher_config
from .geometry import TEMPLATE_ROTATIONS, register_grid, rotate_calibration
from .imaging import (
    bgr_to_rgb,
    crop_border,
    limit_pixels,
    load_bgr,
    rotate_expand_matrix,
    rotate_quadrant,
    to_bgr,
    transform_points,
)
from .matching import get_engine
from .normalize import PieceNorm, normalize_piece
from .payload import MatchPayload, PreparedTemplate
from .segmentation import get_segmenter
from .templates import TemplateSpec, config_for_spec

# Deskew angles below this are noise (and a warp would only cost interpolation
# blur), so the piece is matched as-is.
_MIN_DESKEW_DEG = 0.1


def _prep_cfg_key(cfg: MatcherConfig) -> tuple:
    """The cfg fields consumed at *prepare* time (baked into the
    ``PreparedTemplate``): grid dims, border crop, calibration. ``find_piece``
    compares this against the prepared bundle so a prepare/search cfg mismatch
    raises instead of silently searching under the template's stale values."""
    return (cfg.cols, cfg.rows, cfg.crop_x, cfg.crop_y, cfg.calibration)


def prepare_template(
    template_bgr: np.ndarray,
    cfg: MatcherConfig,
    *,
    rotation: int = 0,
) -> PreparedTemplate:
    """Border-crop, cardinally rotate, and grid-register a template **once**.

    Resolves all template-side, piece-independent work at the boundary so every
    piece can match against the returned bundle without redoing it. ``rotation``
    is one of :data:`~wcmbot.geometry.TEMPLATE_ROTATIONS` (0/180 — enforced
    here, the one owner; singles use 0, multipiece the registry
    ``default_rotation``). ``cfg.calibration`` is defined in the 0° post-crop
    frame (where the registry fits were performed), so it is rotation-mapped
    here before registration (see ``geometry.rotate_calibration``). The result is
    **representation-independent**: the correlation field is owned/built by the
    engine from ``rgb``.
    """
    if rotation not in TEMPLATE_ROTATIONS:
        raise ValueError(
            f"template rotation must be one of {TEMPLATE_ROTATIONS}, got "
            f"{rotation} — register_grid does not transpose the grid, so a "
            "quarter-turned template would contradict its own lattice"
        )
    cropped = crop_border(template_bgr, cfg.crop_x, cfg.crop_y)
    rgb = bgr_to_rgb(rotate_quadrant(cropped, rotation))
    cal = rotate_calibration(cfg.calibration, rotation, cropped.shape[:2])
    return PreparedTemplate(
        rgb=rgb,
        grid=register_grid(rgb.shape[:2], cfg, calibration=cal),
        prep_key=_prep_cfg_key(cfg),
    )


def prepare_registered_template(
    spec: TemplateSpec,
    *,
    rotation: int,
    extra_overrides: dict[str, object] | None = None,
) -> tuple[MatcherConfig, PreparedTemplate]:
    """A registry template's config (``templates.config_for_spec`` +
    ``extra_overrides``) and its template image loaded and prepared at
    ``rotation`` — the one spelling for the app runtime, the export CLI and
    the harness."""
    cfg = config_for_spec(spec, extra_overrides)
    return cfg, prepare_template(
        load_bgr(str(spec.template_path)), cfg, rotation=rotation
    )


def _level_piece(
    piece_bgr: np.ndarray, mask: np.ndarray, norm: PieceNorm
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate the piece level by ``-deskew`` (so the search needs only the 4
    cardinal rotations), carrying the mask (nearest-neighbour) and the core
    corners through the exact same affine. Returns (piece, mask, corners)."""
    if abs(norm.deskew_deg) < _MIN_DESKEW_DEG:
        return piece_bgr, mask, norm.core_corners
    matrix, (nw, nh) = rotate_expand_matrix(piece_bgr.shape[:2], -norm.deskew_deg)
    piece = cv2.warpAffine(piece_bgr, matrix, (nw, nh), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(mask, matrix, (nw, nh), flags=cv2.INTER_NEAREST)
    return piece, mask, transform_points(norm.core_corners, matrix)


def piece_front_end(
    piece_bgr: np.ndarray, cfg: MatcherConfig
) -> tuple[np.ndarray, np.ndarray, PieceNorm]:
    """The piece front-end, shared by :func:`find_piece` and the harness's
    ``--tabs-only`` diagnostic so both measure one path: cap the photo to the
    working resolution (``cfg.max_input_px``) -> segment -> normalize. Returns
    ``(working_bgr, mask, norm)``, all in the working-resolution frame."""
    piece_bgr = limit_pixels(to_bgr(piece_bgr), cfg.max_input_px)
    mask = get_segmenter(cfg).mask(piece_bgr, cfg)
    return piece_bgr, mask, normalize_piece(mask)


def find_piece(
    piece_bgr: np.ndarray,
    template: PreparedTemplate,
    cfg: MatcherConfig,
) -> MatchPayload:
    """Match one piece (BGR array) against an already-:func:`prepare_template`-d
    template. The array-based matching core — no disk IO, no template prep.
    Public API.

    segment -> normalize -> deskew-level -> crop to the mask -> engine search.
    One committed method per stage; no fallbacks.
    """
    if template.prep_key is not None and template.prep_key != _prep_cfg_key(cfg):
        raise ValueError(
            "find_piece: cfg's template-side fields (cols/rows, crop, "
            "calibration) differ from those the template was prepared with — "
            "these are baked in at prepare_template time, so overriding them "
            "per-search silently does nothing; re-prepare with this cfg"
        )
    piece_bgr, mask, norm = piece_front_end(piece_bgr, cfg)

    piece_level, mask_level, corners = _level_piece(piece_bgr, mask, norm)
    ys, xs = np.nonzero(mask_level)
    if xs.size == 0:
        raise ValueError("find_piece: piece mask is empty after leveling")
    x0, y0 = int(xs.min()), int(ys.min())
    piece_crop = piece_level[y0 : int(ys.max()) + 1, x0 : int(xs.max()) + 1]
    mask_crop = mask_level[y0 : int(ys.max()) + 1, x0 : int(xs.max()) + 1]
    norm_crop = replace(norm, core_corners=corners - np.array([x0, y0]))

    piece_rgb = bgr_to_rgb(piece_crop)
    engine = get_engine(cfg, template)
    # The engine's piece imagery is built ONCE here and serves both the search
    # and the payload's diagnostic piece_field (previously derived twice).
    piece_field, pattern_mask = engine.piece_pattern(piece_rgb, mask_crop)
    matches = engine.search(piece_field, pattern_mask, norm_crop, cfg)
    return MatchPayload(
        template_rgb=template.rgb,
        template_field=engine.field,
        piece_rgb=piece_rgb,
        piece_mask=mask_crop,
        piece_field=piece_field,
        matches=matches,
        tabs_x=norm.tabs_x,
        tabs_y=norm.tabs_y,
        deskew_deg=norm.deskew_deg,
    )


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
