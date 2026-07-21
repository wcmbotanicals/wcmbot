"""Visualization primitives + view assembly (NumPy/OpenCV only, UI-agnostic).

**Wave-1 (agent C) + Wave-3 (app views).** The fiddly geometry (grid-overlay
label placement, multipiece overview) is ported from ``old/wcmbot/viz.py`` —
*reuse the math, retype the code* — adapted to the typed
:class:`~wcmbot.payload.Match` / :class:`~wcmbot.payload.MultipieceRegion`.

Placement rendering is **outline-only** (user directive, Wave 2.6): a match is
confirmed by showing the piece *rotated to its matched orientation* beside a
*tight zoom of the matched region with the piece contour drawn on it* — never by
alpha-compositing the piece as a shaded interior over the template (on
featureless templates the shading just obscures the texture being matched).
The legacy ``overlay_piece_on_template`` died with that directive.

The payload-level assemblers live here too: :func:`render_primary_views`
(everything for one match), and the finer-grained
:func:`render_placement_pair` / :func:`render_diagnostics` the app composes
its screens from.

Presentation values (colours, line/label styling, dash geometry, tile sizes)
are module-level constants here — presentation, *not* ``MatcherConfig``. Image
rotation is reused from ``imaging`` rather than re-spelled. Colours are **RGB**
(the pipeline's display arrays are RGB; cv2 drawing is channel-order agnostic).
"""

from __future__ import annotations

import cv2
import numpy as np

from .imaging import bgr_to_rgb, rgb_to_bgr, rotate_quadrant
from .payload import Match, MatchPayload, MultipieceRegion

# --- presentation constants (named, single-sourced; not MatcherConfig) ------ #
DEFAULT_GRID_MARGIN = 40
GRID_CANVAS_BG = 245  # light-gray surround behind the labels
GRID_LINE_COLOR = (255, 255, 255)
GRID_LINE_THICKNESS = 2
GRID_LABEL_COLOR = (0, 0, 0)
GRID_FONT = cv2.FONT_HERSHEY_SIMPLEX
GRID_FONT_SCALE = 0.8
GRID_FONT_THICKNESS = 2
GRID_DASH_LENGTH = 10
GRID_GAP_LENGTH = 10

# Per-piece colour cycle (RGB) shared by the multipiece overview, the template
# outlines and the app's results table — one palette, one owner.
PIECE_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0),  # red
    (0, 0, 255),  # blue
    (255, 165, 0),  # orange
    (255, 0, 255),  # magenta
    (0, 255, 255),  # cyan
    (255, 255, 0),  # yellow
    (255, 0, 128),  # pink
    (0, 128, 255),  # light blue
    (0, 255, 128),  # green-cyan
)
MATCH_OUTLINE_COLOR = PIECE_COLORS[0]
MATCH_OUTLINE_THICKNESS = 3
# Thinner outline inside the tight region zoom (the crop is small; 3px reads
# as a blob at that scale).
ZOOM_OUTLINE_THICKNESS = 2
# Tight-zoom padding around a match bbox, as a fraction of its larger side
# (~±1 cell for a typical 1-cell-plus-tabs piece — the user-preferred framing
# for judging a placement; ±4 cells was measured "too far out to judge fit").
ZOOM_PAD_FRAC = 0.6
# Neutral backdrop behind a masked piece (matches the grid canvas gray).
PIECE_BG_GRAY = GRID_CANVAS_BG
# Both halves of a placement pair are normalized to this height so the piece
# photo (camera resolution) and the template zoom (template resolution) read at
# comparable scale.
PAIR_TILE_HEIGHT = 360
# Label strip above stacked pair rows ("Piece 3" headers).
LABEL_STRIP_HEIGHT = 28
LABEL_STRIP_BG = 235
LABEL_STRIP_FONT_SCALE = 0.6
LABEL_STRIP_MARGIN = (8, 9)  # (left, baseline-from-bottom) text inset


def draw_grid_on_template(
    image_rgb: np.ndarray,
    rows: int,
    cols: int,
    *,
    rotation: int = 0,
    margin: int = DEFAULT_GRID_MARGIN,
) -> np.ndarray:
    """Dotted grid overlay with row/col labels outside the image edges (RGB in,
    RGB out). ``rotation`` of 90/270 swaps the row/col counts so labels match the
    displayed orientation.

    The whole input image is translated by ``+margin`` onto the label canvas, so
    content drawn on ``image_rgb`` *before* this call (match outlines) stays
    aligned without any coordinate bookkeeping."""
    if rotation in (90, 270):
        rows, cols = cols, rows

    h, w = image_rgb.shape[:2]
    expanded = np.full(
        (h + 2 * margin, w + 2 * margin, 3), GRID_CANVAS_BG, dtype=np.uint8
    )
    expanded[margin : margin + h, margin : margin + w] = image_rgb
    canvas = rgb_to_bgr(expanded)

    cell_w = w / cols
    cell_h = h / rows
    step = GRID_DASH_LENGTH + GRID_GAP_LENGTH

    for col_idx in range(cols + 1):
        x = margin + int(col_idx * cell_w)
        for y in range(margin, margin + h, step):
            cv2.line(
                canvas,
                (x, y),
                (x, min(y + GRID_DASH_LENGTH, margin + h)),
                GRID_LINE_COLOR,
                GRID_LINE_THICKNESS,
                cv2.LINE_AA,
            )
    for row_idx in range(rows + 1):
        y = margin + int(row_idx * cell_h)
        for x in range(margin, margin + w, step):
            cv2.line(
                canvas,
                (x, y),
                (min(x + GRID_DASH_LENGTH, margin + w), y),
                GRID_LINE_COLOR,
                GRID_LINE_THICKNESS,
                cv2.LINE_AA,
            )

    for row_idx in range(rows):
        y = margin + int((row_idx + 0.5) * cell_h)
        label = str(row_idx + 1)
        (tw, th), _ = cv2.getTextSize(
            label, GRID_FONT, GRID_FONT_SCALE, GRID_FONT_THICKNESS
        )
        for lx in (margin // 2 - tw // 2, margin + w + margin // 2 - tw // 2):
            cv2.putText(
                canvas,
                label,
                (lx, y + th // 2),
                GRID_FONT,
                GRID_FONT_SCALE,
                GRID_LABEL_COLOR,
                GRID_FONT_THICKNESS,
                cv2.LINE_AA,
            )
    for col_idx in range(cols):
        x = margin + int((col_idx + 0.5) * cell_w)
        label = str(col_idx + 1)
        (tw, th), _ = cv2.getTextSize(
            label, GRID_FONT, GRID_FONT_SCALE, GRID_FONT_THICKNESS
        )
        for ly in (margin // 2 + th // 2, margin + h + margin // 2 + th // 2):
            cv2.putText(
                canvas,
                label,
                (x - tw // 2, ly),
                GRID_FONT,
                GRID_FONT_SCALE,
                GRID_LABEL_COLOR,
                GRID_FONT_THICKNESS,
                cv2.LINE_AA,
            )

    return bgr_to_rgb(canvas)


# --------------------------------------------------------------------------- #
# match outlines (the committed placement rendering — outline, never shading)
# --------------------------------------------------------------------------- #
def _outline_polys(match: Match, shift: tuple[int, int] = (0, 0)) -> list[np.ndarray]:
    """The match's piece contours (template coords) as int32 polylines, shifted
    by ``shift``; falls back to the bbox rectangle when contours are absent
    (hand-built matches in tests)."""
    sx, sy = shift
    if match.contours:
        return [
            (np.asarray(c).reshape(-1, 2) + np.array([sx, sy])).astype(np.int32)
            for c in match.contours
        ]
    tlx, tly = match.tl
    brx, bry = match.br
    box = np.array(
        [[tlx, tly], [brx, tly], [brx, bry], [tlx, bry]], dtype=np.int32
    ) + np.array([sx, sy])
    return [box]


def draw_match_outline(
    canvas_rgb: np.ndarray,
    match: Match,
    *,
    color: tuple[int, int, int] = MATCH_OUTLINE_COLOR,
    thickness: int = MATCH_OUTLINE_THICKNESS,
    label: str | None = None,
    shift: tuple[int, int] = (0, 0),
) -> None:
    """Draw the piece outline (and an optional centre label) for ``match`` onto
    ``canvas_rgb`` **in place**. ``shift`` offsets all coordinates (used by
    zoomed crops whose origin is not the template origin)."""
    cv2.polylines(
        canvas_rgb, _outline_polys(match, shift), True, color, thickness, cv2.LINE_AA
    )
    if label is None:
        return
    cx = int(match.center[0]) + shift[0]
    cy = int(match.center[1]) + shift[1]
    font_scale, font_thickness = GRID_FONT_SCALE, GRID_FONT_THICKNESS
    (tw, th), _ = cv2.getTextSize(label, GRID_FONT, font_scale, font_thickness)
    org = (int(cx - tw / 2), int(cy + th / 2))
    cv2.putText(
        canvas_rgb,
        label,
        org,
        GRID_FONT,
        font_scale,
        (0, 0, 0),
        font_thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas_rgb,
        label,
        org,
        GRID_FONT,
        font_scale,
        color,
        font_thickness,
        cv2.LINE_AA,
    )


def match_region_zoom(
    template_rgb: np.ndarray,
    match: Match,
    *,
    pad_frac: float = ZOOM_PAD_FRAC,
    color: tuple[int, int, int] = MATCH_OUTLINE_COLOR,
    thickness: int = ZOOM_OUTLINE_THICKNESS,
) -> np.ndarray:
    """Tight zoom of the matched template region with the piece outline drawn on
    it — the placement-confirmation view (outline only; the template texture
    under the piece stays fully visible)."""
    h, w = template_rgb.shape[:2]
    tlx, tly = match.tl
    brx, bry = match.br
    pad = int(round(pad_frac * max(brx - tlx, bry - tly)))
    x0, y0 = max(0, tlx - pad), max(0, tly - pad)
    x1, y1 = min(w, brx + pad), min(h, bry + pad)
    crop = template_rgb[y0:y1, x0:x1].copy()
    draw_match_outline(crop, match, color=color, thickness=thickness, shift=(-x0, -y0))
    return crop


def rotate_masked_piece(
    piece_rgb: np.ndarray,
    piece_mask: np.ndarray,
    rot: int,
    *,
    background: int = PIECE_BG_GRAY,
) -> np.ndarray:
    """The masked piece rotated to its matched cardinal orientation on a neutral
    backdrop — the other half of the placement-confirmation pair."""
    shown = np.full_like(piece_rgb, background)
    fg = piece_mask > 0
    shown[fg] = piece_rgb[fg]
    return rotate_quadrant(shown, rot)


# --------------------------------------------------------------------------- #
# multipiece overview + stacking
# --------------------------------------------------------------------------- #
def build_multipiece_overview(
    grid_bgr: np.ndarray,
    regions: list[MultipieceRegion],
    colors_rgb: tuple[tuple[int, int, int], ...] = PIECE_COLORS,
    *,
    max_dim: int = 1400,
) -> np.ndarray:
    """Diagnostic overview: detected contours + 1-based indices drawn over a
    downscaled copy of the grid photo (BGR in, RGB out)."""
    h, w = grid_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        preview = cv2.resize(
            grid_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    else:
        preview = grid_bgr.copy()
    preview = bgr_to_rgb(preview)

    for idx, region in enumerate(regions):
        color = colors_rgb[idx % len(colors_rgb)]
        cnt = region.contour
        if scale < 1.0:
            cnt = (cnt * scale).astype(np.int32)
        cv2.drawContours(preview, [cnt], -1, color, 2)

        x, y, bw, bh = region.bbox
        if scale < 1.0:
            x, y = int(x * scale), int(y * scale)
            bw, bh = max(1, int(bw * scale)), max(1, int(bh * scale))
        cx, cy = x + bw // 2, y + bh // 2

        label = str(idx + 1)
        font_scale = max(1.4, min(bw, bh) / 60)
        thickness = max(2, int(font_scale * 1.5))
        (tw, th), _ = cv2.getTextSize(label, GRID_FONT, font_scale, thickness)
        label_x = max(x + 4, min(int(cx - tw / 2), x + bw - tw - 4))
        label_y = max(y + th + 4, min(int(cy + th / 2), y + bh - 4))

        pad = 6
        cv2.rectangle(
            preview,
            (max(0, label_x - pad), max(0, label_y - th - pad)),
            (
                min(preview.shape[1] - 1, label_x + tw + pad),
                min(preview.shape[0] - 1, label_y + pad),
            ),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            preview,
            label,
            (label_x, label_y),
            GRID_FONT,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    return preview


def _prepare_rgb_u8(images: list[np.ndarray]) -> list[np.ndarray]:
    """Coerce a list of images to 3-channel uint8, dropping ``None`` entries."""
    prepared: list[np.ndarray] = []
    for img in images:
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        prepared.append(img)
    return prepared


def stack_images_vertical(
    images: list[np.ndarray],
    *,
    gap: int = 8,
    background: int = 255,
    max_width: int = 0,
) -> np.ndarray | None:
    """Stack RGB (or gray) images vertically, left-aligned, on a solid
    background. ``max_width`` > 0 downscales wider inputs to fit."""
    prepared = _prepare_rgb_u8(images)
    if not prepared:
        return None

    max_w = max(img.shape[1] for img in prepared)
    if max_width and max_w > max_width:
        scale = max_width / max_w
        prepared = [
            cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
            for img in prepared
        ]
        max_w = max(img.shape[1] for img in prepared)

    heights = [img.shape[0] for img in prepared]
    total_h = sum(heights) + gap * (len(prepared) - 1)
    out = np.full((total_h, max_w, 3), background, dtype=np.uint8)
    y = 0
    for img in prepared:
        h, w = img.shape[:2]
        out[y : y + h, :w] = img
        y += h + gap
    return out


def stack_images_horizontal(
    images: list[np.ndarray],
    *,
    gap: int = 12,
    background: int = 255,
    height: int = 0,
) -> np.ndarray | None:
    """Stack images side by side on a solid background. ``height`` > 0 rescales
    every input to that height first (the placement pair normalizes a camera-res
    piece against a template-res zoom this way)."""
    prepared = _prepare_rgb_u8(images)
    if not prepared:
        return None

    if height:
        prepared = [
            cv2.resize(
                img,
                (max(1, int(round(img.shape[1] * height / img.shape[0]))), height),
                interpolation=cv2.INTER_AREA
                if img.shape[0] > height
                else cv2.INTER_LINEAR,
            )
            for img in prepared
        ]

    max_h = max(img.shape[0] for img in prepared)
    total_w = sum(img.shape[1] for img in prepared) + gap * (len(prepared) - 1)
    out = np.full((max_h, total_w, 3), background, dtype=np.uint8)
    x = 0
    for img in prepared:
        h, w = img.shape[:2]
        y0 = (max_h - h) // 2
        out[y0 : y0 + h, x : x + w] = img
        x += w + gap
    return out


def label_image(image_rgb: np.ndarray, text: str) -> np.ndarray:
    """Prepend a text strip above an image (piece headers in stacked views)."""
    h, w = image_rgb.shape[:2]
    strip = np.full((LABEL_STRIP_HEIGHT, w, 3), LABEL_STRIP_BG, dtype=np.uint8)
    cv2.putText(
        strip,
        text,
        (LABEL_STRIP_MARGIN[0], LABEL_STRIP_HEIGHT - LABEL_STRIP_MARGIN[1]),
        GRID_FONT,
        LABEL_STRIP_FONT_SCALE,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([strip, image_rgb])


def to_display_u8(arr: np.ndarray) -> np.ndarray:
    """Min-max-normalize an arbitrary (float) array to displayable uint8. Used
    on the payload's opaque ``*_field`` imagery — pure display scaling, no
    interpretation of the representation."""
    a = np.asarray(arr, dtype=np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi <= lo:
        return np.zeros(a.shape, dtype=np.uint8)
    return (255.0 * (a - lo) / (hi - lo)).astype(np.uint8)


# --------------------------------------------------------------------------- #
# view assembly (public API over MatchPayload)
# --------------------------------------------------------------------------- #
# The mask/field diagnostic panel names, spelled once — render_diagnostics
# produces exactly these keys and the app's panel wiring consumes them.
DIAGNOSTIC_KEYS = ("piece", "piece_mask", "piece_field", "template_field")


def render_placement_pair(payload: MatchPayload, match_index: int) -> np.ndarray:
    """The placement-confirmation pair for one match: the masked piece rotated
    to its matched orientation beside the outline-only region zoom, both at
    :data:`PAIR_TILE_HEIGHT`. Split out of :func:`render_primary_views` so the
    app's streamed multipiece view can (re)build one piece's pair without
    paying for a full-template copy."""
    match = payload.matches[payload.clamp_index(match_index)]
    piece_rotated = rotate_masked_piece(
        payload.piece_rgb, payload.piece_mask, match.rot
    )
    region_zoom = match_region_zoom(payload.template_rgb, match)
    return stack_images_horizontal(
        [piece_rotated, region_zoom], height=PAIR_TILE_HEIGHT
    )


def render_diagnostics(payload: MatchPayload) -> dict[str, np.ndarray]:
    """The :data:`DIAGNOSTIC_KEYS` panels only (piece crop, mask, and the two
    display-normalized correlation fields) — match-independent, and cheap
    compared to the placement views, so the app's diagnostics panel can
    re-render without paying for a full-template copy."""
    return {
        "piece": payload.piece_rgb,
        "piece_mask": (payload.piece_mask > 0).astype(np.uint8) * 255,
        "piece_field": to_display_u8(payload.piece_field),
        "template_field": to_display_u8(payload.template_field),
    }


def render_primary_views(
    payload: MatchPayload, match_index: int
) -> dict[str, np.ndarray]:
    """Assemble every named view image for one match of a solved payload.

    Keys: ``template`` (full template + selected-match outline, un-margined so
    a grid overlay can be layered after), ``region_zoom`` + ``piece_rotated``
    (the outline-only placement-confirmation halves), ``pair`` (the two side by
    side at a common height), and the :data:`DIAGNOSTIC_KEYS` panels.
    ``match_index`` is clamped (:meth:`~wcmbot.payload.MatchPayload.clamp_index`).

    The one-payload-everything assembler (public API). The app composes its
    screens from the finer-grained pieces instead — multi-piece outlines via
    :func:`draw_match_outline`, pairs via :func:`render_placement_pair`,
    panels via :func:`render_diagnostics`."""
    idx = payload.clamp_index(match_index)
    match = payload.matches[idx]

    template = payload.template_rgb.copy()
    draw_match_outline(template, match)

    return {
        "template": template,
        "region_zoom": match_region_zoom(payload.template_rgb, match),
        "piece_rotated": rotate_masked_piece(
            payload.piece_rgb, payload.piece_mask, match.rot
        ),
        "pair": render_placement_pair(payload, idx),
        **render_diagnostics(payload),
    }
