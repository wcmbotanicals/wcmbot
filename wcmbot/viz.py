"""Visualization primitives + view assembly (NumPy/OpenCV only, UI-agnostic).

Everything here draws from the typed :class:`~wcmbot.payload.Match` /
:class:`~wcmbot.payload.MultipieceRegion` contracts.

:func:`draw_grid_on_template` is the ONE grid-drawing owner (app overlay and
print export): it draws the matcher's calibrated
:class:`~wcmbot.geometry.GridRegistration` lattice — never a uniform split of
the image — sized in cell-pitch units so it renders identically at template
and at print resolution.

Placement rendering is **outline-only** (a deliberate design choice): a match is
confirmed by showing the piece *rotated to its matched orientation* beside a
*tight zoom of the matched region with the piece contour drawn on it* — never by
alpha-compositing the piece as a shaded interior over the template (on
featureless templates the shading just obscures the texture being matched).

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

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from .geometry import GridRegistration
from .imaging import bgr_to_rgb, resize, rotate_expand_matrix, rotate_quadrant
from .payload import Match, MatchPayload, MultipieceRegion

# --- presentation constants (named, single-sourced; not MatcherConfig) ------ #
# Every overlay's text goes through :func:`draw_text` on OpenCV 5's TrueType
# renderer (pixel sizes, real weights, Unicode — the app headers' "—"/"°"). The
# Hershey ``putText`` overload is deliberately unused: OpenCV 5 ignores its
# stroke ``thickness``, which silently erased the halo/outline passes the
# overlays were built on.
TEXT_FONT = cv2.FontFace("sans")
# Semibold: regular (400) strokes read thin over the busy grass texture at
# label sizes; bold (800) closes up the digit counters.
TEXT_WEIGHT = 600
# Match-outline labels (piece indices) — fixed pixel digit height, drawn at
# template resolution, outlined in black so any piece colour reads.
MATCH_LABEL_HEIGHT_PX = 18
MATCH_LABEL_OUTLINE_PX = 2

# Grid overlay geometry is sized in units of the lattice's on-image cell pitch
# (the smaller cell side unless noted), so one overlay looks the same at
# template resolution (the app) and at print resolution (the export, drawn
# after upscaling to its DPI — never drawn small and upscaled, which blurs the
# text).
GRID_MARGIN_FRAC = 1.0  # label margin around the image
# Outside row/col number height, per unit of the COLUMN pitch (what spaces the
# top/bottom numbers): a 2-digit number spans ~3/4 of a column, leaving a clear
# gap between neighbours (0.44 crowded them), and the app's numbers stay close
# to their long-standing 17.6 px (15/17 px on grass/maze, whose cells are
# 40 x 35 / 45 x 45 px there — sizing by the smaller side shrank grass's to 13).
GRID_MARGIN_LABEL_FRAC = 0.38
GRID_LABEL_COLOR = (0, 0, 0)
# Per-cell "R<row>" over "C<col>" labels (print export): as large as the cell
# allows — the two-line block (halo included) fills CELL_LABEL_FILL of the
# cell along whichever side binds first (usually the widest label, e.g. "C36",
# across the cell width), so the label reads at arm's length above a piece.
CELL_LABEL_FILL = 0.8
CELL_LABEL_LINE_GAP_FRAC = 0.35  # gap between the two lines / text height
# A thin light halo keeps dark text legible on any texture (busy grass, the
# maze print) without a backing plate hiding the picture; thicker halos fill
# the glyph counters and read as blobs.
CELL_LABEL_HALO_COLOR = (255, 255, 255)
CELL_LABEL_HALO_FRAC = 0.08  # halo width per side / text height


@dataclass(frozen=True, slots=True)
class GridStyle:
    """What differs between the on-screen and the printed grid overlay (all
    sizes are fractions of the cell pitch; see :func:`draw_grid_on_template`)."""

    canvas_bg: int  # gray level of the label margin
    line_color: tuple[int, int, int]
    line_frac: float  # line thickness
    dash_frac: float  # dash (= gap) length; 0 draws solid lines
    cell_labels: bool  # "R<row>"/"C<col>" in every cell


GRID_CANVAS_BG = 245  # light-gray surround behind the app's labels
# The app overlay: white dashed lines over the unfaded template, numbers in the
# margin only (the look the app has always had).
SCREEN_GRID_STYLE = GridStyle(
    canvas_bg=GRID_CANVAS_BG,
    line_color=(255, 255, 255),
    line_frac=0.05,
    dash_frac=0.25,
    cell_labels=False,
)
# The print export: thin solid dark lines on white paper plus a label in every
# cell, over a template faded by PRINT_TEMPLATE_ALPHA.
PRINT_GRID_STYLE = GridStyle(
    canvas_bg=255,
    line_color=(60, 60, 60),
    line_frac=0.022,  # ~0.35 mm at any DPI
    dash_frac=0.0,
    cell_labels=True,
)
# Default template opacity of the print export (``--alpha``), chosen from real
# renders of both templates at 0.35/0.5/0.65/0.8/1.0: at 0.5 the faded picture
# never gets darker than mid-gray, so the black labels and dark lines own the
# whole dark half of the tonal range, while the picture keeps half its contrast
# (grass shading and the maze print stay easy to match by eye). At 0.65+ the
# lines sink into dark grass; at 0.35 the grass texture washes out.
PRINT_TEMPLATE_ALPHA = 0.5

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
# Placement confirmation crops exactly to the matched pattern. With both pair
# halves normalized to the same height, the physical piece and matched region
# therefore display at the same scale instead of shrinking the region inside a
# decorative border.
ZOOM_PAD_FRAC = 0.0
# Neutral backdrop behind a masked piece (matches the grid canvas gray).
PIECE_BG_GRAY = GRID_CANVAS_BG
# Both halves of a placement pair are normalized to this height so the piece
# photo (camera resolution) and the template zoom (template resolution) read at
# comparable scale.
PAIR_TILE_HEIGHT = 360
# Label strip above stacked pair rows ("Piece 3" headers).
LABEL_STRIP_HEIGHT = 28
LABEL_STRIP_BG = 235
LABEL_STRIP_TEXT_HEIGHT_PX = 13  # digit height of the header text
LABEL_STRIP_INSET_PX = 8  # left text inset
# Multipiece overview indices: digit height as a fraction of the piece bbox's
# smaller side, with a floor so small pieces stay numbered legibly.
OVERVIEW_LABEL_HEIGHT_FRAC = 0.37
OVERVIEW_LABEL_MIN_HEIGHT_PX = 31
OVERVIEW_LABEL_PAD_PX = 6  # black plate padding around the index
# The overview is a diagnostic thumbnail: its longer side is capped here.
OVERVIEW_MAX_DIM = 1400


def _cell_pitch(grid: GridRegistration) -> float:
    """The grid overlay's size unit: the smaller on-image cell side (px)."""
    return min(grid.cell_w, grid.cell_h)


def grid_margin(grid: GridRegistration) -> int:
    """The label margin (px) :func:`draw_grid_on_template` adds on every side
    of an image carrying ``grid``."""
    return round(GRID_MARGIN_FRAC * _cell_pitch(grid))


def check_alpha(alpha: float) -> float:
    """Validate a template opacity: ``alpha`` in (0, 1] (NaN rejected)."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    return alpha


def fade_toward_white(image_rgb: np.ndarray, alpha: float) -> np.ndarray:
    """``alpha·image + (1 − alpha)·white`` — the print export's template fade
    (``alpha`` = template opacity in (0, 1]; 1 returns the image unchanged)."""
    check_alpha(alpha)
    return cv2.convertScaleAbs(image_rgb, alpha=alpha, beta=255.0 * (1.0 - alpha))


def _text_mask(text: str, size: int, pad_px: int = 0) -> np.ndarray:
    """``text`` rendered white-on-black at font ``size``, cropped to its
    **ink** box (``getTextSize`` reports the em line box, whose empty ascender
    space would centre digits visibly high), then padded by ``pad_px``."""
    x, y, w, h = cv2.getTextSize((0, 0), text, (0, 0), TEXT_FONT, size, TEXT_WEIGHT)
    pad = size  # generous: glyph overhang beyond the line box
    mask = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    cv2.putText(mask, text, (pad - x, pad - y), 255, TEXT_FONT, size, TEXT_WEIGHT)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:  # whitespace-only text
        mask = np.zeros((1, 1), np.uint8)
    else:
        mask = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return cv2.copyMakeBorder(mask, *(pad_px,) * 4, cv2.BORDER_CONSTANT, value=0)


# Ink height of a digit per unit font size: converts the overlays' digit-height
# budgets (px) to font sizes.
_DIGIT_HEIGHT_PER_SIZE = _text_mask("0", 100).shape[0] / 100


def _font_size(height_px: float) -> int:
    return max(1, round(height_px / _DIGIT_HEIGHT_PER_SIZE))


@dataclass(frozen=True, slots=True)
class TextHalo:
    """An outline painted under text: the ink mask dilated by ``width_px``."""

    width_px: int
    color: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class TextPlate:
    """A solid box painted behind text's ink box, ``pad_px`` wider per side."""

    color: tuple[int, int, int]
    pad_px: int


def text_extent(
    text: str, height_px: float, halo: TextHalo | None = None
) -> tuple[int, int]:
    """``(width, height)`` of the ink box (halo included) :func:`draw_text`
    paints for these arguments."""
    pad = halo.width_px if halo else 0
    h, w = _text_mask(text, _font_size(height_px), pad).shape
    return w, h


def _blend_mask(
    canvas: np.ndarray,
    mask: np.ndarray,
    top_left: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    """Alpha-composite ``color`` onto ``canvas`` in place through ``mask``
    (0-255 coverage) placed at ``top_left``, clipped to the canvas."""
    x0, y0 = top_left
    mh, mw = mask.shape
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x0 + mw, canvas.shape[1]), min(y0 + mh, canvas.shape[0])
    if cx1 <= cx0 or cy1 <= cy0:
        return
    alpha = mask[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0, None] / 255.0
    roi = canvas[cy0:cy1, cx0:cx1]
    roi[:] = (roi * (1.0 - alpha) + np.asarray(color) * alpha + 0.5).astype(np.uint8)


def draw_text(
    canvas: np.ndarray,
    text: str,
    anchor: tuple[float, float],
    height_px: float,
    color: tuple[int, int, int],
    *,
    align: Literal["center", "left"] = "center",
    halo: TextHalo | None = None,
    plate: TextPlate | None = None,
) -> None:
    """Draw ``text`` onto ``canvas`` **in place** — the one text primitive of
    every overlay.

    ``height_px`` is the digit (cap) height. The ink box is vertically centred
    on ``anchor``'s y, and horizontally centred on its x (``"center"``) or
    starts there (``"left"``). A ``plate`` is painted behind the box, then a
    ``halo`` outline under the glyphs, keeping text legible on any
    background."""
    pad = halo.width_px if halo else 0
    glyphs = _text_mask(text, _font_size(height_px), pad)
    mh, mw = glyphs.shape
    left = anchor[0] - mw / 2 if align == "center" else anchor[0] - pad
    x0, y0 = round(left), round(anchor[1] - mh / 2)
    if plate:
        p = plate.pad_px
        cv2.rectangle(
            canvas,
            (x0 - p, y0 - p),
            (x0 + mw - 1 + p, y0 + mh - 1 + p),
            plate.color,
            -1,
        )
    if halo:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * halo.width_px + 1, 2 * halo.width_px + 1)
        )
        _blend_mask(canvas, cv2.dilate(glyphs, kernel), (x0, y0), halo.color)
    _blend_mask(canvas, glyphs, (x0, y0), color)


def _draw_axis_line(
    canvas: np.ndarray,
    start: tuple[int, int],
    stop: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash: int,
) -> None:
    """A horizontal or vertical line from ``start`` to ``stop`` — solid when
    ``dash`` is 0, else ``dash``-px dashes separated by equal gaps."""
    if dash <= 0:
        cv2.line(canvas, start, stop, color, thickness, cv2.LINE_AA)
        return
    (x0, y0), (x1, y1) = start, stop
    dx, dy = int(x1 > x0), int(y1 > y0)
    length = max(x1 - x0, y1 - y0)
    for s in range(0, length, 2 * dash):
        e = min(s + dash, length)
        cv2.line(
            canvas,
            (x0 + dx * s, y0 + dy * s),
            (x0 + dx * e, y0 + dy * e),
            color,
            thickness,
            cv2.LINE_AA,
        )


def _cell_label_height(grid: GridRegistration) -> float:
    """Text height (px) of the per-cell labels: the largest at which the
    two-line ``R<row>``/``C<col>`` block, halo included, fits
    :data:`CELL_LABEL_FILL` of the cell in both directions (glyph widths
    measured on the actual labels — text width is linear in height)."""
    ref_h = 100.0
    widest = max(
        text_extent(text, ref_h)[0]
        for text in [f"R{r}" for r in range(1, grid.rows + 1)]
        + [f"C{c}" for c in range(1, grid.cols + 1)]
    )
    halo = 2.0 * CELL_LABEL_HALO_FRAC
    per_w = grid.cell_w / (widest / ref_h + halo)
    per_h = grid.cell_h / (2.0 + CELL_LABEL_LINE_GAP_FRAC + halo)
    return CELL_LABEL_FILL * min(per_w, per_h)


def draw_grid_on_template(
    image_rgb: np.ndarray,
    grid: GridRegistration,
    *,
    style: GridStyle = SCREEN_GRID_STYLE,
) -> np.ndarray:
    """Draw ``grid``'s cell boundaries over ``image_rgb`` with row/col numbers
    in a margin around it (and, for :data:`PRINT_GRID_STYLE`, an
    ``R<row>``/``C<col>`` label in every cell). RGB in, RGB out.

    ``grid`` is the lattice **in ``image_rgb``'s pixel frame** — the matcher's
    own (``PreparedTemplate.grid``, or :meth:`GridRegistration.scaled` for a
    resized copy) — so lines and numbers sit on exactly the cells the matcher
    reports ``(row, col)`` in: die-cut calibration included, row 1 at the top
    of the displayed (rotated) image. Never a uniform extent/count split: the
    calibrated lattice differs from it by up to ~20% of a cell at the edges.

    Every size is a fraction of the cell pitch, so the overlay looks the same
    at any resolution. The whole input image is translated by
    :func:`grid_margin` onto the label canvas, so content drawn on
    ``image_rgb`` *before* this call (match outlines) stays aligned without
    any coordinate bookkeeping."""
    h, w = image_rgb.shape[:2]
    pitch = _cell_pitch(grid)
    margin = grid_margin(grid)
    canvas = np.full((h + 2 * margin, w + 2 * margin, 3), style.canvas_bg, np.uint8)
    canvas[margin : margin + h, margin : margin + w] = image_rgb

    # Boundaries in canvas px, clamped onto the image: a calibrated lattice can
    # overhang an image edge by a fraction of a pixel.
    xs = (np.clip(np.rint(grid.col_edges_x()), 0, w - 1).astype(int) + margin).tolist()
    ys = (np.clip(np.rint(grid.row_edges_y()), 0, h - 1).astype(int) + margin).tolist()
    color = style.line_color
    thickness = max(1, round(style.line_frac * pitch))
    dash = round(style.dash_frac * pitch)
    for x in xs:
        _draw_axis_line(canvas, (x, ys[0]), (x, ys[-1]), color, thickness, dash)
    for y in ys:
        _draw_axis_line(canvas, (xs[0], y), (xs[-1], y), color, thickness, dash)

    col_xs = (grid.col_center_x(np.arange(1, grid.cols + 1)) + margin).tolist()
    row_ys = (grid.row_center_y(np.arange(1, grid.rows + 1)) + margin).tolist()
    number_h = GRID_MARGIN_LABEL_FRAC * grid.cell_w
    for row, cy in enumerate(row_ys, start=1):
        for cx in (margin / 2, margin + w + margin / 2):
            draw_text(canvas, str(row), (cx, cy), number_h, GRID_LABEL_COLOR)
    for col, cx in enumerate(col_xs, start=1):
        for cy in (margin / 2, margin + h + margin / 2):
            draw_text(canvas, str(col), (cx, cy), number_h, GRID_LABEL_COLOR)

    if style.cell_labels:
        label_h = _cell_label_height(grid)
        offset = 0.5 * label_h * (1.0 + CELL_LABEL_LINE_GAP_FRAC)
        halo = TextHalo(
            max(1, round(CELL_LABEL_HALO_FRAC * label_h)), CELL_LABEL_HALO_COLOR
        )
        for row, cy in enumerate(row_ys, start=1):
            for col, cx in enumerate(col_xs, start=1):
                for text, y in ((f"R{row}", cy - offset), (f"C{col}", cy + offset)):
                    draw_text(
                        canvas,
                        text,
                        (cx, y),
                        label_h,
                        GRID_LABEL_COLOR,
                        halo=halo,
                    )
    return canvas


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
    center = (match.center[0] + shift[0], match.center[1] + shift[1])
    draw_text(
        canvas_rgb,
        label,
        center,
        MATCH_LABEL_HEIGHT_PX,
        color,
        halo=TextHalo(MATCH_LABEL_OUTLINE_PX, (0, 0, 0)),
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
def rotate_photo(
    photo_rgb: np.ndarray,
    photo_mask: np.ndarray,
    angle_deg: float,
    *,
    background: int = PIECE_BG_GRAY,
) -> np.ndarray:
    """A survey photo turned clockwise by ``angle_deg`` onto the map's orientation, on a
    neutral backdrop (the survey half of the placement-confirmation pair). Pixels
    outside ``photo_mask`` (a shaped photo's transparent part) show the backdrop."""
    shown = np.full_like(photo_rgb, background)
    fg = photo_mask > 0
    shown[fg] = photo_rgb[fg]
    matrix, (nw, nh) = rotate_expand_matrix(photo_rgb.shape[:2], angle_deg)
    return cv2.warpAffine(
        shown,
        matrix,
        (nw, nh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(background, background, background),
    )


def build_multipiece_overview(
    grid_bgr: np.ndarray, regions: list[MultipieceRegion]
) -> np.ndarray:
    """Diagnostic overview: detected contours + 1-based indices drawn over a
    copy of the grid photo downscaled to :data:`OVERVIEW_MAX_DIM` (BGR in, RGB
    out)."""
    h, w = grid_bgr.shape[:2]
    scale = min(1.0, OVERVIEW_MAX_DIM / max(h, w))
    preview = bgr_to_rgb(resize(grid_bgr, (int(w * scale), int(h * scale))))

    for idx, region in enumerate(regions):
        color = PIECE_COLORS[idx % len(PIECE_COLORS)]
        shown = region.scaled(scale, scale)
        cv2.drawContours(preview, [shown.contour], -1, color, 2)
        x, y, bw, bh = shown.bbox
        label_h = max(
            OVERVIEW_LABEL_MIN_HEIGHT_PX, OVERVIEW_LABEL_HEIGHT_FRAC * min(bw, bh)
        )
        draw_text(
            preview,
            str(idx + 1),
            (x + bw / 2, y + bh / 2),
            label_h,
            color,
            plate=TextPlate((0, 0, 0), OVERVIEW_LABEL_PAD_PX),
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
) -> np.ndarray | None:
    """Stack RGB (or gray) images vertically, left-aligned, on a solid
    background."""
    prepared = _prepare_rgb_u8(images)
    if not prepared:
        return None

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
            resize(img, (max(1, round(img.shape[1] * height / img.shape[0])), height))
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
    draw_text(
        strip,
        text,
        (LABEL_STRIP_INSET_PX, LABEL_STRIP_HEIGHT / 2),
        LABEL_STRIP_TEXT_HEIGHT_PX,
        (0, 0, 0),
        align="left",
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
    if payload.kind == "survey":
        piece_rotated = rotate_photo(
            payload.piece_rgb, payload.piece_mask, match.angle_deg or 0.0
        )
    else:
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
