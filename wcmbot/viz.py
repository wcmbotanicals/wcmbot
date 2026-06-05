"""Visualization primitives (NumPy/OpenCV only, UI-agnostic).

**Wave-1 (agent C).** The fiddly geometry (grid-overlay label placement,
piece-overlay alpha compositing, multipiece overview) is ported from
``old/wcmbot/viz.py`` — *reuse the math, retype the code* — and adapted to the
typed :class:`~wcmbot.payload.Match` (attribute access ``match.tl``/``match.br``/
``match.rot``) and :class:`~wcmbot.multipiece.MultipieceRegion` (``region.contour``
/``region.bbox``) instead of the legacy dicts.

Presentation values (colours, line/label styling, dash geometry) are module-level
constants here — presentation, *not* ``MatcherConfig``. Image rotation is reused
from ``imaging`` rather than re-spelled.
"""

from __future__ import annotations

import cv2
import numpy as np

from .imaging import bgr_to_rgb, rgb_to_bgr, rotate_expand
from .multipiece import MultipieceRegion
from .payload import Match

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
DEFAULT_OVERLAY_ALPHA = 0.85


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
    displayed orientation."""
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


def overlay_piece_on_template(
    template_bgr: np.ndarray,
    piece_bgr: np.ndarray,
    piece_mask: np.ndarray,
    match: Match,
    *,
    alpha: float = DEFAULT_OVERLAY_ALPHA,
) -> None:
    """Alpha-composite a (rotated, resized) piece onto the template in-place at
    ``match.tl``..``match.br`` using ``match.rot``. Clips to the template bounds."""
    tlx, tly = match.tl
    brx, bry = match.br
    target_w = max(1, brx - tlx)
    target_h = max(1, bry - tly)

    mask255 = (piece_mask > 0).astype(np.uint8) * 255
    rot_piece = rotate_expand(
        piece_bgr, match.rot, interpolation=cv2.INTER_LINEAR, border_value=(0, 0, 0)
    )
    rot_mask = rotate_expand(
        mask255, match.rot, interpolation=cv2.INTER_NEAREST, border_value=0
    )
    piece_rs = cv2.resize(
        rot_piece, (target_w, target_h), interpolation=cv2.INTER_LINEAR
    )
    mask_rs = cv2.resize(
        rot_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST
    )

    tmpl_h, tmpl_w = template_bgr.shape[:2]
    src_x0, src_y0 = max(0, -tlx), max(0, -tly)
    src_x1 = target_w - max(0, brx - tmpl_w)
    src_y1 = target_h - max(0, bry - tmpl_h)
    dst_x0, dst_y0 = max(0, tlx), max(0, tly)
    dst_x1, dst_y1 = min(tmpl_w, brx), min(tmpl_h, bry)

    if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
        return
    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return

    piece_patch = piece_rs[src_y0:src_y1, src_x0:src_x1]
    mask_patch = mask_rs[src_y0:src_y1, src_x0:src_x1]
    template_patch = template_bgr[dst_y0:dst_y1, dst_x0:dst_x1]
    if piece_patch.shape[:2] != template_patch.shape[:2]:
        return

    mask_norm = (mask_patch > 127).astype(np.float32)[:, :, np.newaxis]
    mask_norm = np.clip(mask_norm * float(alpha), 0.0, 1.0)
    blended = template_patch * (1 - mask_norm) + piece_patch * mask_norm
    template_bgr[dst_y0:dst_y1, dst_x0:dst_x1] = blended.astype(np.uint8)


def build_multipiece_overview(
    grid_bgr: np.ndarray,
    regions: list[MultipieceRegion],
    colors_bgr: list[tuple[int, int, int]],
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

    for idx, region in enumerate(regions):
        color = colors_bgr[idx % len(colors_bgr)]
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

    return bgr_to_rgb(preview)


def stack_images_vertical(
    images: list[np.ndarray],
    *,
    gap: int = 8,
    background: int = 255,
    max_width: int = 0,
) -> tuple[np.ndarray | None, list[int]]:
    """Stack RGB (or gray) images vertically, left-aligned, on a solid
    background. Returns ``(stacked, per_image_heights)`` — heights are the final
    (possibly downscaled) row heights, useful for click-to-row mapping."""
    prepared: list[np.ndarray] = []
    for img in images:
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        prepared.append(img)

    if not prepared:
        return None, []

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
    return out, heights
