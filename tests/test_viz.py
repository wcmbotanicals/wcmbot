"""Unit tests for viz.py (primitives + view assembly) — synthetic shapes,
shape/effect checks."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from wcmbot import viz
from wcmbot.geometry import GridRegistration
from wcmbot.imaging import load_bgr
from wcmbot.payload import Match, MatchPayload, MultipieceRegion
from wcmbot.templates import load_template_registry
from wcmbot.viz import (
    LABEL_STRIP_HEIGHT,
    PAIR_TILE_HEIGHT,
    PRINT_GRID_STYLE,
    SCREEN_GRID_STYLE,
    TextHalo,
    build_multipiece_overview,
    draw_grid_on_template,
    draw_match_outline,
    fade_toward_white,
    grid_margin,
    label_image,
    match_region_zoom,
    render_placement_pair,
    render_primary_views,
    rotate_masked_piece,
    rotate_photo,
    stack_images_horizontal,
    stack_images_vertical,
    text_extent,
    to_display_u8,
)


def _match(**kw) -> Match:
    base = dict(
        score=1.0,
        rot=0,
        scale=1.0,
        tl=(10, 10),
        br=(30, 30),
        center=(20.0, 20.0),
        row=1,
        col=1,
    )
    base.update(kw)
    return Match(**base)


def _payload(n_matches: int = 2) -> MatchPayload:
    rng = np.random.default_rng(0)
    matches = [_match(score=1.0 - 0.1 * i, rot=90 * i) for i in range(n_matches)]
    return MatchPayload(
        template_rgb=np.full((100, 120, 3), 90, np.uint8),
        template_field=rng.normal(size=(100, 120)).astype(np.float32),
        piece_rgb=np.full((24, 20, 3), 200, np.uint8),
        piece_mask=np.ones((24, 20), np.uint8),
        piece_field=rng.normal(size=(24, 20)).astype(np.float32),
        matches=matches,
        tabs_x=1,
        tabs_y=2,
    )


# A calibrated 4x3 lattice (origin offset, pitch != extent/count) inside a
# 900x700 image. The uniform split would put the first interior boundaries at
# x=225 / y=233; the lattice has them at x=260 / y=250 — far enough apart that
# a line on one never inks the other, with cells big enough that the print
# style's per-cell labels stay clear of both.
_LATTICE = GridRegistration(
    cols=4, rows=3, cell_w=200.0, cell_h=200.0, origin_x=60.0, origin_y=50.0
)
_IMG_W, _IMG_H = 900, 700
_BG = 128


def _gray_image() -> np.ndarray:
    return np.full((_IMG_H, _IMG_W, 3), _BG, np.uint8)


def _ink(canvas: np.ndarray) -> np.ndarray:
    """Pixels the overlay visibly changed on the mid-gray image."""
    return np.abs(canvas.astype(np.int16).mean(axis=2) - _BG) > 40


def test_draw_grid_expands_by_pitch_margin():
    m = grid_margin(_LATTICE)
    out = draw_grid_on_template(_gray_image(), _LATTICE)
    assert m > 0
    assert out.shape == (_IMG_H + 2 * m, _IMG_W + 2 * m, 3)
    assert out.dtype == np.uint8
    assert (out[m + 100, m + 100] == _BG).all()  # image translated by the margin


@pytest.mark.parametrize("style", [SCREEN_GRID_STYLE, PRINT_GRID_STYLE])
def test_draw_grid_lines_sit_on_calibrated_lattice_not_uniform_grid(style):
    m = grid_margin(_LATTICE)
    ink = _ink(draw_grid_on_template(_gray_image(), _LATTICE, style=style))
    x_edges = _LATTICE.col_edges_x()
    y_edges = _LATTICE.row_edges_y()
    y_span = slice(m + int(y_edges[0]), m + int(y_edges[-1]))
    x_span = slice(m + int(x_edges[0]), m + int(x_edges[-1]))
    uniform_x, uniform_y = _IMG_W // 4, _IMG_H // 3  # 225, 233

    # col 1|2 boundary: inked along the calibrated x only (dashed screen lines
    # ink ~half the span; line crossings add a little ink anywhere)
    assert ink[y_span, m + int(x_edges[1])].mean() > 0.4
    assert ink[y_span, m + uniform_x].mean() < 0.15
    # row 1|2 boundary: same on the y-axis
    assert ink[m + int(y_edges[1]), x_span].mean() > 0.4
    assert ink[m + uniform_y, x_span].mean() < 0.15


def test_print_labels_name_the_row_and_col_of_the_cell_they_sit_in(monkeypatch):
    # Record the text calls instead of rasterizing: every cell must carry an
    # "R<row>" over a "C<col>" label, centred on the lattice's cell centre, whose
    # whole painted box (halo included) lies inside the cell the lattice's
    # px_to_cell maps it to — the (row, col) the matcher reports.
    calls: list[tuple[str, tuple[float, float], float, TextHalo | None]] = []

    def record(canvas, text, anchor, height_px, color, *, halo=None, **_):
        calls.append((text, anchor, height_px, halo))

    monkeypatch.setattr(viz, "draw_text", record)
    draw_grid_on_template(_gray_image(), _LATTICE, style=PRINT_GRID_STYLE)
    m = grid_margin(_LATTICE)

    labelled: dict[str, set[tuple[int, int]]] = {"R": set(), "C": set()}
    widest, block_top, block_bottom = 0, {}, {}
    for text, (ax, ay), height_px, halo in calls:
        if text[0] not in labelled:
            continue  # the margin numbers
        assert halo is not None and halo.width_px > 0
        w, h = text_extent(text, height_px, halo)
        widest = max(widest, w)
        cell_key = _LATTICE.px_to_cell(ax - m, ay - m)
        block_top[cell_key] = min(block_top.get(cell_key, ay), ay - h / 2)
        block_bottom[cell_key] = max(block_bottom.get(cell_key, ay), ay + h / 2)
        cell = _LATTICE.px_to_cell(ax - m, ay - m)
        for dx, dy in ((-w / 2, -h / 2), (w / 2, h / 2)):  # box corners
            assert _LATTICE.px_to_cell(ax + dx - m, ay + dy - m) == cell
        assert int(text[1:]) == (cell[0] if text[0] == "R" else cell[1])
        cx, cy = _LATTICE.cell_center(*cell)
        assert abs(ax - m - cx) <= 1.0  # horizontally centred
        assert (ay - m < cy) == (text[0] == "R")  # row line on top, col below
        labelled[text[0]].add(cell)
    every_cell = {(r, c) for r in range(1, 4) for c in range(1, 5)}
    assert labelled["R"] == every_cell
    assert labelled["C"] == every_cell
    # ...and as large as the cell allows: along the binding side (the widest
    # label across, or the two-line block down) the labels fill most of it.
    tallest = max(block_bottom[c] - block_top[c] for c in every_cell)
    assert max(widest / _LATTICE.cell_w, tallest / _LATTICE.cell_h) >= 0.7


def test_cell_labels_are_print_only_and_legible():
    m = grid_margin(_LATTICE)
    x, y = _LATTICE.cell_center(2, 3)
    patch = (
        slice(m + int(y) - 40, m + int(y) + 40),
        slice(m + int(x) - 40, m + int(x) + 40),
    )
    printed = draw_grid_on_template(_gray_image(), _LATTICE, style=PRINT_GRID_STYLE)
    assert (printed[patch].max(axis=2) < 40).any()  # dark glyphs...
    assert (printed[patch].min(axis=2) > 230).any()  # ...on a light halo
    screen = draw_grid_on_template(_gray_image(), _LATTICE, style=SCREEN_GRID_STYLE)
    assert (screen[patch] == _BG).all()  # the app overlay keeps cells clear


def test_fade_toward_white_lightens_real_template():
    spec = load_template_registry().get("grass_puzzle")
    template = load_bgr(str(spec.template_path))
    assert np.array_equal(fade_toward_white(template, 1.0), template)
    means = [float(fade_toward_white(template, a).mean()) for a in (1.0, 0.65, 0.35)]
    assert means[0] < means[1] < means[2]
    # nothing in the faded picture is darker than (1 - alpha) * white
    assert fade_toward_white(template, 0.5).min() >= 127


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.01, float("nan")])
def test_fade_toward_white_rejects_out_of_range_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        fade_toward_white(np.zeros((4, 4, 3), np.uint8), alpha)


def test_stack_images_vertical():
    a = np.full((30, 40, 3), 10, np.uint8)
    b = np.full((20, 60, 3), 20, np.uint8)
    out = stack_images_vertical([a, b], gap=8)
    assert out is not None
    assert out.shape[0] == 30 + 20 + 8
    assert out.shape[1] == 60  # widest input wins


def test_stack_images_vertical_empty():
    assert stack_images_vertical([]) is None


def test_stack_images_horizontal_normalizes_height():
    a = np.full((100, 50, 3), 10, np.uint8)
    b = np.full((25, 40, 3), 20, np.uint8)
    out = stack_images_horizontal([a, b], gap=10, height=50)
    assert out is not None
    assert out.shape[0] == 50
    # widths scale with each input's aspect ratio: 50*(50/100)=25, 40*(50/25)=80
    assert out.shape[1] == 25 + 80 + 10


def test_draw_match_outline_bbox_fallback_and_label():
    canvas = np.zeros((100, 100, 3), np.uint8)
    draw_match_outline(canvas, _match(), label="3")
    assert canvas[10, 20].sum() > 0  # top edge of the bbox rectangle drawn
    assert canvas[5, 5].sum() == 0  # outside untouched


def test_draw_match_outline_uses_contours_when_present():
    canvas = np.zeros((100, 100, 3), np.uint8)
    cnt = np.array([[40, 40], [40, 60], [60, 60], [60, 40]])
    draw_match_outline(canvas, _match(contours=[cnt]))
    assert canvas[40, 50].sum() > 0  # contour edge drawn
    assert canvas[10, 20].sum() == 0  # bbox fallback NOT drawn


def test_match_region_zoom_crops_with_pad_and_draws():
    template = np.zeros((100, 120, 3), np.uint8)
    zoom = match_region_zoom(template, _match(), pad_frac=0.5)
    # bbox 20x20 + 10px pad each side, clipped at 0: x 0..40, y 0..40
    assert zoom.shape == (40, 40, 3)
    assert zoom.sum() > 0  # outline drawn inside the crop
    assert template.sum() == 0  # source untouched


def test_match_region_zoom_default_has_no_display_border():
    template = np.zeros((100, 120, 3), np.uint8)
    zoom = match_region_zoom(template, _match())
    assert zoom.shape == (20, 20, 3)


def test_rotate_masked_piece_fills_background_and_rotates():
    piece = np.full((20, 10, 3), 200, np.uint8)
    mask = np.zeros((20, 10), np.uint8)
    mask[5:15, 2:8] = 1
    out = rotate_masked_piece(piece, mask, 90, background=245)
    assert out.shape[:2] == (10, 20)  # 90° swaps H/W
    assert (out == 245).all(axis=2).any()  # background filled
    assert (out == 200).all(axis=2).any()  # masked content kept


def test_to_display_u8_flat_and_range():
    assert to_display_u8(np.ones((4, 4))).max() == 0  # flat -> zeros, no div-by-0
    out = to_display_u8(np.array([[-1.0, 0.0], [0.0, 3.0]]))
    assert out.min() == 0 and out.max() == 255


def test_label_image_prepends_strip():
    img = np.zeros((50, 80, 3), np.uint8)
    out = label_image(img, "Piece 1")
    assert out.shape == (50 + LABEL_STRIP_HEIGHT, 80, 3)


def test_render_placement_pair_height():
    pair = render_placement_pair(_payload(), 0)
    assert pair.shape[0] == PAIR_TILE_HEIGHT


def test_rotate_photo_turns_clockwise_onto_a_grown_canvas():
    photo = np.zeros((20, 40, 3), np.uint8)
    photo[:, :20] = 255  # left half white
    full = np.full(photo.shape[:2], 255, np.uint8)
    quarter = rotate_photo(photo, full, 90.0)
    # rotate_expand_matrix may round the canvas up by a pixel.
    assert quarter.shape[0] == 40 and quarter.shape[1] in (20, 21)
    assert quarter[:18].mean() > 200 > 50 > quarter[22:].mean()  # left -> top
    tilted = rotate_photo(photo, full, 30.0)
    assert tilted.shape[0] > 20 and tilted.shape[1] > 40  # nothing clipped


def test_rotate_photo_shows_the_backdrop_outside_a_shaped_photo():
    photo = np.full((20, 40, 3), 10, np.uint8)
    mask = np.full(photo.shape[:2], 255, np.uint8)
    mask[:, 30:] = 0  # the right quarter is transparent
    shown = rotate_photo(photo, mask, 0.0, background=200)
    assert (shown[:, :28] == 10).all()
    assert (shown[:, 32:] == 200).all()


def test_render_placement_pair_survey_accepts_any_angle():
    quad = np.array([[40, 30], [80, 50], [70, 70], [30, 50]], np.int32)
    match = _match(rot=0, angle_deg=27.0, contours=[quad], tl=(30, 30), br=(80, 70))
    payload = replace(_payload(), kind="survey", gsd_m_per_px=0.1, matches=[match])
    assert render_placement_pair(payload, 0).shape[0] == PAIR_TILE_HEIGHT
    # The jigsaw path only knows quarter turns, so survey payloads must not use it.
    with pytest.raises(ValueError):
        rotate_masked_piece(payload.piece_rgb, payload.piece_mask, 27)


def test_render_primary_views_keys_and_effects():
    payload = _payload()
    views = render_primary_views(payload, 0)
    assert set(views) == {
        "template",
        "region_zoom",
        "piece_rotated",
        "pair",
        "piece",
        "piece_mask",
        "piece_field",
        "template_field",
    }
    # outline drawn on a COPY of the template
    assert not np.array_equal(views["template"], payload.template_rgb)
    assert views["template"].shape == payload.template_rgb.shape
    assert views["piece_mask"].max() == 255
    assert views["piece_field"].dtype == np.uint8
    # match_index clamps rather than raising
    clamped = render_primary_views(payload, 99)
    assert np.array_equal(
        clamped["template"], render_primary_views(payload, 1)["template"]
    )


def test_build_multipiece_overview_caps_dim_and_returns_rgb():
    grid = np.zeros((200, 200, 3), np.uint8)
    cnt = np.array([[[20, 20]], [[20, 80]], [[80, 80]], [[80, 20]]], dtype=np.int32)
    region = MultipieceRegion(bbox=(20, 20, 60, 60), contour=cnt, area=3600.0)
    out = build_multipiece_overview(grid, [region])
    assert out.shape[2] == 3
    assert out.dtype == np.uint8
    assert max(out.shape[:2]) <= 1400
