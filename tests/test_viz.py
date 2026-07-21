"""Unit tests for viz.py (Wave-1 module C + Wave-3 view assembly) — synthetic
shapes, shape/effect checks."""

from __future__ import annotations

import numpy as np

from wcmbot.payload import Match, MatchPayload, MultipieceRegion
from wcmbot.viz import (
    DEFAULT_GRID_MARGIN,
    LABEL_STRIP_HEIGHT,
    PAIR_TILE_HEIGHT,
    build_multipiece_overview,
    draw_grid_on_template,
    draw_match_outline,
    label_image,
    match_region_zoom,
    render_placement_pair,
    render_primary_views,
    rotate_masked_piece,
    stack_images_horizontal,
    stack_images_vertical,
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


def test_draw_grid_expands_by_margin():
    img = np.zeros((100, 120, 3), np.uint8)
    out = draw_grid_on_template(img, 28, 36)
    assert out.shape == (
        100 + 2 * DEFAULT_GRID_MARGIN,
        120 + 2 * DEFAULT_GRID_MARGIN,
        3,
    )
    assert out.dtype == np.uint8


def test_draw_grid_rotation_keeps_canvas_size():
    img = np.zeros((100, 120, 3), np.uint8)
    out0 = draw_grid_on_template(img, 28, 36, rotation=0)
    out90 = draw_grid_on_template(img, 28, 36, rotation=90)
    assert out0.shape == out90.shape  # rotation swaps label counts, not the canvas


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
