"""Unit tests for viz.py (Wave-1 module C) — synthetic shapes, shape/effect checks."""

from __future__ import annotations

import numpy as np

from wcmbot.multipiece import MultipieceRegion
from wcmbot.payload import Match
from wcmbot.viz import (
    DEFAULT_GRID_MARGIN,
    build_multipiece_overview,
    draw_grid_on_template,
    overlay_piece_on_template,
    stack_images_vertical,
)


def _match(**kw) -> Match:
    base = dict(
        score=1.0,
        score_raw=1.0,
        grid_score=1.0,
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
    out, heights = stack_images_vertical([a, b], gap=8)
    assert heights == [30, 20]
    assert out is not None
    assert out.shape[0] == 30 + 20 + 8
    assert out.shape[1] == 60  # widest input wins


def test_stack_images_vertical_empty():
    out, heights = stack_images_vertical([])
    assert out is None and heights == []


def test_overlay_piece_paints_inside_bbox_only():
    template = np.zeros((100, 100, 3), np.uint8)
    piece = np.full((20, 20, 3), 255, np.uint8)
    mask = np.ones((20, 20), np.uint8)
    overlay_piece_on_template(template, piece, mask, _match(), alpha=1.0)
    assert template[20, 20].sum() > 0  # painted within tl..br
    assert template[5, 5].sum() == 0  # outside the bbox untouched


def test_overlay_piece_clips_at_edges():
    # exercise the src/dst clipping branch: bbox runs off the top-left and the
    # bottom-right corners of the template — must paint the visible part, not crash.
    template = np.zeros((40, 40, 3), np.uint8)
    piece = np.full((30, 30, 3), 255, np.uint8)
    mask = np.ones((30, 30), np.uint8)
    overlay_piece_on_template(
        template, piece, mask, _match(tl=(-10, -10), br=(20, 20)), alpha=1.0
    )
    assert template[5, 5].sum() > 0  # visible (clipped) part painted
    overlay_piece_on_template(
        template, piece, mask, _match(tl=(25, 25), br=(55, 55)), alpha=1.0
    )
    assert template[35, 35].sum() > 0  # painted up to the bottom-right edge


def test_build_multipiece_overview_caps_dim_and_returns_rgb():
    grid = np.zeros((200, 200, 3), np.uint8)
    cnt = np.array([[[20, 20]], [[20, 80]], [[80, 80]], [[80, 20]]], dtype=np.int32)
    region = MultipieceRegion(bbox=(20, 20, 60, 60), contour=cnt, area=3600.0)
    out = build_multipiece_overview(grid, [region], [(0, 0, 255)])
    assert out.shape[2] == 3
    assert out.dtype == np.uint8
    assert max(out.shape[:2]) <= 1400
