"""Unit tests for segmentation.py (Wave-1 module A) on synthetic fixtures."""

from __future__ import annotations

import importlib.util

import cv2
import numpy as np
import pytest

from wcmbot.config import build_matcher_config
from wcmbot.segmentation import (
    ClassicalSegmenter,
    RembgSegmenter,
    fill_holes,
    foreground_mask,
    get_segmenter,
    keep_largest_component,
    mask_boundary,
)


def _disk_image(size: int = 200, radius: int = 60, bg: int = 255, fg: int = 20):
    img = np.full((size, size, 3), bg, np.uint8)
    cv2.circle(img, (size // 2, size // 2), radius, (fg, fg, fg), -1)
    return img


def test_classical_segmenter_disk_area_and_polarity():
    cfg = build_matcher_config({"seg_mode": "bg_distance"})
    mask = ClassicalSegmenter().mask(_disk_image(), cfg)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 1}
    expected = np.pi * 60**2
    assert abs(int(mask.sum()) - expected) / expected < 0.2
    assert mask[0, 0] == 0  # background border is 0
    assert mask[100, 100] == 1  # disk centre is foreground


def test_segmenter_keeps_largest_component():
    img = _disk_image()
    cv2.circle(img, (15, 15), 5, (20, 20, 20), -1)  # tiny speck in the corner
    cfg = build_matcher_config({"seg_mode": "bg_distance"})
    mask = ClassicalSegmenter().mask(img, cfg)
    assert mask[15, 15] == 0  # speck dropped
    assert mask[100, 100] == 1  # main disk retained


def test_fill_holes_fills_interior_not_background():
    m = np.zeros((50, 50), np.uint8)
    m[10:40, 10:40] = 1
    m[20:30, 20:30] = 0  # interior hole
    filled = fill_holes(m)
    assert filled[25, 25] == 1
    assert filled[5, 5] == 0


def test_fill_holes_piece_touching_corner():
    # piece touches the (0,0) corner: flooding only from (0,0) would have filled
    # the whole frame; the 1px-border pad keeps the flood seed on background.
    m = np.zeros((50, 50), np.uint8)
    m[0:30, 0:30] = 1  # touches the (0,0) corner
    m[10:20, 10:20] = 0  # interior hole
    filled = fill_holes(m)
    assert filled[15, 15] == 1  # interior hole filled
    assert filled[40, 40] == 0  # far background NOT flooded into foreground


def test_keep_largest_component():
    m = np.zeros((50, 50), np.uint8)
    m[5:10, 5:10] = 1  # small blob
    m[20:45, 20:45] = 1  # large blob
    out = keep_largest_component(m)
    assert out[30, 30] == 1
    assert out[7, 7] == 0


def test_mask_boundary_is_thin_ring():
    m = np.zeros((40, 40), np.uint8)
    m[10:30, 10:30] = 1
    b = mask_boundary(m)
    assert set(np.unique(b)) <= {0, 1}
    assert b[10, 10] == 1  # square corner sits on the boundary
    assert b[20, 20] == 0  # deep interior is not boundary
    assert int(b.sum()) < int(m.sum())  # boundary is thinner than the fill


def test_hsv_mode_selects_green_blob():
    img = np.full((100, 100, 3), 255, np.uint8)
    img[30:70, 30:70] = (40, 180, 40)  # green square (BGR)
    cfg = build_matcher_config(
        {"seg_mode": "hsv", "seg_hsv_ranges": [[[35, 30, 30], [90, 255, 255]]]}
    )
    mask = foreground_mask(img, cfg)
    assert mask[50, 50] == 1
    assert mask[5, 5] == 0


def test_hsv_mode_without_ranges_raises():
    # A config error, never a silent degrade to Otsu (no-fallbacks directive).
    cfg = build_matcher_config({"seg_mode": "hsv"})
    with pytest.raises(ValueError, match="hsv_ranges"):
        foreground_mask(np.zeros((10, 10, 3), np.uint8), cfg)


def test_get_segmenter_selection():
    assert isinstance(
        get_segmenter(build_matcher_config({"seg_mode": "bg_distance"})),
        ClassicalSegmenter,
    )
    assert isinstance(
        get_segmenter(build_matcher_config({"seg_mode": "hsv"})), ClassicalSegmenter
    )
    assert isinstance(
        get_segmenter(build_matcher_config({"seg_mode": "rembg"})), RembgSegmenter
    )


@pytest.mark.skipif(
    importlib.util.find_spec("rembg") is not None,
    reason="rembg installed; cannot exercise the absent-dependency path",
)
def test_rembg_absent_raises_clear_error():
    cfg = build_matcher_config({"seg_mode": "rembg"})
    with pytest.raises(RuntimeError, match="rembg"):
        RembgSegmenter().mask(np.zeros((10, 10, 3), np.uint8), cfg)
