"""Unit tests for multipiece.py (Wave-1 module D) — synthetic multi-blob frames.

``iter_multipiece_payloads`` is exercised in the gate (Wave 2, once the pipeline
is wired); here we test the separation/ordering it depends on in isolation.
"""

from __future__ import annotations

import importlib.util

import cv2
import numpy as np
import pytest

from wcmbot.config import build_matcher_config
from wcmbot.multipiece import (
    _padded_region_crop,
    find_multipiece_regions,
)

CFG = build_matcher_config({"seg_mode": "bg_distance"})


def _three_blobs(size: int = 400):
    img = np.full((size, size, 3), 255, np.uint8)
    centers = [(80, 80), (320, 80), (200, 320)]  # two top, one bottom
    for cx, cy in centers:
        cv2.rectangle(img, (cx - 40, cy - 40), (cx + 40, cy + 40), (20, 20, 20), -1)
    return img, centers


def test_find_regions_three_separated_blobs():
    img, _ = _three_blobs()
    regions = find_multipiece_regions(img, CFG)
    assert len(regions) == 3


def test_ordering_top_to_bottom_then_left_to_right():
    img, _ = _three_blobs()
    regions = find_multipiece_regions(img, CFG)
    centers = [
        (r.bbox[0] + r.bbox[2] // 2, r.bbox[1] + r.bbox[3] // 2) for r in regions
    ]
    assert centers[0][0] < centers[1][0]  # top row ordered left-to-right
    assert centers[2][1] > centers[0][1]  # bottom blob comes last


def test_min_area_filters_speck():
    img = np.full((400, 400, 3), 255, np.uint8)
    cv2.rectangle(img, (100, 100), (180, 180), (20, 20, 20), -1)  # a real piece
    cv2.rectangle(img, (300, 300), (305, 305), (20, 20, 20), -1)  # a speck
    regions = find_multipiece_regions(img, CFG)
    assert len(regions) == 1


def test_speck_floor_is_relative_to_the_pieces_not_the_frame():
    # 100 pieces of 60x60 px, each 0.09% of a 4 MP frame (the old frame-fraction
    # floor, 0.2%, dropped every one), plus a 25x25 crumb — above the absolute
    # noise floor but a sixth of a piece's area.
    img = np.full((2000, 2000, 3), 255, np.uint8)
    for i in range(10):
        for j in range(10):
            x, y = 150 + 170 * j, 150 + 170 * i
            cv2.rectangle(img, (x, y), (x + 59, y + 59), (20, 20, 20), -1)
    cv2.rectangle(img, (1950, 60), (1974, 84), (20, 20, 20), -1)
    cfg = build_matcher_config({"max_input_px": None})
    regions = find_multipiece_regions(img, cfg)
    assert len(regions) == 100
    assert all(r.bbox[2] >= 55 for r in regions)  # the crumb is gone


def test_capped_detection_reports_regions_in_full_res_frame():
    img, _ = _three_blobs()
    full = find_multipiece_regions(img, build_matcher_config({"max_input_px": None}))
    capped = find_multipiece_regions(
        img, build_matcher_config({"max_input_px": 40_000})
    )
    assert len(capped) == len(full) == 3
    for a, b in zip(full, capped, strict=True):
        # detected at 0.5x, mapped back: within a working-res pixel or two
        assert all(abs(p - q) <= 3 for p, q in zip(a.bbox, b.bbox, strict=True))


def test_padded_region_crop_clips_at_border():
    img = np.zeros((100, 100, 3), np.uint8)
    crop = _padded_region_crop(img, (0, 0, 10, 10))  # bbox hugging the corner
    assert 10 <= crop.shape[0] <= 100
    assert 10 <= crop.shape[1] <= 100


@pytest.mark.skipif(
    importlib.util.find_spec("rembg") is not None,
    reason="rembg installed; cannot exercise the absent-dependency path",
)
def test_multipiece_honors_selected_rembg_mode():
    cfg = build_matcher_config({"seg_mode": "rembg"})
    with pytest.raises(RuntimeError, match="rembg"):
        find_multipiece_regions(np.zeros((100, 100, 3), np.uint8), cfg)
