"""Unit tests for multipiece.py (Wave-1 module D) — synthetic multi-blob frames.

``iter_multipiece_payloads`` is exercised in the gate (Wave 2, once the pipeline
is wired); here we test the separation/ordering it depends on in isolation.
"""

from __future__ import annotations

import cv2
import numpy as np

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
    regions, mask = find_multipiece_regions(img, CFG)
    assert len(regions) == 3
    assert set(np.unique(mask)) <= {0, 1}


def test_ordering_top_to_bottom_then_left_to_right():
    img, _ = _three_blobs()
    regions, _ = find_multipiece_regions(img, CFG)
    centers = [
        (r.bbox[0] + r.bbox[2] // 2, r.bbox[1] + r.bbox[3] // 2) for r in regions
    ]
    assert centers[0][0] < centers[1][0]  # top row ordered left-to-right
    assert centers[2][1] > centers[0][1]  # bottom blob comes last


def test_min_area_filters_speck():
    img = np.full((400, 400, 3), 255, np.uint8)
    cv2.rectangle(img, (100, 100), (180, 180), (20, 20, 20), -1)  # a real piece
    cv2.rectangle(img, (300, 300), (305, 305), (20, 20, 20), -1)  # a speck
    regions, _ = find_multipiece_regions(img, CFG)
    assert len(regions) == 1


def test_padded_region_crop_clips_at_border():
    img = np.zeros((100, 100, 3), np.uint8)
    crop = _padded_region_crop(img, (0, 0, 10, 10))  # bbox hugging the corner
    assert 10 <= crop.shape[0] <= 100
    assert 10 <= crop.shape[1] <= 100
