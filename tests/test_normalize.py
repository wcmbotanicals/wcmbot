"""Unit tests for normalize.py (Wave-1 module E) on synthetic masks.

Both Method Z (turning-angle) and Method R (Harris+rect) are exercised against
masks with *known* per-side tab/hole/flat layouts. Tab counting is tab-only:
``tabs_x`` = TAB sides among {left,right}, ``tabs_y`` = TAB among {top,bottom}.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from wcmbot.config import build_matcher_config
from wcmbot.normalize import (
    HOLE,
    TAB,
    HarrisRectNormalizer,
    TurningAngleNormalizer,
    get_normalizer,
)

CFG = build_matcher_config()
NORMALIZERS = [TurningAngleNormalizer(), HarrisRectNormalizer()]
NORM_IDS = ["methodZ", "methodR"]

# side order used by the generator and by PieceNorm.side_profiles
SIDES = ("top", "right", "bottom", "left")


def _make_piece(
    layout: dict[str, str],
    *,
    canvas: int = 260,
    side: int = 130,
    angle: float = 0.0,
) -> np.ndarray:
    """Synthetic piece mask: a sharp-cornered core square with a semicircular
    tab/hole/flat on each named side. ``layout`` maps side -> 'tab'|'hole'|'flat'.
    """
    img = np.zeros((canvas, canvas), np.uint8)
    c0 = (canvas - side) // 2
    c1 = c0 + side
    cv2.rectangle(img, (c0, c0), (c1, c1), 1, -1)
    r = int(side * 0.18)
    mids = {
        "top": (canvas // 2, c0),
        "right": (c1, canvas // 2),
        "bottom": (canvas // 2, c1),
        "left": (c0, canvas // 2),
    }
    for name, kind in layout.items():
        cx, cy = mids[name]
        if kind == "tab":
            cv2.circle(img, (cx, cy), r, 1, -1)  # protrude outward
        elif kind == "hole":
            cv2.circle(img, (cx, cy), r, 0, -1)  # cut inward
    if angle:
        m = cv2.getRotationMatrix2D((canvas / 2, canvas / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (canvas, canvas), flags=cv2.INTER_NEAREST)
    return img


# (layout, expected (tabs_x, tabs_y))
TAB_CASES = [
    ({"top": "flat", "right": "flat", "bottom": "flat", "left": "flat"}, (0, 0)),
    ({"top": "tab", "right": "tab", "bottom": "tab", "left": "tab"}, (2, 2)),
    ({"top": "tab", "right": "hole", "bottom": "tab", "left": "hole"}, (0, 2)),
    ({"top": "hole", "right": "tab", "bottom": "hole", "left": "tab"}, (2, 0)),
    ({"top": "tab", "right": "hole", "bottom": "hole", "left": "tab"}, (1, 1)),
]


@pytest.mark.parametrize("norm", NORMALIZERS, ids=NORM_IDS)
@pytest.mark.parametrize(
    "layout,expected", TAB_CASES, ids=[str(e) for _, e in TAB_CASES]
)
def test_tab_counts(norm, layout, expected):
    mask = _make_piece(layout)
    out = norm.normalize(np.zeros((*mask.shape, 3), np.uint8), mask, CFG)
    assert (out.tabs_x, out.tabs_y) == expected


@pytest.mark.parametrize("norm", NORMALIZERS, ids=NORM_IDS)
def test_side_profiles_match_layout(norm):
    layout = {"top": "tab", "right": "hole", "bottom": "flat", "left": "tab"}
    mask = _make_piece(layout)
    out = norm.normalize(np.zeros((*mask.shape, 3), np.uint8), mask, CFG)
    assert out.side_profiles[0] == TAB  # top
    assert out.side_profiles[1] == HOLE  # right
    assert out.side_profiles[3] == TAB  # left


@pytest.mark.parametrize("norm", NORMALIZERS, ids=NORM_IDS)
def test_core_side_and_corners(norm):
    mask = _make_piece({s: "tab" for s in SIDES})
    out = norm.normalize(np.zeros((*mask.shape, 3), np.uint8), mask, CFG)
    assert out.core_corners.shape == (4, 2)
    assert abs(out.core_side_px - 130) / 130 < 0.12  # ~ the core square side
    assert out.confidence > 0.8  # a near-perfect rectangle


@pytest.mark.parametrize("norm", NORMALIZERS, ids=NORM_IDS)
def test_deskew_recovers_tilt_signed(norm):
    # _make_piece applies cv2 rotation +12 (CCW); the convention is deskew ≈ -tilt,
    # so the piece levels via rotate_expand(piece, -deskew). Pin the SIGN, not just
    # the magnitude, so Wave 2 inherits an unambiguous convention.
    mask = _make_piece({s: "tab" for s in SIDES}, angle=12.0)
    out = norm.normalize(np.zeros((*mask.shape, 3), np.uint8), mask, CFG)
    assert out.deskew_deg < 0
    assert abs(abs(out.deskew_deg) - 12.0) < 5.0


@pytest.mark.parametrize("norm", NORMALIZERS, ids=NORM_IDS)
def test_cardinal_rotation_swaps_axes(norm):
    # tabs on top+bottom -> (tabs_x, tabs_y) = (0, 2); rotate the piece 90° and the
    # tabs land on left+right -> (2, 0). Pins rotation-consistent axis assignment.
    layout = {"top": "tab", "right": "flat", "bottom": "tab", "left": "flat"}
    upright = norm.normalize(
        np.zeros((260, 260, 3), np.uint8), _make_piece(layout), CFG
    )
    assert (upright.tabs_x, upright.tabs_y) == (0, 2)
    rotated_mask = _make_piece(layout, angle=90.0)
    rotated = norm.normalize(np.zeros((260, 260, 3), np.uint8), rotated_mask, CFG)
    assert (rotated.tabs_x, rotated.tabs_y) == (2, 0)


@pytest.mark.parametrize("norm", NORMALIZERS, ids=NORM_IDS)
def test_empty_mask_raises(norm):
    empty = np.zeros((60, 60), np.uint8)
    with pytest.raises(ValueError):
        norm.normalize(np.zeros((60, 60, 3), np.uint8), empty, CFG)


def test_get_normalizer_resolves_bakeoff_axis():
    assert isinstance(
        get_normalizer(build_matcher_config({"normalizer": "turning_angle"})),
        TurningAngleNormalizer,
    )
    assert isinstance(
        get_normalizer(build_matcher_config({"normalizer": "harris_rect"})),
        HarrisRectNormalizer,
    )
