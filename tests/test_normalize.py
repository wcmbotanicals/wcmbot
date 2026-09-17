"""Unit tests for normalize.py on synthetic masks.

The committed front-end (turning-angle cornering) is exercised against masks
with *known* per-side tab/hole/flat layouts. Tab counting is tab-only:
``tabs_x`` = TAB sides among {left,right}, ``tabs_y`` = TAB among {top,bottom}.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from wcmbot.normalize import HOLE, TAB, normalize_piece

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


@pytest.mark.parametrize(
    "layout,expected", TAB_CASES, ids=[str(e) for _, e in TAB_CASES]
)
def test_tab_counts(layout, expected):
    out = normalize_piece(_make_piece(layout))
    assert (out.tabs_x, out.tabs_y) == expected


def test_side_profiles_match_layout():
    layout = {"top": "tab", "right": "hole", "bottom": "flat", "left": "tab"}
    out = normalize_piece(_make_piece(layout))
    assert out.side_profiles[0] == TAB  # top
    assert out.side_profiles[1] == HOLE  # right
    assert out.side_profiles[3] == TAB  # left


def test_core_side_and_corners():
    out = normalize_piece(_make_piece({s: "tab" for s in SIDES}))
    assert out.core_corners.shape == (4, 2)
    assert abs(out.core_side_px - 130) / 130 < 0.12  # ~ the core square side
    assert out.confidence > 0.8  # a near-perfect rectangle


def test_deskew_recovers_tilt_signed():
    # _make_piece applies cv2 rotation +12 (CCW); the convention is deskew ≈ -tilt,
    # so the piece levels via warpAffine with rotate_expand_matrix(shape, -deskew).
    # Pin the SIGN, not just
    # the magnitude, so downstream inherits an unambiguous convention.
    out = normalize_piece(_make_piece({s: "tab" for s in SIDES}, angle=12.0))
    assert out.deskew_deg < 0
    assert abs(abs(out.deskew_deg) - 12.0) < 5.0


def test_cardinal_rotation_swaps_axes():
    # tabs on top+bottom -> (tabs_x, tabs_y) = (0, 2); rotate the piece 90° and the
    # tabs land on left+right -> (2, 0). Pins rotation-consistent axis assignment.
    layout = {"top": "tab", "right": "flat", "bottom": "tab", "left": "flat"}
    upright = normalize_piece(_make_piece(layout))
    assert (upright.tabs_x, upright.tabs_y) == (0, 2)
    rotated = normalize_piece(_make_piece(layout, angle=90.0))
    assert (rotated.tabs_x, rotated.tabs_y) == (2, 0)


def test_empty_mask_raises():
    with pytest.raises(ValueError):
        normalize_piece(np.zeros((60, 60), np.uint8))
