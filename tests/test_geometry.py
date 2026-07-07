"""Unit tests for geometry.py (Wave-1 module B) — pure grid math, synthetic."""

from __future__ import annotations

import pytest

from wcmbot.config import build_matcher_config
from wcmbot.geometry import core_side_to_scale, register_grid


def _reg(h: int = 280, w: int = 360, cols: int = 36, rows: int = 28):
    cfg = build_matcher_config({"cols": cols, "rows": rows})
    return register_grid((h, w), cfg)


def test_register_grid_cell_size_and_origin():
    reg = _reg(280, 360)
    assert (reg.cols, reg.rows) == (36, 28)
    assert reg.cell_w == pytest.approx(10.0)
    assert reg.cell_h == pytest.approx(10.0)
    assert (reg.origin_x, reg.origin_y) == (0.0, 0.0)


def test_register_grid_nonuniform_aspect():
    reg = _reg(280, 720)  # wider template -> wider cells, same height
    assert reg.cell_w == pytest.approx(20.0)
    assert reg.cell_h == pytest.approx(10.0)


def test_register_grid_applies_calibration():
    # Wave 2.6: offset shifts the origin, pitch scales the (naive) cell size.
    cfg = build_matcher_config(
        {
            "cols": 36,
            "rows": 28,
            "grid_cal_offset_x": 3.0,
            "grid_cal_offset_y": -2.0,
            "grid_cal_pitch_x": 0.9,
            "grid_cal_pitch_y": 1.1,
        }
    )
    reg = register_grid((280, 360), cfg)  # naive cell 10x10
    assert (reg.origin_x, reg.origin_y) == (3.0, -2.0)
    assert reg.cell_w == pytest.approx(9.0)
    assert reg.cell_h == pytest.approx(11.0)
    # a calibrated cell centre threads offset + pitch through cell_center().
    assert reg.cell_center(1, 1) == pytest.approx((3.0 + 0.5 * 9.0, -2.0 + 0.5 * 11.0))


def test_cell_center_corners():
    reg = _reg(280, 360)
    assert reg.cell_center(1, 1) == pytest.approx((5.0, 5.0))
    assert reg.cell_center(28, 36) == pytest.approx((355.0, 275.0))


def test_cell_centers_shape_and_row_major_order():
    reg = _reg(280, 360)
    centers = reg.cell_centers()
    assert centers.shape == (28 * 36, 2)
    assert tuple(centers[0]) == pytest.approx(reg.cell_center(1, 1))
    assert tuple(centers[35]) == pytest.approx(reg.cell_center(1, 36))
    assert tuple(centers[36]) == pytest.approx(reg.cell_center(2, 1))


def test_px_to_cell_roundtrips_centers():
    reg = _reg(280, 360)
    for r, c in [(1, 1), (14, 18), (28, 36)]:
        x, y = reg.cell_center(r, c)
        assert reg.px_to_cell(x, y) == (r, c)


def test_px_to_cell_clamps_out_of_range():
    reg = _reg(280, 360)
    assert reg.px_to_cell(-100, -100) == (1, 1)
    assert reg.px_to_cell(10_000, 10_000) == (28, 36)


def test_core_side_to_scale_uses_mean_cell():
    reg = _reg(280, 360)  # mean cell side = 10
    assert core_side_to_scale(20.0, reg) == pytest.approx(0.5)
    assert core_side_to_scale(5.0, reg) == pytest.approx(2.0)


def test_core_side_to_scale_rejects_nonpositive():
    with pytest.raises(ValueError):
        core_side_to_scale(0.0, _reg())


def test_register_grid_rejects_bad_shape():
    with pytest.raises(ValueError):
        register_grid((0, 100), build_matcher_config())
