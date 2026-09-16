"""Unit tests for geometry.py (Wave-1 module B) — pure grid math, synthetic."""

from __future__ import annotations

import numpy as np
import pytest

from wcmbot.config import GridCalibration, build_matcher_config
from wcmbot.geometry import (
    TEMPLATE_ROTATIONS,
    core_side_to_scale,
    register_grid,
    rotate_calibration,
)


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


# --- calibration rotation (registry values are fit in the 0° frame) --------- #
def test_rotate_calibration_identity_is_rotation_invariant():
    for rotation in (0, 90, 180, 270):
        assert rotate_calibration(GridCalibration(), rotation, (280, 360)) == (
            GridCalibration()
        )


def test_rotate_calibration_180_sample_puzzle_values():
    # The shipped sample_puzzle calibration on its actual cropped extent: at
    # 180° (its registry default_rotation) the grid-box far corner becomes the
    # new origin — offset' = extent·(1 − pitch) − offset per axis.
    cal = GridCalibration(offset_x=9.25, offset_y=4.74, pitch_x=0.9917, pitch_y=0.995)
    out = rotate_calibration(cal, 180, (1260, 1620))
    assert out.offset_x == pytest.approx(1620 * (1 - 0.9917) - 9.25)  # ~4.20
    assert out.offset_y == pytest.approx(1260 * (1 - 0.995) - 4.74)  # ~1.56
    assert (out.pitch_x, out.pitch_y) == (cal.pitch_x, cal.pitch_y)


def test_rotate_calibration_180_cell_centre_invariance():
    # The physical invariant: cell (r, c)'s centre in the 0° frame, mapped
    # through the 180° point map (x, y) -> (W - x, H - y), must equal cell
    # (rows+1-r, cols+1-c)'s centre in the 180°-registered grid.
    h, w = 280, 360
    overrides = {
        "cols": 36,
        "rows": 28,
        "grid_cal_offset_x": 3.0,
        "grid_cal_offset_y": -2.0,
        "grid_cal_pitch_x": 0.97,
        "grid_cal_pitch_y": 1.02,
    }
    cfg = build_matcher_config(overrides)
    reg0 = register_grid((h, w), cfg)
    cal180 = rotate_calibration(cfg.calibration, 180, (h, w))
    reg180 = register_grid((h, w), cfg, calibration=cal180)  # 180 keeps (H, W)
    for r, c in [(1, 1), (14, 18), (28, 36), (5, 30)]:
        x0, y0 = reg0.cell_center(r, c)
        x1, y1 = reg180.cell_center(reg0.rows + 1 - r, reg0.cols + 1 - c)
        assert (w - x0, h - y0) == pytest.approx((x1, y1))


def test_rotate_calibration_90_270_with_calibration_raises():
    # register_grid keeps cols on the x-axis at every rotation (no grid
    # transposition), so a fitted calibration cannot be mapped to 90/270 —
    # loud error, not a silently wrong grid.
    cal = GridCalibration(offset_x=1.0)
    for rotation in (90, 270):
        with pytest.raises(ValueError, match="90/270"):
            rotate_calibration(cal, rotation, (280, 360))


def test_vectorized_grid_accessors_match_scalar():
    reg = register_grid(
        (280, 360),
        build_matcher_config({"grid_cal_offset_x": 3.0, "grid_cal_offset_y": -2.0}),
    )
    xs = np.array([-100.0, 0.0, 5.0, 123.4, 359.9, 10_000.0])
    ys = np.array([-100.0, 0.0, 5.0, 99.9, 279.9, 10_000.0])
    for x, y, col, row in zip(xs, ys, reg.col_of_x(xs), reg.row_of_y(ys), strict=True):
        assert reg.px_to_cell(float(x), float(y)) == (int(row), int(col))
    cols = np.arange(1, reg.cols + 1)
    rows = np.arange(1, reg.rows + 1)
    assert reg.col_center_x(cols)[17] == pytest.approx(reg.cell_center(1, 18)[0])
    assert reg.row_center_y(rows)[13] == pytest.approx(reg.cell_center(14, 1)[1])


def _calibrated_reg():
    cfg = build_matcher_config(
        {
            "grid_cal_offset_x": 3.0,
            "grid_cal_offset_y": -2.0,
            "grid_cal_pitch_x": 0.97,
            "grid_cal_pitch_y": 1.02,
        }
    )
    return register_grid((280, 360), cfg)


def test_grid_edges_bound_the_calibrated_cells():
    # the drawn grid's boundaries are the matcher's cell boundaries: centres sit
    # midway between consecutive edges, and px_to_cell flips exactly at them.
    reg = _calibrated_reg()
    xe, ye = reg.col_edges_x(), reg.row_edges_y()
    assert (len(xe), len(ye)) == (reg.cols + 1, reg.rows + 1)
    assert (xe[0], ye[0]) == pytest.approx((reg.origin_x, reg.origin_y))
    np.testing.assert_allclose(
        (xe[:-1] + xe[1:]) / 2, reg.col_center_x(np.arange(1, reg.cols + 1))
    )
    np.testing.assert_allclose(
        (ye[:-1] + ye[1:]) / 2, reg.row_center_y(np.arange(1, reg.rows + 1))
    )
    inner_x, inner_y = xe[1:-1], ye[1:-1]
    assert reg.col_of_x(inner_x - 1e-6).tolist() == list(range(1, reg.cols))
    assert reg.col_of_x(inner_x + 1e-6).tolist() == list(range(2, reg.cols + 1))
    assert reg.row_of_y(inner_y - 1e-6).tolist() == list(range(1, reg.rows))
    assert reg.row_of_y(inner_y + 1e-6).tolist() == list(range(2, reg.rows + 1))


def test_scaled_lattice_follows_cv2_resize_pixel_centres():
    # cv2.resize maps a source pixel position x to (x + 0.5)·s − 0.5; the
    # scaled lattice must put every such point in the same cell.
    reg = _calibrated_reg()
    sx, sy = 2.5, 1.75
    big = reg.scaled(sx, sy)
    assert (big.cols, big.rows) == (reg.cols, reg.rows)
    assert (big.cell_w, big.cell_h) == pytest.approx((reg.cell_w * sx, reg.cell_h * sy))
    points = np.random.default_rng(0).uniform([-5, -5], [365, 285], size=(300, 2))
    for x, y in points:
        moved = ((x + 0.5) * sx - 0.5, (y + 0.5) * sy - 0.5)
        assert big.px_to_cell(*moved) == reg.px_to_cell(x, y)


def test_template_rotations_are_half_turns_with_a_valid_calibrated_lattice():
    # register_grid never transposes, so quarter turns have no calibrated
    # lattice (rotate_calibration raises) — every offered rotation must map one.
    assert TEMPLATE_ROTATIONS == (0, 180)
    cal = GridCalibration(offset_x=9.25, offset_y=4.74, pitch_x=0.9917, pitch_y=0.995)
    for rotation in TEMPLATE_ROTATIONS:
        rotate_calibration(cal, rotation, (1260, 1620))
