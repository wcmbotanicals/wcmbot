"""Unit tests for the core contracts (config / templates / imaging / payload):
they pin the interfaces the pipeline, app, harness and CLI build against."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import cv2
import numpy as np
import pytest

from wcmbot import (
    GridCalibration,
    MatcherConfig,
    SegmentationConfig,
    build_matcher_config,
    config_for_spec,
    find_piece,
    format_match_summary,
    load_template_registry,
    prepare_template,
)
from wcmbot.config import COLS, ROWS
from wcmbot.imaging import (
    crop_border,
    is_heif,
    limit_pixels,
    load_bgr,
    load_photo,
    rotate_expand_matrix,
    rotate_quadrant,
    to_bgr,
    transform_points,
)
from wcmbot.payload import Match, MatchPayload
from wcmbot.pipeline import piece_front_end


# --- config ---------------------------------------------------------------- #
def test_default_config_grid():
    cfg = build_matcher_config()
    assert (cfg.cols, cfg.rows) == (COLS, ROWS)
    assert isinstance(cfg.segmentation, SegmentationConfig)
    assert cfg.segmentation.mode == "bg_distance"
    # calibration is identity by default -> the naive extent/count grid.
    assert isinstance(cfg.calibration, GridCalibration)
    assert (cfg.calibration.offset_x, cfg.calibration.offset_y) == (0.0, 0.0)
    assert (cfg.calibration.pitch_x, cfg.calibration.pitch_y) == (1.0, 1.0)


def test_config_top_override():
    cfg = build_matcher_config({"rows": 28, "cols": 36, "crop_x": 5, "crop_y": 7})
    assert (cfg.crop_x, cfg.crop_y) == (5, 7)


def test_config_seg_flat_routing():
    # Flat seg_ keys route into the nested SegmentationConfig (the only channel).
    cfg = build_matcher_config({"seg_mode": "rembg", "seg_open_iters": 3})
    assert cfg.segmentation.mode == "rembg"
    assert cfg.segmentation.open_iters == 3


def test_config_cal_flat_routing():
    # die-cut grid calibration routes through flat grid_cal_ keys,
    # mirroring the seg_ idiom; JSON ints/floats are coerced to float.
    cfg = build_matcher_config(
        {"grid_cal_offset_x": -0.26, "grid_cal_offset_y": 4, "grid_cal_pitch_x": 0.99}
    )
    assert cfg.calibration.offset_x == pytest.approx(-0.26)
    assert cfg.calibration.offset_y == pytest.approx(4.0)
    assert cfg.calibration.pitch_x == pytest.approx(0.99)
    assert cfg.calibration.pitch_y == 1.0  # untouched field keeps its identity default


def test_config_unknown_key_raises():
    with pytest.raises(ValueError, match="Unknown matcher override"):
        build_matcher_config({"coarse_factor": 0.5})  # a removed key


def test_config_unknown_seg_key_raises():
    with pytest.raises(ValueError, match="Unknown segmentation override"):
        build_matcher_config({"seg_bogus": 1})


def test_config_unknown_seg_mode_value_raises():
    # Values are validated, not just key names: the Literal is static-only,
    # and a retired mode silently running bg_distance would be a hidden
    # fallback (hsv is a retired mode).
    with pytest.raises(ValueError, match="Unknown seg_mode"):
        build_matcher_config({"seg_mode": "hsv"})
    with pytest.raises(ValueError, match="Unknown seg_mode"):
        build_matcher_config({"seg_mode": "banana"})


def test_config_unknown_cal_key_raises():
    with pytest.raises(ValueError, match="Unknown calibration override"):
        build_matcher_config({"grid_cal_bogus": 1.0})


def test_config_is_frozen():
    cfg = build_matcher_config()
    with pytest.raises(FrozenInstanceError):
        cfg.cols = 99  # type: ignore[misc]
    assert isinstance(cfg, MatcherConfig)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"cols": 0}, "cols"),
        ({"crop_x": -1}, "crop_x"),
        ({"scale_window": (1.2, 0.8)}, "scale_window"),
        ({"rotations": ()}, "rotations"),
        ({"rotations": (45,)}, "rotations"),
        ({"top_match_count": 0}, "top_match_count"),
        ({"max_input_px": 0}, "max_input_px"),
        ({"engine": "mystery"}, "engine"),
        ({"backend": "mystery"}, "backend"),
        ({"seg_kernel_size": 0}, "kernel_size"),
        ({"grid_cal_pitch_x": 0}, "pitches"),
    ],
)
def test_config_rejects_invalid_domains(overrides, message):
    with pytest.raises(ValueError, match=message):
        build_matcher_config(overrides)


def test_config_canonicalizes_sequence_fields_for_hash_and_rotation_contract():
    cfg = build_matcher_config(
        {"scale_window": [0.9, 1.1], "rotations": [0, 90, 360, -90]}
    )
    assert cfg.scale_window == (0.9, 1.1)
    assert cfg.rotations == (0, 90, 270)
    assert isinstance(hash(cfg), int)


def test_config_canonicalizes_all_numeric_values_for_hash_safety():
    cfg = MatcherConfig(
        cols=np.array(36),
        tilt_range_deg=np.array(2.0),
        segmentation=SegmentationConfig(kernel_size=np.array(7)),
        calibration=GridCalibration(offset_x="1", pitch_y=np.array(1.0)),
    )
    assert cfg.cols == 36 and isinstance(cfg.cols, int)
    assert cfg.tilt_range_deg == 2.0 and isinstance(cfg.tilt_range_deg, float)
    assert cfg.calibration.offset_x == 1.0
    assert isinstance(hash(cfg), int)
    with pytest.raises(ValueError, match="rotations"):
        MatcherConfig(rotations=(False,))
    with pytest.raises(ValueError, match="scale_window"):
        MatcherConfig(scale_window=(True, 1.0))
    with pytest.raises(ValueError, match="tilt_range_deg"):
        MatcherConfig(tilt_range_deg=False)
    with pytest.raises(ValueError, match="pitch_x"):
        GridCalibration(pitch_x=True)


# --- templates ------------------------------------------------------------- #
def test_registry_unknown_id_raises():
    # No silent default-template substitution (no-fallbacks principle).
    with pytest.raises(KeyError, match="Unknown template id"):
        load_template_registry().get("nope")


def test_registry_bad_default_raises(tmp_path):
    bad = tmp_path / "templates.json"
    bad.write_text(
        '{"default_template": "missing", "templates": [{"id": "a", '
        '"template_path": "x.png", "rows": 1, "cols": 1}]}'
    )
    with pytest.raises(ValueError, match="default_template"):
        load_template_registry(bad)


def test_registry_rejects_quarter_turn_default_rotation(tmp_path):
    bad = tmp_path / "templates.json"
    bad.write_text(
        '{"default_template": "a", "templates": [{"id": "a", '
        '"template_path": "x.png", "rows": 1, "cols": 1, "default_rotation": 90}]}'
    )
    with pytest.raises(ValueError, match="default_rotation"):
        load_template_registry(bad)


def test_registry_loads_both_templates():
    reg = load_template_registry()
    assert {"maze_puzzle", "grass_puzzle"} <= set(reg.templates)
    grass = reg.get("grass_puzzle")
    assert (grass.rows, grass.cols) == (28, 36)
    assert (grass.crop_x, grass.crop_y) == (5, 7)


def test_config_for_spec_merges_grid_crop_and_overrides():
    # The single registry->config builder, used by app + harness + gate tests.
    grass = load_template_registry().get("grass_puzzle")
    cfg = config_for_spec(grass)
    assert (cfg.rows, cfg.cols) == (grass.rows, grass.cols)
    assert (cfg.crop_x, cfg.crop_y) == (grass.crop_x, grass.crop_y)
    # grass carries no seg override any more (hsv retired) — it uses the default
    # bg_distance, the single general segmenter...
    assert cfg.segmentation.mode == "bg_distance"
    # ...and carries its die-cut calibration (grid should start lower).
    assert cfg.calibration.offset_y == pytest.approx(4.47)
    assert cfg.calibration.pitch_y == pytest.approx(0.991)


# --- imaging --------------------------------------------------------------- #
def test_rotate_quadrant_dims():
    img = np.zeros((10, 20, 3), dtype=np.uint8)
    assert rotate_quadrant(img, 0).shape == (10, 20, 3)
    assert rotate_quadrant(img, 90).shape == (20, 10, 3)
    assert rotate_quadrant(img, 180).shape == (10, 20, 3)
    assert rotate_quadrant(img, 270).shape == (20, 10, 3)


def test_rotate_quadrant_rejects_non_quadrant():
    with pytest.raises(ValueError):
        rotate_quadrant(np.zeros((4, 4, 3), np.uint8), 45)


def test_rotate_quadrant_is_clockwise():
    # One sign convention across imaging: positive = clockwise (like
    # rotate_expand_matrix). 90° CW sends (y, x) -> (x, H-1-y): top-left -> top-right.
    img = np.zeros((2, 3), np.uint8)
    img[0, 0] = 1
    out = rotate_quadrant(img, 90)
    assert out.shape == (3, 2)
    assert out[0, 1] == 1


@pytest.mark.parametrize(
    ("shape", "angle"), [((10, 10), 45), ((10, 10), -36.75), ((100, 120), 45)]
)
def test_rotate_expand_matrix_grows_canvas_without_clipping(shape, angle):
    matrix, (nw, nh) = rotate_expand_matrix(shape, angle)
    h, w = shape
    assert nw >= w and nh >= h
    corners = transform_points(
        np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=float),
        matrix,
    )
    assert corners.min() >= 0
    assert corners[:, 0].max() <= nw - 1
    assert corners[:, 1].max() <= nh - 1


def test_to_bgr_channels():
    assert to_bgr(np.zeros((4, 4), np.uint8)).shape == (4, 4, 3)
    assert to_bgr(np.zeros((4, 4, 4), np.uint8)).shape == (4, 4, 3)
    assert to_bgr(np.zeros((4, 4, 3), np.uint8)).shape == (4, 4, 3)


def _gradient_bgr(h: int = 96, w: int = 128) -> np.ndarray:
    ys, xs = np.mgrid[0:h, 0:w]
    return np.dstack([xs * 255 // w, ys * 255 // h, (xs + ys) * 255 // (h + w)]).astype(
        np.uint8
    )


def test_load_bgr_decodes_heic_by_signature_not_extension(tmp_path, write_heic):
    image = _gradient_bgr()
    heic = write_heic(tmp_path / "iphone_photo.jpg", image)  # misleading suffix
    assert is_heif(str(heic))
    out = load_bgr(str(heic))
    assert out.shape == image.shape and out.dtype == np.uint8
    assert out.flags.writeable
    assert np.abs(out.astype(int) - image).mean() < 3  # lossy, but the same image
    jpeg = tmp_path / "plain.jpg"
    cv2.imwrite(str(jpeg), image)
    assert not is_heif(str(jpeg))


def test_load_photo_keeps_transparency_and_drops_an_opaque_alpha(tmp_path):
    image = _gradient_bgr()
    alpha = np.full(image.shape[:2], 255, np.uint8)
    alpha[:, : image.shape[1] // 3] = 0
    shaped = tmp_path / "shaped.png"
    cv2.imwrite(str(shaped), np.dstack([image, alpha]))
    out = load_photo(str(shaped))
    assert out.shape == (*image.shape[:2], 4) and out.dtype == np.uint8
    assert np.array_equal(out[..., :3], load_bgr(str(shaped)))
    assert np.array_equal(out[..., 3], alpha)

    deep = tmp_path / "shaped16.png"
    cv2.imwrite(str(deep), np.dstack([image, alpha]).astype(np.uint16) * 257)
    assert np.array_equal(load_photo(str(deep))[..., 3], alpha)

    opaque = tmp_path / "opaque.png"
    cv2.imwrite(str(opaque), np.dstack([image, np.full_like(alpha, 255)]))
    jpeg = tmp_path / "photo.jpg"
    cv2.imwrite(str(jpeg), image)
    for path in (opaque, jpeg):
        assert load_photo(str(path)).shape == image.shape


def test_limit_pixels_caps_area_and_keeps_aspect():
    img = np.zeros((3000, 4000, 3), np.uint8)
    out = limit_pixels(img, 1_200_000)
    h, w = out.shape[:2]
    assert h * w <= 1_200_000
    assert abs(w / h - 4 / 3) < 0.01
    assert limit_pixels(img, None) is img  # no cap
    assert limit_pixels(img, 12_000_000) is img  # already within the cap


def test_piece_front_end_caps_to_the_working_resolution():
    # find_piece and --tabs-only share this front-end; the cap bounds HF time
    # and memory (a 37.5 MP photo: 2.3 s + 3 GiB uncapped), so dropping it
    # must fail a test, not just silently slow the Space down.
    img = np.full((3000, 4000, 3), 235, np.uint8)
    cv2.rectangle(img, (1500, 1000), (2500, 2000), (40, 90, 30), -1)
    cfg = build_matcher_config({"max_input_px": 1_200_000})
    working, mask, norm = piece_front_end(img, cfg)
    assert working.shape[0] * working.shape[1] <= 1_200_000
    assert mask.shape == working.shape[:2]  # one frame for image, mask, corners
    assert norm.core_corners.max() < max(working.shape[:2])


def test_crop_border_symmetric():
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    out = crop_border(img, 5, 7)  # px per side
    assert out.shape[:2] == (100 - 2 * 7, 120 - 2 * 5)  # (h-2cy, w-2cx)
    # no-op for 0/0 (maze_puzzle), and rejects oversized / negative crops
    assert crop_border(img, 0, 0).shape == img.shape
    with pytest.raises(ValueError):
        crop_border(img, 60, 0)
    with pytest.raises(ValueError):
        crop_border(img, -1, 0)


# --- pipeline (prepare_template) ------------------------------------------- #
def test_prepare_template_crops_rotates_registers():
    cfg = build_matcher_config({"crop_x": 5, "crop_y": 7, "cols": 36, "rows": 28})
    template_bgr = np.zeros((100, 120, 3), np.uint8)  # (H, W)
    prepared = prepare_template(template_bgr, cfg)  # rotation 0
    assert prepared.shape == (86, 110)  # cropped: (100 - 2*7, 120 - 2*5)
    assert prepared.rgb.shape == (86, 110, 3)
    assert (prepared.grid.cols, prepared.grid.rows) == (36, 28)
    assert prepare_template(template_bgr, cfg, rotation=180).shape == (86, 110)
    # quarter turns do not exist (the grid never transposes) — the owner raises
    with pytest.raises(ValueError, match="rotation"):
        prepare_template(template_bgr, cfg, rotation=90)


def test_prepare_template_rotates_calibration():
    # Registry calibrations are fit in the 0° post-crop frame; preparing at 180
    # (maze_puzzle's registry default_rotation) must transform them — applying
    # the raw offsets there would mis-place the grid by ~(5, 3)px on maze.
    cfg = build_matcher_config(
        {
            "cols": 36,
            "rows": 28,
            "grid_cal_offset_x": 9.25,
            "grid_cal_offset_y": 4.74,
            "grid_cal_pitch_x": 0.9917,
            "grid_cal_pitch_y": 0.995,
        }
    )
    template_bgr = np.zeros((1260, 1620, 3), np.uint8)
    at0 = prepare_template(template_bgr, cfg)
    assert (at0.grid.origin_x, at0.grid.origin_y) == pytest.approx((9.25, 4.74))
    at180 = prepare_template(template_bgr, cfg, rotation=180)
    assert at180.grid.origin_x == pytest.approx(1620 * (1 - 0.9917) - 9.25)
    assert at180.grid.origin_y == pytest.approx(1260 * (1 - 0.995) - 4.74)


def test_find_piece_rejects_mismatched_prepare_cfg():
    # Prepare-time cfg fields (grid dims/crop/calibration) are baked into the
    # PreparedTemplate; a find_piece cfg that changes one would silently do
    # nothing, so the prep_key guard raises instead.
    cfg = build_matcher_config()
    prepared = prepare_template(np.zeros((280, 360, 3), np.uint8), cfg)
    mismatched = build_matcher_config({"grid_cal_offset_x": 5.0})
    with pytest.raises(ValueError, match="re-prepare"):
        find_piece(np.zeros((40, 40, 3), np.uint8), prepared, mismatched)


def test_prepared_template_owns_immutable_pixels():
    source = np.zeros((20, 30, 3), np.uint8)
    prepared = prepare_template(source, build_matcher_config())
    source[:] = 255
    assert not prepared.rgb.flags.writeable
    assert int(prepared.rgb.max()) == 0
    with pytest.raises(ValueError):
        prepared.rgb.flags.writeable = True
    with pytest.raises(ValueError):
        prepared.rgb[0, 0] = 1


# --- payload --------------------------------------------------------------- #
def _match(**kw) -> Match:
    base = dict(
        score=0.8,
        rot=90,
        scale=1.0,
        tl=(0, 0),
        br=(10, 10),
        center=(5.0, 5.0),
        row=7,
        col=25,
    )
    base.update(kw)
    return Match(**base)


def test_format_match_summary():
    payload = MatchPayload(
        template_rgb=np.zeros((4, 4, 3), np.uint8),
        template_field=np.zeros((4, 4), np.uint8),
        piece_rgb=np.zeros((4, 4, 3), np.uint8),
        piece_mask=np.zeros((4, 4), np.uint8),
        piece_field=np.zeros((4, 4), np.uint8),
        matches=[_match()],
        tabs_x=1,
        tabs_y=1,
        deskew_deg=2.5,
    )
    summary = format_match_summary(payload, 0)
    assert "row 7, col 25" in summary
    assert "Tabs: 1 x 1" in summary
    assert "Deskew" in summary


def test_format_match_summary_no_matches():
    payload = MatchPayload(
        template_rgb=np.zeros((1, 1, 3), np.uint8),
        template_field=np.zeros((1, 1), np.uint8),
        piece_rgb=np.zeros((1, 1, 3), np.uint8),
        piece_mask=np.zeros((1, 1), np.uint8),
        piece_field=np.zeros((1, 1), np.uint8),
        matches=[],
        tabs_x=0,
        tabs_y=0,
    )
    assert format_match_summary(payload, 0) == "No matches available."
