"""Survey mode: placing a close-up photo on a coarse overhead map.

The engine tests render one synthetic site twice from the same world geometry: a
coarse overhead map, and close-up "drone" photos at any heading with the lighting,
white balance, perspective, noise and JPEG differences a real survey brings. Truth
is therefore exact, with no stored fixtures.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from wcmbot.config import build_matcher_config
from wcmbot.imaging import load_bgr
from wcmbot.payload import format_match_summary, survey_position_m
from wcmbot.pipeline import prepare_registered_template, prepare_template
from wcmbot.survey import SurveyConfig, find_photo
from wcmbot.templates import load_template_registry

MAP_GSD = 0.1  # m per map pixel
PHOTO_GSD = 0.02  # declared m per photo pixel (5x finer than the map)
SITE_M = (48.0, 36.0)  # width, height of the site in metres
PHOTO_PX = (400, 300)  # photo width, height (8 x 6 m at the declared GSD)
SUPERSAMPLE = 4
SURVEYS_CSV = Path(__file__).resolve().parents[1] / "eval" / "data" / "surveys.csv"


# --- synthetic site ------------------------------------------------------------ #
def _site(seed: int = 7):
    rng = np.random.default_rng(seed)
    n = 420
    trees = np.column_stack(
        [
            rng.uniform(0, SITE_M[0], n),
            rng.uniform(0, SITE_M[1], n),
            rng.uniform(0.35, 0.9, n),  # crown radius, m
            rng.uniform(0.6, 1.0, n),  # crown brightness
        ]
    )
    waves = np.column_stack(
        [
            rng.uniform(0, 2 * np.pi, 6),  # direction
            rng.uniform(2.0, 8.0, 6),  # wavelength, m
            rng.uniform(0, 2 * np.pi, 6),  # phase
        ]
    )
    return trees, waves


def _ground(wx: np.ndarray, wy: np.ndarray, waves: np.ndarray) -> np.ndarray:
    """Ground brightness at world points: a few smooth waves (rotation-free)."""
    g = np.zeros_like(wx)
    for direction, wavelength, phase in waves:
        k = 2 * np.pi / wavelength
        g += np.cos(k * (wx * np.cos(direction) + wy * np.sin(direction)) + phase)
    return g / len(waves)


def _paint(ground: np.ndarray, centres_px, radii_px, brightness) -> np.ndarray:
    """Grass ground plus antialiased tree crowns, as a BGR uint8 image."""
    base = np.array([60, 140, 110], np.float32)  # BGR grass
    img = base + 25.0 * ground[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8)
    shift = 4
    for (cx, cy), r, b in zip(centres_px, radii_px, brightness, strict=True):
        centre = (round(cx * (1 << shift)), round(cy * (1 << shift)))
        outer = tuple(int(v * b) for v in (30, 80, 35))
        inner = tuple(int(v * b) for v in (45, 115, 55))
        rad = round(r * (1 << shift))
        cv2.circle(img, centre, rad, outer, -1, cv2.LINE_AA, shift)
        cv2.circle(img, centre, round(0.5 * rad), inner, -1, cv2.LINE_AA, shift)
    return img


def _render_map(trees, waves) -> np.ndarray:
    """The overhead map: map pixel (x, y) is centred on world ((x+.5)G, (y+.5)G)."""
    g = MAP_GSD / SUPERSAMPLE
    w, h = round(SITE_M[0] / g), round(SITE_M[1] / g)
    wx, wy = np.meshgrid((np.arange(w) + 0.5) * g, (np.arange(h) + 0.5) * g)
    img = _paint(
        _ground(wx, wy, waves), trees[:, :2] / g - 0.5, trees[:, 2] / g, trees[:, 3]
    )
    small = cv2.resize(
        img, (w // SUPERSAMPLE, h // SUPERSAMPLE), interpolation=cv2.INTER_AREA
    )
    return cv2.GaussianBlur(small, (0, 0), 0.5)


def _frame(heading_deg: float):
    """Photo axes on the map (y down): `right` and `down`, heading clockwise."""
    t = math.radians(heading_deg)
    return np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])


def _render_photo(trees, waves, centre_m, heading_deg, gsd, *, seed=0):
    """A close-up at `heading_deg`, with a real camera's radiometric differences."""
    w, h = PHOTO_PX
    right, down = _frame(heading_deg)
    u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    wx = centre_m[0] + gsd * (u * right[0] + v * down[0])
    wy = centre_m[1] + gsd * (u * right[1] + v * down[1])
    rel = trees[:, :2] - np.asarray(centre_m)
    px = np.column_stack(
        [(w - 1) / 2 + rel @ right / gsd, (h - 1) / 2 + rel @ down / gsd]
    )
    reach = np.hypot(w, h) * gsd / 2 + 1.0
    near = np.hypot(rel[:, 0], rel[:, 1]) < reach
    img = _paint(
        _ground(wx, wy, waves), px[near], trees[near, 2] / gsd, trees[near, 3]
    ).astype(np.float32)
    rng = np.random.default_rng(seed)
    img = img * np.array([1.12, 1.0, 0.9]) * 1.15 + 8  # white balance, exposure
    img += rng.normal(0, 3.0, img.shape)
    jitter = rng.uniform(-0.008, 0.008, (4, 2)) * [w, h]  # slight off-nadir tilt
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    persp = cv2.getPerspectiveTransform(src, np.float32(src + jitter))
    img = cv2.warpPerspective(
        np.clip(img, 0, 255).astype(np.uint8),
        persp,
        (w, h),
        borderMode=cv2.BORDER_REFLECT,
    )
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _truth_px(centre_m, heading_deg, gsd):
    """Truth centre and footprint corners in map-pixel coordinates."""
    w, h = PHOTO_PX
    right, down = _frame(heading_deg)
    corners = []
    for u, v in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        world = np.asarray(centre_m) + gsd * (u * right + v * down)
        corners.append(world / MAP_GSD - 0.5)
    return np.asarray(centre_m) / MAP_GSD - 0.5, np.array(corners)


@pytest.fixture(scope="module")
def site():
    trees, waves = _site()
    template = prepare_template(
        _render_map(trees, waves), build_matcher_config({"rows": 1, "cols": 1})
    )
    cfg = SurveyConfig(gsd_m_per_px=MAP_GSD, photo_gsd_m_per_px=PHOTO_GSD)
    return trees, waves, template, cfg


# --- engine accuracy ------------------------------------------------------------ #
@pytest.mark.parametrize(
    ("centre_m", "heading_deg", "gsd_factor"),
    [
        ((14.0, 11.0), 0.0, 1.0),
        ((30.5, 20.2), 37.0, 0.93),
        ((21.3, 26.0), 143.0, 1.07),
        ((36.0, 12.7), 271.0, 1.0),
    ],
)
def test_find_photo_recovers_position_heading_and_footprint(
    site, centre_m, heading_deg, gsd_factor
):
    trees, waves, template, cfg = site
    gsd = PHOTO_GSD * gsd_factor  # the drone flew a little higher or lower
    photo = _render_photo(trees, waves, centre_m, heading_deg, gsd, seed=1)
    payload = find_photo(photo, template, cfg)
    best = payload.matches[0]
    centre_px, corners_px = _truth_px(centre_m, heading_deg, gsd)

    assert math.dist(best.center, centre_px) < 1.5
    angle_err = (best.angle_deg - heading_deg + 180) % 360 - 180
    assert abs(angle_err) <= 2.0
    assert best.scale == pytest.approx(gsd_factor, abs=0.03)
    quad = np.asarray(best.contours[0], dtype=np.float64)
    assert np.max(np.linalg.norm(quad - corners_px, axis=1)) < 2.5
    # Unambiguous: the runner-up placement scores clearly lower.
    assert best.score - payload.matches[1].score > 0.1


@pytest.mark.parametrize(
    ("centre_m", "heading_deg", "gsd_factor"),
    [((17.0, 13.0), 64.0, 0.7), ((29.0, 21.0), 305.0, 1.45)],
)
def test_find_photo_with_a_resolution_range_recovers_the_flying_height(
    site, centre_m, heading_deg, gsd_factor
):
    """Photos flown far lower or higher than nominal, searched over a range."""
    trees, waves, template, _ = site
    cfg = SurveyConfig(
        gsd_m_per_px=MAP_GSD, photo_gsd_m_per_px=(0.6 * PHOTO_GSD, 1.6 * PHOTO_GSD)
    )
    gsd = PHOTO_GSD * gsd_factor
    photo = _render_photo(trees, waves, centre_m, heading_deg, gsd, seed=2)
    payload = find_photo(photo, template, cfg)
    best = payload.matches[0]
    centre_px, corners_px = _truth_px(centre_m, heading_deg, gsd)

    assert math.dist(best.center, centre_px) < 1.5
    angle_err = (best.angle_deg - heading_deg + 180) % 360 - 180
    assert abs(angle_err) <= 2.0
    quad = np.asarray(best.contours[0], dtype=np.float64)
    assert np.max(np.linalg.norm(quad - corners_px, axis=1)) < 2.5
    # The flying height comes out as the footprint (the photo's size on the ground).
    footprint = re.search(
        r"Footprint: ([\d.]+) m x ([\d.]+) m", format_match_summary(payload, 0)
    )
    assert footprint is not None
    w, h = PHOTO_PX
    assert float(footprint[1]) == pytest.approx(w * gsd, abs=0.15)
    assert float(footprint[2]) == pytest.approx(h * gsd, abs=0.15)
    assert best.score - payload.matches[1].score > 0.1


def test_find_photo_payload_contract(site):
    trees, waves, template, cfg = site
    photo = _render_photo(trees, waves, (20.0, 15.0), 200.0, PHOTO_GSD)
    payload = find_photo(photo, template, cfg)

    assert payload.kind == "survey"
    assert payload.gsd_m_per_px == MAP_GSD
    assert payload.tabs_x == payload.tabs_y == 0
    assert payload.piece_mask.shape == payload.piece_rgb.shape[:2]
    assert (payload.piece_mask == 255).all()
    assert payload.piece_field.shape == (60, 80)  # the photo at map scale
    assert 1 < len(payload.matches) <= cfg.top_match_count
    scores = [m.score for m in payload.matches]
    assert scores == sorted(scores, reverse=True)
    for m in payload.matches:
        # ``rot`` stays the nearest quarter turn for the jigsaw-era consumers.
        assert m.rot == round(m.angle_deg / 90) % 4 * 90
        assert (m.row, m.col) == (1, 1)
        assert len(m.contours) == 1 and m.contours[0].shape == (4, 2)

    pos = survey_position_m(payload, payload.matches[0])
    assert pos == pytest.approx((20.0, 15.0), abs=0.15)
    summary = format_match_summary(payload, 0)
    assert "Map position: x 20.0 m, y 15.0 m" in summary
    assert "Footprint: 8.0 m x 6.0 m" in summary
    assert "Lead over next candidate" in summary
    assert "Grid" not in summary and "Row" not in summary


def _cut_to_ellipse(photo: np.ndarray, behind: np.ndarray) -> np.ndarray:
    """The photo as BGRA, transparent outside a centred ellipse, ``behind`` there."""
    h, w = photo.shape[:2]
    alpha = np.zeros((h, w), np.uint8)
    axes = (round(0.45 * w), round(0.45 * h))
    cv2.ellipse(alpha, (w // 2, h // 2), axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
    shaped = np.dstack([photo, alpha])
    hidden = alpha == 0
    shaped[hidden, :3] = behind[hidden]
    return shaped


def test_find_photo_ignores_a_shaped_photos_transparent_part(site):
    """A photo with an alpha channel is matched on its opaque part only, whatever
    lies behind the transparent part, and its footprint follows its outline."""
    trees, waves, template, cfg = site
    centre_m, heading_deg = (25.0, 17.0), 118.0
    photo = _render_photo(trees, waves, centre_m, heading_deg, PHOTO_GSD, seed=3)
    rng = np.random.default_rng(0)
    backdrops = {
        "white": np.full_like(photo, 255),
        "noise": rng.integers(0, 256, photo.shape, dtype=np.uint8),
    }
    centre_px, corners_px = _truth_px(centre_m, heading_deg, PHOTO_GSD)
    placed = {}
    for name, behind in backdrops.items():
        payload = find_photo(_cut_to_ellipse(photo, behind), template, cfg)
        best = payload.matches[0]
        assert math.dist(best.center, centre_px) < 1.5, name
        angle_err = (best.angle_deg - heading_deg + 180) % 360 - 180
        assert abs(angle_err) <= 2.0, name
        assert best.score - payload.matches[1].score > 0.1, name
        placed[name] = best

        # The footprint is the ellipse, inside the photo's frame on the map.
        (outline,) = best.contours
        assert len(outline) > 8
        w, h = PHOTO_PX
        ellipse_px = math.pi * (0.45 * w) * (0.45 * h) * (PHOTO_GSD / MAP_GSD) ** 2
        assert cv2.contourArea(outline.astype(np.float32)) == pytest.approx(
            ellipse_px, rel=0.08
        )
        frame = corners_px.astype(np.float32).reshape(-1, 1, 2)
        for x, y in outline:
            assert cv2.pointPolygonTest(frame, (float(x), float(y)), True) > -1.5

        # The display copy carries the shape: backdrop corners, opaque middle.
        assert payload.piece_mask[0, 0] == 0 and payload.piece_mask[-1, -1] == 0
        ph, pw = payload.piece_mask.shape
        assert payload.piece_mask[ph // 2, pw // 2] == 255
        assert set(np.unique(payload.piece_mask)) == {0, 255}
    assert math.dist(placed["white"].center, placed["noise"].center) < 0.5


def test_find_photo_treats_an_opaque_alpha_channel_as_a_full_frame(site):
    trees, waves, template, cfg = site
    photo = _render_photo(trees, waves, (20.0, 15.0), 200.0, PHOTO_GSD)
    opaque = np.dstack([photo, np.full(photo.shape[:2], 255, np.uint8)])
    payload = find_photo(opaque, template, cfg)
    assert (payload.piece_mask == 255).all()
    assert payload.matches[0].contours[0].shape == (4, 2)


def test_find_photo_rejects_a_photo_with_almost_nothing_opaque(site):
    *_, template, cfg = site
    photo = np.full((300, 400, 4), 120, np.uint8)
    photo[..., 3] = 0
    photo[140:160, 190:210, 3] = 255  # 20 px across: one map pixel
    with pytest.raises(ValueError, match="opaque part covers only"):
        find_photo(photo, template, cfg)


def test_find_photo_rejects_a_photo_too_coarse_for_the_map(site):
    *_, template, _ = site
    # Declared 1 cm/px on a 10 cm/px map: a 100 px photo spans 10 map pixels.
    cfg = SurveyConfig(gsd_m_per_px=MAP_GSD, photo_gsd_m_per_px=0.01)
    photo = np.full((80, 100, 3), 120, np.uint8)
    with pytest.raises(ValueError, match="photo covers only 10x8 map pixels"):
        find_photo(photo, template, cfg)


# --- configuration ---------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kwargs",
    [
        {"gsd_m_per_px": 0.0, "photo_gsd_m_per_px": 0.005},
        {"gsd_m_per_px": 0.1, "photo_gsd_m_per_px": -1},
        {"gsd_m_per_px": float("nan"), "photo_gsd_m_per_px": 0.005},
        {"gsd_m_per_px": True, "photo_gsd_m_per_px": 0.005},
        {"gsd_m_per_px": 0.1, "photo_gsd_m_per_px": 0.005, "top_match_count": 0},
        {"gsd_m_per_px": 0.1, "photo_gsd_m_per_px": "0.005"},
        {"gsd_m_per_px": 0.1, "photo_gsd_m_per_px": (0.008, 0.003)},
        {"gsd_m_per_px": 0.1, "photo_gsd_m_per_px": (0.003, 0.005, 0.008)},
        {"gsd_m_per_px": 0.1, "photo_gsd_m_per_px": (0.0, 0.008)},
    ],
)
def test_survey_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SurveyConfig(**kwargs)


def test_survey_config_scale_and_normalisation_width():
    cfg = SurveyConfig(gsd_m_per_px=0.1, photo_gsd_m_per_px=0.005)
    assert cfg.scale == pytest.approx(0.05)
    assert cfg.sigma_px == pytest.approx(8.0)  # 0.8 m on the ground


def test_survey_config_resolution_range_and_coarse_scales():
    one = SurveyConfig(gsd_m_per_px=0.1, photo_gsd_m_per_px=0.005)
    assert one.photo_gsd_range == pytest.approx((0.0045, 0.0055))
    assert len(one.coarse_scales) == 3
    span = SurveyConfig(gsd_m_per_px=0.1, photo_gsd_m_per_px=[0.003, 0.008])
    assert span.photo_gsd_m_per_px == (0.003, 0.008)  # a list is kept as a tuple
    assert span.scale == pytest.approx(math.sqrt(0.003 * 0.008) / 0.1)
    scales = np.array(span.coarse_scales) * span.scale * 0.1  # back to m per px
    assert scales[0] == pytest.approx(0.003) and scales[-1] == pytest.approx(0.008)
    assert np.all(scales[1:] / scales[:-1] < 1.105)  # about 10 % apart
    fixed = SurveyConfig(gsd_m_per_px=0.1, photo_gsd_m_per_px=(0.005, 0.005))
    assert fixed.coarse_scales == pytest.approx((1.0,))
    hash(span)  # engines are cached per config


# --- templates registry ------------------------------------------------------------ #
def _write_registry(tmp_path, entry: dict) -> object:
    path = tmp_path / "templates.json"
    path.write_text(json.dumps({"default_template": "a", "templates": [entry]}))
    return path


def test_shipped_survey_template_is_complete():
    spec = load_template_registry().get("santa_farm")
    assert spec.kind == "survey"
    assert spec.template_path.is_file()
    assert spec.survey == SurveyConfig(
        gsd_m_per_px=0.1, photo_gsd_m_per_px=(0.003, 0.008)
    )
    assert len(spec.example_photos) >= 1
    assert all(
        p.is_file() and p.stat().st_size < 1_000_000 for p in spec.example_photos
    )


def test_jigsaw_templates_have_no_survey_config():
    with pytest.raises(ValueError, match="not a survey template"):
        _ = load_template_registry().get("grass_puzzle").survey


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"kind": "aerial"}, "kind must be one of"),
        ({"kind": "survey", "photo_gsd_m_per_px": 0.005}, "must declare gsd_m_per_px"),
        (
            {"kind": "survey", "gsd_m_per_px": 0.1, "photo_gsd_m_per_px": 0.005,
             "default_rotation": 180},
            "default_rotation must be 0",
        ),
        (
            {"kind": "survey", "gsd_m_per_px": -0.1, "photo_gsd_m_per_px": 0.005},
            "positive finite",
        ),
        (
            {"kind": "survey", "gsd_m_per_px": 0.1,
             "photo_gsd_m_per_px": [0.008, 0.003]},
            "min > max",
        ),
    ],
)  # fmt: skip
def test_registry_validates_survey_entries(tmp_path, entry, message):
    path = _write_registry(tmp_path, {"id": "a", "template_path": "x.png", **entry})
    with pytest.raises(ValueError, match=message):
        load_template_registry(path)


def test_registry_survey_entry_needs_no_grid(tmp_path):
    path = _write_registry(
        tmp_path,
        {
            "id": "a",
            "template_path": "x.png",
            "kind": "survey",
            "gsd_m_per_px": 0.1,
            "photo_gsd_m_per_px": 0.005,
        },
    )
    spec = load_template_registry(path).get("a")
    assert (spec.rows, spec.cols) == (1, 1)
    assert spec.example_photos == ()


def test_registry_subset_keeps_order_and_picks_a_default():
    reg = load_template_registry()
    farm = reg.subset(["santa_farm"])
    assert list(farm.templates) == ["santa_farm"]
    assert farm.default_template_id == "santa_farm"
    # The registry default (the farm) is kept when offered, wherever it is listed.
    assert reg.default_template_id == "santa_farm"
    both = reg.subset(["grass_puzzle", "santa_farm"])
    assert list(both.templates) == ["grass_puzzle", "santa_farm"]
    assert both.default_template_id == "santa_farm"
    puzzles = reg.subset(["maze_puzzle", "grass_puzzle"])
    assert puzzles.default_template_id == "maze_puzzle"
    with pytest.raises(KeyError, match="Unknown template id"):
        reg.subset(["santa_farm", "nope"])


# --- shipped example photos (slow: full-size photos on the real map) -------------- #
def _survey_truth() -> list[dict[str, str]]:
    with SURVEYS_CSV.open(newline="") as f:
        return list(csv.DictReader(f))


def test_surveys_csv_covers_every_shipped_example_photo():
    registry = load_template_registry()
    listed = {(row["template_id"], row["photo"]) for row in _survey_truth()}
    shipped = {
        (spec.template_id, photo.name)
        for spec in registry.templates.values()
        for photo in spec.example_photos
    }
    assert listed == shipped


@pytest.mark.e2e
@pytest.mark.parametrize("row", _survey_truth(), ids=lambda row: row["photo"])
def test_shipped_example_photos_land_on_their_ground_truth(row):
    spec = load_template_registry().get(row["template_id"])
    _, template = prepare_registered_template(spec, rotation=0)
    (photo,) = [p for p in spec.example_photos if p.name == row["photo"]]
    payload = find_photo(load_bgr(str(photo)), template, spec.survey)
    x_m, y_m = survey_position_m(payload, payload.matches[0])
    assert math.dist((x_m, y_m), (float(row["x_m"]), float(row["y_m"]))) < 0.5
    angle_err = (payload.matches[0].angle_deg - float(row["heading_deg"]) + 180) % 360
    assert abs(angle_err - 180) <= 3.0
