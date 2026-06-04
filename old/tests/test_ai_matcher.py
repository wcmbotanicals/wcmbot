"""Tests for AI-based feature matching using vismatch."""

import os
import sys
import types

import cv2
import numpy as np
import pytest

from wcmbot.matcher import (
    MatcherConfig,
    _match_piece_bgr_against_template,
    _resolve_ai_device,
    build_matcher_config,
    find_piece_in_template,
)
from wcmbot.template_settings import load_template_registry

# Try to import AI matcher components
try:
    from wcmbot.ai_matcher import (
        AIFeatureMatcher,
        _is_vismatch_available,
        clear_ai_matcher_cache,
        find_piece_with_ai_matching,
    )

    AI_MATCHER_AVAILABLE = _is_vismatch_available()
except ImportError:
    AIFeatureMatcher = None
    clear_ai_matcher_cache = None
    AI_MATCHER_AVAILABLE = False


HERE = os.path.dirname(__file__)
TEMPLATE_REGISTRY = load_template_registry()
SAMPLE_SPEC = TEMPLATE_REGISTRY.get("sample_puzzle")
SAMPLE_TEMPLATE_PATH = os.fspath(SAMPLE_SPEC.template_path)
SAMPLE_PIECES_DIR = (
    os.fspath(SAMPLE_SPEC.piece_dirs[0])
    if SAMPLE_SPEC.piece_dirs
    else os.path.join(HERE, "..", "media", "pieces", "sample_puzzle")
)

# Known correct placements from test_matcher_functional.py
# Used to verify AI matching produces accurate locations
# Format: (filename, knobs_x, knobs_y, rotation, expected_row, expected_col)
KNOWN_CORRECT_PIECE_PLACEMENTS = [
    ("piece_1.jpg", 0, 0, 90, 7, 25),
    ("piece_2.jpg", 2, 2, 0, 11, 20),
    ("piece_3.jpg", 2, 2, 90, 15, 12),
    ("piece_4.jpg", 1, 1, 0, 13, 27),
    ("piece_5.jpg", 0, 2, 180, 11, 6),
]


def test_ai_matcher_applies_piece_mask(monkeypatch):
    """Mask pixels outside the piece should be painted white before matching."""
    assert AIFeatureMatcher is not None

    captured = {}

    class DummyMatcher:
        def __call__(self, img0, img1):
            captured["img0"] = img0
            captured["img1"] = img1
            return {"num_inliers": 0, "H": None}

    fake_vismatch = types.SimpleNamespace(
        get_matcher=lambda _name, device="cpu": DummyMatcher()
    )
    monkeypatch.setitem(sys.modules, "vismatch", fake_vismatch)

    matcher = AIFeatureMatcher(model_name="sift-lightglue", device="cpu")

    piece_rgb = np.array(
        [
            [[10, 20, 30], [40, 50, 60]],
            [[70, 80, 90], [100, 110, 120]],
        ],
        dtype=np.uint8,
    )
    template_rgb = np.full((2, 2, 3), 127, dtype=np.uint8)
    piece_mask = np.array([[1, 0], [0, 1]], dtype=np.uint8)

    matcher.match_piece_to_template(piece_rgb, template_rgb, piece_mask)

    piece_sent = np.transpose(captured["img0"], (1, 2, 0))
    expected_fg = piece_rgb.astype(np.float32) / 255.0

    assert np.allclose(piece_sent[0, 0], expected_fg[0, 0])
    assert np.allclose(piece_sent[1, 1], expected_fg[1, 1])
    assert np.allclose(piece_sent[0, 1], 1.0)
    assert np.allclose(piece_sent[1, 0], 1.0)


def test_resolve_ai_device_uses_backend_for_torch(monkeypatch):
    config = MatcherConfig(use_torch=True, ai_device=None)
    monkeypatch.setattr("wcmbot.matcher._torch_available", lambda: True)
    monkeypatch.setattr("wcmbot.matcher._default_torch_device", lambda: "mps")
    assert _resolve_ai_device(config) == "mps"


def test_resolve_ai_device_prefers_override():
    config = MatcherConfig(use_torch=True, ai_device="cuda:1")
    assert _resolve_ai_device(config) == "cuda:1"


def test_resolve_ai_device_falls_back_to_cpu(monkeypatch):
    config = MatcherConfig(use_torch=True, ai_device=None)
    monkeypatch.setattr("wcmbot.matcher._torch_available", lambda: False)
    assert _resolve_ai_device(config) == "cpu"


def test_find_piece_with_ai_matching_caches_matcher_instances(monkeypatch):
    assert clear_ai_matcher_cache is not None

    init_calls = []

    class DummyMatcher:
        def __init__(self, model_name="sift-lightglue", device="cpu"):
            init_calls.append((model_name, device))

        def estimate_grid_position(
            self,
            piece_rgb,
            template_rgb,
            piece_mask,
            grid_cols,
            grid_rows,
            template_shape,
        ):
            return []

    monkeypatch.setattr("wcmbot.ai_matcher.AIFeatureMatcher", DummyMatcher)
    clear_ai_matcher_cache()

    piece = np.zeros((8, 8, 3), dtype=np.uint8)
    template = np.zeros((16, 16, 3), dtype=np.uint8)

    find_piece_with_ai_matching(
        piece,
        template,
        None,
        grid_cols=36,
        grid_rows=28,
        template_shape=(16, 16),
        model_name="sift-lightglue",
        device="cpu",
    )
    find_piece_with_ai_matching(
        piece,
        template,
        None,
        grid_cols=36,
        grid_rows=28,
        template_shape=(16, 16),
        model_name="sift-lightglue",
        device="cpu",
    )
    find_piece_with_ai_matching(
        piece,
        template,
        None,
        grid_cols=36,
        grid_rows=28,
        template_shape=(16, 16),
        model_name="loftr",
        device="cpu",
    )

    assert init_calls == [("sift-lightglue", "cpu"), ("loftr", "cpu")]


def _synthetic_piece_and_template():
    piece = np.full((120, 120, 3), 255, dtype=np.uint8)
    piece[30:90, 35:85] = (40, 60, 200)  # distinguishable foreground

    template_rgb = np.full((240, 240, 3), 200, dtype=np.uint8)
    template_bin = np.ones((240, 240), dtype=np.uint8)
    return piece, template_rgb, template_bin


def _fake_ai_match_result():
    return [
        {
            "x": 120.0,
            "y": 120.0,
            "row": 14,
            "col": 18,
            "score": 0.9,
            "scale": 1.0,
            "rot": 0,
            "num_inliers": 42,
            "tl": (90, 90),
            "br": (150, 150),
            "center": (120.0, 120.0),
        }
    ]


def test_ai_piece_strategy_full_masked_uses_full_image(monkeypatch):
    captured = {}

    def _fake_find_piece_with_ai_matching(
        piece_rgb,
        template_rgb,
        piece_mask,
        grid_cols,
        grid_rows,
        template_shape,
        model_name="sift-lightglue",
        device="cpu",
    ):
        captured["piece_rgb"] = piece_rgb.copy()
        captured["piece_mask"] = piece_mask.copy()
        return _fake_ai_match_result()

    monkeypatch.setattr(
        "wcmbot.ai_matcher.find_piece_with_ai_matching",
        _fake_find_piece_with_ai_matching,
    )

    piece_bgr, template_rgb, template_bin = _synthetic_piece_and_template()
    config = build_matcher_config(
        overrides={
            "use_ai_matching": True,
            "ai_piece_strategy": "full_masked",
            "mask_mode": "white_bg",
        }
    )

    payload = _match_piece_bgr_against_template(
        piece_bgr,
        template_rgb,
        template_bin,
        config,
        knobs_x=0,
        knobs_y=0,
        auto_align=False,
        infer_knobs=False,
    )

    assert payload.matches
    # Full strategy uses the padded full piece, not the cropped piece.
    assert captured["piece_rgb"].shape[0] > piece_bgr.shape[0]
    assert captured["piece_rgb"].shape[1] > piece_bgr.shape[1]
    assert captured["piece_rgb"].shape[:2] == captured["piece_mask"].shape[:2]

    # Masked strategy should paint non-piece pixels to white.
    bg_pixels = captured["piece_mask"] <= 0
    assert np.any(bg_pixels)
    assert np.all(captured["piece_rgb"][bg_pixels] == 255)


def test_ai_piece_strategy_crop_uses_cropped_piece(monkeypatch):
    captured = {}

    def _fake_find_piece_with_ai_matching(
        piece_rgb,
        template_rgb,
        piece_mask,
        grid_cols,
        grid_rows,
        template_shape,
        model_name="sift-lightglue",
        device="cpu",
    ):
        captured["piece_rgb"] = piece_rgb.copy()
        captured["piece_mask"] = piece_mask.copy()
        return _fake_ai_match_result()

    monkeypatch.setattr(
        "wcmbot.ai_matcher.find_piece_with_ai_matching",
        _fake_find_piece_with_ai_matching,
    )

    piece_bgr, template_rgb, template_bin = _synthetic_piece_and_template()
    config = build_matcher_config(
        overrides={
            "use_ai_matching": True,
            "ai_piece_strategy": "crop",
            "mask_mode": "white_bg",
        }
    )

    payload = _match_piece_bgr_against_template(
        piece_bgr,
        template_rgb,
        template_bin,
        config,
        knobs_x=0,
        knobs_y=0,
        auto_align=False,
        infer_knobs=False,
    )

    assert payload.matches
    # Crop strategy should be tighter than the padded source dimensions.
    assert captured["piece_rgb"].shape[0] < piece_bgr.shape[0] + 20
    assert captured["piece_rgb"].shape[1] < piece_bgr.shape[1] + 20
    assert captured["piece_rgb"].shape[:2] == captured["piece_mask"].shape[:2]


@pytest.mark.skipif(not AI_MATCHER_AVAILABLE, reason="vismatch not installed")
def test_ai_matcher_import():
    """Test that AI matcher can be imported."""
    from wcmbot.ai_matcher import AIFeatureMatcher

    assert AIFeatureMatcher is not None


@pytest.mark.skipif(not AI_MATCHER_AVAILABLE, reason="vismatch not installed")
def test_ai_matcher_initialization():
    """Test that AI matcher can be initialized."""
    matcher = AIFeatureMatcher(model_name="sift-lightglue", device="cpu")
    assert matcher is not None
    assert matcher.model_name == "sift-lightglue"
    assert matcher.device == "cpu"


@pytest.mark.skipif(not AI_MATCHER_AVAILABLE, reason="vismatch not installed")
def test_ai_matcher_basic_matching():
    """Test basic AI matching with a simple piece."""
    # Load a sample piece and template
    piece_path = os.path.join(SAMPLE_PIECES_DIR, "piece_1.jpg")
    piece_bgr = cv2.imread(piece_path)
    assert piece_bgr is not None, f"Failed to load piece: {piece_path}"

    template_bgr = cv2.imread(SAMPLE_TEMPLATE_PATH)
    assert template_bgr is not None, f"Failed to load template: {SAMPLE_TEMPLATE_PATH}"

    # Convert to RGB
    piece_rgb = cv2.cvtColor(piece_bgr, cv2.COLOR_BGR2RGB)
    template_rgb = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2RGB)

    # Initialize matcher
    matcher = AIFeatureMatcher(model_name="sift-lightglue", device="cpu")

    # Perform matching
    result = matcher.match_piece_to_template(piece_rgb, template_rgb, None)

    # Check that we got some matches
    assert "num_inliers" in result
    assert result["num_inliers"] >= 0


@pytest.mark.skipif(not AI_MATCHER_AVAILABLE, reason="vismatch not installed")
def test_find_piece_with_ai_matching():
    """Test the convenience function for AI matching."""
    # Load a sample piece and template
    piece_path = os.path.join(SAMPLE_PIECES_DIR, "piece_1.jpg")
    piece_bgr = cv2.imread(piece_path)
    assert piece_bgr is not None

    template_bgr = cv2.imread(SAMPLE_TEMPLATE_PATH)
    assert template_bgr is not None

    # Convert to RGB
    piece_rgb = cv2.cvtColor(piece_bgr, cv2.COLOR_BGR2RGB)
    template_rgb = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2RGB)

    # Use the convenience function
    matches = find_piece_with_ai_matching(
        piece_rgb,
        template_rgb,
        None,
        grid_cols=36,
        grid_rows=28,
        template_shape=template_bgr.shape[:2],
        model_name="sift-lightglue",
        device="cpu",
    )

    # Should return a list of matches
    assert isinstance(matches, list)

    # If we got matches, check their structure
    if matches:
        match = matches[0]
        assert "x" in match
        assert "y" in match
        assert "row" in match
        assert "col" in match
        assert "score" in match
        assert "scale" in match
        assert "rot" in match


@pytest.mark.skipif(not AI_MATCHER_AVAILABLE, reason="vismatch not installed")
@pytest.mark.parametrize(
    "piece_filename,knobs_x,knobs_y,expected_rot,expected_row,expected_col",
    KNOWN_CORRECT_PIECE_PLACEMENTS,
)
def test_ai_matching_finds_correct_locations(
    piece_filename, knobs_x, knobs_y, expected_rot, expected_row, expected_col
):
    """Test that AI matching produces correct piece locations."""
    piece_path = os.path.join(SAMPLE_PIECES_DIR, piece_filename)

    # Create config with AI matching enabled
    config = build_matcher_config(
        overrides={
            "use_ai_matching": True,
            "ai_model": "sift-lightglue",
            "ai_device": "cpu",
        }
    )

    # Run the matcher
    payload = find_piece_in_template(
        piece_path,
        SAMPLE_TEMPLATE_PATH,
        knobs_x=knobs_x,
        knobs_y=knobs_y,
        auto_align=False,
        infer_knobs=False,
        matcher_config=config,
    )

    # Check that we got a valid payload
    assert payload is not None
    assert payload.matches is not None
    assert len(payload.matches) > 0

    # Check the top match location
    match = payload.matches[0]
    assert "row" in match
    assert "col" in match
    assert "rot" in match

    # Verify the location is correct with tolerance for AI matching imprecision
    # AI feature matching is less precise than template matching due to:
    # - Keypoint localization uncertainty
    # - Homography estimation from discrete point correspondences
    # - Potential for outliers in the inlier set
    # Tolerance values determined empirically: 2 cells (~5% of grid), 45° (half quadrant)
    row_diff = abs(match["row"] - expected_row)
    col_diff = abs(match["col"] - expected_col)

    # Allow up to 2 cells difference for AI matching
    assert row_diff <= 2, f"Row mismatch: got {match['row']}, expected {expected_row}"
    assert col_diff <= 2, f"Col mismatch: got {match['col']}, expected {expected_col}"

    # Check rotation - should be within 45 degrees or at the same quadrant
    rot_diff = abs(match["rot"] - expected_rot)
    # Normalize to [0, 360)
    if rot_diff > 180:
        rot_diff = 360 - rot_diff
    assert rot_diff <= 45, (
        f"Rotation mismatch: got {match['rot']}°, expected {expected_rot}°"
    )


@pytest.mark.skipif(not AI_MATCHER_AVAILABLE, reason="vismatch not installed")
def test_matcher_with_ai_config():
    """Test that the main matcher can use AI matching when configured."""
    piece_path = os.path.join(SAMPLE_PIECES_DIR, "piece_1.jpg")

    # Create config with AI matching enabled
    config = build_matcher_config(
        overrides={
            "use_ai_matching": True,
            "ai_model": "sift-lightglue",
            "ai_device": "cpu",
        }
    )

    # Run the matcher
    payload = find_piece_in_template(
        piece_path,
        SAMPLE_TEMPLATE_PATH,
        knobs_x=0,
        knobs_y=0,
        auto_align=False,
        infer_knobs=True,
        matcher_config=config,
    )

    # Check that we got a valid payload
    assert payload is not None
    assert payload.matches is not None
    assert len(payload.matches) > 0

    # Check match structure
    match = payload.matches[0]
    assert "score" in match
    assert "row" in match
    assert "col" in match


def test_matcher_without_ai_still_works():
    """Test that the matcher still works without AI matching."""
    piece_path = os.path.join(SAMPLE_PIECES_DIR, "piece_1.jpg")

    # Create config with AI matching disabled (default)
    config = build_matcher_config()

    # Run the matcher
    payload = find_piece_in_template(
        piece_path,
        SAMPLE_TEMPLATE_PATH,
        knobs_x=0,
        knobs_y=0,
        auto_align=False,
        infer_knobs=True,
        matcher_config=config,
    )

    # Check that we got a valid payload
    assert payload is not None
    assert payload.matches is not None
    assert len(payload.matches) > 0


@pytest.mark.skipif(not AI_MATCHER_AVAILABLE, reason="vismatch not installed")
def test_ai_matcher_raises_on_no_matches():
    """Test that AI matcher raises an error when it finds no matches."""
    # Create a blank piece that won't match anything
    piece_blank = np.ones((100, 100, 3), dtype=np.uint8) * 128
    template_bgr = cv2.imread(SAMPLE_TEMPLATE_PATH)
    template_rgb = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2RGB)

    # Try AI matching (should find no matches and return empty list)
    matches = find_piece_with_ai_matching(
        piece_blank,
        template_rgb,
        None,
        grid_cols=36,
        grid_rows=28,
        template_shape=template_bgr.shape[:2],
        model_name="sift-lightglue",
        device="cpu",
    )

    # Should return empty list
    assert isinstance(matches, list)
    assert len(matches) == 0
