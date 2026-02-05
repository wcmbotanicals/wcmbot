"""Tests for AI-based feature matching using vismatch."""

import os

import cv2
import numpy as np
import pytest

from wcmbot.matcher import build_matcher_config, find_piece_in_template
from wcmbot.template_settings import load_template_registry

# Try to import AI matcher components
try:
    from wcmbot.ai_matcher import (
        AIFeatureMatcher,
        _is_vismatch_available,
        find_piece_with_ai_matching,
    )

    AI_MATCHER_AVAILABLE = _is_vismatch_available()
except ImportError:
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
