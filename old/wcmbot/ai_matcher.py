"""
AI-powered feature matching using vismatch models.

This module provides an alternative matching method to template matching,
leveraging deep learning models like SIFT-LightGlue for feature matching.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Heuristic threshold for excellent match confidence.
# Based on empirical observation that SIFT-LightGlue typically produces
# 50+ inlier matches for well-aligned puzzle pieces with sufficient texture.
EXCELLENT_MATCH_INLIERS = 50
_MATCHER_CACHE: Dict[Tuple[str, str], "AIFeatureMatcher"] = {}
_MATCHER_CACHE_LOCK = threading.Lock()


def _is_vismatch_available() -> bool:
    """Check if vismatch is available."""
    try:
        import vismatch  # noqa: F401

        return True
    except ImportError:
        return False


class AIFeatureMatcher:
    """
    AI-powered feature matcher using vismatch models.

    This matcher uses deep learning models to find keypoint correspondences
    between a puzzle piece and template, then estimates the transformation.
    """

    def __init__(self, model_name: str = "sift-lightglue", device: str = "cpu"):
        """
        Initialize the AI feature matcher.

        Args:
            model_name: Name of the vismatch model to use (e.g., "sift-lightglue")
            device: Device to run on ("cpu", "cuda", "mps")
        """
        if not _is_vismatch_available():
            raise ImportError(
                "vismatch is not installed. Install it with: pip install vismatch"
            )

        from vismatch import get_matcher

        self.model_name = model_name
        self.device = device
        self.matcher = get_matcher(model_name, device=device)
        logger.info(f"Initialized AI matcher with {model_name} on {device}")

    def match_piece_to_template(
        self,
        piece_rgb: np.ndarray,
        template_rgb: np.ndarray,
        piece_mask: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Match a puzzle piece to a template using AI feature matching.

        Args:
            piece_rgb: RGB image of the puzzle piece in (H, W, 3) format with values in [0, 255]
            template_rgb: RGB image of the template in (H, W, 3) format with values in [0, 255]
            piece_mask: Optional binary mask of the piece

        Returns:
            Dictionary containing:
                - matched_kpts0: Keypoints in piece
                - matched_kpts1: Keypoints in template
                - inlier_kpts0: Inlier keypoints in piece
                - inlier_kpts1: Inlier keypoints in template
                - num_inliers: Number of inlier matches
                - H: Homography matrix (3x3)
                - score: Match confidence score
        """
        # vismatch expects images in channels-first format (C, H, W) and normalized to [0, 1]
        # Convert from (H, W, 3) uint8 [0, 255] to (3, H, W) float32 [0, 1]
        piece_normalized = piece_rgb.astype(np.float32) / 255.0
        template_normalized = template_rgb.astype(np.float32) / 255.0

        if piece_mask is not None:
            if piece_mask.shape[:2] != piece_rgb.shape[:2]:
                logger.warning(
                    "Ignoring piece_mask with shape %s for piece with shape %s",
                    piece_mask.shape,
                    piece_rgb.shape,
                )
            else:
                if piece_mask.ndim == 3:
                    mask01 = np.any(piece_mask > 0, axis=2).astype(np.float32)
                else:
                    mask01 = (piece_mask > 0).astype(np.float32)
                mask01 = mask01[:, :, np.newaxis]
                # Paint background pixels to white so feature extraction focuses on the piece.
                piece_normalized = piece_normalized * mask01 + (1.0 - mask01)

        piece_chw = np.transpose(piece_normalized, (2, 0, 1))
        template_chw = np.transpose(template_normalized, (2, 0, 1))

        try:
            result = self.matcher(piece_chw, template_chw)
        except Exception as exc:
            logger.warning("AI matcher call failed: %s", exc)
            return {
                "matched_kpts0": np.empty((0, 2), dtype=np.float32),
                "matched_kpts1": np.empty((0, 2), dtype=np.float32),
                "inlier_kpts0": np.empty((0, 2), dtype=np.float32),
                "inlier_kpts1": np.empty((0, 2), dtype=np.float32),
                "num_inliers": 0,
                "H": None,
                "score": 0.0,
            }

        return result

    def estimate_grid_position(
        self,
        piece_rgb: np.ndarray,
        template_rgb: np.ndarray,
        piece_mask: Optional[np.ndarray],
        grid_cols: int,
        grid_rows: int,
        template_shape: Tuple[int, int],
    ) -> List[Dict]:
        """
        Estimate the grid position of a piece using AI matching.

        Args:
            piece_rgb: RGB image of the puzzle piece
            template_rgb: RGB image of the template
            piece_mask: Optional binary mask of the piece
            grid_cols: Number of columns in the puzzle grid
            grid_rows: Number of rows in the puzzle grid
            template_shape: Original template shape (height, width)

        Returns:
            List of match dictionaries sorted by confidence, containing:
                - x, y: Pixel coordinates in template
                - row, col: Grid coordinates
                - score: Match confidence
                - scale: Estimated scale
                - rot: Estimated rotation
        """
        match_result = self.match_piece_to_template(piece_rgb, template_rgb, piece_mask)

        if match_result["num_inliers"] == 0:
            logger.warning("No inlier matches found")
            return []

        # Get homography and inlier keypoints
        H = match_result.get("H")
        if H is None:
            logger.warning("No homography matrix computed")
            return []

        inlier_kpts1 = match_result["inlier_kpts1"]  # keypoints in template

        # Estimate center position in template from inlier correspondences
        # Use median of template keypoint positions as the match location
        if len(inlier_kpts1) > 0:
            center_x = float(np.median(inlier_kpts1[:, 0]))
            center_y = float(np.median(inlier_kpts1[:, 1]))
        else:
            # Fallback: project piece center through homography
            piece_h, piece_w = piece_rgb.shape[:2]
            piece_center = np.array([[piece_w / 2, piece_h / 2, 1.0]])
            template_center = (H @ piece_center.T).T
            template_center = template_center / template_center[0, 2]
            center_x = float(template_center[0, 0])
            center_y = float(template_center[0, 1])

        # Estimate scale and rotation from homography
        # Extract scale and rotation from the top-left 2x2 submatrix
        M = H[:2, :2]
        sx = np.sqrt(M[0, 0] ** 2 + M[1, 0] ** 2)
        sy = np.sqrt(M[0, 1] ** 2 + M[1, 1] ** 2)
        scale = float((sx + sy) / 2)
        rotation_rad = np.arctan2(M[1, 0], M[0, 0])
        rotation_deg = float(np.degrees(rotation_rad))

        # Normalize rotation to [0, 360)
        while rotation_deg < 0:
            rotation_deg += 360
        while rotation_deg >= 360:
            rotation_deg -= 360

        # Snap to nearest 90-degree rotation
        rotation_snapped = int(round(rotation_deg / 90) * 90) % 360

        # Convert pixel position to grid coordinates
        col = int(round(center_x / template_rgb.shape[1] * grid_cols))
        row = int(round(center_y / template_rgb.shape[0] * grid_rows))

        # Clamp to valid grid range
        col = max(0, min(col, grid_cols - 1))
        row = max(0, min(row, grid_rows - 1))

        # Calculate confidence score from number of inliers
        num_inliers = match_result["num_inliers"]
        # Normalize score to [0, 1] range based on empirical threshold
        confidence = min(1.0, num_inliers / EXCELLENT_MATCH_INLIERS)

        # Estimate piece dimensions in template space using homography
        piece_h, piece_w = piece_rgb.shape[:2]
        piece_corners = np.array(
            [
                [0, 0, 1],
                [piece_w, 0, 1],
                [piece_w, piece_h, 1],
                [0, piece_h, 1],
            ],
            dtype=np.float32,
        )

        template_corners = (H @ piece_corners.T).T
        template_corners = template_corners / template_corners[:, 2:3]

        # Calculate bounding box in template
        min_x = float(np.min(template_corners[:, 0]))
        max_x = float(np.max(template_corners[:, 0]))
        min_y = float(np.min(template_corners[:, 1]))
        max_y = float(np.max(template_corners[:, 1]))

        match = {
            "x": center_x,
            "y": center_y,
            "row": row,
            "col": col,
            "score": confidence,
            "scale": scale,
            "rot": rotation_snapped,
            "num_inliers": num_inliers,
            "homography": H,
            "tl": (int(min_x), int(min_y)),
            "br": (int(max_x), int(max_y)),
            "center": (center_x, center_y),
        }

        return [match]


def clear_ai_matcher_cache() -> None:
    """Clear cached AI matcher instances."""
    with _MATCHER_CACHE_LOCK:
        _MATCHER_CACHE.clear()


def _get_cached_ai_matcher(model_name: str, device: str) -> AIFeatureMatcher:
    key = (str(model_name), str(device))
    with _MATCHER_CACHE_LOCK:
        matcher = _MATCHER_CACHE.get(key)
        if matcher is None:
            matcher = AIFeatureMatcher(model_name=model_name, device=device)
            _MATCHER_CACHE[key] = matcher
    return matcher


def find_piece_with_ai_matching(
    piece_rgb: np.ndarray,
    template_rgb: np.ndarray,
    piece_mask: Optional[np.ndarray],
    grid_cols: int,
    grid_rows: int,
    template_shape: Tuple[int, int],
    model_name: str = "sift-lightglue",
    device: str = "cpu",
) -> List[Dict]:
    """
    Find a puzzle piece in a template using AI feature matching.

    This is a convenience function that creates an AIFeatureMatcher and
    performs the matching in one call.

    Args:
        piece_rgb: RGB image of the puzzle piece
        template_rgb: RGB image of the template
        piece_mask: Optional binary mask of the piece
        grid_cols: Number of columns in the puzzle grid
        grid_rows: Number of rows in the puzzle grid
        template_shape: Original template shape (height, width)
        model_name: Name of the vismatch model to use
        device: Device to run on ("cpu", "cuda", "mps")

    Returns:
        List of match dictionaries sorted by confidence
    """
    matcher = _get_cached_ai_matcher(model_name=model_name, device=device)
    return matcher.estimate_grid_position(
        piece_rgb, template_rgb, piece_mask, grid_cols, grid_rows, template_shape
    )
