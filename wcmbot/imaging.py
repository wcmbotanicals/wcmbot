"""Low-level image IO and geometry helpers (NumPy/OpenCV only, UI-agnostic).

Small, dependency-free primitives shared across the pipeline. No matching logic
lives here.
"""

from __future__ import annotations

import os
from typing import Tuple

import cv2
import numpy as np


def load_bgr(path: str) -> np.ndarray:
    """Load an image as BGR uint8, raising on failure."""
    if not os.path.exists(path):
        raise RuntimeError(f"Failed to load image: {path}")
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to load image: {path}")
    return img


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Coerce a grayscale / BGRA / BGR array to 3-channel BGR."""
    if img is None:
        raise ValueError("image must be a numpy array")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def rotate_quadrant(img: np.ndarray, rotation: int) -> np.ndarray:
    """Rotate by a multiple of 90° (0/90/180/270) with no interpolation loss."""
    rotation = int(rotation) % 360
    if rotation == 0:
        return img
    if rotation not in (90, 180, 270):
        raise ValueError(f"rotation must be a multiple of 90, got {rotation}")
    k = rotation // 90  # counter-clockwise turns for np.rot90
    return np.ascontiguousarray(np.rot90(img, k=k))


def rotate_expand(
    img: np.ndarray,
    angle_deg: float,
    *,
    interpolation: int = cv2.INTER_LINEAR,
    border_value: int | Tuple[int, int, int] = 0,
) -> np.ndarray:
    """Rotate around the centre by an arbitrary angle, expanding the canvas to
    avoid clipping. Positive ``angle_deg`` is clockwise."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -float(angle_deg), 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    nw = int(h * sin + w * cos)
    nh = int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(
        img,
        M,
        (nw, nh),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def pad(
    img: np.ndarray,
    top: int,
    bottom: int,
    left: int,
    right: int,
    *,
    value: int | Tuple[int, int, int] = 0,
) -> np.ndarray:
    return cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=value
    )


def resize(
    img: np.ndarray, size_wh: Tuple[int, int], *, interpolation: int | None = None
) -> np.ndarray:
    """Resize to ``(width, height)``. Default interpolation picks AREA for
    shrink, LINEAR for grow."""
    w, h = int(size_wh[0]), int(size_wh[1])
    if interpolation is None:
        cur_h, cur_w = img.shape[:2]
        interpolation = cv2.INTER_AREA if (w < cur_w or h < cur_h) else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interpolation)
