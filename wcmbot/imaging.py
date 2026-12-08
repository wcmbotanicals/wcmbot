"""Low-level image IO and geometry helpers (NumPy/OpenCV only, UI-agnostic).

Small, dependency-free primitives shared across the pipeline. No matching logic
lives here.
"""

from __future__ import annotations

import math
import os

import cv2
import numpy as np
import pillow_heif


def is_heif(path: str) -> bool:
    """Whether ``path`` is a HEIC/HEIF image (iPhone photos), recognised by its
    container signature rather than its extension."""
    return pillow_heif.is_supported(path)


def load_bgr(path: str) -> np.ndarray:
    """Load an image as BGR uint8, raising on failure.

    HEIC/HEIF (:func:`is_heif`) decodes via pillow-heif — OpenCV has no HEIF
    codec — with the container's rotate/mirror transforms applied by libheif,
    as ``cv2.imread`` applies a JPEG's EXIF orientation."""
    if not os.path.exists(path):
        raise RuntimeError(f"Failed to load image: {path}")
    if is_heif(path):
        # np.array copies: the decoder's buffer is read-only.
        return to_bgr(np.array(pillow_heif.open_heif(path, bgr_mode=True)))
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to load image: {path}")
    return img


def load_photo(path: str) -> np.ndarray:
    """Load a survey photo: BGR uint8 as :func:`load_bgr`, or BGRA when the file has
    a transparent part (a PNG or WebP alpha channel), which shapes the photo."""
    img = load_bgr(path)
    if is_heif(path):
        return img
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
        return img
    if raw.shape[:2] != img.shape[:2]:
        raise RuntimeError(f"Alpha channel does not match the image: {path}")
    alpha = raw[..., 3]
    if alpha.dtype == np.uint16:
        alpha = (alpha // 257).astype(np.uint8)
    if alpha.min() == 255:
        return img
    return np.dstack([img, alpha])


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
    """Rotate by a multiple of 90° (0/90/180/270) with no interpolation loss.

    Positive rotation is **clockwise**, matching :func:`rotate_expand_matrix` —
    one sign convention across the imaging helpers."""
    rotation = int(rotation) % 360
    if rotation == 0:
        return img
    if rotation not in (90, 180, 270):
        raise ValueError(f"rotation must be a multiple of 90, got {rotation}")
    k = -(rotation // 90)  # np.rot90 turns CCW, so negate for clockwise
    return np.ascontiguousarray(np.rot90(img, k=k))


def rotate_expand_matrix(
    shape_hw: tuple[int, int], angle_deg: float
) -> tuple[np.ndarray, tuple[int, int]]:
    """Affine matrix + output ``(width, height)`` for an arbitrary-angle
    rotation about the centre with the canvas expanded to avoid clipping.
    Returned as a matrix (fed to ``cv2.warpAffine``) rather than a warped image
    so callers can push *images and points* through the exact same transform —
    the pipeline's deskew leveling warps the piece, its mask, and the
    normalizer's core corners with one matrix. Positive ``angle_deg`` is
    clockwise (the one sign convention, with :func:`rotate_quadrant`)."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    # Rotate about the midpoint of the corner pixel centres, then align that
    # point with the expanded canvas's pixel-centre midpoint. Using (w/2,
    # h/2) introduces an angle-dependent half-pixel translation.
    center_x, center_y = (w - 1) / 2, (h - 1) / 2
    M = cv2.getRotationMatrix2D((center_x, center_y), -float(angle_deg), 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    # Flooring clips sub-pixel corners (e.g. a 10x10 square at 45°). Round the
    # continuous rotated extent outward instead.
    nw = math.ceil(h * sin + w * cos)
    nh = math.ceil(h * cos + w * sin)
    M[0, 2] += (nw - 1) / 2 - center_x
    M[1, 2] += (nh - 1) / 2 - center_y
    return M, (nw, nh)


def transform_points(points: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine matrix to an (N, 2) array of (x, y) points."""
    pts = np.asarray(points, dtype=np.float64)
    return pts @ M[:, :2].T + M[:, 2]


def pad(
    img: np.ndarray,
    top: int,
    bottom: int,
    left: int,
    right: int,
    *,
    value: int | tuple[int, int, int] = 0,
) -> np.ndarray:
    return cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=value
    )


def resize(
    img: np.ndarray, size_wh: tuple[int, int], *, interpolation: int | None = None
) -> np.ndarray:
    """Resize to ``(width, height)``. Default interpolation picks AREA for
    shrink, LINEAR for grow."""
    w, h = int(size_wh[0]), int(size_wh[1])
    if interpolation is None:
        cur_h, cur_w = img.shape[:2]
        interpolation = cv2.INTER_AREA if (w < cur_w or h < cur_h) else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interpolation)


def limit_pixels(img: np.ndarray, max_px: int | None) -> np.ndarray:
    """Downscale (aspect kept, INTER_AREA) so ``h * w <= max_px``; returned
    unchanged when already within the cap or when ``max_px`` is None."""
    if max_px is None:
        return img
    h, w = img.shape[:2]
    if h * w <= max_px:
        return img
    s = math.sqrt(max_px / (h * w))
    return resize(img, (max(1, int(w * s)), max(1, int(h * s))))


def crop_border(img: np.ndarray, crop_x: int, crop_y: int) -> np.ndarray:
    """Symmetric border crop: drop ``crop_x`` px from the left & right and
    ``crop_y`` px from the top & bottom.

    Used to strip a template's non-puzzle margin **once at load** so the puzzle
    grid tiles the cropped image exactly. Because the whole pipeline then runs on
    the cropped array, the correlation field, stored RGB, and overlays all see
    only the puzzle — the crop does not need to thread downstream as a parameter.
    """
    crop_x, crop_y = int(crop_x), int(crop_y)
    if crop_x < 0 or crop_y < 0:
        raise ValueError("crop_x and crop_y must be non-negative")
    if crop_x == 0 and crop_y == 0:
        return img
    h, w = img.shape[:2]
    if crop_x * 2 >= w or crop_y * 2 >= h:
        raise ValueError(
            f"Border crop too large for {w}x{h}: crop_x={crop_x} crop_y={crop_y}"
        )
    return img[crop_y : h - crop_y, crop_x : w - crop_x]
