from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def write_heic():
    """Encode a BGR array as a HEIC file (lossy, like an iPhone photo); the
    repo ships no HEIC fixture, so tests build theirs from real JPEGs."""

    def write(path: Path, image_bgr: np.ndarray) -> Path:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        size = (rgb.shape[1], rgb.shape[0])
        pillow_heif.from_bytes(mode="RGB", size=size, data=rgb.tobytes()).save(
            path, quality=90
        )
        return path

    return write
