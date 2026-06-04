"""Correlation backends (speed primitive; rankings must be identical).

**Wave-0 contract.** A masked NCC-style score map: given a template ``field``, a
piece ``pattern`` and its ``mask``, return a score map over positions. OpenCV is
the reference (HF CPU). Torch is an optional GPU accelerator that must be
**parity-checked** against OpenCV in Wave 2 (same rankings, speed only).
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class CorrelationBackend(Protocol):
    def match(
        self, field: np.ndarray, pattern: np.ndarray, mask: Optional[np.ndarray]
    ) -> np.ndarray:
        """Return an NCC-style score map (float32)."""
        ...


class OpenCVBackend:
    """Reference backend via cv2.matchTemplate (TM_CCORR/CCOEFF + mask).
    TODO(Wave 2)."""

    def match(
        self, field: np.ndarray, pattern: np.ndarray, mask: Optional[np.ndarray]
    ) -> np.ndarray:
        raise NotImplementedError("Wave 2: OpenCVBackend.match")


class TorchBackend:
    """Optional GPU backend (conv-based NCC). Lazy torch import; parity with
    OpenCV is a Wave-2 gate. TODO(Wave 2)."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device

    def match(
        self, field: np.ndarray, pattern: np.ndarray, mask: Optional[np.ndarray]
    ) -> np.ndarray:
        raise NotImplementedError("Wave 2: TorchBackend.match")


def get_backend(name: str, device: Optional[str] = None) -> CorrelationBackend:
    if name == "opencv":
        return OpenCVBackend()
    if name == "torch":
        return TorchBackend(device)
    raise ValueError(f"Unknown backend: {name!r}")
