"""Correlation backends (speed primitive; rankings must be identical).

A CCORR_NORMED score map: given a template ``field`` and a finalized piece
``pattern`` (already masked by its representation — zeros outside the mask),
return the score over every position. OpenCV is the reference (HF Spaces CPU
is the deployment floor). Torch is an optional GPU accelerator that is
parity-checked against OpenCV in Wave 2 (identical rankings, speed only).

The masking semantics: the pattern is *zeroed* outside the mask before
TM_CCORR_NORMED (so the pattern's norm only counts mask pixels, while the
field's norm covers the full window). The frozen ``baseline.csv`` anchor
scores assume these semantics — switching to mask-aware normalization (a
measured Wave-2 dead end anyway) would change every magnitude and require a
deliberate ``--freeze-baseline`` re-anchor.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import cv2
import numpy as np


@runtime_checkable
class CorrelationBackend(Protocol):
    def match(self, field: np.ndarray, pattern: np.ndarray) -> np.ndarray:
        """Return the CCORR_NORMED score map (float32, shape
        ``(Hf - Hp + 1, Wf - Wp + 1)``)."""
        ...


class OpenCVBackend:
    """Reference backend via ``cv2.matchTemplate`` (TM_CCORR_NORMED)."""

    def match(self, field: np.ndarray, pattern: np.ndarray) -> np.ndarray:
        return cv2.matchTemplate(
            field.astype(np.float32), pattern.astype(np.float32), cv2.TM_CCORR_NORMED
        )


class TorchBackend:
    """Optional GPU backend: conv2d-based CCORR_NORMED.

    ``res = conv(F, P) / sqrt(conv(F², 1) · Σ P²)`` — the same quantity
    ``cv2.matchTemplate`` computes. Torch is imported lazily; selecting this
    backend without torch installed raises (config-time choice, never a
    runtime fallback).

    The engine's whole fields (full + coarse pyramid level) are cached
    on-device per backend instance — one backend lives inside one engine, so
    the cache is bounded at those two entries; small full-res ROI views
    (below ``_CACHE_MIN_PX``) upload per call, which is noise at their size.
    Honesty note (Wave 2.5): torch is currently NOT a speed path —
    OpenCV-on-CPU is both the reference and the fast path; this backend is
    the parity-checked GPU seam. Batched candidate evaluation and
    pinned-memory transfers are deliberately deferred until a GPU deployment
    exists to measure on."""

    # Cache only template-scale arrays: the engine's two fields qualify,
    # per-call ROI views (tiny, ephemeral) never enter the cache.
    _CACHE_MIN_PX = 250_000

    def __init__(self, device: str | None = None) -> None:
        self.device = device
        self._resolved: str | None = None
        # id(field) -> (field strong-ref, f tensor, f*f tensor). The strong
        # ref makes the identity key aliasing-safe (an id can only be reused
        # after the ref dies, and then the `is` check misses, not aliases).
        # Concurrent inserts from the threaded search race benignly: both
        # tensors are correct, last write wins.
        self._field_cache: dict[int, tuple] = {}

    def _torch(self):
        try:
            import torch  # noqa: PLC0415 - lazy optional dependency
        except ImportError as exc:  # pragma: no cover - exercised without torch
            raise RuntimeError(
                "torch is not installed; install the optional 'torch' extra or "
                "select backend='opencv'."
            ) from exc
        return torch

    def _resolve_device(self, torch) -> str:
        if self._resolved is None:
            if self.device:
                self._resolved = self.device
            elif torch.cuda.is_available():
                self._resolved = "cuda"
            elif torch.backends.mps.is_available():
                self._resolved = "mps"
            else:
                self._resolved = "cpu"
        return self._resolved

    def _field_tensors(self, torch, device: str, field: np.ndarray):
        """(f, f*f) on-device, cached for template-scale fields."""
        hit = self._field_cache.get(id(field))
        if hit is not None and hit[0] is field:
            return hit[1], hit[2]
        field_array = np.ascontiguousarray(field, dtype=np.float32)
        if not field_array.flags.writeable:
            # torch.from_numpy requires writable storage even though matching
            # treats the cached field as read-only.
            field_array = field_array.copy()
        f = torch.from_numpy(field_array)
        f = f.to(device)[None, None]
        ff = f * f
        if field.size >= self._CACHE_MIN_PX:
            self._field_cache[id(field)] = (field, f, ff)
        return f, ff

    def match(self, field: np.ndarray, pattern: np.ndarray) -> np.ndarray:
        torch = self._torch()
        device = self._resolve_device(torch)
        with torch.no_grad():
            f, ff = self._field_tensors(torch, device, field)
            p = torch.from_numpy(np.ascontiguousarray(pattern, dtype=np.float32))
            p = p.to(device)[None, None]
            num = torch.nn.functional.conv2d(f, p)
            f_sq = torch.nn.functional.conv2d(ff, torch.ones_like(p))
            denom = torch.sqrt(f_sq.clamp_min(0) * float((p * p).sum()))
            res = num / denom.clamp_min(1e-12)
            return res[0, 0].cpu().numpy()


def get_backend(name: str, device: str | None = None) -> CorrelationBackend:
    if name == "opencv":
        return OpenCVBackend()
    if name == "torch":
        return TorchBackend(device)
    raise ValueError(f"Unknown backend: {name!r}")
