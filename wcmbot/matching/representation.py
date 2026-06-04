"""Correlation representations (bake-off axis B).

**Wave-0 contract (Wave-2 ships ONE).** An image -> "field" transform used by the
correlation backend. The piece pattern carries its mask so the backend can do
masked NCC.

  - B0 ``binary``      — median-threshold binary (current baseline; anchors gate)
  - B1 ``gray_ccoeff`` — mean-subtracted grayscale (TM_CCOEFF_NORMED), illum-robust
  - B2 ``edge``        — gradient-magnitude / edge correlation, structure-focused
"""

from __future__ import annotations

from typing import Protocol, Tuple, runtime_checkable

import numpy as np


@runtime_checkable
class Representation(Protocol):
    def template_field(self, template_rgb: np.ndarray) -> np.ndarray: ...

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (pattern, mask) ready for the correlation backend."""
        ...


class BinaryRepresentation:
    """B0 — median-threshold binary. TODO(Wave 2)."""

    def template_field(self, template_rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Wave 2: BinaryRepresentation.template_field")

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("Wave 2: BinaryRepresentation.piece_pattern")


class GrayCCoeffRepresentation:
    """B1 — mean-subtracted grayscale. TODO(Wave 2)."""

    def template_field(self, template_rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Wave 2: GrayCCoeffRepresentation.template_field")

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("Wave 2: GrayCCoeffRepresentation.piece_pattern")


class EdgeRepresentation:
    """B2 — gradient-magnitude / edge correlation. TODO(Wave 2)."""

    def template_field(self, template_rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Wave 2: EdgeRepresentation.template_field")

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError("Wave 2: EdgeRepresentation.piece_pattern")


_REGISTRY = {
    "binary": BinaryRepresentation,
    "gray_ccoeff": GrayCCoeffRepresentation,
    "edge": EdgeRepresentation,
}


def get_representation(name: str) -> Representation:
    try:
        return _REGISTRY[name]()
    except KeyError as exc:
        raise ValueError(f"Unknown representation: {name!r}") from exc
