"""Matching engine: representation + correlation backend + search.

**Wave-0 contract (Wave-2 bake-off picks the single winning combo, deletes the
losers).** The ``MatchEngine`` protocol ties a ``Representation`` (image -> field)
to a ``CorrelationBackend`` (field, pattern, mask -> score map) and a search
strategy. A future ``AIEngine`` (feature matching) implements the same protocol
so it can be reintroduced without touching ``pipeline.py``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from ..config import MatcherConfig
from ..geometry import GridRegistration
from ..normalize import PieceNorm
from ..payload import Match
from .backend import CorrelationBackend, OpenCVBackend, TorchBackend
from .representation import Representation, get_representation

__all__ = [
    "MatchEngine",
    "Representation",
    "get_representation",
    "CorrelationBackend",
    "OpenCVBackend",
    "TorchBackend",
    "get_engine",
]


@runtime_checkable
class MatchEngine(Protocol):
    """An engine is constructed with its :class:`~wcmbot.geometry.GridRegistration`
    (it needs grid geometry for D-axis scoring), so ``search`` does not take one —
    see :func:`get_engine`. A future ``AIEngine`` implements this same protocol."""

    def search(
        self,
        template_field: np.ndarray,
        piece_rgb: np.ndarray,
        piece_mask: np.ndarray,
        norm: PieceNorm,
        cfg: MatcherConfig,
    ) -> list[Match]:
        """Return ranked placement candidates (best first)."""
        ...


def get_engine(cfg: MatcherConfig, grid: GridRegistration) -> MatchEngine:
    """Resolve the engine for ``cfg.engine`` (e.g. 'classical', later 'ai'),
    constructed with the template's grid registration. ``pipeline`` builds
    ``grid`` via :func:`geometry.register_grid` and passes it here."""
    raise NotImplementedError("Wave 2: get_engine")
