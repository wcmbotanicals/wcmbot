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
from ..normalize import PieceNorm
from ..payload import Match, PreparedTemplate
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
    """An engine is constructed with the :class:`~wcmbot.payload.PreparedTemplate`
    it matches against (see :func:`get_engine`): it owns the template-side
    correlation **field** (built once from ``template.rgb`` via its
    ``Representation``) and keeps ``template.grid`` for D-axis scoring, so
    ``search`` takes only piece-side inputs. A future ``AIEngine`` implements this
    same protocol."""

    def search(
        self,
        piece_rgb: np.ndarray,
        piece_mask: np.ndarray,
        norm: PieceNorm,
        cfg: MatcherConfig,
    ) -> list[Match]:
        """Return ranked placement candidates (best first)."""
        ...


def get_engine(cfg: MatcherConfig, template: PreparedTemplate) -> MatchEngine:
    """Resolve the engine for ``cfg.engine`` (e.g. 'classical', later 'ai'),
    constructed with the prepared template — the engine builds its correlation
    field once from ``template.rgb`` and keeps ``template.grid``. ``find_piece``
    builds ``template`` via :func:`pipeline.prepare_template` and passes it here."""
    raise NotImplementedError("Wave 2: get_engine")
