"""Matching engine: representation + correlation backend + search.

The ``MatchEngine`` protocol ties the committed ``BinaryRepresentation``
(image -> field) to a ``CorrelationBackend`` (field, pattern -> score map)
and the soft-prior search. An engine is constructed with the
:class:`~wcmbot.payload.PreparedTemplate` it matches against (see
:func:`get_engine`): it builds the template-side correlation **field** once
and keeps ``template.grid`` for grid scoring, so ``search`` takes only
piece-side inputs. A future ``AIEngine`` (feature matching) implements the
same protocol so it can be reintroduced without touching ``pipeline.py``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable
from weakref import WeakKeyDictionary

import numpy as np

from ..config import MatcherConfig
from ..normalize import PieceNorm
from ..payload import Match, PreparedTemplate
from .backend import CorrelationBackend, OpenCVBackend, TorchBackend, get_backend
from .representation import BinaryRepresentation
from .search import ClassicalEngine

__all__ = [
    "MatchEngine",
    "ClassicalEngine",
    "BinaryRepresentation",
    "CorrelationBackend",
    "OpenCVBackend",
    "TorchBackend",
    "get_backend",
    "get_engine",
]


@runtime_checkable
class MatchEngine(Protocol):
    """See module docstring. ``field`` is the engine's template-side
    correlation field (opaque to viz); ``piece_pattern`` is the piece-side
    imagery (pattern, mask) — exposed so the pipeline can put it on the
    payload as ``piece_field`` without re-deriving it."""

    field: np.ndarray

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def search(
        self,
        piece_rgb: np.ndarray,
        piece_mask: np.ndarray,
        norm: PieceNorm,
        cfg: MatcherConfig,
    ) -> list[Match]:
        """Return ranked placement candidates (best first)."""
        ...


# One engine per (prepared template, config): the engine's template-side field
# build is the expensive part, and multipiece solves 25-28 pieces against the
# same template — without memoization each find_piece call would rebuild it.
# Weak keying means dropping the PreparedTemplate drops its engines too.
_ENGINE_CACHE: WeakKeyDictionary[PreparedTemplate, dict[MatcherConfig, MatchEngine]] = (
    WeakKeyDictionary()
)


def get_engine(cfg: MatcherConfig, template: PreparedTemplate) -> MatchEngine:
    """Resolve the engine for ``cfg.engine``, constructed with the prepared
    template and memoized per (template, cfg). ``find_piece`` builds
    ``template`` via :func:`pipeline.prepare_template` and passes it here."""
    per_template = _ENGINE_CACHE.setdefault(template, {})
    engine = per_template.get(cfg)
    if engine is not None:
        return engine
    if cfg.engine == "classical":
        engine = ClassicalEngine(
            BinaryRepresentation(),
            get_backend(cfg.backend, cfg.torch_device),
            template,
        )
        per_template[cfg] = engine
        return engine
    # "ai" is a reserved seam (vismatch was dropped; a future AIEngine slots
    # in here) — selecting it is a config error today, not a silent fallback.
    raise ValueError(f"Unknown or unimplemented engine: {cfg.engine!r}")
