"""Matching engine: representation + correlation backend + search.

The ``MatchEngine`` protocol ties the committed ``GrayCCoeffRepresentation``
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
from .representation import GrayCCoeffRepresentation
from .search import ClassicalEngine

__all__ = [
    "MatchEngine",
    "ClassicalEngine",
    "GrayCCoeffRepresentation",
    "CorrelationBackend",
    "OpenCVBackend",
    "TorchBackend",
    "get_backend",
    "get_engine",
]


@runtime_checkable
class MatchEngine(Protocol):
    """See module docstring. ``field`` is the engine's template-side
    correlation field (opaque to viz); ``piece_pattern`` builds the engine's
    piece-side imagery (pattern, mask) **once per piece** — the caller feeds
    it to ``search`` and puts the pattern on the payload as ``piece_field``
    (one derivation, two consumers)."""

    field: np.ndarray

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def search(
        self,
        pattern: np.ndarray,
        mask: np.ndarray,
        norm: PieceNorm,
        cfg: MatcherConfig,
    ) -> list[Match]:
        """Return ranked placement candidates (best first) for this engine's
        own piece imagery from :meth:`piece_pattern`."""
        ...


# One engine per (prepared template, config): the engine's template-side field
# build is the expensive part, and multipiece solves 25-28 pieces against the
# same template — without memoization each find_piece call would rebuild it.
# Weak keying means dropping the PreparedTemplate drops its engines too.
# The inner key is the FULL cfg, deliberately conservative: cfgs differing only
# in prepare-time fields (crop/grid/calibration — baked into the template, not
# consumed here) build duplicate engines with identical fields, which is
# harmless; keying on a consumed-subset would risk silently reusing a stale
# engine when a new cfg field is added. The prepare/search mismatch itself is
# caught loudly by find_piece's prep_key guard.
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
            GrayCCoeffRepresentation(),
            get_backend(cfg.backend, cfg.torch_device),
            template,
        )
        per_template[cfg] = engine
        return engine
    # "ai" is a reserved seam (vismatch was dropped; a future AIEngine slots
    # in here) — selecting it is a config error today, not a silent fallback.
    raise ValueError(f"Unknown or unimplemented engine: {cfg.engine!r}")
