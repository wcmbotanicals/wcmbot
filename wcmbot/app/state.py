"""Typed app session state.

This is the Wave-3 replacement for the legacy app's dict soup: one
:class:`SolveSession` object travels through a single ``gr.State`` and every
view is derived from it. A single-piece solve is simply a session of one
:class:`PieceSolve` — there is one rendering path, not a single/batch pair of
near-duplicates (the legacy app maintained both).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..payload import Match, MatchPayload, MultipieceRegion


@dataclass(slots=True, eq=False)
class PieceSolve:
    """One solved (or failed) piece within a session.

    ``eq=False`` (identity comparison) on both state classes is deliberate: a
    generated ``__eq__`` would compare the numpy fields elementwise (ambiguous
    truth value), and Gradio compares state values when dispatching events.

    ``index`` is the 1-based display index (region order in multipiece mode).
    ``match_index`` selects the candidate currently shown; cycling it clears
    the cached ``pair_rgb`` so the view re-renders lazily. ``error`` carries a
    per-piece failure without aborting the rest of a batch — the UI is the one
    boundary that degrades per piece; the pipeline itself stays fail-loud.
    """

    index: int
    payload: MatchPayload | None
    region: MultipieceRegion | None = None
    match_index: int = 0
    error: str | None = None
    # Presentation cache: the rendered placement pair for the current
    # match_index (rebuilding every streamed yield would redo O(pieces²) work
    # across a batch). Owned/refreshed by app.views.
    pair_rgb: np.ndarray | None = None

    @property
    def match(self) -> Match | None:
        """The currently selected candidate, or ``None`` for a failed piece."""
        if self.payload is None or not self.payload.matches:
            return None
        idx = max(0, min(self.match_index, len(self.payload.matches) - 1))
        return self.payload.matches[idx]

    def cycle(self, step: int) -> None:
        """Advance the shown candidate by ``step`` (wraps), dropping the cached
        pair render."""
        if self.payload is None or not self.payload.matches:
            return
        self.match_index = (self.match_index + step) % len(self.payload.matches)
        self.pair_rgb = None


@dataclass(slots=True, eq=False)
class SolveSession:
    """Everything one solve run produced, in display order.

    ``rotation`` is the template rotation the matches were computed in — a
    rotation change invalidates the whole session (the app resets it rather
    than displaying stale placements in the wrong frame, which the legacy app
    happily did). ``total_expected`` lets the streamed view report progress
    ("3/28") before all pieces are solved; ``done`` flips on the final yield.
    """

    template_id: str
    rotation: int
    multipiece: bool
    pieces: list[PieceSolve] = field(default_factory=list)
    overview_rgb: np.ndarray | None = None
    total_expected: int = 0
    elapsed_s: float = 0.0
    done: bool = False
    error: str | None = None

    @property
    def solved_pieces(self) -> list[PieceSolve]:
        return [p for p in self.pieces if p.match is not None]
