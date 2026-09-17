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
    ``match_index`` selects the candidate currently shown. ``pair_cache``
    holds one rendered placement pair *with the candidate index it shows*, so
    a render racing a candidate change (the stream's confirmation re-render,
    or Prev and Next landing together) can never serve one candidate's pixels
    under another's header. ``error`` carries a per-piece failure without
    aborting the rest of a batch — the UI is the one boundary that degrades
    per piece; the pipeline itself stays fail-loud.
    """

    index: int
    payload: MatchPayload | None
    region: MultipieceRegion | None = None
    match_index: int = 0
    error: str | None = None
    # Presentation cache: (candidate index, pair pixels), replaced as one
    # attribute so concurrent readers see a consistent pair. Streamed layout
    # updates reuse the pixels for confirmations already on screen.
    pair_cache: tuple[int, np.ndarray] | None = None

    @property
    def match(self) -> Match | None:
        """The currently selected candidate, or ``None`` for a failed piece."""
        if self.payload is None or not self.payload.matches:
            return None
        return self.payload.matches[self.payload.clamp_index(self.match_index)]

    def cycle(self, step: int) -> None:
        """Advance the shown candidate by ``step`` (wraps); the pair cache
        is keyed by candidate, so the next view re-renders lazily."""
        if self.payload is None or not self.payload.matches:
            return
        self.match_index = (self.match_index + step) % len(self.payload.matches)


@dataclass(slots=True, eq=False)
class SolveSession:
    """Everything one solve run produced, in display order.

    A session belongs to the (template, rotation) frame it was solved in; any
    frame change resets it (the app never displays placements in the wrong
    frame, which the legacy app happily did). ``total_expected`` lets the
    streamed view report progress ("3/28") before all pieces are solved;
    ``done`` flips on the final yield.
    """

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
