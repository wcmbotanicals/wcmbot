"""Unified single-pass search + grid scoring (Wave-2).

**Wave-0 contract.** With the front-end supplying scale/tilt/knobs
deterministically, the search is small and single-pass: position × 4 cardinals ×
tight scale/tilt refine, coarse-to-fine pyramid internally for speed. **No
recovery pass** (no-fallbacks directive).

Grid scoring is bake-off axis D (no grandfathered ``0.03``):
  - D1 grid-as-search-space (sample correlation only at the 1008 cell centres)
  - D2 cell-windowed argmax (±tolerance around each centre)
  - D3 soft prior, harness-tuned weight
  - D4 no prior (pure-correlation argmax, snap to nearest cell)

Resilience to registration / core-centre jitter is an explicit scoring criterion
for D1–D4 in the harness.
"""

from __future__ import annotations

from typing import List

import numpy as np

from ..config import MatcherConfig
from ..geometry import GridRegistration
from ..normalize import PieceNorm
from ..payload import Match
from .backend import CorrelationBackend
from .representation import Representation


class ClassicalEngine:
    """Representation + backend + single-pass cardinal/scale/tilt search.
    TODO(Wave 2): implement ``search`` returning ranked ``Match`` candidates,
    deduped, with grid scoring per the chosen D-axis."""

    def __init__(
        self,
        representation: Representation,
        backend: CorrelationBackend,
        grid: GridRegistration,
    ) -> None:
        self.representation = representation
        self.backend = backend
        self.grid = grid

    def search(
        self,
        template_field: np.ndarray,
        piece_rgb: np.ndarray,
        piece_mask: np.ndarray,
        norm: PieceNorm,
        cfg: MatcherConfig,
    ) -> List[Match]:
        raise NotImplementedError("Wave 2: ClassicalEngine.search")
