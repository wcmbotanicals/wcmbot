"""Unified single-pass search + grid scoring (bake-off axes C internals + D).

With the front-end supplying deskew/scale/tabs deterministically, the search
is small and single-pass: position × 4 cardinals × a small ± tilt refine ×
a tight scale refine around the corner-derived estimate. The tilt refine is
not a hedge — it covers *print-to-cut* rotation tolerance (the printed image
sits rotated up to ~2° relative to the die-cut outline on real pieces),
which contour-based deskew cannot observe by definition. **No recovery
pass** (no-fallbacks directive).

Grid scoring is bake-off axis D (no grandfathered ``0.03`` — the soft
prior's weight below is a dev-time reference that ships only if D3 wins):

  - D1 ``cells``       — grid as search space: sample the correlation only at
    positions that put the piece *core centre* on a cell centre.
  - D2 ``cell_window``  — per-cell argmax within a ±tolerance window around
    the cell-centred position (tolerates registration/centre jitter).
  - D3 ``soft``        — full-map candidates, score = correlation +
    weight × centre-proximity (the legacy shape).
  - D4 ``none``        — pure correlation argmax; snap to the nearest cell.

The piece *core centre* (mean of the normalizer's core corners) is the
anchor for all grid logic: ``row``/``col`` always describe the cell the core
lands in, never the bbox centre (a one-sided tab would bias that by half a
tab width).
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import MatcherConfig
from ..geometry import GridRegistration, core_side_to_scale
from ..imaging import resize, rotate_expand_matrix, rotate_quadrant, transform_points
from ..normalize import PieceNorm
from ..payload import Match, PreparedTemplate
from .backend import CorrelationBackend
from .representation import Representation

# --- search internals (axis C is not a config axis; these are not knobs) --- #
# Coarse-to-fine in scale: crisp correlation is sensitive to ~1% scale error
# (stripe phase drifts at the pattern edge), so a single sweep would need
# 1%-granular steps over the whole window. Instead the coarse pass walks
# cfg.scale_window in _SCALE_STEPS, and the best (rotation, tilt, scale)
# combos are re-run at _FINE_STEPS within ±_FINE_SPAN of their coarse scale.
_SCALE_STEPS = 6
_FINE_SPAN = 0.025  # ± fraction around the coarse best scale
_FINE_STEPS = 5
_REFINE_COMBOS = 6  # distinct (rot, tilt, scale) combos taken to the fine pass
_MIN_PATTERN_PX = 8  # degenerate-scale guard
# D2: half-window around each cell-centred position, as a fraction of the
# smaller cell side. Big enough to absorb registration jitter, small enough
# that a neighbouring cell's content cannot capture the argmax.
_CELL_WINDOW_FRAC = 0.25
# D2: weight of the in-window residual penalty. Measured (Wave 2): a true
# placement's core lands 4-10 px from its cell centre, while junk matches on
# self-similar texture land anywhere (the full-map winners sat ~23 px
# off-grid, half a cell). The window excludes far junk; this penalty ranks
# the near-junk that remains by its grid alignment.
_CELL_RESIDUAL_WEIGHT = 0.05
# D3 soft-prior weight — dev-time reference for the bake-off only (legacy
# value); promoted to a tuned MatcherConfig field only if D3 wins.
_SOFT_GRID_WEIGHT = 0.03
# Per-combo candidate count fed to the global top list (before dedup).
_COMBO_CANDIDATES = 12
# Duplicate suppression: candidates whose core centres are closer than
# max(_DEDUP_MIN_PX, _DEDUP_FRAC × pattern side) describe the same placement.
_DEDUP_MIN_PX = 12.0
_DEDUP_FRAC = 0.25


def _rotate_point_quadrant(
    point: np.ndarray, shape_hw: tuple[int, int], rotation: int
) -> np.ndarray:
    """Map an (x, y) point through ``imaging.rotate_quadrant`` (clockwise)."""
    h, w = shape_hw
    x, y = float(point[0]), float(point[1])
    rotation = int(rotation) % 360
    if rotation == 0:
        return np.array([x, y])
    if rotation == 90:
        return np.array([h - 1 - y, x])
    if rotation == 180:
        return np.array([w - 1 - x, h - 1 - y])
    if rotation == 270:
        return np.array([y, w - 1 - x])
    raise ValueError(f"rotation must be a multiple of 90, got {rotation}")


def _tilt_angles(cfg: MatcherConfig) -> list[float]:
    """Symmetric tilt refine angles (always includes 0)."""
    if cfg.tilt_range_deg <= 0 or cfg.tilt_step_deg <= 0:
        return [0.0]
    steps = int(round(cfg.tilt_range_deg / cfg.tilt_step_deg))
    return [i * cfg.tilt_step_deg for i in range(-steps, steps + 1)]


def _tilt_pattern(
    pattern: np.ndarray, mask: np.ndarray, core: np.ndarray, tilt: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate the (pattern, mask) by a small tilt, carrying the core point
    through the same affine. Interpolation softening is undone by the
    representation's ``finalize`` (e.g. binary re-threshold)."""
    if tilt == 0.0:
        return pattern, mask, core
    matrix, (nw, nh) = rotate_expand_matrix(pattern.shape[:2], tilt)
    pat = cv2.warpAffine(pattern, matrix, (nw, nh), flags=cv2.INTER_LINEAR)
    msk = cv2.warpAffine(mask, matrix, (nw, nh), flags=cv2.INTER_NEAREST)
    return pat, msk, transform_points(core[None, :], matrix)[0]


def _grid_proximity(cx: float, cy: float, grid: GridRegistration) -> float:
    """1 at a cell centre, decaying linearly to 0 at half a cell diagonal."""
    row, col = grid.px_to_cell(cx, cy)
    gx, gy = grid.cell_center(row, col)
    max_dist = 0.5 * float(np.hypot(grid.cell_w, grid.cell_h))
    dist = float(np.hypot(cx - gx, cy - gy))
    return max(0.0, 1.0 - min(dist / max_dist, 1.0))


class ClassicalEngine:
    """Representation + backend + single-pass cardinal/scale search.

    Constructed with the prepared template: builds the correlation field once
    from ``template.rgb`` and keeps ``template.grid`` for the D-axis scoring.
    """

    def __init__(
        self,
        representation: Representation,
        backend: CorrelationBackend,
        template: PreparedTemplate,
    ) -> None:
        self.representation = representation
        self.backend = backend
        self.template = template
        self.field = representation.template_field(template.rgb)

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The piece-side base imagery (pattern, mask) — also what the
        payload exposes as ``piece_field`` for diagnostics."""
        return self.representation.piece_pattern(piece_rgb, piece_mask)

    def search(
        self,
        piece_rgb: np.ndarray,
        piece_mask: np.ndarray,
        norm: PieceNorm,
        cfg: MatcherConfig,
    ) -> list[Match]:
        pattern0, mask0 = self.piece_pattern(piece_rgb, piece_mask)
        grid = self.template.grid
        fh, fw = self.field.shape[:2]

        scale0 = core_side_to_scale(norm.core_side_px, grid)
        lo, hi = cfg.scale_window
        coarse_scales = scale0 * np.linspace(lo, hi, _SCALE_STEPS)
        core0 = norm.core_corners.mean(axis=0)  # (x, y) in the piece frame

        # cache the rotated+tilted pattern per (rot, tilt); reused by both passes
        prepped: dict[tuple[int, float], tuple] = {}

        def _prep(rot: int, tilt: float):
            key = (int(rot), float(tilt))
            if key not in prepped:
                pat_r = rotate_quadrant(pattern0, rot)
                mask_r = rotate_quadrant(mask0, rot)
                core_r = _rotate_point_quadrant(core0, pattern0.shape[:2], rot)
                prepped[key] = _tilt_pattern(pat_r, mask_r, core_r, tilt)
            return prepped[key]

        def _eval(rot: int, tilt: float, scales) -> list[tuple[Match, float]]:
            pat_t, mask_t, core_t = _prep(rot, tilt)
            ph, pw = pat_t.shape[:2]
            out: list[tuple[Match, float]] = []
            for scale in scales:
                ws, hs = int(round(pw * scale)), int(round(ph * scale))
                if min(ws, hs) < _MIN_PATTERN_PX or ws >= fw or hs >= fh:
                    continue
                pat_s = resize(pat_t, (ws, hs))
                mask_s = resize(mask_t, (ws, hs), interpolation=cv2.INTER_NEAREST)
                finalized = self.representation.finalize(pat_s, mask_s)
                res = self.backend.match(self.field, finalized)
                core_off = (core_t[0] * ws / pw, core_t[1] * hs / ph)
                matches = _score_positions(
                    res, core_off, (ws, hs), int(rot), float(scale), grid, cfg
                )
                out.extend((m, float(tilt)) for m in matches)
            return out

        candidates: list[tuple[Match, float]] = []
        for rot in cfg.rotations:
            for tilt in _tilt_angles(cfg):
                candidates.extend(_eval(rot, tilt, coarse_scales))

        # fine pass: re-run the best distinct (rot, tilt, scale) combos at a
        # finer scale grid around their coarse optimum (coarse-to-fine; this
        # runs for every piece — it is refinement, not a recovery fallback).
        seen: set[tuple[int, float, float]] = set()
        for match, tilt in sorted(candidates, key=lambda c: c[0].score, reverse=True):
            if len(seen) == _REFINE_COMBOS:
                break
            key = (match.rot, tilt, match.scale)
            if key in seen:
                continue
            seen.add(key)
            fine = match.scale * np.linspace(
                1 - _FINE_SPAN, 1 + _FINE_SPAN, _FINE_STEPS
            )
            candidates.extend(_eval(match.rot, tilt, fine))

        top = _select_top([m for m, _ in candidates], cfg.top_match_count)
        _attach_contours(top, mask0)
        return top


# --------------------------------------------------------------------------- #
# grid scoring (bake-off axis D)
# --------------------------------------------------------------------------- #
def _make_match(
    score: float,
    x0: int,
    y0: int,
    size_wh: tuple[int, int],
    core_off: tuple[float, float],
    rot: int,
    scale: float,
    row: int,
    col: int,
) -> Match:
    ws, hs = size_wh
    cx, cy = x0 + core_off[0], y0 + core_off[1]
    return Match(
        score=float(score),
        rot=rot,
        scale=scale,
        tl=(int(x0), int(y0)),
        br=(int(x0 + ws), int(y0 + hs)),
        center=(float(cx), float(cy)),
        row=int(row),
        col=int(col),
    )


def _score_positions(
    res: np.ndarray,
    core_off: tuple[float, float],
    size_wh: tuple[int, int],
    rot: int,
    scale: float,
    grid: GridRegistration,
    cfg: MatcherConfig,
) -> list[Match]:
    """Top candidates for one (rotation, scale) combo per the D axis."""
    if cfg.grid_scoring in ("cells", "cell_window"):
        return _score_cells(res, core_off, size_wh, rot, scale, grid, cfg)
    return _score_argmax(res, core_off, size_wh, rot, scale, grid, cfg)


def _cell_positions(
    res: np.ndarray, core_off: tuple[float, float], grid: GridRegistration
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(valid_cell_indices, x0s, y0s): the pattern positions that put the
    piece core centre on each cell centre, restricted to in-range cells."""
    centers = grid.cell_centers()  # row-major (rows*cols, 2) of (x, y)
    x0s = np.rint(centers[:, 0] - core_off[0]).astype(int)
    y0s = np.rint(centers[:, 1] - core_off[1]).astype(int)
    rh, rw = res.shape[:2]
    valid = (x0s >= 0) & (x0s < rw) & (y0s >= 0) & (y0s < rh)
    return np.flatnonzero(valid), x0s, y0s


def _score_cells(
    res: np.ndarray,
    core_off: tuple[float, float],
    size_wh: tuple[int, int],
    rot: int,
    scale: float,
    grid: GridRegistration,
    cfg: MatcherConfig,
) -> list[Match]:
    """D1 (exact cell centres) and D2 (±window argmax per cell)."""
    idx, x0s, y0s = _cell_positions(res, core_off, grid)
    if idx.size == 0:
        return []

    if cfg.grid_scoring == "cell_window":
        tol = max(2, int(_CELL_WINDOW_FRAC * min(grid.cell_w, grid.cell_h)))
        kernel = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
        res_max = cv2.dilate(res, kernel)  # max filter
        scores = res_max[y0s[idx], x0s[idx]]
    else:
        tol = 0
        scores = res[y0s[idx], x0s[idx]]

    order = idx[np.argsort(scores)[::-1][:_COMBO_CANDIDATES]]
    out: list[Match] = []
    for cell in order:
        row, col = cell // grid.cols + 1, cell % grid.cols + 1
        x0, y0 = int(x0s[cell]), int(y0s[cell])
        if tol:
            # localize the argmax inside this cell's window (top picks only)
            # and penalize its distance from the cell-centred position — junk
            # texture matches sit off-grid, true placements on it (measured:
            # true ≈ 4-10 px residual, junk ≈ half a cell).
            ys0, ys1 = max(0, y0 - tol), min(res.shape[0], y0 + tol + 1)
            xs0, xs1 = max(0, x0 - tol), min(res.shape[1], x0 + tol + 1)
            window = res[ys0:ys1, xs0:xs1]
            dy, dx = np.unravel_index(int(np.argmax(window)), window.shape)
            px, py = xs0 + int(dx), ys0 + int(dy)
            resid = float(np.hypot(px - x0, py - y0))
            score = float(window[dy, dx]) - _CELL_RESIDUAL_WEIGHT * (resid / tol)
            x0, y0 = px, py
        else:
            score = float(res[y0, x0])
        out.append(_make_match(score, x0, y0, size_wh, core_off, rot, scale, row, col))
    return out


def _score_argmax(
    res: np.ndarray,
    core_off: tuple[float, float],
    size_wh: tuple[int, int],
    rot: int,
    scale: float,
    grid: GridRegistration,
    cfg: MatcherConfig,
) -> list[Match]:
    """D3 (soft centre prior) and D4 (pure argmax, snap to cell)."""
    flat = res.ravel()
    k = min(flat.size, _COMBO_CANDIDATES)
    order = np.argpartition(flat, -k)[-k:]
    order = order[np.argsort(flat[order])[::-1]]
    out: list[Match] = []
    for pos in order:
        y0, x0 = divmod(int(pos), res.shape[1])
        cx, cy = x0 + core_off[0], y0 + core_off[1]
        row, col = grid.px_to_cell(cx, cy)
        score = float(flat[pos])
        if cfg.grid_scoring == "soft":
            score += _SOFT_GRID_WEIGHT * _grid_proximity(cx, cy, grid)
        out.append(_make_match(score, x0, y0, size_wh, core_off, rot, scale, row, col))
    return out


# --------------------------------------------------------------------------- #
# top-list assembly
# --------------------------------------------------------------------------- #
def _is_duplicate(match: Match, kept: list[Match]) -> bool:
    w = match.br[0] - match.tl[0]
    h = match.br[1] - match.tl[1]
    thresh = max(_DEDUP_MIN_PX, _DEDUP_FRAC * min(w, h))
    return any(
        (match.center[0] - m.center[0]) ** 2 + (match.center[1] - m.center[1]) ** 2
        <= thresh * thresh
        for m in kept
    )


def _select_top(candidates: list[Match], count: int) -> list[Match]:
    """Best-first, suppressing near-duplicate placements across combos."""
    kept: list[Match] = []
    for match in sorted(candidates, key=lambda m: m.score, reverse=True):
        if len(kept) == count:
            break
        if not _is_duplicate(match, kept):
            kept.append(match)
    if not kept:
        raise ValueError(
            "search produced no placement candidates "
            "(piece pattern larger than the template at every scale?)"
        )
    return kept


def _attach_contours(matches: list[Match], mask0: np.ndarray) -> None:
    """Attach the piece outline in template coords to each top match (viz)."""
    for match in matches:
        mask_r = rotate_quadrant((mask0 > 0).astype(np.uint8), match.rot)
        ws = match.br[0] - match.tl[0]
        hs = match.br[1] - match.tl[1]
        mask_s = resize(mask_r, (ws, hs), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(
            mask_s * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        match.contours = [cnt.reshape(-1, 2) + np.array(match.tl) for cnt in contours]
