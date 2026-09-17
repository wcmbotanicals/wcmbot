"""Pyramid search (coarse localize → full-res ROI refine) + soft grid scoring.

With the front-end supplying deskew/scale/tabs deterministically, the search
is a two-level pyramid with ONE unconditional path: a coarse pass correlates
every (rotation × tilt-policy × scale) combo against a downscaled field to
localize candidates, then exactly the top-K spatially-distinct (rot,
location) candidates are ALWAYS refined at full resolution inside padded
ROIs — all tilts × a fine scale ladder. There is **no recovery pass** and no
score-conditioned branch (no-fallbacks directive): the legacy "coarse found
nothing → full-res sweep" fallback is deliberately not replicated. The tilt
refine is not a hedge — it covers *print-to-cut* rotation tolerance (the
printed image sits rotated up to ~2° relative to the die-cut outline on real
pieces), which contour-based deskew cannot observe by definition.

Grid scoring is the **soft prior** (bake-off axis D winner): full-map
candidates, score = correlation + ``cfg.grid_weight`` × centre-proximity,
snapped to the cell the piece core lands in. Wave-2 verdicts on the deleted
alternatives (measured — do not re-litigate without new evidence):

  - D1 ``cells`` (sample only cell-centred positions): 4/20 singles — the
    true peak sits a few px off the registered centre, so exact sampling
    misses it.
  - D2 ``cell_window`` (per-cell windowed argmax + residual penalty): 19/20
    singles and **fails both multipiece grids** (21/25, 23/28 vs minima 24);
    strictly worse than soft under 2/4 px registration jitter too.
  - D4 ``none`` (pure argmax): 19/20 — maze_piece_2/maze_piece_3's self-similar maze
    print ties without the grid prior.

The piece *core centre* (mean of the normalizer's core corners) is the
anchor for all grid logic: ``row``/``col`` always describe the cell the core
lands in, never the bbox centre (a one-sided tab would bias that by half a
tab width).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np

from ..config import MatcherConfig
from ..geometry import GridRegistration, core_side_to_scale
from ..imaging import resize, rotate_expand_matrix, rotate_quadrant, transform_points
from ..normalize import PieceNorm
from ..payload import Match, PreparedTemplate
from .backend import CorrelationBackend
from .representation import GrayCCoeffRepresentation

# --- search internals (axis C is not a config axis; these are not knobs) --- #
# Two-level pyramid, UNCONDITIONAL (no recovery branch — the legacy
# "coarse found nothing -> full-res sweep" fallback is deliberately not
# replicated): every piece always runs the coarse localization over the
# whole downscaled field, then always refines exactly the top-K spatially
# distinct candidates in full-res ROIs. Coarse-to-fine in scale rides along:
# the correlation is sensitive to ~1% scale error (stripe phase drifts at
# the pattern edge), so the coarse pass walks cfg.scale_window in
# _SCALE_STEPS and each refined candidate re-runs a _FINE_STEPS ladder
# within ±_FINE_SPAN of its coarse scale.
#
# Constants harness-swept (Wave 2.5 phase 5; legacy 0.4/3/24 px were starting
# references only). Sweep verdicts, full gate + watch margins:
#   - ladder (0.04, 7)/(0.04, 9): maze_piece_5 flips to an impostor by ~.0015 —
#     the ±4% span hands impostors fluke scales. (0.03, 7) recovers it at
#     margin .0047 (> its pre-pyramid .0041) while still covering the coarse
#     step midpoint (±2%); (0.025, 9) equals it but narrows maze_piece_3
#     .0040→.0030 and costs 2 more evals per (cand, tilt).
#   - coarse tilts: tilt-0-only loses difficult-grid region 5 (true home
#     (21,9) never makes the coarse top-K — real print-to-cut tilt matters
#     even at 0.5×; 26/28 < record 27). ALL tilts at coarse restores 71/73.
#   - factor 0.5 vs 0.6 and K 6/8/12 and pad 16/24: no correctness change;
#     0.5/6/16 is the fastest all-green.
_SCALE_STEPS = 6
_FINE_SPAN = 0.03  # ± fraction around the coarse best scale
_FINE_STEPS = 7
_MIN_PATTERN_PX = 8  # degenerate-scale guard
_COARSE_FACTOR = 0.5  # coarse field downscale
_COARSE_TOP_K = 6  # spatially-distinct (rot, location) candidates refined
_ROI_PAD_PX = 16  # full-res refine window pad around the mapped coarse TL
# Per-combo candidate count fed to the selection/top list (before dedup).
_COMBO_CANDIDATES = 12
# Duplicate suppression: candidates whose core centres are closer than
# max(_DEDUP_MIN_PX, _DEDUP_FRAC × pattern side) describe the same placement.
_DEDUP_MIN_PX = 12.0
_DEDUP_FRAC = 0.25


def _immutable_array(array: np.ndarray) -> np.ndarray:
    """Own an ndarray through immutable bytes so WRITEABLE cannot be reset."""
    source = np.ascontiguousarray(array)
    return np.frombuffer(source.tobytes(), dtype=source.dtype).reshape(source.shape)


def _run_parallel(tasks: list[Callable[[], list]]) -> list[list]:
    """Run independent eval tasks on a thread pool, returning their results
    in **submission order**.

    cv2 releases the GIL and ``TM_CCORR_NORMED`` does not thread internally
    (measured: ~40 ms/call regardless of ``cv2.setNumThreads``), so threading
    across the independent (rot, tilt, scale) evals is a pure wall-clock win.
    Submission-order collection (never ``as_completed``) plus pure per-task
    inputs keep the assembled candidate list byte-identical to a serial loop
    for any worker count — parallelism here is an implementation detail, not
    a semantics axis. Worker count is derived, not tuned."""
    if len(tasks) <= 1:
        return [task() for task in tasks]
    workers = min(len(tasks), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(task) for task in tasks]
        return [future.result() for future in futures]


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
    representation's ``finalize`` (e.g. re-centring the masked mean)."""
    if tilt == 0.0:
        return pattern, mask, core
    matrix, (nw, nh) = rotate_expand_matrix(pattern.shape[:2], tilt)
    pat = cv2.warpAffine(pattern, matrix, (nw, nh), flags=cv2.INTER_LINEAR)
    msk = cv2.warpAffine(mask, matrix, (nw, nh), flags=cv2.INTER_NEAREST)
    return pat, msk, transform_points(core[None, :], matrix)[0]


def _proximity_map(
    core_off: tuple[float, float],
    res_shape: tuple[int, int],
    grid: GridRegistration,
) -> np.ndarray:
    """Cell-centre proximity (1 at a centre, linear to 0 at half a cell
    diagonal) for EVERY placement position of a result map, evaluated at the
    exact float core positions ``(x0 + core_off, y0 + core_off)``.

    Separable by construction — the distance to the containing cell's centre
    decomposes into a per-column dx and per-row dy via geometry's vectorized
    px<->cell primitives (the single home of that formula) — so the full map
    costs two 1-D passes + one outer ``hypot``. No interpolation anywhere:
    resampling a cone-shaped surface would err ~1e-3-scale in score, real
    money against maze_piece_3's ~0.011 margin."""
    ox, oy = float(core_off[0]), float(core_off[1])
    rh, rw = res_shape
    xs = np.arange(rw, dtype=np.float64) + ox
    ys = np.arange(rh, dtype=np.float64) + oy
    dx = xs - grid.col_center_x(grid.col_of_x(xs))
    dy = ys - grid.row_center_y(grid.row_of_y(ys))
    max_dist = 0.5 * float(np.hypot(grid.cell_w, grid.cell_h))
    prox = 1.0 - np.hypot(dx[None, :], dy[:, None]) / max_dist
    return np.clip(prox, 0.0, 1.0)


class ClassicalEngine:
    """Representation + backend + single-pass cardinal/scale search.

    Constructed with the prepared template: builds the correlation field once
    from ``template.rgb`` and keeps ``template.grid`` for the D-axis scoring.
    """

    def __init__(
        self,
        representation: GrayCCoeffRepresentation,
        backend: CorrelationBackend,
        template: PreparedTemplate,
    ) -> None:
        self.representation = representation
        self.backend = backend
        # Keep only what search needs (grid + fields), NOT the template itself:
        # get_engine memoizes engines in a weak-keyed cache per template, and a
        # value->key strong reference would pin every entry forever.
        self.grid = template.grid
        self.field = _immutable_array(representation.template_field(template.rgb))
        # The coarse pyramid level + its grid, built once per engine. The
        # coarse grid scales by the ACTUAL per-axis ratios (rounding-safe),
        # so coarse proximity values (dimensionless) match full-res ones.
        self.coarse_field = _immutable_array(
            representation.coarse_field(self.field, _COARSE_FACTOR)
        )
        fh, fw = self.field.shape[:2]
        ch, cw = self.coarse_field.shape[:2]
        self._coarse_ratio = (cw / fw, ch / fh)
        grid = template.grid
        self.coarse_grid = GridRegistration(
            cols=grid.cols,
            rows=grid.rows,
            cell_w=grid.cell_w * cw / fw,
            cell_h=grid.cell_h * ch / fh,
            origin_x=grid.origin_x * cw / fw,
            origin_y=grid.origin_y * ch / fh,
        )

    def piece_pattern(
        self, piece_rgb: np.ndarray, piece_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The piece-side base imagery (pattern, mask) — also what the
        payload exposes as ``piece_field`` for diagnostics."""
        return self.representation.piece_pattern(piece_rgb, piece_mask)

    def search(
        self,
        pattern0: np.ndarray,
        mask0: np.ndarray,
        norm: PieceNorm,
        cfg: MatcherConfig,
    ) -> list[Match]:
        """Rank placements for one piece. ``pattern0``/``mask0`` are this
        engine's own piece imagery from :meth:`piece_pattern` (computed once
        per piece by the caller — it is also the payload's ``piece_field``)."""
        grid = self.grid
        fh, fw = self.field.shape[:2]

        scale0 = core_side_to_scale(norm.core_side_px, grid)
        lo, hi = cfg.scale_window
        coarse_scales = scale0 * np.linspace(lo, hi, _SCALE_STEPS)
        core0 = norm.core_corners.mean(axis=0)  # (x, y) in the piece frame

        # cache the rotated+tilted pattern per (rot, tilt); reused by both
        # passes. Pre-populated serially below so the threaded eval tasks only
        # ever READ it (no shared mutable state inside _run_parallel).
        prepped: dict[tuple[int, float], tuple] = {}

        def _prep(rot: int, tilt: float):
            key = (int(rot), float(tilt))
            if key not in prepped:
                pat_r = rotate_quadrant(pattern0, rot)
                mask_r = rotate_quadrant(mask0, rot)
                core_r = _rotate_point_quadrant(core0, pattern0.shape[:2], rot)
                prepped[key] = _tilt_pattern(pat_r, mask_r, core_r, tilt)
            return prepped[key]

        def _eval_at(
            field: np.ndarray,
            grid_: GridRegistration,
            offset: tuple[int, int],
            size_ratio: tuple[float, float],
            rot: int,
            tilt: float,
            scale: float,
        ) -> list[tuple[Match, float]]:
            """One (rot, tilt, scale) correlation against ``field`` (the whole
            coarse level, or a full-res ROI view at ``offset``). ``scale`` is
            always the FULL-RES scale; ``size_ratio`` maps it to the field's
            pyramid level. Returned coordinates are global to ``field``'s
            frame origin + offset."""
            pat_t, mask_t, core_t = _prep(rot, tilt)
            ph, pw = pat_t.shape[:2]
            vh, vw = field.shape[:2]
            ws = int(round(pw * scale * size_ratio[0]))
            hs = int(round(ph * scale * size_ratio[1]))
            if min(ws, hs) < _MIN_PATTERN_PX or ws > vw or hs > vh:
                return []
            pat_s = resize(pat_t, (ws, hs))
            mask_s = resize(mask_t, (ws, hs), interpolation=cv2.INTER_NEAREST)
            finalized = self.representation.finalize(pat_s, mask_s)
            res = self.backend.match(field, finalized)
            core_off = (core_t[0] * ws / pw, core_t[1] * hs / ph)
            matches = _score_soft(
                res, core_off, offset, (ws, hs), int(rot), float(scale), grid_, cfg
            )
            return [(m, float(tilt)) for m in matches]

        # Coarse and refine both sweep ALL tilts (the tilt-0-only coarse
        # variant was measured and lost — see the sweep verdict above).
        tilts = _tilt_angles(cfg)
        for rot in cfg.rotations:
            for tilt in tilts:
                _prep(rot, tilt)

        # ---- coarse localization: whole downscaled field, every combo ---- #
        rx, ry = self._coarse_ratio
        coarse_chunks = _run_parallel(
            [
                (
                    lambda r=rot, t=tilt, s=float(scale): _eval_at(
                        self.coarse_field, self.coarse_grid, (0, 0), (rx, ry), r, t, s
                    )
                )
                for rot in cfg.rotations
                for tilt in tilts
                for scale in coarse_scales
            ]
        )
        coarse = [c for chunk in coarse_chunks for c in chunk]

        # ---- select exactly the top-K spatially-distinct candidates ---- #
        # Distinct on (rot, location): same-rot candidates within the dedup
        # radius collapse to their best; different rots at one spot are kept
        # (full-res scoring decides the rotation, never the coarse pass).
        selected: list[Match] = []
        for m, _tilt in sorted(coarse, key=lambda c: c[0].score, reverse=True):
            if len(selected) == _COARSE_TOP_K:
                break
            radius = max(
                _DEDUP_MIN_PX * min(rx, ry),
                _DEDUP_FRAC * min(m.br[0] - m.tl[0], m.br[1] - m.tl[1]),
            )
            if any(
                s.rot == m.rot
                and (s.center[0] - m.center[0]) ** 2 + (s.center[1] - m.center[1]) ** 2
                <= radius * radius
                for s in selected
            ):
                continue
            selected.append(m)

        # ---- full-res refine: ALWAYS, per candidate x tilt x scale ladder
        # (unconditional refinement, not a recovery fallback) ---- #
        fine_tasks: list[Callable[[], list]] = []
        for cand in selected:
            tl_full = (cand.tl[0] / rx, cand.tl[1] / ry)
            ladder = cand.scale * np.linspace(
                1 - _FINE_SPAN, 1 + _FINE_SPAN, _FINE_STEPS
            )
            for tilt in tilts:
                pat_t, _, _ = _prep(cand.rot, tilt)
                ph, pw = pat_t.shape[:2]
                ws_max = int(round(pw * float(ladder[-1])))
                hs_max = int(round(ph * float(ladder[-1])))
                x0 = max(0, int(round(tl_full[0])) - _ROI_PAD_PX)
                y0 = max(0, int(round(tl_full[1])) - _ROI_PAD_PX)
                x1 = min(fw, int(round(tl_full[0])) + ws_max + _ROI_PAD_PX)
                y1 = min(fh, int(round(tl_full[1])) + hs_max + _ROI_PAD_PX)
                if x1 <= x0 or y1 <= y0:
                    continue
                view = self.field[y0:y1, x0:x1]
                fine_tasks.extend(
                    partial(
                        _eval_at,
                        view,
                        grid,
                        (x0, y0),
                        (1.0, 1.0),
                        cand.rot,
                        tilt,
                        float(scale),
                    )
                    for scale in ladder
                )
        fine = [c for chunk in _run_parallel(fine_tasks) for c in chunk]

        # The payload ranks FULL-RES matches only (coarse scores live at a
        # different resolution and are never mixed into the result).
        top = _select_top([m for m, _ in fine], cfg.top_match_count)
        _attach_contours(top, mask0)
        return top


# --------------------------------------------------------------------------- #
# grid scoring (soft cell-centre prior — the bake-off axis D winner)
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


def _score_soft(
    res: np.ndarray,
    core_off: tuple[float, float],
    offset: tuple[int, int],
    size_wh: tuple[int, int],
    rot: int,
    scale: float,
    grid: GridRegistration,
    cfg: MatcherConfig,
) -> list[Match]:
    """Top candidates for one (rotation, scale) combo: peaks of the FULL
    combined map ``correlation + cfg.grid_weight × cell-centre proximity``,
    snapped to the cell the piece core lands in. ``offset`` is the result
    map's origin in its grid's frame (nonzero for full-res ROI views), so
    the prior lattice and the returned coordinates are global — exact, no
    approximation from windowing.

    The top-k is taken on the combined map — the declared scoring semantics.
    (Until Wave 2.5 the k peaks were selected by raw correlation and the
    prior added only to those k: a position within ``grid_weight`` of the
    raw peak but outside its top-k could never win, a live approximation at
    maze_piece_3/maze_piece_2 margin scale.)"""
    shifted = (core_off[0] + offset[0], core_off[1] + offset[1])
    combined = res.astype(np.float64) + cfg.grid_weight * _proximity_map(
        shifted, res.shape, grid
    )
    flat = combined.ravel()
    k = min(flat.size, _COMBO_CANDIDATES)
    order = np.argpartition(flat, -k)[-k:]
    order = order[np.argsort(flat[order])[::-1]]
    out: list[Match] = []
    for pos in order:
        y0, x0 = divmod(int(pos), combined.shape[1])
        x0 += offset[0]
        y0 += offset[1]
        cx, cy = x0 + core_off[0], y0 + core_off[1]
        row, col = grid.px_to_cell(cx, cy)
        out.append(
            _make_match(
                float(flat[pos]), x0, y0, size_wh, core_off, rot, scale, row, col
            )
        )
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
