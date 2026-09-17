"""Unit tests for the matching package (representation / backends / search)
on synthetic fixtures. The real-image correctness gate lives in
``tests/test_functional.py`` + ``eval/harness.py``; these tests pin the
mechanics: shapes, masking, rotation bookkeeping, and that a piece cut from a
known cell is found at that cell under every rotation.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from wcmbot.config import build_matcher_config
from wcmbot.geometry import register_grid
from wcmbot.imaging import rotate_quadrant
from wcmbot.matching import ClassicalEngine, get_engine
from wcmbot.matching.backend import OpenCVBackend, TorchBackend, get_backend
from wcmbot.matching.representation import GrayCCoeffRepresentation
from wcmbot.matching.search import _proximity_map, _rotate_point_quadrant, _score_soft
from wcmbot.normalize import PieceNorm
from wcmbot.payload import PreparedTemplate

# --------------------------------------------------------------------------- #
# fixtures: a structured synthetic template and a piece cut from it
# --------------------------------------------------------------------------- #
CELL = 40
COLS, ROWS = 8, 6


def _rng() -> np.random.Generator:
    """Fresh fixed-seed generator per call — no cross-test RNG state."""
    return np.random.default_rng(7)


def _template_rgb() -> np.ndarray:
    """A high-structure random-blocks template (8x6 cells of 40px)."""
    blocks = _rng().integers(0, 255, size=(ROWS * 4, COLS * 4, 3), dtype=np.uint8)
    return np.kron(blocks, np.ones((CELL // 4, CELL // 4, 1), dtype=np.uint8))


def _prepared(template_rgb: np.ndarray) -> PreparedTemplate:
    cfg = build_matcher_config({"cols": COLS, "rows": ROWS})
    return PreparedTemplate(
        rgb=template_rgb, grid=register_grid(template_rgb.shape[:2], cfg)
    )


def _piece_from_cell(
    template_rgb: np.ndarray, row: int, col: int, rot: int
) -> tuple[np.ndarray, np.ndarray, PieceNorm]:
    """Cut the (row, col) cell out of the template, rotate it by the INVERSE
    of ``rot`` (so the search must apply ``rot`` to align it), and return
    (piece_rgb, mask, norm)."""
    y0, x0 = (row - 1) * CELL, (col - 1) * CELL
    piece = template_rgb[y0 : y0 + CELL, x0 : x0 + CELL].copy()
    piece = rotate_quadrant(piece, (360 - rot) % 360)
    mask = np.ones(piece.shape[:2], dtype=np.uint8)
    corners = np.array(
        [[0, 0], [CELL - 1, 0], [CELL - 1, CELL - 1], [0, CELL - 1]], float
    )
    norm = PieceNorm(
        deskew_deg=0.0,
        core_side_px=float(CELL),
        tabs_x=0,
        tabs_y=0,
        core_corners=corners,
        side_profiles=["flat", "flat", "flat", "flat"],
    )
    return piece, mask, norm


# --------------------------------------------------------------------------- #
# backends
# --------------------------------------------------------------------------- #
def test_opencv_backend_finds_planted_pattern():
    field = _rng().normal(size=(80, 90)).astype(np.float32)
    pattern = field[30:42, 50:64].copy()
    res = OpenCVBackend().match(field, pattern)
    assert res.shape == (80 - 12 + 1, 90 - 14 + 1)
    y, x = np.unravel_index(int(np.argmax(res)), res.shape)
    assert (y, x) == (30, 50)
    assert res[y, x] == pytest.approx(1.0, abs=1e-5)


def test_get_backend_unknown_raises():
    with pytest.raises(ValueError, match="Unknown backend"):
        get_backend("cuda9000")


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch not installed"
)
def test_torch_backend_parity_with_opencv():
    field = _rng().normal(size=(60, 70)).astype(np.float32) + 2.0
    pattern = field[10:30, 20:45].copy()
    res_cv = OpenCVBackend().match(field, pattern)
    res_t = TorchBackend(device="cpu").match(field, pattern)
    assert res_t.shape == res_cv.shape
    # identical rankings is the parity bar; values should agree tightly too
    assert np.unravel_index(np.argmax(res_t), res_t.shape) == np.unravel_index(
        np.argmax(res_cv), res_cv.shape
    )
    np.testing.assert_allclose(res_t, res_cv, atol=2e-4)


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch not installed"
)
def test_torch_backend_field_cache_identity_and_parity():
    """Template-scale fields are cached on-device by identity; cache hits
    return the same scores, and tiny ROI views never enter the cache."""
    backend = TorchBackend(device="cpu")
    field = _rng().normal(size=(500, 600)).astype(np.float32) + 2.0  # >= min px
    pattern = field[100:120, 200:230].copy()
    first = backend.match(field, pattern)
    assert len(backend._field_cache) == 1
    second = backend.match(field, pattern)  # cache hit
    np.testing.assert_array_equal(first, second)
    roi = field[:60, :70]
    backend.match(roi, pattern[:10, :10])
    assert len(backend._field_cache) == 1  # small view not cached


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is not None,
    reason="torch installed; cannot exercise the absent-dependency path",
)
def test_torch_backend_absent_raises_clear_error():
    with pytest.raises(RuntimeError, match="torch"):
        TorchBackend().match(np.ones((4, 4), np.float32), np.ones((2, 2), np.float32))


# --------------------------------------------------------------------------- #
# representation
# --------------------------------------------------------------------------- #
def test_representation_shapes_and_masking():
    rep = GrayCCoeffRepresentation()
    template = _template_rgb()
    field = rep.template_field(template)
    assert field.dtype == np.float32
    assert field.shape == template.shape[:2]

    piece = template[:CELL, :CELL]
    mask = np.zeros((CELL, CELL), np.uint8)
    mask[5:-5, 5:-5] = 1
    pattern, mask_f = rep.piece_pattern(piece, mask)
    assert pattern.shape == (CELL, CELL)
    final = rep.finalize(pattern, mask_f)
    assert final.dtype == np.float32
    # masked TM_CCOEFF: zero-mean under the mask, zero outside it
    assert float((final * mask_f).sum()) == pytest.approx(0.0, abs=1e-2)
    assert float(np.abs(final[0]).sum()) == 0.0  # masked-out rows stay zero


def test_coarse_field_is_downscaled_same_imagery():
    rep = GrayCCoeffRepresentation()
    field = rep.template_field(_template_rgb())
    coarse = rep.coarse_field(field, 0.5)
    assert coarse.dtype == np.float32
    assert coarse.shape == (field.shape[0] // 2, field.shape[1] // 2)


def test_cached_engine_fields_are_genuinely_immutable():
    cfg = build_matcher_config({"cols": COLS, "rows": ROWS})
    engine = get_engine(cfg, _prepared(_template_rgb()))
    for field in (engine.field, engine.coarse_field):
        assert not field.flags.writeable
        with pytest.raises(ValueError):
            field.flags.writeable = True


# --------------------------------------------------------------------------- #
# search
# --------------------------------------------------------------------------- #
def test_rotate_point_quadrant_matches_image_rotation():
    img = np.zeros((10, 20), np.uint8)
    img[3, 7] = 1
    for rot in (0, 90, 180, 270):
        rotated = rotate_quadrant(img, rot)
        x, y = _rotate_point_quadrant(np.array([7.0, 3.0]), img.shape, rot)
        assert rotated[int(y), int(x)] == 1


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_search_places_cut_cell(rot):
    template = _template_rgb()
    cfg = build_matcher_config({"cols": COLS, "rows": ROWS})
    prepared = _prepared(template)
    engine = get_engine(cfg, prepared)
    assert isinstance(engine, ClassicalEngine)
    piece, mask, norm = _piece_from_cell(template, row=3, col=5, rot=rot)
    pattern, mask_f = engine.piece_pattern(piece, mask)
    matches = engine.search(pattern, mask_f, norm, cfg)
    top = matches[0]
    assert (top.row, top.col, top.rot) == (3, 5, rot)
    assert matches == sorted(matches, key=lambda m: m.score, reverse=True)
    assert len(top.contours) >= 1


def test_search_parallel_matches_serial(monkeypatch):
    """Threaded eval assembly must be byte-identical to a serial loop —
    parallelism is an implementation detail, never a semantics axis."""
    from wcmbot.matching import search as search_mod

    template = _template_rgb()
    cfg = build_matcher_config({"cols": COLS, "rows": ROWS})
    engine = get_engine(cfg, _prepared(template))
    piece, mask, norm = _piece_from_cell(template, row=2, col=7, rot=90)
    pattern, mask_f = engine.piece_pattern(piece, mask)

    threaded = engine.search(pattern, mask_f, norm, cfg)
    monkeypatch.setattr(
        search_mod, "_run_parallel", lambda tasks: [task() for task in tasks]
    )
    serial = engine.search(pattern, mask_f, norm, cfg)

    assert [
        (m.score, m.rot, m.scale, m.tl, m.br, m.center, m.row, m.col) for m in threaded
    ] == [(m.score, m.rot, m.scale, m.tl, m.br, m.center, m.row, m.col) for m in serial]


def test_proximity_map_matches_scalar_reference():
    """The vectorized prior map must be bit-identical to the scalar formula
    (same floor/clamp as px_to_cell, same hypot) at every float position."""
    cfg = build_matcher_config({"cols": 7, "rows": 5})
    grid = register_grid((57, 93), cfg)  # non-square cells

    def scalar(cx: float, cy: float) -> float:
        row, col = grid.px_to_cell(cx, cy)
        gx, gy = grid.cell_center(row, col)
        max_dist = 0.5 * float(np.hypot(grid.cell_w, grid.cell_h))
        dist = float(np.hypot(cx - gx, cy - gy))
        return max(0.0, 1.0 - min(dist / max_dist, 1.0))

    for core_off in ((0.0, 0.0), (3.7, 12.25), (17.5, 0.1)):
        prox = _proximity_map(core_off, (23, 31), grid)
        ref = np.array(
            [
                [scalar(x + core_off[0], y + core_off[1]) for x in range(31)]
                for y in range(23)
            ]
        )
        np.testing.assert_array_equal(prox, ref)


def test_score_soft_ranks_by_combined_map():
    """A position within grid_weight of the raw peak but OUTSIDE the raw
    top-k must still win when the prior favours it — the top-k is taken on
    the full combined map, not on raw correlation (the Wave 2.5 fix)."""
    cfg = build_matcher_config({"cols": 8, "rows": 6, "grid_weight": 0.06})
    grid = register_grid((60, 80), cfg)  # 10x10 px cells
    res = np.zeros((51, 71), np.float32)
    # Raw winner + 12 fillers sit on cell corners (proximity exactly 0), so
    # the OLD raw-top-12 selection would exclude the true combined winner.
    res[10, 10] = 0.50  # raw peak, prox 0 -> combined 0.50
    fillers = [(10, x) for x in (20, 30, 40, 50)] + [
        (y, x) for y in (20, 30) for x in (10, 20, 30, 40)
    ]
    for y, x in fillers:
        res[y, x] = 0.49
    res[5, 5] = 0.48  # cell (1,1) centre, prox 1 -> combined 0.54: the winner

    matches = _score_soft(res, (0.0, 0.0), (0, 0), (10, 10), 0, 1.0, grid, cfg)
    top = matches[0]
    assert top.tl == (5, 5)
    assert (top.row, top.col) == (1, 1)
    assert top.score == pytest.approx(float(np.float32(0.48)) + 0.06, abs=1e-12)


def test_search_empty_when_pattern_too_big():
    template = _template_rgb()
    cfg = build_matcher_config({"cols": COLS, "rows": ROWS})
    engine = get_engine(cfg, _prepared(template))
    piece = np.zeros((1000, 1000, 3), np.uint8)
    mask = np.ones((1000, 1000), np.uint8)
    norm = PieceNorm(
        deskew_deg=0.0,
        core_side_px=10.0,  # tiny core -> huge scale -> pattern exceeds field
        tabs_x=0,
        tabs_y=0,
        core_corners=np.array([[0, 0], [999, 0], [999, 999], [0, 999]], float),
        side_profiles=["flat"] * 4,
    )
    pattern, mask_f = engine.piece_pattern(piece, mask)
    with pytest.raises(ValueError, match="no placement candidates"):
        engine.search(pattern, mask_f, norm, cfg)


def test_get_engine_unknown_raises():
    cfg = build_matcher_config({"engine": "ai"})
    with pytest.raises(ValueError, match="engine"):
        get_engine(cfg, _prepared(_template_rgb()))
