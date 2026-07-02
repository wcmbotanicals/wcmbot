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
from wcmbot.matching.representation import BinaryRepresentation
from wcmbot.matching.search import _rotate_point_quadrant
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
    rep = BinaryRepresentation()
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
    assert set(np.unique(final)) <= {0.0, 255.0}  # crisp: hard 0/255 only
    assert float(np.abs(final[0]).sum()) == 0.0  # masked-out rows stay zero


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
