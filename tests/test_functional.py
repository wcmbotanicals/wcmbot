"""Ground-truth gate against the NEW public API.

These are the ported correctness assertions (the non-negotiable gate). Ground
truth is loaded from ``eval/data/`` — the values are sacred and must never be
edited to make a regression pass (per AGENTS.md). The ratchet semantics live in
ONE place — ``eval.harness.gate_verdict`` (aggregate-first, user decision, Wave
2.5: overall matches outrank subsets) — and this file consumes that verdict
rather than re-spelling the comparisons, so the pytest gate and ``python -m
eval.harness`` can never disagree. The heavy runs happen once per module via
fixtures; the runners themselves exercise the public API (``prepare_template``
/ ``find_piece`` / ``iter_multipiece_payloads``).
"""

from __future__ import annotations

import pytest

from eval.harness import (
    gate_verdict,
    load_baseline,
    load_gate_record,
    run_multipiece,
    run_singles,
)
from wcmbot.imaging import load_bgr
from wcmbot.pipeline import find_piece, prepare_registered_template
from wcmbot.templates import load_template_registry

RECORD = load_gate_record()


@pytest.fixture(scope="module")
def singles_results():
    return run_singles()


@pytest.fixture(scope="module")
def multipiece_results():
    return run_multipiece()


@pytest.fixture(scope="module")
def verdict(singles_results, multipiece_results):
    return gate_verdict(singles_results, multipiece_results, load_baseline(), RECORD)


def _singles_misses(singles_results) -> list[str]:
    return [
        f"{r.case.template_id}/{r.case.piece}: got {r.detail}, expected "
        f"tabs=({r.case.tabs_x},{r.case.tabs_y}) rot={r.case.rot} "
        f"rc=({r.case.row},{r.case.col})"
        for r in singles_results
        if r.status != "ok"
    ]


@pytest.mark.e2e
def test_no_errors(singles_results, multipiece_results):
    errors = [
        (r.case.piece, r.detail) for r in singles_results if r.status == "error"
    ] + [(r.grid, r.detail) for r in multipiece_results if r.status == "error"]
    assert not errors, f"gate runs errored: {errors}"


@pytest.mark.e2e
def test_multipiece_grids_pass(multipiece_results):
    for r in multipiece_results:
        # GridResult.status encodes detected==expected + per-grid set-match
        # minimum + the tab floor on tab-checked grids (absolute floors —
        # these gate every full run alongside the aggregate ratchet).
        assert r.status == "ok", (
            f"{r.grid}: detected={r.detected}/{r.expected_count} "
            f"set-match={r.correct} (min {r.minimum}) "
            f"tabs={r.tab_correct} (min {r.tab_minimum})"
        )


@pytest.mark.e2e
def test_total_correct_meets_ratchet(verdict, singles_results):
    if RECORD is None:
        pytest.skip("no frozen baseline_gate.json yet (pre-adoption)")
    assert verdict["gate_total"], (
        f"aggregate ratchet broken: total {verdict['total_correct']} < frozen "
        f"{verdict['total_floor']}; singles misses: "
        f"{_singles_misses(singles_results)}"
    )


@pytest.mark.e2e
def test_overall_gate_passes(verdict, singles_results):
    # The harness's OVERALL verdict (aggregate ratchet + per-grid floors +
    # baseline anchor) — the same pass/fail `python -m eval.harness` reports.
    assert verdict["passed"], (
        f"gate verdict FAIL: {verdict}; singles misses: "
        f"{_singles_misses(singles_results)}"
    )


@pytest.mark.e2e
def test_maze_default_180_rotation_maps_a_known_piece(singles_results):
    """The app's maze template defaults to 180°, while the frozen singles
    are measured at 0°. Pin the real image/frame transform, not only grid math:
    the reported cell mirrors, AND the calibrated 180° lattice stays coherent
    with the search's own match centres (a pixel-index calibration map once
    put it ~1 px off them — cells still right, the soft prior quietly skewed).
    """
    case = next(r.case for r in singles_results if r.case.piece == "maze_piece_5.jpg")
    spec = load_template_registry().get(case.template_id)
    piece = load_bgr(str(spec.piece_dirs[0] / case.piece))
    cfg, at0 = prepare_registered_template(spec, rotation=0)
    _, at180 = prepare_registered_template(spec, rotation=spec.default_rotation)
    m0 = find_piece(piece, at0, cfg).matches[0]
    top = find_piece(piece, at180, cfg).matches[0]
    assert (top.row, top.col, top.rot) == (
        spec.rows + 1 - case.row,
        spec.cols + 1 - case.col,
        (case.rot + 180) % 360,
    )
    # Precondition: the same placement, mirrored pixel-for-pixel.
    h, w = at0.shape
    assert top.tl == (w - m0.br[0], h - m0.br[1])
    # Its core centre sits at the mirrored lattice position to within the
    # match scale (~0.035 px here); the pixel-index map was ~0.97 px off.
    g0, g180 = at0.grid, at180.grid
    u0 = (
        (m0.center[0] - g0.origin_x) / g0.cell_w,
        (m0.center[1] - g0.origin_y) / g0.cell_h,
    )
    u180 = (
        (top.center[0] - g180.origin_x) / g180.cell_w,
        (top.center[1] - g180.origin_y) / g180.cell_h,
    )
    assert abs(g0.cols - u0[0] - u180[0]) * g0.cell_w < 0.5
    assert abs(g0.rows - u0[1] - u180[1]) * g0.cell_h < 0.5
