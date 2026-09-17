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
def test_sample_default_180_rotation_maps_a_known_piece(singles_results):
    """The app's sample template defaults to 180°, while the frozen singles
    are measured at 0°. Pin the real image/frame transform, not only grid math.
    """
    case = next(
        r.case for r in singles_results if r.case.template_id == "sample_puzzle"
    )
    spec = load_template_registry().get(case.template_id)
    cfg, prepared = prepare_registered_template(spec, rotation=spec.default_rotation)
    payload = find_piece(load_bgr(str(spec.piece_dirs[0] / case.piece)), prepared, cfg)
    top = payload.matches[0]
    assert (top.row, top.col, top.rot) == (
        spec.rows + 1 - case.row,
        spec.cols + 1 - case.col,
        (case.rot + 180) % 360,
    )
