"""Ground-truth gate against the NEW public API.

These are the ported correctness assertions (the non-negotiable gate). Ground
truth is loaded from ``eval/data/`` — the values are sacred and must never be
edited to make a regression pass (per AGENTS.md). The richer reporting version
lives in ``eval/harness.py``; this file is the pytest-shaped gate, asserting
the same **aggregate ratchet** semantics (user decision, Wave 2.5: overall
matches outrank subsets — a known-miss single must not redden the suite while
the frozen total is met). The heavy runs happen once per module via fixtures;
the runners themselves exercise the public API (``prepare_template`` /
``find_piece`` / ``iter_multipiece_payloads``).
"""

from __future__ import annotations

import pytest

from eval.harness import (
    load_gate_record,
    run_multipiece,
    run_singles,
)

RECORD = load_gate_record()


@pytest.fixture(scope="module")
def singles_results():
    return run_singles()


@pytest.fixture(scope="module")
def multipiece_results():
    return run_multipiece()


def _singles_floor(n_cases: int) -> int:
    # Before any frozen record exists, fall back to all-exact strictness.
    return RECORD["singles_correct"] if RECORD else n_cases


@pytest.mark.e2e
def test_singles_meet_ratchet(singles_results):
    errors = [r for r in singles_results if r.status == "error"]
    assert not errors, f"singles errored: {[(r.case.piece, r.detail) for r in errors]}"
    misses = [
        f"{r.case.template_id}/{r.case.piece}: got {r.detail}, expected "
        f"tabs=({r.case.tabs_x},{r.case.tabs_y}) rot={r.case.rot} "
        f"rc=({r.case.row},{r.case.col})"
        for r in singles_results
        if r.status != "ok"
    ]
    n_ok = len(singles_results) - len(misses)
    floor = _singles_floor(len(singles_results))
    assert n_ok >= floor, (
        f"singles ratchet broken: {n_ok}/{len(singles_results)} exact "
        f"(frozen floor {floor}); misses: {misses}"
    )


@pytest.mark.e2e
def test_multipiece_grids_pass(multipiece_results):
    for r in multipiece_results:
        assert r.status != "error", f"{r.grid} errored: {r.detail}"
        # GridResult.status encodes detected==expected + per-grid set-match
        # minimum + the tab floor on tab-checked grids.
        assert r.status == "ok", (
            f"{r.grid}: detected={r.detected}/{r.expected_count} "
            f"set-match={r.correct} (min {r.minimum}) "
            f"tabs={r.tab_correct} (min {r.tab_minimum})"
        )


@pytest.mark.e2e
def test_total_correct_meets_ratchet(singles_results, multipiece_results):
    if RECORD is None:
        pytest.skip("no frozen baseline_gate.json yet (pre-adoption)")
    total = sum(r.status == "ok" for r in singles_results) + sum(
        r.correct for r in multipiece_results
    )
    assert total >= RECORD["total_correct"], (
        f"aggregate ratchet broken: total {total} < frozen {RECORD['total_correct']}"
    )
