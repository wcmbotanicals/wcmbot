"""Ground-truth gate against the NEW public API.

These are the ported correctness assertions (the non-negotiable gate). Ground
truth is loaded from ``eval/data/`` — the values are sacred and must never be
edited to make a regression pass (per AGENTS.md). The richer reporting version
lives in ``eval/harness.py``; this file is the pytest-shaped gate.

Until Wave 2 wires ``pipeline.find_piece_in_template_bgr``, the stub raises
``NotImplementedError`` and each case is marked **xfail** (so the suite is green
during Waves 0–1 and these assertions turn live automatically once implemented).
"""

from __future__ import annotations

import os

import pytest

from eval.harness import (
    REGISTRY,
    SingleCase,
    config_for,
    load_multipiece_expected,
    load_singles,
    set_match_count,
)
from wcmbot import find_piece_in_template
from wcmbot.imaging import load_bgr
from wcmbot.multipiece import iter_multipiece_payloads

SINGLES = load_singles()
MULTIPIECE = load_multipiece_expected()


def _xfail_if_unimplemented(exc: NotImplementedError) -> None:
    pytest.xfail(f"pipeline not yet implemented (Wave 2): {exc}")


@pytest.mark.e2e
@pytest.mark.parametrize(
    "case", SINGLES, ids=[f"{c.template_id}/{c.piece}" for c in SINGLES]
)
def test_single_piece_exact(case: SingleCase):
    spec = REGISTRY.get(case.template_id)
    piece_path = os.path.join(os.fspath(spec.piece_dirs[0]), case.piece)
    try:
        payload = find_piece_in_template(
            piece_image_path=piece_path,
            template_image_path=os.fspath(spec.template_path),
            knobs_x=None,
            knobs_y=None,
            infer_knobs=True,
            auto_align=True,
            matcher_config=config_for(case.template_id),
        )
    except NotImplementedError as exc:
        _xfail_if_unimplemented(exc)

    assert payload.matches, f"no matches for {case.piece}"
    top = payload.matches[0]
    assert payload.knobs_inferred, f"knob inference off for {case.piece}"
    assert payload.knobs_x == case.knobs_x, f"knobs_x mismatch for {case.piece}"
    assert payload.knobs_y == case.knobs_y, f"knobs_y mismatch for {case.piece}"
    assert top.rot == case.rot, f"rotation mismatch for {case.piece}"
    assert top.row == case.row, f"row mismatch for {case.piece}"
    assert top.col == case.col, f"col mismatch for {case.piece}"


@pytest.mark.e2e
@pytest.mark.parametrize("grid_fn", list(MULTIPIECE["grids"].keys()))
def test_multipiece_set_match(grid_fn: str):
    info = MULTIPIECE["grids"][grid_fn]
    spec = REGISTRY.get(MULTIPIECE["template_id"])
    cfg = config_for(MULTIPIECE["template_id"])
    tmpl = os.fspath(spec.template_path)
    grid_path = os.path.join(os.fspath(spec.piece_dirs[0]), grid_fn)
    grid_bgr = load_bgr(grid_path)

    # Crop+solve is owned by iter_multipiece_payloads; the test only consumes it.
    placed: list[tuple[int, int]] = []
    try:
        for _idx, payload in iter_multipiece_payloads(
            grid_bgr, tmpl, cfg, template_rotation=spec.default_rotation
        ):
            assert payload.matches, "no match returned for a region"
            top = payload.matches[0]
            placed.append((top.row, top.col))
    except NotImplementedError as exc:
        _xfail_if_unimplemented(exc)

    assert len(placed) == info["expected_count"], (
        f"expected {info['expected_count']} pieces, solved {len(placed)}"
    )
    expected = [tuple(v) for v in info["expected_cells"].values()]
    correct = set_match_count(placed, expected)
    assert correct >= info["minimum_correct"], (
        f"{grid_fn}: only {correct}/{info['expected_count']} set-matched "
        f"(need {info['minimum_correct']})"
    )
