"""Fast contract tests for correctness-gate fail-closed behavior."""

from __future__ import annotations

import math

import pytest

from eval import harness


def _single(
    piece: str = "piece.jpg", score: float | None = 1.0
) -> harness.SingleResult:
    case = harness.SingleCase("puzzle", piece, 1, 1, 0, 1, 1)
    return harness.SingleResult(case, "ok", tabs_ok=True, score=score)


def test_gate_rejects_incomplete_and_nonfinite_score_anchors():
    result = _single()
    incomplete = harness.gate_verdict([result], [], {}, None)
    assert not incomplete["passed"]
    assert incomplete["errors"]
    assert incomplete["baseline_errors"]

    nonfinite = harness.gate_verdict(
        [result], [], {("puzzle", "piece.jpg"): math.nan}, None
    )
    assert not nonfinite["passed"]
    assert nonfinite["baseline_errors"]

    missing_current = harness.gate_verdict(
        [_single(score=None)], [], {("puzzle", "piece.jpg"): 1.0}, None
    )
    assert not missing_current["passed"]
    assert "current scores" in missing_current["baseline_errors"][0]


def test_gate_allows_only_explicit_jitter_anchor_skip():
    verdict = harness.gate_verdict([_single()], [], None, None)
    assert verdict["anchor_skipped"]
    assert verdict["passed"]

    invalid = harness.gate_verdict([_single(score=math.nan)], [], None, None)
    assert invalid["anchor_skipped"]
    assert not invalid["passed"]
    assert "current scores" in invalid["baseline_errors"][0]


def test_load_baseline_requires_file(monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "BASELINE_CSV", tmp_path / "missing.csv")
    with pytest.raises(FileNotFoundError, match="Required score baseline"):
        harness.load_baseline()


def test_freeze_is_the_explicit_missing_baseline_bootstrap(monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "BASELINE_CSV", tmp_path / "missing.csv")
    baseline, reason = harness._baseline_for_run(jitter_px=0, freeze_baseline=True)
    assert baseline is None
    assert "--freeze-baseline bootstrap" in reason
    with pytest.raises(FileNotFoundError):
        harness._baseline_for_run(jitter_px=0, freeze_baseline=False)


def test_load_baseline_rejects_duplicates(monkeypatch, tmp_path):
    baseline = tmp_path / "baseline.csv"
    baseline.write_text(
        "template_id,piece,score,correct\n"
        "puzzle,piece.jpg,1.0,1\n"
        "puzzle,piece.jpg,1.0,1\n"
    )
    monkeypatch.setattr(harness, "BASELINE_CSV", baseline)
    monkeypatch.setattr(
        harness,
        "load_singles",
        lambda: [harness.SingleCase("puzzle", "piece.jpg", 1, 1, 0, 1, 1)],
    )
    with pytest.raises(ValueError, match="Duplicate"):
        harness.load_baseline()


def test_negative_jitter_is_an_argparse_error():
    with pytest.raises(SystemExit) as exc:
        harness.main(["--singles", "--jitter", "-1"])
    assert exc.value.code == 2
