"""The correctness gate.

Runs every frozen ground-truth case against the **new** public API and reports:
  * single-piece exact accuracy on (tabs_x, tabs_y, rot, row, col)  [20 cases]
  * multipiece set-match accuracy (1:1 placed->expected cells)        [2 grids]
  * tab-inference accuracy: per-piece on the singles, and on the tab-checked
    multipiece grid where the floor (``minimum_tab_correct``) is part of the
    hard gate
  * top1-top2 confidence margin; absolute score vs the frozen ``baseline.csv``
    anchor (see _report_singles)
  * runtime

The hard gate (user decision, Wave 2.5) is the **aggregate ratchet**: total
correct over all gate cases — singles exact + multipiece set-match — must
meet or beat the frozen ``baseline_gate.json`` record ("overall matches
outrank subsets"), alongside the per-grid multipiece minima + tab floor and
the per-piece score anchor. Failing cases are named, never hidden.

``baseline.csv`` + ``baseline_gate.json`` are frozen from a gate-green FULL
run of the adopted combo (regenerate deliberately via ``--freeze-baseline``;
it refuses sweeps/stress runs and any run that does not meet the ratchet).
The original legacy-matcher scores live on as ``baseline_legacy.csv``
(history only, not loaded: the legacy "binary" mixed two imageries and
several grass values came from its low-score fallback path, so its
magnitudes anchor nothing). Ground-truth positions are sacred and must never
be altered; ``minimum_*``/ratchet values are gate *thresholds*, not ground
truth.

The runners are **sweepable**: every runner takes an ``overrides`` dict
layered onto each template's registry config via ``templates.config_for_spec``
— e.g. ``{"grid_weight": 0.03, "seg_mode": "bg_distance"}`` — and returns
dataclass results a driver script can aggregate (``--json`` emits them
directly). This is how the Wave-2 bake-off picked the shipped combo; the
losing axes' code is deleted, so the former axis keys no longer exist.

Usage:
    python -m eval.harness                              # full gate
    python -m eval.harness --singles                    # singles only (fast)
    python -m eval.harness --tabs-only                  # segment+normalize only:
                                                        # real-piece tab accuracy
    python -m eval.harness --override grid_weight=0.03 --json
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from wcmbot import MatcherConfig, PreparedTemplate, find_piece, prepare_template
from wcmbot.imaging import load_bgr
from wcmbot.multipiece import iter_multipiece_payloads, iter_region_crops
from wcmbot.pipeline import piece_front_end, prepare_registered_template
from wcmbot.templates import config_for_spec, load_template_registry

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BASELINE_CSV = HERE / "baseline.csv"
GATE_RECORD_JSON = HERE / "baseline_gate.json"
SCORE_EPSILON = 0.01  # tolerance for the baseline anchor (see _report_singles)

REGISTRY = load_template_registry()


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
@dataclass
class SingleCase:
    template_id: str
    piece: str
    tabs_x: int
    tabs_y: int
    rot: int
    row: int
    col: int


def load_singles() -> list[SingleCase]:
    out: list[SingleCase] = []
    with open(DATA / "singles.csv", newline="") as f:
        for r in csv.DictReader(f):
            out.append(
                SingleCase(
                    template_id=r["template_id"],
                    piece=r["piece"],
                    tabs_x=int(r["tabs_x"]),
                    tabs_y=int(r["tabs_y"]),
                    rot=int(r["rot"]),
                    row=int(r["row"]),
                    col=int(r["col"]),
                )
            )
    return out


def load_baseline() -> dict[tuple[str, str], float]:
    """Per-piece anchor values: top-1 ``score`` of the adopted combo, frozen
    at a gate-green run (``--freeze-baseline``). New-vs-frozen is like-for-
    like by construction — same representation, same grid prior."""
    if not BASELINE_CSV.exists():
        raise FileNotFoundError(
            f"Required score baseline is missing: {BASELINE_CSV}. "
            "Restore it or deliberately freeze a new accepted baseline."
        )
    out: dict[tuple[str, str], float] = {}
    with open(BASELINE_CSV, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["template_id"], r["piece"])
            if key in out:
                raise ValueError(f"Duplicate score baseline row: {key[0]}/{key[1]}")
            score = float(r["score"])
            if not math.isfinite(score):
                raise ValueError(
                    f"Non-finite score baseline: {key[0]}/{key[1]}={score!r}"
                )
            out[key] = score
    expected = {(case.template_id, case.piece) for case in load_singles()}
    actual = set(out)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            "Score baseline coverage does not exactly match singles.csv "
            f"(missing={missing}, extra={extra})"
        )
    return out


def load_gate_record() -> dict | None:
    """The frozen aggregate ratchet (written by ``--freeze-baseline``):
    ``total_correct`` over ALL gate cases (singles + multipiece set-match)
    and its ``singles_correct`` component. The gate requires meeting or
    beating these — "overall matches outrank subsets": a change that fixes
    three cases and breaks one passes; any net regression fails. ``None``
    (not yet frozen) falls back to all-singles-exact strictness."""
    if not GATE_RECORD_JSON.exists():
        return None
    return json.loads(GATE_RECORD_JSON.read_text())


def load_multipiece_expected() -> dict:
    return json.loads((DATA / "multipiece_expected.json").read_text())


def config_for(
    template_id: str, overrides: dict[str, object] | None = None
) -> MatcherConfig:
    """Registry config for a template, with optional sweep overrides on top."""
    return config_for_spec(REGISTRY.get(template_id), overrides)


def _piece_path(template_id: str, filename: str) -> str:
    spec = REGISTRY.get(template_id)
    return os.path.join(os.fspath(spec.piece_dirs[0]), filename)


def set_match_count(
    placed: list[tuple[int, int]], expected: list[tuple[int, int]]
) -> int:
    """1:1 set-match: size of the multiset intersection."""
    return sum((Counter(placed) & Counter(expected)).values())


# --------------------------------------------------------------------------- #
# runners
# --------------------------------------------------------------------------- #
@dataclass
class SingleResult:
    case: SingleCase
    status: str  # "ok" | "wrong" | "error"
    detail: str = ""
    tabs_ok: bool | None = None  # tab inference alone (subset of exactness)
    score: float | None = None  # top-1 score (anchored vs baseline.csv)
    margin: float | None = None  # top1 - top2 confidence separation
    runtime_s: float = 0.0


def _jitter_template(template_bgr, jitter_px: int):
    """Shift the template content by ``jitter_px`` in x and y (cropping the
    leading rows/cols) to simulate grid-registration error: every cell centre
    moves relative to the truth. Used to stress the grid scoring — a robust
    grid prior must tolerate a few px of registration slack."""
    if jitter_px <= 0:
        return template_bgr
    return template_bgr[jitter_px:, jitter_px:]


def run_singles(
    overrides: dict[str, object] | None = None, jitter_px: int = 0
) -> list[SingleResult]:
    cases = load_singles()
    results: list[SingleResult] = []
    prepared: dict[
        str, PreparedTemplate
    ] = {}  # once per template (singles solve at rotation 0)
    for c in cases:
        spec = REGISTRY.get(c.template_id)
        cfg = config_for(c.template_id, overrides)
        t = time.time()
        try:
            if c.template_id not in prepared:
                prepared[c.template_id] = prepare_template(
                    _jitter_template(
                        load_bgr(os.fspath(spec.template_path)), jitter_px
                    ),
                    cfg,
                )
            payload = find_piece(
                load_bgr(_piece_path(c.template_id, c.piece)),
                prepared[c.template_id],
                cfg,
            )
            dt = time.time() - t
            top = payload.matches[0]
            tabs_ok = (payload.tabs_x, payload.tabs_y) == (c.tabs_x, c.tabs_y)
            ok = tabs_ok and top.rot == c.rot and top.row == c.row and top.col == c.col
            # top1-top2 separation: comparable across representations as a
            # "placement confidence", unlike the absolute top-1 magnitude.
            margin = (
                float(top.score - payload.matches[1].score)
                if len(payload.matches) > 1
                else None
            )
            detail = (
                f"tabs=({payload.tabs_x},{payload.tabs_y}) rot={top.rot} "
                f"rc=({top.row},{top.col})"
            )
            results.append(
                SingleResult(
                    c,
                    "ok" if ok else "wrong",
                    detail,
                    tabs_ok,
                    float(top.score),
                    margin,
                    dt,
                )
            )
        except NotImplementedError as exc:
            results.append(SingleResult(c, "error", f"NOT IMPLEMENTED: {exc}"))
        except Exception as exc:  # noqa: BLE001 - harness reports, never crashes
            results.append(SingleResult(c, "error", f"{type(exc).__name__}: {exc}"))
    return results


@dataclass
class GridResult:
    grid: str
    status: str  # "ok" | "wrong" | "error"
    detected: int = 0
    expected_count: int = 0
    correct: int = 0
    minimum: int = 0
    tab_correct: int | None = None
    tab_minimum: int | None = None  # the gated tab floor (None = not tab-checked)
    detail: str = ""
    runtime_s: float = 0.0


def run_multipiece(overrides: dict[str, object] | None = None) -> list[GridResult]:
    spec_data = load_multipiece_expected()
    template_id = spec_data["template_id"]
    spec = REGISTRY.get(template_id)
    # Prepare the template once (multipiece solves at the registry default_rotation).
    cfg, prepared = prepare_registered_template(
        spec, rotation=spec.default_rotation, extra_overrides=overrides
    )
    results: list[GridResult] = []

    for grid_fn, info in spec_data["grids"].items():
        expected_cells = {int(k): tuple(v) for k, v in info["expected_cells"].items()}
        expected_tabs = {
            int(k): tuple(v) for k, v in info.get("expected_tabs", {}).items()
        }
        check_tabs = bool(info.get("check_tabs"))
        tab_minimum = int(info["minimum_tab_correct"]) if check_tabs else None
        t = time.time()
        try:
            grid_bgr = load_bgr(_piece_path(template_id, grid_fn))

            placed: list[tuple[int, int]] = []
            tab_correct = 0
            detected = 0
            # Multipiece crop+solve is owned by iter_multipiece_payloads; the
            # harness only consumes payloads and scores the set-match.
            for idx, _region, payload in iter_multipiece_payloads(
                grid_bgr, prepared, cfg
            ):
                detected += 1
                top = payload.matches[0]
                placed.append((top.row, top.col))
                if (
                    check_tabs
                    and idx in expected_tabs
                    and (payload.tabs_x, payload.tabs_y) == expected_tabs[idx]
                ):
                    tab_correct += 1

            correct = set_match_count(placed, list(expected_cells.values()))
            dt = time.time() - t
            # The tab floor is part of the hard gate on tab-checked grids
            # (plan: "Tab inference: floor >= 12/25").
            tabs_pass = (tab_minimum is None) or tab_correct >= tab_minimum
            status = (
                "ok"
                if (
                    detected == info["expected_count"]
                    and correct >= info["minimum_correct"]
                    and tabs_pass
                )
                else "wrong"
            )
            results.append(
                GridResult(
                    grid=grid_fn,
                    status=status,
                    detected=detected,
                    expected_count=info["expected_count"],
                    correct=correct,
                    minimum=info["minimum_correct"],
                    tab_correct=tab_correct if check_tabs else None,
                    tab_minimum=tab_minimum,
                    runtime_s=dt,
                )
            )
        except NotImplementedError as exc:
            results.append(
                GridResult(
                    grid=grid_fn, status="error", detail=f"NOT IMPLEMENTED: {exc}"
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                GridResult(
                    grid=grid_fn, status="error", detail=f"{type(exc).__name__}: {exc}"
                )
            )
    return results


@dataclass
class TabResult:
    """One segment+normalize tab measurement (no matching pipeline involved)."""

    source: str  # "singles" or the multipiece grid filename
    template_id: str
    piece: str  # piece filename, or "region <idx>" for multipiece crops
    expected: tuple[int, int]
    got: tuple[int, int] | None = None
    ok: bool = False
    deskew_deg: float | None = None
    detail: str = ""


def run_tabs_only(overrides: dict[str, object] | None = None) -> list[TabResult]:
    """Measure segment -> normalize tab accuracy on the real ground-truth pieces
    without the matching pipeline.

    This isolates the front-end on real photos: the 20 singles plus the
    tab-checked multipiece crops (via ``iter_region_crops``, so the pad/crop
    math is the production one). Multipiece expected tabs are keyed by 1-based
    region index — the same keying the gate uses.
    """
    results: list[TabResult] = []

    def measure(
        source: str,
        template_id: str,
        piece_label: str,
        piece_bgr,
        expected: tuple[int, int],
    ) -> None:
        cfg = config_for(template_id, overrides)
        res = TabResult(source, template_id, piece_label, expected)
        try:
            _, _, norm = piece_front_end(piece_bgr, cfg)
            res.got = (norm.tabs_x, norm.tabs_y)
            res.ok = res.got == expected
            res.deskew_deg = norm.deskew_deg
        except Exception as exc:  # noqa: BLE001 - harness reports, never crashes
            res.detail = f"{type(exc).__name__}: {exc}"
        results.append(res)

    for c in load_singles():
        piece_bgr = load_bgr(_piece_path(c.template_id, c.piece))
        measure("singles", c.template_id, c.piece, piece_bgr, (c.tabs_x, c.tabs_y))

    spec_data = load_multipiece_expected()
    template_id = spec_data["template_id"]
    for grid_fn, info in spec_data["grids"].items():
        if not info.get("check_tabs"):
            continue
        expected_tabs = {int(k): tuple(v) for k, v in info["expected_tabs"].items()}
        grid_bgr = load_bgr(_piece_path(template_id, grid_fn))
        cfg = config_for(template_id, overrides)
        for idx, _region, crop_bgr in iter_region_crops(grid_bgr, cfg):
            if idx in expected_tabs:
                measure(
                    grid_fn, template_id, f"region {idx}", crop_bgr, expected_tabs[idx]
                )
    return results


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _anchor_regressed(r: SingleResult, base: float | None) -> bool:
    """A correct placement whose absolute score dropped below its frozen anchor
    (beyond ``SCORE_EPSILON``) — a silent match-quality regression."""
    return (
        r.status == "ok"
        and base is not None
        and r.score is not None
        and r.score < base - SCORE_EPSILON
    )


def gate_verdict(
    singles: list[SingleResult],
    multi: list[GridResult],
    baseline: dict[tuple[str, str], float] | None,
    record: dict | None,
) -> dict:
    """The gate verdict as pure data — the ONE implementation of the ratchet
    semantics (the human report, --json, --freeze-baseline's refusals and the
    pytest gate all consume it; nothing re-spells the comparisons).

    The hard gate is CORRECTNESS as an **aggregate ratchet** (user decision,
    Wave 2.5 — overall matches outrank subsets): on a FULL run,
    ``total_correct`` over all gate cases (singles exact + multipiece
    set-match) must meet or beat the frozen record, alongside the per-grid
    multipiece minima + tab floor. The singles component is reported but does
    NOT gate a full run — a change trading one single for two multipiece
    correct (net +1) passes, exactly as the re-spec intends. Singles-only
    runs (``--singles``) have no total, so they ratchet on the singles
    component alone (``singles_gated`` says which regime applied). Before any
    record is frozen the gate falls back to all-singles-exact. The baseline
    anchor guards against silent match-quality drops on top; the top1-top2
    margin is reported per piece as the confidence signal; failing cases are
    named in the report.
    """
    n_ok = sum(r.status == "ok" for r in singles)
    n_err = sum(r.status == "error" for r in singles)
    expected_baseline = {(r.case.template_id, r.case.piece) for r in singles}
    baseline_errors: list[str] = []
    invalid_current = sorted(
        (r.case.template_id, r.case.piece)
        for r in singles
        if r.status == "ok" and (r.score is None or not math.isfinite(r.score))
    )
    if invalid_current:
        baseline_errors.append(f"missing/non-finite current scores: {invalid_current}")
    if baseline is not None:
        actual_baseline = set(baseline)
        if actual_baseline != expected_baseline:
            missing = sorted(expected_baseline - actual_baseline)
            extra = sorted(actual_baseline - expected_baseline)
            baseline_errors.append(
                f"coverage mismatch: missing={missing}, extra={extra}"
            )
        nonfinite = sorted(
            key for key, value in baseline.items() if not math.isfinite(value)
        )
        if nonfinite:
            baseline_errors.append(f"non-finite scores: {nonfinite}")
    anchor_regressions = [
        r.case.piece
        for r in singles
        if baseline is not None
        and _anchor_regressed(r, baseline.get((r.case.template_id, r.case.piece)))
    ]
    singles_floor = record["singles_correct"] if record else len(singles)
    gate_singles = n_ok >= singles_floor
    multi_all_pass = all(r.status == "ok" for r in multi)
    errors = bool(n_err) or any(r.status == "error" for r in multi)
    total = n_ok + sum(r.correct for r in multi) if multi else None
    total_floor = record["total_correct"] if (record and multi) else None
    gate_total = total_floor is None or total >= total_floor
    singles_gated = not multi  # only --singles runs gate on the component
    passed = (
        (gate_singles if singles_gated else True)
        and multi_all_pass
        and gate_total
        and not anchor_regressions
        and not baseline_errors
    )
    return {
        "singles_exact": n_ok,
        "singles_total": len(singles),
        "singles_floor": singles_floor,
        "singles_gated": singles_gated,
        "singles_tabs_ok": sum(bool(r.tabs_ok) for r in singles),
        "total_correct": total,
        "total_floor": total_floor,
        "anchor_regressions": anchor_regressions,
        "anchor_skipped": baseline is None,
        "baseline_errors": baseline_errors,
        "gate_singles": gate_singles,
        "gate_multipiece": multi_all_pass,
        "gate_total": gate_total,
        "errors": errors or bool(baseline_errors),
        "passed": passed and not errors,
    }


def _report_singles(
    results: list[SingleResult], baseline: dict[tuple[str, str], float]
) -> None:
    """Report single-piece results (see ``gate_verdict`` for the gate logic).

    * the absolute top-1 ``score`` is anchored against ``baseline.csv``
      (frozen from a gate-green run of the adopted combo, so the comparison
      is like-for-like); a drop beyond ``SCORE_EPSILON`` flags a silent
      match-quality regression even when the placement stays correct;
    * the top1-top2 ``margin`` is reported per piece as the confidence
      signal (a correct placement that wins by a healthy margin is robust).
    """
    print("\n=== SINGLE PIECES (exact tabs+rot+row+col) ===")
    n_ok = n_err = n_tabs_ok = 0
    for r in results:
        base = baseline.get((r.case.template_id, r.case.piece))
        flag = {"ok": "PASS", "wrong": "FAIL", "error": "ERR "}[r.status]
        score_str = f"{r.score:.4f}" if r.score is not None else "  -  "
        base_str = f"{base:.4f}" if base is not None else "  -  "
        margin_str = f"{r.margin:.4f}" if r.margin is not None else "  -  "
        reg = (
            f"  <-- ANCHOR REGRESSION (base {base:.4f})"
            if _anchor_regressed(r, base)
            else ""
        )
        print(
            f"  [{flag}] {r.case.template_id:13s} {r.case.piece:18s} "
            f"score={score_str} margin={margin_str} base={base_str} {r.detail}{reg}"
        )
        if r.status == "ok":
            n_ok += 1
        elif r.status == "error":
            n_err += 1
        if r.tabs_ok:
            n_tabs_ok += 1
    print(f"  -> {n_ok}/{len(results)} exact  ({n_err} errored)")
    print(f"  -> tabs alone: {n_tabs_ok}/{len(results)}")
    times = sorted(r.runtime_s for r in results if r.status != "error")
    if times:
        p95 = times[min(len(times) - 1, max(0, -(-95 * len(times) // 100) - 1))]
        print(
            f"  -> runtime: mean {sum(times) / len(times):.2f}s  "
            f"p95 {p95:.2f}s  total {sum(times):.1f}s"
        )


def _report_multipiece(results: list[GridResult]) -> dict:
    print("\n=== MULTIPIECE (set-match) ===")
    all_pass = True
    any_err = False
    for r in results:
        if r.status == "error":
            print(f"  [ERR ] {r.grid}: {r.detail}")
            all_pass = False
            any_err = True
            continue
        flag = "PASS" if r.status == "ok" else "FAIL"
        tab = (
            f" tabs={r.tab_correct} (min {r.tab_minimum})"
            if r.tab_correct is not None
            else ""
        )
        print(
            f"  [{flag}] {r.grid}: detected={r.detected}/{r.expected_count} "
            f"set-match={r.correct}/{r.expected_count} (min {r.minimum}){tab} "
            f"[{r.runtime_s:.1f}s]"
        )
        if r.status != "ok":
            all_pass = False
    return {"all_pass": all_pass, "errors": any_err}


def _report_tabs_only(results: list[TabResult]) -> dict:
    print("\n=== TABS ONLY (segment -> normalize, no matching) ===")
    summary: dict[str, list[int]] = {}  # source -> [ok, n]
    for r in results:
        flag = "PASS" if r.ok else ("ERR " if r.detail else "FAIL")
        got = f"({r.got[0]},{r.got[1]})" if r.got is not None else "  -  "
        deskew = f" deskew={r.deskew_deg:+.1f}°" if r.deskew_deg is not None else ""
        print(
            f"  [{flag}] {r.source:20s} {r.piece:18s} "
            f"expected=({r.expected[0]},{r.expected[1]}) got={got}{deskew} {r.detail}"
        )
        bucket = summary.setdefault(r.source, [0, 0])
        bucket[0] += int(r.ok)
        bucket[1] += 1
    parts = [f"{src}: {ok}/{n}" for src, (ok, n) in summary.items()]
    total_ok = sum(ok for ok, _ in summary.values())
    total_n = sum(n for _, n in summary.values())
    print(f"\n  --- tab accuracy: {'  '.join(parts)}  TOTAL {total_ok}/{total_n}")
    return summary


def _parse_overrides(pairs: list[str]) -> dict[str, object]:
    """Parse repeated ``--override key=value`` flags; values are Python literals
    where possible (``grid_weight=0.03`` and ``seg_mode=bg_distance`` both work)."""
    out: dict[str, object] = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--override expects key=value, got {pair!r}")
        try:
            out[key] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            out[key] = raw  # bare strings (e.g. edge) stay strings
    return out


def _nonnegative_int(text: str) -> int:
    """argparse type for a non-negative pixel count."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a non-negative integer") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return value


def _baseline_for_run(
    *, jitter_px: int, freeze_baseline: bool
) -> tuple[dict[tuple[str, str], float] | None, str | None]:
    """Resolve the anchor, allowing only explicit stress/bootstrap skips."""
    if jitter_px > 0:
        return None, "--jitter shifts all scores"
    try:
        return load_baseline(), None
    except (FileNotFoundError, ValueError) as exc:
        if not freeze_baseline:
            raise
        return None, f"--freeze-baseline bootstrap: {exc}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WCMBot correctness gate")
    ap.add_argument(
        "--singles", action="store_true", help="singles only (skip multipiece)"
    )
    ap.add_argument(
        "--tabs-only",
        action="store_true",
        help="segment+normalize tab accuracy (no matching; diagnostic, not the gate)",
    )
    ap.add_argument(
        "--freeze-baseline",
        action="store_true",
        help="write eval/baseline.csv + baseline_gate.json from this run — "
        "full runs only, and refused unless the hard gate holds (per-grid "
        "floors + aggregate total meet-or-beat; the score anchor warns "
        "rather than refuses); anchors a new accepted combo deliberately",
    )
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="matcher-config override layered onto every template's registry "
        "config (repeatable) — the sweep channel",
    )
    ap.add_argument(
        "--jitter",
        type=_nonnegative_int,
        default=0,
        metavar="PX",
        help="shift the template by PX px before grid registration (singles "
        "only) — the registration-jitter robustness stress",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="emit results + gate verdict as one JSON document on stdout, "
        "suppressing the human report",
    )
    args = ap.parse_args(argv)
    overrides = _parse_overrides(args.override)

    if args.tabs_only:
        tabs = run_tabs_only(overrides)
        if args.json:
            print(json.dumps([asdict(r) for r in tabs], indent=2))
        else:
            _report_tabs_only(tabs)
        # Diagnostic mode (pre-gate): fail only on hard errors, not accuracy.
        return 2 if any(r.detail for r in tabs) else 0

    # Under --jitter the template content is shifted, so absolute scores drop
    # by construction — the anchor would only compare apples to moved apples.
    # The jitter stress is about exactness counts, not score magnitudes.
    baseline, baseline_skip_reason = _baseline_for_run(
        jitter_px=args.jitter, freeze_baseline=args.freeze_baseline
    )
    if baseline_skip_reason and args.freeze_baseline:
        print(f"baseline anchor skipped: {baseline_skip_reason}", file=sys.stderr)
    record = load_gate_record()
    singles = run_singles(overrides, jitter_px=args.jitter)
    multi = [] if args.singles else run_multipiece(overrides)
    verdict = gate_verdict(singles, multi, baseline, record)

    if args.json:
        # One parseable JSON document on stdout, nothing else (notices below
        # go to stderr).
        print(
            json.dumps(
                {
                    "overrides": overrides,
                    "singles": [asdict(r) for r in singles],
                    "multipiece": [asdict(r) for r in multi],
                    "gate": verdict,
                },
                indent=2,
            )
        )
    else:
        _report_singles(singles, baseline or {})
        if not args.singles:
            _report_multipiece(multi)
        print("\n=== GATE ===")
        if verdict["errors"]:
            print(
                "  ERRORS during evaluation — gate cannot pass (see ERR lines above)."
            )
        else:
            if verdict["singles_gated"]:
                print(
                    f"  singles: {'PASS' if verdict['gate_singles'] else 'FAIL'} "
                    f"({verdict['singles_exact']}/{verdict['singles_total']} exact, "
                    f"ratchet >= {verdict['singles_floor']})"
                )
            else:
                # Full runs gate on the aggregate (overall matches outrank
                # subsets) — the singles count is informational here.
                print(
                    f"  singles: {verdict['singles_exact']}/"
                    f"{verdict['singles_total']} exact "
                    f"(informational — full runs gate on the total)"
                )
            print(
                f"  multipiece (per-grid min + tab floor): "
                f"{'PASS' if verdict['gate_multipiece'] else 'FAIL'}"
            )
            if verdict["total_correct"] is not None:
                floor = verdict["total_floor"]
                floor_str = f"ratchet >= {floor}" if floor is not None else "no record"
                print(
                    f"  total correct (aggregate): "
                    f"{'PASS' if verdict['gate_total'] else 'FAIL'} "
                    f"({verdict['total_correct']}, {floor_str})"
                )
            if verdict["baseline_errors"]:
                print(
                    f"  baseline anchor: FAIL ({'; '.join(verdict['baseline_errors'])})"
                )
            elif verdict["anchor_skipped"]:
                print(f"  baseline anchor: SKIPPED ({baseline_skip_reason})")
            elif verdict["anchor_regressions"]:
                print(
                    f"  baseline anchor: FAIL "
                    f"({len(verdict['anchor_regressions'])} regressed)"
                )
            else:
                print("  baseline anchor: PASS")
            print(f"  OVERALL: {'PASS ✅' if verdict['passed'] else 'FAIL ❌'}")

    if verdict["errors"]:
        return 2

    if args.freeze_baseline:
        # Freezing re-anchors the ratchet + score anchor: deliberate, full-run
        # only, and meet-or-beat — never from a sweep/stress configuration.
        # The refusal conditions are the representation-independent hard ones;
        # the score anchor is what the freeze REWRITES (across an adopted
        # combo change the old magnitudes are not like-for-like), so anchor
        # regressions warn rather than refuse.
        refusal = None
        if args.singles or args.jitter or overrides:
            refusal = "full run required (no --singles/--jitter/--override)"
        elif not verdict["gate_multipiece"]:
            refusal = "multipiece minima/tab floor not met"
        elif not verdict["gate_total"]:
            refusal = (
                f"total {verdict['total_correct']} below the frozen ratchet "
                f"{verdict['total_floor']} (meet-or-beat)"
            )
        if refusal:
            print(f"--freeze-baseline REFUSED: {refusal}.", file=sys.stderr)
            return 1
        if verdict["anchor_regressions"]:
            print(
                "freeze note: score anchor rewritten despite regressions vs "
                f"the OLD baseline ({', '.join(verdict['anchor_regressions'])}) "
                "— expected when adopting a new combo, alarming otherwise.",
                file=sys.stderr,
            )
        with open(BASELINE_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["template_id", "piece", "score", "correct"])
            for r in singles:
                writer.writerow(
                    [
                        r.case.template_id,
                        r.case.piece,
                        f"{r.score:.6f}",
                        int(r.status == "ok"),
                    ]
                )
        GATE_RECORD_JSON.write_text(
            json.dumps(
                {
                    "_comment": "Frozen aggregate ratchet (--freeze-baseline). "
                    "The gate requires meeting or beating these counts — "
                    "overall matches outrank subsets. Update only via a "
                    "deliberate freeze of an accepted full gate-green run.",
                    "total_correct": verdict["total_correct"],
                    "singles_correct": verdict["singles_exact"],
                    "multipiece_correct": {r.grid: r.correct for r in multi},
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"baseline frozen -> {BASELINE_CSV} ({len(singles)} rows) + "
            f"{GATE_RECORD_JSON} (total {verdict['total_correct']})",
            file=sys.stderr,
        )
        return 0

    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
