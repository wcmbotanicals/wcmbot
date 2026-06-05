"""The correctness gate.

Runs every frozen ground-truth case against the **new** public API and reports:
  * single-piece exact accuracy on (tabs_x, tabs_y, rot, row, col)  [20 cases]
  * multipiece set-match accuracy (1:1 placed->expected cells)        [2 grids]
  * tab-inference accuracy on the matched pairs
  * top1-top2 confidence margin (representation-invariant); absolute score vs
    ``baseline.csv`` only as a B0 reproduction anchor (see _report_singles)
  * runtime

The baseline was generated from the legacy matcher *before* migration (the plan
assumed ``tmp/matching_score_table.csv`` existed; it did not, so we froze it
here). Ground-truth positions are sacred and must never be altered.

Usage:
    python -m eval.harness            # full gate, exit non-zero on failure
    python -m eval.harness --singles  # singles only (fast)

Wave-2 will add jitter-resilience stress (registration / core-centre noise) for
the D-axis grid-scoring bake-off; the hook is :func:`run_singles` (jitter param).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from wcmbot import MatcherConfig, PreparedTemplate, find_piece, prepare_template
from wcmbot.imaging import load_bgr
from wcmbot.multipiece import iter_multipiece_payloads
from wcmbot.templates import config_for_spec, load_template_registry

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BASELINE_CSV = HERE / "baseline.csv"
SCORE_EPSILON = (
    0.01  # tolerance for the B0 reproduction anchor only (see _report_singles)
)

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
    out: dict[tuple[str, str], float] = {}
    if not BASELINE_CSV.exists():
        return out
    with open(BASELINE_CSV, newline="") as f:
        for r in csv.DictReader(f):
            out[(r["template_id"], r["piece"])] = float(r["score"])
    return out


def load_multipiece_expected() -> dict:
    return json.loads((DATA / "multipiece_expected.json").read_text())


def config_for(template_id: str) -> MatcherConfig:
    return config_for_spec(REGISTRY.get(template_id))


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
    score: float | None = None  # top-1 score (representation-specific!)
    margin: float | None = None  # top1 - top2 (representation-INVARIANT confidence)
    representation: str = ""  # which representation produced `score`
    runtime_s: float = 0.0


def run_singles(jitter: float = 0.0) -> list[SingleResult]:
    cases = load_singles()
    results: list[SingleResult] = []
    prepared: dict[
        str, PreparedTemplate
    ] = {}  # once per template (singles solve at rotation 0)
    for c in cases:
        spec = REGISTRY.get(c.template_id)
        cfg = config_for(c.template_id)
        piece_path = os.path.join(os.fspath(spec.piece_dirs[0]), c.piece)
        t = time.time()
        try:
            if c.template_id not in prepared:
                prepared[c.template_id] = prepare_template(
                    load_bgr(os.fspath(spec.template_path)), cfg
                )
            payload = find_piece(load_bgr(piece_path), prepared[c.template_id], cfg)
            dt = time.time() - t
            top = payload.matches[0]
            ok = (
                payload.tabs_x == c.tabs_x
                and payload.tabs_y == c.tabs_y
                and top.rot == c.rot
                and top.row == c.row
                and top.col == c.col
            )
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
                    float(top.score),
                    margin,
                    cfg.representation,
                    dt,
                )
            )
        except NotImplementedError as exc:
            results.append(
                SingleResult(c, "error", f"NOT IMPLEMENTED: {exc}", None, None, "", 0.0)
            )
        except Exception as exc:  # noqa: BLE001 - harness reports, never crashes
            results.append(
                SingleResult(
                    c, "error", f"{type(exc).__name__}: {exc}", None, None, "", 0.0
                )
            )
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
    detail: str = ""
    runtime_s: float = 0.0


def run_multipiece() -> list[GridResult]:
    spec_data = load_multipiece_expected()
    template_id = spec_data["template_id"]
    spec = REGISTRY.get(template_id)
    cfg = config_for(template_id)
    # Prepare the template once (multipiece solves at the registry default_rotation).
    prepared = prepare_template(
        load_bgr(os.fspath(spec.template_path)), cfg, rotation=spec.default_rotation
    )
    results: list[GridResult] = []

    for grid_fn, info in spec_data["grids"].items():
        expected_cells = {int(k): tuple(v) for k, v in info["expected_cells"].items()}
        expected_tabs = {
            int(k): tuple(v) for k, v in info.get("expected_tabs", {}).items()
        }
        t = time.time()
        try:
            grid_path = os.path.join(os.fspath(spec.piece_dirs[0]), grid_fn)
            grid_bgr = load_bgr(grid_path)

            placed: list[tuple[int, int]] = []
            tab_correct = 0
            detected = 0
            # Multipiece crop+solve is owned by iter_multipiece_payloads; the
            # harness only consumes payloads and scores the set-match.
            for idx, payload in iter_multipiece_payloads(grid_bgr, prepared, cfg):
                detected += 1
                top = payload.matches[0]
                placed.append((top.row, top.col))
                if (
                    info.get("check_tabs")
                    and idx in expected_tabs
                    and (payload.tabs_x, payload.tabs_y) == expected_tabs[idx]
                ):
                    tab_correct += 1

            correct = set_match_count(placed, list(expected_cells.values()))
            dt = time.time() - t
            status = (
                "ok"
                if (
                    detected == info["expected_count"]
                    and correct >= info["minimum_correct"]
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
                    tab_correct=tab_correct if info.get("check_tabs") else None,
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


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _report_singles(
    results: list[SingleResult], baseline: dict[tuple[str, str], float]
) -> dict:
    """Report single-piece results.

    The HARD gate is correctness — exact (tabs, rot, row, col) — which is
    semantics-free (ground-truth positions never change). Score handling is
    representation-aware on purpose (the user's concern):

      * ``baseline.csv`` holds the *legacy* top-1 score, which is specific to the
        legacy binary representation + grid weighting. Comparing it against a
        new representation's magnitude (B1 gray-CCOEFF, B2 edge) is apples to
        oranges, so the absolute comparison is only a meaningful **B0 anchor**
        (faithful-reproduction check) when the active representation is
        ``binary``. For other representations it is reported for context only.
      * The representation-INVARIANT confidence signal is the top1-top2
        ``margin`` — reported for every run and used as the no-regression
        proxy (a correct placement that wins by a healthy margin is robust
        regardless of absolute scale).
    """
    print("\n=== SINGLE PIECES (exact tabs+rot+row+col) ===")
    n_ok = n_err = 0
    b0_regressions: list[str] = []  # only meaningful under the binary anchor
    for r in results:
        key = (r.case.template_id, r.case.piece)
        base = baseline.get(key)
        flag = {"ok": "PASS", "wrong": "FAIL", "error": "ERR "}[r.status]
        score_str = f"{r.score:.4f}" if r.score is not None else "  -  "
        base_str = f"{base:.4f}" if base is not None else "  -  "
        margin_str = f"{r.margin:.4f}" if r.margin is not None else "  -  "
        is_b0 = r.representation == "binary"
        reg = ""
        if r.status == "ok" and is_b0 and base is not None and r.score is not None:
            if r.score < base - SCORE_EPSILON:
                reg = f"  <-- B0 ANCHOR REGRESSION (base {base:.4f})"
                b0_regressions.append(r.case.piece)
        base_label = base_str if is_b0 else f"{base_str}(legacy/NA)"
        print(
            f"  [{flag}] {r.case.template_id:13s} {r.case.piece:18s} "
            f"score={score_str} margin={margin_str} base={base_label} {r.detail}{reg}"
        )
        if r.status == "ok":
            n_ok += 1
        elif r.status == "error":
            n_err += 1
    print(f"  -> {n_ok}/{len(results)} exact  ({n_err} errored)")
    return {
        "ok": n_ok,
        "total": len(results),
        "errors": n_err,
        "b0_regressions": b0_regressions,
    }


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
        tab = f" tabs={r.tab_correct}" if r.tab_correct is not None else ""
        print(
            f"  [{flag}] {r.grid}: detected={r.detected}/{r.expected_count} "
            f"set-match={r.correct}/{r.expected_count} (min {r.minimum}){tab} "
            f"[{r.runtime_s:.1f}s]"
        )
        if r.status != "ok":
            all_pass = False
    return {"all_pass": all_pass, "errors": any_err}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WCMBot correctness gate")
    ap.add_argument(
        "--singles", action="store_true", help="singles only (skip multipiece)"
    )
    args = ap.parse_args(argv)

    baseline = load_baseline()
    if not baseline:
        print("WARNING: no baseline.csv found — B0 anchor check disabled.")

    singles = run_singles()
    s = _report_singles(singles, baseline)

    m = {"all_pass": True, "errors": False}
    if not args.singles:
        m = _report_multipiece(run_multipiece())

    # Gate verdict. The hard gate is CORRECTNESS (semantics-free): all singles
    # exact + multipiece set-match. Absolute-score regression is NOT part of the
    # hard gate — it is only a B0 reproduction anchor, enforced when the active
    # representation is `binary` (see _report_singles). The durable confidence
    # signal is the top1-top2 margin, reported per piece.
    gate_singles = s["ok"] == s["total"]
    b0_anchor_ok = not s["b0_regressions"]
    gate_multi = m["all_pass"]
    print("\n=== GATE ===")
    if s["errors"] or m["errors"]:
        print(
            "  PIPELINE NOT YET IMPLEMENTED (NotImplementedError) — gate cannot pass."
        )
        print(
            "  This is expected during Wave 0/1; the gate goes green once "
            "Wave 2 wires the pipeline."
        )
        return 2
    passed = gate_singles and gate_multi and b0_anchor_ok
    singles_flag = "PASS" if gate_singles else "FAIL"
    print(f"  singles (exact): {singles_flag} ({s['ok']}/{s['total']})")
    print(f"  multipiece (set-match): {'PASS' if gate_multi else 'FAIL'}")
    if s["b0_regressions"]:
        print(f"  B0 reproduction anchor: FAIL ({len(s['b0_regressions'])} regressed)")
    else:
        print("  B0 reproduction anchor: PASS / N/A")
    print(f"  OVERALL: {'PASS ✅' if passed else 'FAIL ❌'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
