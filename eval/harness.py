"""The correctness gate.

Runs every frozen ground-truth case against the **new** public API and reports:
  * single-piece exact accuracy on (tabs_x, tabs_y, rot, row, col)  [20 cases]
  * multipiece set-match accuracy (1:1 placed->expected cells)        [2 grids]
  * tab-inference accuracy: per-piece on the singles, and on the tab-checked
    multipiece grid where the floor (``minimum_tab_correct``) is part of the
    hard gate
  * top1-top2 confidence margin (representation-invariant); absolute score vs
    ``baseline.csv`` only as a B0 reproduction anchor (see _report_singles)
  * runtime

The baseline was generated from the legacy matcher *before* migration (the plan
assumed ``tmp/matching_score_table.csv`` existed; it did not, so we froze it
here). Ground-truth positions are sacred and must never be altered;
``minimum_*`` values are gate *thresholds*, not ground truth.

The runners are **sweepable** (the Wave-2 bake-off channel): every runner takes
an ``overrides`` dict layered onto each template's registry config via
``templates.config_for_spec`` — e.g. ``{"normalizer": "harris_rect",
"representation": "edge", "grid_scoring": "cells"}`` — and returns dataclass
results a driver script can aggregate (``--json`` emits them directly).

Usage:
    python -m eval.harness                              # full gate
    python -m eval.harness --singles                    # singles only (fast)
    python -m eval.harness --tabs-only                  # segment+normalize only:
                                                        # real-piece tab accuracy
                                                        # for BOTH normalizers
    python -m eval.harness --override representation=edge --json
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from wcmbot import MatcherConfig, PreparedTemplate, find_piece, prepare_template
from wcmbot.imaging import load_bgr
from wcmbot.multipiece import iter_multipiece_payloads, iter_region_crops
from wcmbot.normalize import get_normalizer
from wcmbot.segmentation import get_segmenter
from wcmbot.templates import config_for_spec, load_template_registry

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BASELINE_CSV = HERE / "baseline.csv"
SCORE_EPSILON = (
    0.01  # tolerance for the B0 reproduction anchor only (see _report_singles)
)
# Both normalizers, measured side by side in --tabs-only mode (bake-off axis A).
NORMALIZER_METHODS = ("turning_angle", "harris_rect")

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
    """Per-piece anchor values from the frozen baseline.

    Anchors on ``score_raw`` (the legacy top-1 raw correlation), not
    ``score``: the legacy ``score`` column folds in its ``+0.03 ×
    grid-proximity`` bonus, which is the legacy D-axis choice, not
    correlation quality. Raw-vs-raw is the only apples-to-apples
    reproduction check across grid-scoring variants. The CSV itself stays
    frozen — it carries both columns."""
    out: dict[tuple[str, str], float] = {}
    if not BASELINE_CSV.exists():
        return out
    with open(BASELINE_CSV, newline="") as f:
        for r in csv.DictReader(f):
            out[(r["template_id"], r["piece"])] = float(r["score_raw"])
    return out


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
    score: float | None = None  # top-1 score (representation-specific!)
    margin: float | None = None  # top1 - top2 (representation-INVARIANT confidence)
    representation: str = ""  # which representation produced `score`
    runtime_s: float = 0.0


def _jitter_template(template_bgr, jitter_px: int):
    """Shift the template content by ``jitter_px`` in x and y (cropping the
    leading rows/cols) to simulate grid-registration error: every cell centre
    moves relative to the truth. Used to stress the D-axis scorers — a robust
    grid scorer must tolerate a few px of registration slack."""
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
                    cfg.representation,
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
    cfg = config_for(template_id, overrides)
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
    method: str  # normalizer method (bake-off axis A)
    expected: tuple[int, int]
    got: tuple[int, int] | None = None
    ok: bool = False
    deskew_deg: float | None = None
    detail: str = ""


def run_tabs_only(overrides: dict[str, object] | None = None) -> list[TabResult]:
    """Measure segment -> normalize tab accuracy on the real ground-truth pieces
    for BOTH normalizer methods, without the (Wave-2) matching pipeline.

    This isolates bake-off axis A on real photos: the 20 singles plus the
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
        for method in NORMALIZER_METHODS:
            cfg = config_for(template_id, {**(overrides or {}), "normalizer": method})
            res = TabResult(source, template_id, piece_label, method, expected)
            try:
                mask = get_segmenter(cfg).mask(piece_bgr, cfg)
                norm = get_normalizer(cfg).normalize(piece_bgr, mask, cfg)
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
    n_ok = n_err = n_tabs_ok = 0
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
        if r.tabs_ok:
            n_tabs_ok += 1
    print(f"  -> {n_ok}/{len(results)} exact  ({n_err} errored)")
    print(f"  -> tabs alone: {n_tabs_ok}/{len(results)}")
    return {
        "ok": n_ok,
        "total": len(results),
        "errors": n_err,
        "tabs_ok": n_tabs_ok,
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
    summary: dict[str, dict[str, list[int]]] = {}  # method -> source -> [ok, n]
    for r in results:
        flag = "PASS" if r.ok else ("ERR " if r.detail else "FAIL")
        got = f"({r.got[0]},{r.got[1]})" if r.got is not None else "  -  "
        deskew = f" deskew={r.deskew_deg:+.1f}°" if r.deskew_deg is not None else ""
        print(
            f"  [{flag}] {r.method:13s} {r.source:20s} {r.piece:18s} "
            f"expected=({r.expected[0]},{r.expected[1]}) got={got}{deskew} {r.detail}"
        )
        bucket = summary.setdefault(r.method, {}).setdefault(r.source, [0, 0])
        bucket[0] += int(r.ok)
        bucket[1] += 1
    print("\n  --- tab accuracy by method ---")
    for method, sources in summary.items():
        parts = [f"{src}: {ok}/{n}" for src, (ok, n) in sources.items()]
        total_ok = sum(ok for ok, _ in sources.values())
        total_n = sum(n for _, n in sources.values())
        print(f"  {method:13s} {'  '.join(parts)}  TOTAL {total_ok}/{total_n}")
    return summary


def _parse_overrides(pairs: list[str]) -> dict[str, object]:
    """Parse repeated ``--override key=value`` flags; values are Python literals
    where possible (``representation=edge`` and ``crop_x=5`` both work)."""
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WCMBot correctness gate")
    ap.add_argument(
        "--singles", action="store_true", help="singles only (skip multipiece)"
    )
    ap.add_argument(
        "--tabs-only",
        action="store_true",
        help="segment+normalize tab accuracy for both normalizers (no matching; "
        "diagnostic, not the gate)",
    )
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="matcher-config override layered onto every template's registry "
        "config (repeatable) — the bake-off sweep channel",
    )
    ap.add_argument(
        "--jitter",
        type=int,
        default=0,
        metavar="PX",
        help="shift the template by PX px before grid registration (singles "
        "only) — the D-axis registration-jitter stress for the bake-off",
    )
    ap.add_argument(
        "--json", action="store_true", help="emit raw results as JSON (no report)"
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

    baseline = load_baseline()
    singles = run_singles(overrides, jitter_px=args.jitter)
    multi = [] if args.singles else run_multipiece(overrides)

    if args.json:
        print(
            json.dumps(
                {
                    "overrides": overrides,
                    "singles": [asdict(r) for r in singles],
                    "multipiece": [asdict(r) for r in multi],
                },
                indent=2,
            )
        )

    if not baseline:
        print("WARNING: no baseline.csv found — B0 anchor check disabled.")
    s = _report_singles(singles, baseline)
    m = {"all_pass": True, "errors": False}
    if not args.singles:
        m = _report_multipiece(multi)

    # Gate verdict. The hard gate is CORRECTNESS (semantics-free): all singles
    # exact + multipiece set-match + the tab floor on tab-checked grids.
    # Absolute-score regression is NOT part of the hard gate — it is only a B0
    # reproduction anchor, enforced when the active representation is `binary`
    # (see _report_singles). The durable confidence signal is the top1-top2
    # margin, reported per piece.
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
    print(f"  multipiece (set-match + tab floor): {'PASS' if gate_multi else 'FAIL'}")
    if s["b0_regressions"]:
        print(f"  B0 reproduction anchor: FAIL ({len(s['b0_regressions'])} regressed)")
    else:
        print("  B0 reproduction anchor: PASS / N/A")
    print(f"  OVERALL: {'PASS ✅' if passed else 'FAIL ❌'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
