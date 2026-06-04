"""Evaluation harness package — the non-negotiable correctness gate.

``python -m eval.harness`` runs all ground-truth cases (20 singles + 2 multipiece
grids) and exits non-zero if the gate is not met. The **hard gate is correctness**
(exact singles + set-match multipiece + knob accuracy) — semantics-free. The
representation-invariant confidence signal is the **top1-top2 margin**, reported
per piece. Absolute per-piece score vs the frozen ``baseline.csv`` is **not** a
hard gate: it is only a **B0 reproduction anchor**, enforced when
``cfg.representation == "binary"`` and shown as ``(legacy/NA)`` otherwise. Runtime
is reported for context.
"""
