"""Evaluation harness package — the non-negotiable correctness gate.

``python -m eval.harness`` runs all ground-truth cases (20 singles + 2 multipiece
grids) and exits non-zero if the gate is not met. The **hard gate is correctness**
(exact singles + set-match multipiece + tab accuracy) — semantics-free. On top of
it, the absolute per-piece score is anchored against ``baseline.csv`` (frozen from
a gate-green run of the adopted combo via ``--freeze-baseline``) to catch silent
match-quality drops, and the **top1-top2 margin** is reported per piece as the
confidence signal. Runtime is reported for context.
"""
