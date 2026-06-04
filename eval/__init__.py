"""Evaluation harness package — the non-negotiable correctness gate.

``python -m eval.harness`` runs all ground-truth cases (20 singles + 2 multipiece
grids), reports accuracy / knob accuracy / per-piece score vs the frozen
``baseline.csv`` / runtime, and exits non-zero if the gate is not met.
"""
