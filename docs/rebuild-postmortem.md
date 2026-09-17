# Rebuild post-mortem (June–September 2026)

A record of the ground-up rebuild of WCMBot: what was planned, what shipped,
what it cost and what we learned. The rebuild ran on branch `rebuild` from
2026-06-04 to 2026-09-17 in eleven waves. The pre-rebuild app lives on the
`legacy` branch. The full working plan was deleted at merge; recover it with
`git show 43d7561:reimplementation_plan.md`. Current design and decisions are in
[`architecture.md`](architecture.md).

## Why

The legacy code had decayed:

- `matcher.py` was 5,072 lines, full of env-var knobs, dead constants and a
  second, unused binarizer.
- A bolt-on low-score fallback silently rescued several grass pieces.
- `app.py` was 1,919 lines, and every callback returned a 127-element tuple.
- A barely-working AI feature matcher dragged in a heavy dependency.

Tab detection was weak (a 12/25 floor on the tab-checked grid). The
hypothesis was that it ran Canny on the raw photo, which fires on the printed
picture rather than the piece outline.

## Outcome in numbers

| | Legacy | Rebuilt |
|---|---|---|
| Matcher + app code | ~7,000 lines in two files (~15k LOC total) | ~5,200 lines across 24 modules, app included |
| Single pieces | 20/20, several only via the low-score fallback | 20/20, no fallback |
| Multipiece grids | each ≥ 24 (floor) | 25/25 and 26/28 |
| Real-piece tab accuracy | floor 12/25 | 45/45 |
| Gate | per-subset floors | aggregate ratchet at 71/73 with named misses |
| Speed | — | ~0.6 s/piece, 4–5 s per 25–28-piece grid (laptop CPU) |
| Core dependencies | incl. torch/vismatch/Pillow/plotly paths | numpy, opencv-headless, gradio, pillow-heif |
| Tests | functional + helpers | 202 (units, live gate, Playwright, deployment guards) |

## Plan vs shipped

| Planned (Wave 0) | Shipped | Why it changed |
|---|---|---|
| Gate: 20/20 singles, each grid ≥ 24, tabs ≥ 12/25, no per-piece score regression vs the legacy baseline | Aggregate ratchet (total ≥ record), per-grid floors, tab floor, score anchor re-frozen under the new method | Legacy scores partly encoded fallback outputs, so they could anchor nothing. Mid-rebuild the user made overall matches outrank subsets. |
| Ground truth untouchable | Positions untouched; two **tab** labels corrected (`grass_piece_4/5`, user-approved) | Full-res photos showed real tabs. The frozen values had come from the legacy heuristic's own output. |
| Bake-off: cornering Z vs R | Z (turning angle), 45/45 vs 9/45 | As predicted. It only worked after segmentation and corner selection were rebuilt (13/45 → 45/45). |
| Representation B0 binary / B1 gray / B2 edge | B1 `gray_ccoeff` | B0 won under singles-first (Wave 2) but sat on the per-grid floor. Re-measured under the aggregate gate, B1 was +2 (Wave 2.5). |
| Grid scoring D1–D4 | D3 soft prior, weight 0.06 (not the legacy 0.03) | 0.03 failed at 4 px registration jitter |
| "Single-pass" search | Two-level pyramid + ROI refine, threaded | The first wired search took ~6 s/piece and ~90–110 s per grid |
| Segmentation: threshold/HSV/auto | `bg_distance` (a new border-band background model) everywhere | Otsu failed on real photos. HSV was retired for a deliberate −1 (72 → 71) to get one segmenter with zero per-template tuning. |
| Grid geometry: crop offsets + non-uniform aspect | Plus a per-template die-cut `GridCalibration` | Forensics found a systematic ~(6, 2) px print-to-cut offset. Fixing it resolved `maze_piece_2` (Wave 2.6). |
| GPU: optional accelerated backend | Torch kept as a parity-checked seam, not a speed path | Measured 2.5 s/piece on MPS vs 0.8 s OpenCV CPU |
| Public API preserved | Replaced: prepare-template-once + array core, per-call tab/align knobs deleted | Preserving the old signatures carried the legacy shapes forward |
| Features: multipiece, diagnostics, auto-align, export CLI, ads | All kept. Auto-align became intrinsic deskew. Export gained per-cell R/C labels, fade and the calibrated lattice. | — |
| Verification: one Playwright smoke | A browser suite (streaming, stream lock, drop/paste replacement, layout drift) + deployment guards + a core-deps CI job | Each addition caught a real bug (below) |
| Waves 0–4 | 0, 1, 1.5, 2, 2.5, 2.6, 2.7, 3, 4, 5, 6 | Matching needed three unplanned measurement waves; a grand review wave was added before merge |

Not planned but shipped:

- A 6 MP input cap.
- HEIC uploads.
- Live per-piece candidate review during a stream.
- Public-app resource bounds.
- A drop-replacement shim.
- A non-root Docker image.
- Relocatable wheels.
- A Xet-based HF release sync.

## What worked

- **Gate and harness before algorithms.** Every method and constant was
  chosen by measurement. `--json`, `--override`, `--jitter` and `--tabs-only`
  turned the harness into an instrument. Refactors were proven bit-identical
  on full-gate output, not assumed.
- **The root-cause hypothesis held.** Geometry from a clean mask boundary took
  tab accuracy to 45/45 and made deskew and scale deterministic.
- **Deleting the losers.** One method per stage kept the package small and
  the config free of dead selection axes.
- **Live verification.** The Playwright suite caught failures no unit test
  could see:
  - a stale-frame race;
  - two holes in the stream lock;
  - a broken drag-and-drop replacement;
  - results that drifted down the page.
- **Deployment guards.** They caught release-sync breakages before a tag ever
  ran, and caught OpenCV 5 changing text rendering.
- **Forensics before tuning.** The `maze_piece_2` miss looked like a weight
  problem but turned out to be a registration offset. That was fixed at the
  input (calibration), not by twiddling the prior.

## What went wrong

- **Synthetic fixtures gave false confidence.** Wave 1's normalizers passed
  their unit tests but scored 3/45 and 11/45 on real photos; the next wave
  had to start by rebuilding segmentation and corner selection.
- **Speed was dropped silently.** Rewriting from scratch lost the legacy
  pyramid and threading: ~6 s/piece until Wave 2.5 restored and improved
  them.
- **Verdicts went stale.** Changing the gate metric overturned the Wave 2
  representation choice. The "keep HSV" verdict was stale by the time it was
  re-measured, and a morphology "optimum" evaporated once calibration landed.
- **Fixes declared "done" weren't.** Wave 3's race fix relied on
  cancellation, which Gradio does cooperatively. The Wave 4 lock had two
  holes. The 180° calibration map was switched in the Wave 5 review and
  reverted in its final audit.
- **Framework semantics were assumed, not measured.** Two examples:
  - Gradio's `state_session_capacity=16` evicted other visitors' candidate
    buttons.
  - Its queue cap counts every waiting event, not only solves.
- **The release path was broken for most of the rebuild.** The sync workflow's
  version step imported the heavy package, then a rewrite pushed binaries as
  plain Git blobs, which the Hub rejects. Neither can fail until a tag is
  pushed.
- **Duplicated geometry drifted.** From Wave 2.6 to Wave 4, the drawn grid (app
  overlay and print export) was a uniform split while the matcher used the
  calibrated lattice: up to ~20 % of a cell apart.
- **The gate's input envelope hid a cliff.** A frame-relative speck floor
  detected zero pieces on a 112-piece photo; the gate's largest grid has 28.
- **The plan doc became a changelog.** Despite a "body, not changelog" rule it
  grew past 1,000 lines. Reviews kept finding stale claims in it and in the
  code docstrings that cited it.

## Lessons (now standing practice)

These are folded into `AGENTS.md`/`CLAUDE.md`:

1. **Measure on real inputs.** Synthetic fixtures pin behaviour; only the gate
   (and the harness's stress modes) says whether a method works.
2. **Treat speed and memory as tracked metrics.** The harness reports runtime
   on every run. Compare it before and after, not just correctness.
3. **Re-measure recorded verdicts** before building on them when anything
   around them has changed.
4. **Prove UI and concurrency fixes in a live browser**, with a regression test
   that fails against the pre-fix code.
5. **Measure framework behaviour** (Gradio queue, state, cancellation, DOM)
   rather than trusting names or defaults; re-check on upgrades.
6. **One owner per concern.** Anything two consumers compute (the lattice,
   rotations, clamping, gate semantics) lives in one function.
7. **Reproduce the deployment, not just the dev env.** Keep the `core-deps` CI
   job green and watch the first tag's HF sync run.
8. **Documentation describes the present.** History belongs in git and PRs,
   not in docstrings or design docs.

## Left open

- The difficult-grid misses (regions 24 and 15) and the maze dewarp curvature
  floor.
- No gate case with > 28 pieces per photo; no real iOS Safari test of the
  upload flow.
- Future seams, not started:
  - an AI matching engine;
  - runtime template uploads calibrated from corner pieces;
  - batched Torch evaluation on a real GPU deployment.
- `multipiece.ROW_CLUSTER_FRAC` (0.6, presentation-only ordering) was never
  re-derived.
