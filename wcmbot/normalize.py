"""Piece-normalization front-end (corner/contour based).

**Wave-1 (agent E) — both methods prototyped behind one interface; Wave-2 ships
ONE.** This is the principled replacement for the legacy heuristic deskew/scale/
tab estimation. From a *clean mask-derived boundary* (see
``segmentation.mask_boundary``) we recover 4 core corners and per-side
flat/tab/hole types, which deterministically yield:
  - ``deskew_deg``   (replaces Hough auto-align) — the small in-plane tilt
  - ``core_side_px`` (registration-free core side; -> scale via geometry)
  - ``tabs_x``/``tabs_y``

**Tab counting (operative definition, from the frozen ground truth + legacy scale
model):** a tab is an *outward* protrusion that extends the piece bounding box.
``tabs_x`` is the number of tab sides among {left, right}; ``tabs_y`` among
{top, bottom}. Holes (inward) and flats count as 0 — that is why an interior piece
can be (0,0) (all-hole) or (2,2) (all-tab). This matches the legacy fill-ratio
behaviour (more protruding tabs => lower fill => higher count).

Bake-off (one interface, two methods):
  - **Method Z** — turning-angle signature. The idea (curvature peaks on the
    clean contour locate the 4 sharp core corners; smooth tabs/holes spread their
    curvature and do not) is adapted from Zolver
    (``Img/filters.py::my_find_corner_signature``), **MIT-licensed** — see the
    Acknowledgments in README. Reimplemented here from the algorithm, not copied.
  - **Method R** — Harris + best-fitting-rectangle, **reimplemented** from the
    public ralbertazzi write-up (the repo has no license — copy NO code).

``side_profiles`` is ordered ``[top, right, bottom, left]``. ``confidence`` is for
diagnostics/validation ONLY — never a runtime fallback switch (no-fallbacks
directive).
"""

# Attribution: Method Z's turning-angle cornering follows the approach of Zolver
# (https://github.com/Kawaboongawa/Zolver), MIT License, © the Zolver authors. The
# algorithm is reimplemented here from that approach; no Zolver source code is
# copied or vendored. MIT is compatible with this project's GPL-3.0 license.

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import cv2
import numpy as np

from .config import MatcherConfig

# Per-side classification labels (closed set).
SideType = Literal["flat", "tab", "hole"]
FLAT: SideType = "flat"
TAB: SideType = "tab"  # outward tab (HEAD in Zolver terms)
HOLE: SideType = "hole"  # inward indent

# A side deviates this fraction of the core side or more to count as tab/hole;
# below it the side is flat. Wave-1 reference (clean tabs are ~0.2-0.4 of a side).
_FLAT_DEVIATION_FRAC = 0.10
# Contour resampling resolution for the turning-angle signature. The heading
# window (~n/60), smoothing sigma (~n/120) and corner spacing (n/8) below are all
# taken as fractions of it, so this sets the angular resolution. Wave-1 reference
# (480 pts ≈ 0.75°/step); the harness may re-tune it in Wave 2.
_RESAMPLE_N = 480


@dataclass(slots=True)
class PieceNorm:
    """Output of the normalization front-end.

    ``core_side_px`` is the measured core-side length in piece pixels — the
    registration-free quantity the normalizer can actually produce. The absolute
    piece→template scale is **not** computable here (it needs the template cell
    size), so Wave-2 search converts ``core_side_px`` via
    :func:`geometry.core_side_to_scale`. The cardinal orientation is likewise
    not estimated (a square core is cardinally ambiguous) — search enumerates
    ``cfg.rotations``. ``side_profiles`` is ordered ``[top, right, bottom, left]``.
    """

    # signed in-plane tilt (deg). Convention: level the piece with
    # imaging.rotate_expand(piece, -deskew_deg) — verified to bring residual to 0.
    deskew_deg: float
    core_side_px: float  # measured core side length (px); registration-free
    tabs_x: int
    tabs_y: int
    core_corners: np.ndarray  # (4, 2) float, ordered TL, TR, BR, BL
    side_profiles: list[SideType]  # [top, right, bottom, left]
    confidence: float = 0.0  # diagnostics only — NOT a fallback switch


@runtime_checkable
class PieceNormalizer(Protocol):
    def normalize(
        self, piece_bgr: np.ndarray, mask: np.ndarray, cfg: MatcherConfig
    ) -> PieceNorm: ...


# --------------------------------------------------------------------------- #
# shared contour / geometry helpers
# --------------------------------------------------------------------------- #
def _largest_contour(mask: np.ndarray) -> np.ndarray:
    """External contour (CHAIN_APPROX_NONE) of the largest component, as (M, 2)."""
    mask255 = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("normalize: empty mask (no contour)")
    cnt = max(contours, key=cv2.contourArea)
    return cnt.reshape(-1, 2).astype(np.float64)


def _resample_closed(poly: np.ndarray, n: int) -> np.ndarray:
    """Resample a closed polyline to ``n`` arc-length-equidistant points."""
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 0:
        raise ValueError("normalize: degenerate contour")
    targets = np.linspace(0.0, total, n, endpoint=False)
    xs = np.interp(targets, cum, closed[:, 0])
    ys = np.interp(targets, cum, closed[:, 1])
    return np.stack([xs, ys], axis=1)


def _wrap_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smooth a periodic 1-D signal (wrap-around)."""
    radius = max(1, int(3 * sigma))
    k = np.arange(-radius, radius + 1)
    g = np.exp(-(k**2) / (2 * sigma**2))
    g /= g.sum()
    padded = np.concatenate([x[-radius:], x, x[:radius]])
    return np.convolve(padded, g, mode="valid")


def _order_quad(corners: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (clockwise from top-left).

    Sorting by angle about the centroid is clockwise in image coords (+y down).
    TL is the corner whose direction from the centroid is closest to up-left
    (-135°) — unambiguous for any tilt below 45°, unlike the previous
    ``min(x + y)`` start which flipped labels near 45°."""
    rel = corners - corners.mean(0)
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    order = np.argsort(ang)
    to_up_left = np.abs(((ang[order] + 3 * np.pi / 4) + np.pi) % (2 * np.pi) - np.pi)
    return corners[np.roll(order, -int(np.argmin(to_up_left)))]


def _polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _rectangularness(quad: np.ndarray) -> float:
    """1.0 for a perfect rectangle, decaying as corner angles leave 90°."""
    score = 0.0
    for i in range(4):
        a = quad[(i - 1) % 4] - quad[i]
        b = quad[(i + 1) % 4] - quad[i]
        cos = abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        score += cos  # 0 when perpendicular
    return float(np.exp(-score))  # 1.0 when all four are right angles


def _deskew_from_quad(quad: np.ndarray) -> float:
    """Signed in-plane tilt (deg) of the core quad, wrapped to (-45, 45].

    Averages all four side angles (circularly, on 4θ so the mod-90 wrap is
    handled) instead of trusting the top edge alone: corner localization
    jitter of a few px swings a single side by several degrees, and a 2°
    deskew error measurably costs ~0.05 of crisp-binary correlation. The
    piece is leveled by ``imaging.rotate_expand(piece, -deskew)``."""
    vecs = [quad[(i + 1) % 4] - quad[i] for i in range(4)]
    angles4 = [4.0 * np.arctan2(v[1], v[0]) for v in vecs]
    mean4 = np.arctan2(
        float(np.mean([np.sin(a) for a in angles4])),
        float(np.mean([np.cos(a) for a in angles4])),
    )
    angle = float(np.degrees(mean4 / 4.0))
    return ((angle + 45.0) % 90.0) - 45.0


def _core_side_px(quad: np.ndarray) -> float:
    sides = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
    return float(np.mean(sides))


def _corner_indices(contour: np.ndarray, quad: np.ndarray) -> list[int]:
    """Index in ``contour`` of the nearest point to each ordered quad corner."""
    return [int(np.argmin(np.linalg.norm(contour - c, axis=1))) for c in quad]


def _arc_between(contour: np.ndarray, i: int, j: int) -> np.ndarray:
    """The shorter forward arc of the closed contour between indices i and j
    (a single side spans far less than half the perimeter, even with a tab)."""
    n = len(contour)
    if (j - i) % n > (i - j) % n:
        i, j = j, i
    if i <= j:
        return contour[i : j + 1]
    return np.vstack([contour[i:], contour[: j + 1]])


def _classify_arc(
    arc: np.ndarray, a: np.ndarray, b: np.ndarray, centroid: np.ndarray, core: float
) -> SideType:
    """Classify a single side's boundary arc as flat/tab/hole by its signed
    deviation from the chord a→b (outward = away from the centroid => TAB;
    inward => HOLE). ``arc`` already contains only this side's points."""
    u = b - a
    length = np.linalg.norm(u)
    if length < 1e-6:
        return FLAT
    u = u / length
    rel = arc - a
    dev = u[0] * rel[:, 1] - u[1] * rel[:, 0]  # signed 2-D cross product
    dev_centroid = u[0] * (centroid[1] - a[1]) - u[1] * (centroid[0] - a[0])
    outward = -np.sign(dev_centroid) * dev  # +ve points bulge away from centroid
    max_out, max_in = float(outward.max()), float(-outward.min())
    if max(max_out, max_in) < _FLAT_DEVIATION_FRAC * core:
        return FLAT
    return TAB if max_out >= max_in else HOLE


def _assemble_norm(contour: np.ndarray, corners: np.ndarray) -> PieceNorm:
    """Shared back end: order corners, classify the 4 sides, derive deskew/scale/
    tabs. Used by both Method Z and Method R after they locate the 4 corners."""
    quad = _order_quad(corners)
    centroid = contour.mean(axis=0)
    core = _core_side_px(quad)
    idxs = _corner_indices(contour, quad)

    # side i runs corner[i] -> corner[i+1]; order is TL->TR (top), TR->BR (right),
    # BR->BL (bottom), BL->TL (left). Each side is classified on its own arc.
    side_profiles = [
        _classify_arc(
            _arc_between(contour, idxs[i], idxs[(i + 1) % 4]),
            quad[i],
            quad[(i + 1) % 4],
            centroid,
            core,
        )
        for i in range(4)
    ]
    top, right, bottom, left = side_profiles

    tabs_y = int(top == TAB) + int(bottom == TAB)  # vertical-axis tabs
    tabs_x = int(left == TAB) + int(right == TAB)  # horizontal-axis tabs

    deskew = _deskew_from_quad(quad)
    confidence = _rectangularness(quad)
    return PieceNorm(
        deskew_deg=deskew,
        core_side_px=core,
        tabs_x=tabs_x,
        tabs_y=tabs_y,
        core_corners=quad,
        side_profiles=side_profiles,
        confidence=confidence,
    )


# --------------------------------------------------------------------------- #
# Method Z — turning-angle signature (adapted idea from Zolver, MIT)
# --------------------------------------------------------------------------- #
# Quad selection over curvature-peak candidates. Greedy top-4 NMS (the Wave-1
# version) failed on real pieces: pointy tab tips out-peak rounded-off core
# corners, and on an all-tab piece the 4 tips even form a perfect 45° "diamond"
# square. The candidates therefore go through a combinatorial selection with a
# *zero-net-turn side filter*: between two adjacent TRUE corners the contour's
# net heading change is ~0° (a straight side; tab/hole loops cancel out), while
# any "side" that spans a real corner picks up its ±90°.
_CORNER_CANDIDATES = 16  # curvature peaks fed to quad selection: an all-hole
# piece carries 8 sharp hole-rim peaks, and its 4 true (rounded) corners must
# still make the list for the selection to see them.
_MIN_SIDE_FRAC = 1 / 8  # adjacent corners ≥ this fraction of perimeter apart
_MAX_SIDE_FRAC = 1 / 2  # ... and at most this fraction
_MAX_SIDE_NET_TURN_DEG = 45.0  # hard cap on |net heading change| along one side
# Chord-hug penalty: a true core side *lies on* the contour for most of its
# length (the flat stretches dominate; a tab/hole bump covers a minority of the
# arc), so a low quantile of the |perpendicular deviation| from the chord is
# ~zero. Any side that cuts across the piece (tab-tip "diamond" / hybrid quads
# mixing tips with corners) deviates along its whole length and scores a large
# quantile. This is the dominant discriminator; net turn stays only as a hard
# cap (its magnitude is too noisy on real contours to rank by — a tab abutting
# a corner leaves ~30° uncancelled inside the measurement margins).
_HUG_QUANTILE = 0.3  # quantile of |deviation|: below the flat share of a side
_HUG_PENALTY_FRAC = 0.08  # scale (fraction of mean side) for the exp penalty


def _turning_corners(contour: np.ndarray) -> np.ndarray:
    """Locate the 4 core corners from the turning-angle signature: collect
    well-separated convex curvature peaks, then pick the 4-combination that
    passes the zero-net-turn side filter and maximises
    area × rectangularness × side-uniformity (the core of a piece is the
    dominant near-square on the contour)."""
    poly = _resample_closed(contour, _RESAMPLE_N)
    n = len(poly)
    step = max(1, n // 60)  # heading over a small window to suppress pixel noise
    fwd = np.roll(poly, -step, axis=0) - poly
    heading = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
    # close the loop: the heading completes one full ±2π turn, so the wrap term
    # follows the winding sign (heading[-1] - heading[0]), not heading[-1] alone.
    turn = np.diff(
        heading, append=heading[:1] + 2 * np.pi * np.sign(heading[-1] - heading[0])
    )
    sigma = max(2.0, n / 120.0)
    turn = _wrap_smooth(turn, sigma=sigma)
    if turn.sum() < 0:  # make convex corners positive regardless of winding
        turn = -turn

    # Candidate peaks: NMS at a separation small enough to keep a rounded true
    # corner that sits next to a sharp hole/tab rim (~ one feature width),
    # large enough to merge one feature's duplicate samples.
    min_sep = n // 32
    peaks: list[int] = []
    for idx in np.argsort(turn)[::-1]:
        if turn[idx] <= 0 or len(peaks) == _CORNER_CANDIDATES:
            break
        if all(min(abs(idx - j), n - abs(idx - j)) >= min_sep for j in peaks):
            peaks.append(int(idx))
    if len(peaks) < 4:
        raise ValueError("Method Z: found fewer than 4 convex corner candidates")

    # cum[k] = net (signed) turn over turn[0:k]; margin keeps each side's
    # net-turn measurement clear of the corner peaks' own smoothed spread.
    cum = np.concatenate([[0.0], np.cumsum(turn)])
    margin = max(step, int(3 * sigma))
    max_net = np.radians(_MAX_SIDE_NET_TURN_DEG)

    def _net_side_turn(i: int, j: int) -> float:
        a, b = (i + margin) % n, (j - margin) % n
        return cum[b] - cum[a] if a <= b else (cum[n] - cum[a]) + cum[b]

    # The turn at index i straddles poly[i] .. poly[i + step], so the corner
    # point itself sits roughly half a heading window further along.
    offset = (step + 1) // 2
    best_quad: np.ndarray | None = None
    best_score = -np.inf

    def _hug_frac(i: int, j: int) -> float:
        """Low-quantile |perpendicular deviation| of the arc i->j from its
        chord, as a fraction of the chord length."""
        arc = poly[np.arange(i, i + ((j - i) % n) + 1) % n]
        a, b = arc[0], arc[-1]
        chord = b - a
        length = float(np.linalg.norm(chord))
        if length < 1e-9:
            return 1.0
        u = chord / length
        rel = arc - a
        dev = np.abs(u[0] * rel[:, 1] - u[1] * rel[:, 0])  # 2-D cross product
        return float(np.quantile(dev, _HUG_QUANTILE)) / length

    for combo in itertools.combinations(sorted(peaks), 4):
        gaps = [(combo[(i + 1) % 4] - combo[i]) % n for i in range(4)]
        if min(gaps) < n * _MIN_SIDE_FRAC or max(gaps) > n * _MAX_SIDE_FRAC:
            continue
        nets = [abs(_net_side_turn(combo[i], combo[(i + 1) % 4])) for i in range(4)]
        if max(nets) > max_net:
            continue
        corner_idx = [(c + offset) % n for c in combo]
        quad = _order_quad(poly[corner_idx])
        sides = np.array(
            [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
        )
        uniformity = float(sides.min() / (sides.max() + 1e-9))
        hug = sum(_hug_frac(corner_idx[i], corner_idx[(i + 1) % 4]) for i in range(4))
        score = (
            _polygon_area(quad)
            * _rectangularness(quad)
            * uniformity
            * float(np.exp(-hug / _HUG_PENALTY_FRAC))
        )
        if score > best_score:
            best_score, best_quad = score, quad
    if best_quad is None:
        raise ValueError("Method Z: no corner combination forms a valid core quad")
    return best_quad


class TurningAngleNormalizer:
    """Method Z — turning-angle signature (front-runner; idea from Zolver, MIT)."""

    def normalize(
        self, piece_bgr: np.ndarray, mask: np.ndarray, cfg: MatcherConfig
    ) -> PieceNorm:
        contour = _largest_contour(mask)
        corners = _turning_corners(contour)
        return _assemble_norm(contour, corners)


# --------------------------------------------------------------------------- #
# Method R — Harris corners + best-fitting rectangle (reimplemented)
# --------------------------------------------------------------------------- #
def _harris_candidates(mask: np.ndarray, max_pts: int = 12) -> np.ndarray:
    """Cluster Harris responses on the binary mask into discrete corner points."""
    m = (mask > 0).astype(np.float32)
    resp = cv2.cornerHarris(m, blockSize=5, ksize=3, k=0.04)
    strong = (resp > 0.1 * resp.max()).astype(np.uint8)
    n, _, _, centroids = cv2.connectedComponentsWithStats(strong, connectivity=8)
    pts = centroids[1:]  # drop background centroid
    if len(pts) <= max_pts:
        return pts
    # keep the strongest clusters by peak response
    strengths = [resp[int(round(y)), int(round(x))] for x, y in pts]
    order = np.argsort(strengths)[::-1][:max_pts]
    return pts[order]


def _best_rect(points: np.ndarray) -> np.ndarray:
    """Pick the 4 points maximising area × rectangularness — the outermost convex
    corners form the largest near-right-angled quad (tabs sit between corners)."""
    if len(points) < 4:
        raise ValueError("Method R: fewer than 4 corner candidates")
    best_quad, best_score = None, -1.0
    for combo in itertools.combinations(range(len(points)), 4):
        quad = _order_quad(points[list(combo)])
        score = _polygon_area(quad) * _rectangularness(quad)
        if score > best_score:
            best_score, best_quad = score, quad
    if best_quad is None:  # degenerate (e.g. all-collinear candidates)
        raise ValueError("Method R: no rectangle found among corner candidates")
    return best_quad


class HarrisRectNormalizer:
    """Method R — Harris corners + best-fitting rectangle (reimplemented from the
    public write-up; no code copied from the unlicensed repo)."""

    def normalize(
        self, piece_bgr: np.ndarray, mask: np.ndarray, cfg: MatcherConfig
    ) -> PieceNorm:
        contour = _largest_contour(mask)
        corners = _best_rect(_harris_candidates(mask))
        return _assemble_norm(contour, corners)


def get_normalizer(cfg: MatcherConfig) -> PieceNormalizer:
    """Resolve the normalizer for ``cfg.normalizer`` (bake-off axis A — dev-time
    selection, not a runtime fallback; the Wave-2 winner ships alone)."""
    if cfg.normalizer == "turning_angle":
        return TurningAngleNormalizer()
    if cfg.normalizer == "harris_rect":
        return HarrisRectNormalizer()
    raise ValueError(f"Unknown normalizer: {cfg.normalizer!r}")
