"""Survey mode: place a close-up photo (e.g. a drone shot) on a coarse overhead map.

The jigsaw path finds a die-cut piece on its box-lid image. Survey mode solves the
same "where does this patch come from?" problem for rectangular photos that fill
their frame:

- no segmentation or corner normalisation (the photo *is* the pattern);
- any rotation (a drone's heading is arbitrary), so the search sweeps the full circle;
- scale comes from the template's declared ground resolutions: ``gsd_m_per_px`` of
  the map, and ``photo_gsd_m_per_px`` of the photos, either one value (searched
  within +/-10 %) or a ``[min, max]`` range for photos flown at different heights;
- the result is the photo's footprint on the map: a rotated quadrilateral, reported
  in pixels and metres.

Representation: grayscale **local normalisation** (subtract a Gaussian local mean,
divide by the local standard deviation) on both sides, matched with masked
``TM_CCOEFF_NORMED``. This removes the exposure, white-balance and shading
differences between a survey flown months earlier and today's drone photos. The
search is a coarse sweep over (angle, scale) at half map resolution, then a fine
angle/scale refine at full resolution around the best distinct candidates.

Measured on 36 synthetic drone photos of a Christmas-tree farm against a 10 cm/px
overhead survey:

- coarse sweep only, 9 x 6 m footprints: a normalisation scale of 0.8 m placed 30/36
  within 0.5 m, against 27/36 at 0.5 m; every miss was a self-similar planting row
  with a near-tied runner-up;
- coarse + fine refine, all photos at 0.5 cm/px (12 x 8 m footprints): 36/36 within
  0.5 m, median error 0.09 m, 3.7 s per photo with a full-resolution coarse sweep;
- the shipped search, photos flown at different heights (0.36-0.74 cm/px, footprints
  8.6 x 5.7 m to 17.7 x 11.8 m) against a declared range of 0.3-0.8 cm/px: 36/36
  within 0.5 m, median error 0.10 m, angle error <= 1.3°, lead over the runner-up
  >= 0.04, 2.5 s per photo on a laptop CPU. A full-resolution coarse sweep gave the
  same placements at 12 s per photo.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import cv2
import numpy as np

from .imaging import bgr_to_rgb, rotate_expand_matrix, to_bgr, transform_points
from .matching.search import _immutable_array, _run_parallel
from .payload import Match, MatchPayload, PreparedTemplate

# --- search internals (measured on the synthetic farm; see module docstring) --- #
# Local-normalisation scale on the ground (0.5 m placed 27/36, 0.8 m 30/36).
_NORM_SIGMA_M = 0.8
# Coarse angle step: at most 3° off before the refine, which fixes the rest.
_COARSE_ANGLE_STEP_DEG = 6.0
# Coarse scales are spaced about this ratio apart across the photo resolution range.
_COARSE_SCALE_RATIO = 1.1
# A single declared photo resolution allows this much altitude drift either way.
_PHOTO_GSD_TOLERANCE = 0.1
_FINE_ANGLE_SPAN_DEG = 4.0
_FINE_ANGLE_STEP_DEG = 1.0
_FINE_SCALE_SPAN = 0.05
_FINE_SCALE_STEPS = 5
_COARSE_TOP_K = 6  # distinct candidates refined at fine resolution
# The coarse sweep runs on both fields shrunk by this factor (4x fewer pixels).
_COARSE_DOWNSAMPLE = 2
_ROI_PAD_PX = 6
_PER_COMBO_PEAKS = 3
_MIN_PATTERN_PX = 12
# The displayed photo is capped so placement pairs stay light in session state.
_DISPLAY_MAX_SIDE = 1200


def _positive(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


@dataclass(frozen=True, slots=True)
class SurveyConfig:
    """Ground resolutions of a survey template and its photos, in metres per pixel.

    ``photo_gsd_m_per_px`` is one value, for photos flown at about the same height
    (searched within +/-10 %), or a ``(min, max)`` range, for photos flown at
    different heights.
    """

    gsd_m_per_px: float
    photo_gsd_m_per_px: float | tuple[float, float]
    top_match_count: int = 5

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "gsd_m_per_px", _positive("gsd_m_per_px", self.gsd_m_per_px)
        )
        photo = self.photo_gsd_m_per_px
        if isinstance(photo, (list, tuple)):
            if len(photo) != 2:
                raise ValueError(
                    "photo_gsd_m_per_px must be a number or a [min, max] pair, "
                    f"got {photo!r}"
                )
            lo, hi = (_positive("photo_gsd_m_per_px", v) for v in photo)
            if lo > hi:
                raise ValueError(f"photo_gsd_m_per_px range {photo!r} has min > max")
            object.__setattr__(self, "photo_gsd_m_per_px", (lo, hi))
        else:
            object.__setattr__(
                self, "photo_gsd_m_per_px", _positive("photo_gsd_m_per_px", photo)
            )
        if int(self.top_match_count) < 1:
            raise ValueError("top_match_count must be >= 1")

    @property
    def photo_gsd_range(self) -> tuple[float, float]:
        """The photo resolutions searched, in metres per pixel."""
        photo = self.photo_gsd_m_per_px
        if isinstance(photo, tuple):
            return photo
        return photo * (1 - _PHOTO_GSD_TOLERANCE), photo * (1 + _PHOTO_GSD_TOLERANCE)

    @property
    def scale(self) -> float:
        """Nominal photo-to-map scale factor (map pixels per photo pixel).

        The declared photo resolution, or the geometric middle of a declared range.
        """
        photo = self.photo_gsd_m_per_px
        nominal = math.sqrt(photo[0] * photo[1]) if isinstance(photo, tuple) else photo
        return nominal / self.gsd_m_per_px

    @property
    def coarse_scales(self) -> tuple[float, ...]:
        """Coarse search scales, relative to the nominal ``scale``."""
        lo, hi = (g / self.gsd_m_per_px / self.scale for g in self.photo_gsd_range)
        steps = max(1, round(math.log(hi / lo) / math.log(_COARSE_SCALE_RATIO)))
        if hi == lo:
            return (lo,)
        return tuple(float(v) for v in np.geomspace(lo, hi, steps + 1))

    @property
    def sigma_px(self) -> float:
        return _NORM_SIGMA_M / self.gsd_m_per_px


def local_normalize(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Zero local mean, unit local standard deviation (float32)."""
    g = gray.astype(np.float32)
    mean = cv2.GaussianBlur(g, (0, 0), sigma)
    d = g - mean
    std = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), sigma) + 1.0)
    return d / std


def _gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


@dataclass(slots=True)
class _Candidate:
    score: float
    angle: float
    scale: float
    x: int  # top-left of the rotated pattern's bounding box in the field
    y: int
    matrix: np.ndarray  # photo (map-scale) coords -> rotated pattern coords
    size_wh: tuple[int, int]


class SurveyEngine:
    """Template-side field built once; photos are matched against it."""

    def __init__(self, template: PreparedTemplate, cfg: SurveyConfig) -> None:
        self.cfg = cfg
        self.field = _immutable_array(
            local_normalize(_gray(template.rgb), cfg.sigma_px)
        )
        self.coarse_field = _immutable_array(_shrink(self.field))

    def photo_pattern(self, photo_rgb: np.ndarray) -> np.ndarray:
        """The photo at map scale, locally normalised (payload ``piece_field``)."""
        h, w = photo_rgb.shape[:2]
        s = self.cfg.scale
        size = (max(1, round(w * s)), max(1, round(h * s)))
        if min(size) < _MIN_PATTERN_PX:
            raise ValueError(
                f"photo covers only {size[0]}x{size[1]} map pixels; check the "
                "template's photo_gsd_m_per_px"
            )
        small = cv2.resize(photo_rgb, size, interpolation=cv2.INTER_AREA)
        return local_normalize(_gray(small), self.cfg.sigma_px)

    @staticmethod
    def _warp(pattern: np.ndarray, angle: float, scale: float):
        h, w = pattern.shape[:2]
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        matrix, (nw, nh) = rotate_expand_matrix((sh, sw), angle)
        # Fold the scaling into the affine: points map photo -> rotated pattern.
        S = np.array([[sw / w, 0, 0], [0, sh / h, 0], [0, 0, 1]], dtype=np.float64)
        full = np.vstack([matrix, [0, 0, 1]]) @ S
        M = full[:2]
        pat = cv2.warpAffine(pattern, M, (nw, nh), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(
            np.ones(pattern.shape[:2], np.uint8), M, (nw, nh), flags=cv2.INTER_NEAREST
        )
        return pat, mask, M

    def _eval(
        self,
        pattern: np.ndarray,
        angle: float,
        scale: float,
        roi: tuple[int, int, int, int] | None,
    ) -> list[_Candidate]:
        """Match one (angle, scale) on the whole coarse field or a full-field ROI."""
        pat, mask, M = self._warp(pattern, angle, scale)
        if roi is None:
            x0, y0, field = 0, 0, self.coarse_field
        else:
            x0, y0, x1, y1 = roi
            field = self.field[y0:y1, x0:x1]
        fh, fw = field.shape[:2]
        ph, pw = pat.shape[:2]
        if ph > fh or pw > fw:
            return []
        res = cv2.matchTemplate(field, pat, cv2.TM_CCOEFF_NORMED, mask=mask)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        out = []
        # A few separated peaks per combo (suppress a pattern-sized neighbourhood).
        work = res.copy()
        sup = max(3, min(pw, ph) // 3)
        for _ in range(_PER_COMBO_PEAKS if roi is None else 1):
            _, mx, _, (px, py) = cv2.minMaxLoc(work)
            if mx <= -1.0:
                break
            out.append(
                _Candidate(float(mx), angle, scale, x0 + px, y0 + py, M, (pw, ph))
            )
            work[
                max(0, py - sup) : py + sup + 1, max(0, px - sup) : px + sup + 1
            ] = -1.0
        return out

    def _lift(self, c: _Candidate, pattern: np.ndarray) -> _Candidate:
        """A coarse-field candidate, re-expressed at full map resolution."""
        h, w = pattern.shape[:2]
        sw, sh = max(1, round(w * c.scale)), max(1, round(h * c.scale))
        _, (nw, nh) = rotate_expand_matrix((sh, sw), c.angle)
        cx, cy = (v * _COARSE_DOWNSAMPLE for v in _centre(c))
        return _Candidate(
            c.score,
            c.angle,
            c.scale,
            round(cx - nw / 2),
            round(cy - nh / 2),
            c.matrix,
            (nw, nh),
        )

    def search(self, pattern: np.ndarray) -> list[Match]:
        angles = np.arange(0.0, 360.0, _COARSE_ANGLE_STEP_DEG)
        small = _shrink(pattern)
        tasks: list[Callable[[], list]] = [
            (lambda a=a, s=s: self._eval(small, float(a), s, None))
            for s in self.cfg.coarse_scales
            for a in angles
        ]
        coarse = [c for chunk in _run_parallel(tasks) for c in chunk]
        seeds = [self._lift(c, pattern) for c in _distinct(coarse, _COARSE_TOP_K)]

        fine_tasks: list[Callable[[], list]] = []
        fine_angles = np.arange(
            -_FINE_ANGLE_SPAN_DEG, _FINE_ANGLE_SPAN_DEG + 1e-9, _FINE_ANGLE_STEP_DEG
        )
        fine_scales = np.linspace(
            1 - _FINE_SCALE_SPAN, 1 + _FINE_SCALE_SPAN, _FINE_SCALE_STEPS
        )
        fh, fw = self.field.shape[:2]
        for seed in seeds:
            pw, ph = seed.size_wh
            # Room for the pattern to grow when rotated.
            pad = _ROI_PAD_PX + max(pw, ph) // 6
            roi = (
                max(0, seed.x - pad),
                max(0, seed.y - pad),
                min(fw, seed.x + pw + pad),
                min(fh, seed.y + ph + pad),
            )
            for da in fine_angles:
                for fs in fine_scales:
                    fine_tasks.append(
                        lambda a=(seed.angle + da) % 360, s=seed.scale * fs, r=roi: (
                            self._eval(pattern, float(a), float(s), r)
                        )
                    )
        fine = [c for chunk in _run_parallel(fine_tasks) for c in chunk]
        best = _distinct(fine, self.cfg.top_match_count)
        h, w = pattern.shape[:2]
        return [_to_match(c, (w, h)) for c in best]


def _shrink(field: np.ndarray) -> np.ndarray:
    h, w = field.shape[:2]
    size = (
        max(1, round(w / _COARSE_DOWNSAMPLE)),
        max(1, round(h / _COARSE_DOWNSAMPLE)),
    )
    return cv2.resize(field, size, interpolation=cv2.INTER_AREA)


def _centre(c: _Candidate) -> tuple[float, float]:
    return c.x + c.size_wh[0] / 2, c.y + c.size_wh[1] / 2


def _distinct(cands: list[_Candidate], count: int) -> list[_Candidate]:
    kept: list[_Candidate] = []
    for c in sorted(cands, key=lambda c: c.score, reverse=True):
        if len(kept) == count:
            break
        cx, cy = _centre(c)
        thresh = 0.3 * min(c.size_wh)
        if all(
            math.hypot(cx - _centre(k)[0], cy - _centre(k)[1]) > thresh for k in kept
        ):
            kept.append(c)
    if not kept:
        raise ValueError(
            "survey search produced no candidates (photo larger than the map?)"
        )
    return kept


def _to_match(c: _Candidate, photo_wh: tuple[int, int]) -> Match:
    w, h = photo_wh
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64) - 0.5
    quad = transform_points(corners, c.matrix) + np.array([c.x, c.y])
    centre = transform_points(np.array([[(w - 1) / 2, (h - 1) / 2]]), c.matrix)[0] + [
        c.x,
        c.y,
    ]
    x0, y0 = np.floor(quad.min(0)).astype(int)
    x1, y1 = np.ceil(quad.max(0)).astype(int)
    angle = float(c.angle % 360)
    return Match(
        score=c.score,
        rot=int(round(angle / 90.0)) % 4 * 90,
        scale=float(c.scale),
        tl=(int(x0), int(y0)),
        br=(int(x1), int(y1)),
        center=(float(centre[0]), float(centre[1])),
        row=1,
        col=1,
        contours=[np.round(quad).astype(np.int32)],
        angle_deg=angle,
    )


# One engine per (prepared template, survey config): building the field is the
# expensive part.
_ENGINE_CACHE: WeakKeyDictionary[PreparedTemplate, dict[SurveyConfig, SurveyEngine]] = (
    WeakKeyDictionary()
)


def get_survey_engine(template: PreparedTemplate, cfg: SurveyConfig) -> SurveyEngine:
    per_template = _ENGINE_CACHE.setdefault(template, {})
    engine = per_template.get(cfg)
    if engine is None:
        engine = per_template[cfg] = SurveyEngine(template, cfg)
    return engine


def _display_copy(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(1.0, _DISPLAY_MAX_SIDE / max(h, w))
    if s >= 1.0:
        return rgb
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def find_photo(
    photo_bgr: np.ndarray, template: PreparedTemplate, cfg: SurveyConfig
) -> MatchPayload:
    """Place one photo (BGR array) on a prepared survey template. Public API."""
    photo_rgb = bgr_to_rgb(to_bgr(photo_bgr))
    engine = get_survey_engine(template, cfg)
    pattern = engine.photo_pattern(photo_rgb)
    matches = engine.search(pattern)
    shown = _display_copy(photo_rgb)
    return MatchPayload(
        template_rgb=template.rgb,
        template_field=engine.field,
        piece_rgb=shown,
        piece_mask=np.full(shown.shape[:2], 255, np.uint8),
        piece_field=pattern,
        matches=matches,
        tabs_x=0,
        tabs_y=0,
        kind="survey",
        gsd_m_per_px=cfg.gsd_m_per_px,
    )
