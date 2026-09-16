"""Grid registration and pixel<->cell mapping.

**Wave-1 (agent B).** Maps the known ``cols×rows`` grid onto the template. The
non-puzzle border is stripped **upstream** by ``imaging.crop_border`` (see
``config.crop_x``/``crop_y``), so this registers the grid over the given
(already-cropped) extent — naive origin ``(0, 0)`` and extent-division cell
size, then corrected by the per-template ``GridCalibration`` (Wave 2.6:
origin = offset, cell ×= pitch — both shipped templates carry non-zero
offsets, so a calibrated origin is the norm, not the exception). Honours the
template's **non-uniform aspect** (cell width != cell height in general) and
exposes the core-side -> scale relation the normalizer uses (one core side ≈
one grid cell). ``crop_*`` is NOT consumed here.

This module is the single owner of px<->cell math: the scalar accessors
(``px_to_cell``/``cell_center``) and the vectorized ones
(``col_of_x``/``row_of_y``/``col_center_x``/``row_center_y``, used by the
search's proximity lattice; ``col_edges_x``/``row_edges_y``, used by the drawn
grid) share one formula by construction. The drawn grid (app overlay, print
export) is this same calibrated lattice — never a uniform extent/count split.

No grandfathered constants: any tolerance/weight is re-derived or harness-chosen.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .config import GridCalibration, MatcherConfig

# The template rotations every consumer offers (app dropdown, export CLI) —
# half turns only: :func:`register_grid` never transposes the grid (cols stay
# on the x-axis), so at 90/270 the matcher's lattice and any drawn/numbered
# grid would contradict each other on a non-square grid, and
# :func:`rotate_calibration` raises for fitted calibrations there for the same
# reason. A quarter-turned physical layout is handled by turning the *photo*.
TEMPLATE_ROTATIONS: tuple[int, ...] = (0, 180)


@dataclass(frozen=True, slots=True)
class GridRegistration:
    """Resolved grid geometry for a specific template image."""

    cols: int
    rows: int
    cell_w: float  # px per column (pitch-corrected template width / cols)
    cell_h: float  # px per row (pitch-corrected template height / rows)
    origin_x: float  # grid origin x in (cropped, rotated) template px — the
    origin_y: float  # calibration offset (0 only for an uncalibrated template)

    # -- vectorized primitives (the one home of the px<->cell formula) -- #
    def col_of_x(self, xs: np.ndarray) -> np.ndarray:
        """Vectorized x -> 1-indexed column containing it, clamped to the grid."""
        cols = np.floor((xs - self.origin_x) / self.cell_w).astype(np.int64) + 1
        return np.clip(cols, 1, self.cols)

    def row_of_y(self, ys: np.ndarray) -> np.ndarray:
        """Vectorized y -> 1-indexed row containing it, clamped to the grid."""
        rows = np.floor((ys - self.origin_y) / self.cell_h).astype(np.int64) + 1
        return np.clip(rows, 1, self.rows)

    def col_center_x(self, cols: np.ndarray) -> np.ndarray:
        """Vectorized 1-indexed column -> x pixel centre."""
        return self.origin_x + (cols - 0.5) * self.cell_w

    def row_center_y(self, rows: np.ndarray) -> np.ndarray:
        """Vectorized 1-indexed row -> y pixel centre."""
        return self.origin_y + (rows - 0.5) * self.cell_h

    def col_edges_x(self) -> np.ndarray:
        """The ``cols + 1`` column-boundary x positions, left to right (edge
        ``k`` separates columns ``k`` and ``k + 1``; the first/last bound the
        lattice)."""
        return self.origin_x + np.arange(self.cols + 1, dtype=np.float64) * self.cell_w

    def row_edges_y(self) -> np.ndarray:
        """The ``rows + 1`` row-boundary y positions, top to bottom."""
        return self.origin_y + np.arange(self.rows + 1, dtype=np.float64) * self.cell_h

    def scaled(self, sx: float, sy: float) -> GridRegistration:
        """This lattice on the image ``cv2.resize``-d by ``(sx, sy)`` (e.g. the
        print export's template upscaled to its DPI), so a drawing made on the
        resized image lands on the same physical cells.

        Coordinates here are pixel-index positions (pixel ``i``'s centre is
        ``i`` — the frame ``px_to_cell`` is evaluated in), and ``cv2.resize``
        aligns pixel centres, so ``x' = (x + 0.5)·sx − 0.5``: pitch scales,
        the origin picks up the half-pixel term."""
        return replace(
            self,
            cell_w=self.cell_w * sx,
            cell_h=self.cell_h * sy,
            origin_x=(self.origin_x + 0.5) * sx - 0.5,
            origin_y=(self.origin_y + 0.5) * sy - 0.5,
        )

    # -- scalar accessors (delegate to the vectorized formula) -- #
    def cell_center(self, row: int, col: int) -> tuple[float, float]:
        """1-indexed (row, col) -> (x, y) pixel centre."""
        return (
            float(self.col_center_x(np.float64(col))),
            float(self.row_center_y(np.float64(row))),
        )

    def cell_centers(self) -> np.ndarray:
        """All cell centres as an (rows*cols, 2) float array of (x, y),
        row-major (row outer, col inner) so index ``(r-1)*cols + (c-1)`` is the
        centre of 1-indexed cell ``(r, c)``."""
        xs = self.col_center_x(np.arange(1, self.cols + 1, dtype=np.float64))
        ys = self.row_center_y(np.arange(1, self.rows + 1, dtype=np.float64))
        gx, gy = np.meshgrid(xs, ys)  # both (rows, cols)
        return np.stack([gx.ravel(), gy.ravel()], axis=1)

    def px_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Pixel -> 1-indexed (row, col) of the cell containing it, clamped to
        the grid."""
        col = int(self.col_of_x(np.float64(x)))
        row = int(self.row_of_y(np.float64(y)))
        return (row, col)


def rotate_calibration(
    cal: GridCalibration, rotation: int, unrotated_shape: tuple[int, int]
) -> GridCalibration:
    """Map a calibration fit in the template's 0° (post-crop) frame into the
    frame after a **clockwise** cardinal rotation of that image (the registry
    calibrations are all fit at 0°: sample over its rotation-0 singles, grass
    over its rotation-0 corner anchors).

    The calibrated grid spans ``[offset, offset + pitch·extent]`` per axis;
    rotating the image maps that box's corners, and the box's new min-corner
    is the rotated frame's offset (pitches are axis-length ratios, so 180°
    keeps them and 90°/270° would swap them). ``unrotated_shape`` is the
    (H, W) of the 0°-frame image the calibration was fit on.

    90°/270° with a non-identity calibration raise: ``register_grid`` keeps
    ``cfg.cols`` on the x-axis for every rotation (it does not transpose the
    grid), so a fitted calibration cannot be expressed in those frames —
    supporting that needs grid transposition first, and no shipped template
    uses it (registry rotations are 0 and 180). Loud, not silently wrong.
    """
    rotation = int(rotation) % 360
    if rotation not in (0, 90, 180, 270):
        raise ValueError(f"rotation must be a multiple of 90, got {rotation}")
    if cal == GridCalibration():  # identity is rotation-invariant
        return cal
    if rotation == 0:
        return cal
    if rotation == 180:
        h, w = unrotated_shape
        return GridCalibration(
            offset_x=w * (1.0 - cal.pitch_x) - cal.offset_x,
            offset_y=h * (1.0 - cal.pitch_y) - cal.offset_y,
            pitch_x=cal.pitch_x,
            pitch_y=cal.pitch_y,
        )
    raise ValueError(
        "rotate_calibration: 90/270 template rotation with a non-identity "
        "calibration is unsupported (register_grid does not transpose "
        "cols/rows across rotations) — fit the calibration at the used "
        "rotation or add grid transposition first"
    )


def register_grid(
    template_shape: tuple[int, int],
    cfg: MatcherConfig,
    *,
    calibration: GridCalibration | None = None,
) -> GridRegistration:
    """Build the grid registration for a (already border-cropped) template of
    shape (H, W). The naive cell size is the extent / (cols, rows) with origin
    ``(0, 0)`` — ``cfg.crop_x``/``crop_y`` are consumed upstream by
    ``imaging.crop_border``, not here.

    The calibration (Wave 2.6) then applies a per-template die-cut correction:
    ``origin = (offset_x, offset_y)`` and ``cell *= (pitch_x, pitch_y)``. Identity
    by default, so an un-calibrated template registers exactly as before (naive
    division, origin 0). The correction is in *this* frame: registry values are
    fit in the 0° post-crop frame, so a rotated preparation must pass the
    :func:`rotate_calibration`-transformed value via ``calibration`` (as
    ``pipeline.prepare_template`` does); ``cfg.calibration`` raw is only correct
    at rotation 0.
    """
    h, w = int(template_shape[0]), int(template_shape[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"template_shape must be positive, got {template_shape}")
    if cfg.cols <= 0 or cfg.rows <= 0:
        raise ValueError(f"grid must be positive, got cols={cfg.cols} rows={cfg.rows}")
    cal = cfg.calibration if calibration is None else calibration
    return GridRegistration(
        cols=cfg.cols,
        rows=cfg.rows,
        cell_w=(w / cfg.cols) * cal.pitch_x,
        cell_h=(h / cfg.rows) * cal.pitch_y,
        origin_x=cal.offset_x,
        origin_y=cal.offset_y,
    )


def core_side_to_scale(core_side_px: float, reg: GridRegistration) -> float:
    """Convert a measured piece core-side length (px) to the scale factor that
    maps the piece into template space (core side ≈ one grid cell).

    The template cell is non-square in general, so the core (≈ one square cell of
    the printed puzzle) is matched against the mean cell side; the search then
    refines within ``cfg.scale_window`` around this estimate.
    """
    if core_side_px <= 0:
        raise ValueError(f"core_side_px must be positive, got {core_side_px}")
    template_cell = 0.5 * (reg.cell_w + reg.cell_h)
    return template_cell / float(core_side_px)
