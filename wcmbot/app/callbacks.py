"""App callbacks: solving + candidate navigation over the typed session state.

Solve and frame callbacks return (or yield) the same fixed
:data:`OUTPUT_FIELDS` tuple — session state plus the derived views. Candidate
buttons update only their five affected views. Both contracts stay small and
replace the legacy 127-element output tuples.

:class:`AppRuntime` owns the template registry and a prepared-template cache
keyed by ``(template_id, rotation)``; holding strong references keeps the
per-(template, cfg) engine cache warm across solves (it is weak-keyed on the
prepared template).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import pillow_heif
from PIL import Image, UnidentifiedImageError

from ..config import MatcherConfig
from ..imaging import is_heif, limit_pixels, load_bgr
from ..multipiece import find_multipiece_regions, iter_region_crops
from ..payload import PreparedTemplate
from ..pipeline import find_piece, prepare_registered_template
from ..templates import TemplateRegistry
from ..viz import DIAGNOSTIC_KEYS, build_multipiece_overview
from . import views
from .state import PieceSolve, SolveSession

# Quality of the JPEG an undisplayable upload is transcoded to (visually
# lossless at the public app's bounded working resolution).
TRANSCODE_JPEG_QUALITY = 95
TRANSCODE_MAX_PIXELS = 6_000_000

# Public Space resource limits. Gradio applies the byte cap before callbacks;
# validate_upload repeats it and checks dimensions from the image header so
# direct callback use and HEIF transcoding have the same boundary.
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_PIXELS = 50_000_000
MAX_MULTIPIECE_REGIONS = 128

logger = logging.getLogger(__name__)

# The one output contract shared by every callback and the interface wiring:
# (session, location_md, summary_md, template_img, overview_img, diag_piece,
#  diag_piece_mask, diag_piece_field, diag_template_field). Placement
# confirmations react directly to the streamed session state.
OUTPUT_FIELDS = 9


class UploadValidationError(ValueError):
    """An upload is invalid or exceeds the public service limits."""


def validate_upload(piece_path: str) -> None:
    """Reject oversized/invalid uploads before OpenCV performs a full decode."""
    path = Path(piece_path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise UploadValidationError("upload is not readable") from exc
    if size > MAX_UPLOAD_BYTES:
        raise UploadValidationError(
            f"upload exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"
        )
    try:
        if is_heif(piece_path):
            width, height = pillow_heif.open_heif(path).size
        else:
            with Image.open(path) as image:
                width, height = image.size
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise UploadValidationError("upload is not a supported image") from exc
    if width <= 0 or height <= 0 or width * height > MAX_UPLOAD_PIXELS:
        raise UploadValidationError(
            f"image exceeds the {MAX_UPLOAD_PIXELS // 1_000_000} megapixel limit"
        )


@dataclass
class AppRuntime:
    """Process-level app context: registry + config overrides + template cache.

    ``extra_overrides`` is the CLI's config channel (``--gpu`` ->
    ``{"backend": "torch"}``) layered through ``config_for_spec`` — no env
    vars (the legacy ``WCMBOT_USE_TORCH`` plumbing is dead).
    """

    registry: TemplateRegistry
    extra_overrides: dict[str, object] | None = None
    _prepared: dict[tuple[str, int], tuple[MatcherConfig, PreparedTemplate]] = field(
        default_factory=dict, repr=False
    )

    def prepared(
        self, template_id: str, rotation: int
    ) -> tuple[MatcherConfig, PreparedTemplate]:
        """The config and prepared template for a (template, rotation),
        loading + preparing once per pair. The prepared template carries the
        calibrated lattice the grid overlay draws, so views need no spec."""
        key = (template_id, int(rotation))
        hit = self._prepared.get(key)
        if hit is None:
            hit = prepare_registered_template(
                self.registry.get(template_id),
                rotation=int(rotation),
                extra_overrides=self.extra_overrides,
            )
            self._prepared[key] = hit
        return hit


def browser_displayable_upload(piece_path: str | None) -> str | None:
    """A JPEG copy of an upload browsers cannot preview, else None.

    HEIC/HEIF is the one such format the upload accepts: Gradio (with the HEIF
    Pillow opener) passes it through, the solve decodes it, but Chrome and
    Firefox render a broken image in the upload box. The interface swaps the
    upload for this copy before solving, so preview and solve see the same
    pixels. Returns None for an already-displayable upload. Invalid uploads
    raise for the interface's stable rejection boundary."""
    if not piece_path:
        return None
    validate_upload(piece_path)
    if not is_heif(piece_path):
        return None
    image_bgr = limit_pixels(load_bgr(piece_path), TRANSCODE_MAX_PIXELS)
    out = Path(piece_path).with_suffix(".jpg")
    if not cv2.imwrite(
        str(out), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, TRANSCODE_JPEG_QUALITY]
    ):
        raise UploadValidationError("could not create a browser preview")
    return str(out)


def render_outputs(
    runtime: AppRuntime,
    session: SolveSession | None,
    template_id: str,
    rotation: int,
    show_grid: bool,
) -> tuple:
    """Derive the full :data:`OUTPUT_FIELDS` tuple from a session, in the
    current (template, rotation) frame. A live session is always in that frame:
    the interface's stream lock makes a frame change impossible mid-solve, and
    every frame change resets the session."""
    _, template = runtime.prepared(template_id, rotation)
    diag = views.diagnostics_views(session)
    return (
        session,
        views.location_markdown(session),
        views.summary_markdown(session),
        views.template_view(template, show_grid, session),
        session.overview_rgb if session is not None else None,
        *(diag[key] for key in DIAGNOSTIC_KEYS),
    )


def solve(
    runtime: AppRuntime,
    piece_path: str | None,
    template_id: str,
    rotation: int,
    multipiece: bool,
    show_grid: bool,
):
    """Solve an upload (single piece, or streamed multipiece batch).

    Yields :data:`OUTPUT_FIELDS` tuples as pieces finish. Each yield carries a
    fresh (shallow-copied) session object so Gradio's change detection — and
    the ``@gr.render`` per-piece controls — always fire.

    The pipeline stays fail-loud; this callback is the one boundary that
    degrades gracefully: a per-piece failure becomes that piece's ``error``
    (the rest of a batch continues), an input failure becomes a session-level
    ``error``. The batch loop composes the two public multipiece halves
    (``iter_region_crops`` + ``find_piece``) instead of
    ``iter_multipiece_payloads`` precisely to get that per-piece boundary —
    the pad math and detection stay owned by ``multipiece``.
    """
    rotation = int(rotation)
    if not piece_path:
        yield render_outputs(runtime, None, template_id, rotation, show_grid)
        return

    cfg, template = runtime.prepared(template_id, rotation)
    session = SolveSession(multipiece=bool(multipiece))
    start = time.perf_counter()

    try:
        validate_upload(piece_path)
        image_bgr = load_bgr(piece_path)
    except Exception:
        logger.exception("Upload validation or decode failed")
        session.error = "Could not read the upload. Check its format and size."
        session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)
        return

    if not multipiece:
        session.total_expected = 1
        try:
            piece = PieceSolve(index=1, payload=find_piece(image_bgr, template, cfg))
        except Exception:
            logger.exception("Single-piece solve failed")
            piece = PieceSolve(
                index=1, payload=None, error="Could not solve this piece."
            )
        session.pieces.append(piece)
        session.elapsed_s = time.perf_counter() - start
        session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)
        return

    try:
        regions = find_multipiece_regions(image_bgr, cfg)
    except Exception:
        logger.exception("Multipiece detection failed")
        session.error = "Piece detection failed. Check the photo and try again."
        session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)
        return
    session.total_expected = len(regions)
    if not regions:
        session.error = "No pieces detected in the image."
        session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)
        return
    if len(regions) > MAX_MULTIPIECE_REGIONS:
        session.error = (
            f"Detected {len(regions)} regions; the public batch limit is "
            f"{MAX_MULTIPIECE_REGIONS}. Split the photo into smaller batches."
        )
        session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)
        return
    session.overview_rgb = build_multipiece_overview(image_bgr, regions)
    # Overview + progress first, then one update per solved piece.
    yield render_outputs(runtime, session, template_id, rotation, show_grid)

    for idx, region, crop_bgr in iter_region_crops(image_bgr, cfg, regions=regions):
        try:
            piece = PieceSolve(
                index=idx, payload=find_piece(crop_bgr, template, cfg), region=region
            )
        except Exception:
            logger.exception("Batch solve failed for piece %d", idx)
            piece = PieceSolve(
                index=idx,
                payload=None,
                region=region,
                error="Could not solve this piece.",
            )
        session.pieces.append(piece)
        session.elapsed_s = time.perf_counter() - start
        session = replace(session)
        if len(session.pieces) == session.total_expected:
            session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)


def reject_upload(
    runtime: AppRuntime,
    multipiece: bool,
    template_id: str,
    rotation: int,
    show_grid: bool,
) -> tuple:
    """Views for an upload Gradio's own image preprocessing rejected: that
    happens in the first event step taking the upload as input, before any
    callback runs, so no callback can catch it and report it on the session
    boundary — the interface calls this from that step's ``.failure``."""
    session = SolveSession(multipiece=bool(multipiece), done=True)
    session.error = "Could not read the upload. Check its format and size."
    return render_outputs(runtime, session, template_id, int(rotation), show_grid)


def fail_solve(
    runtime: AppRuntime,
    session: SolveSession | None,
    multipiece: bool,
    template_id: str,
    rotation: int,
    show_grid: bool,
) -> tuple:
    """Replace an interrupted/failed stream with a stable public error view."""
    if session is None:
        session = SolveSession(multipiece=bool(multipiece))
    else:
        session = replace(session)
    session.done = True
    session.error = (
        "The solve did not complete. Try again or split the photo into a smaller batch."
    )
    return render_outputs(runtime, session, template_id, int(rotation), show_grid)


def cycle_candidate(
    runtime: AppRuntime,
    piece_index: int,
    step: int,
    session: SolveSession | None,
    template_id: str,
    rotation: int,
    show_grid: bool,
) -> tuple:
    """Advance one piece and return the views affected by that selection.

    The shared ``PieceSolve`` is mutated in place, so an in-flight solve keeps
    the choice on its later yields. Deliberately do not return the whole
    session: a concurrent callback must not overwrite a newer streamed
    session snapshot (notably its final ``done``/elapsed fields).
    """
    selected: PieceSolve | None = None
    if session is not None:
        for piece in session.pieces:
            if piece.index == piece_index:
                piece.cycle(step)
                selected = piece
                break
    _, template = runtime.prepared(template_id, int(rotation))
    return (
        views.location_markdown(session),
        views.summary_markdown(session),
        views.template_view(template, show_grid, session),
        views.piece_confirmation_view(selected) if selected is not None else None,
        views.piece_confirmation_markdown(selected)
        if selected is not None
        else views.PROMPT_DETAILS,
    )


def reset_session(
    runtime: AppRuntime, template_id: str, rotation: int, show_grid: bool
) -> tuple:
    """Blank views for a fresh template/rotation (any prior matches would be
    stale in the new frame, so the session is dropped, not re-displayed)."""
    return render_outputs(runtime, None, template_id, int(rotation), show_grid)


def refresh_views(
    runtime: AppRuntime,
    session: SolveSession | None,
    template_id: str,
    rotation: int,
    show_grid: bool,
) -> tuple:
    """Re-render the current session (grid-overlay toggle)."""
    return render_outputs(runtime, session, template_id, int(rotation), show_grid)
