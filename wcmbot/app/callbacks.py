"""App callbacks: solving + candidate navigation over the typed session state.

Solve and frame callbacks return (or yield) the same fixed
:data:`OUTPUT_FIELDS` tuple — session state plus the derived views. Candidate
buttons return :data:`CANDIDATE_OUTPUT_FIELDS` values (``None`` = leave that
output unchanged). Both contracts stay small — never wide positional output
tuples.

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
from ..imaging import is_heif, load_bgr, load_photo
from ..multipiece import find_multipiece_regions, iter_region_crops
from ..payload import PreparedTemplate
from ..pipeline import find_piece, prepare_registered_template
from ..survey import find_photo
from ..templates import TemplateRegistry
from ..viz import DIAGNOSTIC_KEYS, build_multipiece_overview
from . import views
from .state import PieceSolve, SolveSession

# Quality of the JPEG an undisplayable upload is transcoded to (visually
# lossless). The copy keeps full resolution: it replaces the upload for the
# solve too, and multipiece crops are cut from the full-resolution photo.
TRANSCODE_JPEG_QUALITY = 95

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
# Candidate buttons: (location_md, summary_md, template_img, piece_image,
#  piece_details); None leaves an output unchanged.
CANDIDATE_OUTPUT_FIELDS = 5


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
    vars.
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
    pixels — at full resolution, so a HEIC batch photo is cropped and matched
    exactly like a JPEG one (only detection runs at the working resolution).
    Returns None for an already-displayable upload. Invalid uploads raise for
    the interface's stable rejection boundary."""
    if not piece_path:
        return None
    validate_upload(piece_path)
    if not is_heif(piece_path):
        return None
    image_bgr = load_bgr(piece_path)
    out = Path(piece_path).with_suffix(".jpg")
    if not cv2.imwrite(
        str(out), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, TRANSCODE_JPEG_QUALITY]
    ):
        raise UploadValidationError("could not create a browser preview")
    return str(out)


def global_views(
    runtime: AppRuntime,
    session: SolveSession | None,
    template_id: str,
    rotation: int,
    show_grid: bool,
) -> tuple:
    """The session-wide result views ``(location_md, summary_md,
    template_img)`` — the ones every piece's candidate choice feeds into."""
    _, template = runtime.prepared(template_id, int(rotation))
    kind = runtime.registry.get(template_id).kind
    return (
        views.location_markdown(session, kind),
        views.summary_markdown(session, kind),
        # A survey map has no piece grid to overlay.
        views.template_view(template, show_grid and kind == "jigsaw", session),
    )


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
    diag = views.diagnostics_views(session)
    return (
        session,
        *global_views(runtime, session, template_id, rotation, show_grid),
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
    spec = runtime.registry.get(template_id)
    session = SolveSession(multipiece=bool(multipiece))
    start = time.perf_counter()

    try:
        validate_upload(piece_path)
        # A survey photo keeps its transparency: it gives the photo its shape.
        load = load_photo if spec.kind == "survey" else load_bgr
        image_bgr = load(piece_path)
    except Exception:
        logger.exception("Upload validation or decode failed")
        session.error = "Could not read the upload. Check its format and size."
        session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)
        return

    if spec.kind == "survey":
        # One photo per upload: the multipiece setting does not apply to survey maps.
        session.multipiece = False
        session.total_expected = 1
        try:
            piece = PieceSolve(
                index=1, payload=find_photo(image_bgr, template, spec.survey)
            )
        except Exception:
            logger.exception("Survey photo placement failed")
            piece = PieceSolve(
                index=1, payload=None, error="Could not place this photo."
            )
        session.pieces.append(piece)
        session.elapsed_s = time.perf_counter() - start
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
    """Advance one piece's candidate; return :data:`CANDIDATE_OUTPUT_FIELDS`
    values, ``None`` meaning "leave that output unchanged".

    The shared ``PieceSolve`` is mutated in place, so a running stream shows
    the choice on its next yield. While the stream runs, only the piece's own
    image + details are written: the session this click read may already be
    stale, and session-wide views rendered from it could land *after* the
    stream's final yield (a stuck "Solving 28/28", a missing last row). The
    interface redraws those views from the final session when the stream
    ends; once the session is done, this callback owns them. It never writes
    the session itself (the interface's follow-up step re-writes whatever
    session is current, refreshing its idle expiry). An expired session says
    so rather than blanking the results still on screen.
    """
    if session is None:
        return (None, views.PROMPT_EXPIRED, None, None, views.PROMPT_EXPIRED)
    selected = next((p for p in session.pieces if p.index == piece_index), None)
    if selected is None:
        return (None,) * CANDIDATE_OUTPUT_FIELDS
    selected.cycle(step)
    piece_views = (
        views.piece_confirmation_view(selected),
        views.piece_confirmation_markdown(selected),
    )
    if not session.done:
        return (None, None, None, *piece_views)
    return (
        *global_views(runtime, session, template_id, rotation, show_grid),
        *piece_views,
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
