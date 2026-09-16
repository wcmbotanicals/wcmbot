"""App callbacks: solving + candidate navigation over the typed session state.

Every callback returns (or yields, for the streamed batch solve) the same
fixed :data:`OUTPUT_FIELDS` tuple — session state plus the derived views.
That single small contract replaces the legacy 127-element output tuples.

:class:`AppRuntime` owns the template registry and a prepared-template cache
keyed by ``(template_id, rotation)``; holding strong references keeps the
per-(template, cfg) engine cache warm across solves (it is weak-keyed on the
prepared template).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2

from ..config import MatcherConfig
from ..imaging import is_heif, load_bgr
from ..multipiece import find_multipiece_regions, iter_region_crops
from ..payload import PreparedTemplate
from ..pipeline import find_piece, prepare_registered_template
from ..templates import TemplateRegistry
from ..viz import DIAGNOSTIC_KEYS, build_multipiece_overview
from . import views
from .state import PieceSolve, SolveSession

# Quality of the JPEG an undisplayable upload is transcoded to (visually
# lossless; the solve downsamples to its working resolution regardless).
TRANSCODE_JPEG_QUALITY = 95

# The one output contract shared by every callback and the interface wiring:
# (session, location_md, summary_md, template_img, overview_img, pair_img,
#  diag_piece, diag_piece_mask, diag_piece_field, diag_template_field).
OUTPUT_FIELDS = 10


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
    pixels. Returns None for displayable uploads and for unreadable ones —
    the solve then reports the read error on its own boundary."""
    if not piece_path or not is_heif(piece_path):
        return None
    try:
        image_bgr = load_bgr(piece_path)
    except Exception:
        return None
    out = Path(piece_path).with_suffix(".jpg")
    if not cv2.imwrite(
        str(out), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, TRANSCODE_JPEG_QUALITY]
    ):
        return None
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
        views.pairs_view(session),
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
        image_bgr = load_bgr(piece_path)
    except Exception as exc:
        session.error = f"Could not read the upload: {exc}"
        session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)
        return

    if not multipiece:
        session.total_expected = 1
        try:
            piece = PieceSolve(index=1, payload=find_piece(image_bgr, template, cfg))
        except Exception as exc:
            piece = PieceSolve(index=1, payload=None, error=str(exc))
        session.pieces.append(piece)
        session.elapsed_s = time.perf_counter() - start
        session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)
        return

    try:
        regions = find_multipiece_regions(image_bgr, cfg)
    except Exception as exc:
        session.error = f"Piece detection failed: {exc}"
        session.done = True
        yield render_outputs(runtime, session, template_id, rotation, show_grid)
        return
    session.total_expected = len(regions)
    if not regions:
        session.error = "No pieces detected in the image."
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
        except Exception as exc:
            piece = PieceSolve(index=idx, payload=None, region=region, error=str(exc))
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
    session.error = "Could not read the upload: not a supported image file."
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
    """Advance one piece's shown candidate by ``step`` and re-render."""
    if session is not None:
        for piece in session.pieces:
            if piece.index == piece_index:
                piece.cycle(step)
                break
        session = replace(session)
    return render_outputs(runtime, session, template_id, int(rotation), show_grid)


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
