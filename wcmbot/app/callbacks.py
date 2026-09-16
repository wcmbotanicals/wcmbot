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

from ..config import MatcherConfig
from ..imaging import load_bgr
from ..multipiece import find_multipiece_regions, iter_region_crops
from ..payload import PreparedTemplate
from ..pipeline import find_piece, prepare_template
from ..templates import TemplateRegistry, TemplateSpec, config_for_spec
from ..viz import DIAGNOSTIC_KEYS, build_multipiece_overview
from . import views
from .state import PieceSolve, SolveSession

# The one output contract shared by every callback and the interface wiring:
# (session, location_md, summary_md, template_img, overview_img, pair_img,
#  diag_piece, diag_piece_mask, diag_piece_field, diag_template_field).
OUTPUT_FIELDS = 10

# The template rotations the app offers — 0/180 for EVERY template, not a
# per-template choice: ``geometry.register_grid`` never transposes the grid
# (cols stay on the x-axis), so at 90/270 the matcher's cell lattice and the
# drawn/numbered grid would contradict each other on any non-square grid, and
# ``rotate_calibration`` raises for fitted calibrations at 90/270 for the same
# reason. A quarter-turned physical layout is handled by turning the *photo*.
ROTATION_CHOICES = (0, 180)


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

    def spec(self, template_id: str) -> TemplateSpec:
        return self.registry.get(template_id)

    def prepared(
        self, template_id: str, rotation: int
    ) -> tuple[TemplateSpec, MatcherConfig, PreparedTemplate]:
        """The spec, config and prepared template for a (template, rotation),
        loading + preparing once per pair."""
        spec = self.spec(template_id)
        key = (template_id, int(rotation))
        hit = self._prepared.get(key)
        if hit is None:
            cfg = config_for_spec(spec, self.extra_overrides)
            template = prepare_template(
                load_bgr(str(spec.template_path)), cfg, rotation=int(rotation)
            )
            hit = (cfg, template)
            self._prepared[key] = hit
        return (spec, *hit)


def render_outputs(
    runtime: AppRuntime,
    session: SolveSession | None,
    template_id: str,
    rotation: int,
    show_grid: bool,
) -> tuple:
    """Derive the full :data:`OUTPUT_FIELDS` tuple from a session.

    A session is always rendered in the frame it was **solved** in (its stored
    ``template_id``/``rotation``), not the current dropdown values — a
    session's placements are only meaningful in its own frame. (The interface
    also locks the frame controls while a stream runs, so a frame change
    cannot interleave with one; this pin is the render-side invariant, not a
    recovery path.) The passed ``template_id``/``rotation`` drive only the
    blank (no-session) render.
    """
    if session is not None:
        template_id, rotation = session.template_id, session.rotation
    spec, _, template = runtime.prepared(template_id, rotation)
    diag = views.diagnostics_views(session)
    return (
        session,
        views.location_markdown(session),
        views.summary_markdown(session),
        views.template_view(template.rgb, spec, int(rotation), show_grid, session),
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

    _, cfg, template = runtime.prepared(template_id, rotation)
    session = SolveSession(
        template_id=template_id, rotation=rotation, multipiece=bool(multipiece)
    )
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
        regions, _ = find_multipiece_regions(image_bgr, cfg)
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
