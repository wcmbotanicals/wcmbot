"""Gradio Blocks layout + event wiring.

Layout only: solving lives in ``callbacks``, pixels/markdown in ``views``.
Per-piece candidate controls are built dynamically with ``@gr.render`` from
the typed session state — the legacy app pre-allocated 50 hidden button
groups and threaded their visibility through every callback (the infamous
127-element tuples); all of that is gone.
"""

from __future__ import annotations

from functools import partial

import gradio as gr

from .. import __version__
from ..geometry import TEMPLATE_ROTATIONS
from . import ads, callbacks, views
from .callbacks import AppRuntime
from .state import SolveSession

MULTIPIECE_DEFAULT = True
SHOW_GRID_DEFAULT = True


def build_interface(runtime: AppRuntime) -> gr.Blocks:
    """Assemble the app around a runtime (registry + config overrides)."""
    registry = runtime.registry
    initial_id = registry.default_template_id
    initial_rotation = registry.get(initial_id).default_rotation
    _, initial_template = runtime.prepared(initial_id, initial_rotation)
    initial_view = views.template_view(initial_template, SHOW_GRID_DEFAULT, None)

    # Gradio 6: the theme is a launch() parameter — main.py passes it there.
    with gr.Blocks(title=f"🧩 WCMBot v{__version__}") as demo:
        gr.Markdown(views.header_markdown(__version__))

        # Random advertisement banner per session (key feature).
        ad_banner = gr.HTML()
        demo.load(fn=ads.random_ad, outputs=[ad_banner])

        session = gr.State(None)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Upload puzzle piece(s)")
                piece_input = gr.Image(
                    label="Puzzle piece photo",
                    type="filepath",
                    sources=["upload", "clipboard"],
                    height=300,
                    elem_id="piece-input",
                )
                overview_header = gr.Markdown(
                    "### Multipiece overview (numbered)", visible=MULTIPIECE_DEFAULT
                )
                overview_img = gr.Image(
                    label="Detected pieces",
                    type="numpy",
                    interactive=False,
                    height=300,
                    visible=MULTIPIECE_DEFAULT,
                    elem_id="overview",
                )
                with gr.Accordion("Settings", open=False, elem_id="settings"):
                    template_dd = gr.Dropdown(
                        label="Template",
                        choices=registry.choices(),
                        value=initial_id,
                    )
                    multipiece_cb = gr.Checkbox(
                        label="Multipiece mode (batch)",
                        value=MULTIPIECE_DEFAULT,
                        info=(
                            "Detect every piece in the upload and solve each in "
                            "sequence. Uncheck for a single-piece photo."
                        ),
                    )
                    rotation_dd = gr.Dropdown(
                        label="Template rotation (degrees)",
                        choices=list(TEMPLATE_ROTATIONS),
                        value=initial_rotation,
                        info=(
                            "Rotate the template to match how the physical "
                            "puzzle is laid out (0/180 — the matching grid "
                            "does not transpose). Changing it resets results."
                        ),
                    )
                    show_grid_cb = gr.Checkbox(
                        label="Show grid on template",
                        value=SHOW_GRID_DEFAULT,
                        info="Grid lines with row/column numbers.",
                    )
                    diag_cb = gr.Checkbox(
                        label="Show diagnostic panels",
                        value=False,
                        info=(
                            "Mask + correlation imagery for single-piece mode "
                            "(batch mode shows the overview and pairs instead)."
                        ),
                    )
                solve_btn = gr.Button(
                    "🔍 Find piece location", variant="primary", size="lg"
                )

            with gr.Column(scale=1):
                gr.Markdown("### Inferred placement")
                location_md = gr.Markdown(views.PROMPT_UPLOAD, elem_id="location")
                summary_md = gr.Markdown(views.PROMPT_DETAILS, elem_id="summary")
                gr.Markdown("### Template")
                template_img = gr.Image(
                    value=initial_view,
                    type="numpy",
                    interactive=False,
                    show_label=False,  # the default "Image" chip covers labels
                    elem_id="template-view",
                )

        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("### Placement confirmation (piece vs matched region)")
                pair_img = gr.Image(
                    type="numpy",
                    interactive=False,
                    show_label=False,
                    elem_id="pair-view",
                )
            with gr.Column(scale=1, elem_id="candidates"):
                gr.Markdown("### Per-piece candidates")

                @gr.render(inputs=[session])
                def piece_controls(sess: SolveSession | None):
                    if sess is None or not sess.solved_pieces:
                        gr.Markdown("Candidate controls appear after a solve.")
                        return
                    for piece in sess.solved_pieces:
                        total = len(piece.payload.matches)
                        with gr.Group():
                            gr.Markdown(
                                f"**Piece {piece.index}** — candidate "
                                f"{piece.match_index + 1}/{total}"
                            )
                            if total <= 1:
                                continue
                            with gr.Row():
                                for label, step in (("◀ Prev", -1), ("Next ▶", 1)):
                                    # Inert until the stream ends (see the
                                    # stream-lock note below).
                                    gr.Button(
                                        label, size="sm", interactive=sess.done
                                    ).click(
                                        fn=partial(
                                            callbacks.cycle_candidate,
                                            runtime,
                                            piece.index,
                                            step,
                                        ),
                                        inputs=[
                                            session,
                                            template_dd,
                                            rotation_dd,
                                            show_grid_cb,
                                        ],
                                        outputs=outputs,
                                    )

        diag_row = gr.Row(visible=False, elem_id="diagnostics")
        with diag_row:
            diag_piece = gr.Image(
                label="Piece (cropped)", type="numpy", interactive=False, height=260
            )
            diag_mask = gr.Image(
                label="Piece mask", type="numpy", interactive=False, height=260
            )
            diag_piece_field = gr.Image(
                label="Piece field", type="numpy", interactive=False, height=260
            )
            diag_template_field = gr.Image(
                label="Template field", type="numpy", interactive=False, height=260
            )

        # The one output contract (callbacks.OUTPUT_FIELDS, in order).
        outputs = [
            session,
            location_md,
            summary_md,
            template_img,
            overview_img,
            pair_img,
            diag_piece,
            diag_mask,
            diag_piece_field,
            diag_template_field,
        ]
        assert len(outputs) == callbacks.OUTPUT_FIELDS

        solve_inputs = [
            piece_input,
            template_dd,
            rotation_dd,
            multipiece_cb,
            show_grid_cb,
        ]
        # A solve stream owns its session until it ends. Gradio cancellation
        # is cooperative: a cancelled stream still delivers the yield already
        # computing on its worker thread (the Wave-4 browser smoke caught one
        # landing ~0.5 s AFTER a frame reset, leaving an old-frame table stuck
        # under the new dropdown value). So nothing that re-frames, re-renders
        # or re-solves a session may interleave with a stream:
        # - the lock step disables those controls AND clears the session, so
        #   the previous solve's candidate buttons are re-rendered away rather
        #   than staying live under the new photo (new ones render inert until
        #   the session is done). It is QUEUED on purpose: a State written by a
        #   queue-free event does not fire gr.render, so the stale buttons
        #   survived until the stream's first yield (browser-test measured);
        # - a HEIC upload is swapped for a JPEG copy before the solve (browsers
        #   other than Safari cannot preview HEIC); a no-op for anything else;
        # - the unlock hangs off `.failure` as well as `.then` — Gradio 6 skips
        #   `.then` after a failed step, which otherwise left every control
        #   disabled until a page reload. An upload Gradio's image
        #   preprocessing cannot decode fails the transcode step (the first to
        #   take it as input), whose only output shows no error, so that
        #   step's `.failure` also reports it on the session.
        stream_locked = [piece_input, solve_btn, template_dd, rotation_dd, show_grid_cb]

        def _begin_stream() -> list:
            return [*(gr.update(interactive=False) for _ in stream_locked), None]

        def _end_stream() -> list:
            return [gr.update(interactive=True) for _ in stream_locked]

        def _displayable_upload(piece_path: str | None):
            jpeg = callbacks.browser_displayable_upload(piece_path)
            return gr.update() if jpeg is None else jpeg

        def _reject_upload(*frame) -> list:
            return [*_end_stream(), *callbacks.reject_upload(runtime, *frame)]

        solve_fn = partial(callbacks.solve, runtime)
        for trigger in (piece_input.upload, solve_btn.click):
            transcoding = trigger(
                fn=_begin_stream, outputs=[*stream_locked, session]
            ).then(fn=_displayable_upload, inputs=piece_input, outputs=piece_input)
            transcoding.failure(
                fn=_reject_upload,
                inputs=[multipiece_cb, template_dd, rotation_dd, show_grid_cb],
                outputs=[*stream_locked, *outputs],
                queue=False,
            )
            solving = transcoding.then(
                fn=solve_fn, inputs=solve_inputs, outputs=outputs
            )
            solving.then(fn=_end_stream, outputs=stream_locked, queue=False)
            solving.failure(fn=_end_stream, outputs=stream_locked, queue=False)

        def _on_template_change(template_id: str, show_grid: bool):
            spec = registry.get(template_id)
            return (
                gr.update(value=spec.default_rotation),
                *callbacks.reset_session(
                    runtime, template_id, spec.default_rotation, show_grid
                ),
            )

        # Frame changes reset the session (they cannot fire mid-stream — the
        # stream lock above — so no path draws old placements on a new frame).
        template_dd.change(
            fn=_on_template_change,
            inputs=[template_dd, show_grid_cb],
            outputs=[rotation_dd, *outputs],
        )
        rotation_dd.change(
            fn=partial(callbacks.reset_session, runtime),
            inputs=[template_dd, rotation_dd, show_grid_cb],
            outputs=outputs,
        )
        show_grid_cb.change(
            fn=partial(callbacks.refresh_views, runtime),
            inputs=[session, template_dd, rotation_dd, show_grid_cb],
            outputs=outputs,
        )
        multipiece_cb.change(
            fn=lambda on: (gr.update(visible=on), gr.update(visible=on)),
            inputs=[multipiece_cb],
            outputs=[overview_header, overview_img],
        )
        diag_cb.change(
            fn=lambda on: gr.update(visible=on),
            inputs=[diag_cb],
            outputs=[diag_row],
        )

    return demo
