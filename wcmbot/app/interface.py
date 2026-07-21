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
from . import ads, callbacks, views
from .callbacks import AppRuntime
from .state import SolveSession

MULTIPIECE_DEFAULT = True
SHOW_GRID_DEFAULT = True


def build_interface(runtime: AppRuntime) -> gr.Blocks:
    """Assemble the app around a runtime (registry + config overrides)."""
    registry = runtime.registry
    initial_id = registry.default_template_id
    initial_spec = registry.get(initial_id)
    initial_rotation = initial_spec.default_rotation
    _, _, initial_template = runtime.prepared(initial_id, initial_rotation)
    initial_view = views.template_view(
        initial_template.rgb, initial_spec, initial_rotation, SHOW_GRID_DEFAULT, None
    )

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
                )
                with gr.Accordion("Settings", open=False):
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
                        choices=list(callbacks.ROTATION_CHOICES),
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
                location_md = gr.Markdown(views.PROMPT_UPLOAD)
                summary_md = gr.Markdown(views.PROMPT_DETAILS)
                gr.Markdown("### Template")
                template_img = gr.Image(
                    value=initial_view, type="numpy", interactive=False
                )

        with gr.Row():
            with gr.Column(scale=3):
                gr.Markdown("### Placement confirmation (piece vs matched region)")
                pair_img = gr.Image(type="numpy", interactive=False)
            with gr.Column(scale=1):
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
                                    gr.Button(label, size="sm").click(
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

        diag_row = gr.Row(visible=False)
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
        solve_fn = partial(callbacks.solve, runtime)
        solve_events = [
            piece_input.upload(fn=solve_fn, inputs=solve_inputs, outputs=outputs),
            solve_btn.click(fn=solve_fn, inputs=solve_inputs, outputs=outputs),
        ]

        def _on_template_change(template_id: str, show_grid: bool):
            spec = registry.get(template_id)
            return (
                gr.update(value=spec.default_rotation),
                *callbacks.reset_session(
                    runtime, template_id, spec.default_rotation, show_grid
                ),
            )

        # Frame changes cancel any in-flight solve stream: a stream solved in
        # the old frame must not keep painting over the reset (render_outputs
        # additionally pins a session's views to its own solved-in frame).
        template_dd.change(
            fn=_on_template_change,
            inputs=[template_dd, show_grid_cb],
            outputs=[rotation_dd, *outputs],
            cancels=solve_events,
        )
        rotation_dd.change(
            fn=partial(callbacks.reset_session, runtime),
            inputs=[template_dd, rotation_dd, show_grid_cb],
            outputs=outputs,
            cancels=solve_events,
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
