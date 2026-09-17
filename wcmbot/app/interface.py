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
# Batch results table height (px). Fixed in batch mode: the table sits above
# the confirmations (on phones too, once the columns stack), so a table
# growing a row per solved piece pushed every confirmation — and its Prev/Next
# buttons — ~1000 px down the page during a 28-piece stream while the user was
# reviewing it (measured). A fixed box scrolls instead.
LOCATION_TABLE_HEIGHT_PX = 320
# Idle expiry of a solve's server-side results, measured from the last State
# write (streams write every yield; candidate clicks re-write via a follow-up).
SESSION_TTL_SECONDS = 15 * 60
# Server-side sessions kept, least-recently-used first out. Every page load
# creates one, and eviction drops the session's gr.render event handlers too:
# at the old cap of 16, the 17th visitor's page load made an earlier visitor's
# candidate buttons fail outright (reproduced). An idle session measured
# ~110 KB, so this bounds idle sessions at ~220 MB; solve results themselves
# are freed by SESSION_TTL_SECONDS, not by eviction.
STATE_SESSION_CAPACITY = 2000
SOLVE_CONCURRENCY_ID = "public-solve"
SOLVE_TIME_LIMIT_SECONDS = 180
# Gradio's max_size counts EVERY waiting event across all lanes — page-load
# ads, lock steps, confirmation re-renders, candidate clicks — not just solves;
# at 3, users queued behind one long batch made new visitors' page loads and
# the running user's own updates fail with "Queue is full". Size = waiting
# solves + headroom for those light events.
QUEUE_MAX_SIZE = 16
CACHE_DELETE_INTERVAL_SECONDS = 5 * 60
# A queued upload must outlive its worst-case wait, or the cache sweep deletes
# the photo before its solve reads it.
CACHE_MAX_AGE_SECONDS = 60 * 60

assert QUEUE_MAX_SIZE * SOLVE_TIME_LIMIT_SECONDS < CACHE_MAX_AGE_SECONDS

# Client-side drop handling, installed once per page:
#
# 1. Replacement drop. Gradio 6.27 clears a populated Image and awaits a render
#    tick before it reads the drop's files; Chromium has invalidated the native
#    DataTransfer by then, so the first drop only cleared the old image (the
#    browser test fails without this shim). Save the File objects
#    synchronously, re-dispatch the drop WITHOUT files through Gradio's own
#    handler — it clears the preview, selects the upload source (a pasted
#    image leaves the clipboard source active, which has no file input) and
#    resets its drag highlight (swallowing the drop left the border stuck),
#    then finds nothing to read — and feed the saved files to Gradio's hidden
#    uploader. Gradio recreates that input when the preview clears, so it is
#    looked up only after the re-render. If a future Gradio renames these
#    selectors the shim goes inert and the browser test fails.
# 2. File-drop guard. A file dropped where no upload zone accepts it (anywhere
#    off the upload box, or on the upload while a stream holds it locked) made
#    the browser open the file, navigating away from the results. Upload zones
#    cancel their own dragover and stop its propagation, so only unhandled
#    file drags reach these document listeners.
DROP_HANDLING_JS = r"""() => {
  if (window.__wcmbotDropHandlingInstalled) return;
  window.__wcmbotDropHandlingInstalled = true;
  const carriesFiles = event =>
    Array.from(event.dataTransfer?.types ?? []).includes("Files");

  document.addEventListener("drop", event => {
    if (!(event.target instanceof Element)) return;
    const root = event.target.closest("#piece-input");
    const files = event.dataTransfer?.files;
    // A file-less drop is not a replacement (and includes our re-dispatch).
    if (!root || !files?.length) return;
    if (!root.querySelector('button[aria-label="Remove Image"]')) return;

    const saved = new DataTransfer();
    for (const file of files) saved.items.add(file);
    event.preventDefault();
    event.stopImmediatePropagation();
    event.target.dispatchEvent(
      new DragEvent("drop", {bubbles: true, cancelable: true})
    );
    setTimeout(() => {
      const input = root.querySelector('input[type="file"]');
      if (!input) return;
      input.files = saved.files;
      input.dispatchEvent(new Event("change", {bubbles: true}));
    }, 0);
  }, true);

  document.addEventListener("dragover", event => {
    if (event.defaultPrevented || !carriesFiles(event)) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "none";
  });
  document.addEventListener("drop", event => {
    if (!event.defaultPrevented && carriesFiles(event)) event.preventDefault();
  });
}"""


def build_interface(runtime: AppRuntime) -> gr.Blocks:
    """Assemble the app around a runtime (registry + config overrides)."""
    registry = runtime.registry
    initial_id = registry.default_template_id
    initial_rotation = registry.get(initial_id).default_rotation
    _, initial_template = runtime.prepared(initial_id, initial_rotation)
    initial_view = views.template_view(initial_template, SHOW_GRID_DEFAULT, None)

    # Gradio 6: the theme is a launch() parameter — main.py passes it there.
    with gr.Blocks(
        title=f"🧩 WCMBot v{__version__}",
        delete_cache=(CACHE_DELETE_INTERVAL_SECONDS, CACHE_MAX_AGE_SECONDS),
    ) as demo:
        gr.Markdown(views.header_markdown(__version__))

        # Random advertisement banner per session (key feature).
        ad_banner = gr.HTML()
        demo.load(fn=ads.random_ad, outputs=[ad_banner], api_visibility="private")
        demo.load(fn=None, js=DROP_HANDLING_JS, api_visibility="private")

        session = gr.State(None, time_to_live=SESSION_TTL_SECONDS)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Upload puzzle piece(s)")
                piece_input = gr.Image(
                    label="Puzzle piece photo",
                    type="filepath",
                    image_mode=None,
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
                location_md = gr.Markdown(
                    views.PROMPT_UPLOAD,
                    height=LOCATION_TABLE_HEIGHT_PX if MULTIPIECE_DEFAULT else None,
                    elem_id="location",
                )
                summary_md = gr.Markdown(views.PROMPT_DETAILS, elem_id="summary")
                gr.Markdown("### Template")
                template_img = gr.Image(
                    value=initial_view,
                    type="numpy",
                    interactive=False,
                    show_label=False,  # the default "Image" chip covers labels
                    elem_id="template-view",
                )

        def _cycle_candidate(piece_index: int, step: int, *inputs) -> list:
            values = callbacks.cycle_candidate(runtime, piece_index, step, *inputs)
            return [gr.update() if value is None else value for value in values]

        def _touch_session(current: SolveSession | None):
            # Re-write the CURRENT session (read by this step, not the click's
            # possibly older snapshot): refreshes its idle expiry; the same
            # object hashes equal, so the confirmations do not re-render.
            return gr.update() if current is None else current

        with gr.Column(elem_id="pair-view"):
            gr.Markdown("### Placement confirmations (piece vs matched region)")

            @gr.render(
                inputs=[session],
                concurrency_limit=1,
                concurrency_id="confirmation-render",
                trigger_mode="always_last",
                show_progress="hidden",
            )
            def placement_confirmations(sess: SolveSession | None):
                if sess is None or not sess.solved_pieces:
                    gr.Markdown(
                        "Placement confirmations appear after a solve.",
                        key="confirmation-empty",
                        preserved_by_key=[],
                    )
                    return

                for piece in sess.solved_pieces:
                    total = len(piece.payload.matches)
                    piece_key = ("confirmation-piece", piece.index)
                    with gr.Group(
                        elem_id=f"confirmation-piece-{piece.index}", key=piece_key
                    ):
                        piece_image = gr.Image(
                            value=views.piece_confirmation_view(piece),
                            type="numpy",
                            interactive=False,
                            show_label=False,
                            key=(*piece_key, "image"),
                            preserved_by_key=[],
                        )
                        piece_details = gr.Markdown(
                            views.piece_confirmation_markdown(piece),
                            key=(*piece_key, "details"),
                            preserved_by_key=[],
                        )
                        if total <= 1:
                            continue
                        with gr.Row(key=(*piece_key, "controls")):
                            for label, step in (("◀ Prev", -1), ("Next ▶", 1)):
                                # Default size: "sm" rendered 26 px tall, a
                                # poor touch target on phones.
                                candidate_button = gr.Button(
                                    label,
                                    key=(*piece_key, "button", step),
                                )
                                candidate_outputs = [
                                    location_md,
                                    summary_md,
                                    template_img,
                                    piece_image,
                                    piece_details,
                                ]
                                assert (
                                    len(candidate_outputs)
                                    == callbacks.CANDIDATE_OUTPUT_FIELDS
                                )
                                candidate_button.click(
                                    fn=partial(_cycle_candidate, piece.index, step),
                                    inputs=[
                                        session,
                                        template_dd,
                                        rotation_dd,
                                        show_grid_cb,
                                    ],
                                    outputs=candidate_outputs,
                                    api_visibility="private",
                                    key=(*piece_key, "click", step),
                                ).then(
                                    fn=_touch_session,
                                    inputs=session,
                                    outputs=session,
                                    queue=False,
                                    api_visibility="private",
                                    key=(*piece_key, "touch", step),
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
        # under the new dropdown value). So nothing that re-frames or re-solves
        # a session may interleave with a stream. Candidate changes for pieces
        # already solved remain live; they mutate those shared PieceSolve
        # records, which subsequent stream yields retain:
        # - the lock step disables those controls AND clears the session, so
        #   the previous solve's candidate buttons are re-rendered away rather
        #   than staying live under the new photo. It is QUEUED on purpose: a
        #   State written by a queue-free event does not fire gr.render, so the
        #   stale buttons survived until the stream's first yield (browser-test
        #   measured);
        # - a HEIC upload is swapped for a JPEG copy before the solve (browsers
        #   other than Safari cannot preview HEIC); a no-op for anything else;
        # - the unlock step also redraws the session-wide views from the final
        #   session: candidate clicks leave those to the stream while it runs;
        # - the unlock hangs off `.failure` as well as `.then` — Gradio 6 skips
        #   `.then` after a failed step, which otherwise left every control
        #   disabled until a page reload. An upload Gradio's image
        #   preprocessing cannot decode fails the transcode step (the first to
        #   take it as input), whose only output shows no error, so that
        #   step's `.failure` also reports it on the session.
        stream_locked = [piece_input, solve_btn, template_dd, rotation_dd, show_grid_cb]

        def _begin_stream() -> list:
            return [
                *(gr.update(interactive=False) for _ in stream_locked),
                None,
            ]

        def _end_stream() -> list:
            return [gr.update(interactive=True) for _ in stream_locked]

        def _finish_stream(current_session, *frame) -> list:
            return [
                *_end_stream(),
                *callbacks.global_views(runtime, current_session, *frame),
            ]

        def _displayable_upload(piece_path: str | None):
            jpeg = callbacks.browser_displayable_upload(piece_path)
            return gr.update() if jpeg is None else jpeg

        def _reject_upload(*frame) -> list:
            return [*_end_stream(), *callbacks.reject_upload(runtime, *frame)]

        def _fail_solve(current_session, *frame) -> list:
            failed = callbacks.fail_solve(runtime, current_session, *frame)
            return [*_end_stream(), *failed]

        solve_fn = partial(callbacks.solve, runtime)
        for trigger in (piece_input.upload, solve_btn.click):
            transcoding = trigger(
                fn=_begin_stream,
                outputs=[*stream_locked, session],
                api_visibility="private",
                concurrency_id=SOLVE_CONCURRENCY_ID,
                concurrency_limit=1,
            ).then(
                fn=_displayable_upload,
                inputs=piece_input,
                outputs=piece_input,
                api_visibility="private",
                concurrency_id=SOLVE_CONCURRENCY_ID,
                concurrency_limit=1,
            )
            transcoding.failure(
                fn=_reject_upload,
                inputs=[multipiece_cb, template_dd, rotation_dd, show_grid_cb],
                outputs=[*stream_locked, *outputs],
                queue=False,
                api_visibility="private",
            )
            solving = transcoding.then(
                fn=solve_fn,
                inputs=solve_inputs,
                outputs=outputs,
                api_visibility="private",
                concurrency_id=SOLVE_CONCURRENCY_ID,
                concurrency_limit=1,
                time_limit=SOLVE_TIME_LIMIT_SECONDS,
            )
            solving.then(
                fn=_finish_stream,
                inputs=[session, template_dd, rotation_dd, show_grid_cb],
                outputs=[*stream_locked, location_md, summary_md, template_img],
                queue=False,
                api_visibility="private",
            )
            solving.failure(
                fn=_fail_solve,
                inputs=[
                    session,
                    multipiece_cb,
                    template_dd,
                    rotation_dd,
                    show_grid_cb,
                ],
                outputs=[*stream_locked, *outputs],
                queue=False,
                api_visibility="private",
            )

        def _on_template_change(template_id: str, show_grid: bool):
            spec = registry.get(template_id)
            return (
                gr.update(value=spec.default_rotation),
                *callbacks.reset_session(
                    runtime, template_id, spec.default_rotation, show_grid
                ),
            )

        def _on_rotation_change(template_id: str, rotation: int, show_grid: bool):
            return callbacks.reset_session(runtime, template_id, rotation, show_grid)

        # Frame changes reset the session (they cannot fire mid-stream — the
        # stream lock above — so no path draws old placements on a new frame).
        template_dd.change(
            fn=_on_template_change,
            inputs=[template_dd, show_grid_cb],
            outputs=[rotation_dd, *outputs],
            api_visibility="private",
        )
        rotation_dd.change(
            fn=_on_rotation_change,
            inputs=[template_dd, rotation_dd, show_grid_cb],
            outputs=outputs,
            api_visibility="private",
        )
        show_grid_cb.change(
            fn=partial(callbacks.refresh_views, runtime),
            inputs=[session, template_dd, rotation_dd, show_grid_cb],
            outputs=outputs,
            api_visibility="private",
        )
        multipiece_cb.change(
            fn=lambda on: (
                gr.update(visible=on),
                gr.update(visible=on),
                gr.update(height=LOCATION_TABLE_HEIGHT_PX if on else None),
            ),
            inputs=[multipiece_cb],
            outputs=[overview_header, overview_img, location_md],
            api_visibility="private",
        )
        diag_cb.change(
            fn=lambda on: gr.update(visible=on),
            inputs=[diag_cb],
            outputs=[diag_row],
            api_visibility="private",
        )

    return demo.queue(
        api_open=False,
        max_size=QUEUE_MAX_SIZE,
        default_concurrency_limit=1,
    )
