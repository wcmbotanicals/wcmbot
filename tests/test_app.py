"""Unit tests for the app layer: typed state, pure view builders, runtime.

Solving itself is covered by the pipeline/gate tests — here we pin the
state semantics (cycling, caching), the markdown/view derivations, and the
runtime's template cache + rotation rules. One Blocks-construction smoke
checks the interface wiring without launching a server.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from wcmbot.app import ads, callbacks, views
from wcmbot.app.callbacks import AppRuntime
from wcmbot.app.state import PieceSolve, SolveSession
from wcmbot.config import GridCalibration, build_matcher_config
from wcmbot.geometry import register_grid
from wcmbot.payload import Match, MatchPayload, MultipieceRegion, PreparedTemplate
from wcmbot.templates import load_template_registry
from wcmbot.viz import draw_grid_on_template


def _match(**kw) -> Match:
    base = dict(
        score=1.0,
        rot=90,
        scale=1.0,
        tl=(10, 10),
        br=(30, 30),
        center=(20.0, 20.0),
        row=3,
        col=5,
    )
    base.update(kw)
    return Match(**base)


def _payload(n_matches: int = 3) -> MatchPayload:
    rng = np.random.default_rng(1)
    return MatchPayload(
        template_rgb=np.full((80, 100, 3), 90, np.uint8),
        template_field=rng.normal(size=(80, 100)).astype(np.float32),
        piece_rgb=np.full((20, 20, 3), 200, np.uint8),
        piece_mask=np.ones((20, 20), np.uint8),
        piece_field=rng.normal(size=(20, 20)).astype(np.float32),
        matches=[_match(score=1.0 - 0.1 * i) for i in range(n_matches)],
        tabs_x=1,
        tabs_y=1,
    )


def _session(multipiece: bool = False, n_pieces: int = 1) -> SolveSession:
    session = SolveSession(multipiece=multipiece, done=True)
    for i in range(1, n_pieces + 1):
        session.pieces.append(PieceSolve(index=i, payload=_payload()))
    session.total_expected = n_pieces
    return session


# ------------------------------------------------------------------ state --- #
def test_piece_cycle_wraps_and_pair_cache_is_keyed_by_candidate():
    piece = PieceSolve(index=1, payload=_payload(n_matches=3))
    first = views.ensure_pair(piece)
    assert first is not None and piece.pair_cache[0] == 0
    assert views.ensure_pair(piece) is first  # cached
    piece.cycle(-1)
    assert piece.match_index == 2  # wraps backwards
    assert views.ensure_pair(piece) is not first  # a different candidate
    assert piece.pair_cache[0] == 2
    piece.cycle(1)
    assert piece.match_index == 0


def test_confirmation_never_serves_another_candidates_pixels():
    # A render racing a candidate change can leave the cache holding a
    # different candidate than the one selected; the view must re-render the
    # selected one, and its header must name that same candidate.
    payload = _payload(n_matches=3)
    payload.matches[2] = _match(score=0.5, rot=180, tl=(40, 40), br=(70, 70))
    piece = PieceSolve(index=1, payload=payload, match_index=2)
    stale = views.render_placement_pair(payload, 0)
    piece.pair_cache = (0, stale)
    shown = views.piece_confirmation_view(piece)
    expected = views.render_placement_pair(payload, 2)
    assert np.array_equal(shown[-expected.shape[0] :], expected)
    assert piece.pair_cache[0] == 2
    assert "candidates: 3/3" in views.piece_confirmation_markdown(piece)


def test_failed_piece_has_no_match_and_no_pair():
    piece = PieceSolve(index=1, payload=None, error="boom")
    assert piece.match is None
    piece.cycle(1)  # no-op, no raise
    assert views.ensure_pair(piece) is None


# ------------------------------------------------------------------ views --- #
def test_ads_faithfully_ported():
    ad = ads.random_ad()
    assert ">Ad</span>" in ad
    assert ads.MUSPAN_LOGO_DATA_URI.startswith("data:image/png;base64,")
    joined = "".join(ads.random_ad() for _ in range(50))  # all three gags should appear
    for gag in ("Muspan", "Schnakenberg", "Julia"):
        assert gag in joined


def test_location_markdown_states():
    assert views.location_markdown(None) == views.PROMPT_UPLOAD
    single = views.location_markdown(_session())
    assert "**Row:** 3" in single and "**Col:** 5" in single and "90°" in single
    table = views.location_markdown(_session(multipiece=True, n_pieces=2))
    assert table.count("| 3 | 5 | 90° |") == 2
    # The colour sits on the <strong> (the theme colours <strong> itself).
    r, g, b = views.piece_color(1)
    assert f'<strong style="color: rgb({r}, {g}, {b})">1</strong>' in table
    errored = _session()
    errored.pieces[0] = PieceSolve(index=1, payload=None, error="boom")
    assert "boom" in views.location_markdown(errored)


def test_summary_markdown_streaming_first_yield_has_no_pieces_yet():
    # regression: the overview yield precedes any solved piece — must not index
    session = SolveSession(multipiece=True, total_expected=25)
    assert "0/25" in views.summary_markdown(session)


def test_summary_markdown_progress_and_details():
    session = _session(multipiece=True, n_pieces=2)
    session.done = False
    session.total_expected = 5
    session.elapsed_s = 2.5
    text = views.summary_markdown(session)
    assert "Solving 2/5" in text and "2.5 s" in text
    assert "Match #" not in text  # batch details live under the relevant image
    details = views.piece_confirmation_markdown(session.pieces[0])
    assert "Piece 1 candidates: 1/3" in details
    assert "Match #1 / 3" in details
    session.error = "no pieces"
    assert "no pieces" in views.summary_markdown(session)


def test_piece_confirmation_view_renders_requested_piece_only():
    session = _session(multipiece=True, n_pieces=2)
    session.pieces.append(PieceSolve(index=3, payload=None, error="boom"))
    shown = views.piece_confirmation_view(session.pieces[1])
    assert shown is not None
    assert session.pieces[0].pair_cache is None
    assert session.pieces[1].pair_cache is not None


def test_every_solved_piece_remains_available_for_confirmation():
    session = _session(multipiece=True, n_pieces=55)
    assert [piece.index for piece in session.solved_pieces] == list(range(1, 56))
    views.ensure_pair(session.pieces[0])
    assert session.pieces[0].pair_cache is not None


def test_diagnostics_only_in_single_mode():
    assert all(v is None for v in views.diagnostics_views(None).values())
    assert all(
        v is None for v in views.diagnostics_views(_session(multipiece=True)).values()
    )
    diag = views.diagnostics_views(_session())
    assert all(v is not None for v in diag.values())
    assert set(diag) == {"piece", "piece_mask", "piece_field", "template_field"}


def test_template_view_draws_outlines_then_grid():
    session = _session(multipiece=True, n_pieces=1)
    base = np.zeros((80, 100, 3), np.uint8)
    template = PreparedTemplate(
        rgb=base, grid=register_grid(base.shape[:2], build_matcher_config())
    )
    no_grid = views.template_view(template, False, session)
    assert no_grid.shape == base.shape
    assert no_grid.sum() > 0  # outline drawn
    assert base.sum() == 0  # ...on a copy
    with_grid = views.template_view(template, True, session)
    assert with_grid.shape[0] > base.shape[0]  # margin canvas added


# ---------------------------------------------------------------- runtime --- #
@pytest.fixture(scope="module")
def runtime() -> AppRuntime:
    return AppRuntime(registry=load_template_registry())


def test_browser_displayable_upload_transcodes_heic_only(tmp_path, write_heic):
    image = np.full((60, 80, 3), (40, 120, 200), np.uint8)
    heic = write_heic(tmp_path / "piece.heic", image)
    jpeg = callbacks.browser_displayable_upload(str(heic))
    assert jpeg is not None and jpeg.endswith(".jpg")
    decoded = cv2.imread(jpeg)
    assert decoded.shape == image.shape
    assert np.abs(decoded.astype(int) - image).mean() < 3

    assert callbacks.browser_displayable_upload(jpeg) is None  # already displayable
    assert callbacks.browser_displayable_upload(None) is None
    # An unreadable HEIC fails at the pre-decode validation/transcode boundary.
    broken = tmp_path / "broken.heic"
    broken.write_bytes(heic.read_bytes()[:200])
    with pytest.raises((OSError, ValueError, RuntimeError)):
        callbacks.browser_displayable_upload(str(broken))


def test_upload_limits_are_checked_before_decode(tmp_path, monkeypatch):
    upload = tmp_path / "upload.bin"
    upload.write_bytes(b"header")
    monkeypatch.setattr(callbacks, "MAX_UPLOAD_BYTES", 1)
    with pytest.raises(callbacks.UploadValidationError, match="MB limit"):
        callbacks.validate_upload(str(upload))

    monkeypatch.setattr(callbacks, "MAX_UPLOAD_BYTES", 1024)

    class HugeHeader:
        size = (10_000, 10_000)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(callbacks.Image, "open", lambda _path: HugeHeader())
    with pytest.raises(callbacks.UploadValidationError, match="megapixel limit"):
        callbacks.validate_upload(str(upload))


def test_heif_transcode_keeps_full_resolution(tmp_path, monkeypatch):
    # The JPEG copy replaces the upload for the solve too; multipiece crops
    # are cut from it, so it must not be downscaled to the working resolution.
    upload = tmp_path / "piece.heic"
    upload.write_bytes(b"fake")
    monkeypatch.setattr(callbacks, "validate_upload", lambda _path: None)
    monkeypatch.setattr(callbacks, "is_heif", lambda _path: True)
    monkeypatch.setattr(
        callbacks,
        "load_bgr",
        lambda _path: np.zeros((2500, 3000, 3), dtype=np.uint8),
    )
    jpeg = callbacks.browser_displayable_upload(str(upload))
    decoded = cv2.imread(jpeg)
    assert decoded.shape == (2500, 3000, 3)


def test_runtime_prepared_is_cached(runtime):
    cfg, template = runtime.prepared("grass_puzzle", 0)
    cfg2, template2 = runtime.prepared("grass_puzzle", 0)
    assert template is template2 and cfg is cfg2
    _, rotated = runtime.prepared("grass_puzzle", 180)
    assert rotated is not template


def test_template_view_grid_is_the_prepared_calibrated_lattice(runtime):
    # The overlay must number the cells the matcher reports (row, col) in: the
    # prepared template's calibrated, rotation-mapped lattice — not a uniform
    # rows x cols split of the image (up to ~9 template px off at the edges).
    cfg, template = runtime.prepared("maze_puzzle", 180)
    view = views.template_view(template, True, None)
    assert np.array_equal(view, draw_grid_on_template(template.rgb, template.grid))
    uniform = register_grid(template.shape, replace(cfg, calibration=GridCalibration()))
    assert uniform != template.grid
    assert not np.array_equal(view, draw_grid_on_template(template.rgb, uniform))


def test_render_outputs_blank_shape(runtime):
    out = callbacks.render_outputs(runtime, None, "grass_puzzle", 0, True)
    assert len(out) == callbacks.OUTPUT_FIELDS
    assert out[0] is None  # session
    assert out[1] == views.PROMPT_UPLOAD


def test_solve_without_upload_yields_blank(runtime):
    results = list(callbacks.solve(runtime, None, "grass_puzzle", 0, True, True))
    assert len(results) == 1
    assert results[0][0] is None


def test_solve_survey_example_places_the_photo(runtime):
    spec = runtime.registry.get("santa_farm")
    results = list(
        callbacks.solve(
            runtime, str(spec.example_photos[0]), "santa_farm", 0, True, True
        )
    )
    assert len(results) == 1
    session, location_md, summary_md, template_img = results[0][:4]
    assert session.done and session.error is None
    assert not session.multipiece  # survey maps take one photo per upload
    (piece,) = session.pieces
    assert piece.error is None and piece.payload.kind == "survey"
    assert "Map position:** x " in location_md and "Rotation:**" in location_md
    assert "Footprint:" in summary_md and "Row" not in summary_md
    assert template_img is not None
    assert views.piece_confirmation_view(piece) is not None
    controls_md = views.piece_confirmation_markdown(piece)
    assert (
        controls_md.startswith("**Photo candidates: 1/") and "Piece" not in controls_md
    )


def test_solve_survey_failure_is_contained(runtime, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(callbacks, "find_photo", boom)
    spec = runtime.registry.get("santa_farm")
    (out,) = callbacks.solve(
        runtime, str(spec.example_photos[0]), "santa_farm", 0, False, False
    )
    assert out[0].pieces[0].error == "Could not place this photo."


def test_cycle_candidate_updates_shared_piece_without_replacing_session(runtime):
    session = _session()
    out = callbacks.cycle_candidate(runtime, 1, 1, session, "grass_puzzle", 0, False)
    assert len(out) == callbacks.CANDIDATE_OUTPUT_FIELDS
    assert session.pieces[0].match_index == 1
    assert "Row:** 3" in out[0]
    assert "Match #2 / 3" in out[1]
    assert out[2] is not None and out[3] is not None
    assert "candidates: 2/3" in out[4]


def test_cycle_candidate_leaves_session_views_to_a_running_stream(runtime):
    # The click's session may be a stale snapshot: rendering the table/
    # summary/template from it could land after the stream's final yield
    # (a stuck "Solving"), so mid-stream only the piece's own views change.
    session = _session(multipiece=True, n_pieces=2)
    session.done = False
    out = callbacks.cycle_candidate(runtime, 2, 1, session, "grass_puzzle", 0, True)
    assert out[:3] == (None, None, None)
    assert session.pieces[1].match_index == 1  # the stream's next yield shows it
    assert out[3] is not None and "candidates: 2/3" in out[4]


def test_cycle_candidate_reports_an_expired_session(runtime):
    out = callbacks.cycle_candidate(runtime, 1, 1, None, "grass_puzzle", 0, True)
    assert out == (None, views.PROMPT_EXPIRED, None, None, views.PROMPT_EXPIRED)


def test_global_views_match_render_outputs(runtime):
    session = _session(multipiece=True, n_pieces=2)
    full = callbacks.render_outputs(runtime, session, "grass_puzzle", 0, True)
    views_only = callbacks.global_views(runtime, session, "grass_puzzle", 0, True)
    assert full[1:3] == views_only[:2]
    assert np.array_equal(full[3], views_only[2])


def test_public_batch_limit_stops_before_solving(runtime, tmp_path, monkeypatch):
    upload = tmp_path / "valid.png"
    assert cv2.imwrite(str(upload), np.full((20, 20, 3), 255, np.uint8))
    contour = np.array([[[1, 1]], [[2, 1]], [[2, 2]]], np.int32)
    region = MultipieceRegion(bbox=(1, 1, 2, 2), contour=contour, area=4.0)
    monkeypatch.setattr(
        callbacks,
        "find_multipiece_regions",
        lambda *_args, **_kwargs: [region] * (callbacks.MAX_MULTIPIECE_REGIONS + 1),
    )
    (out,) = list(callbacks.solve(runtime, str(upload), "grass_puzzle", 0, True, True))
    session = out[0]
    assert session.done and not session.pieces
    assert "public batch limit" in session.error


def test_callback_errors_do_not_expose_internal_details(runtime, tmp_path, monkeypatch):
    upload = tmp_path / "valid.png"
    assert cv2.imwrite(str(upload), np.full((20, 20, 3), 255, np.uint8))
    runtime.prepared("grass_puzzle", 0)
    monkeypatch.setattr(
        callbacks, "load_bgr", lambda _path: (_ for _ in ()).throw(OSError("/secret/x"))
    )
    (out,) = list(callbacks.solve(runtime, str(upload), "grass_puzzle", 0, False, True))
    assert "/secret/x" not in out[0].error


def test_failed_stream_is_finalized_with_public_retry_guidance(runtime):
    partial = _session(multipiece=True, n_pieces=2)
    partial.done = False
    out = callbacks.fail_solve(runtime, partial, True, "grass_puzzle", 0, True)
    failed = out[0]
    assert failed is not partial
    assert failed.done
    assert "split the photo" in failed.error


def test_build_interface_constructs():
    import gradio as gr

    from wcmbot.app import interface
    from wcmbot.app.interface import build_interface

    registry = load_template_registry()
    demo = build_interface(AppRuntime(registry=registry))
    assert isinstance(demo, gr.Blocks)
    assert demo.api_open is False
    assert demo.delete_cache == (300, interface.CACHE_MAX_AGE_SECONDS)
    assert all(fn.api_visibility != "public" for fn in demo.fns.values())
    states = [block for block in demo.blocks.values() if isinstance(block, gr.State)]
    assert len(states) == 1 and states[0].time_to_live == 900
    upload = next(
        block
        for block in demo.blocks.values()
        if isinstance(block, gr.Image) and block.elem_id == "piece-input"
    )
    assert upload.image_mode is None
    solve_fns = [fn for fn in demo.fns.values() if fn.time_limit == 180]
    # Upload and button, plus one example-click solve per survey template.
    survey_examples = sum(
        1 for spec in registry.templates.values() if spec.example_photos
    )
    assert survey_examples >= 1
    assert len(solve_fns) == 2 + survey_examples
    assert all(
        fn.concurrency_id == "public-solve" and fn.concurrency_limit == 1
        for fn in solve_fns
    )
    # max_size counts every waiting event (ads, renders, clicks), not only
    # solves — 3 starved page loads behind queued solves.
    assert demo._queue.max_size == interface.QUEUE_MAX_SIZE >= 16
    # A queued upload must outlive its worst-case wait in the cache.
    assert interface.QUEUE_MAX_SIZE * 180 < demo.delete_cache[1]


def test_launch_kwargs_bound_public_resources():
    from wcmbot.app.main import build_arg_parser, launch_kwargs

    kwargs = launch_kwargs(build_arg_parser().parse_args([]))
    assert kwargs["max_file_size"] == callbacks.MAX_UPLOAD_BYTES
    assert kwargs["max_threads"] == 4
    # LRU eviction drops a session's gr.render handlers (candidate buttons
    # failed after 17 page loads at the old cap of 16).
    assert kwargs["state_session_capacity"] >= 1000
    assert kwargs["show_error"] is False
