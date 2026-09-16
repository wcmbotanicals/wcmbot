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
from wcmbot.payload import Match, MatchPayload, PreparedTemplate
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
def test_piece_cycle_wraps_and_clears_pair_cache():
    piece = PieceSolve(index=1, payload=_payload(n_matches=3))
    assert views.ensure_pair(piece) is not None
    assert piece.pair_rgb is not None
    piece.cycle(-1)
    assert piece.match_index == 2  # wraps backwards
    assert piece.pair_rgb is None  # cache invalidated
    piece.cycle(1)
    assert piece.match_index == 0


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
    assert "Match #1 / 3" in text  # last piece's candidate summary
    session.error = "no pieces"
    assert "no pieces" in views.summary_markdown(session)


def test_pairs_view_stacks_solved_pieces_only():
    session = _session(multipiece=True, n_pieces=2)
    session.pieces.append(PieceSolve(index=3, payload=None, error="boom"))
    stacked = views.pairs_view(session)
    assert stacked is not None
    assert views.pairs_view(None) is None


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
    # An unreadable HEIC is left for the solve to report on its own boundary.
    broken = tmp_path / "broken.heic"
    broken.write_bytes(heic.read_bytes()[:200])
    assert callbacks.browser_displayable_upload(str(broken)) is None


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
    cfg, template = runtime.prepared("sample_puzzle", 180)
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


def test_cycle_candidate_returns_fresh_session(runtime):
    session = _session()
    out = callbacks.cycle_candidate(runtime, 1, 1, session, "grass_puzzle", 0, False)
    new_session = out[0]
    assert new_session is not session  # identity change drives gr.render
    assert new_session.pieces[0].match_index == 1


def test_build_interface_constructs():
    import gradio as gr

    from wcmbot.app.interface import build_interface

    demo = build_interface(AppRuntime(registry=load_template_registry()))
    assert isinstance(demo, gr.Blocks)
