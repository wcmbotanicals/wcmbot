"""Browser smoke (Wave 4): the real app, served by Gradio, driven by Chromium.

Boots exactly what ``python -m wcmbot.app.main`` boots (``build_app`` +
``launch_kwargs``, minus the blocking launch) and exercises the wiring the unit
tests cannot reach: upload-triggered solves, the streamed multipiece yields,
the ``gr.render`` candidate controls, the settings events, and the stream
lock. The lock is the Wave-4 stale-frame fix, which this smoke motivated: the
Wave-3 ``cancels=`` wiring let a cancelled stream's in-flight yield land ~0.5 s
after a frame reset (Gradio cancellation is cooperative), which no unit test
could see.

Matching *correctness* belongs to the gate (``test_functional.py``); the one
placement asserted here is a gate single's frozen ground truth, read from
``eval/data`` rather than re-typed. Needs Chromium (``playwright install
chromium``); deselect with ``-m "not browser"``.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import pytest
from playwright.sync_api import Page, expect

from eval.harness import load_multipiece_expected, load_singles
from wcmbot.app import views
from wcmbot.app.main import build_app, build_arg_parser, launch_kwargs

pytestmark = pytest.mark.browser

PIECES = Path(__file__).resolve().parents[1] / "media" / "pieces"
# Generous: CI runners solve a 28-piece grid far slower than a dev laptop.
SOLVE_TIMEOUT_MS = 120_000
# An unlock is a queue-free round trip; seconds means it never came.
UNLOCK_TIMEOUT_MS = 10_000


@pytest.fixture(scope="module")
def app_url():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GRADIO_ANALYTICS_ENABLED", "False")
        args = build_arg_parser().parse_args([])
        demo = build_app(args)
        _, url, _ = demo.launch(
            prevent_thread_lock=True, quiet=True, **launch_kwargs(args)
        )
        try:
            yield url
        finally:
            demo.close()


def _open(page: Page, url: str) -> None:
    page.goto(url)
    expect(page.locator("#location")).to_have_text(views.PROMPT_UPLOAD)


def _open_settings(page: Page) -> None:
    # Scoped to the app's accordion: Gradio's footer has its own "Settings"
    # button (a theme/language dialog), which an unscoped match hit on CI.
    page.locator("#settings").get_by_role(
        "button", name=re.compile("^Settings")
    ).click()
    expect(page.get_by_label("Template", exact=True)).to_be_visible()


def _choose(page: Page, label: str, option: str) -> None:
    page.get_by_label(label, exact=True).click()
    page.get_by_role("option", name=option, exact=True).click()


def _upload(page: Page, path: Path) -> None:
    page.locator("#piece-input input[type=file]").set_input_files(str(path))


def test_page_loads_with_template_and_ad(page: Page, app_url: str):
    _open(page, app_url)
    expect(page).to_have_title(re.compile("WCMBot"))
    expect(page.locator("#template-view img")).to_be_visible()
    expect(page.get_by_text(re.compile(r"^Ad\b"))).to_be_visible()


def test_single_piece_solve_cycle_and_diagnostics(page: Page, app_url: str):
    case = next(c for c in load_singles() if c.piece == "grass_piece_1.jpg")
    truth = re.compile(
        rf"Row:\s*{case.row}\s+Col:\s*{case.col}\s+Rotation:\s*{case.rot}°"
    )
    _open(page, app_url)  # default template is the case's (grass_puzzle, 0°)
    _open_settings(page)
    page.get_by_label("Multipiece mode (batch)").uncheck()

    _upload(page, PIECES / case.template_id / case.piece)
    location = page.locator("#location")
    expect(location).to_have_text(truth, timeout=SOLVE_TIMEOUT_MS)
    expect(page.locator("#summary")).to_contain_text("Solved in")
    expect(page.locator("#pair-view img")).to_be_visible()

    # gr.render candidate controls: cycle forward and back.
    candidates = page.locator("#candidates")
    first = re.compile(r"Piece 1 — candidate 1/\d+")
    expect(candidates).to_contain_text(first)
    candidates.get_by_role("button", name="Next ▶").click()
    expect(candidates).to_contain_text(re.compile(r"Piece 1 — candidate 2/\d+"))
    expect(location).not_to_have_text(truth)
    candidates.get_by_role("button", name="◀ Prev").click()
    expect(candidates).to_contain_text(first)
    expect(location).to_have_text(truth)

    page.get_by_label("Show diagnostic panels").check()
    expect(page.locator("#diagnostics img")).to_have_count(4)


def test_heic_upload_previews_and_solves(
    page: Page, app_url: str, tmp_path: Path, write_heic
):
    # Chrome cannot render HEIC: the upload is swapped for a JPEG copy before
    # the solve, so the preview shows and the gate truth still comes back.
    case = next(c for c in load_singles() if c.piece == "grass_piece_5.jpg")
    photo = cv2.imread(str(PIECES / case.template_id / case.piece))
    heic = write_heic(tmp_path / "grass_piece_5.heic", photo)
    _open(page, app_url)
    _open_settings(page)
    page.get_by_label("Multipiece mode (batch)").uncheck()

    _upload(page, heic)
    expect(page.locator("#location")).to_have_text(
        re.compile(rf"Row:\s*{case.row}\s+Col:\s*{case.col}\s+Rotation:\s*{case.rot}°"),
        timeout=SOLVE_TIMEOUT_MS,
    )
    preview = page.locator("#piece-input img")
    expect(preview).to_have_attribute("src", re.compile(r"\.jpg$"))
    page.wait_for_function(
        "e => e.complete && e.naturalWidth > 0", arg=preview.element_handle()
    )


def test_multipiece_streams_every_piece(page: Page, app_url: str):
    name = "many_pieces.jpg"
    grid = load_multipiece_expected()["grids"][name]
    count = grid["expected_count"]
    _open(page, app_url)

    _upload(page, PIECES / "grass_puzzle" / name)
    summary = page.locator("#summary")
    # A partial yield is observable before the final one — the stream streams.
    expect(summary).to_contain_text(
        re.compile(rf"Solving \d+/{count} pieces"), timeout=SOLVE_TIMEOUT_MS
    )
    expect(summary).to_contain_text(
        f"Solved {count}/{count} pieces", timeout=SOLVE_TIMEOUT_MS
    )
    expect(page.locator("#location tbody tr")).to_have_count(count)
    expect(page.locator("#overview img")).to_be_visible()


def test_stream_locks_session_controls_until_done(page: Page, app_url: str):
    # Nothing that re-frames, re-renders or re-solves the session may
    # interleave with a stream (see interface.py's stream-lock note).
    name = "difficult_multipiece.jpg"
    count = load_multipiece_expected()["grids"][name]["expected_count"]
    _open(page, app_url)
    _open_settings(page)
    locked = [
        page.get_by_label("Template", exact=True),
        page.get_by_label("Template rotation (degrees)", exact=True),
        page.get_by_label("Show grid on template"),
        page.get_by_role("button", name="🔍 Find piece location"),
    ]

    _upload(page, PIECES / "grass_puzzle" / name)
    summary = page.locator("#summary")
    expect(summary).to_contain_text(
        re.compile(rf"Solving [1-9]\d*/{count} pieces"), timeout=SOLVE_TIMEOUT_MS
    )
    for control in locked:
        expect(control).to_be_disabled()
    expect(page.locator("#piece-input input[type=file]")).to_have_count(0)
    candidate_buttons = page.locator("#candidates button")
    expect(candidate_buttons).not_to_have_count(0)
    expect(page.locator("#candidates button:enabled")).to_have_count(0)

    expect(summary).to_contain_text(
        f"Solved {count}/{count} pieces", timeout=SOLVE_TIMEOUT_MS
    )
    for control in locked:
        expect(control).to_be_enabled()
    expect(page.locator("#candidates button:disabled")).to_have_count(0)

    # Unlocked, a frame change resets the session cleanly.
    _choose(page, "Template rotation (degrees)", "180")
    expect(page.locator("#location")).to_have_text(views.PROMPT_UPLOAD)
    expect(summary).to_have_text(views.PROMPT_DETAILS)


def test_undecodable_upload_releases_the_stream_lock(
    page: Page, app_url: str, tmp_path: Path
):
    # Gradio's image preprocessing fails in the first step that takes the
    # upload as input (the HEIC transcode, before the solve); `.then` steps do
    # not fire after a failed step, so the unlock must also hang off
    # `.failure` or every control stays disabled until a page reload — and
    # that failure must say so, since the failed step's output (the upload
    # box) shows nothing.
    bogus = tmp_path / "bogus.jpg"
    bogus.write_text("not an image")
    _open(page, app_url)
    _open_settings(page)
    _upload(page, bogus)
    # Settle point: the message lands with the unlock (the lock applies
    # before either, so "enabled" can't be read too early).
    expect(page.locator("#summary")).to_contain_text(
        "Could not read the upload", timeout=UNLOCK_TIMEOUT_MS
    )
    for control in (
        page.get_by_role("button", name="🔍 Find piece location"),
        page.get_by_label("Template", exact=True),
        page.get_by_label("Template rotation (degrees)", exact=True),
    ):
        expect(control).to_be_enabled(timeout=UNLOCK_TIMEOUT_MS)
    expect(page.locator("#piece-input input[type=file]")).to_have_count(1)


def test_new_solve_clears_the_previous_sessions_candidate_buttons(
    page: Page, app_url: str
):
    # The previous session's candidate buttons must be gone before the new
    # stream's first yield paints — left live, a click repaints (or writes
    # back) the OLD session under the new photo. Ordering, not a fixed wait:
    # an observer timestamps both events.
    case = next(c for c in load_singles() if c.piece == "grass_piece_1.jpg")
    _open(page, app_url)
    _open_settings(page)
    page.get_by_label("Multipiece mode (batch)").uncheck()
    _upload(page, PIECES / case.template_id / case.piece)
    expect(page.locator("#candidates button:enabled")).not_to_have_count(
        0, timeout=SOLVE_TIMEOUT_MS
    )

    page.get_by_label("Multipiece mode (batch)").check()
    page.evaluate(
        """() => {
        window.__t = {};
        const stamp = () => {
          const now = performance.now();
          const live = document.querySelectorAll("#candidates button:enabled");
          if (live.length === 0 && window.__t.cleared === undefined)
            window.__t.cleared = now;
          const summary = document.querySelector("#summary").innerText;
          if (/Solving \\d+\\//.test(summary) && window.__t.streaming === undefined)
            window.__t.streaming = now;
        };
        new MutationObserver(stamp).observe(document.body, {
          subtree: true, childList: true, characterData: true, attributes: true,
        });
      }"""
    )
    _upload(page, PIECES / "grass_puzzle" / "difficult_multipiece.jpg")
    page.wait_for_function(
        "() => window.__t.streaming !== undefined", timeout=SOLVE_TIMEOUT_MS
    )
    t = page.evaluate("() => window.__t")
    assert "cleared" in t and t["cleared"] <= t["streaming"], t
