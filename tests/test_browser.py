"""Browser smoke: the real app, served by Gradio, driven by Chromium.

Boots exactly what ``python -m wcmbot.app.main`` boots (``build_app`` +
``launch_kwargs``, minus the blocking launch) and exercises the wiring the unit
tests cannot reach: upload-triggered solves, the streamed multipiece yields,
the ``gr.render`` candidate controls, the settings events, and the stream
lock. The lock is the stale-frame fix this smoke motivated: ``cancels=``
wiring let a cancelled stream's in-flight yield land ~0.5 s
after a frame reset (Gradio cancellation is cooperative), which no unit test
could see.

Matching *correctness* belongs to the gate (``test_functional.py``); the one
placement asserted here is a gate single's frozen ground truth, read from
``eval/data`` rather than re-typed. Needs Chromium (``playwright install
chromium``); deselect with ``-m "not browser"``.
"""

from __future__ import annotations

import base64
import csv
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest
from playwright.sync_api import Browser, Page, expect

from eval.harness import load_multipiece_expected, load_singles
from wcmbot.app import views
from wcmbot.app.main import build_app, build_arg_parser, launch_kwargs
from wcmbot.viz import PIECE_COLORS

pytestmark = pytest.mark.browser

PIECES = Path(__file__).resolve().parents[1] / "media" / "pieces"
# Generous: CI runners solve a 28-piece grid far slower than a dev laptop.
SOLVE_TIMEOUT_MS = 120_000
# An unlock is a queue-free round trip; seconds means it never came.
UNLOCK_TIMEOUT_MS = 10_000


def _serve(argv: list[str]):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GRADIO_ANALYTICS_ENABLED", "False")
        args = build_arg_parser().parse_args(argv)
        demo = build_app(args)
        _, url, _ = demo.launch(
            prevent_thread_lock=True, quiet=True, **launch_kwargs(args)
        )
        try:
            yield url
        finally:
            demo.close()


@pytest.fixture(scope="module")
def app_url():
    """The puzzle templates only, opening on the grass puzzle (the jigsaw tests)."""
    yield from _serve(["--templates", "grass_puzzle", "maze_puzzle"])


@pytest.fixture(scope="module")
def full_app_url():
    """Every template, as the Space serves them (opening on the farm survey)."""
    yield from _serve([])


@pytest.fixture(scope="module")
def survey_app_url():
    """The survey-only app a talk or field team would run (no puzzle templates)."""
    yield from _serve(["--templates", "santa_farm"])


def _open(page: Page, url: str) -> None:
    page.goto(url)
    expect(page.locator("#location")).to_have_text(views.PROMPT_UPLOAD)
    expect(page.locator("#pair-view")).to_contain_text(
        "Placement confirmations appear after a solve."
    )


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


def _truth(case) -> re.Pattern[str]:
    return re.compile(
        rf"Row:\s*{case.row}\s+Col:\s*{case.col}\s+Rotation:\s*{case.rot}°"
    )


def _drop_upload(page: Page, path: Path) -> None:
    """Drop a file on Gradio's upload, including over an existing preview.
    ``path`` must be absolute: the browser process resolves drag files."""
    path = path.resolve()
    target = page.locator('#piece-input [data-testid="image"]')
    target.scroll_into_view_if_needed()
    box = target.bounding_box()
    assert box is not None
    point = {"x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] / 2}
    drag_data = {"items": [], "files": [str(path)], "dragOperationsMask": 1}
    session = page.context.new_cdp_session(page)
    try:
        page.mouse.move(point["x"], point["y"])
        for event in ("dragEnter", "dragOver", "drop"):
            session.send(
                "Input.dispatchDragEvent",
                {"type": event, **point, "data": drag_data},
            )
        # Keep the native drag alive through the app's async upload and prove
        # the preview is committed before returning.
        expect(page.locator("#piece-input img")).to_have_attribute(
            "src", re.compile(re.escape(path.name)), timeout=10_000
        )
    finally:
        session.detach()


def test_page_loads_with_template_and_ad(page: Page, app_url: str):
    _open(page, app_url)
    expect(page).to_have_title(re.compile("WCMBot"))
    expect(page.locator("#template-view img")).to_be_visible()
    expect(page.get_by_text(re.compile(r"^Ad\b"))).to_be_visible()


def test_direct_solve_api_cannot_bypass_queue(app_url: str):
    request = urllib.request.Request(
        f"{app_url}gradio_api/run/partial",
        data=json.dumps({"data": []}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(request)
    assert exc.value.code == 404
    assert "does not accept direct HTTP POST" in exc.value.read().decode()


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
    # Gradio applies a Group's elem_id to both its layout shell and content
    # node; select the inner node rather than mistaking that nesting for two
    # confirmation components.
    candidates = page.locator("#confirmation-piece-1:visible").last
    first = re.compile(r"Piece 1 candidates:\s*1/\d+")
    expect(candidates).to_contain_text(first)
    next_button = candidates.get_by_role("button", name="Next ▶")
    # A usable touch target on phones ("sm" rendered 26 px tall).
    assert next_button.bounding_box()["height"] >= 36
    next_button.click()
    expect(candidates).to_contain_text(re.compile(r"Piece 1 candidates:\s*2/\d+"))
    expect(location).not_to_have_text(truth)
    candidates.get_by_role("button", name="◀ Prev").click()
    expect(candidates).to_contain_text(first)
    expect(location).to_have_text(truth)

    page.get_by_label("Show diagnostic panels").check()
    expect(page.locator("#diagnostics img")).to_have_count(4)


def test_drop_replaces_existing_upload_and_solves_once(page: Page, app_url: str):
    first = next(c for c in load_singles() if c.piece == "grass_piece_4.jpg")
    replacement = next(c for c in load_singles() if c.piece == "grass_piece_5.jpg")
    uploads: list[str] = []
    page.on(
        "request",
        lambda r: uploads.append(r.url) if "/gradio_api/upload?" in r.url else None,
    )
    _open(page, app_url)
    _open_settings(page)
    page.get_by_label("Multipiece mode (batch)").uncheck()

    # A drop on the EMPTY upload stays Gradio's own path (the page-level
    # file-drop guard must not swallow it).
    _drop_upload(page, PIECES / first.template_id / first.piece)
    location = page.locator("#location")
    expect(location).to_have_text(_truth(first), timeout=SOLVE_TIMEOUT_MS)
    expect(page.locator("#piece-input input[type=file]")).to_have_count(1)
    assert len(uploads) == 1

    # One drop over the populated preview must replace and solve; no X click
    # or second drop should be necessary — and exactly one upload is sent.
    _drop_upload(page, PIECES / replacement.template_id / replacement.piece)
    expect(location).to_have_text(_truth(replacement), timeout=SOLVE_TIMEOUT_MS)
    assert len(uploads) == 2
    # Gradio's drop handler resets its drag highlight; the shim re-dispatches
    # through it (swallowing the drop left the border stuck).
    expect(page.locator("#piece-input").first).not_to_have_class(
        re.compile(r"\bborder_focus\b")
    )


def test_drop_replaces_a_pasted_image(browser: Browser, app_url: str):
    # A clipboard paste leaves the clipboard source active, which has no file
    # input to feed; the replacement must still land from one drop.
    first = next(c for c in load_singles() if c.piece == "grass_piece_4.jpg")
    replacement = next(c for c in load_singles() if c.piece == "grass_piece_5.jpg")
    context = browser.new_context(permissions=["clipboard-read", "clipboard-write"])
    try:
        page = context.new_page()
        _open(page, app_url)
        _open_settings(page)
        page.get_by_label("Multipiece mode (batch)").uncheck()
        photo = (PIECES / first.template_id / first.piece).read_bytes()
        page.evaluate(
            """async b64 => {
              const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
              const bitmap = await createImageBitmap(
                new Blob([bytes], {type: "image/jpeg"}));
              const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
              canvas.getContext("2d").drawImage(bitmap, 0, 0);
              const png = await canvas.convertToBlob({type: "image/png"});
              await navigator.clipboard.write([new ClipboardItem({"image/png": png})]);
            }""",
            base64.b64encode(photo).decode(),
        )
        page.locator('#piece-input button[aria-label="Paste from clipboard"]').click()
        location = page.locator("#location")
        expect(location).to_have_text(_truth(first), timeout=SOLVE_TIMEOUT_MS)
        expect(
            page.get_by_role("button", name="🔍 Find piece location")
        ).to_be_enabled()
        expect(page.locator("#piece-input input[type=file]")).to_have_count(0)

        _drop_upload(page, PIECES / replacement.template_id / replacement.piece)
        expect(location).to_have_text(_truth(replacement), timeout=SOLVE_TIMEOUT_MS)
    finally:
        context.close()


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
    confirmations_top = (
        "document.querySelector('#pair-view').getBoundingClientRect().top + scrollY"
    )
    page.wait_for_function(
        "document.querySelectorAll('#confirmation-piece-1').length > 0",
        timeout=SOLVE_TIMEOUT_MS,
    )
    top_while_streaming = page.evaluate(confirmations_top)
    expect(summary).to_contain_text(
        f"Solved {count}/{count} pieces", timeout=SOLVE_TIMEOUT_MS
    )
    expect(page.locator("#location tbody tr")).to_have_count(count)
    # The growing results table must not push the confirmations being
    # reviewed down the page (it moved them ~1000 px on a 28-piece stream).
    assert abs(page.evaluate(confirmations_top) - top_while_streaming) <= 1
    # Piece numbers carry their outline colour.
    r, g, b = PIECE_COLORS[0]
    expect(page.locator("#location tbody tr strong").first).to_have_css(
        "color", f"rgb({r}, {g}, {b})"
    )
    expect(page.locator("#overview img")).to_be_visible()
    # Every solved piece keeps its own confirmation; streamed renders must not
    # replace the prior pieces with only the latest one.
    page.wait_for_function(
        "expected => new Set([...document.querySelectorAll("
        "'#pair-view [id^=\"confirmation-piece-\"]')].map(e => e.id)).size "
        "=== expected",
        arg=count,
        timeout=SOLVE_TIMEOUT_MS,
    )
    for piece_index in range(1, count + 1):
        group = page.locator(f"#confirmation-piece-{piece_index}:visible").last
        # Gradio marks off-screen images loading=lazy, so visibility depends on
        # scroll position; every confirmation must nonetheless own its image.
        expect(group.locator("img").first).to_have_attribute(
            "src", re.compile(r"image\.webp$")
        )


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
    # A file dragged over the locked upload is refused, not left to the
    # browser (whose default for an unhandled file drop is to open the file,
    # navigating away from the stream).
    refused = page.evaluate(
        """() => {
          const data = new DataTransfer();
          data.items.add(new File(["x"], "piece.jpg", {type: "image/jpeg"}));
          const over = new DragEvent("dragover",
            {bubbles: true, cancelable: true, dataTransfer: data});
          document.querySelector("#piece-input").dispatchEvent(over);
          return [over.defaultPrevented, data.dropEffect];
        }"""
    )
    assert refused == [True, "none"]
    # Completed pieces are reviewable immediately; the rest of the batch keeps
    # solving while this piece's own candidate switcher remains live.
    page.wait_for_function(
        "() => /Solving \\d+\\/\\d+ pieces/.test("
        "document.querySelector('#summary').innerText) && "
        "document.querySelectorAll('#pair-view button:enabled').length > 0",
        timeout=SOLVE_TIMEOUT_MS,
    )
    candidate_buttons = page.locator("#pair-view button:enabled")
    expect(candidate_buttons).not_to_have_count(0)
    first_piece = page.locator("#confirmation-piece-1:visible").last
    expect(first_piece).to_contain_text(re.compile(r"candidates:\s*1/\d+"))
    first_piece.get_by_role("button", name="Next ▶").click()
    expect(first_piece).to_contain_text(re.compile(r"candidates:\s*2/\d+"))

    expect(summary).to_contain_text(
        f"Solved {count}/{count} pieces", timeout=SOLVE_TIMEOUT_MS
    )
    # The mid-stream choice reaches the session-wide views: piece 1's table
    # row names the candidate its confirmation now shows.
    details = first_piece.inner_text()
    row, col = re.search(r"Grid position: row (\d+), col (\d+)", details).groups()
    cells = page.locator("#location tbody tr").first.locator("td")
    expect(cells.nth(1)).to_have_text(row)
    expect(cells.nth(2)).to_have_text(col)
    for control in locked:
        expect(control).to_be_enabled()
    expect(page.locator("#pair-view button:disabled")).to_have_count(0)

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
    expect(page.locator("#pair-view button:enabled")).not_to_have_count(
        0, timeout=SOLVE_TIMEOUT_MS
    )

    page.get_by_label("Multipiece mode (batch)").check()
    page.evaluate(
        """() => {
        window.__t = {};
        const stamp = () => {
          const now = performance.now();
          const live = document.querySelectorAll("#pair-view button:enabled");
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


def _survey_truth(photo: str) -> dict[str, str]:
    path = Path(__file__).resolve().parents[1] / "eval" / "data" / "surveys.csv"
    with path.open(newline="") as f:
        return next(row for row in csv.DictReader(f) if row["photo"] == photo)


def test_survey_only_app_places_an_example_photo(page: Page, survey_app_url: str):
    survey = views.UI_COPY["survey"]
    page.goto(survey_app_url)
    expect(page.locator("#location")).to_have_text(survey.prompt_upload)
    expect(page.get_by_text("Upload a drone photo", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name=survey.solve_button)).to_be_visible()
    body = page.locator("body").inner_text().lower()
    assert "puzzle" not in body and "jigsaw" not in body
    _open_settings_survey(page)
    # One template, so no picker; and none of the jigsaw-only controls.
    for label in (
        "Template",
        "Multipiece mode (batch)",
        "Template rotation (degrees)",
        "Show grid on template",
    ):
        expect(page.get_by_label(label, exact=True)).to_be_hidden()

    page.locator("#examples-santa_farm img").first.click()
    truth = _survey_truth("drone_photo_1.jpg")
    location = page.locator("#location")
    expect(location).to_contain_text("Map position:", timeout=SOLVE_TIMEOUT_MS)
    match = re.search(
        r"x ([\d.]+) m, y ([\d.]+) m\s+Rotation: (\d+)°", location.inner_text()
    )
    assert match is not None
    x_m, y_m, rot = (float(v) for v in match.groups())
    assert abs(x_m - float(truth["x_m"])) < 0.5
    assert abs(y_m - float(truth["y_m"])) < 0.5
    assert abs((rot - float(truth["heading_deg"]) + 180) % 360 - 180) <= 3
    expect(page.locator("#pair-view")).to_contain_text("Photo candidates: 1/")


def test_survey_upload_keeps_a_shaped_photos_transparency(
    page: Page, survey_app_url: str, tmp_path: Path
):
    # A PNG cut to an ellipse, white behind the cut: read as plain RGB, the white
    # corners would drag the match off the photo's true position.
    example = Path(__file__).resolve().parents[1] / "media/surveys/santa_farm"
    photo = cv2.imread(str(example / "drone_photo_1.jpg"))
    h, w = photo.shape[:2]
    alpha = np.zeros((h, w), np.uint8)
    axes = (round(0.42 * w), round(0.42 * h))
    cv2.ellipse(alpha, (w // 2, h // 2), axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
    photo[alpha == 0] = 255
    shaped = tmp_path / "shaped.png"
    cv2.imwrite(str(shaped), np.dstack([photo, alpha]))

    page.goto(survey_app_url)
    _upload(page, shaped)
    truth = _survey_truth("drone_photo_1.jpg")
    location = page.locator("#location")
    expect(location).to_contain_text("Map position:", timeout=SOLVE_TIMEOUT_MS)
    match = re.search(r"x ([\d.]+) m, y ([\d.]+) m", location.inner_text())
    assert match is not None
    x_m, y_m = (float(v) for v in match.groups())
    assert abs(x_m - float(truth["x_m"])) < 0.5
    assert abs(y_m - float(truth["y_m"])) < 0.5
    expect(page.locator("#pair-view")).to_contain_text("Photo candidates: 1/")


def test_stream_lock_hides_the_example_gallery(page: Page, survey_app_url: str):
    # An example click starts a solve, so it is locked like the upload. Left
    # clickable mid-stream, it queued a second solve, and the first stream's
    # unlock step re-enabled every control while that second solve ran.
    survey = views.UI_COPY["survey"]
    page.goto(survey_app_url)
    gallery = page.locator("#examples-santa_farm")
    solve_btn = page.get_by_role("button", name=survey.solve_button)
    gallery.locator("img").first.click()
    # One poll reads both, so a fast solve cannot slip between two expects.
    page.wait_for_function(
        """(name) => {
          const btn = [...document.querySelectorAll('button')].find(
            b => b.innerText.trim() === name);
          const g = document.querySelector('#examples-santa_farm');
          return btn && btn.disabled && (!g || !g.checkVisibility());
        }""",
        arg=survey.solve_button,
        timeout=UNLOCK_TIMEOUT_MS,
    )
    expect(page.locator("#location")).to_contain_text(
        "Map position:", timeout=SOLVE_TIMEOUT_MS
    )
    expect(solve_btn).to_be_enabled(timeout=UNLOCK_TIMEOUT_MS)
    expect(gallery).to_be_visible()


def _open_settings_survey(page: Page) -> None:
    page.locator("#settings").get_by_role(
        "button", name=re.compile("^Settings")
    ).click()
    expect(page.get_by_label("Show diagnostic panels", exact=True)).to_be_visible()


def _expect_survey_controls(page: Page) -> None:
    survey = views.UI_COPY["survey"]
    expect(page.locator("#location")).to_have_text(survey.prompt_upload)
    expect(page.get_by_role("button", name=survey.solve_button)).to_be_visible()
    expect(page.locator("#examples-santa_farm")).to_be_visible()
    expect(page.get_by_label("Multipiece mode (batch)", exact=True)).to_be_hidden()
    expect(page.get_by_label("Show grid on template", exact=True)).to_be_hidden()


def test_full_app_opens_on_the_farm_survey_and_switches_to_a_puzzle_and_back(
    page: Page, full_app_url: str
):
    jigsaw = views.UI_COPY["jigsaw"]
    page.goto(full_app_url)
    _open_settings(page)
    expect(page.get_by_label("Template", exact=True)).to_have_value(
        "Santa's Christmas tree farm (aerial survey)"
    )
    _expect_survey_controls(page)

    _choose(page, "Template", "Grass Puzzle")
    expect(page.locator("#location")).to_have_text(jigsaw.prompt_upload)
    expect(page.get_by_role("button", name=jigsaw.solve_button)).to_be_visible()
    expect(page.locator("#examples-santa_farm")).to_be_hidden()
    expect(page.get_by_label("Multipiece mode (batch)", exact=True)).to_be_visible()

    _choose(page, "Template", "Santa's Christmas tree farm (aerial survey)")
    _expect_survey_controls(page)
