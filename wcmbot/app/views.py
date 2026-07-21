"""Pure view builders: :class:`~wcmbot.app.state.SolveSession` -> images/markdown.

Everything here is presentation over typed state — no solving, no Gradio
components (the interface module converts return values into component
updates). The joke ad banners are a KEY FEATURE ported faithfully from the
legacy app (Muspan + logo data-URI, Schnakenberg kinetics, Julia compensation).
"""

from __future__ import annotations

import base64
import random
import textwrap

import numpy as np

from ..payload import format_match_summary
from ..templates import BASE_DIR, TemplateSpec
from ..viz import (
    PIECE_COLORS,
    draw_grid_on_template,
    draw_match_outline,
    label_image,
    render_placement_pair,
    render_primary_views,
    stack_images_vertical,
)
from .state import PieceSolve, SolveSession

MUSPAN_LOGO_PATH = BASE_DIR / "media" / "muspan_logo.png"


def _build_muspan_logo_data_uri() -> str:
    if not MUSPAN_LOGO_PATH.exists():
        return ""
    encoded = base64.b64encode(MUSPAN_LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


MUSPAN_LOGO_DATA_URI = _build_muspan_logo_data_uri()


def random_ad() -> str:
    """A random advertisement banner (HTML). Ported faithfully — these are a
    user-designated key feature, not filler."""
    logo_html = ""
    if MUSPAN_LOGO_DATA_URI:
        logo_html = (
            f'<img src="{MUSPAN_LOGO_DATA_URI}" alt="Muspan" '
            'style="height: 80px; width: auto; max-width: 200px; object-fit: contain;">'
        )
    ads = [
        f"""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    padding: 15px 20px;
                    border-radius: 10px;
                    border: 3px solid #5a67d8;
                    margin: 15px 0;
                    text-align: center;
                    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                    position: relative;">
            <span style="position: absolute; top: 5px; right: 10px; color: rgba(255, 255, 255, 0.7); font-size: 10px; font-weight: bold;">Ad</span>
            <div style="display: flex; align-items: center; justify-content: center; gap: 20px; flex-wrap: wrap;">
                {logo_html}
                <p style="color: white; font-size: 16px; margin: 0; font-weight: 500; flex: 1; min-width: 300px;">
                    🔧 Solve YOUR mathematical problems with <strong>Muspan</strong> - the ultimate toolbox for spatial analysis!
                    Visit <a href="https://www.muspan.co.uk/" target="_blank" style="color: #ffd700; text-decoration: underline;">www.muspan.co.uk</a>
                </p>
            </div>
        </div>
        """,
        """
        <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                    padding: 15px 20px;
                    border-radius: 10px;
                    border: 3px dashed #e91e63;
                    margin: 15px 0;
                    text-align: center;
                    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                    position: relative;">
            <span style="position: absolute; top: 5px; right: 10px; color: rgba(255, 255, 255, 0.7); font-size: 10px; font-weight: bold;">Ad</span>
            <p style="color: white; font-size: 16px; margin: 0; font-weight: 500;">
                🧬 Mathematical biologists HATE him! One simple trick to invoke Schnakenberg kinetics.
                <a href="https://www.youtube.com/watch?v=dQw4w9WgXcQ" target="_blank" style="color: #ffeb3b; text-decoration: underline;">Click here to learn more...</a>
            </p>
        </div>
        """,
        """
        <div style="background: linear-gradient(135deg, #ffefba 0%, #ffffff 100%);
                    padding: 15px 20px;
                    border-radius: 10px;
                    border: 3px solid #f4b41a;
                    margin: 15px 0;
                    text-align: center;
                    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                    position: relative;">
            <span style="position: absolute; top: 5px; right: 10px; color: rgba(0, 0, 0, 0.5); font-size: 10px; font-weight: bold;">Ad</span>
            <p style="color: #2d2d2d; font-size: 16px; margin: 0; font-weight: 600;">
                Did you use the programming language Julia between 2018 and 2023?
                Then you could be entitled to thousands of pounds of compensation.
                <a href="https://www.youtube.com/watch?v=dQw4w9WgXcQ" target="_blank" style="color: #d35400; text-decoration: underline;">Click here to find out more</a>
            </p>
        </div>
        """,
    ]
    return random.choice(ads)


def header_markdown(version: str) -> str:
    return textwrap.dedent(
        f"""\
        # 🧩 WCMBot v{version}

        Upload a photo of a jigsaw puzzle piece (or several pieces) and WCMBot
        finds each piece's grid cell and rotation in the puzzle template. Tab
        counts, deskew and scale are inferred automatically from the piece
        outline.

        **Features:**
        - **Grid overlay** with row/column numbers (toggle in Settings)
        - **Multipiece mode (batch)**: solve every piece in one upload, streamed as they finish
        - **Placement confirmation views**: the rotated piece beside an outline of its matched region
        - **Candidate cycling** per piece when several placements score closely

        **Usage notes:**
        - Use a plain background (a bare table works well) and even lighting.
        - Matching runs automatically after upload; the button re-runs it.

        This app is almost entirely vibe-coded. If you and/or your AI agents would like to
        contribute to its development, proposals and PRs are very welcome at
        https://github.com/wcmbotanicals/wcmbot.
        """
    )


def piece_color(index: int) -> tuple[int, int, int]:
    """The display colour (RGB) for a 1-based piece index."""
    return PIECE_COLORS[(index - 1) % len(PIECE_COLORS)]


PROMPT_UPLOAD = "Upload a puzzle piece photo to infer its position."


def template_view(
    template_rgb: np.ndarray,
    spec: TemplateSpec,
    rotation: int,
    show_grid: bool,
    session: SolveSession | None,
) -> np.ndarray:
    """The main template image: every solved piece's current-candidate outline
    (numbered in batch mode), then the optional grid overlay. Outlines are drawn
    *before* the grid margin expansion, which translates content uniformly — no
    coordinate bookkeeping (the legacy app hand-adjusted every tl/br/center by
    the margin)."""
    canvas = template_rgb.copy()
    if session is not None:
        label_pieces = session.multipiece or len(session.pieces) > 1
        for piece in session.solved_pieces:
            draw_match_outline(
                canvas,
                piece.match,
                color=piece_color(piece.index),
                label=str(piece.index) if label_pieces else None,
            )
    if show_grid:
        canvas = draw_grid_on_template(canvas, spec.rows, spec.cols, rotation=rotation)
    return canvas


def location_markdown(session: SolveSession | None) -> str:
    """The headline result: row/col/rotation for a single piece, the coloured
    per-piece table for a batch."""
    if session is None or not session.pieces:
        return PROMPT_UPLOAD
    if not session.multipiece:
        piece = session.pieces[0]
        if piece.error:
            return f"**Error:** {piece.error}"
        match = piece.match
        return f"**Row:** {match.row}  **Col:** {match.col}  **Rotation:** {match.rot}°"

    lines = ["| Piece | Row | Col | Rot |", "|-------|-----|-----|-----|"]
    for piece in session.pieces:
        r, g, b = piece_color(piece.index)
        num = f'<span style="color: rgb({r}, {g}, {b})">**{piece.index}**</span>'
        if piece.error:
            lines.append(f"| {num} | Error | Error | - |")
        elif piece.match is None:
            lines.append(f"| {num} | - | - | - |")
        else:
            m = piece.match
            lines.append(f"| {num} | {m.row} | {m.col} | {m.rot}° |")
    return "\n".join(lines)


def summary_markdown(session: SolveSession | None) -> str:
    """Progress + timing + the selected candidate's details."""
    if session is None:
        return "Run the matcher to view match details."
    if session.error:
        return f"**Error:** {session.error}"

    lines: list[str] = []
    if session.multipiece:
        done = len(session.pieces)
        total = session.total_expected
        state = "Solved" if session.done else "Solving"
        lines.append(f"{state} {done}/{total} pieces — {session.elapsed_s:.1f} s.")
    elif session.pieces:
        lines.append(f"Solved in {session.elapsed_s:.1f} s.")

    shown: PieceSolve | None = None
    if session.pieces:
        # batch: detail the most recently solved piece; single: the piece
        shown = session.pieces[-1] if session.multipiece else session.pieces[0]
    if shown is not None:
        if shown.error:
            lines.append(f"Piece {shown.index} failed: {shown.error}")
        elif shown.payload is not None:
            if session.multipiece:
                lines.append(f"**Piece {shown.index}**")
            lines.append(format_match_summary(shown.payload, shown.match_index))
    return "\n\n".join(lines) if lines else PROMPT_UPLOAD


def ensure_pair(piece: PieceSolve) -> np.ndarray | None:
    """The cached placement pair for a piece's current candidate, rendered on
    first use (and re-rendered after ``cycle`` clears it)."""
    if piece.pair_rgb is None and piece.payload is not None:
        piece.pair_rgb = render_placement_pair(piece.payload, piece.match_index)
    return piece.pair_rgb


def pairs_view(session: SolveSession | None) -> np.ndarray | None:
    """All placement pairs stacked vertically with per-piece headers."""
    if session is None:
        return None
    rows: list[np.ndarray] = []
    for piece in session.pieces:
        pair = ensure_pair(piece)
        if pair is None:
            continue
        m = piece.match
        header = (
            f"Piece {piece.index} — row {m.row}, col {m.col}, rot {m.rot}°"
            f" (candidate {piece.match_index + 1}/{len(piece.payload.matches)})"
        )
        rows.append(label_image(pair, header))
    return stack_images_vertical(rows)


_BLANK_DIAGNOSTICS: dict[str, np.ndarray | None] = {
    "piece": None,
    "piece_mask": None,
    "piece_field": None,
    "template_field": None,
}


def diagnostics_views(session: SolveSession | None) -> dict[str, np.ndarray | None]:
    """Mask/field diagnostic panels for the single-piece mode (batch mode shows
    the overview + pairs instead, as in the legacy app)."""
    if session is None or session.multipiece or not session.pieces:
        return dict(_BLANK_DIAGNOSTICS)
    piece = session.pieces[0]
    if piece.payload is None:
        return dict(_BLANK_DIAGNOSTICS)
    views = render_primary_views(piece.payload, piece.match_index)
    return {key: views[key] for key in _BLANK_DIAGNOSTICS}
