"""Pure view builders: :class:`~wcmbot.app.state.SolveSession` -> images/markdown.

Everything here is presentation over typed state — no solving, no Gradio
components (the interface module converts return values into component
updates). The one deliberate mutation is :func:`ensure_pair`'s lazy render
cache on ``PieceSolve``. The ad banners live in :mod:`wcmbot.app.ads`.
"""

from __future__ import annotations

import textwrap

import numpy as np

from ..payload import PreparedTemplate, format_match_summary
from ..viz import (
    DIAGNOSTIC_KEYS,
    PIECE_COLORS,
    draw_grid_on_template,
    draw_match_outline,
    label_image,
    render_diagnostics,
    render_placement_pair,
)
from .state import PieceSolve, SolveSession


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
        - **Multipiece mode (batch)**: every piece in one upload, streamed live
        - **Placement confirmation**: the rotated piece beside its region outline
        - **Candidate cycling** per piece when several placements score closely

        **Usage notes:**
        - Use a plain background (a bare table works well) and even lighting.
        - Matching runs automatically after upload; the button re-runs it.

        This app is almost entirely vibe-coded. If you and/or your AI agents
        would like to contribute to its development, proposals and PRs are very
        welcome at https://github.com/wcmbotanicals/wcmbot.
        """
    )


def piece_color(index: int) -> tuple[int, int, int]:
    """The display colour (RGB) for a 1-based piece index."""
    return PIECE_COLORS[(index - 1) % len(PIECE_COLORS)]


PROMPT_UPLOAD = "Upload a puzzle piece photo to infer its position."
PROMPT_DETAILS = "Run the matcher to view match details."
# A candidate control outlived its server-side session (idle expiry).
PROMPT_EXPIRED = (
    "**This result has expired.** Run the matcher again to review candidates."
)


def template_view(
    template: PreparedTemplate,
    show_grid: bool,
    session: SolveSession | None,
) -> np.ndarray:
    """The main template image: every solved piece's current-candidate outline
    (numbered in batch mode), then the optional grid overlay — the prepared
    template's own calibrated lattice, i.e. the cells the matcher reports
    (row, col) in. Outlines are drawn *before* the grid margin expansion, which
    translates content uniformly — no coordinate bookkeeping (the legacy app
    hand-adjusted every tl/br/center by the margin)."""
    canvas = template.rgb.copy()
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
        canvas = draw_grid_on_template(canvas, template.grid)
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
        # Style the <strong> itself: the theme colours <strong>, so a colour
        # inherited from a wrapping <span> never shows.
        num = f'<strong style="color: rgb({r}, {g}, {b})">{piece.index}</strong>'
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
        return PROMPT_DETAILS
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

    # Each batch confirmation owns its candidate details directly beneath the
    # corresponding image. Repeating the latest piece here becomes misleading
    # as soon as the user cycles an earlier piece.
    shown: PieceSolve | None = None
    if session.pieces and not session.multipiece:
        shown = session.pieces[0]
    if shown is not None:
        if shown.error:
            lines.append(f"Piece {shown.index} failed: {shown.error}")
        elif shown.payload is not None:
            if session.multipiece:
                lines.append(f"**Piece {shown.index}**")
            lines.append(format_match_summary(shown.payload, shown.match_index))
    return "\n\n".join(lines) if lines else PROMPT_UPLOAD


def ensure_pair(piece: PieceSolve, match_index: int | None = None) -> np.ndarray | None:
    """The placement pair for candidate ``match_index`` (default: the one
    currently selected), rendered on first use and cached with its index."""
    if piece.payload is None or not piece.payload.matches:
        return None
    idx = piece.payload.clamp_index(
        piece.match_index if match_index is None else match_index
    )
    cached = piece.pair_cache  # one read: a consistent (index, pixels) pair
    if cached is not None and cached[0] == idx:
        return cached[1]
    pair = render_placement_pair(piece.payload, idx)
    piece.pair_cache = (idx, pair)
    return pair


def piece_confirmation_view(piece: PieceSolve) -> np.ndarray | None:
    """One labeled placement confirmation for a solved piece. The candidate
    index is read once, so pixels and header always describe the same
    candidate even while a concurrent click cycles it."""
    if piece.payload is None or not piece.payload.matches:
        return None
    idx = piece.payload.clamp_index(piece.match_index)
    pair = ensure_pair(piece, idx)
    m = piece.payload.matches[idx]
    header = (
        f"Piece {piece.index} — row {m.row}, col {m.col}, rot {m.rot}°"
        f" (candidate {idx + 1}/{len(piece.payload.matches)})"
    )
    return label_image(pair, header)


def piece_confirmation_markdown(piece: PieceSolve) -> str:
    """Candidate position and score shown beside that piece's controls."""
    if piece.payload is None or not piece.payload.matches:
        return f"**Piece {piece.index}:** no match"
    idx = piece.payload.clamp_index(piece.match_index)  # read once (see above)
    return (
        f"**Piece {piece.index} candidates: "
        f"{idx + 1}/{len(piece.payload.matches)}**\n\n"
        f"{format_match_summary(piece.payload, idx)}"
    )


def diagnostics_views(session: SolveSession | None) -> dict[str, np.ndarray | None]:
    """Mask/field diagnostic panels (:data:`~wcmbot.viz.DIAGNOSTIC_KEYS`) for
    the single-piece mode — batch mode shows the overview + pairs instead, as
    in the legacy app."""
    if session is None or session.multipiece or not session.pieces:
        return dict.fromkeys(DIAGNOSTIC_KEYS)
    piece = session.pieces[0]
    if piece.payload is None:
        return dict.fromkeys(DIAGNOSTIC_KEYS)
    return dict(render_diagnostics(piece.payload))
