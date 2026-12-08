"""Pure view builders: :class:`~wcmbot.app.state.SolveSession` -> images/markdown.

Everything here is presentation over typed state — no solving, no Gradio
components (the interface module converts return values into component
updates). The one deliberate mutation is :func:`ensure_pair`'s lazy render
cache on ``PieceSolve``. The ad banners live in :mod:`wcmbot.app.ads`.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass

import numpy as np

from ..payload import PreparedTemplate, format_match_summary, survey_position_m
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

CONTRIBUTING = (
    "This app is almost entirely vibe-coded. If you and/or your AI agents\n"
    "would like to contribute to its development, proposals and PRs are very\n"
    "welcome at https://github.com/wcmbotanicals/wcmbot."
)


@dataclass(frozen=True, slots=True)
class UiCopy:
    """The interface wording for one template kind (spelled once, per kind)."""

    title_emoji: str
    upload_heading: str
    upload_label: str
    solve_button: str
    prompt_upload: str
    confirmations_heading: str
    template_heading: str


UI_COPY = {
    "jigsaw": UiCopy(
        title_emoji="🧩",
        upload_heading="### Upload puzzle piece(s)",
        upload_label="Puzzle piece photo",
        solve_button="🔍 Find piece location",
        prompt_upload="Upload a puzzle piece photo to infer its position.",
        confirmations_heading="### Placement confirmations (piece vs matched region)",
        template_heading="### Template",
    ),
    "survey": UiCopy(
        title_emoji="🌲",
        upload_heading="### Upload a drone photo",
        upload_label="Close-up photo",
        solve_button="🔍 Find photo location",
        prompt_upload="Upload a close-up photo to find where it was taken on the map.",
        confirmations_heading="### Placement confirmation (photo vs matched region)",
        template_heading="### Overhead map",
    ),
}


def header_markdown(version: str, kind: str = "jigsaw") -> str:
    if kind == "survey":
        return (
            textwrap.dedent(
                f"""\
            # 🌲 WCMBot v{version}

            Upload a close-up photo (for example from a low-flying drone) and WCMBot
            finds where it was taken on a coarser overhead image of the site: its
            position, heading and footprint. The photo can be at any rotation, at a much
            finer resolution than the map, and lit differently.

            **Features:**
            - **Any heading**: the photo is matched at every rotation
            - **Any shape**: the transparent part of a PNG or WebP is ignored
            - **Metric output**: map position and footprint in metres
            - **Placement confirmation**: the photo, turned north-up, beside its region
            - **Candidate cycling** when several placements score closely

            **Usage notes:**
            - Straight-down (nadir) photos work best; include some surroundings.
            - Matching runs automatically after upload; the button re-runs it.

            """
            )
            + CONTRIBUTING
            + "\n"
        )
    return (
        textwrap.dedent(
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

        """
        )
        + CONTRIBUTING
        + "\n"
    )


def piece_color(index: int) -> tuple[int, int, int]:
    """The display colour (RGB) for a 1-based piece index."""
    return PIECE_COLORS[(index - 1) % len(PIECE_COLORS)]


PROMPT_UPLOAD = UI_COPY["jigsaw"].prompt_upload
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
    translates content uniformly — no coordinate bookkeeping."""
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


def location_markdown(session: SolveSession | None, kind: str = "jigsaw") -> str:
    """The headline result: row/col/rotation for a single piece (map position for a
    survey photo), the coloured per-piece table for a batch."""
    if session is None or not session.pieces:
        return UI_COPY[kind].prompt_upload
    if not session.multipiece:
        piece = session.pieces[0]
        if piece.error:
            return f"**Error:** {piece.error}"
        match = piece.match
        if piece.payload.kind == "survey":
            return _survey_location(piece)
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


def _survey_location(piece: PieceSolve) -> str:
    match = piece.match
    pos = survey_position_m(piece.payload, match)
    where = (
        f"x {pos[0]:.1f} m, y {pos[1]:.1f} m"
        if pos is not None
        else f"px {match.center[0]:.0f}, {match.center[1]:.0f}"
    )
    return f"**Map position:** {where}  **Rotation:** {match.angle_deg or 0:.0f}°"


def summary_markdown(session: SolveSession | None, kind: str = "jigsaw") -> str:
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
    return "\n\n".join(lines) if lines else UI_COPY[kind].prompt_upload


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
    of = f"(candidate {idx + 1}/{len(piece.payload.matches)})"
    if piece.payload.kind == "survey":
        pos = survey_position_m(piece.payload, m)
        where = f"x {pos[0]:.1f} m, y {pos[1]:.1f} m" if pos is not None else "map"
        header = f"Photo — {where}, rot {m.angle_deg or 0:.0f}° {of}"
    else:
        header = f"Piece {piece.index} — row {m.row}, col {m.col}, rot {m.rot}° {of}"
    return label_image(pair, header)


def piece_confirmation_markdown(piece: PieceSolve) -> str:
    """Candidate position and score shown beside that piece's controls."""
    if piece.payload is None or not piece.payload.matches:
        return f"**Piece {piece.index}:** no match"
    idx = piece.payload.clamp_index(piece.match_index)  # read once (see above)
    noun = "Photo" if piece.payload.kind == "survey" else f"Piece {piece.index}"
    return (
        f"**{noun} candidates: "
        f"{idx + 1}/{len(piece.payload.matches)}**\n\n"
        f"{format_match_summary(piece.payload, idx)}"
    )


def diagnostics_views(session: SolveSession | None) -> dict[str, np.ndarray | None]:
    """Mask/field diagnostic panels (:data:`~wcmbot.viz.DIAGNOSTIC_KEYS`) for
    the single-piece mode — batch mode shows the overview + pairs instead."""
    if session is None or session.multipiece or not session.pieces:
        return dict.fromkeys(DIAGNOSTIC_KEYS)
    piece = session.pieces[0]
    if piece.payload is None:
        return dict.fromkeys(DIAGNOSTIC_KEYS)
    return dict(render_diagnostics(piece.payload))
