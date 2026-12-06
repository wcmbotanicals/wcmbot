"""Tests for the export CLI: pHYs DPI chunk correctness, print sizing, the
drawn lattice (the matcher's calibrated grid), the template fade and argument
validation. Exports run at low DPI to stay fast."""

from __future__ import annotations

import struct
import zlib

import cv2
import numpy as np
import pytest

from wcmbot.cli.export_grid import _png_with_dpi, export_template_grid, main
from wcmbot.config import GridCalibration
from wcmbot.geometry import register_grid
from wcmbot.pipeline import prepare_registered_template
from wcmbot.templates import load_template_registry
from wcmbot.viz import grid_margin

LATTICE_DPI = 60


def _find_chunk(png: bytes, name: bytes) -> bytes | None:
    """Walk the PNG chunk stream; return the named chunk's data (validating its
    CRC) or None."""
    pos = 8  # signature
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        ctype = png[pos + 4 : pos + 8]
        data = png[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", png[pos + 8 + length : pos + 12 + length])
        if ctype == name:
            assert crc == zlib.crc32(ctype + data)
            return data
        pos += 12 + length
    return None


def _line_positions(profile: np.ndarray) -> np.ndarray:
    """Centres of the runs of full-length line pixels in a 1-D ink profile."""
    idx = np.flatnonzero(profile > 0.9)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return np.array([run.mean() for run in runs if run.size])


def test_png_with_dpi_inserts_valid_phys_chunk():
    ok, encoded = cv2.imencode(".png", np.zeros((10, 12, 3), np.uint8))
    assert ok
    tagged = _png_with_dpi(encoded.tobytes(), 150)

    data = _find_chunk(tagged, b"pHYs")
    assert data is not None
    x_ppu, y_ppu, unit = struct.unpack(">IIB", data)
    assert unit == 1  # metres
    assert x_ppu == y_ppu == round(150 / 0.0254)

    # still a decodable PNG with unchanged pixels
    decoded = cv2.imdecode(np.frombuffer(tagged, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (10, 12, 3)


@pytest.mark.parametrize("template_id", ["grass_puzzle", "maze_puzzle"])
def test_export_draws_the_calibrated_lattice_at_print_size(template_id, tmp_path):
    # Registry default rotations: grass 0°, maze 180° (rotation-mapped
    # calibration). The sheet's grid lines must sit on the matcher's lattice
    # carried to print resolution — not on a uniform rows x cols split.
    spec = load_template_registry().get(template_id)
    out = export_template_grid(
        template_id, dpi=LATTICE_DPI, output_path=tmp_path / "grid.png"
    )
    png = out.read_bytes()
    data = _find_chunk(png, b"pHYs")
    assert data is not None
    assert struct.unpack(">IIB", data)[0] == round(LATTICE_DPI / 0.0254)

    cfg, prepared = prepare_registered_template(spec, rotation=spec.default_rotation)
    h, w = prepared.shape
    page_w = round(spec.export_width_cm / 2.54 * LATTICE_DPI)  # physical width
    page_h = round(h * page_w / w)
    grid = prepared.grid.scaled(page_w / w, page_h / h)
    m = grid_margin(grid)
    sheet = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
    assert sheet.shape == (page_h + 2 * m, page_w + 2 * m)  # margins ride on top

    # Full-length dark lines: faded template pixels never drop below mid-gray,
    # labels never span a whole cell, so only grid lines ink a whole column/row.
    page = sheet[m : m + page_h, m : m + page_w] < 110
    xe, ye = grid.col_edges_x(), grid.row_edges_y()
    lattice_rows = page[int(np.ceil(ye[0])) : int(ye[-1])]
    lattice_cols = page[:, int(np.ceil(xe[0])) : int(xe[-1])]
    found_x = _line_positions(lattice_rows.mean(axis=0))
    found_y = _line_positions(lattice_cols.mean(axis=1))
    assert len(found_x) == spec.cols + 1 and len(found_y) == spec.rows + 1
    assert np.abs(found_x - np.clip(xe, 0, page_w - 1)).max() <= 1.0
    assert np.abs(found_y - np.clip(ye, 0, page_h - 1)).max() <= 1.0

    # ...and the uniform split of the same page really is somewhere else
    uniform = register_grid((page_h, page_w), cfg, calibration=GridCalibration())
    assert np.abs(found_x - uniform.col_edges_x()).max() > 5
    assert np.abs(found_y - uniform.row_edges_y()).max() > 2


def test_export_fade_lightens_the_sheet(tmp_path):
    means = []
    for alpha in (1.0, 0.65, 0.35):
        out = export_template_grid(
            "grass_puzzle", dpi=20, alpha=alpha, output_path=tmp_path / f"{alpha}.png"
        )
        means.append(float(cv2.imread(str(out)).mean()))
    assert means[0] < means[1] < means[2]


def test_export_refuses_survey_maps(tmp_path):
    with pytest.raises(ValueError, match="no piece grid"):
        export_template_grid("santa_farm", dpi=20, output_path=tmp_path / "x.png")
    assert not (tmp_path / "x.png").exists()


def test_export_rejects_quarter_turn_rotation(tmp_path):
    with pytest.raises(ValueError, match="rotation"):
        export_template_grid(
            "grass_puzzle", dpi=20, rotation=90, output_path=tmp_path / "x.png"
        )


@pytest.mark.parametrize("dpi", [0, -1, 1.5, True])
def test_export_api_rejects_nonpositive_or_noninteger_dpi(dpi, tmp_path):
    with pytest.raises(ValueError, match="dpi"):
        export_template_grid("grass_puzzle", dpi=dpi, output_path=tmp_path / "x.png")


@pytest.mark.parametrize(
    "args",
    [
        ["--alpha", "0"],
        ["--alpha", "1.5"],
        ["--alpha", "-0.2"],
        ["--alpha", "nan"],
        ["--alpha", "faded"],
        ["--rotation", "90"],
        ["--rotation", "270"],
        ["--dpi", "0"],
        ["--dpi", "-1"],
    ],
)
def test_cli_rejects_invalid_alpha_and_rotation(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["grass_puzzle", *args])
    assert exc.value.code == 2  # argparse usage error, before any export work
    assert args[0] in capsys.readouterr().err


def test_cli_exports_with_alpha_and_rotation(tmp_path):
    out = tmp_path / "cli.png"
    main(
        [
            "maze_puzzle",
            "--dpi",
            "20",
            "--alpha",
            "1",
            "--rotation",
            "0",
            "--output",
            str(out),
        ]
    )
    data = _find_chunk(out.read_bytes(), b"pHYs")
    assert data is not None
    assert struct.unpack(">IIB", data)[0] == round(20 / 0.0254)
