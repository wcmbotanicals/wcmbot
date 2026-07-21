"""Tests for the export CLI: pHYs DPI chunk correctness + end-to-end export."""

from __future__ import annotations

import struct
import zlib

import cv2
import numpy as np

from wcmbot.cli.export_grid import _png_with_dpi, export_template_grid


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


def test_export_template_grid_writes_sized_png(tmp_path):
    out = export_template_grid(
        "grass_puzzle", dpi=20, output_path=tmp_path / "grid.png"
    )
    assert out.exists()
    png = out.read_bytes()
    data = _find_chunk(png, b"pHYs")
    assert data is not None
    x_ppu, _, _ = struct.unpack(">IIB", data)
    assert x_ppu == round(20 / 0.0254)

    img = cv2.imread(str(out))
    assert img is not None
    # the template portion (grid image minus label margins) prints at
    # export_width_cm: 66 cm at 20 dpi ≈ 520 px, margins ride on top.
    expected_template_w = 66 / 2.54 * 20
    assert img.shape[1] > expected_template_w  # margins included
