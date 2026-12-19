"""Tests for finding the metal spots of a map."""

import struct

import numpy as np
import pytest

from reason8.game import metal_spots


def smf(metal: np.ndarray) -> bytes:
    """A map file with only a header and a metal map."""
    height, width = metal.shape
    header = bytearray(96)
    header[:16] = b"spring map file\0"
    struct.pack_into("<ii", header, 24, width * 2, height * 2)
    struct.pack_into("<i", header, 68, 96)
    return bytes(header) + metal.tobytes()


def test_spots_group_touching_squares_diagonals_included():
    metal = np.zeros((10, 12), dtype=np.uint8)
    metal[2:4, 2:4] = 255  # a 2x2 spot
    metal[4, 4] = 255  # touches it on the diagonal: the same spot
    metal[7, 8:10] = 51  # another spot, apart
    metal[0, 5] = 255  # on the border, which the game does not read
    metal_map = metal_spots.read_smf_metal_map(smf(metal))
    assert (metal_map.size_x, metal_map.size_z) == (12 * 16, 10 * 16)
    np.testing.assert_array_equal(metal_map.values, metal, strict=True)
    spots = metal_spots.metal_spots(metal_map, max_metal=2.0)
    assert len(spots) == 2
    first, second = spots
    assert first["squares"] == 5
    # the middle of the box around squares 2..4 in both directions
    assert (first["x"], first["z"]) == (3 * 16 + 8, 3 * 16 + 8)
    assert first["metal"] == pytest.approx(5 * 2.0)
    assert (second["x"], second["z"]) == (8.5 * 16 + 8, 7 * 16 + 8)
    assert second["metal"] == pytest.approx(2 * 51 / 255 * 2.0)


def test_layout_spots_are_the_middle_of_their_square():
    text = """return { spots = {
        {x = 4648, z = 5752, metal = 2.0},
        {x = 100, z = 30, metal = 1.0},
    }}"""
    spots = metal_spots.layout_spots(text)
    assert [(spot["x"], spot["z"]) for spot in spots] == [(104.0, 24.0), (4648.0, 5752.0)]
    assert spots[0]["metal"] == pytest.approx(1.0 * metal_spots.LAYOUT_METAL_FACTOR * 21)


def test_max_metal_and_archive_name():
    assert metal_spots.max_metal_of("  maxMetal        = 0.93,") == 0.93
    assert metal_spots.max_metal_of("nothing here") == 1.0
    assert metal_spots.archive_name("Supreme Isthmus v2.1") == "supreme_isthmus_v2.1.sd7"
