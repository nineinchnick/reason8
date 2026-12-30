"""Tests for finding the metal spots of a map."""

import shutil
import struct
import subprocess

import numpy as np
import pytest

from reason8.game import metal_spots
from reason8.lua import LuaSyntaxError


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


@pytest.mark.parametrize(
    "text",
    [
        """return { spots = {
            {x = 4648, z = 5752, metal = 2.0},
            {x = 100, z = 30, metal = 1.0},
        }}""",
        """return {
            {x = 4648, z = 5752, metal = 2.0},
            {x = 100, z = 30, metal = 1.0},
        }""",
    ],
)
def test_layout_spots_are_the_middle_of_their_square(text):
    spots = metal_spots.layout_spots(text)
    assert [(spot["x"], spot["z"]) for spot in spots] == [(104.0, 24.0), (4648.0, 5752.0)]
    assert spots[0]["metal"] == pytest.approx(1.0 * metal_spots.LAYOUT_METAL_FACTOR * 21)


def test_layout_spots_rejects_invalid_entries_and_collisions():
    assert metal_spots.layout_spots("return {}") == []
    assert metal_spots.layout_spots("return { spots = {} }") == []
    with pytest.raises(ValueError, match="no 'spots' entry"):
        metal_spots.layout_spots("return { other = 1 }")
    with pytest.raises(ValueError, match=r"layout\.lua:.*layout spot 2 field 'x'"):
        metal_spots.layout_spots(
            "return { spots = { { x = 1, z = 1, metal = 1 }, { x = true, z = 1, metal = 1 } } }",
            source="layout.lua",
        )
    with pytest.raises(ValueError, match=r"layout spot 1 scaled metal .* exceeds Float32"):
        metal_spots.layout_spots("return { spots = { { x = 1, z = 1, metal = 1e308 } } }")
    with pytest.raises(ValueError, match=r"layout\.lua:.*ambiguous.*'Spots', 'spots'"):
        metal_spots.layout_spots("return { spots = {}, Spots = {} }", source="layout.lua")
    for field_collision, pattern in (
        ("{ x = 1, X = 2, z = 3, metal = 1 }", r"'X', 'x'"),
        ("{ x = 1, z = 2, Z = 3, metal = 1 }", r"'Z', 'z'"),
        ("{ x = 1, z = 2, metal = 1, Metal = 2 }", r"'Metal', 'metal'"),
    ):
        with pytest.raises(ValueError, match=rf"layout\.lua \(spot 1\):.*ambiguous.*{pattern}"):
            metal_spots.layout_spots(
                f"return {{ spots = {{ {field_collision} }} }}", source="layout.lua"
            )
    with pytest.raises(LuaSyntaxError):
        metal_spots.layout_spots("not lua")


def test_max_metal_mapinfo_number_and_archive_name():
    assert metal_spots.max_metal_of("return { maxMetal = 0.93 }") == 0.93
    assert metal_spots.max_metal_of("return {}") == 1.0
    assert metal_spots.max_metal_of("") == 1.0
    assert (
        metal_spots.mapinfo_number(
            "return { SMF = { minHeight = -15, maxHeight = 250 } }",
            "minheight",
            0.0,
            section="smf",
        )
        == -15.0
    )
    assert metal_spots.mapinfo_number("return {}", "minheight", -5.0, section="smf") == -5.0
    assert metal_spots.archive_name("Supreme Isthmus v2.1") == "supreme_isthmus_v2.1.sd7"

    with pytest.raises(LuaSyntaxError):
        metal_spots.max_metal_of("nothing here")
    with pytest.raises(ValueError, match="finite number"):
        metal_spots.max_metal_of('return { maxMetal = "0.93" }')
    with pytest.raises(ValueError, match="finite number"):
        metal_spots.max_metal_of("return { maxMetal = true }")
    with pytest.raises(LuaSyntaxError, match="non-finite"):
        metal_spots.max_metal_of("return { maxMetal = 1 / 0 }")
    with pytest.raises(ValueError, match=r"mapinfo\.lua:.*ambiguous.*'maxMetal', 'maxmetal'"):
        metal_spots.max_metal_of("return { maxMetal = 1, maxmetal = 2 }", source="mapinfo.lua")
    with pytest.raises(ValueError, match=r"mapinfo\.lua:.*ambiguous.*'SMF', 'smf'"):
        metal_spots.mapinfo_number(
            "return { smf = { minheight = 1 }, SMF = { minheight = 2 } }",
            "minheight",
            0.0,
            section="smf",
            source="mapinfo.lua",
        )
    with pytest.raises(ValueError, match=r"mapinfo\.lua:.*ambiguous.*'minHeight', 'minheight'"):
        metal_spots.mapinfo_number(
            "return { smf = { minHeight = 1, minheight = 2 } }",
            "minheight",
            0.0,
            section="smf",
            source="mapinfo.lua",
        )


def test_parse_7z_listing_and_segment_matching_edge_cases():
    listing = (
        "Path = /tmp/map.sd7\r\n"
        "Type = 7z\r\n"
        "----------\r\n"
        "Path = maphelper\r\n"
        "Folder = +\r\n"
        "\r\n"
        "Path = maps\\dir with spaces\r\n"
        "Attributes = D drwxr-xr-x\r\n"
        "\r\n"
        "Path = maphelper\\mapinfo.lua\r\n"
        "Attributes = A -rw-r--r--\r\n"
        "\r\n"
        "Path = mapinfo.lua\r\n"
        "Attributes = A -rw-r--r--\r\n"
        "\r\n"
        "Path = maps\\my map [v1] *?.smf\r\n"
        "Attributes = A -rw-r--r--\r\n"
    )
    files = metal_spots._parse_7z_listing_files(listing)
    assert files == [
        "maphelper\\mapinfo.lua",
        "mapinfo.lua",
        "maps\\my map [v1] *?.smf",
    ]
    mapinfo_pat = metal_spots._split_archive_path("mapinfo.lua")
    assert [f for f in files if metal_spots._archive_path_matches(f, mapinfo_pat)] == [
        "mapinfo.lua"
    ]
    smf_pat = metal_spots._split_archive_path("maps/*.smf")
    assert [f for f in files if metal_spots._archive_path_matches(f, smf_pat)] == [
        "maps\\my map [v1] *?.smf"
    ]


@pytest.mark.skipif(shutil.which("7z") is None, reason="7z executable not installed")
def test_archive_files_matches_exact_segments_and_rejects_ambiguity(tmp_path):
    root = tmp_path / "map"
    (root / "maphelper").mkdir(parents=True)
    (root / "maps").mkdir(parents=True)
    (root / "mapinfo.lua").write_bytes(b"return { maxMetal = 1.5 }\n")
    (root / "maphelper" / "mapinfo.lua").write_bytes(b"return { helper = true }\n")
    (root / "maps" / "a [1].smf").write_bytes(b"first")
    archive = tmp_path / "test_map.sd7"
    subprocess.run(
        ["7z", "a", str(archive), "."],
        cwd=root,
        check=True,
        capture_output=True,
    )

    assert metal_spots.archive_files(archive, "mapinfo.lua") == b"return { maxMetal = 1.5 }\n"
    assert metal_spots.archive_files(archive, "maps/*.smf") == b"first"
    assert metal_spots.archive_files(archive, "mapconfig/map_metal_layout.lua") is None

    (root / "maps" / "b.smf").write_bytes(b"second")
    ambiguous = tmp_path / "ambiguous.sd7"
    subprocess.run(
        ["7z", "a", str(ambiguous), "."],
        cwd=root,
        check=True,
        capture_output=True,
    )
    with pytest.raises(ValueError, match="matched multiple archive members"):
        metal_spots.archive_files(ambiguous, "maps/*.smf")


def test_smf_header_and_metal_map_validate_sizes_and_bounds():
    metal = np.zeros((4, 4), dtype=np.uint8)
    valid = bytearray(smf(metal))

    zero_size = bytearray(valid)
    struct.pack_into("<ii", zero_size, 24, 0, 8)
    with pytest.raises(ValueError, match="invalid SMF map size"):
        metal_spots.read_smf_header(bytes(zero_size))

    neg_offset = bytearray(valid)
    struct.pack_into("<i", neg_offset, 68, -1)
    with pytest.raises(ValueError, match="negative SMF offset"):
        metal_spots.read_smf_header(bytes(neg_offset))

    nan_height = bytearray(valid)
    struct.pack_into("<f", nan_height, 44, float("nan"))
    with pytest.raises(ValueError, match="non-finite SMF height range"):
        metal_spots.read_smf_header(bytes(nan_height))

    odd_size = bytearray(valid)
    struct.pack_into("<ii", odd_size, 24, 3, 4)
    with pytest.raises(ValueError, match="must be even"):
        metal_spots.read_smf_metal_map(bytes(odd_size))

    overlap = bytearray(valid)
    struct.pack_into("<i", overlap, 68, 40)
    with pytest.raises(ValueError, match="overlaps header"):
        metal_spots.read_smf_metal_map(bytes(overlap))

    with pytest.raises(ValueError, match="truncated SMF metal map"):
        metal_spots.read_smf_metal_map(bytes(valid[:-1]))


def test_map_metal_spots_rejects_empty_layout_and_missing_mapinfo(tmp_path, monkeypatch):
    archive = tmp_path / "broken_map.sd7"
    archive.write_bytes(b"")
    metal = np.zeros((6, 6), dtype=np.uint8)
    metal[2, 2] = 255
    files = {
        "mapconfig/map_resource_spot_layout.lua": b"return { spots = {} }",
        "maps/*.smf": smf(metal),
        "mapinfo.lua": b"return { maxMetal = 1.0 }",
    }
    monkeypatch.setattr(metal_spots, "archive_files", lambda _archive, pattern: files.get(pattern))
    with pytest.raises(ValueError, match="no metal spots"):
        metal_spots.map_metal_spots("Broken Map", tmp_path)

    files.pop("mapconfig/map_resource_spot_layout.lua")
    files.pop("mapinfo.lua")
    with pytest.raises(FileNotFoundError, match="missing mapinfo.lua"):
        metal_spots.map_metal_spots("Broken Map", tmp_path)
