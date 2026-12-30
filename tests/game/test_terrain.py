import struct

import numpy as np
import pytest

from reason8.game import terrain
from reason8.game.metal_spots import read_smf_metal_map
from reason8.game.terrain import read_smf_heights
from reason8.lua import LuaSyntaxError


def test_smf_heights_include_the_last_corner_and_honor_mapinfo(monkeypatch):
    header = bytearray(112)
    header[:16] = b"spring map file\0"
    struct.pack_into("<ii", header, 24, 4, 2)
    struct.pack_into("<ffi", header, 44, -10.5, 49.5, 112)
    data = bytes(header) + struct.pack("<15H", *([0, 21845, 43690, 65535, 0] * 3))

    expected = np.array([[-10.5, 9.5, 29.5, 49.5, -10.5]] * 3, dtype=np.float32)
    np.testing.assert_array_equal(read_smf_heights(data), expected, strict=True)

    parse_calls = 0
    real_parse = terrain.parse_mapinfo

    def counting_parse(mapinfo: str, *, source: str | None = None):
        nonlocal parse_calls
        parse_calls += 1
        return real_parse(mapinfo, source=source)

    monkeypatch.setattr(terrain, "parse_mapinfo", counting_parse)
    overridden = read_smf_heights(data, "return { smf = { minHeight = -30, maxHeight = 90 } }")
    assert parse_calls == 1
    np.testing.assert_array_equal(overridden, [[-30, 10, 50, 90, -30]] * 3)
    np.testing.assert_array_equal(read_smf_heights(data, "return {}"), expected, strict=True)

    with pytest.raises(LuaSyntaxError):
        read_smf_heights(data, "minHeight = -30,\nmaxHeight = 90,")
    with pytest.raises(ValueError, match="finite number"):
        read_smf_heights(data, "return { smf = { minHeight = true } }")
    with pytest.raises(ValueError, match=r"ambiguous.*'maxHeight', 'maxheight'"):
        read_smf_heights(data, "return { smf = { maxHeight = 10, maxheight = 20 } }")

    overlap = bytearray(data)
    struct.pack_into("<i", overlap, 52, 40)
    with pytest.raises(ValueError, match="overlaps header"):
        read_smf_heights(bytes(overlap))
    with pytest.raises(ValueError, match="truncated SMF height map"):
        read_smf_heights(data[:-1])


def test_map_heights_requires_mapinfo(tmp_path, monkeypatch):
    archive = tmp_path / "missing_info.sd7"
    archive.write_bytes(b"")
    terrain.map_heights.cache_clear()
    monkeypatch.setattr(terrain, "archive_files", lambda _archive, pattern: None)
    with pytest.raises(FileNotFoundError, match="missing mapinfo.lua"):
        terrain.map_heights("Missing Info", tmp_path)
    terrain.map_heights.cache_clear()


@pytest.mark.parametrize("read_map", [read_smf_heights, read_smf_metal_map])
def test_smf_readers_reject_bad_magic_and_truncated_headers(read_map):
    with pytest.raises(ValueError, match="not a Spring map file"):
        read_map(bytes(80))
    with pytest.raises(struct.error):
        read_map(b"spring map file\0" + bytes(63))
