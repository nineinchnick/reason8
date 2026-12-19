import struct

import numpy as np
import pytest

from reason8.game.metal_spots import read_smf_metal_map
from reason8.game.terrain import read_smf_heights


def test_smf_heights_include_the_last_corner_and_honor_mapinfo():
    header = bytearray(112)
    header[:16] = b"spring map file\0"
    struct.pack_into("<ii", header, 24, 4, 2)
    struct.pack_into("<ffi", header, 44, -10.5, 49.5, 112)
    data = bytes(header) + struct.pack("<15H", *([0, 21845, 43690, 65535, 0] * 3))

    expected = np.array([[-10.5, 9.5, 29.5, 49.5, -10.5]] * 3, dtype=np.float32)
    np.testing.assert_array_equal(read_smf_heights(data), expected, strict=True)
    overridden = read_smf_heights(data, "minHeight = -30,\nmaxHeight = 90,")
    np.testing.assert_array_equal(overridden, [[-30, 10, 50, 90, -30]] * 3)


@pytest.mark.parametrize("read_map", [read_smf_heights, read_smf_metal_map])
def test_smf_readers_reject_bad_magic_and_truncated_headers(read_map):
    with pytest.raises(ValueError, match="not a Spring map file"):
        read_map(bytes(80))
    with pytest.raises(struct.error):
        read_map(b"spring map file\0" + bytes(63))
