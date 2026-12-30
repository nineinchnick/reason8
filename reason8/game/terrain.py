"""The ground of a map per cell: how high it is, how much is water and how much vehicles
can drive on, from the height map of its map file (``maps/<name>.smf``).

The height map has a height every 8 map units, from the map's lowest to its highest
height in 16 bits, after the header that gives its offset. The map's ``mapinfo.lua``
can set the lowest and highest heights (``smf.minheight``, ``smf.maxheight``) in place
of the header's, as the engine reads them. Water is ground below 0.
Vehicles (the game's ``TANK`` move types, ``gamedata/movedefs.lua``) climb slopes up to
`VEHICLE_SLOPE` degrees and drive through water up to `VEHICLE_DEPTH` deep.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from reason8.game.metal_spots import (
    SMF_HEADER_END,
    archive_files,
    archive_name,
    mapinfo_number,
    parse_mapinfo,
    read_smf_header,
)
from reason8.lua import decode_lua_bytes
from reason8.paths import data_dir

#: Map units between two heights of the height map (``SQUARE_SIZE``).
HEIGHT_SQUARE = 8
#: ``SLOPE.MINIMUM`` and ``DEPTH.MAX_SHALLOW`` of the game's move types for vehicles.
VEHICLE_SLOPE = 27.0
VEHICLE_DEPTH = 20.0
#: Heights are given relative to the map's median, in this many map units.
HEIGHT_SCALE = 500.0


def read_smf_heights(data: bytes, mapinfo: str = "", *, source: str | None = None) -> np.ndarray:
    """The height map of a map file (``.smf``) in map units, ``heights[z, x]``, one more
    than the map's squares on each side, with the lowest and highest heights of its
    `mapinfo` (``mapinfo.lua``) where it gives them."""
    header = read_smf_header(data)
    parsed = parse_mapinfo(mapinfo, source=source)
    lowest = mapinfo_number(parsed, "minheight", header.lowest, section="smf", source=source)
    highest = mapinfo_number(parsed, "maxheight", header.highest, section="smf", source=source)
    width, height = header.squares_x + 1, header.squares_z + 1
    byte_count = width * height * 2
    if header.height_offset < SMF_HEADER_END:
        raise ValueError(
            f"SMF height offset {header.height_offset} overlaps header ({SMF_HEADER_END} bytes)"
        )
    if header.height_offset + byte_count > len(data):
        raise ValueError(
            f"truncated SMF height map: need {header.height_offset + byte_count} bytes, "
            f"have {len(data)}"
        )
    raw = np.frombuffer(
        data, dtype="<u2", count=width * height, offset=header.height_offset
    ).astype(np.float32)
    heights = lowest + (highest - lowest) * raw / 65535
    return heights.reshape(height, width)


def heights_terrain(heights: np.ndarray, cell: int) -> np.ndarray:
    """Per cell of `cell` map units (rows x columns x 3): the mean height above the
    map's median (in `HEIGHT_SCALE`), the share of water, the share vehicles can drive."""
    middle = (heights[:-1, :-1] + heights[1:, :-1] + heights[:-1, 1:] + heights[1:, 1:]) / 4
    slope_x = (heights[:-1, 1:] - heights[:-1, :-1] + heights[1:, 1:] - heights[1:, :-1]) / 2
    slope_z = (heights[1:, :-1] - heights[:-1, :-1] + heights[1:, 1:] - heights[:-1, 1:]) / 2
    steepness = np.degrees(np.arctan(np.hypot(slope_x, slope_z) / HEIGHT_SQUARE))
    passable = (steepness <= VEHICLE_SLOPE) & (middle >= -VEHICLE_DEPTH)
    per_cell = cell // HEIGHT_SQUARE
    rows, columns = middle.shape[0] // per_cell, middle.shape[1] // per_cell

    def cells(values: np.ndarray) -> np.ndarray:
        trimmed = values[: rows * per_cell, : columns * per_cell].astype(np.float32)
        return trimmed.reshape(rows, per_cell, columns, per_cell).mean(axis=(1, 3))

    return np.stack(
        [
            (cells(middle) - np.median(middle)) / HEIGHT_SCALE,
            cells(middle < 0),
            cells(passable),
        ],
        axis=-1,
    )


@functools.cache
def cell_terrain(map_name: str, cell: int, maps_dir: Path | None = None) -> np.ndarray:
    """`heights_terrain` of an installed map (``<data dir>/bar/maps``). Needs ``7z``."""
    return heights_terrain(map_heights(map_name, maps_dir), cell)


@functools.cache
def map_heights(map_name: str, maps_dir: Path | None = None) -> np.ndarray:
    """`read_smf_heights` of an installed map (``<data dir>/bar/maps``). Needs ``7z``."""
    archive = (maps_dir or data_dir() / "bar" / "maps") / archive_name(map_name)
    if not archive.is_file():
        raise FileNotFoundError(f"{archive} is not there (see `reason8 headless setup`)")
    raw_mapinfo = archive_files(archive, "mapinfo.lua")
    if raw_mapinfo is None:
        raise FileNotFoundError(f"{archive}: missing mapinfo.lua")
    mapinfo_source = f"{archive.name}:mapinfo.lua"
    mapinfo = decode_lua_bytes(raw_mapinfo, source=mapinfo_source)
    smf_data = archive_files(archive, "maps/*.smf")
    if smf_data is None:
        raise FileNotFoundError(f"{archive}: missing maps/*.smf")
    heights = read_smf_heights(smf_data, mapinfo, source=mapinfo_source)
    heights.flags.writeable = False
    return heights
