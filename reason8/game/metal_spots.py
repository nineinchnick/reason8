"""The metal spots of a map, found the way the game finds them.

The game does not ship a list of metal spots. At load its resource spot finder
(``common/upgets/api_resource_spot_finder.lua``) reads the map's metal map and groups the
squares with metal into spots: in each row of the metal map, a run of squares with metal is
a strip; a strip joins the spots of the strips of the row before that it touches, diagonals
included; a spot's place is the middle of the box around its squares and its worth the sum
of their metal. Extractors, BARb and the players' widgets all take their spots from it.
A map can also place its spots from a Lua file at load (``mapconfig/
map_resource_spot_layout.lua`` or ``map_metal_layout.lua``): metal on the 21 squares around
each listed place. Rosetta does; its metal map has metal too, but the players' extractors
are on the listed places (99.5% within 64 map units, against 27% of the metal map's spots),
so a map's list, when it has one, is taken instead of its metal map.

The metal map is part of the map file (``maps/<name>.smf`` in the map's archive): one byte
per square of 16 map units, after the header that gives its offset. The squares of the
outer border are not read by the spot finder, nor here.

`map_metal_spots()` reads the spots of an installed map; `metal_spots()` finds them in a
metal map. The places are in map units (elmos), like every position in the state tables.
"""

from __future__ import annotations

import re
import struct
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

#: Map units per square of the metal map (``Game.metalMapSquareSize``).
METAL_SQUARE = 16
SMF_MAGIC = b"spring map file\x00"
#: The header of a map file after its magic: version, map id, size in squares of 8 map
#: units (x, z), square size, texels per square, tile size, lowest and highest height,
#: and the offsets of the height map, type map, tiles, minimap, metal map and features.
_SMF_HEADER = struct.Struct("<iiiiiiiffiiiiiii")

SPOT_SCHEMA = {
    "map": pl.String,
    "spot": pl.Int32,  # index of the spot on its map, by z and then x
    "x": pl.Float32,
    "z": pl.Float32,
    "squares": pl.Int32,  # squares of the metal map with metal
    "metal": pl.Float32,  # the spot's worth: its squares' metal, in the map's units
}


@dataclass(frozen=True)
class MetalMap:
    """A map's metal map: one byte per square, ``values[z, x]``, and the map's size."""

    values: np.ndarray
    size_x: int  # map units
    size_z: int


@dataclass(frozen=True, kw_only=True)
class SmfHeader:
    squares_x: int
    squares_z: int
    lowest: float
    highest: float
    height_offset: int
    metal_offset: int


def read_smf_header(data: bytes) -> SmfHeader:
    if not data.startswith(SMF_MAGIC):
        raise ValueError("not a Spring map file")
    fields = _SMF_HEADER.unpack_from(data, len(SMF_MAGIC))
    return SmfHeader(
        squares_x=fields[2],
        squares_z=fields[3],
        lowest=fields[7],
        highest=fields[8],
        height_offset=fields[9],
        metal_offset=fields[13],
    )


def read_smf_metal_map(data: bytes) -> MetalMap:
    """The metal map of a map file (``.smf``)."""
    header = read_smf_header(data)
    width, height = header.squares_x // 2, header.squares_z // 2
    values = np.frombuffer(data, dtype=np.uint8, count=width * height, offset=header.metal_offset)
    return MetalMap(values.reshape(height, width), header.squares_x * 8, header.squares_z * 8)


def metal_spots(metal_map: MetalMap, max_metal: float = 1.0) -> list[dict]:
    """The spots of a metal map, as the game's spot finder groups its squares.

    Each spot is a dict with ``x``, ``z`` (map units), ``squares`` and ``metal``: the sum of
    its squares' values scaled so that 255 is `max_metal`, the map's ``maxMetal``. Sorted by
    z, then x."""
    values = metal_map.values
    height, width = values.shape
    parent: dict[int, int] = {}

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    # the squares the spot finder reads: from the second to the second last of each side
    has_metal = np.zeros_like(values, dtype=bool)
    has_metal[1 : height - 1, 1 : width - 1] = values[1 : height - 1, 1 : width - 1] > 0
    for z, x in zip(*np.nonzero(has_metal), strict=True):
        node = int(z) * width + int(x)
        parent[node] = node
        # the squares of the row before and the one to the left: 8-connected
        for dz, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
            nz, nx = int(z) + dz, int(x) + dx
            if 0 <= nz and 0 <= nx < width and has_metal[nz, nx]:
                parent[find(nz * width + nx)] = find(node)
    groups: dict[int, list[tuple[int, int]]] = {}
    for node in parent:
        groups.setdefault(find(node), []).append(divmod(node, width))
    spots = []
    for squares in groups.values():
        zs = [z for z, _ in squares]
        xs = [x for _, x in squares]
        spots.append(
            {
                # the middle of the box around the squares' centres
                "x": (min(xs) + max(xs)) / 2 * METAL_SQUARE + METAL_SQUARE / 2,
                "z": (min(zs) + max(zs)) / 2 * METAL_SQUARE + METAL_SQUARE / 2,
                "squares": len(squares),
                "metal": float(sum(int(values[z, x]) for z, x in squares)) / 255 * max_metal,
            }
        )
    return sorted(spots, key=lambda spot: (spot["z"], spot["x"]))


def archive_name(map_name: str) -> str:
    """The file name pr-downloader gives a map's archive: ``Supreme Isthmus v2.1`` is
    ``supreme_isthmus_v2.1.sd7``."""
    return map_name.lower().replace(" ", "_") + ".sd7"


def archive_files(archive: Path, pattern: str) -> bytes:
    """The content of the files of a 7z archive whose path matches `pattern`."""
    return subprocess.run(
        ["7z", "e", "-so", "-r", "-i!" + pattern, str(archive)],
        check=True,
        capture_output=True,
    ).stdout


#: The files a map lists its metal spots in, read by the map's or the game's gadgets.
LAYOUT_FILES = ("mapconfig/map_resource_spot_layout.lua", "mapconfig/map_metal_layout.lua")
_LAYOUT_SPOT = re.compile(r"x\s*=\s*([0-9.]+)\s*,\s*z\s*=\s*([0-9.]+)\s*,\s*metal\s*=\s*([0-9.]+)")
#: The metal a layout's spot gets per square: its ``metal`` times this (the gadgets'
#: ``metalFactor``), on 21 squares.
LAYOUT_METAL_FACTOR = 0.43 * 9 / 21
LAYOUT_SQUARES = 21


def layout_spots(text: str) -> list[dict]:
    """The metal spots of a map's layout file: the middle of the metal-map square of each
    listed place, as the gadgets place them. Sorted by z, then x."""
    spots = []
    for x, z, metal in _LAYOUT_SPOT.findall(text):
        spots.append(
            {
                "x": (float(x) // METAL_SQUARE) * METAL_SQUARE + METAL_SQUARE / 2,
                "z": (float(z) // METAL_SQUARE) * METAL_SQUARE + METAL_SQUARE / 2,
                "squares": LAYOUT_SQUARES,
                "metal": float(metal) * LAYOUT_METAL_FACTOR * LAYOUT_SQUARES,
            }
        )
    return sorted(spots, key=lambda spot: (spot["z"], spot["x"]))


def max_metal_of(mapinfo: str) -> float:
    """The ``maxMetal`` of a map's ``mapinfo.lua``: the metal of a square of value 255
    (1.0 when it is not given)."""
    found = re.search(r"\bmaxmetal\s*=\s*([0-9.]+)", mapinfo, flags=re.IGNORECASE)
    return float(found[1]) if found else 1.0


def map_metal_spots(map_name: str, maps_dir: Path) -> pl.DataFrame:
    """The metal spots of an installed map (`SPOT_SCHEMA`), read from its archive in
    `maps_dir` (``<data dir>/bar/maps``): from its layout file if it has one, else from its
    metal map. Needs ``7z``."""
    archive = maps_dir / archive_name(map_name)
    if not archive.is_file():
        raise FileNotFoundError(f"{archive} is not there (see `reason8 headless setup`)")
    spots: list[dict] = []
    for layout in LAYOUT_FILES:
        spots = spots or layout_spots(
            archive_files(archive, layout).decode("utf-8", errors="replace")
        )
    if not spots:
        metal_map = read_smf_metal_map(archive_files(archive, "maps/*.smf"))
        mapinfo = archive_files(archive, "mapinfo.lua").decode("utf-8", errors="replace")
        spots = metal_spots(metal_map, max_metal_of(mapinfo))
    return pl.DataFrame(
        [{"map": map_name, "spot": index, **spot} for index, spot in enumerate(spots)],
        schema=SPOT_SCHEMA,
    )


def maps_metal_spots(map_names: Iterable[str], maps_dir: Path) -> pl.DataFrame:
    """The metal spots of several installed maps."""
    frames = [map_metal_spots(name, maps_dir) for name in sorted(set(map_names))]
    return pl.concat(frames) if frames else pl.DataFrame(schema=SPOT_SCHEMA)
