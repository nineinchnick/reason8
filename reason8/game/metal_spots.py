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

import fnmatch
import math
import struct
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.lua import decode_lua_bytes, load_lua_table

#: Map units per square of the metal map (``Game.metalMapSquareSize``).
METAL_SQUARE = 16
SMF_MAGIC = b"spring map file\x00"
#: The header of a map file after its magic: version, map id, size in squares of 8 map
#: units (x, z), square size, texels per square, tile size, lowest and highest height,
#: and the offsets of the height map, type map, tiles, minimap, metal map and features.
_SMF_HEADER = struct.Struct("<iiiiiiiffiiiiiii")
SMF_HEADER_END = len(SMF_MAGIC) + _SMF_HEADER.size
_FLOAT32_MAX = float(np.finfo(np.float32).max)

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
    squares_x, squares_z = fields[2], fields[3]
    lowest, highest = fields[7], fields[8]
    height_offset, metal_offset = fields[9], fields[13]
    if squares_x <= 0 or squares_z <= 0:
        raise ValueError(f"invalid SMF map size: {squares_x}x{squares_z}")
    if height_offset < 0 or metal_offset < 0:
        raise ValueError(f"negative SMF offset: height={height_offset}, metal={metal_offset}")
    if not (math.isfinite(lowest) and math.isfinite(highest)):
        raise ValueError(f"non-finite SMF height range: {lowest}, {highest}")
    return SmfHeader(
        squares_x=squares_x,
        squares_z=squares_z,
        lowest=lowest,
        highest=highest,
        height_offset=height_offset,
        metal_offset=metal_offset,
    )


def read_smf_metal_map(data: bytes) -> MetalMap:
    """The metal map of a map file (``.smf``)."""
    header = read_smf_header(data)
    if header.squares_x % 2 != 0 or header.squares_z % 2 != 0:
        raise ValueError(
            f"SMF map size must be even for metal map: {header.squares_x}x{header.squares_z}"
        )
    width, height = header.squares_x // 2, header.squares_z // 2
    byte_count = width * height
    if header.metal_offset < SMF_HEADER_END:
        raise ValueError(
            f"SMF metal offset {header.metal_offset} overlaps header ({SMF_HEADER_END} bytes)"
        )
    if header.metal_offset + byte_count > len(data):
        raise ValueError(
            f"truncated SMF metal map: need {header.metal_offset + byte_count} bytes, "
            f"have {len(data)}"
        )
    values = np.frombuffer(data, dtype=np.uint8, count=byte_count, offset=header.metal_offset)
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


def archive_files(archive: Path, pattern: str) -> bytes | None:
    """The content of the single file in a 7z archive matching `pattern` segment-by-segment.

    Returns ``None`` when no member matches, and raises `ValueError` when multiple members
    match `pattern`.
    """
    pattern_parts = _split_archive_path(pattern)
    if not pattern_parts:
        raise ValueError("archive pattern must not be empty")
    listing = subprocess.run(
        ["7z", "l", "-slt", "--", str(archive)],
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
    ).stdout
    matches = [
        member
        for member in _parse_7z_listing_files(listing)
        if _archive_path_matches(member, pattern_parts)
    ]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(
            f"{archive}: pattern {pattern!r} matched multiple archive members: {', '.join(matches)}"
        )
    return subprocess.run(
        ["7z", "e", "-so", "-spd", "--", str(archive), matches[0]],
        check=True,
        capture_output=True,
    ).stdout


#: The files a map lists its metal spots in, read by the map's or the game's gadgets.
LAYOUT_FILES = ("mapconfig/map_resource_spot_layout.lua", "mapconfig/map_metal_layout.lua")
#: The metal a layout's spot gets per square: its ``metal`` times this (the gadgets'
#: ``metalFactor``), on 21 squares.
LAYOUT_METAL_FACTOR = 0.43 * 9 / 21
LAYOUT_SQUARES = 21


def layout_spots(text: str, *, source: str | None = None) -> list[dict]:
    """The metal spots of a map's layout file: the middle of the metal-map square of each
    listed place, as the gadgets place them. Sorted by z, then x."""
    table = load_lua_table(text, source=source)
    if isinstance(table, list):
        raw_spots: Any = table
    elif not table:
        return []
    else:
        raw_spots = _lookup_ci(table, "spots", source=source)
        if raw_spots is None:
            raise ValueError(_with_source(source, "layout table has no 'spots' entry"))
        if raw_spots == {}:
            return []
        if not isinstance(raw_spots, list):
            raise ValueError(_with_source(source, "layout 'spots' entry must be a list"))

    spots = []
    for index, entry in enumerate(raw_spots, start=1):
        if not isinstance(entry, Mapping):
            raise ValueError(_with_source(source, f"layout spot {index} must be a table"))
        spot_source = f"{source} (spot {index})" if source else f"layout spot {index}"
        x = _require_number(entry, "x", spot_index=index, source=source, lookup_source=spot_source)
        z = _require_number(entry, "z", spot_index=index, source=source, lookup_source=spot_source)
        metal = _require_number(
            entry, "metal", spot_index=index, source=source, lookup_source=spot_source
        )
        scaled_metal = metal * LAYOUT_METAL_FACTOR * LAYOUT_SQUARES
        if not math.isfinite(scaled_metal) or abs(scaled_metal) > _FLOAT32_MAX:
            message = f"layout spot {index} scaled metal {scaled_metal!r} exceeds Float32 range"
            raise ValueError(_with_source(source, message))
        spots.append(
            {
                "x": (x // METAL_SQUARE) * METAL_SQUARE + METAL_SQUARE / 2,
                "z": (z // METAL_SQUARE) * METAL_SQUARE + METAL_SQUARE / 2,
                "squares": LAYOUT_SQUARES,
                "metal": scaled_metal,
            }
        )
    return sorted(spots, key=lambda spot: (spot["z"], spot["x"]))


def parse_mapinfo(mapinfo: str, *, source: str | None = None) -> Mapping[Any, Any]:
    """Parse ``mapinfo.lua`` text once into its returned table (empty dict when empty)."""
    if not mapinfo:
        return {}
    table = load_lua_table(mapinfo, allow_stdlib=True, vfs_stub=True, source=source)
    if not isinstance(table, Mapping):
        raise ValueError(_with_source(source, "mapinfo did not return a table"))
    return table


def mapinfo_number(
    mapinfo: str | Mapping[Any, Any],
    key: str,
    default: float,
    *,
    section: str | None = None,
    source: str | None = None,
) -> float:
    """Read a numeric field (optionally inside `section`) from ``mapinfo.lua`` text or a
    pre-parsed table from `parse_mapinfo`.

    Returns `default` when `mapinfo` is empty or the key (or its section) is absent.
    Raises `ValueError` on malformed Lua, ambiguous case-insensitive keys, or non-numeric,
    boolean, or non-finite values.
    """
    table = parse_mapinfo(mapinfo, source=source) if isinstance(mapinfo, str) else mapinfo
    if not table:
        return default
    target: Mapping[Any, Any] = table
    if section is not None:
        found_section = _lookup_ci(table, section, source=source)
        if found_section is None:
            return default
        if not isinstance(found_section, Mapping):
            raise ValueError(_with_source(source, f"mapinfo section {section!r} is not a table"))
        target = found_section
    value = _lookup_ci(target, key, source=source)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(
            _with_source(source, f"mapinfo field {key!r} must be a finite number, got {value!r}")
        )
    return float(value)


def max_metal_of(mapinfo: str, *, source: str | None = None) -> float:
    """The ``maxMetal`` of a map's ``mapinfo.lua``: the metal of a square of value 255
    (1.0 when it is not given)."""
    return mapinfo_number(mapinfo, "maxmetal", 1.0, source=source)


def map_metal_spots(map_name: str, maps_dir: Path) -> pl.DataFrame:
    """The metal spots of an installed map (`SPOT_SCHEMA`), read from its archive in
    `maps_dir` (``<data dir>/bar/maps``): from its layout file if it has one, else from its
    metal map. Needs ``7z``."""
    archive = maps_dir / archive_name(map_name)
    if not archive.is_file():
        raise FileNotFoundError(f"{archive} is not there (see `reason8 headless setup`)")
    spots: list[dict] | None = None
    for layout in LAYOUT_FILES:
        raw_layout = archive_files(archive, layout)
        if raw_layout is None:
            continue
        layout_source = f"{archive.name}:{layout}"
        spots = layout_spots(
            decode_lua_bytes(raw_layout, source=layout_source), source=layout_source
        )
        if not spots:
            raise ValueError(f"{layout_source}: layout file contains no metal spots")
        break
    if spots is None:
        smf_data = archive_files(archive, "maps/*.smf")
        if smf_data is None:
            raise FileNotFoundError(f"{archive}: missing maps/*.smf")
        raw_mapinfo = archive_files(archive, "mapinfo.lua")
        if raw_mapinfo is None:
            raise FileNotFoundError(f"{archive}: missing mapinfo.lua")
        metal_map = read_smf_metal_map(smf_data)
        mapinfo_source = f"{archive.name}:mapinfo.lua"
        mapinfo = decode_lua_bytes(raw_mapinfo, source=mapinfo_source)
        spots = metal_spots(metal_map, max_metal_of(mapinfo, source=mapinfo_source))
    return pl.DataFrame(
        [{"map": map_name, "spot": index, **spot} for index, spot in enumerate(spots)],
        schema=SPOT_SCHEMA,
    )


def maps_metal_spots(map_names: Iterable[str], maps_dir: Path) -> pl.DataFrame:
    """The metal spots of several installed maps."""
    frames = [map_metal_spots(name, maps_dir) for name in sorted(set(map_names))]
    return pl.concat(frames) if frames else pl.DataFrame(schema=SPOT_SCHEMA)


def _split_archive_path(path: str) -> tuple[str, ...]:
    normalized = path.replace("\\", "/")
    return tuple(part for part in normalized.split("/") if part and part != ".")


def _archive_path_matches(member: str, pattern_parts: tuple[str, ...]) -> bool:
    member_parts = _split_archive_path(member)
    if len(member_parts) != len(pattern_parts):
        return False
    return all(
        fnmatch.fnmatchcase(part.lower(), pattern.lower())
        for part, pattern in zip(member_parts, pattern_parts, strict=True)
    )


def _parse_7z_listing_files(listing: str) -> list[str]:
    files: list[str] = []
    in_entries = False
    block: dict[str, str] = {}

    def flush() -> None:
        if not block:
            return
        path = block.get("Path")
        is_dir = block.get("Folder") == "+" or "D" in block.get("Attributes", "").split(" ", 1)[0]
        if path and not is_dir:
            files.append(path)
        block.clear()

    for line in listing.splitlines():
        if not in_entries:
            if line.strip() == "----------":
                in_entries = True
            continue
        if not line.strip():
            flush()
            continue
        key, sep, value = line.partition(" = ")
        if sep:
            block[key.strip()] = value
    flush()
    return files


def _lookup_ci(table: Mapping[Any, Any], key: str, *, source: str | None = None) -> Any:
    target = key.lower()
    matches = [
        (candidate, value)
        for candidate, value in table.items()
        if isinstance(candidate, str) and candidate.lower() == target
    ]
    if not matches:
        return None
    if len(matches) > 1:
        names = ", ".join(repr(name) for name, _ in sorted(matches, key=lambda item: item[0]))
        raise ValueError(
            _with_source(source, f"ambiguous case-insensitive keys for {key!r}: {names}")
        )
    return matches[0][1]


def _require_number(
    entry: Mapping[Any, Any],
    key: str,
    *,
    spot_index: int,
    source: str | None,
    lookup_source: str,
) -> float:
    value = _lookup_ci(entry, key, source=lookup_source)
    if (
        value is None
        or isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        message = f"layout spot {spot_index} field {key!r} must be a finite number, got {value!r}"
        raise ValueError(_with_source(source, message))
    return float(value)


def _with_source(source: str | None, message: str) -> str:
    return f"{source}: {message}" if source else message
