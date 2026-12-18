"""What the engine takes from a unit's model: its radius and the height of its middle
above its base, from the header of its ``.s3o`` file (``objects3d/``).

The engine decides whether a unit is under water from them (``CSolidObject``): its
middle plus its radius below the water, which is at height 0. A unit whose file sets
``waterline`` or ``floater`` floats, its base ``waterline`` under the surface where the
ground is deeper.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from reason8.game.package import find_game_package, read_package
from reason8.game.unitdefs import UnitDef

MODELS_PREFIX = "objects3d/"
#: The start of an ``.s3o`` header: magic, version, radius, height, middle x, y, z.
S3O_HEADER = struct.Struct("<12si5f")
S3O_MAGIC = b"Spring unit\0"


@dataclass(frozen=True)
class Shape:
    radius: float
    middle: float  # the middle's height above the base
    waterline: float | None  # how deep it floats; None: it stands on the ground


def read_s3o_shape(data: bytes) -> tuple[float, float]:
    """The radius and the middle's height of an ``.s3o`` model."""
    magic, _, radius, _, _, middle, _ = S3O_HEADER.unpack_from(data)
    if magic != S3O_MAGIC:
        raise ValueError(f"not an s3o model (magic {magic!r})")
    return radius, middle


def unit_shapes(data_dir: Path, game: str, units: Iterable[UnitDef]) -> dict[str, Shape]:
    """The shape of each of `units` of the installed game version `game` whose model is
    an ``.s3o`` file of the game."""
    models = read_package(data_dir, find_game_package(data_dir, game), MODELS_PREFIX)
    shapes = {}
    for unit in units:
        model = str(unit.fields.get("objectname") or "").lower()
        data = models.get(model)
        if data is None:
            continue
        radius, middle = read_s3o_shape(data)
        floats = unit.fields.get("floater") is True or "waterline" in unit.fields
        waterline = unit.number("waterline") if floats else None
        shapes[unit.name] = Shape(radius, middle, waterline)
    return shapes


def under_water(shape: Shape, ground: float) -> bool:
    """Whether a unit of `shape` with its base on ground of height `ground`, or floating
    on water over it, is under water as the engine decides it."""
    base = max(ground, -shape.waterline) if shape.waterline is not None else ground
    return base + shape.middle + shape.radius < 0
