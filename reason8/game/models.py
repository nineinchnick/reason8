"""What the engine takes from a unit's model: its radius and where its middle lies from
its base, from the header of its ``.s3o`` file (``objects3d/``).

The engine decides whether a unit is under water from them (``CSolidObject``): its
middle plus its radius below the water, which is at height 0. A unit whose file sets
``waterline`` or ``floater`` floats, its base ``waterline`` under the surface where the
ground is deeper.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Iterator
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
    radius, (_, middle, _) = _read_s3o_header(data)
    return radius, middle


def read_s3o_middle(data: bytes) -> tuple[float, float, float]:
    """The middle of an ``.s3o`` model from its base: to its side, up and forward."""
    return _read_s3o_header(data)[1]


def unit_middles(
    data_dir: Path, game: str, units: Iterable[UnitDef]
) -> dict[str, tuple[float, float, float]]:
    """The middle (`read_s3o_middle`) of each of `units` of the installed game version
    `game` whose model is an ``.s3o`` file of the game."""
    return {unit.name: read_s3o_middle(data) for unit, data in _unit_models(data_dir, game, units)}


def unit_shapes(data_dir: Path, game: str, units: Iterable[UnitDef]) -> dict[str, Shape]:
    """The shape of each of `units` of the installed game version `game` whose model is
    an ``.s3o`` file of the game."""
    shapes = {}
    for unit, data in _unit_models(data_dir, game, units):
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


def _read_s3o_header(data: bytes) -> tuple[float, tuple[float, float, float]]:
    magic, _, radius, _, *middle = S3O_HEADER.unpack_from(data)
    if magic != S3O_MAGIC:
        raise ValueError(f"not an s3o model (magic {magic!r})")
    side, up, forward = middle
    return radius, (side, up, forward)


def _unit_models(
    data_dir: Path, game: str, units: Iterable[UnitDef]
) -> Iterator[tuple[UnitDef, bytes]]:
    raw_models = read_package(data_dir, find_game_package(data_dir, game), MODELS_PREFIX)
    models: dict[str, bytes] = {}
    original_names: dict[str, str] = {}
    for name, content in raw_models.items():
        lowered = name.lower()
        if lowered in original_names:
            raise ValueError(
                f"case collision in {MODELS_PREFIX}: {original_names[lowered]!r} and {name!r}"
            )
        original_names[lowered] = name
        models[lowered] = content
    for unit in units:
        model = str(unit.fields.get("objectname") or "").lower()
        if model.endswith(".s3o") and model in models:
            yield unit, models[model]
