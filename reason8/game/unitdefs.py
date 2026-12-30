"""What the game's unit files say about each unit: enough to tell BARb how to build it.

BAR defines every unit in a Lua file under ``units/`` of the game archive, returning a
table of unit definitions: ``return { armsolar = { energystorage = 50, ...,
customparams = {...} } }``. This module evaluates those files with the sandboxed Lua 5.1
loader in `reason8.lua` and keeps, per unit, the fields that say what kind of structure
it is and what a factory can make.

BARb's scripts create a build task with one of a few task types (``Task::BuildType`` in
its ``task.as``); `build_task()` maps a structure to the one that builds it, the way
CircuitAI sorts unit definitions: extractors, factories, construction turrets, weapons,
converters, energy, storage, radar and sonar. Anything else (walls, mines, jammers) has no
task a script can create.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reason8.game.package import find_game_package, game_packages, read_package
from reason8.lua import (
    LuaError,
    LuaRuntimeError,
    LuaSyntaxError,
    decode_lua_bytes,
    load_lua_table,
)

UNITS_PREFIX = "units/"
RUNTIME_GLOBALS = frozenset(
    {
        "Spring",
        "VFS",
        "BAR",
        "Script",
        "UnitDefs",
        "Game",
        "pairs",
        "ipairs",
        "table",
        "math",
        "string",
        "next",
        "type",
        "tonumber",
        "tostring",
        "unpack",
        "select",
    }
)

__all__ = [
    "UNITS_PREFIX",
    "RUNTIME_GLOBALS",
    "LuaError",
    "LuaRuntimeError",
    "LuaSyntaxError",
    "UnitDef",
    "build_task",
    "game_unit_defs",
    "parse_unit_file",
    "read_unit_defs",
    "unit_files_sha256",
]


def parse_unit_file(text: str, *, source: str | None = None) -> dict[str, dict]:
    """The unit tables of one ``units/**/*.lua`` file, by normalized unit name."""
    units = load_lua_table(text, source=source)
    if not isinstance(units, dict):
        raise LuaSyntaxError(_with_source(source, "the file does not return a table of units"))
    parsed: dict[str, dict] = {}
    original_names: dict[str, str] = {}
    for name, unit in units.items():
        if not isinstance(name, str) or not name:
            raise LuaSyntaxError(
                _with_source(source, f"unit name must be a non-empty string, got {name!r}")
            )
        if not isinstance(unit, dict):
            raise LuaSyntaxError(
                _with_source(source, f"unit {name!r} must be a table, got {type(unit).__name__}")
            )
        normalized = name.lower()
        if normalized in parsed:
            raise LuaSyntaxError(
                _with_source(
                    source,
                    f"duplicate unit definition {normalized!r} "
                    f"({original_names[normalized]!r} and {name!r})",
                )
            )
        original_names[normalized] = name
        parsed[normalized] = unit
    return parsed


@dataclass(frozen=True)
class UnitDef:
    name: str
    fields: Mapping[str, Any] = field(repr=False)

    def number(self, key: str) -> float:
        value = self.fields.get(key)
        if value is None:
            return 0.0
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{self.name}.{key} is not a finite number: {value!r}")
        return float(value)

    @property
    def custom(self) -> Mapping[str, Any]:
        custom = self.fields.get("customparams")
        return custom if isinstance(custom, Mapping) else {}

    @property
    def is_static(self) -> bool:
        return self.number("speed") <= 0 and self.number("maxvelocity") <= 0

    @property
    def build_options(self) -> list[str]:
        options = self.fields.get("buildoptions")
        if isinstance(options, Mapping):
            options = [value for _, value in sorted(options.items(), key=_mapping_key_order)]
        return [option.lower() for option in options or [] if isinstance(option, str)]

    @property
    def has_weapons(self) -> bool:
        return bool(self.fields.get("weapons") or self.fields.get("weapondefs"))


def build_task(unit: UnitDef) -> str | None:
    """The kind of structure this is by the BARb task type that would build it (``mex``,
    ``factory``, ``energy``, ...), or None for a mobile unit or a structure no script task
    can build. ``reason8 bot check`` tells the model's answers apart by it."""
    if not unit.is_static:
        return None
    if unit.number("extractsmetal") > 0:
        return "mex"
    if unit.build_options:
        return "factory"
    if unit.number("workertime") > 0:
        return "nano"
    if unit.has_weapons:
        return "defence"
    if unit.custom.get("energyconv_capacity"):
        return "convert"
    produces_energy = (
        unit.number("energymake") > 0
        or unit.number("windgenerator") > 0
        or unit.number("tidalgenerator") > 0
        or unit.number("energyupkeep") < 0
        or unit.custom.get("solar")
    )
    if produces_energy:
        return "energy"
    if unit.number("metalstorage") >= 500 or unit.number("energystorage") >= 500:
        return "store"
    if unit.number("radardistance") > 0:
        return "radar"
    if unit.number("sonardistance") > 0:
        return "sonar"
    return None


def read_unit_defs(files: Mapping[str, bytes]) -> dict[str, UnitDef]:
    """Unit definitions out of the files of the game's ``units/`` folder. Files that
    read engine or standard-library globals (`RUNTIME_GLOBALS`) are skipped; syntax
    errors, global writes, unknown globals, duplicate unit names, non-finite numbers,
    and non-table returns raise `LuaError` with the file path."""
    units: dict[str, UnitDef] = {}
    sources: dict[str, str] = {}
    for path, content in sorted(files.items()):
        if not path.lower().endswith(".lua"):
            continue
        text = decode_lua_bytes(content, source=path)
        try:
            parsed = parse_unit_file(text, source=path)
        except LuaRuntimeError as error:
            if error.global_access == "read" and error.global_name in RUNTIME_GLOBALS:
                continue
            raise
        for name, fields in parsed.items():
            if name in units:
                raise LuaSyntaxError(
                    f"{path}: duplicate unit definition {name!r} "
                    f"(already defined in {sources[name]})"
                )
            units[name] = UnitDef(name, fields)
            sources[name] = path
    return units


def game_unit_defs(data_dir: Path, game: str) -> dict[str, UnitDef]:
    """The unit definitions of an installed game version."""
    package = find_game_package(data_dir, game)
    return read_unit_defs(read_package(data_dir, package, UNITS_PREFIX))


def unit_files_sha256(content: Path, games: set[str]) -> str:
    packages = game_packages(content, games)
    digest = hashlib.sha256()
    for game, package in sorted(packages.items()):
        files = read_package(content, package, UNITS_PREFIX)
        for name, contents in sorted(files.items()):
            if name.lower().endswith(".lua"):
                digest.update(json.dumps([game, name]).encode())
                digest.update(hashlib.sha256(contents).digest())
    return digest.hexdigest()


def _mapping_key_order(item: tuple[Any, Any]) -> tuple[int, Any]:
    key = item[0]
    if type(key) is int:
        return (0, key)
    return (1, str(key))


def _with_source(source: str | None, message: str) -> str:
    return f"{source}: {message}" if source else message
