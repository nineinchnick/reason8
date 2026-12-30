"""What part each unit type plays in a fight: a class per unit type, from the unit files.

The army is most of what players command, and what an order means depends on what it went
to: a scout is sent to look, a raider to the enemy's economy, artillery to stand back. The
unit files say enough to tell them apart (`unit_class`):

``commander``
    ``customparams.iscommander``.
``builder``, ``factory``
    A unit with build power (``workertime``): a structure with a build list is a factory,
    everything else that builds (construction units, turrets, resurrection bots) a builder.
``defence``
    A structure with a weapon (towers, anti-air, mines); ``detail`` is ``aa`` for those whose
    unit group is anti-air.
``structure``
    Any other structure (economy, radar, walls, storage).
``air``
    A unit that flies; ``detail`` is ``transport`` (it carries units), ``scout`` (no
    weapon), ``fighter`` (anti-air), ``bomber`` (drops bombs or torpedoes) or ``gunship``.
``naval``
    A unit whose movement class is a boat or a submarine (hovercraft are not); ``detail`` is
    ``aa`` for armed ships whose unit group is anti-air.
``scout``
    A ground unit of the ``SCOUT`` categories.
``support``
    A ground unit without a weapon (radar and jammer units, spies).
``antiair``
    A ground unit of the anti-air unit groups.
``artillery``
    A ground unit whose longest weapon reaches `ARTILLERY_RANGE` or more.
``raider``
    A ground unit at least `RAIDER_SPEED` fast.
``assault``
    Every other ground unit with a weapon: the main army.

Weapon counts and ranges exclude dummy weapons, melee weapons and missile interceptors.

The classes are taken from the newest game version of the games, and from older ones for
the types it no longer has; names are today's (`reason8.game.versions.current_unit_name`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import polars as pl

from reason8.game.unitdefs import UnitDef, game_unit_defs
from reason8.game.versions import current_unit_name

COMMANDER, BUILDER, FACTORY = "commander", "builder", "factory"
DEFENCE, STRUCTURE = "defence", "structure"
AIR, NAVAL = "air", "naval"
SCOUT, SUPPORT, ANTIAIR, ARTILLERY, RAIDER, ASSAULT = (
    "scout",
    "support",
    "antiair",
    "artillery",
    "raider",
    "assault",
)
OTHER = "other"
CLASSES = (
    COMMANDER,
    BUILDER,
    FACTORY,
    SCOUT,
    RAIDER,
    ASSAULT,
    ARTILLERY,
    ANTIAIR,
    SUPPORT,
    AIR,
    NAVAL,
    DEFENCE,
    STRUCTURE,
    OTHER,
)
#: The classes of the army: mobile units that fight and do not build.
ARMY = (SCOUT, RAIDER, ASSAULT, ARTILLERY, ANTIAIR, SUPPORT, AIR, NAVAL)
#: The classes of the economy a raid goes for: everything that builds or makes resources.
ECONOMY = (BUILDER, FACTORY, STRUCTURE)

#: A ground unit whose longest weapon reaches this far stands back from the fight (map
#: units): Arm's Shellshocker (710), Core's Lasher (715) and up.
ARTILLERY_RANGE = 700
#: A ground unit at least this fast raids (elmos per second): Pawn (87), Grunt (81), the
#: light vehicles; Hammer (46), Stumpy (76) and Thud (45) are below.
RAIDER_SPEED = 80
_AA_GROUPS = ("aa",)
_BOMBS = ("AircraftBomb", "TorpedoLauncher")

SCHEMA = {
    "unit_def": pl.String,
    "class": pl.String,
    "detail": pl.String,
    "metal": pl.Float32,
    "health": pl.Float32,
    "speed": pl.Float32,
    "range": pl.Float32,
    "sight": pl.Float32,
    "moves": pl.Boolean,
    "extractor": pl.Boolean,
}


def _weapons(unit: UnitDef) -> list[Mapping]:
    """Exclude aiming and range dummies, melee weapons and missile interceptors."""
    defs = unit.fields.get("weapondefs")
    if not isinstance(defs, Mapping):
        return []
    found = []
    for name, weapon in defs.items():
        if not isinstance(weapon, Mapping):
            continue
        if "bogus" in str(name).lower() or "dummy" in str(name).lower():
            continue
        if weapon.get("weapontype") == "Melee":
            continue
        if _is_interceptor(weapon):
            continue
        found.append(weapon)
    return found


def reaches_whole_map(unit: UnitDef) -> bool:
    """Whether one of the unit's weapons strikes anywhere on the map: a Juno
    (``customparams.junotype`` "base") or a strategic missile that anti-nukes can
    intercept (``customparams.nuclear`` and ``targetable``). Nuclear damage alone would
    take in the short-range tactical launcher, stockpiling alone EMP and other local
    weapons."""
    for weapon in _weapons(unit):
        custom = weapon.get("customparams")
        custom = custom if isinstance(custom, Mapping) else {}
        if custom.get("junotype") == "base":
            return True
        if _is_set(custom.get("nuclear")) and _is_set(weapon.get("targetable")):
            return True
    return False


def _is_interceptor(weapon: Mapping) -> bool:
    return _is_set(weapon.get("interceptor"))


def _is_set(flag) -> bool:
    """A flag of a unit file as Lua writes it: a boolean, a number or a numeral."""
    if isinstance(flag, bool):
        return flag
    if isinstance(flag, int | float):
        return int(flag) != 0
    if isinstance(flag, str):
        try:
            return int(flag, 0) != 0
        except ValueError:
            return False
    return False


def _range(weapons: Iterable[Mapping]) -> float:
    ranges = [weapon.get("range") for weapon in weapons]
    return max((float(r) for r in ranges if isinstance(r, int | float)), default=0.0)


def is_antiair(kind: str, detail: str | None) -> bool:
    """Whether a classified unit is anti-air: ground AA, fighters, AA ships or AA defences."""
    return kind == ANTIAIR or detail in ("aa", "fighter")


def unit_class(unit: UnitDef) -> tuple[str, str | None]:
    """The class of a unit type and, for defences, aircraft and ships, its detail."""
    weapons = _weapons(unit)
    group = str(unit.custom.get("unitgroup") or "")
    if unit.custom.get("iscommander"):
        return COMMANDER, None
    if unit.number("workertime") > 0:
        return (FACTORY if unit.is_static and unit.build_options else BUILDER), None
    if unit.is_static:
        if weapons:
            return DEFENCE, ("aa" if group in _AA_GROUPS else None)
        return STRUCTURE, None
    if unit.fields.get("canfly"):
        if unit.number("transportcapacity") > 0:
            return AIR, "transport"
        if not weapons:
            return AIR, "scout"
        if group in _AA_GROUPS:
            return AIR, "fighter"
        if any(weapon.get("weapontype") in _BOMBS for weapon in weapons):
            return AIR, "bomber"
        return AIR, "gunship"
    movement = str(unit.fields.get("movementclass") or "").upper()
    if movement.startswith(("BOAT", "UBOAT")):
        return NAVAL, ("aa" if weapons and group in _AA_GROUPS else None)
    if "SCOUT" in str(unit.fields.get("category") or "").upper():
        return SCOUT, None
    if not weapons:
        return SUPPORT, None
    if group in _AA_GROUPS:
        return ANTIAIR, None
    if _range(weapons) >= ARTILLERY_RANGE:
        return ARTILLERY, None
    if unit.number("speed") >= RAIDER_SPEED:
        return RAIDER, None
    return ASSAULT, None


def class_rows(unit_defs: Mapping[str, UnitDef]) -> list[dict]:
    rows = []
    for name, unit in unit_defs.items():
        kind, detail = unit_class(unit)
        rows.append(
            {
                "unit_def": current_unit_name(name),
                "class": kind,
                "detail": detail,
                "metal": unit.number("metalcost") or unit.number("buildcostmetal"),
                "health": unit.number("health") or unit.number("maxdamage"),
                "speed": unit.number("speed") or unit.number("maxvelocity"),
                "range": _range(_weapons(unit)),
                "sight": unit.number("sightdistance"),
                "moves": not unit.is_static,
                "extractor": unit.number("extractsmetal") > 0,
            }
        )
    return rows


def unit_classes(
    games: Iterable[str], content_dir: Path, wanted: Iterable[str] = ()
) -> pl.DataFrame:
    """The class of every unit type of `games` (game versions), newest version first: an
    older version adds only the types the newer ones lack. Stops early once every name of
    `wanted` (today's names) is known; names that no version has get ``other``."""
    wanted = set(wanted)
    found: dict[str, dict] = {}
    for game in sorted(set(games), reverse=True):
        for row in class_rows(game_unit_defs(content_dir, game)):
            found.setdefault(row["unit_def"], row)
        if wanted and wanted <= found.keys():
            break
    for name in sorted(wanted - found.keys()):
        found[name] = {"unit_def": name, "class": OTHER, "moves": True, "extractor": False}
    return pl.DataFrame(list(found.values()), schema=SCHEMA).sort("unit_def")
