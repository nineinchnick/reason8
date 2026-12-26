"""Game versions, balance patches and the version policy.

Evidence in docs/research/game-versions.md, decision in ADR 0009 (docs/decisions/).

A game version looks like ``Beyond All Reason test-32018-ad135b9``. Games are released from
the `stable` branch of Beyond-All-Reason: the number is the commit count of that branch at
the release, so it only grows, and the hash is the release commit. We call the number the
*build* and order versions by it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date

VERSION_PATTERN = re.compile(r"^Beyond All Reason test-(\d+)-([0-9a-f]{7,40})$")


def build_number(game_version: str | None) -> int | None:
    """Build of a released game version, e.g. 32018 for ``Beyond All Reason test-32018-ad135b9``.

    ``None`` for anything else: a missing version or a pull-request build
    (``Beyond All Reason pr-9493-...``), which is not a release and has no place in the order.
    """
    match = VERSION_PATTERN.match(game_version or "")
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class BalancePatch:
    """A balance change to the base game, for all factions.

    `changes_openings` marks patches that touch the cost, build time or build power of what
    players order in the first minutes: first-tier economy, factories, constructors,
    construction turrets and the main first-tier combat units. It is a reading of the patch
    notes, not a measurement.
    """

    first_build: int
    released: date
    name: str
    pull_request: int  # in beyond-all-reason/Beyond-All-Reason
    changes_openings: bool
    summary: str


# Balance patches since mid-2025, oldest first. `first_build` is the first release whose
# history contains the patch's merge commit. Add new patches at the end (see the retraining
# routine in docs/research/game-versions.md).
BALANCE_PATCHES = (
    BalancePatch(
        28407,
        date(2025, 7, 24),
        "July 2025 balance patch",
        5543,
        True,
        "T1 factories cheaper with more build power, commander makes more energy",
    ),
    BalancePatch(
        28548, date(2025, 8, 30), "August 2025 balance patch", 5736, False, "aircraft, T2 units"
    ),
    BalancePatch(
        29241,
        date(2026, 1, 8),
        "Season 3",
        6583,
        True,
        "T1 aircraft plants and hovercraft platforms cheaper, construction turrets dearer, "
        "T2 factories cheaper with twice the build power, smaller and cheaper fusions",
    ),
    BalancePatch(
        29251, date(2026, 1, 10), "Shield rework", 6625, False, "shields block projectiles"
    ),
    BalancePatch(
        29466,
        date(2026, 2, 16),
        "February balance patch",
        6801,
        False,
        "radars, mines, T2 units, idle auto-heal",
    ),
    BalancePatch(
        30051,
        date(2026, 5, 4),
        "Brake rate and sight distance",
        7542,
        False,
        "minimum brake rate and sight distance for vehicles and bots",
    ),
    BalancePatch(
        30236,
        date(2026, 5, 29),
        "May balance patch",
        7620,
        True,
        "T1 bot constructors tougher, T1 tanks and Rover take longer to build",
    ),
    BalancePatch(30299, date(2026, 6, 5), "Commando patch", 7853, False, "Commando"),
    BalancePatch(
        30755,
        date(2026, 7, 23),
        "July balance patch",
        8333,
        True,
        "T1 tanks and Rover take longer to build, Grunt dearer, anti-air turrets stronger",
    ),
    BalancePatch(
        30874,
        date(2026, 8, 5),
        "Naval anti-air",
        8621,
        False,
        "floating anti-air turrets match the land ones",
    ),
    BalancePatch(
        31075,
        date(2026, 8, 25),
        "August balance patch",
        8726,
        True,
        "T1 air constructors 35% cheaper, faster to build and slower; Legion's T1.5 metal "
        "extractor removed",
    ),
    BalancePatch(
        31357,
        date(2026, 9, 19),
        "Air constructors and mobile jammers",
        9218,
        True,
        "T1 air constructors lose 10 build power",
    ),
    BalancePatch(
        31479,
        date(2026, 10, 1),
        "Vertical missile launchers",
        9415,
        False,
        "missile flight paths, damage and costs of missile units",
    ),
    BalancePatch(
        31720,
        date(2026, 10, 23),
        "Turrets, anti-air and missile flight",
        9752,
        False,
        "light laser turrets aim earlier, anti-air retargets, mobile missile flight reverted",
    ),
    BalancePatch(
        31891,
        date(2026, 11, 8),
        "Navy standardisation",
        10016,
        False,
        "naval mines, radars and nuclear submarines match the land ones",
    ),
)


def opening_era(build: int) -> BalancePatch | None:
    """The last patch that changed openings at or before `build`; ``None`` before the table."""
    era = None
    for patch in BALANCE_PATCHES:
        if patch.changes_openings and patch.first_build <= build:
            era = patch
    return era


# Lobby options that change unit stats or the units available, so two games of one build
# can differ in balance. Ranked lobbies do switch some of them on (docs/research/game-versions.md).
BALANCE_OPTIONS = (
    "naval_balance_tweaks",
    "community_balance_patch",
    "proposed_unit_reworks",
    "experimentallegionfaction",
    "legionsimplifiedmexes",
    "shieldsrework",
    "lategame_rebalance",
    "air_rework",
    "emprework",
    "junorework",
    "techsplit",
    "techsplit_balance",
    "experimentalextraunits",
    "releasecandidates",
    "scavunitsforplayers",
    "evocom",
    "experimentalshields",
)
_OPTION_OFF = {"", "0", "disabled", "unchanged"}
_TWEAK_PREFIXES = ("tweakdefs", "tweakunits")


def balance_options(modoptions: Mapping[str, str]) -> dict[str, str]:
    """The balance-changing lobby options that are switched on, with their values.

    Covers the named `BALANCE_OPTIONS`, custom unit tweaks (``tweakdefs*``, ``tweakunits*``)
    and stat multipliers (``multiplier_*`` other than 1). An empty result is a standard game.
    """
    switched_on = {}
    for name, value in modoptions.items():
        value = str(value)
        if name in BALANCE_OPTIONS or name.startswith(_TWEAK_PREFIXES):
            if value not in _OPTION_OFF:
                switched_on[name] = value
        elif name.startswith("multiplier_") and value not in ("1", "1.0", ""):
            switched_on[name] = value
    return dict(sorted(switched_on.items()))


# Lobby options that change how a game is played, not only the balance of its units, by
# their default value: evolving commanders, dead units rising as scavengers, a team out
# on another loss than its commanders, water that burns, units outside the normal roster,
# the slot for official balance tests and a cap on the factions. A game with one of them
# off its default is no example of normal play. They are kept apart from
# `BALANCE_OPTIONS`, which the games used may differ in (ADR 0009).
PLAY_CHANGING_MODES: dict[str, str] = {
    "evocom": "0",
    "zombies": "disabled",
    "deathmode": "com",
    "map_waterislava": "0",
    "experimentalextraunits": "0",
    "proposed_unit_reworks": "0",
    "factionlimiter": "0",
}


def play_changing_modes(modoptions: Mapping[str, str]) -> dict[str, str]:
    """The `PLAY_CHANGING_MODES` that are off their default, with their values."""
    return {
        name: str(modoptions[name])
        for name, default in PLAY_CHANGING_MODES.items()
        if str(modoptions.get(name, default)) not in (default, "")
    }


# Unit names that changed: old name -> current name. None found in the builds 29036..32018
# (docs/research/game-versions.md); the table is here so a rename becomes a one-line change.
UNIT_RENAMES: dict[str, str] = {}


def current_unit_name(unit: str) -> str:
    """The name a unit has today (follows chains of renames)."""
    seen = set()
    while unit in UNIT_RENAMES and unit not in seen:
        seen.add(unit)
        unit = UNIT_RENAMES[unit]
    return unit


def unit_name_changes(
    old_definitions: Iterable[str], new_definitions: Iterable[str]
) -> tuple[list[str], list[str]]:
    """(added, removed) unit names between two versions, after applying `UNIT_RENAMES`.

    Compare games with the same factions enabled: a game with Legion has a few hundred more
    unit definitions than one without.
    """
    old = {current_unit_name(name) for name in old_definitions if name}
    new = {name for name in new_definitions if name}
    return sorted(new - old), sorted(old - new)


# The commander of each faction, by the faction's unit name prefix.
FACTION_COMMANDERS = {"arm": "armcom", "cor": "corcom", "leg": "legcom"}


def loaded_factions(unit_definitions: Iterable[str]) -> set[str]:
    """Unit name prefixes of the factions a game has loaded: those whose commander it has.

    The prefixes of the names alone do not say it: a game without Legion still defines a
    few Legion helper units (``legnanotcbase``, ``leghaap``, ...).
    """
    known = set(unit_definitions)
    return {prefix for prefix, commander in FACTION_COMMANDERS.items() if commander in known}


@dataclass(frozen=True)
class TrainedOn:
    """The game versions a model was trained on, stored with the model."""

    first_build: int
    last_build: int
    units: frozenset[str]  # every unit name the model can output

    def to_json(self) -> dict[str, object]:
        return {
            "first_build": self.first_build,
            "last_build": self.last_build,
            "units": sorted(self.units),
        }

    @classmethod
    def from_json(cls, document: Mapping[str, object]) -> TrainedOn:
        return cls(
            int(document["first_build"]), int(document["last_build"]), frozenset(document["units"])
        )
