"""The state of a game as Parquet tables, converted from the widget's JSON lines.

    uv run reason8 headless tables --state-dir data/state [--since D] [--until D]
    uv run reason8 headless tables STATE.jsonl.gz ...
    uv run reason8 headless tables --state-dir data/state --check

The widget can only write text, so it writes JSON lines and this module turns them into
tables after the run. A state file ``<name>.jsonl.gz`` gets its tables next to it, one file
per table, ``<name>.<table>.parquet``; in ``state/`` that is the date partition of the
replay (``state/date=2026-11-21/<name>.events.parquet``), in an evaluation game
``<game>/state.events.parquet``. The JSON lines stay: they are what the engine wrote, and
the tables can be made again from them when the layout changes, while making the JSON lines
again means playing the game again. A file is converted once; ``--force`` converts it again.

Every table has the replay's name in ``replay``. Events, hits and damage are in the order
of the game (by frame, and in a frame in the order the engine reported them); resources are
by team and frame, snapshot units by unit and frame, which compresses best. Unit types are
by name, not by the game version's numbers, and every table is zstd-compressed. Tables
(`TABLE_SCHEMAS` has the columns):

``game``
    one row: format, game version, map, engine, map size, wind range, how often resources
    and snapshots were written, the teams, the unit types (with the ones that cannot move
    marked ``static``), the last frame and how the game ended;
``resources``
    per team and resource line: metal and energy (stored, storage, income, expense) and the
    wind; every second from format 5, with every snapshot (5 s) before;
``events``
    units ``created`` (with the builder, and from format 6 the feature a resurrected unit
    came from), ``finished``, ``destroyed`` (whether it was finished, by which team; from
    format 6 also the attacking unit, the engine's weapon number and whether it was
    reclaimed), ``given`` (from which team) and ``idle``, with position;
``units``
    per snapshot, every unit that can move or is being built, with position, health and
    build progress; up to format 4 every unit (`reason8.headless.standing` rebuilds the
    rest from the events);
``hits``
    the first hit of a unit by each enemy team, with the attacker;
``damage``
    hits and damage per damaged team and attacking team, per second;
``features`` (from format 6)
    one row per reclaimable feature (wreck, heap, rock, tree): type, position, metal and
    energy when it appeared (frame 0: the map's own), the unit type it can be resurrected
    as, and when it went, with what it had left and how it went (reclaimed away,
    resurrected or destroyed);
``reclaim`` (from format 6)
    metal and energy a team took from a feature, per stretch of reclaiming it;
``work`` (from format 6)
    what a builder worked on, each time it changed: build (assist, when someone else
    started the unit), repair, reclaim, resurrect, capture, restore or none, and the unit
    or feature it worked on. Sampled every ``work_frames`` frames;
``visibility`` (from format 7)
    an enemy unit entering or leaving an ally team's sight (``los``) or radar
    (``radar``; a unit in sight is on radar too), with where it was. Sorted by unit and
    frame, like ``units``. A unit is seen until its ``leave`` row, its death, or its being
    given to that ally team.

``unit_damage`` (from format 8)
    every second, the damage each unit did to each unit it damaged (hits, damage,
    paralysis), with both units' types and teams as they were; attacker -1 when the engine
    no longer knew it (it died before its shot landed). Friendly damage too;
``health`` (from format 8)
    the health of a finished unit that cannot move, each second in which it changed:
    written after a hit while below full, until full again or destroyed. A structure
    without a row is at full health. Sorted by unit and frame;
``positions`` (from format 8)
    every second but on snapshot frames, the position and health of every finished unit
    that can move (``position_units`` ``all``), or only of those engaged (``engaged``: in
    an enemy ally team's sight, or hurt or shooting in the last ``engaged_frames``). Sorted
    by unit and frame;
``queues`` (from format 8)
    a builder's command queue each time it changed: the whole queue (``set``), the queue
    before without its first ``dropped`` orders and with ``orders`` added at its end
    (``drop``), or the queue before with ``orders`` as its first order (``head``).
    `expand_queues()` gives the whole queue of every row;
``army_queues`` (from format 8)
    the queue of a finished unit that can move and does not build, each time it changed,
    as ``queues``;
``unit_states`` (from format 8)
    each second, the units whose fire state, move state, cloak, being switched on, being
    paralysed or the unit carrying them changed;
``targets`` (from format 8)
    each second, the units whose first weapon's target changed: nothing, a unit (which),
    the ground or a projectile, and whether the player chose it;
``coverage`` (from format 8)
    every 5 s per ally team, which squares of a 64-square grid over the map it has in
    sight and on radar, as hex bit strings;
``stockpiles`` (from format 8)
    the stockpiled and queued missiles of nuke and anti-nuke silos and the like, when they
    changed;
``team_stats`` (from format 8)
    each team's statistics as the engine kept them, every 15 s: resources produced, used,
    wasted, sent and received, damage dealt and received, units made, lost, given, taken
    and killed.

From format 7 the ``game`` row also has each unit type as the game loaded it: build power,
build options and what it can do (move, assist, repair, reclaim, resurrect). From format 8
the ``resources`` rows also have what each team sent and received (by hand and by overflow)
and wasted in the last second, what its spending asked for (``pull``), its share levels and
what its metal makers can convert and convert.

Games written before format 6 have no ``features``, ``reclaim`` and ``work`` files, those
before format 7 no ``visibility`` file, those before format 8 none of its ten tables, and
their ``events``, ``resources`` and ``game`` lack the later columns: `scan()` and
`read_game()` give them empty tables and empty columns.

`scan()` reads one table of many games as a lazy Polars frame; `read_records()` in
`reason8.headless.state` reads a game's tables as if they were its JSON lines.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from reason8.headless.state import (
    EndRecordError,
    StateFormatError,
    check_end_records,
    read_lines,
)
from reason8.paths import find_files

STATE_SUFFIXES = (".jsonl.gz", ".jsonl")
TABLE_SUFFIX = ".parquet"
#: The name of the state file of an evaluation game (`reason8.evaluation.games`).
GAME_STATE_STEM = "state"

UNIT_EVENT_KINDS = ("created", "finished", "destroyed", "given", "idle")
WORK_TASKS = ("none", "build", "repair", "reclaim", "resurrect", "capture", "restore")
FEATURE_ENDS = ("reclaimed", "resurrected", "destroyed")
SENSES = ("los", "radar")
#: Measuring-run record kinds skipped when building tables (matching `state.BULK_PREFIXES`).
MEASURING_KINDS = ("pall", "dev")
#: The format that added features, reclaim and builders' work.
FEATURES_FORMAT = 6
#: The format that added the unit types as loaded, and sight and radar.
LOADED_FORMAT = 7
#: The format that added damage per unit pair, the health of structures, the positions of
#: engaged units, builders' queues, resources sent and received, and the team statistics.
ARMY_FORMAT = 8
CORE_TABLES = frozenset({"game", "resources", "events", "units", "hits", "damage"})
FEATURES_TABLES = frozenset({"features", "reclaim", "work"})
LOADED_TABLES = frozenset({"visibility"})
ARMY_CORE_TABLES = frozenset({"unit_damage", "health", "positions", "queues", "team_stats"})
#: Format 8 tables added after the initial format 8 trials, paired with their `game` header column.
ARMY_EXTENDED_TABLE_HEADERS = (
    ("army_queues", "army_queues"),
    ("unit_states", "unit_state_frames"),
    ("targets", "target_frames"),
    ("coverage", "coverage_frames"),
    ("stockpiles", "stockpile_frames"),
)
#: The newest format the tables are written from. A state file of a newer one is rejected:
#: its lines would be read with a meaning they may no longer have.
NEWEST_FORMAT = ARMY_FORMAT
QUEUE_CHANGES = ("set", "drop", "head")
#: What a unit's first weapon aims at (``targets``), by the engine's numbers 0 to 3.
TARGET_KINDS = ("none", "unit", "ground", "projectile")
#: The team statistics fields, in the order of the widget's ``stats`` rows (after the frame).
TEAM_STAT_FIELDS = (
    "metal_used",
    "metal_produced",
    "metal_excess",
    "metal_received",
    "metal_sent",
    "energy_used",
    "energy_produced",
    "energy_excess",
    "energy_received",
    "energy_sent",
    "damage_dealt",
    "damage_received",
    "units_produced",
    "units_died",
    "units_received",
    "units_sent",
    "units_captured",
    "units_out_captured",
    "units_killed",
)
#: What a unit type can do, in the widget's letters ("can"), as columns of ``unit_defs``.
JOB_FLAGS = {
    "m": "can_move",
    "a": "can_assist",
    "p": "can_repair",
    "r": "can_reclaim",
    "z": "can_resurrect",
}
COMPRESSION = "zstd"
COMPRESSION_LEVEL = 19  # 13% smaller than 9; a game takes 0.07 s to write

_TEAM = pl.Struct(
    {
        "team": pl.Int16,
        "ally_team": pl.Int16,
        "ai": pl.Boolean,
        "side": pl.String,
        "gaia": pl.Boolean,
    }
)
_UNIT_DEF = pl.Struct(
    {
        "unit_def_id": pl.Int32,
        "name": pl.String,
        "static": pl.Boolean,
        # as the game loaded it (format 7): build power (workertime), the unit types it can
        # build, and what it can do
        "build_power": pl.Float32,
        "build_options": pl.List(pl.String),
        **dict.fromkeys(JOB_FLAGS.values(), pl.Boolean),
    }
)
_FEATURE_DEF = pl.Struct(
    {
        "feature_def_id": pl.Int32,
        "name": pl.String,
        "metal": pl.Float32,
        "energy": pl.Float32,
        "reclaim_time": pl.Float32,
    }
)
_TEAM_RECLAIMED = pl.Struct({"team": pl.Int16, "metal": pl.Float32, "energy": pl.Float32})
#: An order of a builder's queue: the engine's command id (a build order: minus the unit
#: type's id) and its parameters, rounded.
_ORDER = pl.Struct({"command": pl.Int32, "params": pl.List(pl.Int32)})

TABLE_SCHEMAS: dict[str, dict[str, pl.DataType]] = {
    "game": {
        "replay": pl.String,
        "version": pl.Int16,  # the widget's FORMAT_VERSION
        "game": pl.String,
        "map": pl.String,
        "engine": pl.String,
        "map_x": pl.Int32,
        "map_z": pl.Int32,
        "from_replay": pl.Boolean,  # a replay played back, not a game played by AIs
        "snapshot_frames": pl.Int32,
        "resource_frames": pl.Int32,
        "wind_min": pl.Float32,
        "wind_max": pl.Float32,
        "tidal": pl.Float32,
        "teams": pl.List(_TEAM),
        "unit_defs": pl.List(_UNIT_DEF),  # static: empty up to format 4
        "work_frames": pl.Int32,  # how often builders' work was sampled (format 6)
        "builder_types": pl.List(pl.String),  # the unit types whose work was sampled
        "feature_defs": pl.List(_FEATURE_DEF),  # the feature types written (format 6)
        "last_frame": pl.Int32,  # the end line's frame, or the last frame written
        "complete": pl.Boolean,  # the end line is there
        "end_reason": pl.String,  # gameover, maxframe, shutdown
        "winners": pl.List(pl.Int16),  # ally teams
        "attackers": pl.String,  # how the widget told who hit whom
        "sampled": pl.String,  # frame_end (format 5) or frame_start
        # per team, metal and energy reclaimed as the game counts it (game versions from
        # late 2026 only)
        "game_reclaimed": pl.List(_TEAM_RECLAIMED),
        "visibility": pl.Boolean,  # sight and radar were written (format 7)
        # the widget's call-ins in which it found no ally team whose sight or radar of the
        # unit changed, or more than one: 0 when the ally teams are exact (format 7)
        "visibility_unmatched": pl.Int32,
        "visibility_multiple": pl.Int32,
        # format 8: how often damage per unit pair, the health of structures and the
        # positions were written, which units the positions are of (engaged or all), how
        # long a unit counts as engaged after a hit, whether builders' queues were written,
        # and the game's rule of which features every team sees (3: all of them, always)
        "damage_frames": pl.Int32,
        "health_frames": pl.Int32,
        "position_frames": pl.Int32,
        "position_units": pl.String,
        "engaged_frames": pl.Int32,
        "queues": pl.Boolean,
        "feature_visibility": pl.Int16,
        # whether army units' queues were written, and how often unit states, weapon
        # targets, sight and radar coverage and stockpiles were
        "army_queues": pl.Boolean,
        "unit_state_frames": pl.Int32,
        "target_frames": pl.Int32,
        "coverage_frames": pl.Int32,
        "stockpile_frames": pl.Int32,
    },
    "resources": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "team": pl.Int16,
        "metal": pl.Int32,
        "metal_storage": pl.Int32,
        "metal_income": pl.Float32,
        "metal_expense": pl.Float32,
        "energy": pl.Int32,
        "energy_storage": pl.Int32,
        "energy_income": pl.Float32,
        "energy_expense": pl.Float32,
        "wind": pl.Float32,
        # format 8: in the last second, sent to and received from other teams (by hand or by
        # overflow into allies' storage), and wasted with full storage
        "metal_sent": pl.Float32,
        "metal_received": pl.Float32,
        "metal_excess": pl.Float32,
        "energy_sent": pl.Float32,
        "energy_received": pl.Float32,
        "energy_excess": pl.Float32,
        # what the team's spending asked for (more than the expense: it is stalling), the
        # share levels above which storage overflows to allies, and the game's energy
        # conversion: what its metal makers can convert and convert now, energy per second
        "metal_pull": pl.Float32,
        "energy_pull": pl.Float32,
        "metal_share": pl.Float32,
        "energy_share": pl.Float32,
        "convert_capacity": pl.Float32,
        "convert_use": pl.Float32,
    },
    "events": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "kind": pl.Enum(UNIT_EVENT_KINDS),
        "unit_id": pl.Int32,
        "unit_def": pl.Categorical,
        "team": pl.Int16,
        "x": pl.Int32,
        "z": pl.Int32,
        "builder": pl.Int32,  # created: the unit that started it
        "from_team": pl.Int16,  # given
        "built": pl.Boolean,  # destroyed: it was finished
        "by_team": pl.Int16,  # destroyed: the attacker's team (-1: none)
        "attacker": pl.Int32,  # destroyed: the attacking unit (-1: none); format 6
        "weapon_def": pl.Int32,  # destroyed: the engine's weapon number (< 0: no weapon)
        "reclaimed": pl.Boolean,  # destroyed: reclaimed by the attacker, a builder
        "resurrected_from": pl.Int32,  # created: the feature it was resurrected from
    },
    "units": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "unit_def": pl.Categorical,
        "team": pl.Int16,
        "x": pl.Int32,
        "z": pl.Int32,
        "health_pct": pl.Int16,
        "build_pct": pl.Int16,
    },
    "hits": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "unit_def": pl.Categorical,
        "team": pl.Int16,
        "x": pl.Int32,
        "z": pl.Int32,
        "by": pl.Int32,
        "by_def": pl.Categorical,
        "by_team": pl.Int16,
        "damage": pl.Float32,
        "paralyzer": pl.Boolean,
    },
    "damage": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "team": pl.Int16,
        "by_team": pl.Int16,
        "hits": pl.Int32,
        "damage": pl.Float32,
    },
    "features": {
        "replay": pl.Categorical,
        "feature_id": pl.Int32,
        "feature_def": pl.Categorical,
        "x": pl.Int32,
        "z": pl.Int32,
        "created_frame": pl.Int32,
        "metal": pl.Float32,
        "energy": pl.Float32,
        "resurrect_as": pl.Categorical,  # the unit type of a wreck
        "destroyed_frame": pl.Int32,  # null: still there at the end
        "metal_left": pl.Float32,
        "energy_left": pl.Float32,
        "reclaim_left": pl.Float32,  # 0: reclaimed away
        "end": pl.Enum(FEATURE_ENDS),  # how it went
    },
    "reclaim": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "feature_id": pl.Int32,
        "team": pl.Int16,
        "from_frame": pl.Int32,
        "metal": pl.Float32,
        "energy": pl.Float32,
    },
    "work": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "team": pl.Int16,
        "task": pl.Enum(WORK_TASKS),
        "target_unit": pl.Int32,
        "target_feature": pl.Int32,
    },
    "visibility": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "ally_team": pl.Int16,  # the ally team that sees it, or has it on radar
        "sense": pl.Enum(SENSES),
        "entered": pl.Boolean,  # false: it left
        "x": pl.Int32,
        "z": pl.Int32,
    },
    "unit_damage": {
        "replay": pl.Categorical,
        "frame": pl.Int32,  # the end of the second the damage is summed over
        "unit_id": pl.Int32,
        "unit_def": pl.Categorical,
        "team": pl.Int16,
        "attacker": pl.Int32,  # -1: not known
        "attacker_def": pl.Categorical,
        "attacker_team": pl.Int16,
        "hits": pl.Int32,
        "damage": pl.Float32,
        "paralysis": pl.Float32,  # paralysing damage, not in ``damage``
    },
    "health": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "health_pct": pl.Int16,
    },
    "positions": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "x": pl.Int32,
        "z": pl.Int32,
        "health_pct": pl.Int16,
    },
    "queues": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "team": pl.Int16,
        "change": pl.Enum(QUEUE_CHANGES),
        "dropped": pl.Int16,  # drop: the orders taken off the front
        "orders": pl.List(_ORDER),  # set: the queue; drop: the orders added; head: the first
    },
    "army_queues": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "team": pl.Int16,
        "change": pl.Enum(QUEUE_CHANGES),
        "dropped": pl.Int16,
        "orders": pl.List(_ORDER),
    },
    "unit_states": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "fire_state": pl.Int8,  # 0 hold fire, 1 return fire, 2 fire at will
        "move_state": pl.Int8,  # 0 hold position, 1 manoeuvre, 2 roam
        "cloaked": pl.Boolean,
        "active": pl.Boolean,  # switched on (metal makers, radars, shields)
        "stunned": pl.Boolean,  # paralysed
        "transporter": pl.Int32,  # the unit carrying it
    },
    "targets": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "target_kind": pl.Enum(TARGET_KINDS),
        "target_unit": pl.Int32,
        "user_target": pl.Boolean,  # the player chose it
    },
    "coverage": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "ally_team": pl.Int16,
        "cell": pl.Int32,  # the size of a square, in map units
        "columns": pl.Int16,
        # one bit per square, row by row, four to a hex digit: in sight, on radar
        "los": pl.String,
        "radar": pl.String,
    },
    "stockpiles": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "unit_id": pl.Int32,
        "stockpiled": pl.Int16,
        "queued": pl.Int16,
    },
    "team_stats": {
        "replay": pl.Categorical,
        "frame": pl.Int32,
        "team": pl.Int16,
        **dict.fromkeys(TEAM_STAT_FIELDS, pl.Float32),
    },
}
TABLES = tuple(TABLE_SCHEMAS)
#: Written last, so that a game whose ``game`` table is there is converted completely.
LAST_TABLE = "game"
RESOURCE_FIELDS = tuple(TABLE_SCHEMAS["resources"])[3:11]
#: The resource fields of format 8, after the wind.
FLOW_FIELDS = tuple(TABLE_SCHEMAS["resources"])[12:]


def state_stem(path: str | Path) -> Path:
    """The path a game's state files share: ``<dir>/<name>`` for ``<dir>/<name>.jsonl.gz``
    or any of its tables ``<dir>/<name>.<table>.parquet``."""
    path = Path(path)
    name = path.name
    for suffix in STATE_SUFFIXES:
        if name.endswith(suffix):
            return path.with_name(name.removesuffix(suffix))
    if name.endswith(TABLE_SUFFIX):
        stem, _, table = name.removesuffix(TABLE_SUFFIX).rpartition(".")
        if table in TABLE_SCHEMAS:
            return path.with_name(stem)
    raise ValueError(f"{path} is neither a state file nor a state table")


def table_path(path: str | Path, table: str) -> Path:
    """Where `table` of the game of `path` (a state file, a table or the stem) is kept."""
    if table not in TABLE_SCHEMAS:
        raise ValueError(f"no table {table!r}; the tables are {', '.join(TABLES)}")
    try:
        stem = state_stem(path)
    except ValueError:
        stem = Path(path)
    return stem.with_name(f"{stem.name}.{table}{TABLE_SUFFIX}")


def replay_name(path: str | Path) -> str:
    """The name in the ``replay`` column: the replay's name for ``state/``, and
    ``<run>/<game>`` for an evaluation game (whose file is ``state.jsonl.gz``)."""
    stem = state_stem(path)
    if stem.name == GAME_STATE_STEM:
        return f"{stem.parent.parent.name}/{stem.parent.name}"
    return stem.name


def converted(path: str | Path) -> bool:
    """Whether the tables of a state file are all there."""
    return table_path(path, LAST_TABLE).is_file()


# --- converting


def _game_row(
    header: dict, end: dict | None, last_frame: int, replay: str, feature_defs: list[dict]
) -> dict:
    static = set(header.get("static", ()))
    version = header.get("v", 1)
    unit_defs = header.get("unitdefs", {})
    loaded = header.get("loaded", {})
    builder_types = None
    if "builders" in header:
        builder_types = []
        for unit_def_id in header["builders"]:
            if type(unit_def_id) is bool or not isinstance(unit_def_id, int):
                raise StateFormatError(f"{replay}: invalid builder unit_def_id {unit_def_id!r}")
            key = str(unit_def_id)
            if key not in unit_defs:
                raise StateFormatError(f"{replay}: unknown builder unit_def_id {unit_def_id}")
            builder_types.append(unit_defs[key])
    return {
        "replay": replay,
        "version": version,
        "game": header.get("game"),
        "map": header.get("map"),
        "engine": header.get("engine"),
        "map_x": header.get("mapx"),
        "map_z": header.get("mapz"),
        "from_replay": header.get("replay"),
        "snapshot_frames": header.get("snapshot_frames"),
        "resource_frames": header.get("resource_frames", header.get("snapshot_frames")),
        "wind_min": header.get("wind_min"),
        "wind_max": header.get("wind_max"),
        "tidal": header.get("tidal"),
        "teams": [
            {
                "team": team["team"],
                "ally_team": team.get("ally"),
                "ai": team.get("ai"),
                "side": team.get("side"),
                "gaia": team.get("gaia"),
            }
            for team in header.get("teams", [])
        ],
        "unit_defs": [
            {
                "unit_def_id": int(unit_def_id),
                "name": name,
                "static": (int(unit_def_id) in static) if "static" in header else None,
                **_loaded_unit_def(loaded.get(unit_def_id), unit_defs),
            }
            for unit_def_id, name in sorted(
                header.get("unitdefs", {}).items(), key=lambda item: int(item[0])
            )
        ],
        "work_frames": header.get("work_frames"),
        "builder_types": builder_types,
        "feature_defs": feature_defs if version >= FEATURES_FORMAT else None,
        "last_frame": end["f"] if end else last_frame,
        "complete": end is not None,
        "end_reason": end.get("reason") if end else None,
        "winners": end.get("winners") if end else None,
        "attackers": end.get("attackers") if end else None,
        "sampled": end.get("sampled", "frame_start") if end else None,
        "game_reclaimed": [
            {"team": team, "metal": metal, "energy": energy}
            for team, metal, energy in end["game_reclaimed"]
        ]
        if end and "game_reclaimed" in end
        else None,
        "visibility": header.get("visibility"),
        "visibility_unmatched": end.get("visibility_unmatched") if end else None,
        "visibility_multiple": end.get("visibility_multiple") if end else None,
        **{
            column: header.get(column)
            for column in (
                "damage_frames",
                "health_frames",
                "position_frames",
                "position_units",
                "engaged_frames",
                "queues",
                "feature_visibility",
                "army_queues",
                "unit_state_frames",
                "target_frames",
                "coverage_frames",
                "stockpile_frames",
            )
        },
    }


def _loaded_unit_def(loaded: dict | None, names: dict[str, str]) -> dict:
    """The columns of a unit type as loaded (format 7) from the widget's ``loaded`` entry;
    all null before."""
    if loaded is None:
        return {"build_power": None, "build_options": None, **dict.fromkeys(JOB_FLAGS.values())}
    can = loaded["can"]
    return {
        "build_power": float(loaded["bp"]),
        "build_options": [names[str(option)] for option in loaded["options"]],
        **{column: letter in can for letter, column in JOB_FLAGS.items()},
    }


def to_tables(records: Iterable[dict], replay: str) -> dict[str, pl.DataFrame]:
    """The tables of one game from the lines of its state file (`reason8.headless.state`)."""
    rows: dict[str, list[tuple]] = {table: [] for table in TABLES if table != "game"}
    header: dict | None = None
    ends: list[dict] = []
    names: dict[str, str] = {}
    last_frame = 0
    resources: dict[int, list[tuple]] = {}
    units: dict[int, list[tuple]] = {}
    feature_defs: dict[int, dict] = {}
    features: list[_FeatureLife] = []  # one per feature, as in TABLE_SCHEMAS["features"]
    standing_features: dict[int, _FeatureLife] = {}  # feature id -> its row, while it is there
    resurrected: set[tuple[int, int]] = set()  # (feature id, frame its unit was made)

    def name(unit_def_id: int | None) -> str | None:
        if unit_def_id is None:
            return None
        if type(unit_def_id) is not int:
            raise StateFormatError(f"{replay}: invalid unit_def_id {unit_def_id!r}")
        if unit_def_id < 0:
            return None
        key = str(unit_def_id)
        if key not in names:
            raise StateFormatError(f"{replay}: unknown unit_def_id {unit_def_id}")
        return names[key]

    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("t"), str):
            raise StateFormatError(f"{replay}: state record has no string 't' kind: {record!r}")
        kind = record["t"]
        if header is None:
            if kind != "header":
                raise StateFormatError(
                    f"{replay}: expected 'header' as first state record, got {kind!r}"
                )
        elif kind == "header":
            raise StateFormatError(f"{replay}: duplicate 'header' record")
        frame = record.get("f")
        if frame is not None and kind != "end":
            if type(frame) is not int:
                raise StateFormatError(
                    f"{replay}: state record {kind!r} has non-integer frame {frame!r}"
                )
            last_frame = max(last_frame, frame)
        if kind == "header":
            header = record
            version = header.get("v", 1)
            if type(version) is not int or version < 1:
                raise StateFormatError(f"{replay}: invalid state format version {version!r}")
            if version > NEWEST_FORMAT:
                raise StateFormatError(
                    f"state format {version} is newer than this code reads "
                    f"({NEWEST_FORMAT}): update reason8"
                )
            names = record.get("unitdefs", {})
        elif kind in UNIT_EVENT_KINDS:
            rows["events"].append(
                (
                    frame,
                    kind,
                    record["u"],
                    name(record.get("d")),
                    record.get("team"),
                    record.get("x"),
                    record.get("z"),
                    record.get("by") if kind == "created" else None,
                    record.get("from") if kind == "given" else None,
                    record.get("built") if kind == "destroyed" else None,
                    record.get("by_team") if kind == "destroyed" else None,
                    record.get("by") if kind == "destroyed" else None,
                    record.get("weapon") if kind == "destroyed" else None,
                    (record.get("reclaimed", False) if "by" in record else None)
                    if kind == "destroyed"
                    else None,
                    record.get("rez") if kind == "created" else None,
                )
            )
            if kind == "created" and "rez" in record:
                resurrected.add((record["rez"], frame))
        elif kind == "hit":
            rows["hits"].append(
                (
                    frame,
                    record["u"],
                    name(record.get("d")),
                    record.get("team"),
                    record.get("x"),
                    record.get("z"),
                    record.get("by"),
                    name(record.get("by_d")),
                    record.get("by_team"),
                    record.get("damage"),
                    record.get("paralyzer"),
                )
            )
        elif kind == "damage":
            rows["damage"].append(
                (frame, record["team"], record["by_team"], record["hits"], record["damage"])
            )
        elif kind == "fdef":
            feature_defs[record["d"]] = {
                "feature_def_id": record["d"],
                "name": record["name"],
                "metal": record["metal"],
                "energy": record["energy"],
                "reclaim_time": record["reclaim_time"],
            }
        elif kind == "fcreated":
            feature_def_id = record["d"]
            feature_def = feature_defs.get(feature_def_id)
            if feature_def is None:
                raise StateFormatError(f"{replay}: unknown feature_def_id {feature_def_id!r}")
            feature = _FeatureLife(
                feature_id=record["id"],
                feature_def=feature_def["name"],
                x=record["x"],
                z=record["z"],
                created_frame=frame,
                metal=record["metal"],
                energy=record["energy"],
                resurrect_as=name(record.get("rez")),
            )
            features.append(feature)
            standing_features[feature.feature_id] = feature
        elif kind == "fdestroyed":
            feature = standing_features.pop(record["id"], None)
            if feature is None:
                continue
            feature.destroyed_frame = frame
            feature.metal_left = record["metal"]
            feature.energy_left = record["energy"]
            feature.reclaim_left = record["reclaim_left"]
        elif kind == "reclaim":
            rows["reclaim"].append(
                (
                    frame,
                    record["id"],
                    record["team"],
                    record["from"],
                    record["metal"],
                    record["energy"],
                )
            )
        elif kind == "work":
            rows["work"].append(
                (
                    frame,
                    record["u"],
                    record["team"],
                    record["task"],
                    record.get("unit"),
                    record.get("feature"),
                )
            )
        elif kind in SENSES:
            rows["visibility"].append(
                (frame, record["u"], record["ally"], kind, record["in"], record["x"], record["z"])
            )
        elif kind in ("r", "s"):
            # up to format 4 a run stopped at a snapshot frame wrote that snapshot twice:
            # the last one of a frame counts
            if "teams" in record:  # every "r" line, and the snapshots up to format 4
                wind = record.get("wind")
                resources[frame] = [
                    (frame, *team[:9], wind, *_flows(team)) for team in record["teams"]
                ]
            if kind == "s":
                units[frame] = [
                    (frame, unit_id, name(unit_def_id), team, x, z, health, build)
                    for unit_id, unit_def_id, team, x, z, health, build in record["units"]
                ]
        elif kind == "dmg":
            rows["unit_damage"] += [
                (frame, row[0], name(row[1]), row[2], row[3], name(row[4]), *row[5:])
                for row in record["rows"]
            ]
        elif kind == "hp":
            rows["health"] += [(frame, unit_id, health) for unit_id, health in record["units"]]
        elif kind == "p":
            rows["positions"] += [(frame, *unit) for unit in record["units"]]
        elif kind in ("q", "aq"):
            table = "queues" if kind == "q" else "army_queues"
            rows[table].append((frame, record["u"], record["team"], *_queue_change(record)))
        elif kind == "us":
            rows["unit_states"] += [
                (
                    frame,
                    unit,
                    fire,
                    move,
                    cloak == 1,
                    active == 1,
                    stun == 1,
                    None if by < 0 else by,
                )
                for unit, fire, move, cloak, active, stun, by in record["units"]
            ]
        elif kind == "tgt":
            rows["targets"] += [
                (frame, unit, TARGET_KINDS[aim], None if target < 0 else target, user == 1)
                for unit, aim, target, user in record["units"]
            ]
        elif kind == "cov":
            rows["coverage"].append(
                (
                    frame,
                    record["ally"],
                    record["cell"],
                    record["nx"],
                    record["los"],
                    record["radar"],
                )
            )
        elif kind == "stock":
            rows["stockpiles"] += [(frame, *unit) for unit in record["units"]]
        elif kind == "stats":
            rows["team_stats"] += [
                (stats_row[0], record["team"], *stats_row[1:]) for stats_row in record["rows"]
            ]
        elif kind == "end":
            ends.append(record)
        elif kind in MEASURING_KINDS:
            continue
        else:
            raise StateFormatError(f"{replay}: unknown state record kind {kind!r}")

    if header is None:
        raise StateFormatError(f"{replay}: state file has no 'header' record")
    # here, since the game table keeps one end, with its values cast
    try:
        check_end_records(ends)
    except EndRecordError as error:
        raise EndRecordError(f"{replay}: {error}") from error
    end = ends[0] if ends else None
    rows["resources"] = [row for frame_rows in resources.values() for row in frame_rows]
    rows["units"] = [row for frame_rows in units.values() for row in frame_rows]
    feature_columns = [column for column in TABLE_SCHEMAS["features"] if column != "replay"]
    for feature in features:
        feature.end = _feature_end(feature, resurrected)
        rows["features"].append(tuple(getattr(feature, column) for column in feature_columns))
    game_row = _game_row(header, end, last_frame, replay, list(feature_defs.values()))
    tables = {"game": pl.DataFrame([game_row], schema=TABLE_SCHEMAS["game"])}
    for table, table_rows in rows.items():
        schema = TABLE_SCHEMAS[table]
        columns = [column for column in schema if column != "replay"]
        frame = pl.DataFrame(table_rows, schema=columns, orient="row", infer_schema_length=None)
        tables[table] = frame
    # a unit's rows, and a team's, next to each other: they repeat each other's values, so
    # the units table compresses to three quarters of what it does by frame
    tables["resources"] = tables["resources"].sort("team", "frame", maintain_order=True)
    tables["units"] = tables["units"].sort("unit_id", "frame", maintain_order=True)
    tables["work"] = tables["work"].sort("unit_id", "frame", maintain_order=True)
    tables["visibility"] = tables["visibility"].sort("unit_id", "frame", maintain_order=True)
    tables["health"] = tables["health"].sort("unit_id", "frame", maintain_order=True)
    tables["positions"] = tables["positions"].sort("unit_id", "frame", maintain_order=True)
    for table in ("queues", "army_queues", "unit_states", "targets", "stockpiles"):
        tables[table] = tables[table].sort("unit_id", "frame", maintain_order=True)
    tables["team_stats"] = tables["team_stats"].sort("team", "frame", maintain_order=True)
    # events, hits, damage, features and reclaim stay in the order they were written: by
    # frame, and in a frame in the order the engine reported them
    return {
        table: frame.with_columns(pl.lit(replay).alias("replay")).select(
            [pl.col(column).cast(dtype) for column, dtype in TABLE_SCHEMAS[table].items()]
        )
        for table, frame in tables.items()
    }


def _flows(team: list) -> tuple:
    """The fields of a team's resource row after the first nine (format 8: sent, received,
    wasted, pull, share, conversion), nulls for those the row does not have; -1 is what the
    widget writes when the engine or the game does not give one."""
    flows = list(team[9 : 9 + len(FLOW_FIELDS)])
    flows += [None] * (len(FLOW_FIELDS) - len(flows))
    return tuple(None if value == -1 else value for value in flows)


def _queue_change(record: dict) -> tuple:
    """(change, dropped, orders) of a ``q`` line."""

    def orders(lines: list[list]) -> list[dict]:
        return [{"command": order[0], "params": order[1:]} for order in lines]

    if "q" in record:
        return "set", None, orders(record["q"])
    if "head" in record:
        return "head", None, orders([record["head"]])
    return "drop", record["drop"], orders(record.get("add", []))


def expand_queues(queues: pl.DataFrame) -> pl.DataFrame:
    """`queues` (rows of the ``queues`` table, of any games, in table order: by unit and
    frame) with ``queue``, the whole queue after each change, a list of orders."""
    whole: list[list[dict]] = []
    last: dict[tuple, list[dict]] = {}
    for replay, unit_id, change, dropped, orders in queues.select(
        pl.col("replay").cast(pl.String), "unit_id", "change", "dropped", "orders"
    ).iter_rows():
        before = last.get((replay, unit_id), [])
        if change == "set":
            queue = list(orders)
        elif change == "head":
            queue = list(orders) + before[1:]
        else:
            queue = before[dropped:] + list(orders)
        last[(replay, unit_id)] = queue
        whole.append(queue)
    return queues.with_columns(pl.Series("queue", whole, dtype=pl.List(_ORDER)))


@dataclass(kw_only=True, slots=True)
class _FeatureLife:
    feature_id: int
    feature_def: str | None
    x: int
    z: int
    created_frame: int
    metal: float
    energy: float
    resurrect_as: str | None
    destroyed_frame: int | None = None
    metal_left: float | None = None
    energy_left: float | None = None
    reclaim_left: float | None = None
    end: str | None = None


def _feature_end(feature: _FeatureLife, resurrected: set[tuple[int, int]]) -> str | None:
    """How a feature went: resurrected (a unit was made from it while it was there),
    reclaimed away, or destroyed otherwise (blown up, crushed, burnt); None while it is
    there."""
    if feature.destroyed_frame is None:
        return None
    if any(
        made == feature.feature_id and feature.created_frame <= frame <= feature.destroyed_frame
        for made, frame in resurrected
    ):
        return "resurrected"
    if feature.reclaim_left == 0:
        return "reclaimed"
    return "destroyed"


def write_tables(tables: dict[str, pl.DataFrame], stem: Path) -> dict[str, Path]:
    """Write the tables of a game next to its state file; the ``game`` table last."""
    paths = {}
    for table in sorted(tables, key=lambda table: table == LAST_TABLE):
        path = table_path(stem, table)
        partial = path.with_name(path.name + ".part")
        tables[table].write_parquet(
            partial, compression=COMPRESSION, compression_level=COMPRESSION_LEVEL, statistics=True
        )
        partial.rename(path)
        paths[table] = path
    return paths


def convert(path: str | Path, replay: str | None = None, force: bool = False) -> dict:
    """Convert a state file to tables next to it, unless that was done; what was done."""
    path = Path(path)
    if converted(path) and not force:
        return {"state_file": str(path), "skipped": True}
    tables = to_tables(read_lines(path, snapshots=True), replay or replay_name(path))
    paths = write_tables(tables, state_stem(path))
    return {
        "state_file": str(path),
        "rows": {table: frame.height for table, frame in tables.items()},
        "bytes": {table: path.stat().st_size for table, path in paths.items()},
        "state_bytes": path.stat().st_size,
    }


# --- reading


def scan(
    directory: str | Path, table: str, *, since: date | None = None, until: date | None = None
) -> pl.LazyFrame:
    """One table of every game in `directory`, lazily, in name order.

    With `since` (inclusive) and `until` (exclusive) only the games of the date partitions in
    that range (`reason8.paths.find_files`).
    """
    if table not in TABLE_SCHEMAS:
        raise ValueError(f"no table {table!r}; the tables are {', '.join(TABLES)}")
    paths = find_files(Path(directory), f"*.{table}{TABLE_SUFFIX}", since=since, until=until)
    return scan_files(paths, table)


def scan_files(paths: list[Path], table: str) -> pl.LazyFrame:
    """One table of the games of `paths` (that table's files), lazily, with every column of
    `TABLE_SCHEMAS`: the columns a game's format did not have yet are null."""
    if not paths:
        return pl.LazyFrame(schema=TABLE_SCHEMAS[table])
    return pl.scan_parquet(
        paths,
        schema=TABLE_SCHEMAS[table],
        missing_columns="insert",
        # format 7 added fields to the unit types of the ``game`` table
        cast_options=pl.ScanCastOptions(missing_struct_fields="insert"),
    )


def read_game(path: str | Path) -> dict[str, pl.DataFrame]:
    """Every table of one game (`path`: its state file, one of its tables or their stem).

    Requires ``game.parquet`` and every table mandated by that game's format version;
    tables genuinely absent from older formats are returned empty."""
    game_file = table_path(path, LAST_TABLE)
    if not game_file.is_file():
        raise FileNotFoundError(f"missing state table {game_file}")
    game_frame = scan_files([game_file], LAST_TABLE).collect()
    if game_frame.height != 1:
        raise ValueError(f"{game_file}: expected 1 game row, got {game_frame.height}")
    game_row = game_frame.row(0, named=True)
    required = _required_tables(game_row)
    loaded = {LAST_TABLE: game_frame}
    for table in TABLES:
        if table == LAST_TABLE:
            continue
        file = table_path(path, table)
        if file.is_file():
            loaded[table] = scan_files([file], table).collect()
            continue
        if table in required:
            raise FileNotFoundError(
                f"missing required state table {file} for format {game_row['version']}"
            )
        loaded[table] = pl.DataFrame(schema=TABLE_SCHEMAS[table])
    return {table: loaded[table] for table in TABLES}


def _required_tables(game_row: dict) -> set[str]:
    version = game_row["version"]
    if version is None:
        raise ValueError("game table row has no format version")
    required = set(CORE_TABLES)
    if version >= FEATURES_FORMAT:
        required |= FEATURES_TABLES
    if version >= LOADED_FORMAT:
        required |= LOADED_TABLES
    if version >= ARMY_FORMAT:
        required |= ARMY_CORE_TABLES
        for table, header_column in ARMY_EXTENDED_TABLE_HEADERS:
            if game_row.get(header_column) is not None:
                required.add(table)
    return required


def read_table_records(path: str | Path, snapshots: bool = False) -> Iterator[dict]:
    """A game's tables as the lines of its state file would read (`read_lines`).

    Each frame gives its unit events, features (appeared, reclaim, went), hits, damage,
    sight and radar (by unit), resource line, snapshot and builders' work, in that order;
    floats come back rounded as the widget wrote them. Use
    `reason8.headless.state.read_records`, which makes snapshots whole as well.
    """
    tables = read_game(path)
    game = tables["game"].row(0, named=True)
    version = game["version"]
    ids = {unit_def["name"]: unit_def["unit_def_id"] for unit_def in game["unit_defs"]}
    header = {
        "t": "header",
        "v": version,
        "game": game["game"],
        "map": game["map"],
        "engine": game["engine"],
        "mapx": game["map_x"],
        "mapz": game["map_z"],
        "replay": game["from_replay"],
        "snapshot_frames": game["snapshot_frames"],
        "wind_min": _round(game["wind_min"], 1),
        "wind_max": _round(game["wind_max"], 1),
        "tidal": _round(game["tidal"], 1),
        "teams": [
            {
                "team": team["team"],
                "ally": team["ally_team"],
                "ai": team["ai"],
                "side": team["side"],
                "gaia": team["gaia"],
            }
            for team in game["teams"]
        ],
        "unitdefs": {
            str(unit_def["unit_def_id"]): unit_def["name"] for unit_def in game["unit_defs"]
        },
    }
    if version >= 5:
        header["resource_frames"] = game["resource_frames"]
        header["static"] = [
            unit_def["unit_def_id"] for unit_def in game["unit_defs"] if unit_def["static"]
        ]
    if version >= FEATURES_FORMAT:
        header["work_frames"] = game["work_frames"]
        header["builders"] = [ids[name] for name in game["builder_types"] or [] if name in ids]
    if version >= ARMY_FORMAT:
        for column in (
            "damage_frames",
            "health_frames",
            "position_frames",
            "position_units",
            "engaged_frames",
            "queues",
            "feature_visibility",
            "army_queues",
            "unit_state_frames",
            "target_frames",
            "coverage_frames",
            "stockpile_frames",
        ):
            if game[column] is not None:
                header[column] = game[column]
    if version >= LOADED_FORMAT:
        header["visibility"] = game["visibility"]
        header["loaded"] = {
            str(unit_def["unit_def_id"]): {
                "bp": _short(unit_def["build_power"]),
                "options": [ids[name] for name in unit_def["build_options"]],
                "can": "".join(letter for letter, column in JOB_FLAGS.items() if unit_def[column]),
            }
            for unit_def in game["unit_defs"]
        }
    yield header

    def unit_def_id(name: str | None) -> int:
        return ids.get(name, -1) if name is not None else -1

    by_frame: dict[int, list[dict]] = {}
    for row in tables["events"].iter_rows(named=True):
        record = {
            "t": row["kind"],
            "f": row["frame"],
            "u": row["unit_id"],
            "d": unit_def_id(row["unit_def"]),
            "team": row["team"],
            "x": row["x"],
            "z": row["z"],
        }
        if row["kind"] == "created" and row["builder"] is not None:
            record["by"] = row["builder"]
            if row["resurrected_from"] is not None:
                record["rez"] = row["resurrected_from"]
        elif row["kind"] == "given":
            record["from"] = row["from_team"]
        elif row["kind"] == "destroyed":
            record["built"] = row["built"]
            record["by_team"] = row["by_team"]
            if row["attacker"] is not None:
                record["by"] = row["attacker"]
            if row["weapon_def"] is not None:
                record["weapon"] = row["weapon_def"]
            if row["reclaimed"]:
                record["reclaimed"] = True
        by_frame.setdefault(row["frame"], []).append(record)
    feature_lines(game, tables, ids, by_frame)
    for row in tables["hits"].iter_rows(named=True):
        by_frame.setdefault(row["frame"], []).append(
            {
                "t": "hit",
                "f": row["frame"],
                "u": row["unit_id"],
                "d": unit_def_id(row["unit_def"]),
                "team": row["team"],
                "x": row["x"],
                "z": row["z"],
                "by": row["by"],
                "by_d": unit_def_id(row["by_def"]),
                "by_team": row["by_team"],
                "damage": _round(row["damage"], 0),
                "paralyzer": row["paralyzer"],
            }
        )
    for row in tables["damage"].iter_rows(named=True):
        by_frame.setdefault(row["frame"], []).append(
            {
                "t": "damage",
                "f": row["frame"],
                "team": row["team"],
                "by_team": row["by_team"],
                "hits": row["hits"],
                "damage": _round(row["damage"], 0),
            }
        )
    visibility = tables["visibility"].sort("frame", "unit_id", maintain_order=True)
    for row in visibility.iter_rows(named=True):
        by_frame.setdefault(row["frame"], []).append(
            {
                "t": row["sense"],
                "f": row["frame"],
                "u": row["unit_id"],
                "ally": row["ally_team"],
                "in": row["entered"],
                "x": row["x"],
                "z": row["z"],
            }
        )
    work: dict[int, list[dict]] = {}
    for row in tables["work"].sort("frame", "unit_id", maintain_order=True).iter_rows(named=True):
        record = {
            "t": "work",
            "f": row["frame"],
            "u": row["unit_id"],
            "team": row["team"],
            "task": row["task"],
        }
        if row["target_unit"] is not None:
            record["unit"] = row["target_unit"]
        if row["target_feature"] is not None:
            record["feature"] = row["target_feature"]
        work.setdefault(row["frame"], []).append(record)
    later = army_lines(tables, unit_def_id, snapshots)
    if snapshots:
        resources: dict[int, list[list]] = {}
        wind: dict[int, float | None] = {}
        for row in tables["resources"].iter_rows(named=True):
            flows = []
            if version >= ARMY_FORMAT:
                flows = [_resource(row, field) for field in FLOW_FIELDS]
                while flows and flows[-1] is None:
                    flows.pop()  # an earlier run of format 8 wrote fewer
                flows = [-1 if value is None else value for value in flows]
            resources.setdefault(row["frame"], []).append(
                [row["team"]] + [_resource(row, field) for field in RESOURCE_FIELDS] + flows
            )
            wind[row["frame"]] = _round(row["wind"], 2)
        units: dict[int, list[list]] = {}
        for row in tables["units"].iter_rows(named=True):
            units.setdefault(row["frame"], []).append(
                [
                    row["unit_id"],
                    unit_def_id(row["unit_def"]),
                    row["team"],
                    row["x"],
                    row["z"],
                    row["health_pct"],
                    row["build_pct"],
                ]
            )
        snapshot_frames = set(units)
        if version < 5:
            snapshot_frames |= set(resources)
        for frame in sorted(set(resources) | snapshot_frames):
            lines = by_frame.setdefault(frame, [])
            if version >= 5 and frame in resources:
                lines.append({"t": "r", "f": frame, "wind": wind[frame], "teams": resources[frame]})
            if frame in snapshot_frames:
                snapshot: dict = {"t": "s", "f": frame}
                if version < 5:
                    snapshot["wind"] = wind.get(frame)
                    snapshot["teams"] = resources.get(frame, [])
                snapshot["units"] = units.get(frame, [])
                lines.append(snapshot)
    for frame in [*work, *later]:
        by_frame.setdefault(frame, [])
    for frame in sorted(by_frame):
        yield from by_frame[frame]
        yield from work.get(frame, ())
        yield from later.get(frame, ())
    for team, rows in _team_stats_rows(tables["team_stats"]).items():
        yield {"t": "stats", "team": team, "rows": rows}
    if game["complete"]:
        end = {
            "t": "end",
            "f": game["last_frame"],
            "reason": game["end_reason"],
            "winners": list(game["winners"] or []),
            "attackers": game["attackers"],
            **({"sampled": game["sampled"]} if version >= 5 else {}),
        }
        if game.get("game_reclaimed") is not None:
            end["game_reclaimed"] = [
                [team["team"], _round(team["metal"], 1), _round(team["energy"], 1)]
                for team in game["game_reclaimed"]
            ]
        if game["visibility_unmatched"] is not None:
            end["visibility_unmatched"] = game["visibility_unmatched"]
            end["visibility_multiple"] = game["visibility_multiple"]
        yield end


def army_lines(tables: dict[str, pl.DataFrame], unit_def_id, snapshots: bool) -> dict:
    """Frame -> the lines of format 8 that come after the builders' work, in the widget's
    order: damage per unit pair, health of structures, positions (only with `snapshots`, as
    `read_lines` skips them otherwise), builders' and army units' queues, stockpiles, unit
    states, weapon targets and sight and radar coverage."""
    lines: dict[int, list[dict]] = {}
    damage: dict[int, list[list]] = {}
    for row in tables["unit_damage"].iter_rows(named=True):
        damage.setdefault(row["frame"], []).append(
            [
                row["unit_id"],
                unit_def_id(row["unit_def"]),
                row["team"],
                row["attacker"],
                unit_def_id(row["attacker_def"]),
                row["attacker_team"],
                row["hits"],
                _round(row["damage"], 1),
                _round(row["paralysis"], 1),
            ]
        )
    health: dict[int, list[list]] = {}
    for row in tables["health"].sort("frame", "unit_id", maintain_order=True).iter_rows():
        health.setdefault(row[1], []).append([row[2], row[3]])
    positions: dict[int, list[list]] = {}
    if snapshots:
        for row in tables["positions"].sort("frame", "unit_id", maintain_order=True).iter_rows():
            positions.setdefault(row[1], []).append(list(row[2:]))
    queues: dict[int, list[dict]] = {}
    for table, kind in (("queues", "q"), ("army_queues", "aq")):
        rows = tables[table].sort("frame", "unit_id", maintain_order=True)
        for row in rows.iter_rows(named=True):
            orders = [[order["command"], *order["params"]] for order in row["orders"]]
            record = {"t": kind, "f": row["frame"], "u": row["unit_id"], "team": row["team"]}
            if row["change"] == "set":
                record["q"] = orders
            elif row["change"] == "head":
                record["head"] = orders[0]
            else:
                record["drop"] = row["dropped"]
                if orders:
                    record["add"] = orders
            queues.setdefault(row["frame"], []).append(record)
    by_unit: dict[str, dict[int, list[list]]] = {"stock": {}, "us": {}, "tgt": {}}
    for row in tables["stockpiles"].sort("frame", "unit_id", maintain_order=True).iter_rows():
        by_unit["stock"].setdefault(row[1], []).append(list(row[2:]))
    for row in tables["unit_states"].sort("frame", "unit_id", maintain_order=True).iter_rows():
        _, frame, unit, fire, move, cloaked, active, stunned, transporter = row
        by_unit["us"].setdefault(frame, []).append(
            [unit, fire, move, int(cloaked), int(active), int(stunned), transporter or -1]
        )
    for row in tables["targets"].sort("frame", "unit_id", maintain_order=True).iter_rows():
        _, frame, unit, kind, target, user = row
        by_unit["tgt"].setdefault(frame, []).append(
            [unit, TARGET_KINDS.index(kind), -1 if target is None else target, int(user)]
        )
    coverage: dict[int, list[dict]] = {}
    for row in tables["coverage"].iter_rows(named=True):
        coverage.setdefault(row["frame"], []).append(
            {
                "t": "cov",
                "f": row["frame"],
                "ally": row["ally_team"],
                "cell": row["cell"],
                "nx": row["columns"],
                "los": row["los"],
                "radar": row["radar"],
            }
        )
    frames = set(damage) | set(health) | set(positions) | set(queues) | set(coverage)
    for per_frame in by_unit.values():
        frames |= set(per_frame)
    for frame in sorted(frames):
        frame_lines = lines.setdefault(frame, [])
        if frame in damage:
            frame_lines.append({"t": "dmg", "f": frame, "rows": damage[frame]})
        if frame in health:
            frame_lines.append({"t": "hp", "f": frame, "units": health[frame]})
        if frame in positions:
            frame_lines.append({"t": "p", "f": frame, "units": positions[frame]})
        frame_lines += queues.get(frame, [])
        for kind, per_frame in by_unit.items():
            if frame in per_frame:
                frame_lines.append({"t": kind, "f": frame, "units": per_frame[frame]})
        frame_lines += coverage.get(frame, [])
    return lines


def _team_stats_rows(team_stats: pl.DataFrame) -> dict[int, list[list]]:
    """Team -> its ``stats`` rows as the widget writes them."""
    rows: dict[int, list[list]] = {}
    for row in team_stats.iter_rows(named=True):
        rows.setdefault(row["team"], []).append(
            [row["frame"], *(_round(row[field], 1) for field in TEAM_STAT_FIELDS)]
        )
    return rows


def feature_lines(
    game: dict, tables: dict[str, pl.DataFrame], unit_def_ids: dict, by_frame: dict
) -> None:
    """Add a game's feature, reclaim and feature type lines to `by_frame` (frame -> lines),
    as the widget writes them: a feature type before the first feature of that type, and in
    a frame the features that appeared, then the reclaim, then the features that went."""
    feature_defs = {feature_def["name"]: feature_def for feature_def in game["feature_defs"] or []}
    written: set[str] = set()
    appeared: dict[int, list[dict]] = {}
    went: dict[int, list[dict]] = {}
    for row in tables["features"].iter_rows(named=True):
        lines = appeared.setdefault(row["created_frame"], [])
        feature_def = feature_defs.get(row["feature_def"], {})
        if row["feature_def"] not in written:
            written.add(row["feature_def"])
            lines.append(
                {
                    "t": "fdef",
                    "d": feature_def.get("feature_def_id"),
                    "name": row["feature_def"],
                    "metal": _round(feature_def.get("metal"), 0),
                    "energy": _round(feature_def.get("energy"), 0),
                    "reclaim_time": _round(feature_def.get("reclaim_time"), 0),
                }
            )
        record = {
            "t": "fcreated",
            "f": row["created_frame"],
            "id": row["feature_id"],
            "d": feature_def.get("feature_def_id"),
            "x": row["x"],
            "z": row["z"],
            "metal": _round(row["metal"], 1),
            "energy": _round(row["energy"], 1),
        }
        if row["resurrect_as"] is not None:
            record["rez"] = unit_def_ids.get(row["resurrect_as"], -1)
        lines.append(record)
        if row["destroyed_frame"] is not None:
            went.setdefault(row["destroyed_frame"], []).append(
                {
                    "t": "fdestroyed",
                    "f": row["destroyed_frame"],
                    "id": row["feature_id"],
                    "metal": _round(row["metal_left"], 1),
                    "energy": _round(row["energy_left"], 1),
                    "reclaim_left": _round(row["reclaim_left"], 3),
                }
            )
    reclaimed: dict[int, list[dict]] = {}
    for row in tables["reclaim"].iter_rows(named=True):
        reclaimed.setdefault(row["frame"], []).append(
            {
                "t": "reclaim",
                "f": row["frame"],
                "id": row["feature_id"],
                "team": row["team"],
                "from": row["from_frame"],
                "metal": _round(row["metal"], 1),
                "energy": _round(row["energy"], 1),
            }
        )
    for frame in sorted(set(appeared) | set(reclaimed) | set(went)):
        by_frame.setdefault(frame, []).extend(
            appeared.get(frame, []) + reclaimed.get(frame, []) + went.get(frame, [])
        )


def _round(value: float | None, digits: int) -> float | int | None:
    if value is None:
        return None
    rounded = round(value, digits)
    return int(rounded) if digits == 0 else rounded


def _short(value: float) -> float | int:
    """A number the widget wrote with ``%.10g``, as JSON reads it back: an integer when it
    is one."""
    rounded = round(value, 6)
    return int(rounded) if rounded == int(rounded) else rounded


_RESOURCE_DIGITS = {
    "metal_income": 1,
    "metal_expense": 1,
    "energy_income": 0,
    "energy_expense": 0,
    "metal_sent": 1,
    "metal_received": 1,
    "metal_excess": 1,
    "energy_sent": 0,
    "energy_received": 0,
    "energy_excess": 0,
    "metal_pull": 1,
    "energy_pull": 0,
    "metal_share": 2,
    "energy_share": 2,
    "convert_capacity": 0,
    "convert_use": 0,
}


def _resource(row: dict, field: str) -> float | int | None:
    digits = _RESOURCE_DIGITS.get(field)
    return row[field] if digits is None else _round(row[field], digits)


# --- the command


def state_files(paths: Iterable[Path]) -> list[Path]:
    """The state files among `paths`, and in the directories among them."""
    found = []
    for path in paths:
        if path.is_dir():
            found += [
                file
                for suffix in STATE_SUFFIXES
                for file in find_files(path, "*" + suffix)
                if suffix != ".jsonl" or not file.name.endswith(".jsonl.gz")
            ]
        else:
            found.append(path)
    return found


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("paths", nargs="*", type=Path, help="state files or directories")
    parser.add_argument("--state-dir", type=Path, help="a directory of date partitions")
    parser.add_argument("--since", type=date.fromisoformat, help="first day (YYYY-MM-DD)")
    parser.add_argument("--until", type=date.fromisoformat, help="day after the last")
    parser.add_argument("--force", action="store_true", help="convert again")
    parser.add_argument(
        "--check",
        action="store_true",
        help="check the state instead: the units rebuilt from the events against every "
        "snapshot, the features, reclaim and builders' work, and sight and radar",
    )


def check_file(path: str | Path) -> dict:
    """The checks of a state file, converted in memory (nothing is written): the units
    rebuilt from the events against the snapshots (`reason8.headless.standing`), from
    format 6 the features, reclaim and builders' work (`reason8.headless.features`), from
    format 7 sight and radar (`reason8.headless.visibility`), and from format 8 damage,
    health, positions, queues and the team statistics (`reason8.headless.army`)."""
    from reason8.headless import army, features, standing, visibility

    game_tables = to_tables(read_lines(path, snapshots=True), replay_name(path))
    result = {"state_file": str(path), **standing.check(game_tables)}
    feature_checks = features.check(game_tables)
    if feature_checks:
        result["features"] = feature_checks
    visibility_checks = visibility.check(game_tables)
    if visibility_checks:
        result["visibility"] = visibility_checks
    army_checks = army.check(game_tables)
    if army_checks:
        result["army"] = army_checks
    return result


def run(args: argparse.Namespace) -> int:
    paths = list(args.paths)
    if args.state_dir:
        paths += find_files(args.state_dir, "*.jsonl.gz", since=args.since, until=args.until)
    ok = True
    for path in state_files(paths):
        try:
            if args.check:
                result = check_file(path)
            else:
                result = convert(path, force=args.force)
        except (OSError, ValueError, pl.exceptions.PolarsError) as error:
            ok = False
            print(f"{path}: {error}", file=sys.stderr, flush=True)
            continue
        print(json.dumps(result), flush=True)
    return 0 if ok else 1
