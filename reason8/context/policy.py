"""The policy table: every order of the decision table with what it was given on or where,
and the entities of the game just before it.

Usage::

    uv run reason8 context policy       # context_v4's games -> data/datasets/policy_v2/

The decision table (`reason8.context.table`, ``context_v4``) says what each order to a
builder or factory was: a unit to build or a job. The policy of ADR 0006 also decides
where a structure goes and what a job is done on, from the units, features and metal spots
of the game one by one. This table adds that to the same orders, with the same keys
(``match_id``, ``player_slot``, ``decision_index``, ``builder_index``) and the same splits:

- the order's **place** (a structure's place and facing, an area's centre and radius) and
  its **target** (the unit or feature a job is on, resolved against the state tables at
  the frame before the order: whose it was, its type, where it was, whether it was
  finished), and for an extractor the **metal spot** it was put on
  (`reason8.game.metal_spots`);
- the **builder's place** at the frame before the order, from the last snapshot of it (5 s
  apart for units that move) or its last unit line;
- how the order was **batched**: the orders of one frame that went to the same units, a
  player's clicks in a factory during one look at it, and the shift-queued runs
  (`batch_index`, `queue_index`);
- per game, the **entity timelines** (`reason8.context.entities`) from which a loader
  rebuilds the units, features, metal spots and visible enemy units at any frame, instead
  of a copy of them per order;
- per game, every **switch of a unit's repeat** (`REPEATS`), from which the samples tell
  whether a factory built its queue over and over (`reason8.context.factory_state`).

docs/reference/context-dataset.md describes the files and columns, and
docs/research/policy-table.md what they hold.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.context import builders, entities, strategy
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import record_chunk
from reason8.game.metal_spots import METAL_SQUARE, maps_metal_spots
from reason8.game.unitdefs import game_unit_defs
from reason8.game.versions import UNIT_RENAMES, current_unit_name
from reason8.headless import tables as state_tables
from reason8.openings import dataset as openings
from reason8.paths import data_dir, file_date
from reason8.replays import tables as replay_tables
from reason8.replays.replay import GAME_SPEED

NAME = "policy_v2"
FORMAT = "reason8.policy/3"
#: The decision table whose games, splits and decisions this table adds to.
DECISION_TABLE = decision_table.NAME
#: Games joined at a time in one process: 50 games of 20 minutes took 3.8 GB, 10 whole
#: games 2.6 GB.
GAMES_PER_CHUNK = 10
#: Chunks joined at once, each in its own process.
WORKERS = 4

KEY = ["match_id", "player_slot", "decision_index"]
ROW_KEY = [*KEY, "builder_index"]

#: Feature ids in commands are offset by the engine's unit limit.
MAX_UNITS = builders.MAX_UNITS
OPTION = replay_tables.OPTION

# What a job's target was at the frame before the order (`target_status`).
OWN, ALLY, ENEMY, GAIA = "own", "ally", "enemy", "gaia"
FEATURE = "feature"
AREA = "area"
DEAD = "dead"  # a unit id whose unit was destroyed before the order
UNKNOWN_UNIT = "no such unit"  # a unit id that names no unit up to the order
UNKNOWN_FEATURE = "no such feature"
GONE_FEATURE = "feature gone"  # a feature that was there and went before the order
FUTURE_FEATURE = "feature not there yet"
TARGET_STATUSES = (
    OWN,
    ALLY,
    ENEMY,
    GAIA,
    FEATURE,
    AREA,
    DEAD,
    UNKNOWN_UNIT,
    UNKNOWN_FEATURE,
    GONE_FEATURE,
    FUTURE_FEATURE,
    "point",
)
RESOLVED = (OWN, ALLY, ENEMY, GAIA, FEATURE, AREA)

#: The columns of the decision table kept on every row.
DECISION_COLUMNS = (
    "match_id",
    "player_slot",
    "decision_index",
    "builder_index",
    "replay",
    "split",
    "map",
    "faction",
    "ally_team",
    "position",
    "skill",
    "frame",
    "seq",
    "kind",
    "answer",
    "unit",
    "count",
    "job",
    "job_command",
    "job_target",
    "via",
    "queued",
    "inserted",
    "targets",
    "builders",
    "builder_id",
    "builder_unit",
    "builder_kind",
    "builder_moves",
    "builder_build_power",
    "cutoff_frame",
    "until_frame",
)


def chunk_decisions(
    orders: pl.DataFrame,
    games: pl.DataFrame,
    commands: pl.DataFrame,
    events: pl.DataFrame,
    types: pl.DataFrame,
) -> pl.DataFrame:
    """The rows of the decision table of some games, without its context columns but with
    the order's ``seq`` in the replay's stream: the same decisions, builders and
    ``decision_index`` as `reason8.context.table.join_chunk` makes.

    The arguments are those of `join_chunk`: `orders` the opening dataset's rows of the
    players with ``replay`` and ``until_frame`` and the build orders after their openings
    (`span_orders`), `commands` the commands with ``targets``."""
    lives = builders.unit_lives(events).collect()
    decisions = builders.player_decisions(orders, commands, lives)
    rows = builders.order_builders(decisions, lives, types, games)
    rows = rows.filter((pl.col("kind") != builders.JOB_KIND) | (pl.col("builders") > 0))
    return rows.with_columns(
        (pl.col("decision_index").rank("dense").over(decision_table.PLAYER) - 1)
        .cast(pl.Int32)
        .alias("decision_index"),
        pl.max_horizontal(pl.col("frame") - 1, pl.lit(0)).cast(pl.Int32).alias("state_frame"),
    )


def with_commands(rows: pl.DataFrame, commands: pl.DataFrame) -> pl.DataFrame:
    """`rows` with the command of each order (joined on ``replay`` and ``seq``): its
    ``options`` and their bits (``shift``, ``ctrl``, ``alt``, ``meta``, ``right``),
    ``params``, ``facing`` and ``command_units``, the unit ids it went to."""
    found = commands.select(
        "replay",
        "seq",
        pl.col("command"),
        pl.col("options").cast(pl.Int32).fill_null(0).alias("options"),
        "params",
        pl.col("facing").cast(pl.Int8),
        pl.col("targets").alias("command_units"),
    ).unique(["replay", "seq"], keep="first")
    options = pl.col("options")
    return rows.join(found, on=["replay", "seq"], how="left").with_columns(
        *[(options & OPTION[name] != 0).alias(name) for name in ("shift", "ctrl", "alt", "meta")],
        (options & OPTION["right"] != 0).alias("right"),
    )


def with_places(rows: pl.DataFrame) -> pl.DataFrame:
    """`rows` (`with_commands`) with the order's place: ``place_x``, ``place_z`` of a
    structure or of the centre of an area job, ``area_radius`` of an area job, and the
    ``target_unit`` or ``target_feature`` id of a job on one unit or feature."""
    params = pl.col("params")
    single = (pl.col("kind") == builders.JOB_KIND) & (params.list.len() == 1)
    first = params.list.first()
    point = params.list.len() >= 3
    return rows.with_columns(
        pl.when(point).then(params.list.get(0, null_on_oob=True)).alias("place_x"),
        pl.when(point).then(params.list.get(2, null_on_oob=True)).alias("place_z"),
        pl.when((pl.col("kind") == builders.JOB_KIND) & (params.list.len() >= 4))
        .then(params.list.get(3, null_on_oob=True))
        .alias("area_radius"),
        pl.when(single & (first < MAX_UNITS)).then(first.cast(pl.Int32)).alias("target_unit"),
        pl.when(single & (first >= MAX_UNITS))
        .then((first - MAX_UNITS).cast(pl.Int32))
        .alias("target_feature"),
    )


def ally_teams(games: pl.DataFrame) -> pl.DataFrame:
    """``replay``, ``team``, ``team_ally_team`` and ``gaia`` of the teams of `games` (the
    state's ``game`` rows)."""
    return (
        games.select("replay", "teams")
        .explode("teams")
        .unnest("teams")
        .select(
            "replay",
            pl.col("team").cast(pl.Int32),
            pl.col("ally_team").cast(pl.Int32).alias("team_ally_team"),
            pl.col("gaia").fill_null(False),
        )
    )


def resolve_unit_targets(
    rows: pl.DataFrame, lives: pl.DataFrame, teams: pl.DataFrame
) -> pl.DataFrame:
    """`rows` (`with_places`) with what their ``target_unit`` was at ``state_frame``:
    ``target_def``, ``target_team``, ``target_finished`` and ``target_side`` (`OWN`,
    `ALLY`, `ENEMY`, `GAIA`, `DEAD` or `UNKNOWN_UNIT`)."""
    wanted = rows.select(
        "replay", pl.col("state_frame").alias("frame"), pl.col("target_unit").alias("unit_id")
    ).filter(pl.col("unit_id").is_not_null())
    found = (
        builders.units_at(wanted.unique(), lives)
        .join(
            teams.rename({"team": "owner"}),
            on=["replay", "owner"],
            how="left",
        )
        .select(
            "replay",
            pl.col("frame").alias("state_frame"),
            pl.col("unit_id").alias("target_unit"),
            pl.col("unit_def").alias("target_def"),
            pl.col("owner").alias("target_team"),
            pl.col("finished").alias("target_finished"),
            "alive",
            "team_ally_team",
            "gaia",
        )
    )
    side = (
        pl.when(pl.col("target_unit").is_null())
        .then(None)
        .when(pl.col("alive").is_null())
        .then(pl.lit(UNKNOWN_UNIT))
        .when(~pl.col("alive"))
        .then(pl.lit(DEAD))
        .when(pl.col("target_team") == pl.col("player_slot"))
        .then(pl.lit(OWN))
        .when(pl.col("gaia"))
        .then(pl.lit(GAIA))
        .when(pl.col("team_ally_team") == pl.col("ally_team"))
        .then(pl.lit(ALLY))
        .otherwise(pl.lit(ENEMY))
    )
    return (
        rows.join(found, on=["replay", "state_frame", "target_unit"], how="left")
        .with_columns(side.alias("target_side"))
        .drop("alive", "team_ally_team", "gaia")
    )


def resolve_feature_targets(rows: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    """`rows` with what their ``target_feature`` was at ``state_frame``: ``feature_def``,
    ``feature_x``, ``feature_z``, ``feature_metal``, ``feature_energy`` (when it appeared)
    and ``feature_status`` (`FEATURE` when it was there, else why not). A feature is there
    from its ``created_frame`` to the frame before its ``destroyed_frame``."""
    found = features.select(
        "replay",
        pl.col("feature_id").alias("target_feature"),
        pl.col("feature_def").cast(pl.String),
        pl.col("x").alias("feature_x"),
        pl.col("z").alias("feature_z"),
        pl.col("metal").alias("feature_metal"),
        pl.col("energy").alias("feature_energy"),
        "created_frame",
        "destroyed_frame",
    )
    # feature ids are used again: the life of the id that is closest to the order
    joined = (
        rows.with_row_index("_row")
        .join(found, on=["replay", "target_feature"], how="left")
        .with_columns(
            pl.when(pl.col("created_frame") > pl.col("state_frame"))
            .then(pl.lit(FUTURE_FEATURE))
            .when(pl.col("destroyed_frame").fill_null(2**31 - 1) <= pl.col("state_frame"))
            .then(pl.lit(GONE_FEATURE))
            .when(pl.col("created_frame").is_not_null())
            .then(pl.lit(FEATURE))
            .when(pl.col("target_feature").is_not_null())
            .then(pl.lit(UNKNOWN_FEATURE))
            .alias("feature_status"),
        )
        .with_columns(
            pl.col("feature_status")
            .replace_strict(
                {FEATURE: 0, GONE_FEATURE: 1, FUTURE_FEATURE: 2, UNKNOWN_FEATURE: 3},
                default=4,
                return_dtype=pl.Int8,
            )
            .alias("_rank"),
            (pl.col("state_frame") - pl.col("created_frame")).abs().alias("_distance"),
        )
        .sort("_row", "_rank", "_distance", nulls_last=True)
        .unique("_row", keep="first", maintain_order=True)
    )
    return joined.drop("_row", "_rank", "_distance", "created_frame", "destroyed_frame")


def target_status(rows: pl.DataFrame) -> pl.DataFrame:
    """`rows` with ``target_status``: what a job pointed at at the frame before it, one of
    `TARGET_STATUSES` (null for build orders), and ``target_resolved``."""
    status = (
        pl.when(pl.col("kind") != builders.JOB_KIND)
        .then(None)
        .when(pl.col("target_unit").is_not_null())
        .then(pl.col("target_side"))
        .when(pl.col("target_feature").is_not_null())
        .then(pl.col("feature_status"))
        .when(pl.col("area_radius").is_not_null())
        .then(pl.lit(AREA))
        .otherwise(pl.lit("point"))
    )
    return rows.with_columns(status.alias("target_status")).with_columns(
        pl.when(pl.col("target_status").is_not_null())
        .then(pl.col("target_status").is_in(RESOLVED))
        .alias("target_resolved")
    )


# --- where units were


def unit_places(
    events: pl.DataFrame, snapshots: pl.DataFrame, positions: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Every place a unit was seen at: ``replay``, ``unit_id``, ``frame``, ``x``, ``z``,
    from the unit lines that have a place (created, finished, idle, destroyed, given), the
    snapshots of units that move or are being built (every ``snapshot_frames``), and from
    state format 8 the `positions` of finished units that move (every second)."""
    columns = ["replay", "unit_id", "frame", "x", "z"]
    lines = events.filter(pl.col("x").is_not_null()).select(columns)
    shots = snapshots.select(columns)
    if positions is not None and positions.height:
        shots = pl.concat(
            [shots, positions.select(columns).cast(shots.schema)], how="vertical_relaxed"
        )
    return (
        pl.concat(
            [
                part.with_columns(
                    pl.col("replay").cast(pl.String),
                    pl.col("unit_id").cast(pl.Int32),
                    pl.col("frame").cast(pl.Int32),
                    pl.col("x").cast(pl.Float32),
                    pl.col("z").cast(pl.Float32),
                )
                for part in (lines, shots)
            ]
        )
        .unique(["replay", "unit_id", "frame"], keep="last")
        .sort("frame")
    )


def with_builder_places(rows: pl.DataFrame, places: pl.DataFrame) -> pl.DataFrame:
    """`rows` with the builder's last known place up to ``state_frame``: ``builder_x``,
    ``builder_z`` and ``builder_place_age`` (frames since it was seen there)."""
    return (
        rows.with_row_index("_row")
        .sort("state_frame")
        .join_asof(
            places.rename(
                {
                    "unit_id": "builder_id",
                    "frame": "_place_frame",
                    "x": "builder_x",
                    "z": "builder_z",
                }
            ),
            left_on="state_frame",
            right_on="_place_frame",
            by=["replay", "builder_id"],
            strategy="backward",
            check_sortedness=False,
        )
        .sort("_row")
        .with_columns(
            (pl.col("state_frame") - pl.col("_place_frame"))
            .cast(pl.Int32)
            .alias("builder_place_age")
        )
        .drop("_row", "_place_frame")
    )


def with_target_places(rows: pl.DataFrame, places: pl.DataFrame) -> pl.DataFrame:
    """`rows` with the target unit's last known place up to ``state_frame``: ``target_x``,
    ``target_z``; a target feature's place where the order has no unit."""
    joined = (
        rows.with_row_index("_row")
        .sort("state_frame")
        .join_asof(
            places.rename(
                {
                    "unit_id": "target_unit",
                    "frame": "_place_frame",
                    "x": "target_x",
                    "z": "target_z",
                }
            ),
            left_on="state_frame",
            right_on="_place_frame",
            by=["replay", "target_unit"],
            strategy="backward",
            check_sortedness=False,
        )
        .sort("_row")
        .drop("_row", "_place_frame")
    )
    return joined.with_columns(
        pl.coalesce("target_x", pl.col("feature_x").cast(pl.Float32)).alias("target_x"),
        pl.coalesce("target_z", pl.col("feature_z").cast(pl.Float32)).alias("target_z"),
    )


# --- metal spots


def with_spots(
    rows: pl.DataFrame, spots: pl.DataFrame, extractors: Sequence[str], radius: float
) -> pl.DataFrame:
    """`rows` with the metal spot nearest to each order to build an extractor (an
    ``answer`` in `extractors`): ``spot`` (its index on the map, null when it is farther
    than `radius`) and ``spot_distance``."""
    is_extractor = pl.col("answer").is_in(list(extractors)) & pl.col("place_x").is_not_null()
    found = rows.with_row_index("_row").filter(is_extractor)
    nearest = np.full(found.height, -1, dtype=np.int32)
    distance = np.full(found.height, np.nan, dtype=np.float32)
    for map_name in found["map"].unique().to_list():
        on_map = spots.filter(pl.col("map") == map_name).sort("spot")
        mask = (found["map"] == map_name).to_numpy()
        if on_map.height == 0:
            continue
        sx, sz = on_map["x"].to_numpy(), on_map["z"].to_numpy()
        px, pz = found["place_x"].to_numpy()[mask], found["place_z"].to_numpy()[mask]
        squared = (px[:, None] - sx[None, :]) ** 2 + (pz[:, None] - sz[None, :]) ** 2
        best = squared.argmin(axis=1)
        nearest[mask] = on_map["spot"].to_numpy()[best]
        distance[mask] = np.sqrt(squared[np.arange(best.size), best])
    found = found.select(
        "_row",
        pl.Series("spot", nearest).replace(-1, None),
        pl.Series("spot_distance", distance),
    ).with_columns(pl.when(pl.col("spot_distance") <= radius).then(pl.col("spot")).alias("spot"))
    return rows.with_row_index("_row").join(found, on="_row", how="left").drop("_row")


#: An extractor order farther than this from every spot's middle is on none: players'
#: extractors are within 64 map units of their spot, and spots at least 167 apart.
SPOT_RADIUS = entities.SPOT_RADIUS
assert SPOT_RADIUS % METAL_SQUARE == 0


def scan_state(stems: Sequence, table: str) -> pl.LazyFrame:
    """One state table of the games of `stems`, with every column of its schema; the games
    of a format without the table add no rows."""
    paths = [state_tables.table_path(stem, table) for stem in stems]
    return state_tables.scan_files([path for path in paths if path.is_file()], table)


# --- factories on repeat


#: Next to the entity timelines: when players switched the repeat of their units on or off.
REPEATS = "repeats"
REPEAT_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "frame": pl.Int32,
    "seq": pl.Int32,  # its place among the orders of the replay's stream
    "on": pl.Boolean,
}


def repeat_switches(commands: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    """The ``REPEAT`` commands of `commands` (with ``targets``) as `REPEAT_SCHEMA` rows, one
    per unit they went to, in the order of the stream. Mobile units have a repeat too. A
    switch that a widget sent counts, since the unit obeys it all the same."""
    return (
        commands.filter(
            pl.col("command") == "REPEAT",
            pl.col("frame").is_not_null(),
            pl.col("params").list.len() > 0,
        )
        .sort("replay", "seq", maintain_order=True)
        .select(
            *("replay", "frame", "seq"),
            pl.col("targets").alias("unit_id"),
            on=pl.col("params").list[0] != 0,
        )
        .explode("unit_id")
        .drop_nulls("unit_id")
        .join(games.select("replay", "match_id"), on="replay", maintain_order="left")
        .select(pl.col(name).cast(dtype) for name, dtype in REPEAT_SCHEMA.items())
    )


# --- batches and queues


#: Clicks in a factory at most this far apart are one look at it. Players' clicks in the
#: same factory with nothing ordered between them are a median of 5 frames apart, and 90%
#: come within this gap; a look rarely has more than the 16 orders a sample keeps.
FACTORY_LOOK_FRAMES = 2 * GAME_SPEED


def with_batches(rows: pl.DataFrame) -> pl.DataFrame:
    """`rows` (one or more per decision, with ``kind``, ``answer``, ``command_units`` and
    ``shift``) with how the player gave the order:

    ``batch_index``
        numbers the player's batches, in stream order: the orders of one frame that went to
        the same builders (a drag of structures, a widget's orders for a list of features),
        and the units a player adds to a factory one click after the other, at most
        `FACTORY_LOOK_FRAMES` apart, with no other order between them. Taking units out of
        the queue is such an order, also within a frame, and a batch of its own;
    ``batch_size``, ``in_batch``
        how many orders the batch has, and the order's place in it (0: first);
    ``queue_index``
        numbers the player's queues: a batch that is not shift-queued, and the shift-queued
        batches to the same units after it.
    """
    player = decision_table.PLAYER
    first = rows.filter(pl.col("builder_index") == 0).sort(*player, "decision_index")
    units = pl.col("command_units").list.sort()
    in_factory = pl.col("kind") == "factory"
    first = first.select(
        *KEY,
        "frame",
        "shift",
        units.alias("_units"),
        in_factory.alias("_in_factory"),
        (in_factory & pl.col("answer").is_not_null()).alias("_adds_to_factory"),
    )
    frames_between = pl.col("frame") - pl.col("frame").shift(1).over(player)
    same_drag = ~pl.col("_in_factory") & (frames_between == 0)
    same_look = (
        pl.col("_adds_to_factory")
        & pl.col("_adds_to_factory").shift(1).over(player)
        & (frames_between <= FACTORY_LOOK_FRAMES)
    )
    same_units = pl.col("_units") == pl.col("_units").shift(1).over(player)
    first = first.with_columns(
        (~(same_units & (same_drag | same_look))).fill_null(True).alias("_new_batch")
    )
    first = first.with_columns(
        (pl.col("_new_batch").cum_sum().over(player) - 1).cast(pl.Int32).alias("batch_index")
    )
    starts = first.filter("_new_batch").with_columns(
        (~pl.col("shift") | (pl.col("_units") != pl.col("_units").shift(1).over(player)))
        .fill_null(True)
        .alias("_new_queue")
    )
    starts = starts.with_columns(
        (pl.col("_new_queue").cum_sum().over(player) - 1).cast(pl.Int32).alias("queue_index")
    ).select(*player, "batch_index", "queue_index")
    batches = (
        # the orders are numbered in their batch as they come, so they have to stay in order
        first.join(starts, on=[*player, "batch_index"], how="left", maintain_order="left")
        .with_columns(
            pl.len().over(*player, "batch_index").cast(pl.Int32).alias("batch_size"),
            pl.int_range(pl.len()).over(*player, "batch_index").cast(pl.Int32).alias("in_batch"),
        )
        .select(*KEY, "batch_index", "batch_size", "in_batch", "queue_index")
    )
    return rows.join(batches, on=KEY, how="left", maintain_order="left")


# --- the build


#: The columns of the policy table's rows, in this order.
ROW_COLUMNS = (
    *DECISION_COLUMNS,
    "state_frame",
    "command",
    "options",
    "shift",
    "ctrl",
    "alt",
    "meta",
    "right",
    "params",
    "facing",
    "place_x",
    "place_z",
    "area_radius",
    "spot",
    "spot_distance",
    "target_unit",
    "target_feature",
    "target_status",
    "target_resolved",
    "target_def",
    "target_team",
    "target_finished",
    "target_x",
    "target_z",
    "feature_def",
    "feature_metal",
    "feature_energy",
    "builder_x",
    "builder_z",
    "builder_place_age",
    "batch_index",
    "batch_size",
    "in_batch",
    "queue_index",
)


def extractor_types(games: Sequence[str], content: Path) -> list[str]:
    """The unit types (today's names) that extract metal in any of the game versions."""
    found: set[str] = set()
    for game in sorted(set(games)):
        defs = game_unit_defs(content, game)
        found |= {
            current_unit_name(name)
            for name, unit in defs.items()
            if unit.number("extractsmetal") > 0
        }
    return sorted(found)


def join_chunk(
    chunk: pl.DataFrame,
    *,
    source: Path,
    states: Path,
    tables: Path,
    types: pl.DataFrame,
    spots: pl.DataFrame,
    extractors: Sequence[str],
    span_frames: int,
) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    """The rows of the policy table (`ROW_COLUMNS`) and the entity timelines
    (`reason8.context.entities.TIMELINES`) with the `REPEATS` of a chunk of games of the
    decision table's ``games.parquet`` (with ``replay``)."""
    names = chunk["replay"].to_list()
    stems = [decision_table.state_stem(states, name) for name in names]
    # only the days of the chunk's games: opening a source reads the files of each of its
    # days, and a chunk is read from the days of its games alone
    days = [file_date(name) for name in names]
    dated = bool(days) and None not in days
    replay_source = replay_tables.open_source(
        tables,
        since=min(days) if dated else None,
        until=max(days) + timedelta(days=1) if dated else None,
        replays=names,
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
        log=lambda _: None,
    )
    in_span = pl.col("frame").is_null() | (pl.col("frame") <= span_frames)
    commands = builders.command_units(
        replay_source.scan(replay_tables.COMMANDS, names)
        .filter(in_span)
        .select(builders.COMMAND_COLUMNS),
        replay_source.scan(replay_tables.SELECTIONS, names).filter(in_span),
    ).collect()
    orders = (
        decision_table.source_rows(source, chunk["match_id"].to_list())
        .join(chunk.lazy().select("match_id", "replay", "until_frame"), on="match_id")
        .with_columns(pl.coalesce("until_frame", "cutoff_frame").alias("until_frame"))
        .collect()
    )
    orders = decision_table.span_orders(orders, commands)

    def read(table: str) -> pl.DataFrame:
        return scan_state(stems, table).with_columns(pl.col("replay").cast(pl.String)).collect()

    events = read("events")
    game_rows = scan_state(stems, "game").collect()
    teams = ally_teams(game_rows)
    rows = chunk_decisions(orders, chunk, commands, events, types)
    # the player's ally team as the re-simulated game has it
    rows = rows.drop("ally_team", strict=False).join(
        teams.select(
            "replay",
            pl.col("team").alias("player_slot"),
            pl.col("team_ally_team").alias("ally_team"),
        ),
        on=["replay", "player_slot"],
        how="left",
    )
    rows = with_places(with_commands(rows, commands))
    repeats = repeat_switches(commands, chunk)
    del commands, orders
    lives = builders.unit_lives(events).collect()
    rows = resolve_unit_targets(rows, lives, teams)
    del lives, teams
    features = read("features")
    rows = target_status(resolve_feature_targets(rows, features))
    snapshots = read("units").filter(pl.col("frame") <= span_frames)
    positions = entities.position_rows(
        [state_tables.table_path(stem, "positions") for stem in stems],
        chunk["match_id"].to_list(),
        span_frames,
    )
    # the places of the builders and targets only: positions are of every unit each second
    wanted = (
        pl.concat(
            [
                rows.select("match_id", pl.col("builder_id").cast(pl.Int32).alias("unit_id")),
                rows.select("match_id", pl.col("target_unit").cast(pl.Int32).alias("unit_id")),
            ]
        )
        .drop_nulls()
        .unique()
    )
    places = unit_places(
        events,
        snapshots,
        positions.join(wanted, on=["match_id", "unit_id"], how="semi").join(
            chunk.select("match_id", "replay"), on="match_id"
        ),
    )
    rows = with_target_places(with_builder_places(rows, places), places)
    del wanted, places
    rows = with_spots(rows, spots, extractors, SPOT_RADIUS)
    rows = with_batches(rows)
    renames = {name: current_unit_name(name) for name in UNIT_RENAMES}
    rows = rows.with_columns(
        pl.col("target_def").replace(renames),
    ).select(ROW_COLUMNS)

    moving = (
        game_rows.select("replay", "unit_defs")
        .explode("unit_defs")
        .unnest("unit_defs")
        .select("replay", pl.col("name").alias("unit_def"), (~pl.col("static")).alias("moves"))
    )
    lines = entities.timelines(
        events,
        snapshots,
        features,
        read("reclaim"),
        read("visibility"),
        read("work"),
        moving,
        chunk.select("replay", "match_id"),
        positions=positions,
        health=read("health").filter(pl.col("frame") <= span_frames),
        versions=game_rows.select(pl.col("replay").cast(pl.String), "version"),
        coverage=read("coverage").filter(pl.col("frame") <= span_frames),
    )
    return rows, {**lines, REPEATS: repeats}


def _join_chunk_to(path: Path, chunk: pl.DataFrame, settings: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    rows, lines = join_chunk(chunk, **settings)
    staging = path.with_name(path.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    rows.sort(*ROW_KEY).write_parquet(staging / "rows.parquet")
    for name, frame in lines.items():
        frame.write_parquet(staging / f"{name}.parquet")
    record_chunk(staging, destination=path)
    staging.rename(path)
    return {"games": chunk.height, "rows": rows.height, "seconds": time.monotonic() - started}


def team_rows(states: Path, games: pl.DataFrame) -> pl.DataFrame:
    """``match_id``, ``team``, ``ally_team`` of every team of `games` (Gaia left out)."""
    frames = []
    for match_id, replay in games.select("match_id", "replay").iter_rows():
        stem = decision_table.state_stem(states, replay)
        game = scan_state([stem], "game").select("teams", "map_x", "map_z").collect()
        frames.append(
            game.explode("teams")
            .unnest("teams")
            .filter(~pl.col("gaia").fill_null(False))
            .select(
                pl.lit(match_id, dtype=pl.Int64).alias("match_id"),
                pl.col("team").cast(pl.Int16),
                pl.col("ally_team").cast(pl.Int16),
                pl.col("map_x").cast(pl.Int32),
                pl.col("map_z").cast(pl.Int32),
            )
        )
    return pl.concat(frames)


def build_policy_table(
    out_dir: Path,
    *,
    decisions: Path,
    source: Path,
    states: Path,
    tables: Path,
    content: Path,
    workers: int = WORKERS,
    games_per_chunk: int = GAMES_PER_CHUNK,
    limit: int | None = None,
    spots: pl.DataFrame | None = None,
    extractors: Sequence[str] | None = None,
    log=lambda message: print(message, file=sys.stderr),
) -> dict[str, Any]:
    """Build the policy table for the games of the decision table `decisions`; return its
    manifest. `source` is the opening dataset, `states` the state tables, `tables` the
    replay tables and `content` the game's content directory (unit files and maps).
    `limit` keeps the first games of each split, for a quick build. `spots` (the metal
    spots, `reason8.game.metal_spots.SPOT_SCHEMA`) and `extractors` (the unit types that
    extract metal) are read from `content` unless given.

    `workers` processes join `games_per_chunk` games each at a time, which bounds the
    memory; each chunk is written to ``<out_dir>.building/parts`` when done, and a stopped
    build keeps them and goes on with the rest."""
    started = time.monotonic()
    decision_manifest = json.loads((decisions / "manifest.json").read_text())
    span_frames = decision_manifest["span"]["seconds"] * GAME_SPEED
    games = (
        pl.read_parquet(decisions / "games.parquet")
        .filter(pl.col("status") == decision_table.INCLUDED)
        .with_columns(pl.col("replay_file_name").str.replace(r"\.sdfz$", "").alias("replay"))
        .sort("match_id")
    )
    if limit is not None:
        games = games.group_by("split", maintain_order=True).head(limit).sort("match_id")
    types = pl.read_parquet(decisions / "builder_types.parquet")
    if spots is None:
        spots = maps_metal_spots(games["map"].unique().to_list(), content / "maps")
    if extractors is None:
        extractors = extractor_types(games["game"].unique().to_list(), content)
    extractors = list(extractors)
    settings = {
        "source": source,
        "states": states,
        "tables": tables,
        "types": types,
        "spots": spots,
        "extractors": extractors,
        "span_frames": span_frames,
    }
    work_dir = out_dir.with_name(out_dir.name + ".building")
    (work_dir / "parts").mkdir(parents=True, exist_ok=True)
    if (work_dir / "timelines").exists():
        shutil.rmtree(work_dir / "timelines")
    chunks = [
        games.slice(start, games_per_chunk) for start in range(0, games.height, games_per_chunk)
    ]
    parts = [
        work_dir / "parts" / f"part-{chunk['match_id'][0]}-{chunk['match_id'][-1]}"
        for chunk in chunks
    ]
    todo = [(part, chunk) for part, chunk in zip(parts, chunks, strict=True) if not part.is_dir()]
    done = games.height - sum(chunk.height for _, chunk in todo)
    log(f"{done} of {games.height} games joined before; {len(todo)} chunks to go")
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = [pool.submit(_join_chunk_to, part, chunk, settings) for part, chunk in todo]
        for future in as_completed(futures):
            result = future.result()
            done += result["games"]
            log(
                f"{done} of {games.height} games joined "
                f"({result['seconds']:.0f} s for {result['games']})"
            )

    splits = games.select("match_id", "split")
    counts: dict[str, Any] = {"rows": {}, "decisions": {}, "games": {}}
    (work_dir / "timelines").mkdir()
    # the parts are in the order of their games and sorted within: appended one at a time
    # they make files sorted by game, which a loader reads a game at a time
    for split, _ in openings.SPLITS:
        ids = splits.filter(pl.col("split") == split)["match_id"].implode()
        decision_table.append_parts(
            [part / "rows.parquet" for part in parts],
            work_dir / f"{split}.parquet",
            lambda frame, split=split: frame.filter(pl.col("split") == split),
        )
        for name in (*entities.TIMELINES, REPEATS):
            (work_dir / "timelines" / name).mkdir(exist_ok=True)
            decision_table.append_parts(
                [part / f"{name}.parquet" for part in parts],
                work_dir / "timelines" / name / f"{split}.parquet",
                lambda frame, ids=ids: frame.filter(pl.col("match_id").is_in(ids)),
            )
        written = pl.scan_parquet(work_dir / f"{split}.parquet")
        counts["rows"][split] = written.select(pl.len()).collect().item()
        counts["decisions"][split] = (
            written.filter(pl.col("builder_index") == 0).select(pl.len()).collect().item()
        )
        counts["games"][split] = splits.filter(pl.col("split") == split).height

    all_rows = pl.scan_parquet([work_dir / f"{split}.parquet" for split, _ in openings.SPLITS])
    counts["resolved"] = resolved_counts(all_rows)
    roles = decision_manifest["unit_roles"]["roles"]
    factory_types = (
        types.filter(pl.col("builder_kind") == builders.FACTORY)["builder_unit"].unique().to_list()
    )
    # only what the summaries read: the build orders, and the units' types and lives
    strategies = strategy.strategy_rows(
        all_rows.filter(pl.col("builder_index") == 0, pl.col("kind") != builders.JOB_KIND)
        .select(
            "match_id", "player_slot", "decision_index", "builder_index", "kind", "count", "answer"
        )
        .collect(),
        pl.scan_parquet(
            [work_dir / "timelines" / "units" / f"{split}.parquet" for split, _ in openings.SPLITS]
        )
        .select(
            "match_id", "unit_id", "unit_def", "team", "from_frame", "finished_frame", "until_frame"
        )
        .collect(),
        factory_types,
        roles,
        games.select("match_id", "until_frame"),
    )
    strategies.write_parquet(work_dir / "strategies.parquet")
    spots.write_parquet(work_dir / "metal_spots.parquet")
    team_rows(states, games).write_parquet(work_dir / "teams.parquet")
    vocabulary = sorted(
        set(
            pl.scan_parquet(work_dir / "timelines" / "units" / "*.parquet")
            .select("unit_def")
            .unique()
            .collect()["unit_def"]
            .to_list()
        )
    ) + [entities.RADAR_BLIP]
    pl.DataFrame({"type": list(range(len(vocabulary))), "unit_def": vocabulary}).with_columns(
        pl.col("unit_def").is_in(extractors).alias("extractor")
    ).write_parquet(work_dir / "unit_types.parquet")
    games.select("match_id", "replay", "map", "split", "until_frame", "game").write_parquet(
        work_dir / "games.parquet"
    )
    types.write_parquet(work_dir / "builder_types.parquet")
    shutil.rmtree(work_dir / "parts")
    sizes = {
        path.relative_to(work_dir).as_posix(): path.stat().st_size
        for path in sorted(work_dir.rglob("*.parquet"))
    }
    manifest = {
        "format": FORMAT,
        "name": out_dir.name,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": openings._code_version(),
        "decision_table": {
            "name": decision_manifest.get("name"),
            "built_at": decision_manifest.get("built_at"),
            "code": decision_manifest.get("code"),
        },
        "span_frames": span_frames,
        "spot_radius": SPOT_RADIUS,
        "extractors": extractors,
        "strategy": {
            "opening_orders": strategy.OPENING_ORDERS,
            "minutes": list(strategy.MINUTES),
            "roles": roles,
        },
        "target_statuses": list(TARGET_STATUSES),
        "resolved": list(RESOLVED),
        "counts": counts,
        "bytes": sizes,
        "build_seconds": round(time.monotonic() - started),
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(work_dir, out_dir)
    return manifest


def resolved_counts(rows: pl.LazyFrame) -> dict[str, Any]:
    """Per kind of order, how many decisions there are and how many have a place or a
    resolved target: structures a place (and extractors a metal spot), jobs a target found
    in the state at the frame before them."""
    first = rows.filter(pl.col("builder_index") == 0)
    by_job = (
        first.filter(pl.col("kind") == builders.JOB_KIND)
        .group_by("job_command", "job_target", "target_status")
        .len()
        .sort("job_command", "job_target", "target_status")
        .collect()
    )
    structures = (
        first.filter(pl.col("kind") == "structure")
        .select(
            pl.len().alias("orders"),
            pl.col("place_x").is_not_null().sum().alias("with_place"),
            pl.col("spot_distance").is_not_null().sum().alias("extractors"),
            pl.col("spot").is_not_null().sum().alias("extractors_on_a_spot"),
        )
        .collect()
    )
    places = (
        first.filter(pl.col("builder_id").is_not_null())
        .select(
            pl.len().alias("orders_with_a_builder"),
            pl.col("builder_x").is_not_null().sum().alias("with_builder_place"),
        )
        .collect()
    )
    return {
        "structures": structures.row(0, named=True),
        "builder_places": places.row(0, named=True),
        "jobs": [row for row in by_job.iter_rows(named=True)],
    }


def dataset_dir(name: str = NAME) -> Path:
    return data_dir() / "datasets" / name


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, default=dataset_dir())
    parser.add_argument(
        "--decisions", type=Path, default=decision_table.dataset_dir(), help="the decision table"
    )
    parser.add_argument(
        "--source", type=Path, default=openings.dataset_dir(), help="the opening dataset"
    )
    parser.add_argument("--state-dir", type=Path, default=decision_table.state_dir())
    parser.add_argument(
        "--tables", type=Path, default=None, help="the replay tables (default: <data dir>/tables)"
    )
    parser.add_argument(
        "--content",
        type=Path,
        default=None,
        help="the game's content directory (default: <data dir>/bar)",
    )
    parser.add_argument(
        "--workers", type=int, default=WORKERS, help=f"chunks joined at once (default: {WORKERS})"
    )
    parser.add_argument(
        "--games-per-chunk",
        type=int,
        default=GAMES_PER_CHUNK,
        help=f"games a worker joins at a time (default: {GAMES_PER_CHUNK})",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N games of each split"
    )


def run(args: argparse.Namespace) -> int:
    manifest = build_policy_table(
        args.out,
        decisions=args.decisions,
        source=args.source,
        states=args.state_dir,
        tables=args.tables or replay_tables.tables_dir(),
        content=args.content or data_dir() / "bar",
        workers=args.workers,
        games_per_chunk=args.games_per_chunk,
        limit=args.limit,
    )
    print(json.dumps(manifest["counts"], indent=2))
    return 0
