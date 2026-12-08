"""Build the decision table: every order given to builders in a game, build orders and
jobs, with the builders that got it and the game state at its frame.

Usage::

    uv run reason8 context build        # the re-simulated games of the sample -> context_v5/
    uv run reason8 context build --out data/datasets/context_try --sample other.parquet

The build orders are the rows of the opening dataset (`reason8.openings.dataset`,
``openings_v2``) of the games of the context sample (``<data dir>/logs/context-sample.
parquet``) that have been re-simulated, and the build orders after each opening taken
from the commands by the same numbering: the same players and the same splits. The job
orders of builders (assist, reclaim, repair, resurrect) come from the replay tables, and
every order goes to the builders the command reached (`reason8.context.builders`): one row
per order and builder. Each row gets the state of the player's team and of its allies as
the game wrote it just before the order (`state_frame`, the frame before the order's):
what the bot can read for its own team and its allies through the engine's AI interface
(ADR 0008). Nothing about the enemy and nothing about what anyone could see is used.

The state comes from the Parquet tables of the re-simulated games
(`reason8.headless.tables`; format 8, ``<data dir>/state-v8``, by default: whole games,
resources every second), and the joins are Polars
joins: resources by ``join_asof`` on the frame, units standing by summing the changes the
unit events make (`unit_changes`), the same units `reason8.headless.standing` rebuilds,
and build power the same way. Building again reads whatever games are re-simulated by
then and rewrites the table. docs/reference/context-dataset.md describes every column.

The output, in ``<data dir>/datasets/context_v5/``:

``train.parquet``, ``validation.parquet``, ``test.parquet``
    One row per order and builder (``decision_index``, ``builder_index``): the columns of
    the opening dataset, the answer, the builder, ``replay``, ``state_frame``,
    ``resources_frame`` and the context columns. Which orders start a step is not stored:
    the measurement numbers the steps when it loads the rows
    (`reason8.openings.dataset.step_index` with the answer), as the opening models do.
``builder_types.parquet``
    The unit types with build power of the game versions used: kind, build power, build
    list and jobs, from which the models' mask is made.
``games.parquet``
    One row per game of the sample, with why a game is not in the table yet.
``splits/<split>.txt``
    The match ids of each split.
``manifest.json``
    The sample, the source dataset, the context groups and their columns, the counts and
    the code version.

The context columns come in groups (`GROUPS`) that a model can switch on and off:
``time``, ``pace``, ``economy``, ``wind``, ``own_units`` and ``allies`` (the state, the
same for every builder of an order; `STATE_GROUPS`), ``builder`` (its kind, type,
whether it moves and its previous answer), ``build_power`` (the builder's, and the team's
finished and idle builders' by kind), ``skill`` and ``queued`` (what the team's factories
and builders have queued, `reason8.context.queued`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from reason8.context import builders, inputs_and_answers, queued
from reason8.context.sample import description_path, sample_file
from reason8.game.maps import MapMetadata, load_map_list
from reason8.game.positions import position_of, spot_radii
from reason8.headless import tables as state_tables
from reason8.headless.state import RESOURCE_LINES_FORMAT
from reason8.openings import dataset as openings
from reason8.openings.extract import OPENING_SECONDS, unit_role
from reason8.paths import data_dir, partition
from reason8.replays import tables as replay_tables
from reason8.replays.replay import GAME_SPEED

NAME = "context_v5"
FORMAT = "reason8.context/5"
SOURCE_DATASET = openings.NAME
#: How far into each game the table goes by default: to the end of its state, the whole
#: game in state format 8 (a span longer than any game; format 7 games stop at 20 minutes,
#: `--span 1200` builds the table they made). `OPENING` keeps only the openings.
WHOLE_GAME_SECONDS = 4 * 60 * 60
WHOLE = "whole"
OPENING = "opening"
#: The data directory's area of the re-simulated games (`reason8 sync`): state format 8.
STATE_AREA = "state-v8"
#: The last table of the openings only, which `reason8 context measure` reads by default:
#: it holds every step in memory, which the whole-game table's steps do not fit in.
OPENING_TABLE = "context_v2"

# Why a game of the sample is not in the table (games.parquet, column `status`).
INCLUDED = "ok"
NOT_SIMULATED = "not re-simulated yet"
OLD_FORMAT = "state before format 5"
SHORT_STATE = "state ends before the opening does"
NOT_IN_DATASET = "no openings in the opening dataset"
NOT_PARSED = "replay not in the replay tables"

RESOURCES = state_tables.RESOURCE_FIELDS  # metal, metal_storage, ... energy_expense
COMMANDER = "com"
OTHER = "other"
ROLE_COVERAGE = 0.99
#: Games joined at a time. A row has hundreds of columns of unit counts and a game hundreds
#: of thousands of rows; joining 10 whole games took 4.3 GB, 50 games of 20 minutes 8 GB.
GAMES_PER_CHUNK = 4

LIFE_KINDS = ("created", "finished", "destroyed", "given")
PLAYER = ["match_id", "player_slot"]


def unit_counts_columns(prefix: str, roles: Sequence[str]) -> list[str]:
    return [f"{prefix}_{state}_{role}" for role in roles for state in ("done", "building")]


def groups(
    roles: Sequence[str], factory: Sequence[str] = (), construction: Sequence[str] = ()
) -> dict[str, list[str]]:
    """The context columns of each group, for the unit types `roles` (`OTHER` included),
    with the types queued in factories `factory` and in other builders `construction`
    (`reason8.context.queued`)."""
    return {
        "time": ["time_s"],
        "pace": ["since_previous_s"],
        "economy": list(RESOURCES),
        "wind": ["wind", "wind_min", "wind_max"],
        "own_units": unit_counts_columns("own", roles),
        "allies": [f"allies_{name}" for name in RESOURCES] + unit_counts_columns("allies", roles),
        "builder": ["builder_kind", "builder_role", "builder_moves", "builder_previous"],
        "build_power": [
            "builder_build_power",
            "team_build_power",
            *builders.power_columns("team_build_power"),
            "idle_build_power",
            *builders.power_columns("idle_build_power"),
        ],
        "skill": ["skill"],
        "queued": queued.columns(factory, construction),
    }


#: The context columns that hold names, not numbers.
CATEGORICAL = ("builder_kind", "builder_role", "builder_previous")


GROUPS = tuple(groups([]))
#: The groups `join_state` adds: the state of the game, the same for every builder.
STATE_GROUPS = ("time", "pace", "economy", "wind", "own_units", "allies")


def sample_drawn(sample_path: Path | None) -> dict[str, Any] | None:
    """How the sample was drawn, from the file `reason8 context sample` writes next to it:
    the rule, the seed, the counts and the source dataset; None for a sample drawn by hand."""
    if sample_path is None or not description_path(sample_path).exists():
        return None
    description = json.loads(description_path(sample_path).read_text())
    return {key: description.get(key) for key in ("rule", "seed", "counts", "source", "drawn_at")}


def state_dir() -> Path:
    """The state tables of the re-simulated games (state format 8) the tables are built
    from."""
    return data_dir() / STATE_AREA


# --- the unit types


def unit_roles(units: Iterable[str] | pl.Series, coverage: float = ROLE_COVERAGE) -> list[str]:
    """The unit types (names without faction prefix) that make up `coverage` of `units`,
    most frequent first, then the commander and `OTHER`."""
    names = units if isinstance(units, pl.Series) else pl.Series("unit", list(units), pl.String)
    # each name once with how often it comes: the units are tens of millions, their names
    # a few hundred
    counts: Counter[str] = Counter()
    for name, count in names.cast(pl.String).value_counts().iter_rows():
        counts[unit_role(name)] += count
    total = sum(counts.values())
    roles: list[str] = []
    covered = 0
    for role, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if covered >= coverage * total:
            break
        roles.append(role)
        covered += count
    return [role for role in roles if role not in (COMMANDER, OTHER)] + [COMMANDER, OTHER]


def role_expression(column: str, roles: Sequence[str]) -> pl.Expr:
    """The type of the units in `column` (unit names) as one of `roles`; `OTHER` for the rest."""
    prefix = pl.col(column).cast(pl.String).str.slice(0, 3)
    role = (
        pl.when(prefix.is_in(["arm", "cor", "leg"]))
        .then(pl.col(column).cast(pl.String).str.slice(3))
        .otherwise(pl.col(column).cast(pl.String))
    )
    return pl.when(role.is_in(list(roles))).then(role).otherwise(pl.lit(OTHER))


def merged_roles(first: Sequence[str], second: Sequence[str]) -> list[str]:
    """The unit types of `first` (from `unit_roles`), then those of `second` it lacks, then
    the commander and `OTHER`."""
    found = [role for role in first if role not in (COMMANDER, OTHER)]
    found += [role for role in second if role not in (*found, COMMANDER, OTHER)]
    return [*found, COMMANDER, OTHER]


# --- what stands: the changes the unit events make


def unit_changes(events: pl.LazyFrame | pl.DataFrame) -> pl.LazyFrame:
    """Every change to the units a team has: replay, frame, team, unit_def, finished, change.

    `events` is the ``events`` table of one or more games, in the order it was written.
    A unit counts for its team from its ``created`` line, as unfinished until its
    ``finished`` line, for the new team after ``given``, and no more after ``destroyed``.
    A unit id used again starts a new life. Summed up to a frame, the changes give the
    units `reason8.headless.standing.standing_units()` rebuilds for that frame.
    """
    unit = ["replay", "unit_id", "life"]
    kind = pl.col("kind")
    life = (
        events.lazy()
        .with_row_index("order")
        .with_columns(pl.col("replay").cast(pl.String), kind.cast(pl.String))
        .filter(kind.is_in(LIFE_KINDS))
        .with_columns(
            (kind == "created").cast(pl.Int32).cum_sum().over("replay", "unit_id").alias("life")
        )
        .filter(pl.col("life") > 0)
        .with_columns(
            pl.when(kind.is_in(["created", "given"]))
            .then(pl.col("team"))
            .forward_fill()
            .over(unit)
            .alias("owner"),
            ((kind == "finished").cast(pl.Int32).cum_sum().over(unit) > 0).alias("finished_now"),
            ((kind == "destroyed").cast(pl.Int32).cum_sum().over(unit) > 0).alias("gone"),
        )
        .with_columns(
            pl.col("owner").shift(1).over(unit).alias("owner_before"),
            pl.col("finished_now").shift(1).over(unit).fill_null(False).alias("finished_before"),
            pl.col("gone").shift(1).over(unit).fill_null(False).alias("gone_before"),
        )
        # nothing changes for a unit that is gone, or that is finished again
        .filter(~pl.col("gone_before"))
        .filter(~((kind == "finished") & pl.col("finished_before")))
    )
    columns = ["replay", "frame", "team", "unit_def", "finished", "change"]

    def change(condition: pl.Expr, team: str, finished: pl.Expr, amount: int) -> pl.LazyFrame:
        return life.filter(condition).select(
            "replay",
            "frame",
            pl.col(team).alias("team"),
            pl.col("unit_def").cast(pl.String),
            finished.alias("finished"),
            pl.lit(amount, dtype=pl.Int32).alias("change"),
        )

    return pl.concat(
        [
            change(kind == "created", "team", pl.lit(False), 1),
            change(kind == "finished", "owner_before", pl.lit(False), -1),
            change(kind == "finished", "owner_before", pl.lit(True), 1),
            change(kind == "given", "owner_before", pl.col("finished_before"), -1),
            change(kind == "given", "team", pl.col("finished_before"), 1),
            change(kind == "destroyed", "owner_before", pl.col("finished_before"), -1),
        ]
    ).select(
        pl.col("replay"),
        pl.col("frame").cast(pl.Int32),
        pl.col("team").cast(pl.Int32),
        *columns[3:],
    )


def running_counts(
    changes: pl.DataFrame, key: str, prefix: str, roles: Sequence[str]
) -> pl.DataFrame:
    """Units per `key` (team or ally team) after each frame with a change, as columns
    ``<prefix>_done_<role>`` and ``<prefix>_building_<role>``, one row per replay, key and
    frame."""
    names = unit_counts_columns(prefix, roles)
    if changes.is_empty():
        return pl.DataFrame(
            schema={"replay": pl.String, key: pl.Int32, "frame": pl.Int32}
            | dict.fromkeys(names, pl.Int32)
        )
    long = (
        changes.with_columns(
            pl.concat_str(
                pl.lit(prefix + "_"),
                pl.when("finished").then(pl.lit("done")).otherwise(pl.lit("building")),
                pl.lit("_"),
                role_expression("unit_def", roles),
            ).alias("column")
        )
        .group_by("replay", key, "frame", "column")
        .agg(pl.col("change").sum())
    )
    wide = long.pivot(on="column", index=["replay", key, "frame"], values="change")
    missing = [name for name in names if name not in wide.columns]
    return (
        wide.with_columns(pl.lit(0, dtype=pl.Int32).alias(name) for name in missing)
        .select("replay", key, "frame", *names)
        .sort("replay", key, "frame")
        .with_columns(pl.col(names).fill_null(0).cum_sum().over("replay", key).cast(pl.Int32))
    )


# --- the join


def with_times(orders: pl.DataFrame) -> pl.DataFrame:
    """Add ``state_frame``, ``time_s`` and ``since_previous_s`` (the time since the
    player's last build order in an earlier frame)."""
    # the player's last order in an earlier frame: the orders of one frame are given at once,
    # and an order in the frame of the step before it starts a new step only if its unit
    # differs, so the time since an order of the same frame would give the unit away
    previous = pl.col("frame").shift(1)
    earlier_frame = pl.when(pl.col("frame") != previous).then(previous).forward_fill().over(PLAYER)
    order = "decision_index" if "decision_index" in orders.columns else "order_index"
    return orders.sort(*PLAYER, order).with_columns(
        pl.max_horizontal(pl.col("frame") - 1, pl.lit(0)).cast(pl.Int32).alias("state_frame"),
        (pl.col("frame") / GAME_SPEED).cast(pl.Float32).alias("time_s"),
        ((pl.col("frame") - earlier_frame) / GAME_SPEED).cast(pl.Float32).alias("since_previous_s"),
    )


def join_state(
    orders: pl.DataFrame,
    games: pl.DataFrame,
    resources: pl.LazyFrame | pl.DataFrame,
    events: pl.LazyFrame | pl.DataFrame,
    roles: Sequence[str],
    changes: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """The orders of some games with the state of their team and allies before each order.

    `orders` are rows of the opening dataset with ``replay`` (the state's name for the
    game), after `with_times`; `games` has a row per game of the state's ``game`` table
    (``replay``, ``wind_min``, ``wind_max``, ``teams``); `resources` and `events` are those
    tables of the same games. The state of an order is the one written at the end of
    ``state_frame``, the frame before the order's: the last resources line up to it (at
    most a second old; its frame is ``resources_frame``) and the units after its events.
    `changes` are the `unit_changes` of `events`, for a caller that has them already.
    Returns the rows in the order of `orders` with the columns of `groups(roles)`.
    """
    teams = (
        games.select("replay", "teams")
        .explode("teams")
        .unnest("teams")
        .select("replay", pl.col("team").cast(pl.Int32), pl.col("ally_team").cast(pl.Int32))
    )
    decisions = (
        orders.with_row_index("_row")
        .with_columns(pl.col("player_slot").cast(pl.Int32).alias("team"))
        .join(teams.rename({"ally_team": "state_ally_team"}), on=["replay", "team"], how="left")
        .join(games.select("replay", "wind_min", "wind_max"), on="replay", how="left")
        .sort("state_frame")
    )

    resources = (
        resources.lazy()
        .select(
            pl.col("replay").cast(pl.String),
            pl.col("frame").cast(pl.Int32),
            pl.col("team").cast(pl.Int32),
            *[pl.col(name) for name in RESOURCES],
            "wind",
        )
        .collect()
    )
    own_resources = resources.rename({"frame": "resources_frame"}).sort("resources_frame")
    side_resources = (
        resources.join(teams, on=["replay", "team"])
        .group_by("replay", "ally_team", "frame")
        .agg(pl.col(name).sum().alias(f"side_{name}") for name in RESOURCES)
        .rename({"ally_team": "state_ally_team", "frame": "side_resources_frame"})
        .sort("side_resources_frame")
    )

    if changes is None:
        changes = unit_changes(events).collect()
    own_units = running_counts(changes, "team", "own", roles).rename({"frame": "units_frame"})
    side_changes = changes.join(teams, on=["replay", "team"]).drop("team")
    side_units = running_counts(side_changes, "ally_team", "side", roles).rename(
        {"ally_team": "state_ally_team", "frame": "side_units_frame"}
    )
    own_names = unit_counts_columns("own", roles)
    side_names = unit_counts_columns("side", roles)

    def asof(left: pl.DataFrame, right: pl.DataFrame, by: list[str], on: str) -> pl.DataFrame:
        return left.join_asof(
            right.sort(on),
            left_on="state_frame",
            right_on=on,
            by=by,
            strategy="backward",
            check_sortedness=False,
        )

    joined = asof(decisions, own_resources, ["replay", "team"], "resources_frame")
    joined = asof(joined, side_resources, ["replay", "state_ally_team"], "side_resources_frame")
    joined = asof(joined, own_units, ["replay", "team"], "units_frame")
    joined = asof(joined, side_units, ["replay", "state_ally_team"], "side_units_frame")
    joined = joined.with_columns(pl.col(own_names + side_names).fill_null(0))
    allies = [
        (pl.col(f"side_{name}") - pl.col(name)).alias(f"allies_{name}") for name in RESOURCES
    ] + [
        (pl.col(side) - pl.col(own)).cast(pl.Int32).alias(f"allies{own.removeprefix('own')}")
        for own, side in zip(own_names, side_names, strict=True)
    ]
    found = groups(roles)
    context = [name for group in STATE_GROUPS for name in found[group]]
    return (
        joined.with_columns(allies)
        .sort("_row")
        .select(
            *[name for name in orders.columns if name not in context],
            "resources_frame",
            *context,
        )
    )


# --- the build


def state_stem(directory: Path, replay: str) -> Path:
    return directory / partition(replay) / replay


def game_states(directory: Path, replays: Iterable[str]) -> pl.DataFrame:
    """The ``game`` row of each replay that has state tables, as far as needed here."""
    paths = [state_tables.table_path(state_stem(directory, replay), "game") for replay in replays]
    paths = [path for path in paths if path.is_file()]
    schema = {
        "replay": pl.String,
        "version": pl.Int16,
        "last_frame": pl.Int32,
        "complete": pl.Boolean,
        "end_reason": pl.String,
        "wind_min": pl.Float32,
        "wind_max": pl.Float32,
        "teams": state_tables.TABLE_SCHEMAS["game"]["teams"],
        "game": pl.String,
    }
    if not paths:
        return pl.DataFrame(schema=schema)
    return pl.concat(
        [pl.read_parquet(path, columns=list(schema)) for path in paths], how="vertical_relaxed"
    ).cast(schema)


def source_rows(source: Path, match_ids: Iterable[int]) -> pl.LazyFrame:
    """The rows of the opening dataset of these games, with their split."""
    wanted = pl.Series(sorted(set(match_ids)), dtype=pl.Int64).implode()
    return pl.concat(
        [
            pl.scan_parquet(source / f"{split}.parquet")
            .filter(pl.col("match_id").is_in(wanted))
            .with_columns(pl.lit(split).alias("split"))
            for split, _ in openings.SPLITS
        ]
    )


def span_units(games: pl.DataFrame, source: Path, replay_source: replay_tables.Source) -> pl.Series:
    """The units added by the build orders of `games` (with ``match_id``, ``replay`` and
    ``until_frame``) up to their ``until_frame``, of the players of the opening dataset
    `source`."""
    found = [pl.Series("unit", [], pl.String)]
    for start in range(0, games.height, GAMES_PER_CHUNK * 4):
        chunk = games.slice(start, GAMES_PER_CHUNK * 4)
        players = (
            source_rows(source, chunk["match_id"].to_list())
            .select(*PLAYER)
            .unique()
            .join(chunk.lazy().select("match_id", "replay", "until_frame"), on="match_id")
            .select("replay", *PLAYER, pl.col("until_frame").alias("cutoff_frame"))
            .collect()
        )
        commands = replay_source.scan(replay_tables.COMMANDS, chunk["replay"].to_list()).filter(
            pl.col("command") == "BUILD"
        )
        orders = openings.numbered_orders(openings.window_orders(commands, players, None))
        found.append(orders.filter(pl.col("count") > 0)["unit"].cast(pl.String))
    return pl.concat(found)


def as_of(
    rows: pl.DataFrame, sums: pl.DataFrame, names: Sequence[str], key: str = "team"
) -> pl.DataFrame:
    """`rows` (with ``replay``, ``team`` and ``state_frame``) with the running `sums`
    (`reason8.context.builders.running_sums`) as of their ``state_frame``; 0 before the
    first change. The join and its sorts take the keys only: the rows of a whole game
    have about a thousand columns, and a game whose players order hundreds of builders
    at a time has a million rows, so a copy of them is gigabytes."""
    found = (
        rows.select("replay", key, "state_frame")
        .with_row_index("_row")
        .sort("state_frame")
        .join_asof(
            sums.rename({"frame": "_sums_frame"}).sort("_sums_frame"),
            left_on="state_frame",
            right_on="_sums_frame",
            by=["replay", key],
            strategy="backward",
            check_sortedness=False,
        )
        .sort("_row")
        .select(pl.col(list(names)).fill_null(0.0))
    )
    return rows.with_columns(found.get_columns())


def commander_spawns(
    events: pl.DataFrame, types: pl.DataFrame, games: pl.DataFrame
) -> pl.DataFrame:
    """Where each team's commander was created at the start of the re-simulated game:
    ``replay``, ``player_slot``, ``spawn_x``, ``spawn_z``.

    `events` are the state's ``events`` tables, `types` the builder types (a commander is
    one of kind ``commander``), and `games` has ``replay`` and ``game`` (the version).
    """
    commanders = types.filter(pl.col("builder_kind") == builders.COMMANDER).select(
        "game", "unit_def"
    )
    return (
        events.lazy()
        .with_columns(pl.col("replay").cast(pl.String), pl.col("unit_def").cast(pl.String))
        .filter(pl.col("kind").cast(pl.String) == "created")
        .join(games.lazy().select("replay", "game"), on="replay")
        .join(commanders.lazy(), on=["game", "unit_def"])
        .sort("frame", "unit_id")
        .group_by("replay", "team")
        .agg(pl.col("x").first(), pl.col("z").first())
        .select(
            "replay",
            pl.col("team").cast(pl.Int32).alias("player_slot"),
            pl.col("x").cast(pl.Float32).alias("spawn_x"),
            pl.col("z").cast(pl.Float32).alias("spawn_z"),
        )
        .collect()
    )


#: The columns of an order row that say where its player started.
START_COLUMNS = ("start_x", "start_z", "position", "role", "position_index", "on_spot")


def with_spawn_positions(
    orders: pl.DataFrame, spawns: pl.DataFrame, map_list: Mapping[str, MapMetadata]
) -> pl.DataFrame:
    """`orders` with the start and position of each player taken from where their
    commander was created (`commander_spawns`) instead of the replay's start point.

    The replay's start is the player's last start pick, which the game may have refused
    (ADR 0014). The position is the spawn point nearest to the spawn on the
    side of the player's recorded position, as `reason8.game.positions.position_of` finds
    it. Players without a spawn, or on a map without a layout in `map_list`, keep theirs.
    """
    players = (
        orders.select("replay", *PLAYER, "map", "team_size", "position")
        .unique(["replay", *PLAYER])
        .join(spawns, on=["replay", "player_slot"])
    )
    found = []
    for row in players.iter_rows(named=True):
        metadata = map_list.get(row["map"])
        layout = (
            metadata.start_positions.layout_for(openings.TEAM_COUNT, row["team_size"])
            if metadata is not None and metadata.start_positions is not None
            else None
        )
        side = (
            next(
                (
                    index
                    for index, points in enumerate(layout.sides)
                    if any(point.id == row["position"] for point in points)
                ),
                None,
            )
            if layout is not None
            else None
        )
        if side is None:
            continue
        position = position_of(layout, side, (row["spawn_x"], row["spawn_z"]), spot_radii(layout))
        found.append(
            {
                "match_id": row["match_id"],
                "player_slot": row["player_slot"],
                "start_x": row["spawn_x"],
                "start_z": row["spawn_z"],
                "position": position.spawn_point,
                "role": position.role,
                "position_index": position.index,
                "on_spot": position.on_spot,
            }
        )
    if not found:
        return orders
    schema = {name: orders.schema[name] for name in (*PLAYER, *START_COLUMNS)}
    return orders.update(pl.from_dicts(found, schema=schema), on=PLAYER, how="left")


def span_orders(opening_rows: pl.DataFrame, commands: pl.DataFrame) -> pl.DataFrame:
    """The build orders of the players of `opening_rows` up to their ``until_frame``, with
    the columns of `opening_rows`.

    `opening_rows` are rows of the opening dataset with ``replay`` and ``until_frame``,
    `commands` the commands of their games. The orders are numbered and named as the
    opening dataset does it (`reason8.openings.dataset.numbered_orders`), and those up to
    each player's ``cutoff_frame`` must be the opening dataset's: `OrdersNotFound`
    otherwise. A player without orders in their opening has no rows in the opening
    dataset, and none here.
    """
    player_columns = [name for name in opening_rows.columns if name not in builders.ORDER_ONLY]
    players = opening_rows.select(player_columns).unique(PLAYER, keep="first")
    window = openings.window_orders(
        commands.lazy(),
        players.select("replay", *PLAYER, pl.col("until_frame").alias("cutoff_frame")),
        until_frame=None,
    )
    orders = openings.numbered_orders(window).join(players, on=PLAYER)
    key = [*PLAYER, "order_index", "frame", "unit"]
    found = orders.filter(pl.col("frame") <= pl.col("cutoff_frame")).select(key).sort(key)
    expected = opening_rows.select(key).cast(found.schema).sort(key)
    if not found.equals(expected):
        differing = pl.concat([found, expected]).filter(pl.struct(key).is_unique())
        raise builders.OrdersNotFound(
            f"{found.height} build orders up to the cutoffs in the commands, "
            f"{expected.height} in the opening dataset, e.g. {differing.row(0)}"
        )
    return orders.select(opening_rows.columns)


def join_chunk(
    orders: pl.DataFrame,
    games: pl.DataFrame,
    commands: pl.DataFrame,
    resources: pl.LazyFrame | pl.DataFrame,
    events: pl.DataFrame,
    types: pl.DataFrame,
    roles: Sequence[str],
    counts: Counter[str] | None = None,
    map_list: Mapping[str, MapMetadata] | None = None,
    queues: pl.DataFrame | None = None,
    unit_defs: pl.DataFrame | None = None,
    queued_types: tuple[Sequence[str], Sequence[str]] | None = None,
) -> pl.DataFrame:
    """The rows of the decision table of some games: their decisions (build orders and
    jobs), one row per builder, with the state before each, and each player's start and
    position from where their commander was created (`with_spawn_positions`).

    `orders` are rows of the opening dataset with ``replay``; `games` the state's ``game``
    rows of the same games (with ``game``, the version); `commands` their commands with
    ``targets`` (`reason8.context.builders.command_units`); `resources` and `events` the
    state's tables; `types` the builder types of the versions
    (`reason8.context.builders.builder_types`). `counts` gets the number of job orders
    left out because they reached no builder (``jobs_to_army_units_only``). `map_list`
    defaults to the cached pinned map list. With `queued_types` (the types queued in
    factories and in other builders, `reason8.context.queued.factory_roles` and
    `construction_roles`) the rows get the ``queued`` group, from the state's `queues`
    and the ``unit_defs`` of the games' ``game`` rows (`unit_defs`: ``replay``,
    ``unit_defs``).
    """
    orders = with_spawn_positions(
        orders,
        commander_spawns(events, types, games),
        load_map_list() if map_list is None else map_list,
    )
    lives = builders.unit_lives(events).collect()
    decisions = builders.player_decisions(orders, commands, lives)
    # the changes to the units of every team: the unit counts and the build power use them
    changes = unit_changes(events).collect()
    joined = join_state(with_times(decisions), games, resources, events, roles, changes)
    chosen = builders.decision_builders(joined, lives, types, games)
    # a job that went to no builder is an order to army units: not a decision of a builder
    army_only = (joined["kind"][chosen["_decision"]] == builders.JOB_KIND) & (
        chosen["builders"] == 0
    )
    if counts is not None:
        counts["jobs_to_army_units_only"] += int(army_only.sum())
    # dropped before the decisions' columns are taken: a copy of them can be gigabytes
    rows = builders.decision_rows(joined, chosen.filter(~army_only))
    rows = rows.with_columns(
        (pl.col("decision_index").rank("dense").over(PLAYER) - 1)
        .cast(pl.Int32)
        .alias("decision_index")
    )
    rows = builders.with_builder_history(rows)
    rows = rows.with_columns(pl.col("player_slot").cast(pl.Int32).alias("team"))

    team_power = builders.power_columns("team_build_power")
    idle_power = builders.power_columns("idle_build_power")
    rows = as_of(rows, builders.team_build_power(changes, types, games), team_power)
    transitions = builders.transitions_of(
        commands, events, builders.builder_unit_ids(lives, types, games)
    )
    rows = as_of(rows, builders.idle_build_power(transitions, lives, types, games), idle_power)
    if queued_types is not None:
        factory, construction = queued_types
        names = queued.columns(factory, construction)
        sums = queued.queued_sums(
            rows,
            commands,
            events,
            queues
            if queues is not None
            else pl.DataFrame(schema=state_tables.TABLE_SCHEMAS["queues"]),
            games.join(unit_defs, on="replay", how="left") if unit_defs is not None else games,
            types,
            factory,
            construction,
        )
        rows = as_of(rows, sums, names).with_columns(pl.col(names).cast(pl.Int32))
    return rows.with_columns(
        pl.sum_horizontal(team_power).alias("team_build_power"),
        pl.sum_horizontal(idle_power).alias("idle_build_power"),
        builders.builder_idle(rows, transitions),
    ).drop("team")


def _unit_defs(path: Path) -> pl.DataFrame:
    """The ``replay`` and ``unit_defs`` of a ``game`` table; none in a table without them."""
    schema = {"replay": pl.String, "unit_defs": state_tables.TABLE_SCHEMAS["game"]["unit_defs"]}
    if "unit_defs" not in pl.read_parquet_schema(path):
        return pl.read_parquet(path, columns=["replay"]).select(
            pl.col("replay").cast(pl.String), pl.lit([], schema["unit_defs"]).alias("unit_defs")
        )
    return pl.read_parquet(path, columns=list(schema)).cast(schema)


def _join_part(part: Path, chunk: pl.DataFrame, settings: Mapping[str, Any]) -> None:
    """Join the games of `chunk` (rows of a build's games, with ``replay`` and
    ``until_frame``) and write their rows to the file `part`, and next to it, as JSON, how
    many orders were left out (`join_chunk`). `settings` are what every chunk of the build
    needs: the opening dataset (``source``), the state tables (``states``), the replay
    tables (``replay_source``), the span, the builder types, the unit roles and the map
    list."""
    states, replay_source = settings["states"], settings["replay_source"]
    span_frames = settings["span_frames"]
    left_out: Counter[str] = Counter()
    names = chunk["replay"].to_list()
    stems = [state_stem(states, name) for name in names]
    orders = (
        source_rows(settings["source"], chunk["match_id"].to_list())
        .join(chunk.lazy().select("match_id", "replay", "until_frame"), on="match_id")
        .with_columns(pl.coalesce("until_frame", "cutoff_frame").alias("until_frame"))
        .collect()
    )
    commands = builders.command_units(
        replay_source.scan(replay_tables.COMMANDS, names)
        .filter(pl.col("frame").is_null() | (pl.col("frame") <= span_frames))
        .select(builders.COMMAND_COLUMNS),
        replay_source.scan(replay_tables.SELECTIONS, names).filter(
            pl.col("frame").is_null() | (pl.col("frame") <= span_frames)
        ),
    ).collect()
    if settings["whole_game"]:
        orders = span_orders(orders, commands)
    # games of different formats have different event columns
    events = (
        state_tables.scan_files(
            [state_tables.table_path(stem, "events") for stem in stems], "events"
        )
        .with_columns(pl.col("replay").cast(pl.String))
        .collect()
    )
    queue_paths = [state_tables.table_path(stem, "queues") for stem in stems]
    queue_paths = [path for path in queue_paths if path.is_file()]
    queues = (
        state_tables.scan_files(queue_paths, "queues").collect()
        if queue_paths
        else pl.DataFrame(schema=state_tables.TABLE_SCHEMAS["queues"])
    )
    unit_defs = pl.concat(
        [_unit_defs(state_tables.table_path(stem, "game")) for stem in stems],
        how="vertical_relaxed",
    )
    joined = join_chunk(
        orders,
        chunk,
        commands,
        state_tables.scan_files(
            [state_tables.table_path(stem, "resources") for stem in stems], "resources"
        ),
        events,
        settings["types"],
        settings["roles"],
        left_out,
        settings["map_list"],
        queues,
        unit_defs,
        settings["queued_types"],
    )
    joined.drop("seq").with_columns(
        (pl.col("frame") <= pl.col("cutoff_frame")).alias("in_opening")
    ).write_parquet(part.with_suffix(".tmp"))
    os.replace(part.with_suffix(".tmp"), part)
    part.with_suffix(".json").write_text(json.dumps(left_out))


def build_table(
    out_dir: Path,
    sample: pl.DataFrame,
    *,
    source: Path,
    states: Path,
    tables: Path | None = None,
    content: Path | None = None,
    types: pl.DataFrame | None = None,
    sample_path: Path | None = None,
    map_list: Mapping[str, MapMetadata] | None = None,
    span_seconds: int | None = WHOLE_GAME_SECONDS,
    games_per_chunk: int = GAMES_PER_CHUNK,
    keep_roles: Sequence[str] = (),
    workers: int = 1,
    log=lambda message: print(message, file=sys.stderr),
) -> dict[str, Any]:
    """Build the decision table of the re-simulated games of `sample`; return its manifest.

    The table holds every order given to builders in the first `span_seconds` of each
    game, cut at the end of its state (`WHOLE_GAME_SECONDS`: the whole game), or with
    `span_seconds` None the orders of each player's opening only.

    `keep_roles` are unit roles the table has columns for whether or not its games make
    them common (those of the definition of the inputs and answers the models share,
    `reason8.context.inputs_and_answers`), before its own.
    The ``queued`` group has columns for the types of `keep_roles` (of the table's
    roles without them) that a factory, or another builder, can build.

    The games are joined `games_per_chunk` at a time, each chunk written to
    ``<out_dir>.building/parts``; a stopped build keeps the chunks it wrote and goes on
    with the rest. With `workers` above 1 that many processes join a chunk each at a time,
    and each takes the memory of a chunk; with 1 the chunks are joined in this process.

    `sample` has a row per game (``match_id``, ``replay_file_name``, ``map``, ``split``);
    `source` is the opening dataset whose rows are used, `states` the directory of the
    state tables, in date partitions, `tables` that of the replay tables (commands and
    selections) and `content` the game's content directory with the installed game
    versions, whose unit files say what each builder is (or `types`, the builder types
    already read, `reason8.context.builders.builder_types`). `map_list` defaults to the
    cached pinned map list.
    """
    whole_game = span_seconds is not None
    span_frames = (
        span_seconds * GAME_SPEED if span_seconds is not None else OPENING_SECONDS * GAME_SPEED
    )
    map_list = load_map_list() if map_list is None else map_list
    tables = tables or replay_tables.tables_dir()
    content = content or data_dir() / "bar"
    sample = sample.with_columns(
        pl.col("match_id").cast(pl.Int64),
        pl.col("replay_file_name").str.replace(r"\.sdfz$", "").alias("replay"),
    )
    states_found = game_states(states, sample["replay"].to_list())
    in_dataset = (
        source_rows(source, sample["match_id"].to_list())
        .group_by("match_id")
        .agg(pl.col("frame").max().alias("last_order_frame"))
        .collect()
    )
    replay_source = replay_tables.open_source(
        tables,
        replays=states_found["replay"].to_list(),
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
        log=log,
    )
    games = (
        sample.join(states_found, on="replay", how="left")
        .join(in_dataset, on="match_id", how="left")
        .with_columns(
            pl.when(pl.col("version").is_null())
            .then(pl.lit(NOT_SIMULATED))
            .when(pl.col("version") < RESOURCE_LINES_FORMAT)
            .then(pl.lit(OLD_FORMAT))
            .when(pl.col("last_order_frame").is_null())
            .then(pl.lit(NOT_IN_DATASET))
            .when(pl.col("last_frame") < pl.col("last_order_frame"))
            .then(pl.lit(SHORT_STATE))
            .when(~pl.col("replay").is_in(sorted(replay_source.stored)))
            .then(pl.lit(NOT_PARSED))
            .otherwise(pl.lit(INCLUDED))
            .alias("status"),
            # the last frame of the game's decisions in a whole-game table
            pl.min_horizontal("last_frame", pl.lit(span_frames)).cast(pl.Int32).alias("until_frame")
            if whole_game
            else pl.lit(None, dtype=pl.Int32).alias("until_frame"),
        )
    )
    included = games.filter(pl.col("status") == INCLUDED).sort("match_id")

    source_manifest = json.loads((source / "manifest.json").read_text())
    work_dir = out_dir.with_name(out_dir.name + ".building")
    (work_dir / "parts").mkdir(parents=True, exist_ok=True)
    # a resumed build keeps the roles, and so the columns, of the parts it wrote
    roles_path = work_dir / "roles.json"
    roles = json.loads(roles_path.read_text()) if roles_path.is_file() else None
    roles = roles or unit_roles(
        pl.scan_parquet(source / "train.parquet")
        .filter(pl.col("seq_idx").is_not_null())
        .select("unit")
        .collect()["unit"]
    )
    if whole_game and not roles_path.is_file():
        # the opening's types, and those of the whole span of the training games
        roles = merged_roles(
            roles,
            unit_roles(
                span_units(included.filter(pl.col("split") == "train"), source, replay_source)
            ),
        )
    if keep_roles and not roles_path.is_file():
        # the earlier model's columns first, so that its inputs are all there
        roles = merged_roles(keep_roles, roles)
    roles_path.write_text(json.dumps(roles))
    if types is None:
        types = builders.builder_types(included["game"].to_list(), content)
    # the queued types of the definition the models share when there is one, so that its
    # `other` holds every type it lacks, as the library counts it
    queued_base = list(keep_roles) or roles
    queued_types = (
        queued.factory_roles(types, queued_base),
        queued.construction_roles(types, queued_base),
    )

    for stale in ("splits", *(f"{split}.parquet" for split, _ in openings.SPLITS)):
        if (work_dir / stale).is_dir():
            shutil.rmtree(work_dir / stale)
        elif (work_dir / stale).exists():
            (work_dir / stale).unlink()
    settings = {
        "source": source,
        "states": states,
        "replay_source": replay_source,
        "span_frames": span_frames,
        "whole_game": whole_game,
        "types": types,
        "roles": roles,
        "map_list": map_list,
        "queued_types": queued_types,
    }
    parts = []
    todo = []
    for start in range(0, included.height, games_per_chunk):
        chunk = included.slice(start, games_per_chunk)
        ids = chunk["match_id"]
        part = work_dir / "parts" / f"part-{ids[0]}-{ids[-1]}.parquet"
        parts.append(part)
        if not (part.is_file() and part.with_suffix(".json").is_file()):
            todo.append((part, chunk))
    joined = included.height - sum(chunk.height for _, chunk in todo)
    if joined:
        log(f"{joined} of {included.height} games joined before")
    if workers > 1 and todo:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            futures = {
                pool.submit(_join_part, part, chunk, settings): chunk.height for part, chunk in todo
            }
            for future in as_completed(futures):
                future.result()
                joined += futures[future]
                log(f"{joined} of {included.height} games joined")
    else:
        for part, chunk in todo:
            _join_part(part, chunk, settings)
            joined += chunk.height
            log(f"{joined} of {included.height} games joined")
    left_out: Counter[str] = Counter()
    for part in parts:
        left_out.update(json.loads(part.with_suffix(".json").read_text()))

    row_counts = write_splits(parts, work_dir)

    (work_dir / "splits").mkdir()
    for split, _ in openings.SPLITS:
        match_ids = included.filter(pl.col("split") == split)["match_id"].sort().to_list()
        (work_dir / "splits" / f"{split}.txt").write_text(
            "".join(f"{match_id}\n" for match_id in match_ids)
        )
    games.select(
        "match_id",
        "replay_file_name",
        "map",
        "split",
        "status",
        "version",
        "last_frame",
        "end_reason",
        "until_frame",
        "game",
    ).sort("match_id").write_parquet(work_dir / "games.parquet")
    types.write_parquet(work_dir / "builder_types.parquet")

    counts = row_counts_of(parts)
    manifest = {
        "format": FORMAT,
        "name": out_dir.name,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": openings._code_version(),
        "source": {
            "dataset": source_manifest.get("name"),
            "built_at": source_manifest.get("built_at"),
            "code": source_manifest.get("code"),
        },
        "sample": {
            "file": str(sample_path) if sample_path else None,
            "sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest() if sample_path else None,
            "games": sample.height,
            "games_by_map": dict(sorted(Counter(sample["map"].to_list()).items())),
            "drawn": sample_drawn(sample_path),
        },
        "split": source_manifest.get("split"),
        "state": {
            "format": f"at least {RESOURCE_LINES_FORMAT}",
            "frame": "the state written at the end of the frame before the order's",
        },
        "span": {
            "seconds": span_seconds,
            "until": (
                "the end of each game's state"
                if span_seconds == WHOLE_GAME_SECONDS
                else f"the first {span_seconds} s of each game, or the end of its state"
                if whole_game
                else "the end of each player's opening (cutoff_frame)"
            ),
        },
        "unit_roles": {
            "coverage": ROLE_COVERAGE,
            "of": f"the added orders of the train split of {source_manifest.get('name')}"
            + (
                ", and then those of the whole span of the table's training games"
                if whole_game
                else ""
            ),
            "kept": list(keep_roles),
            "roles": list(roles),
        },
        "answers": {
            "jobs": list(builders.JOBS),
            "job_commands": list(builders.JOB_COMMANDS),
            "builder_kinds": list(builders.BUILDER_KINDS),
            "steps": "step_index(answer='answer', decides=answer is not null)",
        },
        "queued": {
            "factory_types": queued_types[0],
            "construction_types": queued_types[1],
            "factories": "played back from the factory orders, REPEAT commands and the units "
            "they finished",
            "builders": "the state's queues",
        },
        "groups": groups(roles, *queued_types),
        "categorical": list(CATEGORICAL),
        "counts": {
            "games_by_status": dict(Counter(games["status"].to_list()).most_common()),
            "games": openings._counts_by_split(included),
            "games_by_map": dict(sorted(Counter(included["map"].to_list()).items())),
            "rows": row_counts,
            **counts,
            "jobs_to_army_units_only": left_out["jobs_to_army_units_only"],
            "games_cut_before_the_span": (
                dict(
                    Counter(
                        included.filter(pl.col("until_frame") < span_frames)["end_reason"]
                        .fill_null("unknown")
                        .to_list()
                    ).most_common()
                )
                if whole_game
                else None
            ),
        },
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (work_dir / "README.md").write_text(_readme(manifest))
    shutil.rmtree(work_dir / "parts")
    roles_path.unlink()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(work_dir, out_dir)
    return manifest


DECISION = ["match_id", "player_slot", "decision_index"]


def split_parts(
    parts: Sequence[Path],
    targets: Mapping[Path, Callable[[pl.DataFrame], pl.DataFrame]],
) -> dict[Path, int]:
    """Write the rows of the Parquet files `parts`, in their order, into the files of
    `targets`, each of which gets every part passed through its function; the rows written
    to each. Every part is read once, `PIECE_ROWS` rows at a time: streaming the
    hundreds of columns of the whole-game table took 11 GB with 4 threads, and a sort of
    all of them more, and the part of a game with a million rows takes 4 GB in memory.
    Columns a part lacks are null, and every part takes the types of the first. The rows
    of each target are written `ROW_GROUP_ROWS` at a time: a row group of the thousand
    columns has its metadata in the file's footer and in the writer's memory, and with
    a row group per piece the train file's footer alone took 1.7 GB to read."""
    writers: dict[Path, pq.ParquetWriter] = {}
    waiting: dict[Path, list[pa.Table]] = {target: [] for target in targets}

    def flush(target: Path, last: bool = False) -> None:
        """Write the whole row groups of the rows waiting for `target`, the rest too if
        `last`."""
        rows = pa.concat_tables(waiting[target]) if waiting[target] else None
        if rows is None:
            return
        whole = rows.num_rows if last else rows.num_rows - rows.num_rows % ROW_GROUP_ROWS
        if whole:
            writers[target].write_table(rows.slice(0, whole), row_group_size=ROW_GROUP_ROWS)
        waiting[target] = [rows.slice(whole)] if whole < rows.num_rows else []

    schemas: dict[Path, dict[str, pl.DataType]] = {}
    written = dict.fromkeys(targets, 0)
    temporary = {target: target.with_name(target.name + ".tmp") for target in targets}
    try:
        for read in _pieces(parts):
            for target, rows in targets.items():
                frame = rows(read)
                schema = schemas.setdefault(target, dict(frame.schema))
                frame = frame.select(
                    [
                        (pl.col(name) if name in frame.columns else pl.lit(None))
                        .cast(dtype)
                        .alias(name)
                        for name, dtype in schema.items()
                    ]
                )
                if frame.height == 0:
                    continue
                table = frame.to_arrow()
                if target not in writers:
                    writers[target] = pq.ParquetWriter(
                        temporary[target], table.schema, compression="zstd"
                    )
                waiting[target].append(table.cast(writers[target].schema))
                written[target] += frame.height
                if sum(piece.num_rows for piece in waiting[target]) >= ROW_GROUP_ROWS:
                    flush(target)
                del frame, table
            del read
        for target in writers:
            flush(target, last=True)
    finally:
        for writer in writers.values():
            writer.close()
    for target in targets:
        if target not in writers:
            pl.DataFrame(schema=schemas.get(target, {})).write_parquet(temporary[target])
        os.replace(temporary[target], target)
    return written


#: Rows of a part `split_parts` holds in memory at a time: about 250 MB of the whole-game
#: table's thousand columns.
PIECE_ROWS = 65_536
#: Rows of a row group of the files `split_parts` writes, about 550 MB of the whole-game
#: table in memory while each is gathered: about 500 row groups for its train split.
ROW_GROUP_ROWS = 131_072


def _pieces(parts: Sequence[Path]) -> Iterable[pl.DataFrame]:
    """The rows of the Parquet files `parts`, in their order, `PIECE_ROWS` at a time."""
    for part in parts:
        file = pq.ParquetFile(part)
        if file.metadata.num_rows == 0:
            yield pl.read_parquet(part)  # no rows, but the columns
            continue
        for batch in file.iter_batches(batch_size=PIECE_ROWS):
            yield pl.from_arrow(pa.Table.from_batches([batch]))


def append_parts(
    parts: Sequence[Path],
    target: Path,
    rows: Callable[[pl.DataFrame], pl.DataFrame] = lambda frame: frame,
) -> int:
    """Write the rows of the Parquet files `parts`, in their order and each passed through
    `rows`, into one file `target`, one part at a time (`split_parts`); the rows written."""
    return split_parts(parts, {target: rows})[target]


def write_splits(parts: Sequence[Path], work_dir: Path) -> dict[str, int]:
    """Write the rows of the `parts` into one file per split in `work_dir`, a part at a
    time, each read once (`split_parts`); the rows of each."""
    targets = {split: work_dir / f"{split}.parquet" for split, _ in openings.SPLITS}
    written = split_parts(
        parts,
        {
            target: lambda frame, split=split: frame.filter(pl.col("split") == split).drop("split")
            for split, target in targets.items()
        },
    )
    return {split: written[target] for split, target in targets.items()}


def row_counts_of(parts: Sequence[Path]) -> dict[str, Any]:
    """Openings, decisions, steps and builder rows of the parts of a build, by split.

    Each part is counted on its own and the counts added: a player's rows are all in the
    part of their game, and a scan of all the parts at once took 10 GB."""
    openings_kept: Counter[str] = Counter()
    decisions: Counter[str] = Counter()
    by_kind: Counter[str] = Counter()
    by_builders: Counter[int] = Counter()
    steps = 0
    columns = [
        *PLAYER,
        "split",
        "builder_index",
        "decision_index",
        "frame",
        "kind",
        "answer",
        "builders",
    ]
    for part in parts:
        rows = pl.read_parquet(part, columns=columns)
        first = rows.filter(pl.col("builder_index") == 0)
        openings_kept.update(rows.select(*PLAYER, "split").unique()["split"].to_list())
        decisions.update(first["split"].to_list())
        by_kind.update(first["kind"].to_list())
        by_builders.update(first["builders"].clip(0, 3).to_list())
        steps += (
            first.sort(*PLAYER, "decision_index")
            .select(
                openings.step_starts(
                    PLAYER, answer="answer", decides=pl.col("answer").is_not_null()
                ).sum()
            )
            .item()
        )
    if not parts:
        return {"openings": {}, "decisions": {}, "steps": 0, "decisions_by_kind": {}}
    return {
        "openings": {split: openings_kept[split] for split, _ in openings.SPLITS},
        "decisions": {split: decisions[split] for split, _ in openings.SPLITS},
        "decisions_by_kind": dict(by_kind.most_common()),
        "decisions_by_builders": {
            ("3 or more" if count == 3 else str(count)): by_builders[count]
            for count in sorted(by_builders)
        },
        "steps": steps,
    }


def _readme(manifest: Mapping[str, Any]) -> str:
    counts = manifest["counts"]
    lines = [
        f"# {manifest['name']}",
        "",
        "Build orders and builders' jobs of the re-simulated games of the context sample,",
        f"up to {manifest['span']['until']}, one row per order and builder that got it,",
        "with the state of the player's team and allies before it. Built by",
        "`uv run reason8 context build`; see docs/reference/context-dataset.md in the",
        "repository.",
        "",
        f"- built: {manifest['built_at']}, code {manifest['code']['commit']}"
        + (" (with uncommitted changes)" if manifest["code"]["dirty"] else ""),
        f"- rows from: {manifest['source']['dataset']} built {manifest['source']['built_at']}",
        f"- games by status: {counts['games_by_status']}",
        "",
        "| split | games | openings | decisions | rows |",
        "| --- | --- | --- | --- | --- |",
    ]
    for split, _ in openings.SPLITS:
        lines.append(
            f"| {split} | {counts['games'][split]} | {counts['openings'].get(split, 0)} "
            f"| {counts['decisions'].get(split, 0)} | {counts['rows'][split]} |"
        )
    return "\n".join(lines) + "\n"


def dataset_dir(name: str = NAME) -> Path:
    return data_dir() / "datasets" / name


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, default=dataset_dir())
    parser.add_argument("--sample", type=Path, default=sample_file(), help="the games to use")
    parser.add_argument(
        "--source", type=Path, default=openings.dataset_dir(), help="the opening dataset"
    )
    parser.add_argument("--state-dir", type=Path, default=state_dir())
    parser.add_argument(
        "--tables", type=Path, default=None, help="the replay tables (default: <data dir>/tables)"
    )
    parser.add_argument(
        "--content",
        type=Path,
        default=None,
        help="the game's content directory with the game versions (default: <data dir>/bar)",
    )
    parser.add_argument(
        "--span",
        type=_span,
        default=WHOLE_GAME_SECONDS,
        help=f"how far into each game, in seconds, '{WHOLE}' for the whole game (the "
        f"default) or '{OPENING}' for the openings only; 1200 builds the 20 minutes state "
        "format 7 has",
    )
    parser.add_argument(
        "--games-per-chunk",
        type=int,
        default=GAMES_PER_CHUNK,
        help=f"games joined at a time, which bounds the memory (default: {GAMES_PER_CHUNK})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes that join a chunk each at a time (default: 1, in this process)",
    )
    parser.add_argument(
        "--keep-roles-of",
        type=Path,
        default=None,
        help="a definition of the inputs and answers (format reason8.inputs-and-answers/1) "
        "whose unit roles the table keeps columns for, so that the samples of the neural "
        "policy can read its inputs from the table",
    )


def _span(value: str) -> int | None:
    if value == WHOLE:
        return WHOLE_GAME_SECONDS
    return None if value == OPENING else int(value)


def run(args: argparse.Namespace) -> int:
    manifest = build_table(
        args.out,
        pl.read_parquet(args.sample),
        source=args.source,
        states=args.state_dir,
        tables=args.tables,
        content=args.content,
        sample_path=args.sample,
        span_seconds=args.span,
        games_per_chunk=args.games_per_chunk,
        keep_roles=inputs_and_answers.load(args.keep_roles_of).roles if args.keep_roles_of else (),
        workers=args.workers,
    )
    print(json.dumps(manifest["counts"], indent=2))
    return 0
