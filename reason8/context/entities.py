"""The entities of a game over time, stored once per game, and the set of them at a frame.

A policy that reads the game one unit at a time needs, for every order, the units,
features and metal spots that existed just before it. Stored per order, that is tens of
thousands of entities for each of the thousands of orders of a game; stored as timelines,
each entity is written once with when it existed, and a loader takes the set at any frame
(``docs/research/policy-table.md`` measures both). The timelines of a game, from its state
tables (`reason8.headless.tables`):

``units``
    one row per unit and owner: type (today's name), team, where it was created, when it
    was created, finished and ended (destroyed or given away; null while it lasts), and
    whether its type moves. A unit given to another team gets a new row from that frame.
``places``
    where units that move or are being built were, with their health and build progress:
    the snapshots (every ``snapshot_frames``, 5 s) and the unit lines that have a place
    (created, finished, idle, given, destroyed; health unknown there). A structure stays
    where it was created.
``positions``
    from state format 8, where every finished unit that moves was each second between
    the snapshots, with its health. A unit's place at a frame is the latest of its places
    and positions.
``health``
    from state format 8, a finished structure's health each second it changed, and full
    health when it was finished. Before format 8 finished structures are in no snapshot,
    and their health is unknown.
``coverage``
    from state format 8, the squares of a grid over the map in each ally team's sight
    every 5 s, so that a structure seen before and destroyed out of sight is known to be
    gone once the team sees its place again.
``features``
    the reclaimable features: type, place, when they appeared and went, their metal and
    energy when they appeared, and the unit a wreck can be resurrected as; ``reclaim``
    the metal and energy taken from them, per stretch of reclaiming.
``sight``
    when each unit was in an ally team's sight (``los``) or radar: one row per stretch,
    from its entering to its leaving (null: until its end or the end of the state).
``work``
    what each builder worked on from when (`reason8.headless.tables.WORK_TASKS`).

Besides the timelines, `GameEntities` can take ``builds`` (`BUILD_SCHEMA`): the build
progress of each snapshot (`build_rows`). The ``places`` keep only units that move, so a
structure under construction has no reading there; with ``builds`` the team's own and its
allies' structures get the last one of their life, as the bot's library sees them. The
policy table does not keep them: the policy's samples read them from the state tables.

`timelines()` makes them from a chunk of games' state tables; `GameEntities` holds one
game's and gives the entities a team had at a frame (`GameEntities.at`): its own and its
allies' units, the enemy units in its sight or radar (a unit on radar only has no type), the
features, and the metal spots with who has an extractor on them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from reason8.game.metal_spots import METAL_SQUARE
from reason8.game.versions import UNIT_RENAMES, current_unit_name
from reason8.headless.army import SNAPSHOT_FRAMES
from reason8.headless.tables import ARMY_FORMAT, LOADED_FORMAT, SENSES, WORK_TASKS

#: An extractor within this of a spot's middle is on it: spots are at least 167 map units
#: apart on the sample's maps, and players' extractors are within 64 of their spot.
SPOT_RADIUS = 5 * METAL_SQUARE
NEVER = np.iinfo(np.int32).max
#: The widest span of unit ids `GameEntities.among` keeps a table for; the engine's ids
#: are below 32,000.
ID_TABLE = 1 << 22

# sides of a unit seen from a team (`GameEntities.at`)
OWN, ALLY, ENEMY = 0, 1, 2
# who has a metal spot
FREE, TAKEN_OWN, TAKEN_ALLY, TAKEN_ENEMY = 0, 1, 2, 3
#: The type of an enemy unit seen on radar only.
RADAR_BLIP = "<radar>"

UNIT_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "unit_def": pl.String,  # today's name
    "team": pl.Int16,
    "x": pl.Int16,  # where it was created
    "z": pl.Int16,
    "from_frame": pl.Int32,  # created, or given to this team
    "finished_frame": pl.Int32,  # null: never finished
    "until_frame": pl.Int32,  # destroyed or given away; null: still there at the end
    "moves": pl.Boolean,
}
PLACE_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "frame": pl.Int32,
    "x": pl.Int16,
    "z": pl.Int16,
    "health_pct": pl.Int16,  # null: not known at this line
    "build_pct": pl.Int16,
}
FEATURE_SCHEMA = {
    "match_id": pl.Int64,
    "feature_id": pl.Int32,
    "feature_def": pl.String,
    "x": pl.Int16,
    "z": pl.Int16,
    "created_frame": pl.Int32,
    "destroyed_frame": pl.Int32,  # null: still there at the end
    "metal": pl.Float32,
    "energy": pl.Float32,
    "resurrect_as": pl.String,  # today's name; null: not a wreck
}
RECLAIM_SCHEMA = {
    "match_id": pl.Int64,
    "feature_id": pl.Int32,
    "team": pl.Int16,
    "from_frame": pl.Int32,
    "frame": pl.Int32,  # the end of the stretch
    "metal": pl.Float32,
    "energy": pl.Float32,
}
SIGHT_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "ally_team": pl.Int16,
    "sense": pl.Enum(SENSES),
    "from_frame": pl.Int32,
    "until_frame": pl.Int32,  # the frame after the unit's destruction in it; null: the state's end
}
POSITION_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "frame": pl.Int32,
    "x": pl.Int16,
    "z": pl.Int16,
    "health_pct": pl.Int16,
}
HEALTH_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "frame": pl.Int32,
    "health_pct": pl.Int16,
}
COVERAGE_SCHEMA = {
    "match_id": pl.Int64,
    "ally_team": pl.Int16,
    "frame": pl.Int32,
    "cell": pl.Int32,  # the size of a square, in map units
    "columns": pl.Int16,
    "los": pl.String,  # a bit per square, row by row, four to a hex digit
    # the same for radar, sampled near the ground, so under water it is sonar
    "radar": pl.String,
}
WORK_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "frame": pl.Int32,
    "task": pl.Enum(WORK_TASKS),
    "target_unit": pl.Int32,
    "target_feature": pl.Int32,
}
#: The build progress of each snapshot (`build_rows`), for `GameEntities`.
BUILD_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "frame": pl.Int32,
    "build_pct": pl.Int16,
}
TIMELINES = {
    "units": UNIT_SCHEMA,
    "places": PLACE_SCHEMA,
    "features": FEATURE_SCHEMA,
    "reclaim": RECLAIM_SCHEMA,
    "sight": SIGHT_SCHEMA,
    "work": WORK_SCHEMA,
    "positions": POSITION_SCHEMA,
    "health": HEALTH_SCHEMA,
    "coverage": COVERAGE_SCHEMA,
}


def _today(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.String).replace({u: current_unit_name(u) for u in UNIT_RENAMES})


def unit_rows(events: pl.DataFrame, moving: pl.DataFrame) -> pl.DataFrame:
    """The ``units`` timeline (`UNIT_SCHEMA`, without ``match_id``) of the ``events`` of
    some games (with ``replay``), in the order they were written. `moving` has ``replay``,
    ``unit_def`` (as in the events) and ``moves``."""
    unit = ["replay", "unit_id"]
    kind = pl.col("kind").cast(pl.String)
    lines = (
        events.lazy()
        .with_row_index("_order")
        .with_columns(pl.col("replay").cast(pl.String), kind.alias("kind"))
        .filter(pl.col("kind").is_in(["created", "finished", "given", "destroyed"]))
        .with_columns(
            (pl.col("kind") == "created").cast(pl.Int32).cum_sum().over(unit).alias("life")
        )
        .filter(pl.col("life") > 0)
    )
    life = [*unit, "life"]
    created = lines.filter(pl.col("kind") == "created").select(
        *life, pl.col("unit_def").cast(pl.String), "x", "z"
    )
    finished = (
        lines.filter(pl.col("kind") == "finished")
        .group_by(life)
        .agg(pl.col("frame").min().alias("finished_frame"))
    )
    destroyed = (
        lines.filter(pl.col("kind") == "destroyed")
        .group_by(life)
        .agg(pl.col("frame").min().alias("destroyed_frame"))
    )
    segments = (
        lines.filter(pl.col("kind").is_in(["created", "given"]))
        .sort("_order")
        .select(*life, pl.col("frame").alias("from_frame"), "team", "_order")
        .with_columns(pl.col("from_frame").shift(-1).over(life).alias("_next"))
    )
    return (
        segments.join(created, on=life, how="left")
        .join(finished, on=life, how="left")
        .join(destroyed, on=life, how="left")
        .with_columns(pl.coalesce("_next", "destroyed_frame").alias("until_frame"))
        .join(moving.lazy(), on=["replay", "unit_def"], how="left")
        .sort("_order")
        .select(
            "replay",
            "unit_id",
            _today("unit_def").alias("unit_def"),
            pl.col("team").cast(pl.Int16),
            pl.col("x").cast(pl.Int16),
            pl.col("z").cast(pl.Int16),
            pl.col("from_frame").cast(pl.Int32),
            pl.col("finished_frame").cast(pl.Int32),
            pl.col("until_frame").cast(pl.Int32),
            pl.col("moves").fill_null(True),
        )
        # a unit given on twice in one frame was its middle owner's for no frame: such a
        # row would share its unit and frame with the next, and which one a lookup found
        # depended on how a sort ordered them
        .filter(pl.col("until_frame").is_null() | (pl.col("until_frame") > pl.col("from_frame")))
        .collect()
    )


def place_rows(events: pl.DataFrame, snapshots: pl.DataFrame, units: pl.DataFrame) -> pl.DataFrame:
    """The ``places`` timeline of the units that move (`units` from `unit_rows`), and of the
    structures while they are built, from the unit lines with a place and the snapshots."""
    columns = ["replay", "unit_id", "frame", "x", "z"]
    moving = units.filter(pl.col("moves")).select("replay", "unit_id").unique()
    lines = (
        events.filter(pl.col("x").is_not_null())
        .select(*columns)
        .with_columns(
            pl.lit(None, dtype=pl.Int16).alias("health_pct"),
            pl.lit(None, dtype=pl.Int16).alias("build_pct"),
        )
    )
    shots = snapshots.select(*columns, "health_pct", "build_pct")
    both = pl.concat(
        [
            part.with_columns(
                pl.col("replay").cast(pl.String),
                pl.col("unit_id").cast(pl.Int32),
                pl.col("frame").cast(pl.Int32),
                pl.col("x").cast(pl.Int16),
                pl.col("z").cast(pl.Int16),
                pl.col("health_pct").cast(pl.Int16),
                pl.col("build_pct").cast(pl.Int16),
            )
            for part in (shots, lines)
        ]
    )
    # the snapshot first: it has health and build progress
    return (
        both.join(moving, on=["replay", "unit_id"], how="semi")
        .unique(["replay", "unit_id", "frame"], keep="first", maintain_order=True)
        .sort("replay", "unit_id", "frame")
    )


def build_rows(snapshots: pl.DataFrame) -> pl.DataFrame:
    """The ``builds`` of `GameEntities` (`BUILD_SCHEMA`, without ``match_id``) from the
    snapshots of the state's ``units`` table: every unit's build progress at each snapshot
    it is seen in (with health; an enemy on radar only has none). Most are of units that
    move; `GameEntities` reads those of structures alone."""
    return snapshots.filter(pl.col("health_pct").is_not_null()).select(
        pl.col("unit_id").cast(pl.Int32),
        pl.col("frame").cast(pl.Int32),
        pl.col("build_pct").fill_null(0).cast(pl.Int16),
    )


def sight_rows(
    visibility: pl.DataFrame,
    events: pl.DataFrame,
    teams: pl.DataFrame,
    snapshots: pl.DataFrame,
    coverage: pl.DataFrame,
) -> pl.DataFrame:
    """The ``sight`` timeline: the stretches each unit spent in each ally team's sight and
    radar, from the ``visibility`` lines (entering and leaving) and the unit `events`.
    `teams` has each team's ``ally_team``. The export writes no leaving for three ends:

    - a unit destroyed in sight, whose id the engine gives to a new unit later: the stretch
      ends the frame after the destruction, so that one that ended in the frame of it is
      one the unit left;
    - a unit that becomes the ally team's own: the stretch ends as it changes hands, and
      the unit is announced anew if it becomes an enemy's again in sight;
    - a unit that changes hands among the enemy just as it leaves (`_without_unseen`, which
      reads its places in the `snapshots` and the `coverage`)."""
    handovers = _handovers(events, teams)
    viewers = teams.select(pl.col("ally_team").cast(pl.Int16)).unique()
    destroyed = events.filter(pl.col("kind") == "destroyed").select(
        pl.col("replay").cast(pl.String),
        "unit_id",
        pl.col("frame").alias("end_frame"),
        (pl.col("frame") + 1).alias("ended_until"),
    )
    joined = handovers.select(
        "replay",
        "unit_id",
        pl.col("frame").alias("end_frame"),
        pl.col("frame").alias("ended_until"),
        pl.col("to_ally_team").alias("ally_team"),
    )
    unit = ["replay", "unit_id", "ally_team"]
    ends = (
        pl.concat(
            [destroyed.join(viewers, how="cross"), joined.select(*destroyed.columns, "ally_team")]
        )
        .group_by(*unit, "end_frame")
        .agg(pl.col("ended_until").min())
        .sort("end_frame")
    )
    key = ["replay", "unit_id", "ally_team", "sense", "end_frame"]
    lines = (
        visibility.with_columns(
            pl.col("replay").cast(pl.String), pl.col("ally_team").cast(pl.Int16)
        )
        .sort("frame", maintain_order=True)
        # a line of the frame of a destruction or of a change of hands was written before it
        .join_asof(
            ends,
            left_on="frame",
            right_on="end_frame",
            by=unit,
            strategy="forward",
            coalesce=False,
            check_sortedness=False,
        )
        .sort(*key, "frame", maintain_order=True)
    )
    stretch = (~pl.col("entered")).shift(1, fill_value=True).over(key) & pl.col("entered")
    rows = (
        lines.with_columns(stretch.cum_sum().over(key).alias("_stretch"))
        .group_by(*key, "_stretch")
        .agg(
            pl.col("frame").filter(pl.col("entered")).min().alias("from_frame"),
            pl.col("frame")
            .filter(~pl.col("entered"))
            .max()
            .fill_null(pl.col("ended_until").first())
            .alias("until_frame"),
        )
        .filter(pl.col("from_frame").is_not_null())
        .select(
            "replay",
            pl.col("unit_id").cast(pl.Int32),
            pl.col("ally_team").cast(pl.Int16),
            "sense",
            pl.col("from_frame").cast(pl.Int32),
            pl.col("until_frame").cast(pl.Int32),
        )
    )
    return _without_unseen(rows, handovers, snapshots, coverage).sort(
        "replay", "unit_id", "from_frame"
    )


def _handovers(events: pl.DataFrame, teams: pl.DataFrame) -> pl.DataFrame:
    """Each unit's changes of hands, one a frame, with its place and the ally teams it went
    from and to: a unit given on twice in one frame went from its first owner to its last."""
    ally_team = teams.select(
        pl.col("replay").cast(pl.String),
        pl.col("team").cast(pl.Int16),
        pl.col("ally_team").cast(pl.Int16),
    )
    return (
        events.filter(pl.col("kind") == "given")
        .group_by(pl.col("replay").cast(pl.String), "unit_id", "frame", maintain_order=True)
        .agg(
            pl.col("from_team").first().cast(pl.Int16),
            pl.col("team").last().cast(pl.Int16),
            pl.col("x", "z").last().cast(pl.Int32),
        )
        .join(ally_team.rename({"ally_team": "to_ally_team"}), on=["replay", "team"], how="left")
        .join(
            ally_team.rename({"team": "from_team", "ally_team": "from_ally_team"}),
            on=["replay", "from_team"],
            how="left",
        )
    )


def _without_unseen(
    rows: pl.DataFrame, handovers: pl.DataFrame, snapshots: pl.DataFrame, coverage: pl.DataFrame
) -> pl.DataFrame:
    """The stretches of sight `rows` without what an ally team could not see after a unit
    changed hands among its enemies. The engine works out anew who sees such a unit, and
    neither it nor the export says so when nobody does, nor when the unit comes back into
    sight. The ``coverage`` grid tells: when the square the unit stands in is dark at the first
    sample after the change, the unit was gone with it, until the first sample that shows
    its square. Without a sample before the stretch ends, or without the grid (before state
    format 8), the stretch goes on, as the unit was in sight until the change."""
    changed = (
        rows.with_row_index("_stretch")
        .join(
            handovers.select(
                "replay",
                pl.col("unit_id").cast(pl.Int32),
                pl.col("frame").alias("changed_frame"),
                "x",
                "z",
                "from_ally_team",
                "to_ally_team",
            ),
            on=["replay", "unit_id"],
        )
        .filter(
            pl.col("ally_team") != pl.col("from_ally_team"),
            pl.col("ally_team") != pl.col("to_ally_team"),
            pl.col("changed_frame") > pl.col("from_frame"),
            pl.col("until_frame").is_null() | (pl.col("changed_frame") < pl.col("until_frame")),
        )
    )
    if changed.is_empty():
        return rows
    places = snapshots.select(
        pl.col("replay").cast(pl.String),
        pl.col("unit_id").cast(pl.Int32),
        "frame",
        pl.col("x").alias("snapshot_x"),
        pl.col("z").alias("snapshot_z"),
    ).join(changed, on=["replay", "unit_id"], how="semi")
    samples = coverage.with_columns(pl.col("replay").cast(pl.String))
    # a unit off the map is seen in the square at its edge, as in the engine
    row_count = 4 * pl.col("los").str.len_bytes().cast(pl.Int32) // pl.col("columns")
    square = pl.col("row") * pl.col("columns") + pl.col("column")
    digits = [
        pl.col(sense).str.slice(square // 4, 1).str.to_integer(base=16)
        for sense in ("los", "radar")
    ]
    seen = [(digit // 2 ** (3 - square % 4)) % 2 == 1 for digit in digits]
    looks = (
        changed.join(samples, on=["replay", "ally_team"])
        .filter(
            pl.col("frame") > pl.col("changed_frame"),
            pl.col("until_frame").is_null() | (pl.col("frame") < pl.col("until_frame")),
        )
        .join(places, on=["replay", "unit_id", "frame"], how="left")
        .with_columns(
            # a structure is in no snapshot: it stands where it changed hands
            (pl.coalesce("snapshot_x", "x") // pl.col("cell"))
            .clip(0, pl.col("columns") - 1)
            .alias("column"),
            (pl.coalesce("snapshot_z", "z") // pl.col("cell")).clip(0, row_count - 1).alias("row"),
        )
        .with_columns(
            pl.when(pl.col("sense") == "los")
            .then(seen[0])
            .otherwise(seen[0] | seen[1])
            .alias("seen")
        )
        .sort("frame")
    )
    gaps = (
        looks.group_by("_stretch", "changed_frame")
        .agg(
            pl.col("seen").first().alias("stayed"),
            pl.col("frame").filter(pl.col("seen")).first().alias("back_frame"),
        )
        .filter(~pl.col("stayed"))
        .sort("_stretch", "changed_frame")
        # changes of hands with no sight of the unit between them make one gap
        .unique(["_stretch", "back_frame"], keep="first", maintain_order=True)
    )
    numbered = rows.with_row_index("_stretch")
    until_gone = gaps.group_by("_stretch").agg(pl.col("changed_frame").first())
    before = numbered.join(until_gone, on="_stretch", how="left").with_columns(
        until_frame=pl.coalesce("changed_frame", "until_frame")
    )
    after = (
        gaps.with_columns(pl.col("changed_frame").shift(-1).over("_stretch").alias("_gone_again"))
        .filter(pl.col("back_frame").is_not_null())
        .join(numbered, on="_stretch")
        .with_columns(
            from_frame=pl.col("back_frame"),
            until_frame=pl.coalesce("_gone_again", "until_frame"),
        )
    )
    return pl.concat([before.select(rows.columns), after.select(rows.columns)])


def health_rows(health: pl.DataFrame, units: pl.DataFrame, versions: pl.DataFrame) -> pl.DataFrame:
    """The ``health`` timeline: the state's ``health`` lines (format 8), and full health
    at the frame each structure of `units` (from `unit_rows`) was finished, for the
    replays of `versions` (``replay``, ``version``: the state format) that write health."""
    written = versions.filter(pl.col("version") >= ARMY_FORMAT).select(
        pl.col("replay").cast(pl.String)
    )
    finished = (
        units.filter(~pl.col("moves"), pl.col("finished_frame").is_not_null())
        .join(written, on="replay", how="semi")
        .select(
            "replay",
            "unit_id",
            pl.col("finished_frame").alias("frame"),
            pl.lit(100, pl.Int16).alias("health_pct"),
        )
    )
    lines = health.select(
        pl.col("replay").cast(pl.String),
        pl.col("unit_id").cast(pl.Int32),
        pl.col("frame").cast(pl.Int32),
        pl.col("health_pct").cast(pl.Int16),
    )
    # a line of the frame a structure was finished says more than full health
    return (
        pl.concat([lines, finished.cast(lines.schema)])
        .unique(["replay", "unit_id", "frame"], keep="first", maintain_order=True)
        .sort("replay", "unit_id", "frame")
    )


def feature_rows(features: pl.DataFrame) -> pl.DataFrame:
    """The ``features`` timeline from the state's ``features`` table."""
    return features.select(
        pl.col("replay").cast(pl.String),
        pl.col("feature_id").cast(pl.Int32),
        pl.col("feature_def").cast(pl.String),
        pl.col("x").cast(pl.Int16),
        pl.col("z").cast(pl.Int16),
        pl.col("created_frame").cast(pl.Int32),
        pl.col("destroyed_frame").cast(pl.Int32),
        pl.col("metal").cast(pl.Float32),
        pl.col("energy").cast(pl.Float32),
        _today("resurrect_as").alias("resurrect_as"),
    )


def timelines(
    events: pl.DataFrame,
    snapshots: pl.DataFrame,
    features: pl.DataFrame,
    reclaim: pl.DataFrame,
    visibility: pl.DataFrame,
    work: pl.DataFrame,
    moving: pl.DataFrame,
    match_ids: pl.DataFrame,
    teams: pl.DataFrame,
    positions: pl.DataFrame | None = None,
    health: pl.DataFrame | None = None,
    versions: pl.DataFrame | None = None,
    coverage: pl.DataFrame | None = None,
) -> dict[str, pl.DataFrame]:
    """The timelines (`TIMELINES`) of a chunk of games from their state tables. `moving`
    says which unit types move (``replay``, ``unit_def``, ``moves``), `match_ids` gives each
    ``replay`` its ``match_id`` and `teams` each ``team`` its ``ally_team``. `positions`,
    `health` and `coverage` are the tables of state format 8, and `versions` the state
    format of each replay (``replay``, ``version``); without them, or for games of an
    earlier format, those timelines are empty. `positions` may have ``match_id`` instead of
    ``replay`` (`position_rows`): a game has hundreds of thousands of them."""
    units = unit_rows(events, moving)
    if positions is None:
        positions = pl.DataFrame(schema=POSITION_SCHEMA)
    if health is None or versions is None:
        health = pl.DataFrame(schema={"replay": pl.String, **HEALTH_SCHEMA})
        versions = pl.DataFrame(schema={"replay": pl.String, "version": pl.Int16})
    if coverage is None:
        coverage = pl.DataFrame(schema={"replay": pl.String, **COVERAGE_SCHEMA})
    found = {
        "units": units,
        "places": place_rows(events, snapshots, units),
        "features": feature_rows(features),
        "reclaim": reclaim.with_columns(pl.col("replay").cast(pl.String)),
        "sight": sight_rows(visibility, events, teams, snapshots, coverage),
        "work": work.with_columns(pl.col("replay").cast(pl.String)),
        "health": health_rows(health, units, versions),
        "coverage": coverage.with_columns(pl.col("replay").cast(pl.String)),
    }
    ids = match_ids.select(pl.col("replay").cast(pl.String), pl.col("match_id").cast(pl.Int64))
    if "match_id" not in positions.columns:
        positions = positions.with_columns(pl.col("replay").cast(pl.String)).join(ids, on="replay")
    found_timelines = {
        name: frame.join(ids, on="replay").select(list(TIMELINES[name])).cast(TIMELINES[name])  # type: ignore[arg-type]
        for name, frame in found.items()
    }
    found_timelines["positions"] = positions.select(list(POSITION_SCHEMA)).cast(POSITION_SCHEMA)  # type: ignore[arg-type]
    return {name: found_timelines[name] for name in TIMELINES}


def position_rows(
    paths: Sequence, match_ids: Sequence[int], until_frame: int | None = None
) -> pl.DataFrame:
    """The ``positions`` tables of some games (`paths`, a missing one adds none), keyed by
    `match_ids` instead of the replay's name, to `until_frame`: the timeline's rows."""
    frames = []
    for path, match_id in zip(paths, match_ids, strict=True):
        if not path.is_file():
            continue
        rows = pl.scan_parquet(path).select(
            pl.lit(match_id, pl.Int64).alias("match_id"), *list(POSITION_SCHEMA)[1:]
        )
        if until_frame is not None:
            rows = rows.filter(pl.col("frame") <= until_frame)
        frames.append(rows.collect().cast(POSITION_SCHEMA))  # type: ignore[arg-type]
    return pl.concat(frames) if frames else pl.DataFrame(schema=POSITION_SCHEMA)


def game_timelines(
    found: Mapping[str, pl.DataFrame], match_id: int = 0, format_8: bool = True
) -> dict[str, pl.DataFrame]:
    """The timelines of one game from all its state tables (`reason8.headless.tables.
    read_game`), as `match_id`. Without `format_8` the timelines that format adds
    (positions, structures' health, sight coverage) are left empty, as for a game of
    format 7."""
    rows = found["game"]
    moving = (
        rows.select("replay", "unit_defs")
        .explode("unit_defs")
        .unnest("unit_defs")
        .select("replay", pl.col("name").alias("unit_def"), (~pl.col("static")).alias("moves"))
    )
    return timelines(
        found["events"],
        found["units"],
        found["features"],
        found["reclaim"],
        found["visibility"],
        found["work"],
        moving,
        pl.DataFrame({"replay": [rows["replay"][0]], "match_id": [match_id]}),
        rows.select("replay", "teams").explode("teams").unnest("teams"),
        positions=found.get("positions") if format_8 else None,
        health=found.get("health") if format_8 else None,
        versions=rows.select("replay", "version"),
        coverage=found.get("coverage") if format_8 else None,
    )


def state_format(directory: Path) -> int:
    """The state format of the entities a policy table (`directory`) gives a model trained
    on it: `ARMY_FORMAT` when its training games have the positions of that format (units
    placed each second, structures' health), else the format before. The bot's library
    gives a model the entities of the format its file names (`reason8.policy.export`)."""
    path = directory / "timelines" / "positions" / "train.parquet"
    rows = pl.scan_parquet(path).select(pl.len()).collect().item() if path.is_file() else 0
    return ARMY_FORMAT if rows else LOADED_FORMAT


def read_timelines(directory: Path, split: str, match_id: int) -> dict[str, pl.DataFrame]:
    """The timelines of one game of a split of a policy table (`directory`), each sorted
    file filtered to the game; a timeline the table lacks is empty."""
    found = {}
    for name, schema in TIMELINES.items():
        path = directory / "timelines" / name / f"{split}.parquet"
        found[name] = (
            pl.scan_parquet(path).filter(pl.col("match_id") == match_id).collect()
            if path.is_file()
            else pl.DataFrame(schema=schema)
        )
    return found


# --- one game at a frame


def _pick(values: np.ndarray, index: np.ndarray, fill) -> np.ndarray:
    """``values[index]`` where `index` is at least 0, `fill` where it is -1."""
    if values.size == 0:
        return np.full(index.shape, fill, dtype=np.result_type(values.dtype, np.asarray(fill)))
    return np.where(index >= 0, values[np.maximum(index, 0)], fill)


def _array(frame: pl.DataFrame, column: str, dtype, fill) -> np.ndarray:
    return frame[column].fill_null(fill).to_numpy().astype(dtype, copy=False)


@dataclass
class TeamView:
    """The entities a team had at a frame. Every array of a group has one entry per entity.

    ``units``: ``unit_id``, ``type`` (index in the vocabulary, the radar blip's for an
    enemy on radar only), ``side`` (`OWN`, `ALLY`, `ENEMY`), ``x``, ``z``, ``health``
    (0..1, NaN when not known), ``build`` (0..1, as of the last snapshot), ``finished``,
    ``in_sight`` (an enemy in sight, not
    radar only; true for the team's own), ``place_age`` (frames since its place was
    seen), ``task`` (index in `WORK_TASKS` of what a builder of the team's own
    worked on, -1 for units without work lines and for allies and enemies).
    ``features``: ``feature_id``, ``x``, ``z``, ``metal``, ``energy`` (left, as far as the
    reclaim lines tell), ``wreck_of`` (type index, -1 for features that are not wrecks).
    ``spots``: ``spot``, ``x``, ``z``, ``metal``, ``state`` (`FREE`, or `TAKEN_OWN`,
    `TAKEN_ALLY`, `TAKEN_ENEMY` by whose extractor is on it, an enemy's from first sight until
    the team knows it is gone).
    """

    units: dict[str, np.ndarray]
    features: dict[str, np.ndarray]
    spots: dict[str, np.ndarray]


class GameEntities:
    """The timelines of one game, ready to give the entities at any frame.

    `tables` are the game's rows of each timeline (`TIMELINES`) and, if any, its ``builds``
    (`BUILD_SCHEMA`), `teams` maps every team of
    the game to its ally team, `spots` the map's metal spots (``spot``, ``x``, ``z``,
    ``metal``), `vocabulary` the unit types by index, `extractors` the types that extract
    metal."""

    def __init__(
        self,
        tables: Mapping[str, pl.DataFrame],
        teams: Mapping[int, int],
        spots: pl.DataFrame,
        vocabulary: Sequence[str],
        extractors: Sequence[str],
    ) -> None:
        self.index = {name: position for position, name in enumerate(vocabulary)}
        unknown = self.index.get(RADAR_BLIP, len(vocabulary))
        self.unknown_type = unknown

        def types(column: pl.Series) -> np.ndarray:
            return np.array(
                [self.index.get(name, unknown) if name else -1 for name in column.to_list()],
                dtype=np.int32,
            )

        units = tables["units"]
        self.unit_id = _array(units, "unit_id", np.int32, -1)
        self.unit_type = types(units["unit_def"])
        self.team = _array(units, "team", np.int32, -1)
        self.ally_team = np.array([teams.get(team, -1) for team in self.team], dtype=np.int32)
        self.unit_x = _array(units, "x", np.float32, 0)
        self.unit_z = _array(units, "z", np.float32, 0)
        self.from_frame = _array(units, "from_frame", np.int32, 0)
        self.finished_frame = _array(units, "finished_frame", np.int32, NEVER)
        self.until_frame = _array(units, "until_frame", np.int32, NEVER)
        self.moves = _array(units, "moves", bool, True)
        extractor_types = {self.index[name] for name in extractors if name in self.index}
        self.is_extractor = np.isin(self.unit_type, list(extractor_types))

        places = tables["places"].sort("unit_id", "frame")
        self.place_key = (places["unit_id"].to_numpy().astype(np.int64) << 32) | places[
            "frame"
        ].to_numpy().astype(np.int64)
        self.place_x = _array(places, "x", np.float32, 0)
        self.place_z = _array(places, "z", np.float32, 0)
        self.place_health = _array(places, "health_pct", np.float32, np.nan) / 100
        self.place_build = _array(places, "build_pct", np.float32, np.nan) / 100
        self.place_frame = places["frame"].to_numpy().astype(np.int32)
        # the last snapshot with health, for each place line (lines have none)
        has_health = ~np.isnan(self.place_health)
        last = np.where(has_health, np.arange(len(has_health)), -1)
        np.maximum.accumulate(last, out=last)
        same_unit = last >= 0
        same_unit[same_unit] = (
            (places["unit_id"].to_numpy()[last[same_unit]])
            == (places["unit_id"].to_numpy()[same_unit])
        )
        self.place_last_health = np.where(same_unit, last, -1)

        positions = tables.get("positions", pl.DataFrame(schema=POSITION_SCHEMA))
        positions = positions.sort("unit_id", "frame")
        self.position_key = (positions["unit_id"].to_numpy().astype(np.int64) << 32) | positions[
            "frame"
        ].to_numpy().astype(np.int64)
        self.position_x = _array(positions, "x", np.float32, 0)
        self.position_z = _array(positions, "z", np.float32, 0)
        self.position_health = _array(positions, "health_pct", np.float32, np.nan) / 100
        self.position_frame = positions["frame"].to_numpy().astype(np.int32)
        health = tables.get("health", pl.DataFrame(schema=HEALTH_SCHEMA))
        health = health.sort("unit_id", "frame")
        self.health_key = (health["unit_id"].to_numpy().astype(np.int64) << 32) | health[
            "frame"
        ].to_numpy().astype(np.int64)
        self.health_frame = self.health_key & 0xFFFFFFFF
        self.health_value = _array(health, "health_pct", np.float32, np.nan) / 100
        builds = tables.get("builds", pl.DataFrame(schema=BUILD_SCHEMA)).sort("unit_id", "frame")
        self.build_key = (builds["unit_id"].to_numpy().astype(np.int64) << 32) | builds[
            "frame"
        ].to_numpy().astype(np.int64)
        self.build_frame = self.build_key & 0xFFFFFFFF
        self.build_value = _array(builds, "build_pct", np.float32, 0) / 100
        self._coverage = tables.get("coverage", pl.DataFrame(schema=COVERAGE_SCHEMA))
        self._sighted: dict[int, tuple[np.ndarray, float, int]] = {}

        sight = tables["sight"]
        self.sight_unit = _array(sight, "unit_id", np.int32, -1)
        self.sight_ally = _array(sight, "ally_team", np.int32, -1)
        self.sight_los = (sight["sense"].cast(pl.String) == "los").to_numpy()
        self.sight_from = _array(sight, "from_frame", np.int32, 0)
        self.sight_until = _array(sight, "until_frame", np.int32, NEVER)
        self._sight_of: dict[int, tuple[np.ndarray, ...]] = {}
        self._extractor_memory: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._first_sighted: dict[int, np.ndarray] = {}
        # the span of the unit ids of the units and the sight lines, for `among`
        ids = np.concatenate([self.unit_id, self.sight_unit])
        self._id_low = int(ids.min()) if ids.size else 0
        self._id_span = int(ids.max()) - self._id_low + 1 if ids.size else 0

        features = tables["features"]
        self.feature_id = _array(features, "feature_id", np.int32, -1)
        self.feature_x = _array(features, "x", np.float32, 0)
        self.feature_z = _array(features, "z", np.float32, 0)
        self.feature_from = _array(features, "created_frame", np.int32, 0)
        self.feature_until = _array(features, "destroyed_frame", np.int32, NEVER)
        self.feature_metal = _array(features, "metal", np.float32, 0)
        self.feature_energy = _array(features, "energy", np.float32, 0)
        self.feature_wreck_of = types(features["resurrect_as"])
        reclaim = tables["reclaim"].sort("frame")
        self.reclaim_feature = _array(reclaim, "feature_id", np.int32, -1)
        self.reclaim_frame = _array(reclaim, "frame", np.int32, 0)
        self.reclaim_metal = _array(reclaim, "metal", np.float32, 0)
        self.reclaim_energy = _array(reclaim, "energy", np.float32, 0)

        work = tables["work"].sort("unit_id", "frame")
        self.work_key = (work["unit_id"].to_numpy().astype(np.int64) << 32) | work[
            "frame"
        ].to_numpy().astype(np.int64)
        self.work_frame = self.work_key & 0xFFFFFFFF
        self.work_task = (
            work["task"].to_physical().to_numpy().astype(np.int8)
            if work.height
            else np.zeros(0, np.int8)
        )

        spots = spots.sort("spot")
        self.spot = _array(spots, "spot", np.int32, -1)
        self.spot_x = _array(spots, "x", np.float32, 0)
        self.spot_z = _array(spots, "z", np.float32, 0)
        self.spot_metal = _array(spots, "metal", np.float32, 0)
        self.teams = dict(teams)

    def sight_begun(self, ally_team: int, frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The sight lines of `ally_team` that began by `frame`: the unit of each, whether
        it was in sight (not radar only) and the frame it ended. The lines of an ally team
        are kept in the order they begin, so those begun by a frame are the first of them:
        a view of a frame reads these and not every line of the game."""
        if ally_team not in self._sight_of:
            rows = np.nonzero(self.sight_ally == ally_team)[0]
            rows = rows[np.argsort(self.sight_from[rows], kind="stable")]
            self._sight_of[ally_team] = (
                self.sight_from[rows],
                self.sight_unit[rows],
                self.sight_los[rows],
                self.sight_until[rows],
            )
        begins, unit, los, until = self._sight_of[ally_team]
        count = int(np.searchsorted(begins, frame, side="right"))
        return unit[:count], los[:count], until[:count]

    def first_sighted_by_life(self, ally_team: int) -> np.ndarray:
        """For each life of `self.unit_id`, the first frame `ally_team` had that enemy life
        in sight (not radar only), or `NEVER` if never sighted during that life."""
        if ally_team not in self._first_sighted:
            first = np.full(self.unit_id.size, NEVER, np.int32)
            rows = (self.sight_ally == ally_team) & self.sight_los
            enemy_idx = np.nonzero((self.ally_team != ally_team) & (self.ally_team >= 0))[0]
            if rows.any() and enemy_idx.size:
                lives_df = pl.DataFrame(
                    {
                        "life": enemy_idx,
                        "unit_id": self.unit_id[enemy_idx],
                        "from_frame": self.from_frame[enemy_idx],
                        "until_frame": self.until_frame[enemy_idx],
                    }
                )
                sight_df = pl.DataFrame(
                    {
                        "unit_id": self.sight_unit[rows],
                        "sight_from": self.sight_from[rows],
                        "sight_until": self.sight_until[rows],
                    }
                )
                found = (
                    lives_df.join(sight_df, on="unit_id")
                    .filter(
                        (pl.col("from_frame") < pl.col("sight_until"))
                        & (pl.col("until_frame") > pl.col("sight_from"))
                    )
                    .group_by("life")
                    .agg(pl.max_horizontal("from_frame", "sight_from").min().alias("first"))
                )
                if found.height:
                    first[found["life"].to_numpy()] = found["first"].to_numpy()
            self._first_sighted[ally_team] = first
        return self._first_sighted[ally_team]

    def among(self, unit_ids: np.ndarray, members: np.ndarray) -> np.ndarray:
        """Whether each of `unit_ids` is among `members`, both of them ids of the game's
        units or sight lines: what ``np.isin`` gives, from a table over the ids instead of
        a sort, which is what a view of every frame spent most of its time on."""
        if self._id_span > ID_TABLE:
            return np.isin(unit_ids, members)
        table = np.zeros(self._id_span, bool)
        table[members - self._id_low] = True
        return table[unit_ids - self._id_low]

    def _last(self, keys: np.ndarray, unit_ids: np.ndarray, frame: int | np.ndarray) -> np.ndarray:
        """For each of `unit_ids`, the index of its last row in `keys` up to `frame` (one
        frame, or one per unit), or -1."""
        wanted = (unit_ids.astype(np.int64) << 32) | np.asarray(frame, np.int64)
        found = np.searchsorted(keys, wanted, side="right") - 1
        valid = found >= 0
        valid[valid] = (keys[found[valid]] >> 32) == unit_ids[valid]
        return np.where(valid, found, -1)

    def track(
        self, unit_ids: np.ndarray, frame: int | np.ndarray, since: int | np.ndarray = 0
    ) -> dict[str, np.ndarray]:
        """Where each of `unit_ids` was last seen up to `frame` (one frame, or one per
        unit), from its places and positions (`TIMELINES`), not before `since` (its life's
        first frame): ``found``, ``x``, ``z``, ``seen`` (the frame), ``health`` (0..1, NaN
        unknown) and ``build`` (NaN unknown) as of the last line that had them."""
        unit_ids = np.asarray(unit_ids)
        place = self._last(self.place_key, unit_ids, frame)
        place_seen = _pick(self.place_frame, place, -1)
        place[place_seen < since] = -1
        place_seen[place < 0] = -1
        position = self._last(self.position_key, unit_ids, frame)
        position_seen = _pick(self.position_frame, position, -1)
        position[position_seen < since] = -1
        position_seen[position < 0] = -1
        from_position = position_seen > place_seen
        x = np.where(
            from_position, _pick(self.position_x, position, 0), _pick(self.place_x, place, 0)
        )
        z = np.where(
            from_position, _pick(self.position_z, position, 0), _pick(self.place_z, place, 0)
        )
        # health: the later of the place's last snapshot with it and the position
        last_health = _pick(self.place_last_health, place, -1)
        snapshot_seen = _pick(self.place_frame, last_health, -1)
        last_health[snapshot_seen < since] = -1
        snapshot_seen[last_health < 0] = -1
        health = np.where(
            position_seen > snapshot_seen,
            _pick(self.position_health, position, np.nan),
            _pick(self.place_health, last_health, np.nan),
        )
        return {
            "found": (place >= 0) | (position >= 0),
            "x": x.astype(np.float32),
            "z": z.astype(np.float32),
            "seen": np.maximum(place_seen, position_seen),
            "health": health.astype(np.float32),
            "build": _pick(self.place_build, last_health, np.nan).astype(np.float32),
        }

    def structure_health(
        self, unit_ids: np.ndarray, frame: int, since: int | np.ndarray = 0
    ) -> np.ndarray:
        """The health (0..1) of finished structures at `frame` from the ``health``
        timeline, not before `since` (its life's first frame); NaN where not known (before
        state format 8)."""
        unit_ids = np.asarray(unit_ids)
        found = self._last(self.health_key, unit_ids, frame)
        seen = _pick(self.health_frame, found, -1)
        found[seen < since] = -1
        return _pick(self.health_value, found, np.nan).astype(np.float32)

    def _sighted_squares(self, ally_team: int) -> tuple[np.ndarray, float, int]:
        """The squares the ally team had in sight and when, as keys (square << 32 |
        frame), sorted; the size of a square and the columns of the grid."""
        if ally_team not in self._sighted:
            rows = self._coverage.filter(pl.col("ally_team") == ally_team).sort("frame")
            keys = np.zeros(0, np.int64)
            cell, columns = 1.0, 0
            if rows.height:
                cell, columns = float(rows["cell"][0]), int(rows["columns"][0])
                bits = np.array(
                    [
                        np.unpackbits(
                            np.frombuffer(
                                bytes.fromhex(text.ljust(2 * -(-len(text) // 2), "0")), np.uint8
                            )
                        )[: 4 * len(text)]
                        for text in rows["los"].to_list()
                    ]
                )
                sample, square = np.nonzero(bits)
                keys = np.sort(
                    (square.astype(np.int64) << 32)
                    | rows["frame"].to_numpy()[sample].astype(np.int64)
                )
            self._sighted[ally_team] = (keys, cell, columns)
        return self._sighted[ally_team]

    def sighted_since(
        self, ally_team: int, x: np.ndarray, z: np.ndarray, since: np.ndarray, frame: int
    ) -> np.ndarray:
        """Whether the ally team had each place in sight after `since` and by `frame`, by
        the coverage grid (state format 8; false without one)."""
        keys, cell, columns = self._sighted_squares(ally_team)
        if keys.size == 0 or np.size(x) == 0:
            return np.zeros(np.size(x), bool)
        square = (np.floor(np.asarray(z) / cell) * columns + np.floor(np.asarray(x) / cell)).astype(
            np.int64
        )
        last = np.searchsorted(keys, (square << 32) | np.int64(frame), side="right") - 1
        found = last >= 0
        at = keys[np.maximum(last, 0)]
        found &= (at >> 32) == square
        found &= (at & 0xFFFFFFFF) > np.asarray(since)
        return found

    def units_at(self, frame: int, team: int) -> dict[str, np.ndarray]:
        """The ``units`` of what `team` had at `frame` (`at`), for a reader that needs
        neither the features nor the metal spots."""
        return self._units_at(frame, team)[0]

    def _units_at(self, frame: int, team: int) -> tuple[dict[str, np.ndarray], ...]:
        """The units of `at`, and what the metal spots need besides: the game's units that
        are the team's side's and the enemy's at the frame."""
        ally_team = self.teams[team]
        alive = (self.from_frame <= frame) & (self.until_frame > frame)
        friendly = alive & (self.ally_team == ally_team)
        enemy = alive & (self.ally_team != ally_team) & (self.ally_team >= 0)

        seen_unit, seen_los, seen_until = self.sight_begun(ally_team, frame)
        now = seen_until > frame
        in_los = self.among(self.unit_id, seen_unit[now & seen_los])
        on_radar = self.among(self.unit_id, seen_unit[now & ~seen_los])
        visible = enemy & (in_los | on_radar)
        chosen = friendly | visible
        index = np.nonzero(chosen)[0]
        ids = self.unit_id[index]

        x, z = self.unit_x[index].copy(), self.unit_z[index].copy()
        health = np.full(index.size, np.nan, np.float32)
        finished = self.finished_frame[index] <= frame
        # a unit being built is at 0 until its first snapshot
        build = np.where(finished, 1.0, 0.0).astype(np.float32)
        age = np.zeros(index.size, np.int32)
        # units that move, and structures being built, have places over time
        timed = self.moves[index] | ~finished
        found = self.track(ids[timed], frame, self.from_frame[index][timed])
        has = np.zeros(index.size, bool)
        has[timed] = found["found"]
        x[has], z[has] = found["x"][found["found"]], found["z"][found["found"]]
        age[has] = frame - found["seen"][found["found"]]
        health[timed] = found["health"]
        unfinished = np.zeros(index.size, bool)
        unfinished[timed] = ~np.isnan(found["build"])
        unfinished &= ~finished
        build[unfinished] = found["build"][unfinished[timed]]
        # finished structures: their health lines, from state format 8
        standing = ~timed
        health[standing] = self.structure_health(
            ids[standing], frame, self.from_frame[index][standing]
        )

        side = np.where(
            self.team[index] == team, OWN, np.where(self.ally_team[index] == ally_team, ALLY, ENEMY)
        ).astype(np.int8)
        # the team's and its allies' structures being built: the last reading of their life
        building = (side != ENEMY) & ~finished & ~self.moves[index]
        reading = self._last(self.build_key, ids[building], frame)
        read = _pick(self.build_frame, reading, -1) >= self.from_frame[index][building]
        build[building] = np.where(
            read, _pick(self.build_value, reading, 0), build[building]
        ).astype(np.float32)
        types = self.unit_type[index].copy()
        sight = np.where(side == ENEMY, in_los[index], True)
        types[(side == ENEMY) & ~sight] = self.unknown_type
        work = self._last(self.work_key, ids, frame)
        work[_pick(self.work_frame, work, -1) < self.from_frame[index]] = -1
        work[side != OWN] = -1  # the game does not tell a player what others work on
        task = _pick(self.work_task, work, -1).astype(np.int8)
        units = {
            "unit_id": ids,
            "type": types,
            "side": side,
            "x": x,
            "z": z,
            "health": health,
            "build": build,
            "finished": finished,
            "in_sight": sight,
            "place_age": age,
            "task": task,
        }
        return units, friendly, enemy

    def at(self, frame: int, team: int) -> TeamView:
        """What `team` had at `frame` (after that frame's events): its own and allied
        units, the enemy units in its ally team's sight or radar, the features and the
        metal spots."""
        units, friendly, enemy = self._units_at(frame, team)
        features = (self.feature_from <= frame) & (self.feature_until > frame)
        feature_index = np.nonzero(features)[0]
        # what the stretches of reclaiming that ended by now took off
        taken = self.reclaim_frame <= frame
        metal = self.feature_metal[feature_index].copy()
        energy = self.feature_energy[feature_index].copy()
        if taken.any() and feature_index.size:
            order = np.argsort(self.feature_id[feature_index], kind="stable")
            sorted_ids = self.feature_id[feature_index][order]
            position = np.searchsorted(sorted_ids, self.reclaim_feature[taken])
            position = np.minimum(position, sorted_ids.size - 1)
            hit = sorted_ids[position] == self.reclaim_feature[taken]
            np.subtract.at(metal, order[position[hit]], self.reclaim_metal[taken][hit])
            np.subtract.at(energy, order[position[hit]], self.reclaim_energy[taken][hit])
        np.maximum(metal, 0, out=metal)
        np.maximum(energy, 0, out=energy)

        state = np.full(self.spot.size, FREE, np.int8)
        if self.spot.size:
            ally_team = self.teams[team]
            known_enemy = enemy & (self.first_sighted_by_life(ally_team) <= frame)
            known_enemy[self._remembered_after_end(ally_team, frame)] = True
            for owner, mask in (
                (TAKEN_ENEMY, known_enemy),
                (TAKEN_ALLY, friendly & (self.team != team)),
                (TAKEN_OWN, friendly & (self.team == team)),
            ):
                on = np.nonzero(mask & self.is_extractor)[0]
                if on.size == 0:
                    continue
                squared = (self.unit_x[on, None] - self.spot_x[None, :]) ** 2 + (
                    self.unit_z[on, None] - self.spot_z[None, :]
                ) ** 2
                state[(squared <= SPOT_RADIUS**2).any(axis=0)] = owner

        return TeamView(
            units=units,
            features={
                "feature_id": self.feature_id[feature_index],
                "x": self.feature_x[feature_index],
                "z": self.feature_z[feature_index],
                "metal": metal,
                "energy": energy,
                "wreck_of": self.feature_wreck_of[feature_index],
            },
            spots={
                "spot": self.spot,
                "x": self.spot_x,
                "z": self.spot_z,
                "metal": self.spot_metal,
                "state": state,
            },
        )

    def _remembered_after_end(self, ally_team: int, frame: int) -> np.ndarray:
        """Extractor lives the team still remembers after their owner's row ended."""
        if ally_team not in self._extractor_memory:
            self._extractor_memory[ally_team] = self._extractor_claims(ally_team)
        life, until, check_from = self._extractor_memory[ally_team]
        held = (self.until_frame[life] <= frame) & (frame < until)
        remembered = life[held]
        if not remembered.size:
            return remembered
        seen_empty = self.sighted_since(
            ally_team, self.unit_x[remembered], self.unit_z[remembered], check_from[held] - 1, frame
        )
        return remembered[~seen_empty]

    def _extractor_claims(self, ally_team: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ended owner rows, when the team knows the id is gone, and the first frame
        it can check the ground. Without a grid, keep the pre-format-8 life boundary."""
        if self._coverage.filter(pl.col("ally_team") == ally_team).is_empty():
            empty = np.empty(0, np.int32)
            return empty, empty, empty

        first = self.first_sighted_by_life(ally_team)
        seen = np.flatnonzero(self.is_extractor & (first < NEVER) & (self.until_frame < NEVER))
        ends = self._extractor_ends()
        lines = (self.sight_ally == ally_team) & self.among(self.sight_unit, self.unit_id[seen])
        sightings = {}
        for row in np.flatnonzero(lines):
            sightings.setdefault(self.sight_unit[row], []).append(row)

        friendly = self.ally_team == ally_team
        until = np.full(seen.size, NEVER, np.int32)
        check_from = np.full(seen.size, NEVER, np.int64)
        for index, life in enumerate(seen):
            unit = self.unit_id[life]
            end = ends[life]
            rows = sightings[unit]
            began, left = self.sight_from[rows], self.sight_until[rows]
            # A destruction seen in sight or on radar closes its line one frame later.
            if np.any((began <= end) & (left > end)):
                until[index] = end
                continue

            # A capture or an identified new unit with this id replaces the old memory.
            joined = friendly & (self.unit_id == unit) & (self.from_frame >= end)
            in_sight = self.sight_los[rows]
            until[index] = min(
                self.from_frame[joined].min(initial=NEVER),
                began[in_sight & (began > end)].min(initial=NEVER),
            )
            last = left[in_sight & (began < end)].max()
            check_from[index] = max(end, int(last) + SNAPSHOT_FRAMES)
        return seen, until, check_from

    def _extractor_ends(self) -> np.ndarray:
        """A gift between enemies starts another owner's row for the same building."""
        ends = self.until_frame.copy()
        extractors = np.flatnonzero(self.is_extractor)
        end_by_start = {}
        for life in extractors[np.argsort(self.from_frame[extractors])[::-1]]:
            unit, side = self.unit_id[life], self.ally_team[life]
            ends[life] = end_by_start.get((unit, side, ends[life]), ends[life])
            end_by_start[unit, side, self.from_frame[life]] = ends[life]
        return ends
