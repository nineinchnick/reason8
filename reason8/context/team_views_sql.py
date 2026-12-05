"""What every team had at many moments of some games, as DuckDB SQL over whole games.

`reason8.context.entities.GameEntities.at` gives the entities a team had at one frame; the
queries of ``sql/team_views``, with those every view of a team shares
(`reason8.context.views_sql`), give the same three groups (`TeamView`) for all the moments
asked for, of one game or several at once:

    connection = views_sql.connect(threads=4, memory_limit="1GB")
    load_games(connection, policy_directory, "validation", match_ids, moments, vocabulary,
               extractors)
    run_queries(connection)
    game = GameViews(connection, match_id)
    view = game.at(frame, team)             # a TeamView

``view_units`` has one row per moment (``match_id``, ``frame``, ``team``) and unit, with
the fields of `TeamView.units` and the same types; ``view_spots`` a row per moment and
metal spot someone has; ``feature_states`` a row per feature and stretch of frames it is
there with the same metal and energy left, which a moment's features are read from;
``view_spot_danger`` a row per moment and metal spot with army near it or a spot held
(`TeamView.danger`, which `GameEntities` does not give). `GameViews` lists a moment's
entities in `GameEntities.at`'s order. The policy samples (`reason8.policy.samples`) and
the check of the library's inputs (`reason8.bot.policy_inputs`) take their views from
here.

The queries read the games' rows from tables of the connection, each with ``match_id``:
the timelines of the policy table (`TIMELINES`; ``units``, ``features`` and ``reclaim``
with their rows' order in the table: ``unit_order``, ``feature_order``,
``reclaim_order``), ``teams`` (``team``, ``ally_team``), ``spots`` (the metal spots of each
game's map, with ``spot_index``, their place among them), ``game_moments``
(``state_frame``, ``team``), and the numbering of types and tasks (`set_numbering`).
`load_games` has DuckDB read them from the Parquet files of the policy table; `load_frames`
takes one game's from data frames.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from reason8.context import entities
from reason8.context.entities import (
    DANGER_FIELDS,
    DANGER_MEMORY,
    DANGER_RADIUS,
    FREE,
    NEVER,
    RADAR_BLIP,
    SPOT_RADIUS,
    TeamView,
)
from reason8.context.views_sql import SHARED_SQL, MomentRows, table_of
from reason8.headless.tables import WORK_TASKS

SQL_DIRECTORY = Path(__file__).parent / "sql" / "team_views"
#: The files of the queries in the order they run.
QUERY_FILES = (
    SHARED_SQL / "lives.sql",
    SHARED_SQL / "enemy_sightings.sql",
    SQL_DIRECTORY / "units_in_view.sql",
    SHARED_SQL / "unit_states.sql",
    SQL_DIRECTORY / "units.sql",
    SQL_DIRECTORY / "features.sql",
    SQL_DIRECTORY / "spots.sql",
    SHARED_SQL / "unseen_enemies.sql",
    SQL_DIRECTORY / "spot_danger.sql",
)
#: The timelines of the policy table the queries read, and the column that keeps the order
#: of the rows of those a view lists in it.
TIMELINES = ("units", "places", "positions", "health", "sight", "work", "features", "reclaim")
ROW_ORDER = {"units": "unit_order", "features": "feature_order", "reclaim": "reclaim_order"}
#: The fields of the units and the features of a `TeamView`. A moment's entities come as
#: `GameEntities.at` lists them: as the units and the features tables have them.
UNIT_FIELDS = (
    *("unit_id", "type", "side", "x", "z", "health", "build"),
    *("finished", "in_sight", "place_age", "task"),
)
FEATURE_FIELDS = ("feature_id", "x", "z", "metal", "energy", "wreck_of")


def set_numbering(
    connection: duckdb.DuckDBPyConnection, vocabulary: Sequence[str], extractors: Sequence[str]
) -> None:
    """The numbers the views are written in, as tables and variables of `connection`: the
    unit types by index (`vocabulary`) with which of them extract metal (`extractors`),
    the tasks of builders, and the settings of the views."""
    radar_type = vocabulary.index(RADAR_BLIP) if RADAR_BLIP in vocabulary else len(vocabulary)
    extracting = set(extractors)
    unit_types = pl.DataFrame(
        {
            "type": list(range(len(vocabulary))),
            "unit_def": list(vocabulary),
            # the classes of the army's views, which the shared queries carry: none here
            "class_index": [-1] * len(vocabulary),
            "is_army": [False] * len(vocabulary),
            "is_extractor": [name in extracting for name in vocabulary],
        },
        schema={
            "type": pl.Int32,
            "unit_def": pl.String,
            "class_index": pl.Int32,
            "is_army": pl.Boolean,
            "is_extractor": pl.Boolean,
        },
    )
    work_tasks = pl.DataFrame(
        {"task": list(WORK_TASKS), "task_index": list(range(len(WORK_TASKS)))},
        schema={"task": pl.String, "task_index": pl.Int32},
    )
    table_of(connection, "unit_types", unit_types)
    table_of(connection, "work_tasks", work_tasks)
    variables = {
        "never_frame": int(NEVER),
        "radar_type": radar_type,
        "danger_memory_frames": DANGER_MEMORY,
    }
    for name, value in variables.items():
        connection.execute(f"set variable {name} = {int(value)}::integer")
    connection.execute(f"set variable spot_radius_squared = {float(SPOT_RADIUS**2)}::float")
    connection.execute(f"set variable danger_radius = {float(DANGER_RADIUS)}::double")


def load_games(
    connection: duckdb.DuckDBPyConnection,
    directory: Path,
    split: str,
    match_ids: Sequence[int],
    moments: pl.DataFrame,
    vocabulary: Sequence[str],
    extractors: Sequence[str],
) -> None:
    """The rows of the games `match_ids` of a split of the policy table in `directory`,
    read by DuckDB from its Parquet files, and the `moments` to view (``match_id``,
    ``state_frame``, ``team``). A timeline the table lacks is empty."""
    set_numbering(connection, vocabulary, extractors)
    games = ", ".join(str(int(match_id)) for match_id in match_ids)
    for name in TIMELINES:
        path = directory / "timelines" / name / f"{split}.parquet"
        if not path.is_file():
            empty = pl.DataFrame(schema=entities.TIMELINES[name])
            if name in ROW_ORDER:
                empty = empty.with_row_index(ROW_ORDER[name])
            table_of(connection, name, empty)
            continue
        columns, options = "*", ""
        if name in ROW_ORDER:
            columns = f"* exclude (file_row_number), file_row_number as {ROW_ORDER[name]}"
            options = ", file_row_number = true"
        connection.execute(
            f"create or replace temp table {name} as select {columns} "
            f"from read_parquet('{path}'{options}) where match_id in ({games})"
        )
    connection.execute(
        f"create or replace temp table teams as select match_id, team, ally_team "
        f"from read_parquet('{directory / 'teams.parquet'}') where match_id in ({games})"
    )
    connection.execute(
        f"""
        create or replace temp table spots as
        select
            games.match_id,
            spots.spot,
            spots.x,
            spots.z,
            spots.metal,
            row_number() over (partition by games.match_id order by spots.spot) - 1
                as spot_index
        from read_parquet('{directory / "games.parquet"}') as games
        join read_parquet('{directory / "metal_spots.parquet"}') as spots
            on spots.map = games.map
        where games.match_id in ({games})
        """
    )
    table_of(connection, "game_moments", moments.select("match_id", "state_frame", "team"))


def load_frames(
    connection: duckdb.DuckDBPyConnection,
    timelines: Mapping[str, pl.DataFrame],
    teams: Mapping[int, int],
    spots: pl.DataFrame,
    moments: Sequence[tuple[int, int]],
    vocabulary: Sequence[str],
    extractors: Sequence[str],
    match_id: int = 1,
    append: bool = False,
) -> None:
    """One game's rows from data frames, as `GameEntities` takes them: its `timelines` (of
    `match_id`), the ally team of each team and the metal `spots` of its map; and the
    `moments` to view, each a frame and a team. With `append` the game is added to those
    loaded before."""
    set_numbering(connection, vocabulary, extractors)
    game = pl.lit(match_id, pl.Int64).alias("match_id")
    frames = {name: timelines[name].with_columns(game) for name in TIMELINES}
    for name, order in ROW_ORDER.items():
        frames[name] = frames[name].with_row_index(order)
    frames["teams"] = pl.DataFrame(
        {"team": list(teams), "ally_team": list(teams.values())},
        schema={"team": pl.Int32, "ally_team": pl.Int32},
    ).with_columns(game)
    frames["spots"] = (
        spots.sort("spot")
        .select("spot", "x", "z", "metal")
        .with_row_index("spot_index")
        .with_columns(game)
    )
    frames["game_moments"] = pl.DataFrame(
        {"state_frame": [frame for frame, _ in moments], "team": [team for _, team in moments]},
        schema={"state_frame": pl.Int32, "team": pl.Int32},
    ).with_columns(game)
    for name, frame in frames.items():
        table_of(connection, name, frame, append)


def queries() -> list[tuple[str, str]]:
    """The files of the queries in the order they run, with their text."""
    return [(path.name, path.read_text()) for path in QUERY_FILES]


def run_queries(connection: duckdb.DuckDBPyConnection) -> None:
    """Make ``view_units`` and ``view_spots`` of every moment loaded into `connection`
    (`load_games`, `load_frames`), and ``feature_states`` of its games."""
    for _, text in queries():
        connection.execute(text)


class GameViews:
    """The views of one game's moments from the tables `run_queries` made, each given as
    `GameEntities.at` gives it: the same fields, types and order of entities."""

    def __init__(self, connection: duckdb.DuckDBPyConnection, match_id: int) -> None:
        self.units = MomentRows(connection, "view_units", UNIT_FIELDS, "unit_order", match_id)
        columns = ", ".join(("from_frame", "until_frame", *FEATURE_FIELDS))
        #: The features' stretches, each with the frames it lasts.
        self.features = connection.execute(
            f"select {columns} from feature_states where match_id = ? "
            "order by feature_order, from_frame",
            [match_id],
        ).fetchnumpy()
        spots = connection.execute(
            "select spot, x, z, metal from spots where match_id = ? order by spot_index",
            [match_id],
        ).fetchnumpy()
        #: The game's metal spots, the same at every moment.
        self.spots = {
            "spot": spots["spot"].astype(np.int32),
            **{name: spots[name].astype(np.float32) for name in ("x", "z", "metal")},
        }
        #: The spots someone has at each moment: their places among the spots, and who.
        self.taken = MomentRows(
            connection, "view_spots", ("spot_index", "state"), "spot_index", match_id
        )
        #: The danger at the spots with army near or a spot held, at each moment.
        self.danger = MomentRows(
            connection, "view_spot_danger", ("spot_index", *DANGER_FIELDS), "spot_index", match_id
        )

    def at(self, frame: int, team: int) -> TeamView:
        """What `team` had at `frame`, a moment that was loaded."""
        state = np.full(self.spots["spot"].size, FREE, np.int8)
        taken = self.taken.at(frame, team)
        state[taken["spot_index"]] = taken["state"]
        there = (self.features["from_frame"] <= frame) & (self.features["until_frame"] > frame)
        spots = self.spots["spot"].size
        danger = {
            name: np.full(spots, np.nan if name.endswith("_land") else 0, np.float32)
            for name in DANGER_FIELDS
        }
        found = self.danger.at(frame, team)
        for name in DANGER_FIELDS:
            danger[name][found["spot_index"]] = found[name]
        return TeamView(
            units=self.units.at(frame, team),
            features={name: self.features[name][there] for name in FEATURE_FIELDS},
            spots={**self.spots, "state": state},
            danger=danger,
        )
