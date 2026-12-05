"""What every team knew at every moment of some games, as DuckDB SQL over whole games.

`reason8.context.army_loader.ArmyGame.at` gives one moment's view at a time; the queries of
``sql/army_views`` give the same five groups (`ArmyView`) for all the moments of one game
or several at once, one row per moment and entity:

    connection = connect(threads=1, memory_limit="4GB")
    load_games(connection, army_directory, "validation", match_ids)
    views = moment_views(connection)        # {"army": pyarrow.Table, "allies": ..., ...}

Each table has the moment (``match_id``, ``frame``, ``team``) and the fields of its group
in `ArmyView`, with the same types. Nothing reads these yet: the army samples
(`reason8.army.samples`) still take their views from `ArmyGame.at`.

The queries read the games' rows from tables of the connection, each with ``match_id``:
the timelines of the policy table (``units``, ``places``, ``positions``, ``health``,
``coverage``, ``sight``), the army table's ``steps`` (with ``step_order``, their order in
the table) and ``hurt``, ``game_moments`` (``state_frame``, ``team``), ``teams``
(``team``, ``ally_team``), and the numbering of types, classes and orders
(`set_numbering`). `load_games` has DuckDB read them from the Parquet files of the tables
on disk; `load_frames` takes one game's from data frames.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pyarrow

from reason8.analysis import unit_classes as classes
from reason8.context.army import RECENT_HURT
from reason8.context.army_loader import (
    CLASS_INDEX,
    IS_ARMY_CLASS,
    ORDER_COMMANDS,
    OTHER_ORDER,
    RADAR_ERROR,
    RADAR_ERROR_FRAMES,
    REMEMBER_MOBILE,
    ArmyDataset,
)
from reason8.context.entities import NEVER, RADAR_BLIP

SQL_DIRECTORY = Path(__file__).parent / "sql" / "army_views"
#: The groups of a view, each a table ``view_<group>`` of the connection.
GROUPS = ("army", "allies", "enemies", "hurt", "remembered")
#: The timelines of the policy table the queries read.
TIMELINES = ("units", "places", "positions", "health", "coverage", "sight")


def connect(
    threads: int = 1, memory_limit: str = "4GB", temp_directory: Path | None = None
) -> duckdb.DuckDBPyConnection:
    """A database in memory with its threads and memory set, not left to the machine's."""
    connection = duckdb.connect()
    connection.execute(f"set threads = {int(threads)}")
    connection.execute(f"set memory_limit = '{memory_limit}'")
    if temp_directory is not None:
        connection.execute(f"set temp_directory = '{temp_directory}'")
    return connection


def _table_of(
    connection: duckdb.DuckDBPyConnection, name: str, frame: pl.DataFrame, append: bool = False
) -> None:
    """A table of `connection` with the rows of a data frame, or with `append` its rows
    added to the table there is."""
    connection.register("loaded_frame", frame.to_arrow())
    if append:
        connection.execute(f"insert into {name} by name select * from loaded_frame")
    else:
        connection.execute(f"create or replace temp table {name} as select * from loaded_frame")
    connection.unregister("loaded_frame")


def set_numbering(
    connection: duckdb.DuckDBPyConnection, vocabulary: Sequence[str], type_class: np.ndarray
) -> None:
    """The numbers the views are written in, as tables and variables of `connection`: the
    unit types by index (`vocabulary`) with the class of each (`type_class`, indices in
    `CLASS_INDEX`), the classes, the orders, and the settings of the views."""
    radar_type = vocabulary.index(RADAR_BLIP) if RADAR_BLIP in vocabulary else len(vocabulary)
    # the radar blip's type has no class: a view shows it for a unit whose type is unknown
    class_index = [
        -1 if index == radar_type else int(type_class[index]) for index in range(len(vocabulary))
    ]
    unit_types = pl.DataFrame(
        {
            "type": list(range(len(vocabulary))),
            "unit_def": list(vocabulary),
            "class_index": class_index,
            "is_army": [bool(IS_ARMY_CLASS[index]) for index in class_index],
        },
        schema={
            "type": pl.Int32,
            "unit_def": pl.String,
            "class_index": pl.Int32,
            "is_army": pl.Boolean,
        },
    )
    class_numbers = pl.DataFrame(
        {"class": list(CLASS_INDEX), "class_index": list(CLASS_INDEX.values())},
        schema={"class": pl.String, "class_index": pl.Int32},
    )
    order_commands = pl.DataFrame(
        {"command": list(ORDER_COMMANDS), "order_index": list(range(len(ORDER_COMMANDS)))},
        schema={"command": pl.String, "order_index": pl.Int32},
    )
    _table_of(connection, "unit_types", unit_types)
    _table_of(connection, "class_numbers", class_numbers)
    _table_of(connection, "order_commands", order_commands)
    variables = {
        "never_frame": int(NEVER),
        "radar_type": radar_type,
        "other_order": OTHER_ORDER,
        "other_class": CLASS_INDEX[classes.OTHER],
        "recent_hurt_frames": RECENT_HURT,
        "remember_mobile_frames": REMEMBER_MOBILE,
        "radar_error_frames": RADAR_ERROR_FRAMES,
    }
    for name, value in variables.items():
        connection.execute(f"set variable {name} = {int(value)}::integer")
    connection.execute(f"set variable radar_error = {float(RADAR_ERROR)}::double")


def load_frames(
    connection: duckdb.DuckDBPyConnection,
    timelines: Mapping[str, pl.DataFrame],
    teams: Mapping[int, int],
    steps: pl.DataFrame,
    hurt: pl.DataFrame,
    moments: Sequence[tuple[int, int]],
    vocabulary: Sequence[str],
    type_class: np.ndarray,
    match_id: int = 1,
    append: bool = False,
) -> None:
    """One game's rows from data frames, as `ArmyGame` takes them: its `timelines` (of
    `match_id`), the ally team of each team, the army `steps` in the table's order and the
    `hurt` events; and the `moments` to view, each a frame and a team. With `append` the
    game is added to those loaded before."""
    set_numbering(connection, vocabulary, type_class)
    game = pl.lit(match_id, pl.Int64).alias("match_id")
    frames = {name: timelines[name].with_columns(game) for name in TIMELINES}
    frames["steps"] = steps.with_row_index("step_order").with_columns(game)
    frames["hurt"] = hurt.with_columns(game)
    frames["teams"] = pl.DataFrame(
        {"team": list(teams), "ally_team": list(teams.values())},
        schema={"team": pl.Int32, "ally_team": pl.Int32},
    ).with_columns(game)
    frames["game_moments"] = pl.DataFrame(
        {"state_frame": [frame for frame, _ in moments], "team": [team for _, team in moments]},
        schema={"state_frame": pl.Int32, "team": pl.Int32},
    ).with_columns(game)
    for name, frame in frames.items():
        _table_of(connection, name, frame, append)


def load_games(
    connection: duckdb.DuckDBPyConnection,
    army_directory: Path,
    split: str,
    match_ids: Sequence[int],
) -> None:
    """The rows of the games `match_ids` of a split, read by DuckDB from the Parquet files
    of the army table `army_directory` and of the policy table it names, with every moment
    of those games to view."""
    dataset = ArmyDataset(army_directory, split, match_ids=[])
    set_numbering(connection, dataset.vocabulary, dataset.type_class)
    policy = dataset.policy_directory
    games = ", ".join(str(int(match_id)) for match_id in match_ids)

    def rows_of(path: Path, columns: str = "*", options: str = "") -> str:
        return f"select {columns} from read_parquet('{path}'{options}) where match_id in ({games})"

    queries = {
        name: rows_of(policy / "timelines" / name / f"{split}.parquet") for name in TIMELINES
    }
    queries["steps"] = rows_of(
        army_directory / "steps" / f"{split}.parquet",
        "match_id, unit_ids, frame, command, point_x, point_z, group_id, "
        "file_row_number as step_order",
        ", file_row_number = true",
    )
    queries["hurt"] = rows_of(army_directory / "hurt" / f"{split}.parquet")
    queries["teams"] = rows_of(policy / "teams.parquet", "match_id, team, ally_team")
    queries["game_moments"] = rows_of(
        army_directory / "moments" / f"{split}.parquet",
        "match_id, state_frame, player_slot as team",
    )
    for name, query in queries.items():
        connection.execute(f"create or replace temp table {name} as {query}")


def queries() -> list[tuple[str, str]]:
    """The files of the queries in the order they run, with their text."""
    return [(path.name, path.read_text()) for path in sorted(SQL_DIRECTORY.glob("*.sql"))]


def moment_views(connection: duckdb.DuckDBPyConnection) -> dict[str, pyarrow.Table]:
    """The views of every moment loaded into `connection` (`load_games`, `load_frames`): a
    table per group of `ArmyView`, one row per moment (``match_id``, ``frame``, ``team``) and
    entity."""
    for _, text in queries():
        connection.execute(text)
    return {
        group: connection.sql(f"select * from view_{group}").to_arrow_table() for group in GROUPS
    }
