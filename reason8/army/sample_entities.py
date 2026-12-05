"""The entities of the army samples of whole games, picked and encoded by DuckDB SQL.

A sample holds, of what the team knew at its moment (`reason8.context.army_views_sql`),
the entities nearest to any of the moment's open threats, placed from the most recent one
and written as small whole numbers (`reason8.army.samples.FIELDS`). The queries of
``sql/sample_entities`` make them for every moment loaded, one table ``sample_<group>``
per group with a row per moment and entity kept, the nearest first (``position``), and
``gestures_of_scouts``, the gestures whose units are all scouts:

    army_views_sql.load_games(connection, dataset, match_ids)
    army_views_sql.run_queries(connection)
    sample_entities.set_settings(connection, limits, ...)
    sample_entities.load_moments(connection, dataset, match_ids)
    sample_entities.run_queries(connection)
    entities = sample_entities.GameEntities(connection, match_id, fields)
    found = entities.at(frame, team)        # {"army": {"unit_id": ..., "type": ...}, ...}

`reason8.army.samples.entity_fields` makes the same for one moment from an `ArmyView`.
Of entities as near as each other both keep, and list first, the one that comes first in
the view.

The queries read ``sample_moments`` (``match_id``, ``team``, ``moment_index``, ``frame``),
``moment_threats`` (the open threats of each: ``threat_number``, ``x``, ``z``) and
``moment_answers`` (the gestures of each: ``position``, ``unit_ids``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from reason8.context import army_views_sql
from reason8.context.army_loader import ArmyDataset

SQL_DIRECTORY = Path(__file__).parent / "sql" / "sample_entities"
#: The groups of entities the queries make, each a table ``sample_<group>``.
GROUPS = ("army", "enemies", "hurt", "remembered", "allies")
TABLES = ("sample_moments", "moment_threats", "moment_answers")


def set_settings(
    connection: duckdb.DuckDBPyConnection,
    limits: Mapping[str, int],
    max_kept_groups: int,
    scout_class: int,
    frames_per_second: int,
    remembered_age_frames: int,
) -> None:
    """What the queries are told: how many entities of each group (and threats) a sample
    keeps, how many kept groups it numbers, the class of scouts, and the units of ages."""
    variables = {f"max_{group}": limit for group, limit in limits.items()} | {
        "max_kept_groups": max_kept_groups,
        "scout_class": scout_class,
        "frames_per_second": frames_per_second,
        "remembered_age_frames": remembered_age_frames,
    }
    for name, value in variables.items():
        connection.execute(f"set variable {name} = {int(value)}::integer")


def load_moments(
    connection: duckdb.DuckDBPyConnection, dataset: ArmyDataset, match_ids: Sequence[int]
) -> None:
    """The moments of the games `match_ids` with their open threats and gestures, read by
    DuckDB from the army table of `dataset`."""
    games = ", ".join(str(int(match_id)) for match_id in match_ids)

    def rows_of(table: str, columns: str) -> str:
        path = dataset.directory / table / f"{dataset.split}.parquet"
        return (
            f"select match_id, player_slot as team, moment_index, {columns} "
            f"from read_parquet('{path}') where match_id in ({games})"
        )

    queries = {
        "sample_moments": rows_of("moments", "state_frame as frame"),
        "moment_threats": rows_of("moment_threats", "threat_number, x, z"),
        "moment_answers": rows_of("moment_answers", "position, unit_ids"),
    }
    for name, query in queries.items():
        connection.execute(f"create or replace temp table {name} as {query}")


def load_frames(
    connection: duckdb.DuckDBPyConnection,
    moments: pl.DataFrame,
    threats: pl.DataFrame,
    answers: pl.DataFrame,
) -> None:
    """The same from data frames with the columns of `load_moments`' tables."""
    for name, frame in zip(TABLES, (moments, threats, answers), strict=True):
        connection.register("loaded_frame", frame.to_arrow())
        connection.execute(f"create or replace temp table {name} as select * from loaded_frame")
        connection.unregister("loaded_frame")


def queries() -> list[tuple[str, str]]:
    """The files of the queries in the order they run, with their text."""
    return [(path.name, path.read_text()) for path in sorted(SQL_DIRECTORY.glob("*.sql"))]


def run_queries(connection: duckdb.DuckDBPyConnection) -> None:
    """Make ``sample_<group>`` and ``gestures_of_scouts`` for the moments loaded, from the
    views `army_views_sql.run_queries` made of them."""
    for _, text in queries():
        connection.execute(text)


class GameEntities:
    """One game's sample entities, read once and given a moment at a time."""

    def __init__(
        self,
        connection: duckdb.DuckDBPyConnection,
        match_id: int,
        fields: Mapping[str, Sequence[str]],
    ) -> None:
        """`fields` names the columns of each group to read."""
        self.groups = {
            group: army_views_sql.MomentRows(
                connection, f"sample_{group}", fields[group], "position", match_id
            )
            for group in GROUPS
        }
        rows = connection.execute(
            "select team, moment_index, position from gestures_of_scouts where match_id = ?",
            [match_id],
        ).fetchall()
        #: The gestures of scouts alone, each a team, a moment's index and a position.
        self.scouts = {(int(team), int(index), int(position)) for team, index, position in rows}

    def at(self, frame: int, team: int) -> dict[str, dict[str, np.ndarray]]:
        """The entities of the sample of `team`'s moment at `frame`, by group and field."""
        return {group: rows.at(frame, team) for group, rows in self.groups.items()}
