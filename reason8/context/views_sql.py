"""What the DuckDB queries over whole games share (`reason8.context.army_views_sql`,
`reason8.context.team_views_sql`): a database with its limits set, tables from data
frames, the queries of ``sql/shared`` every view of a team is made of, and reading one
game's rows a moment at a time.

``sql/shared`` has, in the order they run:

``lives.sql``
    the lives of the games' units, the moments to view and the stretches of sight, from
    the tables ``units`` (with ``unit_order``), ``teams``,
    ``game_moments``, ``sight`` and ``unit_types``.
``enemy_sightings.sql``
    the stretches an ally team has each enemy in sight or on radar, and the enemies in
    every moment's view (``enemies_in_view``).
``moving_states.sql``
    the observations of moving units (``moving_states``), from ``places`` and
    ``positions``.
``unit_states.sql``
    where each unit of ``units_in_view`` is at its moment and how healthy, from
    ``moving_states`` and ``health``. A view's own query makes ``units_in_view``
    before it: the units it shows at each moment.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import polars as pl

#: The queries every view of a team is made of.
SHARED_SQL = Path(__file__).parent / "sql" / "shared"


def connect(
    threads: int = 1, memory_limit: str = "4GB", temp_directory: Path | None = None
) -> duckdb.DuckDBPyConnection:
    """A database in memory with its threads and memory set, not left to the machine's."""
    connection = duckdb.connect()
    connection.execute(f"set threads = {int(threads)}")
    connection.execute(f"set memory_limit = '{memory_limit}'")
    connection.execute("set enable_progress_bar = false")
    if temp_directory is not None:
        connection.execute(f"set temp_directory = '{temp_directory}'")
    return connection


@contextmanager
def temporary_database(
    *, threads: int = 1, memory_limit: str = "4GB"
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Bound a standalone query run and remove its spill directory after close."""
    with (
        TemporaryDirectory() as temporary,
        connect(threads, memory_limit, Path(temporary)) as connection,
    ):
        yield connection


def table_of(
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


class MomentRows:
    """The rows of one game in a table that has some for every moment (``match_id``,
    ``team``, ``frame``), read once and given a moment at a time: the `fields` of the
    moment's rows as NumPy arrays, in the order of `order` (columns of the table)."""

    def __init__(
        self,
        connection: duckdb.DuckDBPyConnection,
        table: str,
        fields: Sequence[str],
        order: str,
        match_id: int,
    ) -> None:
        columns = ", ".join(f'"{name}"' for name in ("team", "frame", *fields))
        rows = connection.execute(
            f"select {columns} from {table} where match_id = ? order by team, frame, {order}",
            [match_id],
        ).fetchnumpy()
        self.fields = {name: rows[name] for name in fields}
        # where each moment's rows begin and end: they are sorted by moment
        moment = (rows["team"].astype(np.int64) << 32) | rows["frame"].astype(np.int64)
        keys, first, counts = np.unique(moment, return_index=True, return_counts=True)
        self.ranges = {
            (int(key) >> 32, int(key) & 0xFFFFFFFF): (int(begin), int(begin + count))
            for key, begin, count in zip(keys, first, counts, strict=True)
        }

    def at(self, frame: int, team: int) -> dict[str, np.ndarray]:
        """The rows of the moment of `team` at `frame`; none for a moment without any."""
        begin, end = self.ranges.get((team, frame), (0, 0))
        return {name: values[begin:end] for name, values in self.fields.items()}
