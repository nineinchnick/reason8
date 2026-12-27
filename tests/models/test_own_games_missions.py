"""Tests for reading missions from the bot's event lines
(`reason8.army.own_games.missions`)."""

import gzip
import json

import polars as pl
import pytest

from reason8.army.own_games import missions
from reason8.army.own_games.missions import SIDE, Layout
from reason8.bot import events


def cell(column: int, row: int) -> int:
    return row * SIDE + column


def decision(frame: int, orders: list[tuple[int, int]], **fields) -> dict:
    return {"kind": "general_decision", "frame": frame, "team": 3, "orders": orders, **fields}


#: Team 3 starts in the high half of x: its grid's columns are flipped.
STARTS = {3: (9000.0, 500.0)}


def test_the_approximate_target_is_the_cell_most_units_are_sent_to_until_it_moves_away():
    lines = [
        decision(100, [(1, cell(2, 2)), (2, cell(2, 2)), (3, cell(5, 5))]),
        # within a cell of the target: the same mission, and the units count as sent there
        decision(200, [(4, cell(3, 3)), (5, cell(3, 3))]),
        decision(250, []),
        # two cells away: a new mission
        decision(300, [(6, cell(4, 4))]),
    ]
    found = missions.approximate_missions(
        lines, map_x=10240, map_z=10240, starts=STARTS, last_frame=900
    )
    rows = found.missions.select("mission", "start_frame", "end_frame", "target_cell").rows()
    assert rows == [(0, 100, 300, cell(2, 2)), (1, 300, 900, cell(4, 4))]
    sent = found.units.filter(pl.col("mission") == 0)["unit_id"].to_list()
    assert sent == [1, 2, 4, 5]
    assert found.source == "approximate"
    assert set(found.missions["status"]) == {"approximate"}


def test_cells_are_placed_on_the_map_flipped_for_a_start_in_the_high_half():
    # a start at high x flips the columns: grid column 0 is the map's last column
    layout = Layout.of(10240, 10240, start_x=9000, start_z=500)
    assert layout.centre(cell(0, 0)) == (9.5 * 1024, 0.5 * 1024)
    assert layout.centre(cell(9, 1)) == (0.5 * 1024, 1.5 * 1024)


def test_the_most_sent_cell_breaks_ties_by_the_lowest_cell():
    assert missions.most_sent_cell([(1, 7), (2, 5)]) == 5
    assert missions.most_sent_cell([]) is None


@pytest.mark.parametrize(
    "line",
    [
        decision(100, [(1, cell(2, 2))], target_change=True),
        decision(100, [(1, cell(2, 2))], drawn=1),
        {"kind": "general_mission", "frame": 400, "team": 3, "mission": 0},
    ],
)
def test_the_approximate_reader_refuses_a_game_of_the_rebuilt_general(line):
    with pytest.raises(ValueError, match="not a game of the present general"):
        missions.approximate_missions(
            [line], map_x=10240, map_z=10240, starts=STARTS, last_frame=900
        )


def test_the_lines_of_an_archived_game_are_read_from_its_gzipped_file(tmp_path):
    directory = tmp_path / "run" / events.DIRECTORY
    directory.mkdir(parents=True)
    line = decision(100, [])
    text = json.dumps(line, separators=(",", ":")) + "\n"
    with gzip.open(directory / "2026-12-01_12-00-00_42_Reason8.jsonl.gz", "wt") as file:
        file.write(text)
    assert missions.game_lines(tmp_path) == [line]
