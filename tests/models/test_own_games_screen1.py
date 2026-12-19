"""Tests for Screen 1's report on the candidates (`tools/own_games_screen1.py`)."""

import sys
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

from reason8.army.own_games.missions import CANDIDATE

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))
import own_games_screen1 as screen1  # noqa: E402


def mission(drawn, killed, lost, *, scored=True):
    trade = None if not scored else (killed - lost) / (killed + lost)
    return {
        "scored": scored,
        "drawn": drawn,
        "candidates": [
            {"cell": cell, "x": 0.0, "z": 0.0, "p": p} for cell, p in enumerate((0.5, 0.3, 0.2))
        ],
        "killed_metal": float(killed),
        "lost_metal": float(lost),
        "trade": trade,
    }


def missions(rows) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "scored": pl.Boolean,
            "drawn": pl.Int32,
            "candidates": pl.List(CANDIDATE),
            "killed_metal": pl.Float64,
            "lost_metal": pl.Float64,
            "trade": pl.Float64,
        },
    )


#: The model's first choice wins free kills of scouts, its second big battles two to one
#: and one with no deaths, which the scoring marks 0, its third loses.
SMALL_SAFE_FIGHTS = [
    mission(0, 20, 0),
    mission(0, 10, 0),
    mission(0, 30, 0),
    mission(1, 2000, 1000),
    mission(1, 4000, 2000),
    {**mission(1, 0, 0, scored=False), "scored": True, "trade": 0.0},
    mission(2, 100, 300),
    mission(2, 0, 5000, scored=False),
]


def test_each_candidate_has_its_mean_trade_and_net_scored_metal():
    found = screen1.by_candidate(missions(SMALL_SAFE_FIGHTS))
    expected = pl.DataFrame(
        {
            "candidate": [1, 2, 3],
            "missions": [3, 3, 1],
            "mean_trade": [1.0, 2 / 9, -0.5],
            "net_metal_per_mission": [20.0, 1000.0, -200.0],
            "net_metal": [60.0, 3000.0, -200.0],
        },
        schema_overrides={"candidate": pl.Int32, "missions": pl.UInt32},
    )
    assert_frame_equal(found, expected)


def test_the_report_says_when_trade_and_net_metal_rank_the_candidates_differently():
    lines = screen1.candidate_lines(missions(SMALL_SAFE_FIGHTS))
    assert lines[-2] == (
        "- by mean trade, best first: 1, 2, 3; by net scored metal per mission: 2, 1, 3. "
        "The two rank the candidates differently"
    )
    assert "|         2 |        3 |     +0.222 |                +1,000 |    +3,000 |" in lines


def test_the_report_says_when_they_rank_the_candidates_the_same():
    alike = [mission(0, 3000, 0), mission(1, 30, 10), mission(2, 100, 300)]
    lines = screen1.candidate_lines(missions(alike))
    assert lines[-2].endswith("1, 2, 3. The two rank the candidates the same")


def test_the_report_says_so_when_no_mission_scored():
    lines = screen1.candidate_lines(missions([mission(0, 0, 5000, scored=False)]))
    assert lines[2] == "No mission scored."


def test_the_report_counts_the_teams_that_drew_nothing_per_game():
    found = pl.DataFrame({"team": [3, 3, 5]})
    lines = screen1.undrawn_lines({"202-a": ([3, 4], found[:1]), "201-b": ([3, 4, 5], found)})
    assert lines[4:6] == ["| 201-b | 3 | 1 | 4 |", "| 202-a | 2 | 1 | 4 |"]
    assert screen1.undrawn_lines({"201-a": ([3], found)})[4] == "| 201-a | 1 | 0 | - |"
