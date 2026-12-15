import duckdb
import polars as pl
import pytest

from reason8.army.general_data import MOMENT_KINDS, SECOND, SETTINGS, SQL
from tools.full_game_general import LAST_FRAME
from tools.score_full_game_general import summary


@pytest.mark.parametrize(("end_minute", "last_minute"), [(26, 24), (47, 45), (60, 45)])
def test_full_game_moments_leave_room_for_every_target(end_minute, last_minute):
    with duckdb.connect() as connection:
        for name, value in {
            **SETTINGS,
            "last_frame": LAST_FRAME,
            "moment_kinds": list(MOMENT_KINDS),
            "game": 1,
            "game_end_frame": end_minute * 60 * SECOND,
        }.items():
            connection.execute(f"set variable {name} = ?", [value])
        connection.execute("""
            create table teams as select 1 as team;
            create table events (team integer, frame integer, kind varchar);
            create table general_lives as select 1 as team, true as is_army, 10 as metal,
                0 as finished_frame, getvariable('game_end_frame') as until_frame;
        """)
        connection.execute((SQL / "05_moments.sql").read_text())
        last = connection.execute("select max(state_frame) from game_moments").fetchone()[0]
        assert last == last_minute * 60 * SECOND


def test_gain_compares_mean_distances_across_the_same_moments():
    scores = pl.DataFrame(
        {
            "match_id": [1, 2, 2],
            "map": ["A", "B", "B"],
            "late": [False, False, True],
            "stay": [100, 300, 500],
            "baseline": [80, 200, 300],
            "candidate": [100, 200, 400],
        }
    )
    overall = summary(scores).filter(pl.col("map") == "All")
    assert overall["moments"].to_list() == [2, 1]
    assert overall["candidate_gain"].to_list() == pytest.approx([25, 20])
    assert overall["baseline_gain"].to_list() == pytest.approx([30, 40])
