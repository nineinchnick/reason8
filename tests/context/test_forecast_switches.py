"""Only the player's earlier gestures can reveal a change of group."""

import polars as pl
from polars import col

from reason8.context import views_sql
from tools.forecast_switches import recent


def test_history_stops_before_the_frame_and_preserves_held_updates():
    packets = pl.DataFrame(
        {
            "player_slot": [1, 1, 1, 1, 2, 1, 1],
            "gesture_seq": [5, 6, 6, 7, 8, 9, 10],
            "frame": [5, 7, 7, 7, 8, 9, 10],
            "command": ["MOVE"] * 3 + ["STOP"] + ["MOVE"] * 3,
            "origin": ["formation"] * 7,
            "unit_ids": [[1, 2], [1], [2], [3], [4], [3], [5]],
            "shift": [False] * 7,
            "params": [[1, 0, 0], [3, 0, 0], [5, 0, 0], [], [6, 0, 0], [8, 0, 0], [9, 0, 0]],
        }
    )
    steps = pl.DataFrame({"player_slot": [1, 1, 1], "step_index": [1, 2, 3], "frame": [5, 9, 9]})
    with views_sql.temporary_database(threads=1) as connection:
        history = recent(connection, steps, packets)
        assert history.equals(recent(connection, steps, packets.filter(col("frame") < 9)))
    assert history["elapsed_0"].to_list() == [None, 2, 2]
    assert history["movement_0"].to_list() == [None, 0, 0]
    assert history["size_1"].to_list() == [None, 2, 2]
    assert history["shared_0"].to_list() == [None, 0, 0]
    assert history["same_1"].to_list() == [None, 1, 1]
    assert history["point_distance_1"].to_list() == [None, 3, 3]
    assert history["elapsed_3"].null_count() == 3
