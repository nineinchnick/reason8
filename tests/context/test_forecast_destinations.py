"""The movement forecast knows the group, not where the player sends it."""

import polars as pl
from polars import col

from reason8.context import views_sql
from tools.forecast_destinations import points


def test_destinations_keep_prior_updates_and_skip_ambiguous_gestures():
    candidates = pl.DataFrame(
        dict(
            player_slot=[0] * 4,
            step_index=[0, 1, 2, 3],
            unit_id=[2] * 4,
            frame=[2, 6, 9, 10],
            x=[50] * 4,
            z=[0] * 4,
        )
    )
    packets = pl.DataFrame(
        dict(
            player_slot=[0] * 7,
            step_index=[0, 0, 1, 2, 2, 3, 4],
            frame=[2, 4, 6, 9, 9, 10, 10],
            gesture_seq=[0, 1, 2, 3, 3, 4, 5],
            command=["MOVE"] * 7,
            unit_ids=[[2]] * 7,
            params=[
                [40, 0, 0],
                [30, 0, 0],
                [20, 0, 0, 0, 0, 0],
                [10, 0, 0],
                [0, 0, 0],
                [15, 0, 0],
                [99, 0, 0],
            ],
        )
    )
    with views_sql.temporary_database(threads=1) as db:
        db.execute("set variable end_frame=20; set variable second=30")
        db.execute("create table units as select 2 unit_id,0 team,0 from_frame,20 until_frame")
        db.execute("create table positions(unit_id int,frame int,x int,z int)")
        data = points(db, candidates, packets)
        assert data["step_index"].to_list() == [0, 3]
        assert data["start_x"].to_list() == [50, 30]
        assert data["target_x"].to_list() == [40, 15]
        changed = packets.with_columns(
            pl.when(col("frame") == 10)
            .then(pl.lit([101, 0, 0]))
            .otherwise(col("params"))
            .alias("params")
        )
        assert data.drop("target_x").equals(points(db, candidates, changed).drop("target_x"))
        db.execute("update units set from_frame=4")
        reused = points(db, candidates, packets)
        assert reused["last_x"].to_list() == [None]
        assert reused["start_x"].to_list() == [50]
