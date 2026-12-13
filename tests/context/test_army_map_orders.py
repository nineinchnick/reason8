"""Only orders from strictly earlier frames may inform a MOVE forecast."""

import polars as pl
from polars import col

from reason8.context import views_sql
from tools.army_map_orders import points


def test_same_frame_targets_never_supply_group_or_unit_history():
    packets = pl.DataFrame(
        dict(
            match_id=[1] * 7,
            player_slot=[0] * 7,
            step_index=[0, 0, 1, 2, 2, 3, 4],
            frame=[2, 4, 6, 9, 9, 10, 10],
            gesture_seq=[0, 1, 2, 3, 3, 4, 5],
            seq=list(range(7)),
            selection_size=[1] * 7,
            via=["COMMAND"] * 7,
            inserted=[False] * 7,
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
    candidates = pl.DataFrame(
        dict(
            player_slot=[0] * 5,
            step_index=list(range(5)),
            unit_id=[2] * 5,
            frame=[2, 6, 9, 10, 10],
            x=[50] * 5,
            z=[0] * 5,
        )
    )
    with views_sql.temporary_database(threads=1) as db:
        db.execute("set variable second=30")
        db.execute("create table units as select 2 unit_id,0 team,0 from_frame,20 until_frame")
        db.execute("create table positions(unit_id int,frame int,x int,z int)")
        data = points(db, candidates, packets)
        assert data["step_index"].to_list() == [0, 1, 3, 4]
        assert data["history_x"].to_list() == [50, 30, 20, 20]
        assert data["target_x"].to_list() == [40, 20, 15, 99]
        changed = packets.with_columns(
            pl.when(col("frame") == 10)
            .then(pl.lit([101, 0, 0]))
            .otherwise(col("params"))
            .alias("params")
        )
        assert data.drop("target_x").equals(points(db, candidates, changed).drop("target_x"))
        db.execute("update units set from_frame=6")
        recent = points(db, candidates, packets.filter(col("frame") > 6))
        assert recent["prior_x"].to_list() == [None, None]
        assert recent["anchor_x"].to_list() == [50, 50]
