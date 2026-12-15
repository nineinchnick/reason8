"""The predictor sees the order time and the player's earlier observations."""

import polars as pl
from polars import col
from polars.testing import assert_frame_equal

from reason8.context import views_sql
from tools.army_selection import HISTORY, STATE, examples
from tools.forecast_army import predict, score


def packets(*orders):
    return pl.DataFrame(
        [
            dict(
                seq=index,
                player_slot=1,
                frame=frame,
                unit_ids=recipients,
                gesture_seq=gesture,
                step_index=step,
                command="MOVE",
                origin="formation",
                shift=False,
                params=[float(point), 0.0, 0.0],
            )
            for index, (frame, gesture, step, recipients, point) in enumerate(orders)
        ]
    )


def build(moves, *, finish=20, finished_only=False):
    # Unit 1 leaves on frame 11 and returns on 16. Unit 2 has yet to finish.
    lives = pl.DataFrame(
        dict(
            unit_id=[1, 1, 1, 2],
            unit_def=["bot"] * 4,
            team=[1, 2, 1, 1],
            from_frame=[0, 11, 16, 5],
            until_frame=[11, 16, None, None],
            finished_frame=[1, 1, 1, finish],
            x=[0, 5, 50, 30],
            z=[0] * 4,
            moves=[True] * 4,
        )
    )
    positions = pl.DataFrame(
        dict(
            unit_id=[1, 1, 1, 2, 2],
            frame=[9, 15, 20, 19, 20],
            x=[10, 20, 100, 35, 100],
            z=[0] * 5,
            health_pct=[100] * 5,
        )
    )
    types = pl.DataFrame(
        {"unit_def": ["bot"], "class": ["raider"], "metal": [50], "range": [100], "speed": [20]}
    )
    with views_sql.temporary_database(threads=4) as connection:
        views_sql.table_of(connection, "units", lives)
        views_sql.table_of(connection, "types", types)
        views_sql.table_of(connection, "positions", positions)
        return examples(connection, moves, finished_only=finished_only)


def test_same_frame_orders_and_future_finish_do_not_reveal_a_selection():
    prior = (10, 0, 0, [1], 10)
    steps, rows = build(
        packets(prior, (20, 1, 1, [2], 80), (20, 2, 2, [1], 70), (21, 3, 3, [1], 60))
    )
    _, different = build(packets(prior, (20, 1, 1, [1, 2], 5)), finish=None)
    assert steps["previous"].to_list() == [None, [1], [1], [1]]
    assert steps["disjoint"].to_list() == [False, True, False, False]
    at_move = rows.filter(col("step_index") == 1)
    assert_frame_equal(
        at_move.select(HISTORY + STATE),
        different.filter(col("step_index") == 1).select(HISTORY + STATE),
        check_exact=True,
    )
    assert at_move["x"].to_list() == [50, 35]
    assert at_move["finished_age"].to_list() == [19, 0]
    assert at_move["age"].to_list() == [None, None]
    assert rows.filter(col("step_index") == 3)["repeat"].to_list() == [1, 0]


def test_formation_then_held_update_and_ownership_boundary():
    steps, rows = build(
        packets(
            (10, 0, 0, [1], 1),
            (10, 0, 0, [2], 30),
            (10, 0, 0, [1], 10),
            (11, 3, 1, [1, 2], 15),
            (12, 4, 1, [2], 20),
            (13, 5, 2, [2], 50),
        )
    )
    assert steps["truth"].to_list() == [[1, 2], [1, 2], [2]]
    assert steps["previous"].to_list() == [None, [1, 2], [2]]
    assert rows.filter(col("step_index") == 1)["offset_x"].to_list() == [0, 0]
    assert rows.filter(col("step_index") == 2).select("unit_id", "age", "orders").rows() == [
        (2, 1, 3)
    ]


def test_empty_roster_and_unavailable_targets_remain_in_denominator():
    steps, rows = build(packets((10, 0, 0, [1, 2], 10), (13, 1, 1, [2], 20)), finished_only=True)
    assert rows["unit_id"].to_list() == [1]
    predictions = rows.with_columns(
        match_id=1, switch=False, history=0.1, state=0.2, replacement=0.8, combined=0.2
    )
    result = score(steps.with_columns(match_id=1), predictions)
    assert result["combined"].to_list() == [[1], []]
    assert result["combined_overlap"].to_list() == [0.5, 0.0]
    assert not result["combined_exact"].any()


def test_forecast_does_not_route_on_the_known_validation_switch():
    moves = packets(*[(20 + i, i, i, [1 + (i // 3) % 2], 10 * i) for i in range(60)])
    steps, rows = build(moves)
    train = steps.with_columns(match_id=1), rows.with_columns(match_id=1)
    held_out = steps.with_columns(match_id=2), rows.with_columns(match_id=2)
    result = predict(train, held_out)
    # Flip every validation answer while leaving the observations untouched.
    flipped = (
        held_out[0].with_columns(~col("disjoint")),
        held_out[1].with_columns(~col("selected")),
    )
    assert result.height == 120
    assert_frame_equal(result, predict(train, flipped), check_exact=True)


def test_last_move_in_previous_frame_breaks_ties_for_group_and_unit():
    steps, rows = build(packets((21, 0, 0, [1, 2], 30), (21, 1, 1, [2], 80), (22, 2, 2, [1], 20)))
    assert steps["previous"].to_list() == [None, None, [2]]
    assert rows.filter(col("step_index") == 2).select("repeat", "orders", "offset_x").rows() == [
        (0, 1, 70),
        (1, 2, 20),
    ]


def test_each_model_picks_independently_and_ties_use_lowest_id():
    steps, rows = build(packets((20, 0, 0, [2], 30), (21, 1, 1, [1], 70)))
    predictions = rows.with_columns(
        match_id=1,
        switch=True,
        history=0.1,
        state=0.5,
        replacement=col("unit_id") / 2 - 0.1,
        combined=col("unit_id") / 2 - 0.1,
    )
    result = score(steps.with_columns(match_id=1), predictions.reverse())
    assert result["history"].to_list() == [[1], [1]]
    assert result["state"].to_list() == [[1, 2], [1, 2]]
    assert result["state_overlap"].to_list() == [0.5, 0.5]
    assert result["combined_exact"].to_list() == [True, False]
    assert result["repeat"].to_list() == [[], [2]]
    assert result["unfinished"].to_list() == [True, False]
