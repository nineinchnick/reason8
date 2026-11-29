"""Tests for the army table: steps from gestures, batches and groups, decision points and
their answers (`reason8.context.army`)."""

import numpy as np
import polars as pl

from reason8.context import army

SECOND = army.SECOND


def gestures(rows: list[dict]) -> pl.DataFrame:
    """Gestures of `resolve_targets` with the columns the steps read."""
    defaults = {
        "team": 1,
        "seq": 0,
        "frame": 0,
        "command": "MOVE",
        "origin": army.CLICKED,
        "shift": False,
        "lead_unit": 10,
        "n_army": 1,
        "packets": 1,
        "point_x": 0.0,
        "point_z": 0.0,
        "unit_ids": [10],
    }
    found = [{**defaults, "seq": index, **row} for index, row in enumerate(rows)]
    frame = pl.DataFrame(found or [defaults], schema_overrides={"unit_ids": pl.List(pl.Int32)})
    return frame.head(len(found))


def test_a_held_button_is_one_step():
    found = army.army_steps(
        gestures(
            [
                {"frame": 0, "point_x": 100.0},
                {"frame": 4, "point_x": 150.0},  # the button held
                {"frame": 8, "point_x": 200.0},
                {"frame": 20, "point_x": 300.0},  # a new click
                {"frame": 21, "lead_unit": 11, "unit_ids": [11]},  # other units
                {"frame": 22, "command": "FIGHT"},  # another command
                {"frame": 23, "n_army": 0, "unit_ids": []},  # not to the army
            ]
        )
    )
    assert found["step_index"].to_list() == [0, 1, 2, 3]
    assert found["repeats"].to_list() == [2, 0, 0, 0]
    assert found["last_point_x"].to_list()[0] == 200.0
    assert found["point_x"].to_list()[0] == 100.0


def test_batches_queues_and_groups():
    steps = army.army_steps(
        gestures(
            [
                {"frame": 0, "unit_ids": [1, 2, 3], "lead_unit": 1},
                {"frame": 0, "command": "FIGHT", "unit_ids": [1, 2, 3], "lead_unit": 1},
                {"frame": 30, "shift": True, "unit_ids": [1, 2, 3], "lead_unit": 1},
                {"frame": 60, "unit_ids": [1, 2, 4], "lead_unit": 1},
                {"frame": 90, "unit_ids": [7], "lead_unit": 7},
                {"frame": 60 + 2 * army.GROUP_WINDOW, "unit_ids": [1, 2, 4], "lead_unit": 1},
            ]
        )
    )
    found = army.with_groups(army.with_batches(steps))
    assert found["batch_index"].to_list() == [0, 0, 1, 2, 3, 4]
    assert found["batch_size"].to_list() == [2, 2, 1, 1, 1, 1]
    assert found["queue_index"].to_list() == [0, 0, 0, 1, 2, 3]
    # [1, 2, 4] shares half of [1, 2, 3]; [7] is a group of its own; long after, a new one
    assert found["group_id"].to_list() == [0, 0, 0, 0, 1, 2]
    assert found["group_overlap"].to_list()[3] == 0.5


def test_decision_frames_while_open():
    frames = army.decision_frames(0, 10 * SECOND, 20 * 60 * SECOND)
    assert frames[0] == 0
    assert frames[-1] == 40 * SECOND  # 30 s after the last event
    assert np.all(np.diff(frames) == army.DECISION_STEP)
    longest = army.decision_frames(0, 600 * SECOND, 20 * 60 * SECOND)
    assert longest[-1] == army.OPEN_LONGEST
    near_end = army.decision_frames(0, 600 * SECOND, 30 * SECOND)
    assert near_end[-1] + army.DECISION_STEP <= 30 * SECOND


def orders_of(rows: list[dict]) -> army.Orders:
    steps = army.army_steps(gestures(rows)).with_columns(
        pl.col("frame").sub(1).alias("state_frame"),
        pl.lit("place").alias("target_kind"),
        pl.Series("army_x", [row.get("army_x", 0.0) for row in rows]),
        pl.lit(0.0).alias("army_z"),
    )
    empty = gestures([]).with_columns(
        pl.lit(0).alias("n_builder"),
        pl.lit(0).alias("n_commander"),
        pl.lit(None, pl.String).alias("build_class"),
        pl.lit(0.0).alias("units_x"),
        pl.lit(0.0).alias("units_z"),
    )
    return army.Orders(None, steps, empty)  # type: ignore[arg-type]


def test_decision_labels_and_pull_back():
    threat = (1000.0, 0.0)
    orders = orders_of(
        [
            # 2 s after: a widget's move to the threat does not count
            {"frame": 2 * SECOND, "origin": army.WIDGET, "point_x": 1000.0},
            # 3 s after: units far away sent to it
            {"frame": 3 * SECOND, "point_x": 1100.0, "army_x": 4000.0, "unit_ids": [1, 2]},
            # 12 s after: units at the threat sent away
            {"frame": 12 * SECOND, "point_x": 2000.0, "army_x": 1000.0, "unit_ids": [5]},
            # 22 s after: units at the threat moved within it
            {"frame": 22 * SECOND, "point_x": 900.0, "army_x": 1000.0, "unit_ids": [6]},
            # 40 s after: one of the two sent elsewhere, then both
            {"frame": 40 * SECOND, "point_x": 3000.0, "army_x": 1000.0, "unit_ids": [1]},
            {"frame": 50 * SECOND, "point_x": 3000.0, "army_x": 1000.0, "unit_ids": [1, 2]},
        ]
    )
    assert army.decision_label(orders, 1, 0, *threat) == (army.SEND, 1)
    assert army.decision_label(orders, 1, 10 * SECOND, *threat) == (army.PULL_BACK, 2)
    assert army.decision_label(orders, 1, 20 * SECOND, *threat) == (army.IN_PLACE, 3)
    assert army.decision_label(orders, 1, 25 * SECOND, *threat) == (army.NONE, None)
    assert army.decision_label(orders, 2, 0, *threat) == (army.NONE, None)
    steps = orders.steps[1]
    first = int(np.nonzero(steps["step_index"] == 1)[0][0])
    pulled = orders.pull_back(steps, first, *threat)
    assert pulled is not None and steps["step_index"][pulled] == 4
