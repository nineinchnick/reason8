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


def test_open_spans():
    # events at 0 and 20 s join; one at 100 s opens the threat again
    assert army.open_spans([0, 20 * SECOND, 100 * SECOND]) == [
        (0, 50 * SECOND),
        (100 * SECOND, army.OPEN_LONGEST),
    ]


def test_threats_trigger_when_they_open_and_when_they_tell_more():
    rows = [
        {"kind": "front", "event_frames": [0, 30, 60], "event_lost": [False, True, False]},
        {"kind": "sighted", "event_frames": [200, 210], "event_lost": [False, False]},
    ]
    spans = {index: army.open_spans(row["event_frames"]) for index, row in enumerate(rows)}
    # a hit goes on (60), a loss (30) and every sighting (210) tell more
    assert army.threat_triggers(rows, spans) == [0, 30, 200, 210]


def test_an_answering_group_triggers_when_it_goes_idle_or_loses_a_unit():
    idle = (np.array([10, 50, 70]), np.array([1, 2, 1]))
    losses = (np.array([40, 45, 60]), np.array([9, 2, 1]))
    # the first idle of units 1 and 2 after 20, and their losses
    assert army.group_frames([1, 2], 20, idle, losses) == [45, 50, 60]


def test_threats_close_together_are_joined():
    xs = np.array([0.0, 700.0, 1400.0, 5000.0])
    zs = np.zeros(4)
    # linked one to the next within 800: the first three are one
    assert army.merge_places(xs, zs).tolist() == [0, 0, 0, 1]
    assert army.merge_places(np.array([5000.0, 0.0]), np.zeros(2)).tolist() == [0, 1]


def test_moments_join_threats_and_label_gestures(monkeypatch):
    monkeypatch.setattr(army, "threat_size", lambda *args: {})
    threats = pl.DataFrame(
        {
            "team": [1, 1, 1],
            "threat_index": [0, 1, 2],
            "kind": ["front", "economy", "sighted"],
            "frame": [0, 2 * SECOND, 3 * SECOND],
            "event_frames": [[0], [2 * SECOND], [3 * SECOND]],
            "event_x": [[1000.0], [1300.0], [6000.0]],
            "event_z": [[0.0], [0.0], [0.0]],
        }
    )
    orders = orders_of(
        [
            # 1 s after: far units sent to the front threat, then one of them again with another
            {"frame": SECOND, "point_x": 1100.0, "army_x": 4000.0, "unit_ids": [1, 2, 3]},
            {"frame": SECOND + 10, "point_x": 1000.0, "army_x": 4000.0, "unit_ids": [3, 4]},
            # 4 s after: a move far from every threat is no answer
            {"frame": 4 * SECOND, "point_x": 20000.0, "army_x": 20000.0, "unit_ids": [7]},
        ]
    )
    moments, open_threats, answers = army.moment_rows(None, threats, orders, 20 * 60 * SECOND)
    # when each threat opens, then every 5 s
    assert moments["frame"].to_list()[:4] == [0, 2 * SECOND, 3 * SECOND, 8 * SECOND]
    first = open_threats.filter(pl.col("moment_index") == 0)
    assert first["threat_indices"].to_list() == [[0]]
    third = open_threats.filter(pl.col("moment_index") == 2)
    # the economy threat joins the front one; the sighting, the most recent, comes first
    assert third["threat_indices"].to_list() == [[2], [0, 1]]
    assert third["kinds"].to_list() == [["sighted"], ["economy", "front"]]
    labelled = answers.filter(pl.col("moment_index") == 0)
    assert labelled["answer"].to_list() == [army.SEND, army.SEND]
    # the second gesture keeps only the unit the first did not give an order
    assert labelled["unit_ids"].to_list() == [[1, 2, 3], [4]]
    assert moments["answers"].to_list()[:2] == [2, 0]


def test_events_bring_the_next_moment_sooner_but_not_within_a_second(monkeypatch):
    monkeypatch.setattr(army, "threat_size", lambda *args: {})
    threats = pl.DataFrame(
        {
            "team": [1],
            "threat_index": [0],
            "kind": ["front"],
            "frame": [0],
            # lost units at 10 and 20 frames: one moment a second after the first
            "event_frames": [[0, 10, 20, 100]],
            "event_lost": [[False, True, True, False]],
            "event_x": [[1000.0, 1000.0, 1000.0, 1000.0]],
            "event_z": [[0.0, 0.0, 0.0, 0.0]],
        }
    )
    orders = orders_of([{"frame": 40, "point_x": 1100.0, "army_x": 4000.0, "unit_ids": [1, 2]}])
    idle = pl.DataFrame({"team": [1], "frame": [70], "unit_id": [2]})
    moments, _, answers = army.moment_rows(
        None, threats, orders, 20 * 60 * SECOND, idle, pl.DataFrame(schema=idle.schema)
    )
    frames = moments["frame"].to_list()
    # the losses make one moment at 1 s; the group's units go idle at 70: the next
    assert frames[:4] == [0, SECOND, 70, 70 + army.DECISION_STEP]
    assert answers["frame"].to_list() == [SECOND]


def test_a_chunk_writes_each_table_sorted(tmp_path, monkeypatch):
    # the split files take a chunk's parts in pieces, so the parts are sorted when written
    def tables_of(row, settings):
        match = row["match_id"]
        return {
            "steps": pl.DataFrame({"match_id": [match] * 3, "player_slot": [2, 0, 1]}),
            "hurt": pl.DataFrame({"match_id": [match] * 3, "frame": [90, 30, 60]}),
        }

    monkeypatch.setattr(army, "game_tables", tables_of)
    army._chunk(tmp_path / "part", [{"match_id": "b"}, {"match_id": "a"}], {})
    steps = pl.read_parquet(tmp_path / "part" / "steps.parquet")
    hurt = pl.read_parquet(tmp_path / "part" / "hurt.parquet")
    assert steps.rows() == [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2)]
    assert hurt["frame"].to_list() == [30, 60, 90, 30, 60, 90]
