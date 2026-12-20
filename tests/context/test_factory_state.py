"""Tests for factory queue playback, idle-factory checkpoints, and v5 unfinished-build scalars."""

import numpy as np
import polars as pl
import pytest

from reason8.context import entities, factory_state
from reason8.policy import looks


def _events(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "frame": pl.Int32,
            "kind": pl.String,
            "unit_id": pl.Int32,
            "unit_def": pl.String,
            "team": pl.Int16,
            "builder": pl.Int32,
            "x": pl.Float32,
            "z": pl.Float32,
        },
        orient="row",
    )


def _orders(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "frame": pl.Int32,
            "builder_id": pl.Int32,
            "unit": pl.String,
            "count": pl.Int32,
        },
        orient="row",
    )


def test_unfinished_structure_scalars_match_snapshot_build_pct():
    # Types: 0=armshltx (7900, static), 1=armmex (50, static),
    # 2=armck (110, mobile), 3=armfus (3350, static)
    type_moves = np.array([False, False, True, False], dtype=bool)
    type_costs = np.array([7900.0, 50.0, 110.0, 3350.0], dtype=np.float32)
    units = {
        "type": np.array([0, 1, 2, 3, 0, 3], dtype=np.int16),
        "side": np.array(
            [
                entities.OWN,
                entities.OWN,
                entities.OWN,
                entities.OWN,
                entities.ALLY,
                entities.OWN,
            ],
            dtype=np.int8,
        ),
        "finished": np.array([False, False, False, True, False, False], dtype=bool),
        # Snapshot build_pct: 25%, 50%, 10% (mobile ignored), 100% (finished ignored),
        # 0% (ally ignored), 100% (rounded to 100 -> excluded)
        "build": np.array([0.25, 0.50, 0.10, 1.0, 0.0, 0.996], dtype=np.float32),
    }

    rem, heavy, seconds = factory_state.unfinished_structure_scalars(
        units, type_moves, type_costs, metal_income=50.0
    )
    expected_rem = 7900.0 * 0.75 + 50.0 * 0.50
    assert rem == pytest.approx(expected_rem)
    assert heavy == 1.0
    assert seconds == pytest.approx(expected_rem / 50.0)

    # Low metal income floors at 1.0 so metal_seconds never divides by zero or explodes.
    _, _, low_income_seconds = factory_state.unfinished_structure_scalars(
        units, type_moves, type_costs, metal_income=0.0
    )
    assert low_income_seconds == pytest.approx(expected_rem)


def test_factory_playback_removes_queued_unit_on_finish_not_start():
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 500.0, 600.0),
            (200, "finished", 10, "armlab", 0, None, 500.0, 600.0),
            # Factory starts building a grunt at frame 310, finishes at frame 500.
            (310, "created", 101, "armpw", 0, 10, 500.0, 600.0),
            (500, "finished", 101, "armpw", 0, None, 500.0, 600.0),
        ]
    )
    orders = _orders([(300, 10, "armpw", 1)])
    timeline = factory_state.play_back_factories(
        events, orders, factory_defs={"armlab"}, ally_teams={0: 0}, until_frame=3000
    )

    # Before factory finishes: 0 busy, 0 idle.
    assert timeline.counts_at(0, 150) == (0, 0)
    # Finished at 200 with empty queue: 0 busy, 1 idle.
    assert timeline.counts_at(0, 250) == (0, 1)
    # Order arrives at 300: busy!
    assert timeline.counts_at(0, 300) == (1, 0)
    # Unit started at 310: STILL busy (not removed on start!).
    assert timeline.counts_at(0, 400) == (1, 0)
    # Unit finished at 500: queue now empty -> idle!
    assert timeline.counts_at(0, 500) == (0, 1)


def test_factory_idle_checkpoints_respect_timing_gaps_and_subsampling():
    events = _events(
        [
            # Factory 10 finishes at 1000, gets an order at 1800 (gap=800), finishes its unit
            # at 2000, then stays idle until game end at 5000 (gap=3000).
            (900, "created", 10, "armlab", 0, None, 100.0, 200.0),
            (1000, "finished", 10, "armlab", 0, None, 100.0, 200.0),
            (1810, "created", 201, "armpw", 0, 10, 100.0, 200.0),
            (2000, "finished", 201, "armpw", 0, None, 100.0, 200.0),
        ]
    )
    orders = _orders([(1800, 10, "armpw", 1)])
    timeline = factory_state.play_back_factories(
        events, orders, factory_defs={"armlab"}, ally_teams={0: 0}, until_frame=5000
    )

    all_checkpoints = timeline.idle_checkpoints("test_replay", subsample=False)
    # A second after it goes idle, then every 10 s, while no order comes in the next 10 s:
    # [1000, 1800] gives 1030 and 1330 (1630 + 300 > 1800); [2000, 5000] 2030 to 4430.
    assert [cp.frame for cp in all_checkpoints] == [1030, 1330, *range(2030, 4431, 300)]
    assert all(cp.unit_id == 10 and cp.builder_unit == "armlab" for cp in all_checkpoints)

    # Subsampling is deterministic and matches keep_idle_checkpoint.
    subsampled_a = timeline.idle_checkpoints("test_replay", subsample=True)
    subsampled_b = timeline.idle_checkpoints("test_replay", subsample=True)
    assert subsampled_a == subsampled_b
    assert [cp.frame for cp in subsampled_a] == [
        cp.frame
        for cp in all_checkpoints
        if factory_state.keep_idle_checkpoint("test_replay", cp.unit_id, cp.frame)
    ]

    # Over 800 frames, deterministic 1-in-8 subsampling keeps ~12.5%.
    kept = sum(factory_state.keep_idle_checkpoint("r", 10, frame) for frame in range(0, 800))
    assert 70 <= kept <= 130


def test_factory_playback_handles_repeat_removal_and_destruction():
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
            (250, "created", 11, "armvp", 0, None, 50.0, 50.0),
            (300, "finished", 11, "armvp", 0, None, 50.0, 50.0),
            (320, "created", 301, "armpw", 0, 10, 0.0, 0.0),
            (400, "finished", 301, "armpw", 0, None, 0.0, 0.0),
            (600, "destroyed", 11, "armvp", 0, None, 50.0, 50.0),
        ]
    )
    orders = _orders(
        [
            (220, 10, "armpw", 2),
            (500, 10, "armpw", -1),  # cancels the remaining queued unit
        ]
    )
    repeats = pl.DataFrame(
        [(230, 10, True), (450, 10, False)],
        schema={"frame": pl.Int32, "factory": pl.Int32, "on": pl.Boolean},
        orient="row",
    )
    timeline = factory_state.play_back_factories(
        events,
        orders,
        factory_defs={"armlab", "armvp"},
        ally_teams={0: 0},
        until_frame=1000,
        repeats=repeats,
    )

    # At 350: factory 10 busy (on repeat), factory 11 idle.
    assert timeline.counts_at(0, 350) == (1, 1)
    assert timeline.counts_at(0, 350, exclude_unit_id=10) == (0, 1)
    assert timeline.counts_at(0, 350, exclude_unit_id=11) == (1, 0)
    assert timeline.counts_at(0, 350, exclude_unit_id=999) == (1, 1)
    # At 410: unit 301 finished while repeat=True -> queue stayed at 2 -> still busy!
    assert timeline.counts_at(0, 410) == (1, 1)
    # At 510: repeat=False and -1 removed 1 of 2 -> queue still has 1 -> still busy!
    assert timeline.counts_at(0, 510) == (1, 1)
    # At 650: factory 11 destroyed -> 1 busy, 0 idle.
    assert timeline.counts_at(0, 650) == (1, 0)
    assert timeline.counts_at(0, 650, exclude_unit_id=10) == (0, 0)
    assert timeline.counts_at(0, 650, exclude_unit_id=11) == (1, 0)


def test_factory_idle_intervals_record_whether_an_order_ended_them():
    events = _events(
        [
            (900, "created", 10, "armlab", 0, None, 100.0, 200.0),
            (1000, "finished", 10, "armlab", 0, None, 100.0, 200.0),
            (1810, "created", 201, "armpw", 0, 10, 100.0, 200.0),
            (2000, "finished", 201, "armpw", 0, None, 100.0, 200.0),
            (900, "created", 11, "armlab", 0, None, 300.0, 200.0),
            (1000, "finished", 11, "armlab", 0, None, 300.0, 200.0),
            (1500, "destroyed", 11, "armlab", 0, None, 300.0, 200.0),
        ]
    )
    orders = _orders([(1800, 10, "armpw", 1)])
    timeline = factory_state.play_back_factories(
        events, orders, factory_defs={"armlab"}, ally_teams={0: 0}, until_frame=5000
    )
    ends = sorted(
        (stretch.unit_id, stretch.start_frame, stretch.end_frame, stretch.ended_by_order)
        for stretch in timeline.idle_intervals
    )
    assert ends == [
        (10, 1000, 1800, True),  # ordered
        (10, 2000, 5000, False),  # the game ended
        (11, 1000, 1500, False),  # destroyed
    ]


@pytest.mark.parametrize("count", [None, -1, 0, 1])
def test_only_a_positive_build_order_labels_the_last_look_before_production(count):
    events = _events(
        [
            (0, "created", 10, "armlab", 0, None, 100.0, 200.0),
            (10, "finished", 10, "armlab", 0, None, 100.0, 200.0),
            (110, "created", 101, "armpw", 0, 10, 100.0, 200.0),
        ]
    )
    orders = _orders([] if count is None else [(110, 10, "armpw", count)])
    timeline = factory_state.play_back_factories(
        events, orders, factory_defs={"armlab"}, ally_teams={0: 0}, until_frame=500
    )
    assert timeline.counts_at(0, 110) == (1, 0)
    found = looks.factory_looks(timeline, "game", looks.LOOK_GRID, keep_one_in=1)
    expected = [(40, True, None)]
    if count == 1:
        expected.append((70, False, 40))
    assert [(row.frame, row.left, row.ordered_after) for row in found] == expected


def test_priority_build_finishes_once_while_the_original_order_repeats():
    events = _events(
        [
            (0, "created", 10, "armlab", 0, None, 100.0, 200.0),
            (10, "finished", 10, "armlab", 0, None, 100.0, 200.0),
            (25, "created", 101, "armpw", 0, 10, 100.0, 200.0),
            (100, "finished", 101, "armpw", 0, None, 100.0, 200.0),
            (120, "created", 102, "armck", 0, 10, 100.0, 200.0),
            (200, "finished", 102, "armck", 0, None, 100.0, 200.0),
        ]
    )
    orders = _orders([(20, 10, "armpw", 1), (80, 10, "armck", 1), (180, 10, "armpw", -1)])
    timeline = factory_state.play_back_factories(
        events,
        orders.with_columns(alt=pl.col("frame") == 80),
        factory_defs={"armlab"},
        ally_teams={0: 0},
        until_frame=500,
        repeats=pl.DataFrame({"frame": [50], "factory": [10], "on": [True]}),
    )
    assert timeline.counts_at(0, 110) == (1, 0)
    assert timeline.counts_at(0, 190) == (1, 0)
    assert timeline.counts_at(0, 200) == (0, 1)


def test_a_pause_survives_an_assisted_finish_and_cancellation_until_the_player_resumes():
    events = _events(
        [
            (0, "created", 10, "armlab", 0, None, 100.0, 200.0),
            (10, "finished", 10, "armlab", 0, None, 100.0, 200.0),
            (30, "created", 101, "armpw", 0, 10, 100.0, 200.0),
            (100, "finished", 101, "armpw", 0, None, 100.0, 200.0),
            (100, "idle", 10, "armlab", 0, None, 100.0, 200.0),
        ]
    )
    orders = _orders(
        [(20, 10, "armpw", 1), (50, 10, None, None), (120, 10, "armpw", -1), (200, 10, None, None)]
    ).with_columns(command=pl.Series([None, "WAIT", None, "WAIT"]))
    timeline = factory_state.play_back_factories(
        events, orders, factory_defs={"armlab"}, ally_teams={0: 0}, until_frame=500
    )
    assert timeline.counts_at(0, 150) == (1, 0)
    assert [(s.start_frame, s.end_frame) for s in timeline.idle_intervals] == [(10, 20), (200, 500)]


def test_stopping_a_batch_keeps_only_the_front_build_until_a_second_stop():
    events = _events(
        [
            (0, "created", 10, "armlab", 0, None, 100.0, 200.0),
            (10, "finished", 10, "armlab", 0, None, 100.0, 200.0),
        ]
    )
    orders = _orders(
        [(20, 10, "armpw", 5), (50, 10, None, None), (100, 10, None, None)]
    ).with_columns(command=pl.Series([None, "STOP_PRODUCTION", "STOP_PRODUCTION"]))
    timeline = factory_state.play_back_factories(
        events, orders, factory_defs={"armlab"}, ally_teams={0: 0}, until_frame=500
    )
    assert timeline.counts_at(0, 50) == (1, 0)
    assert timeline.counts_at(0, 100) == (0, 1)


@pytest.mark.parametrize(("cancel_front", "busy"), [(True, False), (False, True)])
def test_removing_the_front_or_back_copy_distinguishes_a_one_time_insert(cancel_front, busy):
    events = _events(
        [
            (0, "created", 10, "armlab", 0, None, 100.0, 200.0),
            (10, "finished", 10, "armlab", 0, None, 100.0, 200.0),
            (80, "created", 101, "armpw", 0, 10, 100.0, 200.0),
            (100, "finished", 101, "armpw", 0, None, 100.0, 200.0),
        ]
    )
    orders = _orders([(20, 10, "armpw", 1), (50, 10, "armpw", 1), (60, 10, "armpw", -1)])
    timeline = factory_state.play_back_factories(
        events,
        orders.with_columns(
            insert_position=pl.Series([None, 1, None]),
            internal=pl.Series([False, True, False]),
            alt=pl.Series([False, True, cancel_front]),
        ),
        factory_defs={"armlab"},
        ally_teams={0: 0},
        until_frame=500,
        repeats=pl.DataFrame({"frame": [30], "factory": [10], "on": [True]}),
    )
    assert timeline.counts_at(0, 100) == (int(busy), int(not busy))
