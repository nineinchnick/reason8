"""Tests for factory queue playback, idle-factory checkpoints, and v5 unfinished-build scalars."""

import numpy as np
import polars as pl
import pytest

from reason8.context import entities, factory_state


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
            # Factory 10 finishes at 1000, gets an order at 1800 (gap=800 < 1350 -> 0 checkpoints),
            # finishes its unit at 2000, then stays idle until game end at 5000 (gap=3000).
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
    # Idle interval [2000, 5000]: t0+450=2450 (<=4100), 3350 (<=4100), 4250 (>4100, stop).
    assert [cp.frame for cp in all_checkpoints] == [2450, 3350]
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

    # Over 500 frames, deterministic 1-in-5 subsampling keeps ~20%.
    kept = sum(factory_state.keep_idle_checkpoint("r", 10, frame) for frame in range(0, 500))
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


def _repeats(rows: list[tuple[int, int, bool]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema={"frame": pl.Int32, "factory": pl.Int32, "on": pl.Boolean}, orient="row"
    )


def test_switches_of_one_frame_follow_the_stream():
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
        ]
    )
    switches = _repeats([(300, 10, False), (300, 10, True), (400, 10, True), (400, 10, False)])
    timeline = factory_state.play_back_factories(
        events,
        _orders([]),
        factory_defs={"armlab"},
        ally_teams={0: 0},
        until_frame=1000,
        repeats=switches.with_columns(seq=pl.Series([5, 6, 8, 7])),
    )
    assert timeline.repeat_frames[10] == [300, 400]
    assert timeline.repeat_states[10] == [True, True]


@pytest.mark.parametrize("next_unit", ["armlab", "armck"])
def test_repeat_outlives_an_empty_queue_but_not_the_factory(next_unit):
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "idle", 10, "armlab", 0, None, 0.0, 0.0),
            (310, "created", 301, "armpw", 0, 10, 0.0, 0.0),
            (400, "finished", 301, "armpw", 0, None, 0.0, 0.0),
            (600, "destroyed", 10, "armlab", 0, None, 0.0, 0.0),
            (700, "created", 10, next_unit, 1, None, 0.0, 0.0),
            (800, "finished", 10, next_unit, 1, None, 0.0, 0.0),
        ]
    )
    timeline = factory_state.play_back_factories(
        events,
        _orders([(300, 10, "armpw", 1)]),
        factory_defs={"armlab"},
        ally_teams={0: 0, 1: 0},
        until_frame=1000,
        repeats=_repeats([(150, 10, True), (160, 10, True)]),
    )
    # switched on before it was finished and idle since, it still repeats what is ordered
    assert timeline.counts_at(0, 250) == (0, 1)
    assert timeline.counts_at(0, 450) == (1, 0)
    # what has the id next, a factory or a constructor, starts without repeat
    assert timeline.repeat_frames[10] == [150, 600]
    assert timeline.repeat_states[10] == [True, False]


@pytest.mark.parametrize(
    ("clicks", "emptied"),
    [
        ([(1000, "armpw", -2), (1010, "armrock", -1), (1020, "armck", 3)], [1010]),
        # the units of the visit itself do not count, whichever is given first
        ([(1000, "armpw", 1), (1010, "armpw", -2), (1020, "armrock", -1)], []),
        ([(1000, "armck", 1), (1010, "armpw", -2), (1020, "armrock", -1)], [1020]),
        ([(1000, "armpw", -2)], []),
        # a later visit finds what the first one left
        ([(1000, "armpw", -2), (1070, "armrock", -1)], [1070]),
    ],
)
def test_a_visit_empties_the_queue_it_found(clicks, emptied):
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
        ]
    )
    timeline = factory_state.play_back_factories(
        events,
        _orders(
            [
                (300, 10, "armpw", 2),
                (300, 10, "armrock", 1),
                *[(frame, 10, unit, count) for frame, unit, count in clicks],
            ]
        ),
        factory_defs={"armlab"},
        ally_teams={0: 0},
        until_frame=2000,
        repeats=_repeats([(250, 10, True)]),
    )
    assert timeline.emptied_frames.get(10, []) == emptied


def test_a_factory_on_repeat_is_left_alone_between_visits():
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
            # it keeps building, which is no visit
            (310, "created", 301, "armpw", 0, 10, 0.0, 0.0),
            (900, "finished", 301, "armpw", 0, None, 0.0, 0.0),
            (7000, "destroyed", 10, "armlab", 0, None, 0.0, 0.0),
        ]
    )
    timeline = factory_state.play_back_factories(
        events,
        _orders(
            [
                (300, 10, "armpw", 2),
                (2000, 10, "armrock", 1),
                (3500, 10, "armpw", -1),
                (6000, 10, "armpw", -1),
                (6000, 10, "armrock", -1),
            ]
        ),
        factory_defs={"armlab"},
        ally_teams={0: 0},
        until_frame=8000,
        repeats=_repeats([(250, 10, True), (5000, 10, False)]),
    )
    stretches = [(s.start_frame, s.end_frame) for s in timeline.repeating_intervals]
    assert stretches == [(300, 2000), (2000, 3500), (3500, 5000)]
    checkpoints = timeline.idle_checkpoints("r", subsample=False)
    # 15 s after a visit, then every 30 s. The last one before a visit counts only when that
    # visit adds units: not when it takes one out (3500) or turns the repeat off (5000).
    # None while the repeat is off and the queue still full.
    checks = [(checkpoint.frame, checkpoint.changed) for checkpoint in checkpoints]
    assert checks == [(750, False), (1650, True), (2450, False), (3950, False)]


@pytest.mark.parametrize(
    ("clicks", "checks"),
    [
        # 25 s after the visit: the bot asks at 15 s, not at the player's click
        pytest.param([(1050, 10, "armrock", 1)], [(750, True)], id="between two checks"),
        pytest.param([(700, 10, "armrock", 1)], [], id="before the first check"),
        pytest.param([(750, 10, "armrock", 1)], [(750, True)], id="at a check"),
        pytest.param(
            [(1650, 10, "armrock", 1)], [(750, False), (1650, True)], id="at the next check"
        ),
        pytest.param(
            [(1050, 10, "armpw", -1), (1100, 10, "armrock", 1), (1110, 10, "armrock", 1)],
            [(750, True)],
            id="a look that first takes a unit out changes the queue once",
        ),
        pytest.param([(1050, 10, "armpw", -1)], [], id="units only taken out"),
        pytest.param(
            [(1050, 10, "armpw", -1), (1200, 10, "armrock", 1)], [], id="added at another visit"
        ),
        pytest.param([], [(750, False)], id="the game ends"),
    ],
)
def test_a_queue_changes_at_the_check_before_the_click(clicks, checks):
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
        ]
    )
    timeline = factory_state.play_back_factories(
        events,
        _orders([(300, 10, "armpw", 2), *clicks]),
        factory_defs={"armlab"},
        ally_teams={0: 0},
        until_frame=max([1700, *(frame + 60 for frame, *_ in clicks)]),
        repeats=_repeats([(250, 10, True)]),
    )
    # every change is kept, whatever the subsampling leaves of the other checks
    found = timeline.idle_checkpoints("r", subsample=False)
    kept = timeline.idle_checkpoints("r")
    assert [(checkpoint.frame, checkpoint.changed) for checkpoint in found] == checks
    assert [c for c in kept if c.changed] == [c for c in found if c.changed]


@pytest.mark.parametrize("kind", ["given", "destroyed"])
def test_a_factory_lost_after_a_check_tells_nothing_of_it(kind):
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
            (1050, kind, 10, "armlab", 1, None, 0.0, 0.0),
        ]
    )
    timeline = factory_state.play_back_factories(
        events,
        _orders([(300, 10, "armpw", 2), (1060, 10, "armrock", 1)]),
        factory_defs={"armlab"},
        ally_teams={0: 0, 1: 0},
        until_frame=1100,
        repeats=_repeats([(250, 10, True)]),
    )
    assert timeline.idle_checkpoints("r", subsample=False) == []


@pytest.mark.parametrize(("alt", "busy"), [(True, 0), (False, 1)])
def test_a_factory_on_repeat_builds_what_was_ordered_with_alt_once(alt, busy):
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
            (310, "created", 301, "armpw", 0, 10, 0.0, 0.0),
            (400, "finished", 301, "armpw", 0, None, 0.0, 0.0),
        ]
    )
    timeline = factory_state.play_back_factories(
        events,
        _orders([(300, 10, "armpw", 1)]).with_columns(alt=pl.lit(alt)),
        factory_defs={"armlab"},
        ally_teams={0: 0},
        until_frame=1000,
        repeats=_repeats([(250, 10, True)]),
    )
    assert timeline.counts_at(0, 350) == (1, 0)
    assert timeline.counts_at(0, 450) == (busy, 1 - busy)


def _counts_after_one_unit(orders: pl.DataFrame, repeats: pl.DataFrame) -> tuple[int, int]:
    """The busy and idle factories once a lab has finished an armpw it began at 310."""
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
            (310, "created", 301, "armpw", 0, 10, 0.0, 0.0),
            (400, "finished", 301, "armpw", 0, None, 0.0, 0.0),
        ]
    )
    timeline = factory_state.play_back_factories(
        events,
        orders,
        factory_defs={"armlab"},
        ally_teams={0: 0},
        until_frame=1000,
        repeats=repeats,
    )
    assert timeline.counts_at(0, 350) == (1, 0)
    return timeline.counts_at(0, 450)


@pytest.mark.parametrize(
    ("alt_removal", "left"),
    [
        (False, (1, 0)),  # from the back: the repeating armpw under construction stays
        (True, (0, 1)),  # from the front: only the armpw built once is left
    ],
)
def test_a_right_click_takes_units_from_the_back_and_with_alt_from_the_front(alt_removal, left):
    orders = _orders([(300, 10, "armpw", 1), (305, 10, "armpw", 1), (306, 10, "armpw", -1)])
    orders = orders.with_columns(alt=pl.Series([False, True, alt_removal]))
    assert _counts_after_one_unit(orders, _repeats([(250, 10, True)])) == left


@pytest.mark.parametrize(("switch_seq", "left"), [(1, (0, 1)), (3, (1, 0))])
def test_an_alt_click_is_built_once_only_when_repeat_was_on_before_it(switch_seq, left):
    orders = _orders([(300, 10, "armpw", 1)]).with_columns(alt=True, seq=2)
    repeats = _repeats([(300, 10, True)]).with_columns(seq=switch_seq)
    assert _counts_after_one_unit(orders, repeats) == left


def test_a_quota_widget_s_unit_is_built_once_and_first():
    orders = _orders([(300, 10, "armpw", 1), (305, 10, "armpw", 1), (306, 10, "armpw", -1)])
    orders = orders.with_columns(
        alt=pl.Series([False, True, False]), inserted=pl.Series([False, True, False])
    )
    # the player's right click took the repeating unit, which stands behind the widget's
    assert _counts_after_one_unit(orders, _repeats([(250, 10, True)])) == (0, 1)


def test_an_enemy_takes_a_factory_without_its_repeat():
    events = _events(
        [
            (100, "created", 10, "armlab", 0, None, 0.0, 0.0),
            (200, "finished", 10, "armlab", 0, None, 0.0, 0.0),
            (300, "given", 10, "armlab", 1, None, 0.0, 0.0),
            (400, "given", 10, "armlab", 2, None, 0.0, 0.0),
        ]
    )
    timeline = factory_state.play_back_factories(
        events,
        _orders([]),
        factory_defs={"armlab"},
        ally_teams={0: 0, 1: 0, 2: 1},
        until_frame=1000,
        repeats=_repeats([(250, 10, True)]),
    )
    assert timeline.repeat_frames[10] == [250, 400]
    assert timeline.repeat_states[10] == [True, False]
