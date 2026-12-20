import polars as pl
import pytest

from reason8.context import factory_state
from reason8.policy import looks

GRID = looks.LookGrid(first_frames=(30, 60, 90), every_frames=300)


def test_the_grid_looks_at_its_first_frames_then_every_interval():
    assert [GRID.look(index) for index in range(6)] == [30, 60, 90, 390, 690, 990]
    assert GRID.looks_until(391) == [30, 60, 90, 390]
    assert GRID.looks_until(30) == []


@pytest.mark.parametrize(
    ("idle_frames", "last"), [(29, None), (30, 30), (89, 60), (90, 90), (389, 90), (690, 690)]
)
def test_the_last_look_is_the_latest_at_or_before_the_idle_time(idle_frames, last):
    assert GRID.last_look(idle_frames) == last


def test_the_shipped_grid_looks_every_two_seconds_to_thirty_then_every_ten():
    first = [looks.LOOK_GRID.look(index) for index in range(17)]
    assert first == [30, *range(60, 901, 60), 1200]
    assert looks.LookGrid.from_json(looks.LOOK_GRID.to_json()) == looks.LOOK_GRID


@pytest.mark.parametrize("first", [(), (0, 30), (60, 30), (30, 30)])
def test_a_grid_rises_from_above_zero(first):
    with pytest.raises(ValueError, match="look"):
        looks.LookGrid(first_frames=first, every_frames=300)


def test_a_look_is_left_while_the_unit_is_still_idle_at_the_next_and_ordered_before_it():
    # idle from 1000, ordered at 1075: looks at 1030 and 1060 see it idle, 1090 is past
    rows = looks.look_rows(GRID, 1000, 1075, ended_by_order=True)
    assert rows == [
        looks.LookRow(1030, left=True),
        looks.LookRow(1060, left=False, ordered_after=15),
    ]


def test_a_look_before_an_end_without_an_order_tells_nothing_and_is_not_written():
    rows = looks.look_rows(GRID, 1000, 1075, ended_by_order=False)
    assert rows == [looks.LookRow(1030, left=True)]


def test_an_order_at_the_next_look_comes_before_it_is_looked_at():
    rows = looks.look_rows(GRID, 1000, 1060, ended_by_order=True)
    assert rows == [looks.LookRow(1030, left=False, ordered_after=30)]


def test_one_look_in_eight_is_kept_by_a_hash():
    kept = [looks.kept_look("r", 10, frame) for frame in range(4000)]
    assert kept == [looks.kept_look("r", 10, frame) for frame in range(4000)]
    assert 400 <= sum(kept) <= 600


def test_the_looks_at_factories_and_builders_carry_their_stretch_and_label():
    stretch = factory_state.IdleInterval(
        team=1,
        unit_id=7,
        unit_def="armlab",
        builder_unit="armlab",
        x=5.0,
        z=6.0,
        start_frame=0,
        end_frame=20000,
        ended_by_order=True,
    )
    timeline = factory_state.FactoryTimeline(
        team_frames={}, team_counts={}, idle_intervals=[stretch]
    )
    expected = [
        row
        for row in looks.look_rows(looks.LOOK_GRID, 0, 20000, ended_by_order=True)
        if looks.kept_look("r", 7, row.frame)
    ]
    found = looks.factory_looks(timeline, "r", looks.LOOK_GRID)
    assert [(cp.frame, cp.left) for cp in found] == [(row.frame, row.left) for row in expected]
    assert {(cp.team, cp.x, cp.builder_kind) for cp in found} == {(1, 5.0, "factory")}

    stretches = pl.DataFrame(
        {
            "unit_id": [7],
            "team": [1],
            "unit_def": ["armck"],
            "builder_kind": ["construction"],
            "from_frame": [0],
            "until_frame": [20000],
            "ended_by_order": [True],
        }
    )
    mobile = looks.mobile_looks(stretches, "r", {"armck": "armck"}, looks.LOOK_GRID)
    assert [(cp.frame, cp.left) for cp in mobile] == [(row.frame, row.left) for row in expected]
    assert {cp.builder_kind for cp in mobile} == {"construction"}

    every = looks.look_rows(looks.LOOK_GRID, 0, 20000, ended_by_order=True)
    all_factory = looks.factory_looks(timeline, "r", looks.LOOK_GRID, keep_one_in=1)
    all_mobile = looks.mobile_looks(
        stretches, "r", {"armck": "armck"}, looks.LOOK_GRID, keep_one_in=1
    )
    for checkpoints in (all_factory, all_mobile):
        assert {(cp.unit_id, cp.idle_frame) for cp in checkpoints} == {(7, 0)}
    assert [cp.frame for cp in all_factory] == [cp.frame for cp in all_mobile]
    assert [cp.frame for cp in all_mobile] == [row.frame for row in every]
    ordered = [(row.left, row.ordered_after) for row in every]
    assert [(cp.left, cp.ordered_after) for cp in all_factory] == ordered
    assert [(cp.left, cp.ordered_after) for cp in all_mobile] == ordered
    assert ordered[-1][1] is not None
    assert len(every) > len(expected)


@pytest.mark.parametrize("rate", [0, -2])
def test_the_look_rate_must_be_positive(rate):
    with pytest.raises(ValueError, match="positive"):
        looks.kept_look("r", 7, 45, rate)


def test_repeated_stretches_of_a_unit_keep_their_own_start_frames():
    stretches = pl.DataFrame(
        {
            "unit_id": [7, 7, 9],
            "team": [1, 1, 1],
            "unit_def": ["armck"] * 3,
            "builder_kind": ["construction"] * 3,
            "from_frame": [100, 200, 200],
            "until_frame": [175, 260, 260],
            "ended_by_order": [True] * 3,
        }
    )
    found = looks.mobile_looks(stretches, "r", {}, GRID, keep_one_in=1)
    assert [(cp.unit_id, cp.idle_frame, cp.frame) for cp in found] == [
        (7, 100, 130),
        (7, 100, 160),
        (7, 200, 230),
        (9, 200, 230),
    ]
