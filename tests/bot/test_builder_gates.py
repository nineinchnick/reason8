"""What `reason8 bot check` fails on, of the builders' inputs and answers it compares."""

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from reason8.bot import events, model_inputs, policy_inputs
from reason8.context import entities, factory_state
from reason8.policy import export
from reason8.replays.replay import Replay

TEAMS = (0, 1)
UNITS = 1000  # of each team, in the slots of both sides


def reports(**changes) -> dict[int, dict]:
    """Two teams whose every unit agrees, but for what `changes` says of each."""
    return {
        team: {
            "units_logged": UNITS,
            "units_expected": UNITS,
            "units_in_both": UNITS,
            "unit_fields_equal": dict.fromkeys(policy_inputs.UNIT_FIELDS, UNITS),
            "own_builder_tasks": 200,
            "own_builder_tasks_equal": 200,
            "types_expected": {},
            "types_missing": {},
            **changes,
        }
        for team in TEAMS
    }


def equal(**counts: int) -> dict[str, int]:
    return dict.fromkeys(policy_inputs.UNIT_FIELDS, UNITS) | counts


def test_teams_that_agree_with_the_export_pass():
    assert policy_inputs.errors(reports()) == []


@pytest.mark.parametrize(
    ("field", "healthy", "broken"),
    [
        ("type", 1000, 998),
        ("side", 1000, 998),
        ("flags", 996, 994),
        ("health", 995, 981),  # the best game of the library before its correction
        ("age", 992, 978),
    ],
)
def test_a_field_below_its_floor_fails(field, healthy, broken):
    assert policy_inputs.errors(reports(unit_fields_equal=equal(**{field: healthy}))) == []
    (error,) = policy_inputs.errors(reports(unit_fields_equal=equal(**{field: broken})))
    assert f"policy units: {field} agrees" in error
    assert ("--policy-table" in error) == (field == "type")


def test_the_work_of_allies_and_enemies_is_not_judged_but_own_builders_is():
    assert policy_inputs.errors(reports(unit_fields_equal=equal(task=720))) == []
    (error,) = policy_inputs.errors(reports(own_builder_tasks_equal=106))
    assert "the work of own builders agrees with the export for 53.0% of 400" in error


def test_too_few_builders_to_judge_do_not_fail():
    assert policy_inputs.errors(reports(own_builder_tasks=90, own_builder_tasks_equal=0)) == []


@pytest.mark.parametrize("side", ["units_logged", "units_expected"])
def test_slots_with_other_units_than_the_export_fail(side):
    (error,) = policy_inputs.errors(reports(**{side: 1100}))
    assert "90.9%" in error


@pytest.mark.parametrize(
    ("name", "missing", "expected", "fails"),
    [
        ("armnanotc", 12, 20, True),
        ("armnanotc", 9, 20, False),
        ("armnanotc", 9, 9, False),  # 18 in all: too few to tell
        ("armfort", 20, 20, False),  # a wall, which the library leaves out
    ],
)
def test_a_type_the_library_never_gives_fails(name, missing, expected, fails):
    counts = {"types_missing": {name: missing}, "types_expected": {name: expected}}
    errors = policy_inputs.errors(reports(**counts))
    assert errors == (
        ["policy units: 24 of 40 armnanotc are missing from the log"] if fails else []
    )


def test_a_team_that_misses_no_unit_of_a_type_counts_too():
    teams = reports(types_expected={"armnanotc": 100})
    teams[0] |= {"types_missing": {"armnanotc": 12}, "types_expected": {"armnanotc": 20}}
    assert policy_inputs.errors(teams) == []


@pytest.mark.parametrize(("right", "fails"), [(100, False), (99, False), (97, True)])
def test_v5_scalars_below_their_floor_fail(right, fails):
    checked = dict.fromkeys(factory_state.V5_NUMERIC, 100)
    scalars = {"checked": checked, "equal": checked | {"idle_factories": right}}
    errors = policy_inputs.errors(reports(v5_scalars=scalars))
    assert bool(errors) is fails
    assert all("idle_factories" in error for error in errors)


@pytest.mark.parametrize(
    ("largest", "fails"),
    [(0.0, False), (0.001, False), (0.0010001, True), (0.002, True), (math.nan, True)],
)
def test_a_stop_the_policy_does_not_give_fails(largest, fails):
    found = policy_inputs.stop_errors({3: {"orders": 5, "largest_difference": largest}})
    assert bool(found) is fails
    assert policy_inputs.stop_errors({3: {"orders": 0, "largest_difference": None}}) == []


@pytest.mark.parametrize(
    ("differing", "fails"),
    [
        ({"previous_1": 2}, False),
        ({"previous_1": 3}, True),
        ({"step_idx": 3}, True),
        ({"energy_income": 10}, False),
        ({"energy_income": 11}, True),
        ({"own_done_fig": 26}, False),  # finished aircraft are only reported
    ],
)
def test_model_inputs_that_differ_too_often_fail(differing, fails):
    teams = {
        0: {"decisions_logged": 100, "inputs_differing": differing},
        1: {"decisions_logged": 100, "inputs_differing": {}},
    }
    errors = model_inputs.errors(teams)
    assert [error.split()[2] for error in errors] == (list(differing) if fails else [])


def test_no_logged_inputs_are_no_error():
    assert model_inputs.errors({}) == policy_inputs.errors({}) == []


def game_of(units: list[tuple], work: list[tuple]) -> entities.GameEntities:
    def frame(name: str, rows: list[tuple]) -> pl.DataFrame:
        return pl.DataFrame(rows, schema=entities.TIMELINES[name], orient="row")

    places = [(0, unit[1], 0, 100, 100, 100, 100) for unit in units]
    tables = {"units": units, "places": places, "work": work}
    lines = {name: frame(name, tables.get(name, [])) for name in entities.TIMELINES}
    spots = pl.DataFrame({"spot": [0], "x": [1000.0], "z": [100.0], "metal": [9.0]})
    return entities.GameEntities(lines, {0: 0, 1: 0}, spots, ["armck", "armrectr"], [])


def test_only_the_work_of_own_finished_builders_with_a_build_list_is_counted():
    units = [
        (0, 7, "armck", 0, 100, 100, 0, 0, None, True),
        (0, 8, "armck", 0, 100, 100, 0, None, None, True),  # unfinished
        (0, 9, "armrectr", 0, 100, 100, 0, 0, None, True),
        (0, 10, "armck", 1, 100, 100, 0, 0, None, True),  # an ally's
    ]
    game = game_of(units, [(0, unit, 0, "none", None, None) for unit in (7, 8, 9, 10)])
    # the library says that every unit builds (3), the export that none does; it lacks 10
    logged = " ".join(f"{unit}:{unit == 9:d}:0:3:0:0:100:100:0:15" for unit in (7, 8, 9))
    line = f"frame 31: armck 7 construction: entities at 100 100; units {logged}; features ; spots "
    found = policy_inputs.compare([line], game, 0, np.array([True, True]), builder_types={0})
    assert (found["own_builder_tasks"], found["own_builder_tasks_equal"]) == (1, 0)
    assert (found["types_missing"], found["types_expected"]) == (
        {"armck": 1},
        {"armck": 3, "armrectr": 1},
    )


def command(frame: int, name: str, params: list, *, unit: str | None = None, opts=()) -> dict:
    event = {"type": "cmd", "frame": frame, "team": 0, "player": 0, "via": "AICOMMAND"}
    return event | {"units": [5], "cmd": name, "params": params, "unit": unit, "opts": list(opts)}


def test_factory_queues_are_played_back_from_the_replays_orders():
    replay = Replay(
        {
            "events": [
                command(10, "REPEAT", [1]),
                command(11, "BUILD", [100, 0, 100, 0], unit="armpw", opts=["shift"]),
                command(12, "BUILD", [], unit="armck", opts=["right"]),
                command(12, "BUILD", [100, 0, 100, 0], unit="armck", opts=["right", "ctrl"]),
                command(13, "REPEAT", [0]),
            ]
        }
    )
    orders, repeats = policy_inputs._replayed_factory_orders(replay)
    assert orders.rows() == [(11, 5, "armpw", 5), (12, 5, "armck", -1), (12, 5, "armck", -20)]
    assert repeats.rows() == [(10, 5, True), (13, 5, False)]


def test_a_v5_scalar_the_library_left_out_is_zero():
    game = game_of([(0, 7, "armck", 0, 100, 100, 0, 0, None, True)], [])
    timeline = factory_state.FactoryTimeline(
        team_frames={0: [0]}, team_counts={0: [(2, 0)]}, idle_intervals=[]
    )
    line = events.make("inputs", 31, 0, unit=7, inputs={"metal_income": 4.0})
    found = policy_inputs.compare_v5_scalars(
        [line], game, 0, np.array([True, True]), np.array([1.0, 1.0]), factory_timeline=timeline
    )
    assert found["checked"]["busy_factories"] == found["checked"]["idle_factories"] == 1
    assert (found["equal"]["busy_factories"], found["equal"]["idle_factories"]) == (0, 1)
    assert found["max_diff"]["busy_factories"] == 2


@pytest.mark.parametrize("value", [True, "4", None])
def test_a_v5_scalar_that_is_no_number_does_not_count_as_one(value):
    game = game_of([(0, 7, "armck", 0, 100, 100, 0, 0, None, True)], [])
    timeline = factory_state.FactoryTimeline(
        team_frames={0: [0]}, team_counts={0: [(1, 0)]}, idle_intervals=[]
    )
    line = events.make("inputs", 31, 0, unit=7, inputs={"busy_factories": value})
    found = policy_inputs.compare_v5_scalars(
        [line], game, 0, np.array([True, True]), np.array([1.0, 1.0]), factory_timeline=timeline
    )
    assert (found["checked"]["busy_factories"], found["equal"]["busy_factories"]) == (1, 0)


def test_the_policys_file_says_that_it_reads_inputs_the_log_leaves_out(monkeypatch):
    lines = [events.make("inputs", 31, 0, unit=7, inputs={"metal": 4.0})]
    names = factory_state.V5_NUMERIC
    for numeric, reads in ((["metal"], False), (["metal", *names], True)):
        header = {"inputs": {"numeric": numeric}}
        monkeypatch.setattr(export, "read_header", lambda _, found=header: found)
        assert policy_inputs._reads(names, lines, Path("policy.r8onnx")) is reads
    assert not policy_inputs._reads(names, lines, None)
