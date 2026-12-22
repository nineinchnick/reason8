from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from reason8.army import general
from reason8.context.army_loader import CLASS_INDEX
from tools.raid_execution import data
from tools.raid_execution.model import Execution
from tools.raid_general import handoff
from tools.raid_general.choices import Assignment, Objective, RaidGeneral
from tools.raid_general.observations import Observation

SCOUT = Assignment(objective=Objective.SCOUT, area=(1110, 900), members=frozenset({"3@1"}))


def view(*keys):
    grid = torch.zeros(len(general.CHANNELS), general.SIDE, general.SIDE)
    grid[general.CHANNELS.index("on_map"), :2, :3] = 1
    units = {
        key: dict(
            x=300,
            z=120,
            health=100,
            metal=60,
            command=None,
            depth=0,
            end_x=None,
            end_z=None,
            **{"class": "scout"},
        )
        for key in keys
    }
    return Observation(grid=grid, units=units, columns=3, rows=2, flips=3)


def replay(monkeypatch, views, choices, execution, *, busy=frozenset()):
    def observations(split, rows):
        assert split == "validation"
        for row in reversed(rows):
            yield (row["match"], row["team"], row["frame"]), views[row["frame"]]

    def read_scenes(assignments):
        for a in assignments:
            assert (a.match, a.team, a.known_frame) == (33, 1, a.frame - 1)
            assert a.objective == "scout and raid"
            army = tuple(
                data.Unit(
                    key=key, role=CLASS_INDEX["scout"], point=(300, 120), health=100, queue=()
                )
                for key in views[a.frame].units
            )
            yield data.Scene(assignment=a, size=(3072, 2048), army=army, contacts=())

    monkeypatch.setattr(handoff, "observations", observations)
    monkeypatch.setattr(data, "read_scenes", read_scenes)
    return handoff.opening(
        choices,
        execution,
        match=33,
        team=1,
        split="validation",
        frames=list(views),
        other_jobs=busy,
    )


def test_change_of_job_does_not_send_interceptors_on_another_raid(monkeypatch):
    army = view("3@1", "5@2", "7@1")
    raid = replace(SCOUT, objective=Objective.RAID)
    reinforced = replace(raid, members=frozenset({"3@1", "5@2"}))
    defend = replace(reinforced, objective=Objective.INTERCEPT)
    choices = Mock(
        side_effect=[(choice, None) for choice in [SCOUT, raid, reinforced, defend, None]]
    )
    move = data.Gesture(command="MOVE", shift=False, destinations={3: (500, 300)})
    execution = Mock()
    execution.predict.side_effect = [(move,), (), ()]
    steps = replay(
        monkeypatch, dict.fromkeys(range(10, 15), army), choices, execution, busy=frozenset({"5@2"})
    )
    assert [s.change for s in steps] == ["launch", "redirect", "reinforce", "redirect", "release"]
    assert [s.orders for s in steps] == [(move,), (), (), None, ()]
    assert steps[0].other_jobs == {"5@2"}
    assert steps[2].other_jobs == set()
    assert steps[2].placement == {"7@1"}
    assert steps[-1].placement == army.units.keys()
    scenes = [call.args[0] for call in execution.predict.call_args_list]
    assert [s.members for s in scenes] == [{3}, {3}, {3, 5}]
    assert scenes[0].assignment.area == (1536, 512)


def test_lost_units_do_not_return_under_the_same_engine_id(monkeypatch):
    launch = replace(SCOUT, members=frozenset({"3@1", "5@2"}))
    views = {10: view("3@1", "5@2"), 12: view("3@11", "5@2"), 14: view("3@11")}
    choices = Mock(
        side_effect=lambda state: (launch if "3@1" in state.view.units else state.current, None)
    )
    execution = Mock()
    execution.predict.return_value = ()
    start, keep, gone = replay(monkeypatch, views, choices, execution)
    assert start.assignment.members == launch.members
    assert keep.assignment.members == {"5@2"}
    assert keep.placement == {"3@11"}
    assert gone.assignment is None
    assert gone.placement == {"3@11"}
    assert execution.predict.call_count == 2


def test_reject_orders_to_unassigned_units(monkeypatch):
    execution = Mock()
    execution.predict.return_value = (
        data.Gesture(command="MOVE", shift=True, destinations={5: (0, 0)}),
    )
    with pytest.raises(ValueError, match="outside the assigned"):
        replay(monkeypatch, {10: view("3@1", "5@2")}, Mock(return_value=(SCOUT, None)), execution)


def test_real_models_pass_only_the_selected_ground_group(monkeypatch):
    model = RaidGeneral()
    with torch.no_grad():
        model.choice.weight.zero_()
        model.choice.bias.zero_()
        model.choice.bias[2] = 1
        model.member[-1].weight.zero_()
        model.member[-1].bias.fill_(1)
    execution = Execution(assigned=True)
    idle, launch = replay(monkeypatch, {1: view(), 10: view("3@1")}, model, execution)
    assert idle.change == "wait"
    assert launch.assignment.members == {"3@1"}
    assert launch.orders is not None


def test_saved_scenes_skip_player_answers(monkeypatch):
    if not (data.army.dataset_dir() / "games.parquet").exists():
        pytest.skip("Set REASON8_DATA_DIR to the reviewed games cache")
    assignments = [
        data.Assignment(
            match=10272391,
            team=8,
            frame=frame,
            area=None,
            objective="scout and raid",
            members=("21328@2844", "29148@3342", "7387@3088"),
        )
        for frame in (4054, 5435)
    ]
    examples = data.read_game(assignments)
    assert all(e.gestures for e in examples)
    monkeypatch.setattr(data.orders, "replay_commands", Mock(side_effect=AssertionError))
    assert data.read_scenes(assignments) == [e.scene for e in examples]
