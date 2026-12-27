import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from reason8.army import general
from reason8.bot import general_bias, general_inputs

BUNDLE = Path(__file__).resolve().parents[1] / "models" / "army_general_push"
ARMY, TOWERS, WRECKS = "enemy_army", "enemy_remembered_buildings_towers", "wreck_metal"
ANTIAIR = "enemy_remembered_buildings_antiair"
OWN_ARMY, OWN_TOWERS = "own army", "own towers against the enemy's"
OWN_ANTIAIR = "own anti-air against the enemy's"
SPREAD = 4.0


def team(moments: int = 150, facts: dict[str, float] | None = None, **channels) -> dict:
    """One team's sums: `channels` as the library's and the queries' totals, `facts` as the
    mean difference of each."""
    means = [(facts or {}).get(name, 0.0) for name in general_bias.FACTS]
    return {
        "moments": moments,
        "channels": {name: list(sums) for name, sums in channels.items()},
        "facts": [mean * moments for mean in means],
    }


def errors_of(*teams: dict) -> list[str]:
    return general_bias.errors(general_bias.over_game(teams))


def test_every_limit_names_a_channel_or_a_fact_that_is_judged():
    assert set(general_bias.CHANNEL_LIMITS) <= set(general_bias.CHANNELS)
    assert set(general_bias.FACT_LIMITS) <= set(general_bias.FACTS)
    assert len(set(general_bias.FACTS)) == 28


@pytest.mark.parametrize(
    ("name", "library", "fails"),
    [
        pytest.param(ARMY, 1020, False, id="2% more army"),
        pytest.param(ARMY, 1025.01, True, id="a little more than 2.5% more army"),
        pytest.param(ARMY, 1030, True, id="3% more army"),
        pytest.param(ARMY, 970, True, id="3% less army"),
        pytest.param(TOWERS, 970, True, id="towers shown as walls count as towers"),
        pytest.param(ANTIAIR, 700, False, id="cloaked anti-air forgotten"),
        pytest.param(ANTIAIR, 1030, True, id="more anti-air than there is"),
        pytest.param(ANTIAIR, 450, True, id="hardly half the anti-air"),
        pytest.param(WRECKS, 1040, False, id="wrecks reclaimed since the export wrote them"),
        pytest.param(WRECKS, 940, True, id="6% fewer wrecks"),
        pytest.param(ARMY, float("nan"), True, id="no number"),
    ],
)
def test_a_channel_fails_when_its_total_leans_beyond_its_limit(name, library, fails):
    errors = errors_of(team(**{name: (library, 1000)}), team(**{ARMY: (0, 0)}))
    assert [name in error for error in errors] == [True] * fails


def test_what_differs_both_ways_between_the_teams_does_not_lean():
    assert errors_of(team(**{ARMY: (1200, 1000)}), team(**{ARMY: (800, 1000)})) == []


def test_a_channel_the_queries_leave_empty_is_left_to_the_other_checks():
    found = general_bias.over_game([team(300, **{ARMY: (5, 0)})])
    assert found["channels"] == {}


@pytest.mark.parametrize(
    ("name", "lean", "fails"),
    [
        (OWN_ARMY, 0.029, False),
        (OWN_ARMY, 0.03001, True),
        (OWN_ARMY, 0.031, True),
        (OWN_ARMY, -0.031, True),
        (OWN_TOWERS, 0.031, True),
        (OWN_ANTIAIR, 0.19, False),
        (OWN_ANTIAIR, 0.21, True),
        (OWN_ANTIAIR, -0.031, True),
        (OWN_ARMY, float("nan"), True),
    ],
)
def test_a_fact_fails_when_it_leans_beyond_its_limit(name, lean, fails):
    errors = errors_of(team(facts={name: lean}), team(facts={name: lean}))
    assert [f"the fact '{name}'" in error for error in errors] == [True] * fails


def test_a_short_game_is_not_judged_and_says_so():
    found = general_bias.over_game([team(199, **{ARMY: (2000, 1000)})])
    assert general_bias.errors(found) == []
    (note,) = general_bias.notes(found, with_network=True)
    assert "199 team-moments are fewer than 200" in note
    assert errors_of(team(200, **{ARMY: (2000, 1000)}))


def test_a_network_without_facts_is_judged_by_its_channels():
    plain = team(300, **{ARMY: (2000, 1000)}) | {"facts": None}
    found = general_bias.over_game([plain])
    assert found["facts"] is None
    assert len(general_bias.errors(found)) == 1
    (without_facts,) = general_bias.notes(found, with_network=True)
    assert "the network's file scales no 28 facts by m.std" in without_facts
    (without_folder,) = general_bias.notes(found, with_network=False)
    assert "they take the general's folder (--general)" in without_folder


def network_file(folder, *, facts: bool) -> None:
    """A network whose facts are each the sum of ``inputs`` less one, over `SPREAD`, before
    a last node that needs what the facts do not."""
    count = len(general_bias.FACTS)
    spread = general_bias.FACTS_SPREAD if facts else "other"
    values = {
        "all": np.array([1, 2, 3], np.int64),
        "one_each": np.ones((1, count), np.float32),
        "m.mean": np.ones(count, np.float32),
        spread: np.full(count, SPREAD, np.float32),
    }
    nodes = [
        helper.make_node("ReduceSum", ["inputs", "all"], ["sum"], keepdims=0),
        helper.make_node("Unsqueeze", ["sum", "last"], ["column"]),
        helper.make_node("Mul", ["column", "one_each"], ["wide"]),
        helper.make_node("Sub", ["wide", "m.mean"], ["centred"]),
        helper.make_node("Div", ["centred", spread], ["scaled"]),
        helper.make_node("Mul", ["scaled", "on_map"], ["answer"]),
    ]
    values["last"] = np.array([1], np.int64)
    shape = (1, len(general.CHANNELS), general.SIDE, general.SIDE)
    graph = helper.make_graph(
        nodes,
        "general",
        [
            helper.make_tensor_value_info("inputs", TensorProto.FLOAT, shape),
            helper.make_tensor_value_info("on_map", TensorProto.FLOAT, (1, 1)),
        ],
        [helper.make_tensor_value_info("answer", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(value, name) for name, value in values.items()],
    )
    opsets = [helper.make_opsetid("", 18)]
    onnx.save(helper.make_model(graph, opset_imports=opsets), folder / "general.onnx")
    (folder / "manifest.json").write_text(json.dumps({"general": {"file": "general.onnx"}}))


def test_the_facts_come_from_the_networks_own_file(tmp_path):
    network_file(tmp_path, facts=True)
    network = general_bias.load_facts(tmp_path)
    mine = np.zeros((2, len(general.CHANNELS), general.CELLS), np.float32)
    theirs = mine.copy()
    mine[0, 3, 7], theirs[1, 5, 9] = 8.0, 2.0
    apart = general_bias.facts_apart(network, mine, theirs)
    assert apart == [(8.0 - 2.0) / SPREAD] * len(general_bias.FACTS)


def test_a_network_without_facts_has_none(tmp_path):
    network_file(tmp_path, facts=False)
    assert general_bias.load_facts(tmp_path) is None


@pytest.mark.parametrize("content", [b"not a network", None])
def test_a_damaged_network_is_a_problem_of_the_folder(tmp_path, content):
    shutil.copytree(BUNDLE, tmp_path, dirs_exist_ok=True)
    assert general_inputs.bundle_problem(tmp_path) is None
    if content is None:
        (tmp_path / "general.onnx").unlink()
    else:
        (tmp_path / "general.onnx").write_bytes(content)
    assert "general.onnx: cannot be read" in general_inputs.bundle_problem(tmp_path)


def test_a_lean_the_cells_limit_lets_pass_is_an_error():
    """A tenth less of every enemy army, in a channel whose cells may differ by 80%."""
    assert ARMY in general_inputs.SAMPLED
    found = {ARMY: {"moments": 200, "difference_share": 0.10}}
    assert general_inputs.beyond_tolerance(found, 200) == []
    assert errors_of(team(200, **{ARMY: (900, 1000)}))
