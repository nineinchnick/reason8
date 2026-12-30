"""The learned retreat's trees as the library reads them (`reason8.army.retreat_trees`)."""

import copy
import math

import numpy as np
import pytest

from reason8.army import retreat_trees

LAST_INPUT = len(retreat_trees.INPUTS) - 1
#: A split on the first input, whose right side splits on the last.
TREE = {
    "feature": [0, -1, LAST_INPUT, -1, -1],
    "threshold": [50.0, 0.0, 1.0, 0.0, 0.0],
    "left": [1, -1, 3, -1, -1],
    "right": [2, -1, 4, -1, -1],
    "default_left": [True, False, False, False, False],
    "leaf": [0.0, 1.0, 0.0, 2.0, 4.0],
}
DOCUMENT = {
    "format": retreat_trees.TREES_FORMAT,
    "objective": retreat_trees.OBJECTIVE,
    "inputs": list(retreat_trees.INPUTS),
    "base_margin": 0.5,
    "trees": [TREE, copy.deepcopy(TREE)],
}
ROWS = np.zeros((4, len(retreat_trees.INPUTS)))
ROWS[:, 0] = 20.0, math.nan, 80.0, 80.0
ROWS[:, LAST_INPUT] = 0.0, 0.0, 0.0, math.nan


def test_the_margins_are_the_sums_of_the_leaves_each_row_reaches():
    margins = retreat_trees.tree_margins(DOCUMENT, ROWS)
    np.testing.assert_array_equal(margins, np.array([2.5, 2.5, 4.5, 8.5], np.float32))


@pytest.mark.parametrize(
    ("field", "node", "value", "problem"),
    [
        pytest.param("left", 0, 0, "node 0 leads to the nodes 0 and 2", id="a split to itself"),
        pytest.param("right", 2, 0, "node 2 leads to the nodes 3 and 0", id="back to its parent"),
        pytest.param("right", 2, 5, "node 2 leads to the nodes 3 and 5", id="past the last node"),
        pytest.param("left", 0, -1, "node 0 leads to the nodes -1 and 2", id="to no node"),
        pytest.param("left", 0, True, "node 0 does not say where", id="to a node of no number"),
        pytest.param("default_left", 0, 1, "node 0 does not say where", id="no default side"),
        pytest.param("feature", 2, 20, "node 2 splits on the input 20 of 20", id="unknown input"),
        pytest.param("threshold", 0, math.nan, "node 0 has a threshold", id="no threshold"),
        pytest.param("leaf", 1, 1e39, "node 1 has a threshold or a leaf", id="over single range"),
        pytest.param("leaf", 1, True, "node 1 has a threshold or a leaf", id="a leaf of no number"),
    ],
)
def test_a_tree_the_library_would_refuse_is_not_evaluated(field, node, value, problem):
    document = copy.deepcopy(DOCUMENT)
    document["trees"][1][field][node] = value
    with pytest.raises(ValueError, match=f"tree 1: {problem}"):
        retreat_trees.tree_margins(document, ROWS)


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"format": "reason8.army-trees/2"}, "not a reason8.army-trees/1 file"),
        ({"objective": "reg:squarederror"}, "objective is 'reg:squarederror'"),
        ({"inputs": list(retreat_trees.INPUTS)[::-1]}, "read other inputs"),
        ({"base_margin": math.inf}, "base margin is inf"),
        ({"base_margin": math.nan}, "base margin is nan"),
        ({"base_margin": 10**400}, "base margin is 1000"),
        ({"base_margin": None}, "base margin is None"),
        ({"trees": []}, "there are no trees"),
        ({"trees": [[]]}, "tree 0: not a list for each of feature"),
        ({"trees": [dict.fromkeys(TREE, [])]}, "tree 0: its lists are empty"),
        ({"trees": [TREE | {"leaf": [0.0]}]}, "tree 0: its lists are empty or of different"),
    ],
)
def test_a_document_the_library_would_refuse_is_not_evaluated(changes, problem):
    with pytest.raises(ValueError, match=problem):
        retreat_trees.tree_margins(DOCUMENT | changes, ROWS)


def test_fight_checks_freeze_separate_cuts_and_exclude_whole_pullbacks():
    import polars as pl

    from tools.learned_retreat_fights import evaluate

    tree = copy.deepcopy(TREE)
    tree["threshold"][2] = 9
    tree["leaf"] = [0, -4, 0, 0, 1]
    document = DOCUMENT | {"name": "builders", "base_margin": 0, "trees": [tree]}
    rows = pl.DataFrame(
        {
            "split": ["validation"] * 5 + ["test"],
            "map": "Map",
            "game": [1] * 5 + [2],
            "frame": [30, 60, 30, 30, 60, 30],
            "unit_id": 2,
            "episode": [1, 1, 1, 2, 2, 1],
            "from_frame": [0, 0, 20, 20, 20, 0],
            "death_frame": [70, 70, None, 90, 90, 330],
            "position_10s": False,
            "order_10s": [False] * 4 + [True, False],
            "health_pct": [90, 70, 30, 70, 70, 30],
        }
    ).with_columns(pl.lit(0).alias(key) for key in retreat_trees.INPUTS if key != "health_pct")
    hits = pl.concat(
        [
            rows.with_columns(pl.lit(role).alias("class"), class_index=index)
            for index, role in enumerate(("ground", "rezbot", "air"), 8)
        ]
    )
    cuts, report = evaluate(document, hits, risk_frames=600)
    assert cuts == {"ground": 0.5, "rezbot": 0.7}
    ground = [r for r in report if r["class"] == "ground" and r["model"] == "builders" and r["map"]]
    test, validation = ground
    assert (validation["fights"], validation["fatal"], validation["caught"]) == (2, 1, 1)
    assert validation["false_alarms"] == validation["warning_5s"] == 0
    assert test["cut"] == 0.5 and test["caught"] == 0
    with pytest.raises(ValueError, match="Wrong retreat model"):
        evaluate(document | {"name": "commander"}, hits, risk_frames=600)


@pytest.mark.parametrize(("margin", "expected"), [(-4, {}), (40, {"ground": 0.95})])
def test_worker_cut_requires_a_catch_and_stays_below_one(margin, expected):
    import polars as pl

    from tools.learned_retreat_fights import evaluate

    tree = TREE | {"leaf": [0, -4, 0, margin, margin]}
    document = DOCUMENT | {"name": "builders", "base_margin": 0, "trees": [tree]}
    rows = pl.DataFrame(
        {
            "split": "validation",
            "map": "Map",
            "class": "ground",
            "game": 1,
            "frame": 30,
            "unit_id": [1, 2],
            "episode": 1,
            "from_frame": 0,
            "death_frame": [300, None],
            "position_10s": False,
            "order_10s": False,
            "health_pct": [90, 30],
            **dict.fromkeys(retreat_trees.INPUTS[1:-1], 0),
            "class_index": 8,
        }
    )
    cuts, report = evaluate(document, rows, risk_frames=600)
    assert cuts == expected
    assert all(row["caught"] == 0 for row in report if row["model"] == "health")
    assert all(row["cut"] < 1 for row in report if row["model"] == "builders")


@pytest.mark.parametrize("cut", [True, 0, -0.5, 1.01, math.nan, math.inf])
def test_worker_bundle_rejects_bad_cuts_and_mismatched_models(cut):
    models = {k: DOCUMENT | {"name": k} for k in ("commander", "builders")}
    trees = DOCUMENT | {"workers": models}
    worker = {"role": "ground", "metal": 50, "range": 0, "health": 100, "speed": 50}
    classes = {"ck": {**worker, "class": "builder"}}
    units = {"units": {}, "workers": {"ck": worker}}
    settings = {
        "format": retreat_trees.WORKERS_FORMAT,
        "models": retreat_trees.WORKER_MODELS,
        "cuts": {"ground": cut},
    }
    entry = {"inputs": list(retreat_trees.INPUTS), "workers": settings}
    with pytest.raises(ValueError, match="worker retreat cuts"):
        retreat_trees.check_workers(entry, trees, units, classes)
    settings["cuts"]["ground"] = 1
    retreat_trees.check_workers(entry, trees, units, classes)
    models["builders"] = models["commander"]
    with pytest.raises(ValueError, match="Wrong worker retreat model"):
        retreat_trees.check_workers(entry, trees, units, classes)
