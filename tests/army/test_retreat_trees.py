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
