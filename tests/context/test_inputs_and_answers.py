"""The definition of the inputs and answers the models share (no data needed)."""

import json
import math

import pytest

from reason8.context import inputs_and_answers

TREES = {
    "format": "reason8.builder-trees/1",
    "name": "builder_v9",
    "answers": ["armmex", "assist", "<unknown>"],
    "features": [
        {"name": "faction", "group": "history", "type": "categorical", "categories": ["A", "C"]},
        {"name": "own_done_mex", "group": "own_units", "type": "numeric"},
        {"name": "own_done_lab", "group": "own_units", "type": "numeric"},
        {"name": "skill", "group": "skill", "type": "numeric"},
    ],
    "classes": [{"answers": [0], "weights": [1.0]}],
    "base_score": [0.5],
    "trees": [{"class": 0, "feature": [-1]}],
    "builders": {
        "armcom": {"kind": "commander", "moves": True, "build_power": 300.0, "answers": [0, 1]}
    },
    "choice": {"threshold": 0.1, "unknown": "<unknown>"},
    "training": {
        "rows": {"train": 10, "games": 2},
        "skill_quantiles": {"0.5": 28.9, "0.9": 45.5},
        "mask_game_version": "Some Game 1",
        "dataset": {"name": "context_v9", "built_at": "2026-01-01T00:00:00+00:00"},
    },
}


def test_written_from_the_trees_file(tmp_path):
    trees = tmp_path / "builder_v9.json"
    trees.write_text(json.dumps(TREES))
    out = tmp_path / "models" / "inputs_and_answers_v9.json"
    document = inputs_and_answers.write(trees, out)
    assert "trees" not in document and "classes" not in document
    found = inputs_and_answers.load(out)
    assert found.name == "inputs_and_answers_v9"
    assert found.answers == TREES["answers"] and found.unknown == "<unknown>"
    assert found.names == ["faction", "own_done_mex", "own_done_lab", "skill"]
    assert found.roles == ["mex", "lab"]  # in the vector's order
    assert found.builders["armcom"]["build_power"] == 300.0
    assert found.skill_quantiles == {"0.5": 28.9, "0.9": 45.5}
    assert document["measured_on"]["decision_table"] == "context_v9"


def test_encode():
    found = inputs_and_answers.from_document(inputs_and_answers.from_trees(TREES))
    row = found.encode({"faction": "C", "own_done_mex": 2, "skill": True})
    assert row[0] == 1.0 and row[1] == 2.0 and row[3] == 1.0
    assert math.isnan(row[2])  # absent
    assert math.isnan(found.encode({"faction": "Legion"})[0])  # not a category


def test_only_its_own_format():
    with pytest.raises(ValueError, match="not an inputs and answers file"):
        inputs_and_answers.from_document(TREES)
    with pytest.raises(ValueError, match="not a trees' file"):
        inputs_and_answers.from_trees({"format": "other"})
