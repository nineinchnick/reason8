"""The definition of the inputs and answers the models share (no data needed)."""

import json
import math

import pytest

from reason8.context import inputs_and_answers

DEFINITION = {
    "format": "reason8.inputs-and-answers/1",
    "name": "inputs_and_answers_v9",
    "measured_on": {"decision_table": "context_v9", "training_rows": {"games": 2}},
    "answers": ["armmex", "assist", "<unknown>"],
    "unknown": "<unknown>",
    "inputs": [
        {"name": "faction", "group": "history", "type": "categorical", "categories": ["A", "C"]},
        {"name": "own_done_mex", "group": "own_units", "type": "numeric"},
        {"name": "own_done_lab", "group": "own_units", "type": "numeric"},
        {"name": "skill", "group": "skill", "type": "numeric"},
    ],
    "builders": {
        "armcom": {"kind": "commander", "moves": True, "build_power": 300.0, "answers": [0, 1]}
    },
    "skill_quantiles": {"0.5": 28.9, "0.9": 45.5},
}


def test_load(tmp_path):
    path = tmp_path / "inputs_and_answers_v9.json"
    path.write_text(json.dumps(DEFINITION))
    found = inputs_and_answers.load(path)
    assert found.name == "inputs_and_answers_v9"
    assert found.answers == DEFINITION["answers"] and found.unknown == "<unknown>"
    assert found.names == ["faction", "own_done_mex", "own_done_lab", "skill"]
    assert found.roles == ["mex", "lab"]  # in the vector's order
    assert found.builders["armcom"]["build_power"] == 300.0
    assert found.skill_quantiles == {"0.5": 28.9, "0.9": 45.5}


def test_encode():
    found = inputs_and_answers.from_document(DEFINITION)
    row = found.encode({"faction": "C", "own_done_mex": 2, "skill": True})
    assert row[0] == 1.0 and row[1] == 2.0 and row[3] == 1.0
    assert math.isnan(row[2])  # absent
    assert math.isnan(found.encode({"faction": "Legion"})[0])  # not a category


def test_only_its_own_format():
    with pytest.raises(ValueError, match="not an inputs and answers file"):
        inputs_and_answers.from_document({**DEFINITION, "format": "other"})
