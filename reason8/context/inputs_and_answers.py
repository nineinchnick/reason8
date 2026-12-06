"""The definition of the inputs and answers the models of the decision table share.

Usage::

    uv run reason8 context inputs-and-answers --from data/models/whole_game/builder_v2.json

The neural policy and the army model read one vector of the decision table's inputs, and
the policy chooses among one list of answers. This file defines both
(``reason8.inputs-and-answers/1``, ``docs/reference/context-dataset.md``):

- **the answers**, in order, the unknown answer last: what an answer's index means in the
  samples, the policy's file and the library;
- **the inputs**, in order: each one's name, group and kind, and for a name the
  categories in the order of their codes. The unit roles whose counts the vector holds
  (its ``own_done_<role>`` inputs) are also the roles the decision table keeps
  (`roles`);
- **the builders**: per builder type its kind, whether it moves, its build power and the
  answers it can give, from the newest game version that has it;
- **the skill quantiles** of the training rows the definition was measured on: the bot
  plays with the 0.9 quantile when no skill is chosen.

It was measured once, on the decision table ``context_v3``, by the gradient-boosted trees
the bot played first (``builder_v2``: answers seen often enough in 1,200 of its training
games, the inputs of their groups). Nothing here needs the trees: `write` takes the
definition out of their file, which stays in the data directory, so that the step can be
done again. A table
with another vector needs a new definition, measured on it, and new samples.

Every value is an aggregate over many players and games, and the file stays in the data
directory with the other models: nothing names a player or a game.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reason8.paths import data_dir

FORMAT = "reason8.inputs-and-answers/1"
NUMERIC = "numeric"
CATEGORICAL = "categorical"
NAME = "inputs_and_answers_v2"
#: Where the samples, the exports, the table's rebuild and `reason8 bot check` read it.
RELATIVE_PATH = Path("whole_game") / f"{NAME}.json"
ROLE_PREFIX = "own_done_"


def default_path() -> Path:
    return data_dir() / "models" / RELATIVE_PATH


@dataclass(frozen=True)
class Input:
    """One input of the vector, and how a value of it is encoded."""

    name: str
    group: str
    type: str  # NUMERIC or CATEGORICAL
    categories: tuple[str, ...] = ()

    def encode(self, value: Any) -> float:
        """The value as a 32-bit float: a name as the index of its category, anything
        unknown or absent as missing (NaN)."""
        if value is None:
            return math.nan
        if self.type == CATEGORICAL:
            try:
                return float(self.categories.index(str(value)))
            except ValueError:
                return math.nan
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        number = float(value)
        return math.nan if math.isnan(number) else float(np.float32(number))


@dataclass
class InputsAndAnswers:
    name: str
    answers: list[str]
    unknown: str
    inputs: list[Input]
    builders: dict[str, dict[str, Any]]  # builder type -> kind, moves, build power, answers
    skill_quantiles: dict[str, float]

    @property
    def names(self) -> list[str]:
        return [entry.name for entry in self.inputs]

    @property
    def roles(self) -> list[str]:
        """The unit roles whose counts the vector holds, in its order."""
        return [
            name.removeprefix(ROLE_PREFIX) for name in self.names if name.startswith(ROLE_PREFIX)
        ]

    def encode(self, values: Mapping[str, Any]) -> np.ndarray:
        """One decision's inputs, by name, as the vector (an absent input is missing)."""
        return np.array(
            [entry.encode(values.get(entry.name)) for entry in self.inputs], dtype=np.float32
        )


def from_document(document: Mapping[str, Any]) -> InputsAndAnswers:
    if document.get("format") != FORMAT:
        raise ValueError(f"not an inputs and answers file: format {document.get('format')!r}")
    return InputsAndAnswers(
        name=document["name"],
        answers=list(document["answers"]),
        unknown=document["unknown"],
        inputs=[
            Input(
                name=entry["name"],
                group=entry["group"],
                type=entry["type"],
                categories=tuple(entry.get("categories", ())),
            )
            for entry in document["inputs"]
        ],
        builders={
            unit: {**entry, "answers": list(entry["answers"])}
            for unit, entry in document["builders"].items()
        },
        skill_quantiles={
            str(key): float(value) for key, value in document["skill_quantiles"].items()
        },
    )


def load(path: Path | None = None) -> InputsAndAnswers:
    return from_document(json.loads((path or default_path()).read_text()))


def from_trees(trees: Mapping[str, Any], name: str = NAME) -> dict[str, Any]:
    """The definition in the file of the trees that measured it
    (``reason8.builder-trees/1``): everything but the trees themselves."""
    if trees.get("format") != "reason8.builder-trees/1":
        raise ValueError(f"not a trees' file: format {trees.get('format')!r}")
    training = trees["training"]
    dataset = training.get("dataset", {})
    return {
        "format": FORMAT,
        "name": name,
        "comment": (
            "Generated by `reason8 context inputs-and-answers` from the file of the trees "
            f"{trees['name']}, which measured it on the decision table "
            f"{dataset.get('name')}. Do not edit."
        ),
        "measured_on": {
            "trees": trees["name"],
            "decision_table": dataset.get("name"),
            "decision_table_built_at": dataset.get("built_at"),
            "training_rows": training.get("rows"),
            "builders_of_game": training.get("mask_game_version"),
        },
        "answers": list(trees["answers"]),
        "unknown": trees["choice"]["unknown"],
        "inputs": [dict(entry) for entry in trees["features"]],
        "builders": dict(trees["builders"]),
        "skill_quantiles": dict(training["skill_quantiles"]),
    }


def write(trees_file: Path, out: Path) -> dict[str, Any]:
    document = from_trees(json.loads(trees_file.read_text()), out.stem)
    from_document(document)  # it reads back
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=1) + "\n")
    return document


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--from",
        dest="trees",
        type=Path,
        default=None,
        help="the trees' file that measured it (default: <models>/whole_game/builder_v2.json)",
    )
    parser.add_argument("--out", type=Path, default=None, help=f"default: <models>/{RELATIVE_PATH}")


def run(args: argparse.Namespace) -> int:
    trees = args.trees or data_dir() / "models" / "whole_game" / "builder_v2.json"
    out = args.out or default_path()
    document = write(trees, out)
    print(
        f"{len(document['answers'])} answers, {len(document['inputs'])} inputs, "
        f"{len(document['builders'])} builder types -> {out}"
    )
    return 0
