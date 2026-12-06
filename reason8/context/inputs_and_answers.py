"""The definition of the inputs and answers the models of the decision table share.

The neural policy and the army model read one vector of the decision table's inputs, and
the policy chooses among one list of answers. One file in the data directory defines both
(``models/whole_game/inputs_and_answers_v2.json``, format ``reason8.inputs-and-answers/1``,
``docs/reference/context-dataset.md``):

- **the answers**, in order, the unknown answer last: what an answer's index means in the
  samples, the policy's file and the library;
- **the inputs**, in order: each one's name, group and kind, and for a name the
  categories in the order of their codes. The unit roles whose counts the vector holds
  (its ``own_done_<role>`` inputs) are also the roles the decision table keeps
  (`roles`);
- **the builders**: per builder type its kind, whether it moves, its build power and the
  answers it can give, from the newest game version that has it;
- **the skill quantiles** of the training rows: the bot plays with the 0.9 quantile when
  no skill is chosen.

Its values were measured on the decision table ``context_v3`` and its 1,200 training
games (``measured_on``). It is the source of truth for every model trained on that
table's vector: a table with another vector needs a definition of its own, measured on
it, and new samples. Every value is an aggregate over many players and games; the file
stays in the data directory: nothing names a player or a game.
"""

from __future__ import annotations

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
