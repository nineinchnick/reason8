"""The records the workflow writes around a command that keeps none of its own.

A record is a small file next to a step's output that says what the output was made from
(a hash of the step's code, of its settings and of each input) and which files it left
(their names, sizes and times). A step whose record still matches its inputs and its files
is not run again. ``context rebuild`` writes such records itself (``rebuild.json``); for
the steps whose command does not, the workflow writes ``workflow.json`` in the same shape:
it removes the old record before the command starts and writes the new one only after the
command succeeded, so a step stopped halfway has no record and runs again.

Clean games is the first such step: ``reason8 clean-games --state-only`` checks the games
of its table against the state of the re-simulated games again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from reason8.context.rebuild_cache import fingerprint, read_record, write_record
from reason8.openings import clean
from reason8.paths import REPO_ROOT
from reason8.workflow.records import Action, Decision

__all__ = ["Decision", "read_record"]

RECORD = "workflow.json"
#: The code of ``clean-games --state-only``, relative to the package.
CLEAN_GAMES_CODE = (
    "openings/clean.py",
    "openings/dataset.py",
    "openings/sql/clean_games/*.sql",
    "analysis/unit_classes.py",
    "headless/tables.py",
    "replays/tables.py",
    "replays/widgets.py",
    "paths.py",
)
_EVENTS = ".events.parquet"


def clean_games_output() -> Path:
    return clean.dataset_dir()


def clean_games_states(state_dir: Path, default: Path) -> list[Path]:
    """The state folders clean games checks, the given one first: the rebuild's games may
    come from another folder than the army table's, which always reads the default one."""
    if state_dir.resolve() == default.resolve():
        return [state_dir]
    return [state_dir, default]


def clean_games_command(states: list[Path]) -> list[str]:
    """The arguments of ``reason8`` that check the clean games again."""
    return [
        "clean-games",
        "--state-only",
        *(part for path in states for part in ("--state", str(path))),
    ]


def clean_games_inputs(states: list[Path]) -> dict[str, str]:
    """What clean games is made from: its code, its settings, the unit classes and the
    events tables of the re-simulated games, in which it finds takeovers. The replays'
    signals come from its own table, whose files its record holds."""
    package = Path(clean.__file__).parents[1]
    return {
        "code": fingerprint(
            (path for pattern in CLEAN_GAMES_CODE for path in package.glob(pattern)),
            contents=True,
            base=package,
        ),
        "dependencies": fingerprint([REPO_ROOT / "uv.lock"], contents=True, base=REPO_ROOT),
        "settings": json.dumps({"states": [str(path.absolute()) for path in states]}),
        "classes": fingerprint([clean.default_unit_classes()], contents=True),
        "state": fingerprint(path for directory in states for path in _events_tables(directory)),
    }


def decide_clean_games(output: Path, inputs: dict[str, str]) -> Decision:
    """Whether clean games is reused, runs or waits, and why."""
    if not (output / clean.GAMES_FILE).is_file():
        return Decision(
            Action.REFUSE,
            f"no table in {output}: build it once with `reason8 clean-games`, which needs "
            "the opening dataset and the parsed replays",
        )
    classes = clean.default_unit_classes()
    if not classes.is_file():
        # the rebuild makes the classes from the policy table, after which this step runs
        return Decision(
            Action.LEFT_OUT,
            f"waits for {classes.parent.name}/{classes.name}, which the rebuild makes; "
            "the next run checks the games",
        )
    if not (output / RECORD).is_file():
        return Decision(Action.RUN, f"no {RECORD} yet")
    try:
        saved = read_record(output / RECORD)
    except ValueError:
        return Decision(Action.RUN, f"unreadable {RECORD}")
    previous = saved.get("inputs")
    if not isinstance(previous, dict):
        return Decision(Action.RUN, f"no inputs in {RECORD}")
    if previous != inputs:
        changed = sorted(
            name
            for name in inputs.keys() | previous.keys()
            if previous.get(name) != inputs.get(name)
        )
        return Decision(Action.RUN, f"changed inputs ({', '.join(changed)})")
    if saved.get("files") != output_files(output):
        return Decision(Action.RUN, "missing or changed output files")
    return Decision(Action.REUSE, "its record matches")


def forget(output: Path) -> None:
    """Removes the record before the command starts, so a stop halfway leaves none."""
    (output / RECORD).unlink(missing_ok=True)


def remember(output: Path, inputs: dict[str, str]) -> None:
    """Writes the record after the command succeeded: the inputs taken before it started,
    and the files it left. The record is renamed into place, so it is never half written."""
    write_record(output / RECORD, {"inputs": inputs, "files": output_files(output)})


def output_files(directory: Path) -> str:
    """The names, sizes and times of a step's files, its record left out."""
    paths = (path for path in directory.rglob("*") if path.is_file() and path.name != RECORD)
    return fingerprint(paths, base=directory)


def _events_tables(directory: Path) -> list[Path]:
    """The events tables of the games in a state folder, by listing its day folders: a
    pattern search over thousands of games takes seconds."""
    found = []
    try:
        days = [entry.path for entry in os.scandir(directory) if entry.is_dir()]
    except FileNotFoundError:
        return found
    for day in days:
        with os.scandir(day) as entries:
            found.extend(Path(entry.path) for entry in entries if entry.name.endswith(_EVENTS))
    return found
