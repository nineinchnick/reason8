"""Clean games as a tracked step of the workflow (`reason8.workflow.steps`).

``reason8 clean-games --state-only`` checks the games of the clean games table against the
state of the re-simulated games again. It writes no record of its own, so the workflow
writes one around it. No record of a table hashes this file: it declares the step without
being part of what the step is made from.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from reason8.context.rebuild_cache import fingerprint
from reason8.openings import clean
from reason8.paths import REPO_ROOT
from reason8.workflow import lock_changes
from reason8.workflow.records import Action, Decision
from reason8.workflow.steps import Step

#: The code of ``clean-games --state-only``, relative to the package.
CODE = (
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


def declared(state_dir: Path, default: Path) -> Step:
    """The step for the games of `state_dir`, and of the folder the army table reads,
    `default`, when that is another one."""
    states = _states(state_dir, default)
    output = clean.dataset_dir()
    return Step(
        name="clean games",
        command=(
            "clean-games",
            "--state-only",
            *(part for path in states for part in ("--state", str(path))),
        ),
        writes=(output,),
        # `clean.write` builds the table beside it and renames it in
        building_in=output.with_name(output.name + ".building"),
        reads={
            "code": ("its code in reason8/",),
            "dependencies": (REPO_ROOT / "uv.lock",),
            "settings": tuple(f"--state {path}" for path in states),
            "classes": (clean.default_unit_classes(),),
            "state": tuple(states),
        },
        fingerprints=lambda: _inputs(states),
        still_the_same={"dependencies": lock_changes.only_gained_packages},
        in_the_way=lambda: _in_the_way(output),
    )


def _states(state_dir: Path, default: Path) -> list[Path]:
    """The state folders clean games checks, the given one first: the rebuild's games may
    come from another folder than the army table's, which always reads the default one."""
    if state_dir.resolve() == default.resolve():
        return [state_dir]
    return [state_dir, default]


def _inputs(states: list[Path]) -> dict[str, str]:
    """Its code, its settings, the unit classes and the events tables of the re-simulated
    games, in which it finds takeovers. The replays' signals come from its own table, whose
    files its record holds."""
    package = Path(clean.__file__).parents[1]
    return {
        "code": fingerprint(
            (path for pattern in CODE for path in package.glob(pattern)),
            contents=True,
            base=package,
        ),
        "dependencies": fingerprint([REPO_ROOT / "uv.lock"], contents=True, base=REPO_ROOT),
        "settings": json.dumps({"states": [str(path.absolute()) for path in states]}),
        "classes": fingerprint([clean.default_unit_classes()], contents=True),
        "state": fingerprint(path for directory in states for path in _events_tables(directory)),
    }


def _in_the_way(output: Path) -> Decision | None:
    for name in (clean.GAMES_FILE, clean.PLAYERS_FILE):
        if not (output / name).is_file():
            return Decision(
                Action.REFUSE,
                f"no {name} in {output}: build the table once with `reason8 clean-games`, "
                "which needs the opening dataset and the parsed replays",
            )
    classes = clean.default_unit_classes()
    if not classes.is_file():
        # the rebuild makes the classes from the policy table, after which this step runs
        return Decision(
            Action.LEFT_OUT,
            f"waits for {classes.parent.name}/{classes.name}, which the rebuild makes; "
            "the next run checks the games",
        )
    return None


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
