"""The steps of ``reason8 context rebuild`` as the workflow asks them (`reason8.workflow.steps`).

Each declaration names the inputs of the record the rebuild writes for the step
(``rebuild.json``) and takes their fingerprints from the rebuild's own functions, so the
two keep one set of names. They are here, not in `reason8.context`, because every file the
rebuild's records hash there is an input of the tables already built: a declaration added
there would make them all out of date.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from reason8.analysis import army as army_analysis
from reason8.context import inputs_and_answers, rebuild
from reason8.context import table as decision_table
from reason8.context.sample import description_path
from reason8.game.maps import map_list_path
from reason8.openings import clean
from reason8.openings import dataset as openings
from reason8.paths import REPO_ROOT, data_dir
from reason8.replays import tables as replay_tables
from reason8.workflow.records import Action, Decision
from reason8.workflow.steps import Step

_CODE = ("its code in reason8/",)
#: The names of the steps `declared` gives, in the order the rebuild runs them.
REBUILD_STEPS = ("decisions", "policy", "policy samples", "army", "army samples")
#: The steps `context rebuild --only policy` runs.
POLICY_STEPS = ("decisions", "policy", "policy samples")


def declared(args: argparse.Namespace, sample: pl.DataFrame) -> list[Step]:
    """The rebuild's steps, in the order it runs them, for its options `args` and the games
    of `sample`. One ``context rebuild`` makes them all and writes their records."""
    outputs = rebuild.names(args.suffix)
    games = clean.dataset_dir() / clean.GAMES_FILE
    players = clean.dataset_dir() / clean.PLAYERS_FILE
    classes = clean.default_unit_classes()
    run = command(args)
    return [
        Step(
            name="decisions",
            title="decision table",
            command=run,
            writes=(outputs["decisions"],),
            after=("clean games",),
            keeps_record=True,
            reads={
                "code": _CODE,
                "dependencies": (REPO_ROOT / "uv.lock",),
                "sample": (args.sample, description_path(args.sample)),
                "definition": (args.inputs or inputs_and_answers.default_path(),),
                "openings": (openings.dataset_dir(),),
                "state": (args.state_dir,),
                "replays": (replay_tables.tables_dir(),),
                "maps": (map_list_path(),),
                "packages": (data_dir() / "bar",),
            },
            fingerprints=lambda: rebuild.decision_inputs(args, sample),
        ),
        Step(
            name="policy",
            title="policy table",
            command=run,
            writes=(outputs["policy"],),
            after=("decisions",),
            keeps_record=True,
            reads={
                "code": _CODE,
                "decisions": (outputs["decisions"],),
                "state": (args.state_dir,),
                "maps": (data_dir() / "bar" / "maps",),
            },
            fingerprints=lambda: rebuild.policy_inputs(
                outputs["decisions"], args.state_dir, sample
            ),
        ),
        Step(
            name="policy samples",
            command=run,
            writes=(outputs["policy samples"],),
            after=("policy",),
            keeps_record=True,
            reads={"code": _CODE, "table": (outputs["policy"],), "selection": (games, players)},
            fingerprints=lambda: rebuild.sample_inputs("policy samples", outputs["policy"]),
        ),
        Step(
            name="army",
            title="army table",
            command=run,
            writes=(outputs["army"],),
            after=("policy",),
            keeps_record=True,
            reads={
                "code": _CODE,
                "classes": (classes,),
                "policy": (outputs["policy"],),
                "games": (games,),
                "state": (decision_table.state_dir(),),
            },
            fingerprints=lambda: rebuild.army_inputs(outputs["policy"], classes),
            in_the_way=lambda: _classes_problem(outputs),
        ),
        Step(
            name="army samples",
            command=run,
            writes=(outputs["army samples"],),
            after=("army",),
            keeps_record=True,
            reads={"code": _CODE, "table": (outputs["army"],), "selection": (games,)},
            fingerprints=lambda: rebuild.sample_inputs("army samples", outputs["army"]),
        ),
    ]


def command(args: argparse.Namespace) -> tuple[str, ...]:
    """The ``context rebuild`` that makes the steps for the options `args`."""
    options = [
        f"--memory={args.memory}",
        f"--workers={args.workers}",
        f"--sample={args.sample.absolute()}",
        f"--state-dir={args.state_dir.absolute()}",
        f"--suffix={args.suffix}",
    ]
    if args.inputs is not None:
        options.append(f"--inputs={args.inputs.absolute()}")
    if args.only is not None:
        options.append(f"--only={args.only}")
    return ("context", "rebuild", *options)


def _classes_problem(outputs: dict[str, Path]) -> Decision | None:
    """What stops the army table at its unit classes, which the rebuild prepares before it
    compares the table's record (`reason8.analysis.army.prepare_classes`)."""
    classes = clean.default_unit_classes()
    if classes.is_file():
        try:
            army_analysis.check_classes(classes, outputs["policy"])
        except ValueError as error:
            return Decision(Action.REFUSE, str(error))
        return None
    if (classes.parent / "parts").is_dir():
        return Decision(
            Action.REFUSE, f"{classes.parent / 'parts'}: move the old analysis parts aside"
        )
    army = outputs["army"]
    if any(path.exists() for path in (army, army.with_name(army.name + ".building"))):
        return Decision(
            Action.REFUSE,
            f"{classes} is missing, so the record cannot be compared: make it with "
            f"reason8 analysis army --classes-only --policy {outputs['policy']}",
        )
    return None
