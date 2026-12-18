"""The steps of ``reason8 context rebuild`` as the workflow asks them (`reason8.workflow.steps`).

Each declaration names the inputs of the record the rebuild writes for the step
(``rebuild.json``) and takes their fingerprints from the rebuild's own functions, so the
two keep one set of names. They are here, not in `reason8.context`, because every file the
rebuild's records hash there is an input of the tables already built: a declaration added
there would make them all out of date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import polars as pl

from reason8.analysis import army as army_analysis
from reason8.army import samples as army_samples
from reason8.context import inputs_and_answers, rebuild
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import staged
from reason8.context.sample import description_path
from reason8.game.maps import map_list_path
from reason8.game.metal_spots import archive_name
from reason8.openings import clean
from reason8.openings import dataset as openings
from reason8.paths import REPO_ROOT, data_dir
from reason8.policy import samples as policy_samples
from reason8.policy.samples import WRITING
from reason8.replays import tables as replay_tables
from reason8.workflow import comparison, lock_changes, records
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
    definition = args.inputs or inputs_and_answers.default_path()
    numbering = _numbering_reads(args.numbering_from)
    return [
        Step(
            name="decisions",
            title="decision table",
            command=run,
            writes=(outputs["decisions"],),
            after=("clean games",),
            keeps_record=True,
            building_in=_building(outputs["decisions"]),
            on_unfinished_work=_parts_go_on,
            required_files=lambda _played: [
                *_decisions_need(definition),
                *(path for paths in numbering.values() for path in paths),
            ],
            reads={
                "code": _CODE,
                "dependencies": (REPO_ROOT / "uv.lock",),
                "sample": (args.sample, description_path(args.sample)),
                "definition": (definition,),
                "openings": (openings.dataset_dir(),),
                "state": (args.state_dir,),
                "replays": (replay_tables.tables_dir(),),
                "maps": (map_list_path(),),
                "packages": (data_dir() / "bar",),
                **numbering,
            },
            fingerprints=lambda: rebuild.decision_inputs(args, sample),
            # other games than those of the table are another table, of another --suffix
            arguments=("sample",),
            still_the_same={
                "dependencies": lock_changes.only_gained_packages,
                "code": comparison.same_rows("decisions", outputs["decisions"]),
            },
        ),
        Step(
            name="policy",
            title="policy table",
            command=run,
            writes=(outputs["policy"],),
            upstream={"decisions": "decisions"},
            keeps_record=True,
            building_in=_building(outputs["policy"]),
            on_unfinished_work=lambda work: records.chunks_go_on(
                work, _finished(work, "parts/part-*")
            ),
            required_files=_maps_of,
            reads={
                "code": _CODE,
                "decisions": (outputs["decisions"],),
                "state": (args.state_dir,),
                "maps": (data_dir() / "bar" / "maps",),
                **numbering,
            },
            fingerprints=lambda: rebuild.policy_inputs(
                outputs["decisions"], args.state_dir, sample, args.numbering_from
            ),
            still_the_same={"code": comparison.same_rows("policy", outputs["policy"])},
        ),
        Step(
            name="policy samples",
            command=run,
            writes=(outputs["policy samples"],),
            upstream={"table": "policy"},
            keeps_record=True,
            on_unfinished_work=_samples_go_on,
            in_the_way_after_record=lambda decision, decisions: _policy_samples_problem(
                outputs, decision, players=not _builds("clean games", decisions)
            ),
            required_files=lambda _played: [games, players],
            scratch=_saved_steps(outputs["policy samples"]),
            reads={
                "code": _CODE,
                "table": (outputs["policy"],),
                "selection": (games, players),
                "state": (args.state_dir,),
            },
            fingerprints=lambda: rebuild.policy_sample_inputs(outputs["policy"], args.state_dir),
        ),
        Step(
            name="army",
            title="army table",
            command=run,
            writes=(outputs["army"],),
            upstream={"policy": "policy"},
            keeps_record=True,
            building_in=_building(outputs["army"]),
            on_unfinished_work=lambda work: records.chunks_go_on(
                work, _finished(work, "parts/*"), _army_chunk_problem
            ),
            required_files=lambda _played: [games],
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
            upstream={"table": "army"},
            keeps_record=True,
            on_unfinished_work=_samples_go_on,
            in_the_way_after_record=lambda decision, _decisions: _targets_problem(
                outputs["army samples"], decision
            ),
            required_files=lambda _played: [games],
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
        "--replace",
    ]
    if args.inputs is not None:
        options.append(f"--inputs={args.inputs.absolute()}")
    if args.only is not None:
        options.append(f"--only={args.only}")
    if args.numbering_from is not None:
        options.append(f"--numbering-from={args.numbering_from.absolute()}")
    return ("context", "rebuild", *options)


def _numbering_reads(earlier: Path | None) -> dict[str, tuple[Path, ...]]:
    """The earlier sample folder's manifest, which the decision and policy tables read to
    number as it (`reason8.context.rebuild.numbering_record`); nothing without one, so that
    a build without it keeps its records as they were."""
    if earlier is None:
        return {}
    return {"numbering": (earlier / "manifest.json",)}


def _classes_problem(outputs: dict[str, Path]) -> Decision | None:
    """What stops the army table at its unit classes, which the rebuild prepares before it
    compares the table's record (`reason8.analysis.army.prepare_classes`)."""
    classes = clean.default_unit_classes()
    if classes.is_file():
        try:
            army_analysis.check_classes(classes, outputs["policy"], data_dir() / "bar")
        except ValueError as error:
            return Decision(Action.REFUSE, str(error))
        return None
    if (classes.parent / "parts").is_dir():
        return Decision(
            Action.REFUSE, f"{classes.parent / 'parts'}: move the old analysis parts aside"
        )
    army = outputs["army"]
    if any(path.exists() for path in (army, _building(army))):
        return Decision(
            Action.REFUSE,
            f"{classes} is missing, so the record cannot be compared: make it with "
            f"reason8 analysis army --classes-only --policy {outputs['policy']}",
        )
    return None


def _building(output: Path) -> Path:
    """Where a table is built: beside its output, renamed to it at the end. A sample step
    publishes one chunk at a time in its output."""
    return output.with_name(output.name + ".building")


def _written(cache: Path) -> Path:
    """The samples the rebuild goes on with: those it stages to replace `cache`, once begun."""
    found = staged(cache)
    return found if found.is_dir() else cache


def _saved_steps(cache: Path) -> Path:
    """Where the policy samples keep the steps they saved, until they are done."""
    return data_dir() / "scratch" / f"{cache.name}-steps"


def _builds(step: str, decisions: Mapping[str, Decision]) -> bool:
    return step in decisions and decisions[step].builds


def _parts_go_on(work: Path) -> Decision:
    # the decision table checks each part against its own record when it goes on
    parts = len(list(work.glob("parts/part-*.json")))
    return Decision(Action.RESUME, f"goes on from {parts} parts in {work.name}")


def _samples_go_on(work: Path) -> Decision:
    chunks = sorted(path for path in work.glob("*/part-*") if not path.name.endswith(WRITING))
    return records.chunks_go_on(work, chunks)


def _finished(work: Path, pattern: str) -> list[Path]:
    return sorted(path for path in work.glob(pattern) if not path.name.endswith(".tmp"))


def _army_chunk_problem(chunk: Path) -> str | None:
    if problem := _army_chunk_fault(chunk):
        return f"army chunk {chunk.name}: {problem}"
    return None


def _army_chunk_fault(chunk: Path) -> str | None:
    """What the rebuild finds wrong with a finished chunk of the army table: games that
    failed in it, or a file it cannot read the schema of."""
    try:
        failed = json.loads((chunk / "failed.json").read_text())
    except FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError:
        return "missing or invalid failed.json"
    if failed != []:
        return "games failed in it"
    for path in sorted(chunk.glob("*.parquet")):
        try:
            pl.read_parquet_schema(path)
        except (OSError, pl.exceptions.PolarsError) as error:
            return f"unreadable {path.name} ({type(error).__name__})"
    return None


def _decisions_need(definition: Path) -> list[Path]:
    source = openings.dataset_dir()
    return [
        definition,
        source / "manifest.json",
        *(source / f"{split}.parquet" for split, _ in openings.SPLITS),
        data_dir() / "bar",
    ]


def _maps_of(played: pl.DataFrame) -> list[Path]:
    """The map archives of the re-simulated games, which the policy table reads."""
    return [data_dir() / "bar" / "maps" / archive_name(name) for name in sorted(set(played["map"]))]


def _targets_problem(cache: Path, decision: Decision) -> str | None:
    if decision.action is Action.RUN:
        # a run starts the samples in a folder of their own
        return None
    held = army_samples.targets_of(_written(cache))
    wanted = army_samples.TARGETS[0]
    return None if held in (None, wanted) else f"holds the targets {held!r}"


def _policy_samples_problem(
    outputs: dict[str, Path], decision: Decision, *, players: bool
) -> str | None:
    """The policy samples' players and saved steps, which the rebuild checks besides the
    records. While clean games is to run first, the players are not checked: it gives the
    verdicts they come from, and the next plan checks them."""
    cache = outputs["policy samples"]
    steps = _saved_steps(cache)
    written = _written(cache)
    directories = [cache] if decision.action is Action.REUSE else [written, steps]
    try:
        if players and (problem := _selection_problem(outputs["policy"], directories)):
            return problem
    except ValueError as error:
        return str(error)
    if decision.action is Action.REUSE or not any(steps.glob("part-*.parquet")):
        return None
    if decision.action is Action.RUN:
        return f"{steps} holds the saved steps of an earlier attempt: move it aside"
    try:
        policy_samples._steps_complete(steps, written)
    except ValueError as error:
        return str(error)
    return None


def _selection_problem(policy_table: Path, directories: list[Path]) -> str | None:
    """`reason8.policy.samples.check_player_selection` without writing the marker it leaves
    where none is."""
    games = pl.read_parquet(policy_table / "games.parquet", columns=["match_id"])["match_id"]
    players = clean.clean_player_keys(games, resimulated=True)
    selection = hashlib.sha256(json.dumps(sorted(players)).encode()).hexdigest()
    for directory in directories:
        marker = directory / "selection.sha256"
        if marker.is_file() and marker.read_text().strip() == selection:
            continue
        if (
            (directory / "manifest.json").is_file()
            or any(directory.glob("part-*.parquet"))
            or any(directory.glob("*/part-*"))
        ):
            return f"{directory}: unknown or changed players"
    return None
