"""Retrain the builders' policy from its samples to a gated candidate, in one command.

The steps are the ones done by hand (docs/reference/workflows.md): the samples (reused when
they are there), the training, the file the bot reads, its test vectors and the offline gate.
Each is a ``reason8 policy`` command run in a process of its own, so that the training's GPU
memory is free again before the gate, and so that a step can be repeated by copying its line.

Everything that can be known beforehand is checked before the first step: a training takes
hours, and a missing baseline or policy table would otherwise show only after it. The run's
folder keeps ``retrain.json``: the commands, what they read and how they ended. A resumed run
skips the steps that ended well with the same command and the same files to read. A training
that stopped goes on from its checkpoint.

The exported file gets a record of these steps without this machine's paths next to it
(`reason8.bot.provenance`), which a release that ships the policy publishes.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

lazy import torch

from reason8.bot import provenance
from reason8.context import inputs_and_answers, sample_lock
from reason8.context import policy as policy_table
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import MARKER, fingerprint, staged, write_record
from reason8.openings import clean
from reason8.paths import data_dir
from reason8.policy import gate, outcomes, samples
from reason8.workflow import readers
from reason8.workflow.checks import GB, Check, files_present, mounts
lazy from reason8.data import storage

FORMAT = "reason8.policy-retrain/1"
MANIFEST = "retrain.json"
DECISIONS = 64
SAMPLES, TRAIN, EXPORT, VECTORS, GATE = "samples", "train", "export", "vectors", "gate"
ORDER = (SAMPLES, TRAIN, EXPORT, VECTORS, GATE)

#: The shipped policy's network and trainings, those of `reason8.workflow.builder_products`.
NETWORK = (
    "--batch=1024",
    "--no-strategy",
    "--entity-size=64",
    "--attention-layers=2",
    "--attention-heads=4",
    "--attention-nearest=96",
    "--attention-spots=24",
)
STAGE1 = ("--epochs=10", "--seed=1", "--learning-rate=0.001", "--loss-weighting=uniform")
STAGE2 = (
    "--epochs=2",
    "--seed=0",
    "--learning-rate=0.0003",
    "--loss-weighting=sqrt",
    "--kl-weight=0.05",
    "--outcome-weights",
    "--action-weights",
)

type Runner = Callable[[Sequence[str]], int]


@dataclass(frozen=True, kw_only=True)
class Plan:
    """What to retrain, from the command line."""

    out: Path
    name: str
    samples: Path
    baseline: Path
    anchor: Path | None
    init_from: Path | None = None
    train_options: tuple[str, ...] = ()
    objectives: Path | None = None
    inputs: Path | None = None
    rebuild_samples: bool = False
    keep_samples: bool = False
    table: Path | None = None
    policy_table: Path | None = None
    state_dir: Path | None = None
    clean_games: Path | None = None
    workers: int = 6
    split: str = "validation"
    limit_parts: int | None = None
    device: str = "cpu"
    limits: gate.Limits = gate.Limits()

    @property
    def model(self) -> Path:
        return self.out / f"{self.name}.pt"


@dataclass(frozen=True, kw_only=True)
class Step:
    """A command, the files whose contents decide its result and the ones it leaves."""

    name: str
    command: tuple[str, ...]
    reads: tuple[Path, ...]
    writes: tuple[Path, ...]
    #: the folder new samples are built in, when they then replace the ones there
    built: Path | None = None


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, required=True, help="the run's folder")
    parser.add_argument("--name", required=True, help="the model's name, its files' without suffix")
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="fine-tune this checkpoint with the shipped Stage 2 settings "
        "(default: imitate players from scratch, Stage 1)",
    )
    parser.add_argument(
        "--train-options",
        type=shlex.split,
        default=[],
        metavar="'OPTIONS'",
        help="more options of `policy train`, which win over the shipped settings, "
        "e.g. --train-options='--epochs 1 --seed 3'",
    )
    parser.add_argument(
        "--objectives-dir", type=Path, default=None, help="the players' results Stage 2 weighs by"
    )
    parser.add_argument("--inputs", type=Path, default=None, help="as in `policy prepare`")
    source = parser.add_argument_group("samples")
    source.add_argument("--samples", type=Path, default=samples.cache_dir())
    choice = source.add_mutually_exclusive_group()
    choice.add_argument(
        "--rebuild-samples",
        action="store_true",
        help="build the samples again beside the old ones, then replace and delete those",
    )
    choice.add_argument(
        "--keep-samples",
        action="store_true",
        help="use the samples even when they are out of date",
    )
    source.add_argument("--table", type=Path, default=None, help="the decision table to build from")
    source.add_argument("--policy-table", type=Path, default=None)
    source.add_argument("--state-dir", type=Path, default=None)
    source.add_argument("--clean-games", type=Path, default=None)
    source.add_argument("--workers", type=int, default=6)
    gate.add_arguments(parser, anchor="--init-from, else the baseline")
    parser.add_argument(
        "--resume", action="store_true", help="go on with the run in --out, skipping what is done"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="check and print every step without running any"
    )
    parser.add_argument(
        "--check-s3",
        action="store_true",
        help="also check that $REASON8_S3_URI answers, for pushing the model afterwards: no "
        "step uses S3, but an expired login is better found before the training",
    )


def plan_from(args: argparse.Namespace) -> Plan:
    def absolute(path: Path | None) -> Path | None:
        return None if path is None else path.absolute()

    init_from = absolute(args.init_from)
    return Plan(
        out=args.out.absolute(),
        name=args.name,
        samples=args.samples.absolute(),
        baseline=args.baseline.absolute(),
        anchor=absolute(args.anchor) or init_from,
        init_from=init_from,
        train_options=tuple(args.train_options),
        objectives=absolute(args.objectives_dir),
        inputs=absolute(args.inputs),
        rebuild_samples=args.rebuild_samples,
        keep_samples=args.keep_samples,
        table=absolute(args.table),
        policy_table=absolute(args.policy_table),
        state_dir=absolute(args.state_dir),
        clean_games=absolute(args.clean_games),
        workers=args.workers,
        split=args.split,
        limit_parts=args.limit_parts,
        device=args.device,
        limits=gate.limits_from(args),
    )


def run(args: argparse.Namespace) -> int:
    plan = plan_from(args)
    try:
        extra = [s3_access()] if args.check_s3 else []
        return retrain(plan, resume=args.resume, dry_run=args.dry_run, extra_checks=extra)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2


def retrain(
    plan: Plan,
    *,
    resume: bool = False,
    dry_run: bool = False,
    extra_checks: Sequence[Check] = (),
    runner: Runner | None = None,
    log: Callable[[str], None] | None = None,
) -> int:
    """Run the steps of `plan`: 0 when the candidate passes the gate, a failed step's own
    exit code, 2 when a check fails before the first step."""
    log = log or _print
    record = _read_manifest(plan.out) if resume else None
    steps = declared(plan, record)
    waiting = _waiting(steps, record)
    checks = [*extra_checks, *prechecks(plan, steps, waiting, record, resume=resume)]
    log(f"{plan.name}: {'Stage 2' if plan.init_from else 'Stage 1'} into {plan.out}")
    for check in checks:
        state = "FAIL" if check.failed else "ok"
        log(f"  {state:4} {check.subject}: {check.problem or check.detail}")
    if steps[0].name != SAMPLES:
        log(f"  skip {SAMPLES}: {plan.samples} is used as it is")
    for step in steps:
        log(f"  {'run' if step in waiting else 'skip':4} {step.name}: {_shown(step)}")
        if step.built is not None and step in waiting:
            log(f"       then replace {plan.samples} with it and delete the old samples")
    if any(check.failed for check in checks):
        return 2
    if dry_run:
        return 0
    return _execute(plan, waiting, record, runner or _run_command, log)


# --- the steps


def declared(plan: Plan, record: dict[str, Any] | None = None) -> list[Step]:
    """The steps of the plan in order, without the samples' when those there are used. A
    resumed run that was building its samples still is."""
    steps = []
    begun = _entry(record, SAMPLES)
    if plan.rebuild_samples or begun or not _has_samples(plan.samples):
        steps.append(_samples_step(plan, begun))
    source = plan.samples / "manifest.json"
    policy = ("policy",)
    model, bundle = plan.model, plan.model.with_suffix(".r8onnx")
    vectors = plan.model.with_suffix(".vectors.json")
    definition = plan.inputs or inputs_and_answers.default_path()
    given = (f"--samples={plan.samples}", f"--inputs={definition}")
    training = [*NETWORK, *(STAGE2 if plan.init_from else STAGE1)]
    reads = [source]
    if plan.init_from:
        training += [f"--init-from={plan.init_from}", f"--objectives-dir={_objectives(plan)}"]
        reads += [plan.init_from, *_objective_files(plan)]
    steps += [
        Step(
            name=TRAIN,
            command=(
                *policy,
                "train",
                f"--samples={plan.samples}",
                f"--out={plan.out}",
                f"--name={plan.name}",
                *training,
                *plan.train_options,
            ),
            reads=tuple(reads),
            writes=(model,),
        ),
        Step(
            name=EXPORT,
            command=(*policy, "export", str(model), *given, f"--out={bundle}"),
            reads=(source, definition, model),
            writes=(bundle,),
        ),
        Step(
            name=VECTORS,
            command=(
                *policy,
                "vectors",
                f"--model={model}",
                *given,
                f"--decisions={DECISIONS}",
                f"--out={vectors}",
            ),
            reads=(source, definition, model),
            writes=(vectors,),
        ),
        _gate_step(plan, source),
    ]
    return steps


def _samples_step(plan: Plan, begun: dict[str, Any] | None) -> Step:
    # finished samples stay readable until their replacement is whole
    beside = staged(plan.samples)
    if begun is not None:
        replacing = f"--out={beside}" in begun["command"]
    else:
        replacing = _has_samples(plan.samples) or beside.is_dir()
    target = beside if replacing else plan.samples
    table, policy_dir = _tables(plan)
    command = [
        "policy",
        "prepare",
        f"--table={table}",
        f"--policy-table={policy_dir}",
        f"--out={target}",
        f"--steps={data_dir().absolute() / 'scratch' / f'{plan.samples.name}-retrain-steps'}",
        f"--workers={plan.workers}",
    ]
    for option, value in (
        ("--inputs", plan.inputs),
        ("--state-dir", plan.state_dir),
        ("--clean-games", plan.clean_games),
    ):
        if value is not None:
            command.append(f"{option}={value}")
    return Step(
        name=SAMPLES,
        command=tuple(command),
        reads=(table / "manifest.json", policy_dir / "manifest.json"),
        writes=(plan.samples / "manifest.json",),
        built=beside if replacing else None,
    )


def _gate_step(plan: Plan, source: Path) -> Step:
    command = ["policy", "gate", str(plan.model), f"--baseline={plan.baseline}"]
    references = [plan.baseline]
    if plan.anchor is not None:
        command.append(f"--anchor={plan.anchor}")
        references.append(plan.anchor)
    command += [f"--samples={plan.samples}", f"--split={plan.split}", f"--device={plan.device}"]
    if plan.limit_parts is not None:
        command.append(f"--limit-parts={plan.limit_parts}")
    results = (plan.out / "gate.json", plan.out / "gate.md")
    command += [f"--json={results[0]}", f"--out={results[1]}", *plan.limits.options()]
    return Step(
        name=GATE,
        command=tuple(command),
        reads=(source, plan.model, *references),
        writes=results,
    )


def _shown(step: Step) -> str:
    return shlex.join(["reason8", *step.command])


def _has_samples(directory: Path) -> bool:
    return (directory / "manifest.json").is_file()


def _tables(plan: Plan) -> tuple[Path, Path]:
    return (
        plan.table or decision_table.dataset_dir().absolute(),
        plan.policy_table or policy_table.dataset_dir().absolute(),
    )


def _objectives(plan: Plan) -> Path:
    return plan.objectives or outcomes.objectives_dir().absolute()


def _objective_files(plan: Plan) -> list[Path]:
    names = ("players.parquet", "minutes.parquet", "unit_types.parquet")
    return [_objectives(plan) / name for name in names]


# --- what can be known before the first step


def prechecks(
    plan: Plan,
    steps: Sequence[Step],
    waiting: Sequence[Step],
    record: dict[str, Any] | None,
    *,
    resume: bool,
) -> list[Check]:
    """Whether every waiting step will find what it reads and may write where it does."""
    names = {step.name for step in waiting}
    building = SAMPLES in names
    checks = [_run_folder(plan, steps, waiting, record, resume=resume), *_disks(plan)]
    refused = [check for step in waiting if (check := _refused_command(plan, step)) is not None]
    checks += refused or [Check("commands", None, "every option is known")]
    if building:
        step = next(step for step in waiting if step.name == SAMPLES)
        built = _built_before(plan, step, _entry(record, SAMPLES))
        checks += _samples_to_build(plan, built or step.built or plan.samples)
    else:
        checks.append(_samples_to_reuse(plan))
    if TRAIN in names:
        gpu = "on the GPU" if torch.cuda.is_available() else "on the CPU: no GPU found, very slow"
        checks.append(Check("training", None, gpu))
        if plan.init_from is not None:
            checks += files_present(TRAIN, [plan.init_from, *_objective_files(plan)])
            checks += _unreadable_record(plan.init_from)
    if names & {EXPORT, VECTORS}:
        # the exported file names the state format, which only the policy table tells
        needed = [plan.inputs or inputs_and_answers.default_path()]
        if table := _table_of_samples(plan, building=building):
            needed.append(policy_table.dataset_dir(table) / "manifest.json")
        checks += files_present(EXPORT, needed)
    if GATE in names:
        checks += _references(plan, building=building)
    return checks


def _run_folder(
    plan: Plan,
    steps: Sequence[Step],
    waiting: Sequence[Step],
    record: dict[str, Any] | None,
    *,
    resume: bool,
) -> Check:
    subject = "run folder"
    trained = plan.model.exists() or plan.model.with_suffix(".checkpoint.pt").exists()
    if not resume:
        if (plan.out / MANIFEST).exists() or trained:
            return Check(subject, f"{plan.out} holds a run: pass --resume, or another --out")
        return Check(subject, None, f"{plan.out} is new")
    if record is None:
        return Check(subject, f"{plan.out} has no {MANIFEST} to resume from")
    training = next(step for step in steps if step.name == TRAIN)
    entry = _entry(record, TRAIN)
    if training in waiting and trained and not _same(training, entry):
        return Check(
            subject,
            f"{plan.model.name} was trained with other options or files: use another --out",
        )
    return Check(subject, None, f"{plan.out}, {len(waiting)} steps left")


def _disks(plan: Plan) -> list[Check]:
    paths = [plan.out, plan.samples, plan.baseline, plan.anchor, plan.init_from, *_tables(plan)]
    return mounts(path for path in paths if path is not None)


def _refused_command(plan: Plan, step: Step) -> Check | None:
    """What is wrong with the step's command line: an option `reason8` does not know, or one
    that trains another model than the later steps read."""
    from reason8 import cli

    said = io.StringIO()
    try:
        with contextlib.redirect_stderr(said):
            args = cli.make_parser().parse_args(step.command)
    except SystemExit:
        return Check(f"{step.name} command", said.getvalue().strip().splitlines()[-1])
    if step.name == TRAIN:
        given = (args.samples, args.out, args.name, args.init_from)
        if given != (plan.samples, plan.out, plan.name, plan.init_from):
            return Check(
                f"{step.name} command",
                "--train-options may not change --samples, --out, --name or --init-from",
            )
    return None


def _samples_to_build(plan: Plan, directory: Path) -> list[Check]:
    """`directory` is where the samples are built, with the chunks a stopped run left there."""
    checks = []
    try:
        samples.check_corrections(directory)
    except ValueError as error:
        checks.append(Check("samples", str(error)))
    folders = [plan.samples, staged(plan.samples)]
    if any((folder / MARKER).is_file() for folder in folders):
        problem = f"`reason8 context rebuild` keeps the record of {plan.samples}: rebuild it there"
        checks.append(Check("samples", problem))
    if reasons := readers.conflicts([plan.samples]):
        checks.append(Check("samples", "; ".join(reasons)))
    table, policy_dir = _tables(plan)
    needed = [
        table / "manifest.json",
        policy_dir / "manifest.json",
        plan.inputs or inputs_and_answers.default_path(),
        plan.state_dir or decision_table.state_dir(),
        plan.clean_games or clean.dataset_dir(),
    ]
    free = shutil.disk_usage(_existing(plan.samples)).free / GB
    space = Check("samples", None, f"to be built at {plan.samples}, {free:.0f} GB free there")
    return [*checks, *files_present(SAMPLES, needed), space]


def _existing(path: Path) -> Path:
    return next(folder for folder in (path, *path.parents) if folder.exists())


def _samples_to_reuse(plan: Plan) -> Check:
    manifest = json.loads((plan.samples / "manifest.json").read_text())
    splits = dict.fromkeys(("train", "validation", plan.split))
    empty = [split for split in splits if not _has_chunk(plan.samples / split)]
    if empty:
        return Check("samples", f"{plan.samples} has no finished chunk of {', '.join(empty)}")
    detail = f"{plan.samples}, built {manifest['built_at']}"
    outdated = _outdated(plan, manifest)
    try:
        samples.check_corrections(plan.samples)
    except ValueError as error:
        outdated.append(str(error).removesuffix("."))
    if outdated and not plan.keep_samples:
        return Check(
            "samples",
            f"{plan.samples}: {'; '.join(outdated)}. Pass --rebuild-samples or --keep-samples",
        )
    return Check("samples", None, "; ".join([detail, *outdated]))


def _has_chunk(directory: Path) -> bool:
    return directory.is_dir() and any(samples.complete(part) for part in directory.iterdir())


def _outdated(plan: Plan, manifest: dict[str, Any]) -> list[str]:
    """What the samples' manifest shows to be older than the code or the tables. Only
    `reason8 context rebuild` compares the tables' contents."""
    reasons = []
    if manifest.get("format") != samples.FORMAT:
        reasons.append(f"format {manifest.get('format')}, this code writes {samples.FORMAT}")
    if missing := samples.missing_corrections(manifest.get("settings", {})):
        reasons.append(f"built before {' and '.join(missing)}")
    for kind, asked in (("decision_table", plan.table), ("policy_table", plan.policy_table)):
        name = manifest.get(kind)
        if name is None:
            continue
        if asked is not None and asked.name != name:
            reasons.append(f"built from {name}, not {asked.name}")
            continue
        source = (asked or policy_table.dataset_dir(name)) / "manifest.json"
        if source.is_file():
            built_at = json.loads(source.read_text())["built_at"]
            if datetime.fromisoformat(built_at) > datetime.fromisoformat(manifest["built_at"]):
                reasons.append(f"{name} was built again since, on {built_at}")
    return reasons


def _table_of_samples(plan: Plan, *, building: bool) -> str | None:
    if building:
        return _tables(plan)[1].name
    return json.loads((plan.samples / "manifest.json").read_text()).get("policy_table")


def _unreadable_record(checkpoint: Path) -> list[Check]:
    path = checkpoint.with_suffix(provenance.SUFFIX)
    if path.is_file():
        try:
            provenance.load(path)
        except ValueError as error:
            return [Check("provenance", f"{error}. Correct or remove it")]
    return []


def _references(plan: Plan, *, building: bool) -> list[Check]:
    paths = [path for path in (plan.baseline, plan.anchor) if path is not None]
    if missing := files_present(GATE, paths):
        return missing
    if building:
        return [Check("gate references", None, "found, compared with the samples once built")]
    try:
        gate.check_models(paths, plan.samples)
    except ValueError as error:
        return [Check("gate references", str(error))]
    return [Check("gate references", None, "can read these samples")]


def s3_access() -> Check:
    bucket = storage.configured_bucket()
    if bucket is None:
        return Check("S3", f"no location: set {storage.S3_URI_VARIABLE}")
    try:
        bucket.client.list_objects_v2(Bucket=bucket.name, Prefix=bucket.prefix, MaxKeys=1)
    except storage.TRANSFER_ERRORS as error:
        return Check("S3", f"{error} (`aws login` renews an expired login)")
    return Check("S3", None, "the login works")


# --- running


def _execute(
    plan: Plan,
    waiting: Sequence[Step],
    record: dict[str, Any] | None,
    runner: Runner,
    log: Callable[[str], None],
) -> int:
    plan.out.mkdir(parents=True, exist_ok=True)
    manifest = record or {"format": FORMAT, "name": plan.name, "created_at": _now(), "steps": {}}
    for step in waiting:
        # a disk can come loose during the hours before a step
        loose = [check.problem for check in _disks(plan) if check.failed]
        if loose:
            log(f"{step.name}: {'; '.join(map(str, loose))}")
            return 2
        before = _entry(manifest, step.name)
        built = _built_before(plan, step, before)
        entry = {
            "status": "running",
            "command": list(step.command),
            "reads": fingerprint(step.reads, contents=True),
            "writes": [str(path) for path in step.writes],
            "code": provenance.code_version(),
            "inputs": _described(step.reads),
            "started_at": _now(),
        }
        if step.name == TRAIN:
            entry["samples"] = _samples_facts(plan.samples)
        manifest["steps"][step.name] = entry
        manifest.pop("gate", None)
        _write_manifest(plan, manifest)
        if step.name == GATE:
            # so that a verdict found afterwards is this gate's
            for path in step.writes:
                path.unlink(missing_ok=True)
        log(f"{step.name}: {_shown(step)}")
        started = time.monotonic()
        code = 0 if built is not None else runner(step.command)
        problem = None
        if code == 0 and step.built is not None:
            built = built or step.built
            entry |= {"status": "built", "built_at": _built_at(built)}
            _write_manifest(plan, manifest)
            problem = _publish(built, plan.samples)
        if problem is None:
            entry["status"] = "done" if code == 0 else "failed"
        missing = [str(path) for path in step.writes if not path.is_file()]
        if code == 0 and problem is None and missing:
            entry["status"] = "failed"
            problem = f"it left no {', '.join(missing)}"
        entry |= {"exit_code": code, "seconds": round(time.monotonic() - started, 1)}
        if step.name == GATE and step.writes[0].is_file():
            manifest["gate"] = _verdict(step.writes[0])
        if entry["status"] == "done":
            entry["outputs"] = _described(_outputs(plan, step))
        _write_manifest(plan, manifest)
        _write_provenance(plan, manifest, last=step.name)
        if code or problem:
            log(f"{step.name} failed: {problem or f'exit code {code}'}. See {plan.out / MANIFEST}")
            return code or 1
    log(f"{plan.model} passed the gate: {plan.out / 'gate.md'}")
    return 0


def _print(line: str) -> None:
    # at once, so that a log file holds it before what the step's own process prints
    print(line, flush=True)


def _run_command(command: Sequence[str]) -> int:
    return subprocess.run([sys.executable, "-m", "reason8.cli", *command], check=False).returncode


def _built_before(plan: Plan, step: Step, before: dict[str, Any] | None) -> Path | None:
    """Where the samples are that a stopped run had built whole: still beside the old ones,
    or in their place already when it was stopped while it deleted those."""
    if step.built is None or before is None or before["status"] != "built":
        return None
    if not _same(step, before):
        return None
    if _has_samples(step.built):
        return step.built
    published = _has_samples(plan.samples) and _built_at(plan.samples) == before.get("built_at")
    return plan.samples if published else None


def _built_at(directory: Path) -> str | None:
    path = directory / "manifest.json"
    return json.loads(path.read_text()).get("built_at") if path.is_file() else None


def _publish(built: Path, directory: Path) -> str | None:
    """Put the finished samples in the place of the old ones, unless something reads those:
    what is in the way, for a resumed run to try again."""
    try:
        with sample_lock.publishing(directory, built):
            pass
    except ValueError as error:
        return str(error)
    return None


def _verdict(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text())
    failed = [check for check in document["checks"] if not check["passed"]]
    return {
        "passed": document["passed"],
        "failed": [f"{check['measure']} {check['window']} {check['faction']}" for check in failed],
    }


# --- the record for a release


def _write_provenance(plan: Plan, manifest: dict[str, Any], *, last: str) -> None:
    """Record next to the exported policy how it was made, up to the step `last`: an entry of a
    later step is of an earlier export."""
    entries = {
        name: entry
        for name in ORDER[: ORDER.index(last) + 1]
        if (entry := _entry(manifest, name)) is not None
    }
    if EXPORT not in entries or entries[EXPORT]["status"] != "done":
        return
    stages = [*_parent_stages(plan, entries[TRAIN]), _samples_stage(plan, entries)]
    for name in (TRAIN, EXPORT, VECTORS):
        if name in entries and entries[name]["status"] == "done":
            stages.append(_stage(name, entries[name]))
    if GATE in entries and "gate" in manifest:
        verdict = manifest["gate"]
        summary = "passed" if verdict["passed"] else f"failed: {', '.join(verdict['failed'])}"
        stages.append(_stage(GATE, entries[GATE], summary=summary))
    record = provenance.Provenance(stages=tuple(stages)).to_bytes()
    path = provenance.companion(plan.model.with_suffix(".r8onnx"))
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(record)
    temporary.replace(path)


def _stage(name: str, entry: dict[str, Any], *, summary: str | None = None) -> provenance.Stage:
    # a run begun before the files were recorded has none
    inputs, outputs = (
        tuple(provenance.Artifact(**file) for file in entry.get(side, ()))
        for side in ("inputs", "outputs")
    )
    return provenance.Stage(
        stage=name,
        command=provenance.sanitize_command(["reason8", *entry["command"]]),
        commit=entry["code"]["commit"],
        # unknown in the record of a run begun by earlier code
        dirty=bool(entry["code"]["dirty"]),
        inputs=inputs,
        outputs=outputs,
        summary=summary,
    )


def _samples_stage(plan: Plan, entries: dict[str, Any]) -> provenance.Stage:
    """The samples trained on, built by this run or before it. The commit of samples built
    before is left out: in a queued job their manifest names another one."""
    facts = entries[TRAIN].get("samples") or _samples_facts(plan.samples)
    summary = f"{facts['name']}: format {facts['format']}, built at {facts['built_at']}"
    if SAMPLES in entries:
        return _stage(SAMPLES, entries[SAMPLES], summary=summary)
    manifest = provenance.Artifact(name=facts["manifest"], sha256=facts["sha256"])
    return provenance.Stage(stage=SAMPLES, outputs=(manifest,), summary=summary)


def _parent_stages(plan: Plan, training: dict[str, Any]) -> list[provenance.Stage]:
    """How the checkpoint that a fine-tuning started from was trained, when the record next to
    it is of that very file."""
    if plan.init_from is None:
        return []
    path = plan.init_from.with_suffix(provenance.SUFFIX)
    parent = provenance.public_path(str(plan.init_from))
    known = {file["name"]: file["sha256"] for file in training.get("inputs", ())}
    if not path.is_file() or parent not in known:
        return []
    stages = provenance.load(path).stages
    trained = [
        index
        for index, stage in enumerate(stages)
        if stage.stage == TRAIN and any(file.sha256 == known[parent] for file in stage.outputs)
    ]
    return list(stages[: trained[0] + 1]) if trained else []


def _outputs(plan: Plan, step: Step) -> tuple[Path, ...]:
    # `policy vectors` exports the policy again
    exported = (plan.model.with_suffix(".r8onnx"),) if step.name == VECTORS else ()
    return (*exported, *step.writes)


def _described(paths: Sequence[Path]) -> list[dict[str, Any]]:
    return [asdict(provenance.describe_file(path)) for path in paths]


def _samples_facts(directory: Path) -> dict[str, Any]:
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    described = provenance.describe_file(path)
    return {
        "name": directory.name,
        "manifest": described.name,
        "sha256": described.sha256,
        "format": manifest.get("format"),
        "built_at": manifest.get("built_at"),
    }


# --- what a resumed run finds


def _waiting(steps: Sequence[Step], record: dict[str, Any] | None) -> list[Step]:
    """The steps to run: the first that is not done, and all after it."""
    for index, step in enumerate(steps):
        if not _is_done(step, _entry(record, step.name)):
            return list(steps[index:])
    return []


def _is_done(step: Step, entry: dict[str, Any] | None) -> bool:
    if entry is None or not _same(step, entry):
        return False
    if not all(path.is_file() for path in step.writes):
        return False
    if step.name == TRAIN and entry["status"] in ("running", "failed"):
        # stopped, or crashed on its way out, after the end of the training: it removes its
        # checkpoint once the model is written, and does not write over a finished model
        return not step.writes[0].with_suffix(".checkpoint.pt").exists()
    return entry["status"] == "done"


def _same(step: Step, entry: dict[str, Any] | None) -> bool:
    return (
        entry is not None
        and entry["command"] == list(step.command)
        and entry["reads"] == fingerprint(step.reads, contents=True)
    )


def _entry(record: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    return None if record is None else record["steps"].get(name)


def _read_manifest(out: Path) -> dict[str, Any] | None:
    path = out / MANIFEST
    if not path.is_file():
        return None
    record = json.loads(path.read_text())
    if record.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} run")
    return record


def _write_manifest(plan: Plan, manifest: dict[str, Any]) -> None:
    write_record(plan.out / MANIFEST, manifest | {"updated_at": _now()})


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
