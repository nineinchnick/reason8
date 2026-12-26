"""Print what a build from the re-simulated games would do, and change nothing but the
plan's own cache.

Usage::

    uv run reason8 workflow plan                    # the build `context rebuild` would run
    uv run reason8 workflow plan --suffix=-v6 --sample games.parquet --only policy

It takes the options of ``reason8 context rebuild`` and plans the run that command would
make with them, then the steps after it. Per step it says whether the step is reused,
renewed or runs, and why: which recorded input changed, or what is left of an earlier
attempt. A step is renewed when every input that changed still makes the same output, as
the step declares (`reason8.workflow.renewals`): the run then writes its record anew. For
the steps to build it gives the processes, time, memory and disk peak, scaled by the
number of games from the measured runs (`reason8.workflow.chain.MEASURED`), or "unknown".

The checks before a run: the game versions the games' state names are installed; every
re-simulated game has all its state tables; some re-simulated games have their replays
parsed; each step's inputs exist; a separate disk a step writes to is mounted; and every
disk keeps the floor of the host
(``disk_floor_gb`` and ``disk_stop_gb`` in ``<data>/jobs/hosts.toml``) while the steps
write, the Linux disk's file on ``/mnt/c`` included. It exits with 1 when a check fails or
the rebuild would stop at a step, naming the step or the thing that failed.

It compares records and file times only, and reads no table but the small ones the
records are made from: with everything built and nothing changed it says "nothing to do".
It writes nothing but its own cache (`reason8.workflow.cache`), which keeps what it read
of the games' state, the game versions and the replay tables for the next plan;
``--no-cache`` reads everything again. While it works it says on stderr what it reads.
Under each step it lists what each of its inputs reads, from what the step declares
(`reason8.workflow.steps`): for a tracked step, the inputs its record holds. The steps
after the samples record no inputs yet: they are listed as "not tracked yet", with their
commands and what they write.
"""

from __future__ import annotations

import argparse
import shlex
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from reason8.context import rebuild
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import MARKER, fingerprint, read_record
from reason8.jobs.hosts import Host, load_hosts
from reason8.jobs.queue import default_root
from reason8.openings import clean
from reason8.paths import data_dir
from reason8.replays import tables as replay_tables
from reason8.workflow import (
    cache,
    candidate,
    checkout,
    checks,
    readers,
    rebuild_steps,
    records,
    renewals,
)
from reason8.workflow.chain import chain
from reason8.workflow.rebuild_steps import classes_problem
from reason8.workflow.records import Action, Decision
from reason8.workflow.steps import Measured, Step, fingerprints_of, reuse_or_run, shown


@dataclass(frozen=True, kw_only=True)
class Estimate:
    processes: int
    minutes: float | None
    memory_gb: float
    main_process_known: bool
    peak_disk_gb: float | None
    # the peak is a bound, twice the size, not a measurement
    peak_is_bound: bool
    size_gb: float | None
    scratch_gb: float | None


@dataclass(frozen=True, kw_only=True)
class Plan:
    steps: list[Step]
    decisions: dict[str, Decision]
    estimates: dict[str, Estimate]
    checks: list[checks.Check]
    games: int
    host: str | None
    # a line under a step's, to say more about its decision
    notes: dict[str, str] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return any(check.failed for check in self.checks) or any(
            decision.action is Action.REFUSE for decision in self.decisions.values()
        )

    @property
    def nothing_to_do(self) -> bool:
        return not self.failed and not any(
            decision.builds or decision.action is Action.RENEW
            for decision in self.decisions.values()
        )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    rebuild.add_build_options(parser)
    candidates = shlex.quote(str(data_dir().absolute() / "candidates")).replace("%", "%%")
    parser.add_argument(
        "--candidate",
        type=candidate.candidate_name,
        metavar="NAME",
        help="name the test build to export and install. Find existing names with "
        f"ls {candidates}. Omit --candidate to stop after preparing samples",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="use when the plan reports that a required model needs training "
        "and you want to train it or resume its checkpoint in the --candidate folder",
    )
    parser.add_argument(
        "--reuse-across-code-changes",
        action="store_true",
        help="use only after checking that a code change leaves existing outputs valid "
        "(for example, a docs edit). Reuse finished stages whose other inputs still match",
    )
    parser.add_argument(
        "--host",
        metavar="NAME",
        help="override the default local machine for resource checks. Use the NAME "
        "from [hosts.NAME] in <data>/jobs/hosts.toml. Queued runs require a local host",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="read every input again, not what the last plan kept, and keep it anew",
    )


def run(args: argparse.Namespace) -> int:
    started = time.monotonic()
    plan = planned(args, cache.Progress(), refresh=args.no_cache)
    print(render(plan, seconds=time.monotonic() - started))
    return 1 if plan.failed else 0


def planned(args: argparse.Namespace, progress: cache.Progress, *, refresh: bool) -> Plan:
    """The plan from the plan's cache, which it then keeps for the next one."""
    kept = cache.PlanCache(cache.directory(), progress, refresh=refresh)
    with cache.lent(kept):
        plan = make_plan(args, progress=progress, kept=kept)
    kept.save()
    return plan


def make_plan(
    args: argparse.Namespace,
    *,
    progress: cache.Progress | None = None,
    kept: cache.PlanCache | None = None,
) -> Plan:
    """The plan; with `kept` lent to the rebuild's code (`cache.lent`), from its cache."""
    train = getattr(args, "train", False)
    if train and not getattr(args, "candidate", None):
        raise SystemExit("--train requires --candidate NAME for model outputs and checkpoints")
    if getattr(args, "reuse_across_code_changes", False) and not getattr(args, "candidate", None):
        raise SystemExit("--reuse-across-code-changes applies to a named --candidate")
    progress = progress or cache.Progress()
    host = _host(args.host)
    found: list[checks.Check] = []
    if args.sample.is_file():
        sample = pl.read_parquet(args.sample)
    else:
        found.append(checks.Check("sample", f"{args.sample} is missing"))
        sample = pl.DataFrame(schema={"replay_file_name": pl.String, "map": pl.String})
    if getattr(args, "candidate", None) and args.only:
        raise SystemExit(f"--only {args.only} stops at samples and cannot build a candidate")
    steps = chain(args, sample)
    measured = {step.name: step.measured for step in steps}
    by_name = {step.name: step for step in steps}
    outputs = {step.name: step.output for step in steps if step.tracked}
    # the steps of ``context rebuild``, and those of them its options run
    rebuilt = [step.name for step in steps if step.keeps_record]
    in_run = [step for step in rebuilt if step not in rebuild.LEFT_OUT[args.only]]
    # the steps the workflow runs and records itself, and with them all it plans
    own = [step.name for step in steps if step.tracked and not step.keeps_record]
    built = [step.name for step in steps if step.name in own or step.name in in_run]
    replays = sample["replay_file_name"].str.strip_suffix(".sdfz")
    states = decision_table.game_states(args.state_dir, replays)
    found.extend(_state_checks(args, replays, army="army" in in_run))
    with progress.part(f"game versions of {states['game'].n_unique():,} game names"):
        found.append(checks.game_versions(data_dir() / "bar", states))
    tables = replay_tables.tables_dir()
    with kept.replay_days(tables) if kept else progress.part(f"replay tables in {tables}"):
        parsed = replay_tables.open_source(
            tables,
            replays=states["replay"],
            tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
            log=lambda message: None,
        ).stored
    found.append(checks.replays_parsed(set(states["replay"]), parsed))
    notes: dict[str, str] = {}
    with checkout.snapshot_for_plan():
        if args.sample.is_file():
            decisions = _decide(steps, built, progress, notes)
        else:
            decisions = _decide(steps, own, progress, notes)
            decisions |= {step: Decision(Action.REFUSE, "no sample of games") for step in in_run}
    if getattr(args, "candidate", None):
        training = [
            name for name in built if name in candidate.TRAINING_STAGES and decisions[name].builds
        ]
        if training and not train:
            found.append(
                checks.Check(
                    "training",
                    f"cannot reuse {', '.join(training)}. Add --train to allow training or "
                    "use reason8 bot build with --policy FILE --army-general DIR "
                    "--army-model none to install your chosen exports",
                )
            )
        if problem := classes_problem(outputs):
            found.append(checks.Check("unit classes", problem.reason))
    for step in rebuilt:
        decisions.setdefault(step, Decision(Action.LEFT_OUT, _left_out(step, args.only)))
    if args.sample.is_file():
        found.extend(_stopped_by_renewal(rebuild_steps.declared(args, sample), in_run, decisions))
        if decisions["clean games"].action is Action.LEFT_OUT:
            building = {step for step in in_run if decisions[step].builds}
            found.extend(_unchecked_games(sample, building))
    if decisions["decisions"].action not in (Action.REUSE, Action.RENEW) and args.sample.is_file():
        if note := _other_games(outputs["decisions"], sample):
            notes["decisions"] = "\n".join(filter(None, (notes.get("decisions"), note)))
    played = sample.filter(replays.is_in(states["replay"].implode()))
    for step in steps:
        if step.name in in_run and decisions[step.name].builds:
            found.extend(checks.files_present(step.name, step.required_files(played)))
    changing_samples = [
        outputs[name] for name in in_run if name.endswith(" samples") and decisions[name].builds
    ]
    for reason in readers.conflicts(changing_samples):
        found.append(checks.Check("samples in use", reason))
    estimates = {
        step: _estimate(step, measured[step], len(sample), args.memory, args.workers)
        for step in built
        if decisions[step].builds
    }
    writes = [
        write
        for step, estimate in estimates.items()
        for write in _writes(by_name[step], estimate, decisions[step])
    ]
    reached = [*(outputs[step] for step in built), *(write.target for write in writes)]
    found.extend(checks.mounts([*reached, args.state_dir, args.sample]))
    found.extend(checks.disks(writes, host))
    if host:
        for step in steps:
            if step.product is None or step.name not in estimates:
                continue
            if step.product.gpu and not host.gpu:
                found.append(checks.Check(step.name, f"needs a GPU on {host.name}"))
            threads = step.measured.processes or estimates[step.name].processes
            if host.threads is not None and threads > host.threads:
                found.append(
                    checks.Check(
                        step.name, f"needs {threads} threads, {host.name} allows {host.threads}"
                    )
                )
    for step in steps:
        if not step.tracked:
            decisions[step.name] = Decision(Action.NOT_TRACKED, "no record of its inputs yet")
    return Plan(
        steps=steps,
        decisions=decisions,
        estimates=estimates,
        checks=found,
        games=len(sample),
        host=host.name if host else None,
        notes=notes,
    )


def render(plan: Plan, *, seconds: float) -> str:
    lines = [f"Plan for {plan.games:,} games, made in {seconds:.1f} s", ""]
    width = max(len(step.title) for step in plan.steps)
    for step in plan.steps:
        decision = plan.decisions[step.name]
        lines.append(f"{step.title:<{width}}  {decision.action.value:<15}  {decision.reason}")
        for note in plan.notes.get(step.name, "").splitlines():
            lines.append(f"{'':<{width}}    {note}")
        if step.product:
            source = ", ".join(step.product.depends)
            device = "GPU" if step.product.gpu else "CPU"
            lines.append(f"{'':<{width}}    {device}, after {source}, writes {shown(step.output)}")
            continue
        lines.append(f"{'':<{width}}    reads {_reads(step)}")
        if step.tracked:
            continue
        lines.append(f"{'':<{width}}    {step.shown_command}")
        if step.writes:
            lines.append(
                f"{'':<{width}}    writes {', '.join(shown(path) for path in step.writes)}"
            )
    if plan.estimates:
        lines += [
            "",
            "Steps to build, the refused ones once moved aside, scaled from the measured runs "
            "by the number of games:",
        ]
        lines += _estimate_lines(plan, width)
    floors = f"floors of host {plan.host}" if plan.host else "no host floors"
    lines += ["", f"Checks ({floors}):"]
    for check in plan.checks:
        mark = "FAIL" if check.failed else "ok"
        lines.append(f"  {mark:<4}  {check.subject}: {check.problem or check.detail}")
    lines.append("")
    if plan.nothing_to_do:
        lines.append("nothing to do")
    elif plan.failed:
        lines.append("refused: fix what failed above before the run")
    else:
        lines.append("ready to run")
    return "\n".join(lines)


def _reads(step: Step) -> str:
    return "; ".join(
        f"{name} {', '.join(shown(path) for path in paths)}" for name, paths in step.reads.items()
    )


def _estimate_lines(plan: Plan, width: int) -> list[str]:
    steps = {step.name: step for step in plan.steps}
    lines = [
        f"  {'step':<{width}}  processes  {'time':>8}  {'memory':>14}  "
        f"{'disk peak':>10}  {'disk after':>10}"
    ]
    for name, estimate in plan.estimates.items():
        memory = f"{estimate.memory_gb:.1f} GB" + ("" if estimate.main_process_known else " + main")
        peak = _gigabytes(estimate.peak_disk_gb) + ("*" if estimate.peak_is_bound else "")
        lines.append(
            f"  {steps[name].title:<{width}}  {estimate.processes:>9}"
            f"  {_minutes(estimate.minutes):>8}  {memory:>14}  {peak:>10}"
            f"  {_gigabytes(estimate.size_gb):>10}"
        )
    sources = sorted({source for name in plan.estimates for source in steps[name].measured.sources})
    lines.append(f"  measured on: {'; '.join(sources)}")
    lines.append("  '+ main': the command's own process besides, not measured")
    lines.append("  '*': not measured; at most twice the size, the parts beside the split files")
    return lines


def _state_checks(
    args: argparse.Namespace, replays: pl.Series, *, army: bool
) -> list[checks.Check]:
    """The games' state tables, and those of the default state folder when the army table,
    which always reads that one, is built from another."""
    found = checks.state_tables_present(
        "state", [decision_table.state_stem(args.state_dir, replay) for replay in replays]
    )
    default = decision_table.state_dir()
    if not army or args.state_dir.resolve() == default.resolve():
        return found
    subject = f"army state {default}"
    found += checks.state_tables_present(
        subject, [decision_table.state_stem(default, replay) for replay in replays]
    )
    # the same games, not as many: another game's state here does not stand in for one
    given = set(decision_table.game_states(args.state_dir, replays)["replay"])
    here = set(decision_table.game_states(default, replays)["replay"])
    if missing := given - here:
        problem = (
            f"{len(missing)} of the games re-simulated in {args.state_dir} have no state "
            "here, where the army table reads it"
        )
        found.append(checks.Check(subject, problem))
    return found


def _decide(
    steps: list[Step], in_run: list[str], progress: cache.Progress, notes: dict[str, str]
) -> dict[str, Decision]:
    """What becomes of each step of `in_run`, in order, from what the step declares; why a
    changed input of a step does not count as the same goes into `notes`."""
    by_name = {step.name: step for step in steps}
    decisions: dict[str, Decision] = {}
    for name in in_run:
        step = by_name[name]
        if refused := step.in_the_way():
            decisions[name] = refused
            continue
        if step.product is not None:
            pending = next(
                (
                    dep
                    for dep in step.product.depends
                    if dep not in decisions
                    or decisions[dep].action not in (Action.REUSE, Action.RENEW)
                ),
                None,
            )
            if pending:
                decisions[name] = Decision(Action.RUN, f"after {pending}")
                continue
        if (before := _rebuilt_before(step, by_name, decisions)) is not None:
            decision = records.after_rerun(step, by_name[before].title)
            if decisions[before].action is Action.COMPARE and decision.action is Action.RUN:
                decision = Decision(
                    Action.RUN,
                    f"{decision.reason}; unless the {by_name[before].title}'s comparison "
                    "matches, then it is renewed after it",
                )
            decisions[name] = decision
            continue
        with progress.part(f"inputs and records of the {step.title}"):
            try:
                inputs = fingerprints_of(step)
                renewal = renewals.check(step, inputs, decisions, by_name)
                if renewal.note:
                    notes[name] = renewal.note
                if renewal.decision is not None:
                    decision = renewal.decision
                elif step.keeps_record:
                    decision = records.decide(step, inputs)
                else:
                    decision = reuse_or_run(step, inputs)
            except FileNotFoundError as error:
                decision = Decision(Action.REFUSE, f"an input cannot be read: {error}")
            decisions[name] = _checked(
                step, _resumed_after_renewal(step, decision, decisions, by_name), decisions
            )
    return decisions


def _rebuilt_before(
    step: Step, by_name: dict[str, Step], decisions: dict[str, Decision]
) -> str | None:
    """The step of ``context rebuild`` before `step`, one of its too, that is built again:
    `step`'s record names that step's earlier output, and the rebuild stops at it. A step
    the workflow records compares its inputs anew after the steps before it ran."""
    if not step.keeps_record:
        return None
    for before in step.upstream.values():
        if before not in decisions or not by_name[before].keeps_record:
            continue
        if decisions[before].action not in (Action.REUSE, Action.RENEW):
            return before
    return None


def _resumed_after_renewal(
    step: Step, decision: Decision, decisions: dict[str, Decision], by_name: dict[str, Step]
) -> Decision:
    """Refuses to go on with unfinished work made from an earlier step's record that the run
    renews: the renewed record is another input than the one the work holds, so the rebuild
    would refuse the work after the renewal, and the hours it holds would be lost."""
    if decision.action is not Action.RESUME:
        return decision
    for before in step.upstream.values():
        if before in decisions and decisions[before].action is Action.RENEW:
            return Decision(
                Action.REFUSE,
                f"{decision.reason}, made from the {by_name[before].title}'s record, which the "
                "run would renew: finish it with the inputs it was started with, or move it "
                "aside",
            )
    return decision


def _other_games(table: Path, sample: pl.DataFrame) -> str | None:
    """Whether the decision table was made for other games than the sample's: a record
    made from another sample is refused for its inputs, which do not say whose."""
    try:
        made = pl.read_parquet(table / "games.parquet", columns=["replay_file_name"])
    except OSError, pl.exceptions.PolarsError:
        return None
    made_for = set(made["replay_file_name"])
    wanted = set(sample["replay_file_name"])
    if made_for == wanted:
        return None
    return (
        f"{table.name} was made for {len(made_for):,} games, {len(made_for & wanted):,} of "
        f"them among the sample's {len(wanted):,}: is --sample the one it was built from?"
    )


def _checked(step: Step, decision: Decision, decisions: dict[str, Decision]) -> Decision:
    """The checks the step makes besides its records before it is reused, built or goes on,
    given the decisions of the steps before it."""
    if decision.action not in (
        Action.REUSE,
        Action.RENEW,
        Action.COMPARE,
        Action.RUN,
        Action.RESUME,
    ):
        return decision
    if problem := step.in_the_way_after_record(decision, decisions):
        return Decision(Action.REFUSE, problem)
    return decision


def _left_out(step: str, only: str | None) -> str:
    if only is not None:
        return f"--only {only}"
    asked = next(name for name, steps in rebuild.LEFT_OUT.items() if name and step not in steps)
    return f"built only when asked for: --only {asked}"


def _stopped_by_renewal(
    rebuilt: list[Step], in_run: list[str], decisions: dict[str, Decision]
) -> list[checks.Check]:
    """The unfinished work of steps the run leaves out, made from a record it would renew:
    as with the steps it runs (`_resumed_after_renewal`), the work could not go on after the
    renewal. A finished step between the two would be renewed by the next run that takes it,
    so the work after that one is as lost."""
    by_name = {step.name: step for step in rebuilt}
    renewed = {step for step in in_run if decisions[step].action is Action.RENEW}
    found = []
    for step in rebuilt:
        if step.name in in_run:
            continue
        sources = {
            name: by_name[before] for name, before in step.upstream.items() if before in renewed
        }
        for folder in dict.fromkeys((step.output, step.work, *step.staged_folders)):
            record = _record_made_from(folder, sources)
            if record is None:
                continue
            if folder == step.output and "files" in record:
                renewed.add(step.name)
                continue
            made_from = " and ".join(before.title for before in sources.values())
            problem = (
                f"{shown(folder)} holds unfinished work made from the {made_from}'s record, "
                "which the run would renew: finish it with the inputs it was started with, or "
                "move it aside"
            )
            found.append(checks.Check(step.title, problem))
    return found


def _record_made_from(folder: Path, sources: Mapping[str, Step]) -> dict | None:
    """The record in `folder` when it names the current record of one of `sources`, by the
    name of the input each is."""
    try:
        record = read_record(folder / MARKER)
    except OSError, ValueError:
        return None
    inputs = record.get("inputs")
    if not isinstance(inputs, dict):
        return None
    current = {
        name: fingerprint([before.record], contents=True) for name, before in sources.items()
    }
    return record if any(inputs.get(name) == made for name, made in current.items()) else None


def _unchecked_games(sample: pl.DataFrame, building: set[str]) -> list[checks.Check]:
    """The samples and the army table need the state of their games checked by clean games,
    which waits for the unit classes that the rebuild makes only for the army table: with
    such games not checked yet the rebuild would stop there, after the tables before it.
    The policy samples take players of flagged games too, so they need every game with
    players checked (`reason8.openings.clean.clean_player_keys`). The army's steps need only
    the clean ones (`reason8.openings.clean.clean_match_ids`)."""
    directory = clean.dataset_dir()
    if (
        not (directory / clean.GAMES_FILE).is_file()
        or not (directory / clean.PLAYERS_FILE).is_file()
    ):
        return []
    verdicts = clean.clean_games(directory).select("match_id", "clean", "state_checked")
    needed = []
    if "policy samples" in building:
        needed.append(clean.clean_players(directory).select("match_id"))
    if building & {"army", "army samples"}:
        needed.append(verdicts.filter("clean").select("match_id"))
    if not needed:
        return []
    games = (
        pl.concat(needed)
        .unique()
        .filter(pl.col("match_id").is_in(sample["match_id"].implode()))
        .join(verdicts, on="match_id", how="left")
        .filter(~pl.col("state_checked").fill_null(False))
        .sort("match_id")
    )
    if games.is_empty():
        return []
    problem = (
        f"games of the sample without a state check: {games.height:,}, e.g. match "
        f"{games['match_id'][0]}; the rebuild makes the unit classes that clean games "
        "checks them with only for the army table, and the steps that need the check would "
        "stop it"
    )
    return [checks.Check("clean games", problem)]


def _estimate(step: str, measured: Measured, games: int, memory_gb: float, most: int) -> Estimate:
    if step in rebuild.PEAK_GB:
        processes = rebuild.workers_for(step, memory_gb, most)
        peak = rebuild.PEAK_GB[step]
        workers_gb = processes * peak + rebuild.LARGEST_GB.get(step, peak) - peak
    else:
        # Candidate steps request the same CPU allocation as the measured command.
        processes, workers_gb = measured.processes or 1, 0.0
    minutes = None
    if measured.minutes is not None and measured.processes is not None:
        minutes = measured.minutes.scaled(games) * measured.processes / processes
    size_gb = measured.size_gb.scaled(games) if measured.size_gb else None
    peak_disk_gb = measured.peak_disk_gb.scaled(games) if measured.peak_disk_gb else None
    bound = peak_disk_gb is None and size_gb is not None
    return Estimate(
        processes=processes,
        minutes=minutes,
        memory_gb=workers_gb + (measured.main_process_gb or 0.0),
        main_process_known=measured.main_process_gb is not None,
        # a table's builder keeps its parts until its split files are written
        peak_disk_gb=2 * size_gb if bound else peak_disk_gb,
        peak_is_bound=bound,
        size_gb=size_gb,
        scratch_gb=measured.scratch_gb.scaled(games) if measured.scratch_gb else None,
    )


def _writes(step: Step, estimate: Estimate, decision: Decision) -> list[checks.Write]:
    """Where `step` writes: the folder it builds in, and the scratch folder it fills. An
    output the rebuild replaces stays until the new one is complete, and is freed last."""
    found = [
        checks.Write(
            step=step.name,
            target=step.staged_folders[0] if _replaced(step, decision) else step.work,
            peak_gb=estimate.peak_disk_gb,
            size_gb=estimate.size_gb,
        )
    ]
    if estimate.scratch_gb is not None and step.scratch is not None:
        found.append(
            checks.Write(
                step=step.name, target=step.scratch, peak_gb=estimate.scratch_gb, size_gb=0.0
            )
        )
    if _replaced(step, decision):
        found.append(
            checks.Write(
                step=step.name,
                target=step.output,
                peak_gb=0.0,
                size_gb=0.0,
                freed_gb=_size_gb(step.output),
            )
        )
    return found


def _replaced(step: Step, decision: Decision) -> bool:
    """Whether the rebuild puts a new output in the place of a complete old one; an output
    it goes on with in place is not freed."""
    if not step.keeps_record or decision.action not in (Action.RUN, Action.RESUME):
        return False
    try:
        return "files" in read_record(step.output / MARKER)
    except ValueError:
        return False


def _size_gb(folder: Path) -> float:
    files = folder.resolve().rglob("*")
    return sum(path.stat().st_size for path in files if path.is_file()) / checks.GB


def _host(name: str | None) -> Host | None:
    path = default_root() / "hosts.toml"
    if not path.is_file():
        if name is not None:
            raise SystemExit(f"no host settings at {path} to find host {name!r} in")
        return None
    hosts = load_hosts(path)
    if name is not None:
        if name not in hosts:
            raise SystemExit(f"{path} has no host {name!r}; it has {', '.join(hosts)}")
        return hosts[name]
    return next((host for host in hosts.values() if host.is_local), None)


def _minutes(minutes: float | None) -> str:
    if minutes is None:
        return "unknown"
    return f"{minutes:.0f} min" if minutes < 90 else f"{minutes / 60:.1f} h"


def _gigabytes(amount: float | None) -> str:
    return "unknown" if amount is None else f"{amount:.1f} GB"
