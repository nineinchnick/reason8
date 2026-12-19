"""Print what a build from the re-simulated games would do, and change nothing but the
plan's own cache.

Usage::

    uv run reason8 workflow plan                    # the build `context rebuild` would run
    uv run reason8 workflow plan --suffix=-v6 --sample games.parquet --only policy

It takes the options of ``reason8 context rebuild`` and plans the run that command would
make with them, then the steps after it. Per step it says whether the step is reused or
runs, and why: which recorded input changed, or what is left of an earlier attempt. For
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
The steps after the samples record no inputs yet: they are listed as "not tracked yet",
with what they read and write.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from reason8.analysis import army as army_analysis
from reason8.army import samples as army_samples
from reason8.context import inputs_and_answers, rebuild
from reason8.context import table as decision_table
from reason8.game.metal_spots import archive_name
from reason8.jobs.hosts import Host, load_hosts
from reason8.jobs.queue import default_root
from reason8.openings import clean
from reason8.openings import dataset as openings
from reason8.paths import data_dir
from reason8.policy import samples as policy_samples
from reason8.replays import tables as replay_tables
from reason8.workflow import cache, checks, records, tracked
from reason8.workflow.chain import POLICY_STEPS, REBUILD_STEPS, Measured, Step, chain
from reason8.workflow.records import Action, Decision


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
        return not self.failed and not any(decision.builds for decision in self.decisions.values())


def add_arguments(parser: argparse.ArgumentParser) -> None:
    rebuild.add_arguments(parser)
    parser.add_argument(
        "--host",
        help="the host whose disk floors to keep, from <data>/jobs/hosts.toml "
        "(default: the one run locally)",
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
    progress = progress or cache.Progress()
    outputs = rebuild.names(args.suffix)
    definition = args.inputs or inputs_and_answers.default_path()
    steps = chain(outputs, sample=args.sample, states=args.state_dir, inputs=definition)
    measured = {step.name: step.measured for step in steps if step.measured is not None}
    in_run = [step for step in REBUILD_STEPS if args.only != "policy" or step in POLICY_STEPS]
    host = _host(args.host)
    found: list[checks.Check] = []
    if args.sample.is_file():
        sample = pl.read_parquet(args.sample)
    else:
        found.append(checks.Check("sample", f"{args.sample} is missing"))
        sample = pl.DataFrame(schema={"replay_file_name": pl.String, "map": pl.String})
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
    outputs = {"clean games": tracked.clean_games_output(), **outputs}
    with progress.part("inputs and record of the clean games"):
        clean_games = tracked.decide_clean_games(
            outputs["clean games"], tracked.clean_games_inputs(clean_games_states(args))
        )
    if args.sample.is_file():
        decisions = _decide(
            args, outputs, sample, steps, in_run, progress, clean_games_runs=clean_games.builds
        )
    else:
        decisions = {step: Decision(Action.REFUSE, "no sample of games") for step in in_run}
    for step in REBUILD_STEPS:
        decisions.setdefault(step, Decision(Action.LEFT_OUT, "--only policy"))
    decisions = {"clean games": clean_games, **decisions}
    if (
        args.sample.is_file()
        and clean_games.action is Action.LEFT_OUT
        and decisions["policy samples"].builds
    ):
        found.extend(_unchecked_games(sample))
    built = ["clean games", *in_run]
    notes = {}
    if decisions["decisions"].action is not Action.REUSE and args.sample.is_file():
        if note := _other_games(outputs["decisions"], sample):
            notes["decisions"] = note
    played = sample.filter(replays.is_in(states["replay"].implode()))
    for step in built:
        if decisions[step].builds:
            found.extend(checks.files_present(step, _required(step, definition, played)))
    estimates = {
        step: _estimate(step, measured[step], len(sample), args.memory, args.workers)
        for step in built
        if decisions[step].builds
    }
    writes = [
        write
        for step, estimate in estimates.items()
        for write in _writes(step, outputs[step], estimate)
    ]
    reached = [*(outputs[step] for step in built), *(write.target for write in writes)]
    found.extend(checks.mounts([*reached, args.state_dir, args.sample]))
    found.extend(checks.disks(writes, host))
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
        if note := plan.notes.get(step.name):
            lines.append(f"{'':<{width}}    {note}")
        if not step.tracked:
            lines.append(f"{'':<{width}}    {step.command}")
            lines.append(f"{'':<{width}}    reads {', '.join(step.reads)}")
            if step.writes:
                lines.append(f"{'':<{width}}    writes {', '.join(step.writes)}")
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


def clean_games_states(args: argparse.Namespace) -> list[Path]:
    return tracked.clean_games_states(args.state_dir, decision_table.state_dir())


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
    given = len(decision_table.game_states(args.state_dir, replays))
    here = len(decision_table.game_states(default, replays))
    if here < given:
        problem = (
            f"{given - here} of the games re-simulated in {args.state_dir} have no state "
            "here, where the army table reads it"
        )
        found.append(checks.Check(subject, problem))
    return found


def _decide(
    args: argparse.Namespace,
    outputs: dict[str, Path],
    sample: pl.DataFrame,
    steps: list[Step],
    in_run: list[str],
    progress: cache.Progress,
    *,
    clean_games_runs: bool,
) -> dict[str, Decision]:
    inputs = step_inputs(args, outputs, sample)
    titles = {step.name: step.title for step in steps}
    upstream = {step.name: before for step in steps for before in step.after if before in inputs}
    decisions: dict[str, Decision] = {}
    for step in in_run:
        before = upstream.get(step)
        if before is not None and decisions[before].action is not Action.REUSE:
            decisions[step] = records.after_rerun(step, outputs[step], titles[before])
            continue
        if step == "army" and (refused := _classes_problem(outputs)):
            decisions[step] = refused
            continue
        with progress.part(f"inputs and records of the {titles[step]}"):
            try:
                decision = records.decide(step, outputs[step], inputs[step]())
            except FileNotFoundError as error:
                decision = Decision(Action.REFUSE, f"an input cannot be read: {error}")
            decisions[step] = _checked(step, outputs, decision, clean_games_runs=clean_games_runs)
    return decisions


def step_inputs(
    args: argparse.Namespace, outputs: dict[str, Path], sample: pl.DataFrame
) -> dict[str, Callable[[], dict[str, str]]]:
    """How the rebuild fingerprints each step's inputs now, as its records hold them."""
    return {
        "decisions": lambda: rebuild.decision_inputs(args, sample),
        "policy": lambda: rebuild.policy_inputs(outputs["decisions"], args.state_dir, sample),
        "policy samples": lambda: rebuild.sample_inputs("policy samples", outputs["policy"]),
        "army": lambda: rebuild.army_inputs(outputs["policy"], _classes()),
        "army samples": lambda: rebuild.sample_inputs("army samples", outputs["army"]),
    }


def reuse_problem(step: str, outputs: dict[str, Path]) -> str | None:
    """What the rebuild checks besides a step's record before it reuses the step: the army
    table's unit classes, the policy samples' players and the army samples' targets."""
    if step == "army" and (refused := _classes_problem(outputs)):
        return refused.reason
    checked = _checked(step, outputs, Decision(Action.REUSE, ""), clean_games_runs=False)
    return checked.reason if checked.action is Action.REFUSE else None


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


def _classes_problem(outputs: dict[str, Path]) -> Decision | None:
    """What stops the army table at its unit classes, which the rebuild prepares before it
    compares the table's record (`reason8.analysis.army.prepare_classes`)."""
    classes = _classes()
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


def _checked(
    step: str, outputs: dict[str, Path], decision: Decision, *, clean_games_runs: bool
) -> Decision:
    """The checks the rebuild makes besides the records before it reuses, builds or goes on
    with a sample step: the policy samples' players and saved steps, and the army samples'
    targets. While clean games is to run first, the players are not checked: it gives the
    verdicts they come from, and the next plan checks them."""
    if decision.action not in (Action.REUSE, Action.RUN, Action.RESUME):
        return decision
    match step:
        case "policy samples":
            problem = _policy_samples_problem(outputs, decision, players=not clean_games_runs)
        case "army samples":
            held = army_samples.targets_of(outputs[step])
            wanted = army_samples.TARGETS[0]
            problem = None if held in (None, wanted) else f"holds the targets {held!r}"
        case _:
            problem = None
    return decision if problem is None else Decision(Action.REFUSE, problem)


def _policy_samples_problem(
    outputs: dict[str, Path], decision: Decision, *, players: bool
) -> str | None:
    cache = outputs["policy samples"]
    steps = data_dir() / "scratch" / f"{cache.name}-steps"
    directories = [cache] if decision.action is Action.REUSE else [cache, steps]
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
        policy_samples._steps_complete(steps, cache)
    except ValueError as error:
        return str(error)
    return None


def _unchecked_games(sample: pl.DataFrame) -> list[checks.Check]:
    """The policy samples need the state of every game with players checked by clean games,
    which waits for the unit classes that the rebuild makes only after the policy samples:
    with such games not checked yet the rebuild would stop there, after the tables before
    it. The games are those `reason8.openings.clean.clean_player_keys` checks."""
    directory = clean.dataset_dir()
    if (
        not (directory / clean.GAMES_FILE).is_file()
        or not (directory / clean.PLAYERS_FILE).is_file()
    ):
        return []
    games = (
        clean.clean_players(directory)
        .filter(pl.col("match_id").is_in(sample["match_id"].implode()))
        .select("match_id")
        .unique()
        .join(
            clean.clean_games(directory).select("match_id", "state_checked"),
            on="match_id",
            how="left",
        )
        .filter(~pl.col("state_checked").fill_null(False))
        .sort("match_id")
    )
    if games.is_empty():
        return []
    problem = (
        f"games of the sample without a state check: {games.height:,}, e.g. match "
        f"{games['match_id'][0]}; the rebuild makes the unit classes that clean games "
        "checks them with only after the policy samples, which need the check"
    )
    return [checks.Check("clean games", problem)]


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


def _required(step: str, definition: Path, played: pl.DataFrame) -> list[Path]:
    """The inputs `step` cannot be built without; `played` holds the re-simulated games."""
    match step:
        case "clean games":
            return [clean.dataset_dir() / clean.PLAYERS_FILE]
        case "decisions":
            source = openings.dataset_dir()
            return [
                definition,
                source / "manifest.json",
                *(source / f"{split}.parquet" for split, _ in openings.SPLITS),
                data_dir() / "bar",
            ]
        case "policy":
            maps = sorted(set(played["map"]))
            return [data_dir() / "bar" / "maps" / archive_name(name) for name in maps]
        case "policy samples":
            return [
                clean.dataset_dir() / clean.GAMES_FILE,
                clean.dataset_dir() / clean.PLAYERS_FILE,
            ]
        case "army" | "army samples":
            return [clean.dataset_dir() / clean.GAMES_FILE]
    raise ValueError(f"no rebuild step {step!r}")


def _estimate(step: str, measured: Measured, games: int, memory_gb: float, most: int) -> Estimate:
    if step in rebuild.PEAK_GB:
        processes = rebuild.workers_for(step, memory_gb, most)
        peak = rebuild.PEAK_GB[step]
        workers_gb = processes * peak + rebuild.LARGEST_GB.get(step, peak) - peak
    else:
        # a command of one process, with no workers
        processes, workers_gb = 1, 0.0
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


def _writes(step: str, output: Path, estimate: Estimate) -> list[checks.Write]:
    """Where `step` writes: a table into the work folder beside its output, which it renames
    at the end, a sample step into its output, and the policy samples' saved steps into
    data/scratch, removed when they are done."""
    target = output if step.endswith("samples") else output.with_name(output.name + ".building")
    found = [
        checks.Write(
            step=step, target=target, peak_gb=estimate.peak_disk_gb, size_gb=estimate.size_gb
        )
    ]
    if estimate.scratch_gb is not None:
        scratch = data_dir() / "scratch" / f"{output.name}-steps"
        found.append(
            checks.Write(step=step, target=scratch, peak_gb=estimate.scratch_gb, size_gb=0.0)
        )
    return found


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


def _classes() -> Path:
    return data_dir() / army_analysis.OUT / "unit_classes.parquet"


def _minutes(minutes: float | None) -> str:
    if minutes is None:
        return "unknown"
    return f"{minutes:.0f} min" if minutes < 90 else f"{minutes / 60:.1f} h"


def _gigabytes(amount: float | None) -> str:
    return "unknown" if amount is None else f"{amount:.1f} GB"
