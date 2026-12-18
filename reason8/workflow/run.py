"""Build what the plan says is not up to date, and nothing else.

Usage::

    uv run reason8 workflow run --memory 19 --workers 6       # the rebuild through the queue
    uv run reason8 workflow run --memory 19 --workers 6 --in-place

It takes the options of ``reason8 workflow plan``, makes the same plan and runs the same
checks first: when the plan refuses, it starts nothing and exits with 1; when there is
nothing to do, it says so in seconds, from the plan's cache. Otherwise doit runs the steps
in order, each only when a fresh plan still finds it out of date:

clean games
    ``reason8 clean-games --state-only``, here: it takes minutes and replaces its table in
    one rename. The workflow writes its record (`reason8.workflow.tracked`).
tables and samples
    ``reason8 context rebuild`` with the same options, which writes the records of its
    steps itself. It takes hours, so by default it goes through the job queue as one job
    on this host, and the run waits for it (`reason8.jobs.wait`): a pause of the host
    stops the job and the queue starts it again, and the rebuild goes on from what it
    finished. ``--in-place`` runs it here instead.

A step stopped halfway leaves no record, so the next run takes it up again. When the
steps have run, the run plans again: the rebuild makes the unit classes that clean games
needs, so a first build runs clean games in a second round. It ends with 0 when the plan
finds nothing left to do.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from doit.cmd_base import TaskLoader2
from doit.doit_cmd import DoitMain
from doit.loader import dict_to_task

from reason8.jobs import wait as waiting
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import Job, JobQueue, default_root, new_job_id
from reason8.paths import REPO_ROOT, data_dir
from reason8.workflow import cache, plan, tracked
from reason8.workflow.chain import REBUILD_STEPS
from reason8.workflow.plan import Plan

#: The plans a run makes at most: one more after the rebuild made the unit classes, one
#: more after clean games changed what the samples read.
ROUNDS = 3
#: Where doit keeps what it ran, beside the plan's cache.
DOIT_AREA = Path("cache") / "workflow-run"
#: Memory a queued rebuild asks for besides what `--memory` gives its workers: the
#: command's own process, which was not measured.
MAIN_PROCESS_GB = 6.0


def add_arguments(parser: argparse.ArgumentParser) -> None:
    plan.add_arguments(parser)
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="run the rebuild here, not as a job of the queue (a stop then ends the run)",
    )


def run(args: argparse.Namespace) -> int:
    area = data_dir() / DOIT_AREA
    area.mkdir(parents=True, exist_ok=True)
    with _only_run(area / "lock") as held:
        if not held:
            print(
                f"another workflow run, or a step one started, still runs on {data_dir()}: "
                "wait for it to end",
                flush=True,
            )
            return 1
        return _rounds(args, area)


def _rounds(args: argparse.Namespace, area: Path) -> int:
    progress = cache.Progress()
    for round_number in range(ROUNDS + 1):
        started = time.monotonic()
        made = plan.planned(args, progress, refresh=args.no_cache and round_number == 0)
        print(plan.render(made, seconds=time.monotonic() - started), flush=True)
        if made.failed:
            return 1
        if made.nothing_to_do:
            return 0
        if round_number == ROUNDS:
            break
        if not run_steps(args, progress, area):
            print("the build stopped: see the step that failed above", flush=True)
            return 1
        print(f"round {round_number + 1} done; planning again", flush=True)
    print(f"still work to do after {ROUNDS} rounds: a step changes what its record does not hold")
    return 1


def run_steps(args: argparse.Namespace, progress: cache.Progress, area: Path) -> bool:
    """Runs the steps that are out of date through doit; whether all of them succeeded."""

    def fresh() -> Plan:
        return plan.planned(args, progress, refresh=False)

    tasks = [
        {
            "name": "clean_games",
            "actions": [lambda: clean_games(args, fresh())],
            "uptodate": [lambda: not fresh().decisions["clean games"].builds],
            "verbosity": 2,
        },
        {
            "name": "tables_and_samples",
            "actions": [lambda: tables_and_samples(args, fresh())],
            "uptodate": [lambda: not _rebuilds(fresh())],
            "task_dep": ["clean_games"],
            "verbosity": 2,
        },
    ]
    dep_file = area / "doit.sqlite3"
    loader = _Tasks([dict_to_task(task) for task in tasks], dep_file)
    return DoitMain(loader, config_filenames=()).run(["run"]) == 0


def _rebuilds(made: Plan) -> bool:
    return any(made.decisions[step].builds for step in REBUILD_STEPS)


def clean_games(args: argparse.Namespace, made: Plan) -> bool:
    """Checks the clean games again and records what they were made from, unless the plan
    made just before refuses."""
    if made.failed:
        print(plan.render(made, seconds=0), flush=True)
        return False
    states = plan.clean_games_states(args)
    output = tracked.clean_games_output()
    inputs = tracked.clean_games_inputs(states)
    tracked.forget(output)
    if execute(_here(tracked.clean_games_command(states))) != 0:
        return False
    tracked.remember(output, inputs)
    return True


def tables_and_samples(args: argparse.Namespace, made: Plan) -> bool:
    """Runs ``context rebuild``, unless a plan after clean games refuses it."""
    if made.failed:
        print(plan.render(made, seconds=0), flush=True)
        return False
    command = ["context", "rebuild", *rebuild_options(args)]
    earlier = _unfinished(default_root(), _job_name(args))
    if args.in_place and earlier is not None:
        # the queue's job does not hold the run's lock: two rebuilds would write one table
        print(
            f"job {earlier.id} of an earlier run has not ended: wait for it, or cancel it "
            "(reason8 jobs cancel), before the rebuild runs here",
            flush=True,
        )
        return False
    if args.in_place:
        return execute(_here(command)) == 0
    return through_queue(args, made, command, earlier)


def rebuild_options(args: argparse.Namespace) -> list[str]:
    """The options of ``context rebuild`` that make the run the plan planned."""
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
    return options


def through_queue(
    args: argparse.Namespace, made: Plan, command: list[str], earlier: Job | None
) -> bool:
    """Adds the rebuild to the job queue as a job of this host, on this commit, and waits
    for it to be done; whether it was."""
    if made.host is None:
        print(
            f"no host of {default_root() / 'hosts.toml'} runs here, so the rebuild cannot go "
            "through the job queue: give --host, or run it here with --in-place",
            flush=True,
        )
        return False
    host = load_hosts(default_root() / "hosts.toml")[made.host]
    if not host.is_local:
        print(
            f"the rebuild reads and writes the data folder of this machine, and host "
            f"{made.host} is another one: run it there, or here with --in-place",
            flush=True,
        )
        return False
    if changed := uncommitted():
        print(
            "the job runs the committed code, and these files differ from it: "
            f"{', '.join(changed[:5])}; commit them, or run it here with --in-place",
            flush=True,
        )
        return False
    queue = JobQueue(default_root())
    name = _job_name(args)
    if earlier is not None:
        if earlier.commit != commit() or earlier.command != _job_command(command):
            print(
                f"job {earlier.id} of an earlier run has not ended and runs another commit "
                "or command: wait for it, or cancel it (reason8 jobs cancel)",
                flush=True,
            )
            return False
        print(f"job {earlier.id} of an earlier run has not ended; waiting for it", flush=True)
        return waiting.wait(queue, earlier.id).done
    estimates = [made.estimates[step] for step in REBUILD_STEPS if step in made.estimates]
    job = Job(
        id=new_job_id(name, 0, time.time()),
        name=name,
        command=_job_command(command),
        threads=max((estimate.processes for estimate in estimates), default=1),
        memory_gb=max((_with_main_process(estimate) for estimate in estimates), default=0.0),
        hosts=[made.host],
        commit=commit(),
        submitted=round(time.time(), 3),
    )
    queue.add([job])
    print(f"added job {job.id} to {queue.root}; waiting for it (reason8 jobs wait)", flush=True)
    return waiting.wait(queue, job.id).done


def _job_name(args: argparse.Namespace) -> str:
    return f"workflow-rebuild{args.suffix}"


def _unfinished(root: Path, name: str) -> Job | None:
    """The rebuild an earlier run added that has not ended, as a run stopped while it waited
    leaves it. A job is in no folder for a moment while it moves or gets a new priority, so
    the folders are read in the order a job moves both ways, several times."""
    if not (root / "queued").is_dir():
        return None  # no queue here, and none is made for a run in place
    queue = JobQueue(root)
    for read in range(waiting.MISSING_READS):
        if read:
            time.sleep(waiting.MISSING_SECONDS)
        for state in ("queued", "running", "queued"):
            for job in queue.jobs(state):
                if job.name == name:
                    return job
    return None


def _job_command(command: list[str]) -> str:
    return shlex.join(["env", f"REASON8_DATA_DIR={data_dir().absolute()}", "reason8", *command])


def _with_main_process(estimate: plan.Estimate) -> float:
    if estimate.main_process_known:
        return estimate.memory_gb
    return estimate.memory_gb + MAIN_PROCESS_GB


def execute(command: list[str]) -> int:
    """Runs a command here and returns its exit code. The command keeps the run's lock: when
    the run is killed, its steps hold the lock until they end too."""
    print(f"$ {shlex.join(command)}", flush=True)
    return subprocess.run(command, check=False, close_fds=False).returncode


@contextlib.contextmanager
def _only_run(path: Path) -> Iterator[bool]:
    """Holds the workflow's lock of the data directory while the run lasts, unless another
    run or a step it started holds it; whether it does. The lock belongs to the open file,
    which the steps inherit, so it lasts until the last of them ends."""
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        os.set_inheritable(descriptor, True)
        yield True
    finally:
        os.close(descriptor)


def uncommitted() -> list[str]:
    """The tracked files that differ from the commit a job would run."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return [line[3:] for line in status.splitlines() if line.strip()]


def commit() -> str:
    return _git("rev-parse", "HEAD").strip()


class _Tasks(TaskLoader2):
    """doit's tasks, given as they are, with doit's own record in the data directory."""

    def __init__(self, tasks: list, dep_file: Path) -> None:
        super().__init__()
        self.tasks = tasks
        self.dep_file = dep_file

    def load_doit_config(self) -> dict:
        # sqlite writes in transactions: a run killed while doit writes leaves its file whole
        return {"dep_file": str(self.dep_file), "backend": "sqlite3", "verbosity": 2}

    def load_tasks(self, cmd, pos_args) -> list:
        return self.tasks


def _here(command: list[str]) -> list[str]:
    """A ``reason8`` command run by this Python, so that it runs this code."""
    return [sys.executable, "-m", "reason8.cli", *command]


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), *arguments], capture_output=True, text=True, check=True
    ).stdout
