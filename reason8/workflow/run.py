"""Build what the plan says is not up to date, and nothing else.

Usage::

    uv run reason8 workflow run --memory 24 --workers 6       # the rebuild through the queue
    uv run reason8 workflow run --memory 24 --workers 6 --in-place

It takes the options of ``reason8 workflow plan``, makes the same plan and runs the same
checks first: when the plan refuses, it starts nothing and exits with 1; when there is
nothing to do, it says so in seconds, from the plan's cache. It renews the records the
plan marks to renew (`reason8.workflow.renewals`) and plans again. Otherwise doit runs the
tracked steps in the order of the chain, each only when a fresh plan still finds it out of
date:

a tracked step whose command keeps no record, such as clean games
    its command, here, and the record the workflow writes around it
    (`reason8.workflow.steps`). Clean games takes minutes and replaces its table in one
    rename.
the steps of the rebuild, the tables and samples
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
from collections.abc import Callable, Iterator
from pathlib import Path

from doit.cmd_base import TaskLoader2
from doit.doit_cmd import DoitMain
from doit.loader import dict_to_task

from reason8.jobs import wait as waiting
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import Job, JobQueue, default_root, new_job_id
from reason8.paths import REPO_ROOT, data_dir
from reason8.workflow import (
    cache,
    comparison,
    plan,
    publication,
    rebuild_steps,
    records,
    renewals,
    steps,
)
from reason8.workflow.plan import Plan

#: The plans a run makes at most: one more after a comparison, one more after the records
#: it allows are renewed, one more after the rebuild made the unit classes, one more after
#: clean games changed what the samples read.
ROUNDS = 5
#: The task that runs all of the rebuild's steps in one ``context rebuild``.
REBUILD_TASK = "tables_and_samples"
#: the start of the name of the job a run adds for the rebuild, the suffix after it
JOB_NAME = "workflow-rebuild"
#: the same of the job that compares a few games built with changed code
COMPARE_JOB = "workflow-compare"
PRODUCT_JOB = "workflow-product-"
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
        # A stopped parent leaves its candidate job in the queue. It still reads
        # the previous steps, even when the new run only rebuilds samples.
        if earlier := _unfinished(default_root(), PRODUCT_JOB):
            print(f"waiting for {earlier.id} before changing its inputs", flush=True)
            if not waiting.wait(JobQueue(default_root()), earlier.id).done:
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
        for step in made.steps:
            if step.product and made.decisions[step.name].action is records.Action.REUSE:
                publication.finish_publication(step)
        if made.nothing_to_do:
            return 0
        if (
            getattr(args, "candidate", None)
            and made.decisions["clean games"].action is records.Action.LEFT_OUT
            and made.decisions["policy"].action is records.Action.REUSE
        ):
            from reason8.analysis import army

            if not _earlier_rebuild_ended(args):
                return 1
            host = plan._host(args.host)
            if host and host.name in JobQueue(default_root()).paused_hosts([host]):
                print(f"{host.name} is paused, leaving unit classes unchanged", flush=True)
                return 1
            policy = next(step.output for step in made.steps if step.name == "policy")
            army.prepare_classes(data_dir(), policy)
            continue
        if (_renews(made) or _compares(made)) and not _earlier_rebuild_ended(args):
            return 1
        if renew_records(made):
            print("records renewed; planning again", flush=True)
            continue
        if _compares(made):
            if not compare_steps(args, made):
                print("the comparison stopped: see what failed above", flush=True)
                return 1
            print("compared; planning again", flush=True)
            continue
        if round_number == ROUNDS:
            break
        if not run_steps(args, progress, area, made):
            print("the build stopped: see the step that failed above", flush=True)
            return 1
        print(f"round {round_number + 1} done; planning again", flush=True)
    print(f"still work to do after {ROUNDS} rounds: a step changes what its record does not hold")
    return 1


def renew_records(made: Plan) -> bool:
    """Renews, in the order of the chain, the records the plan found only changed in ways
    that count as the same; whether it renewed any. Each is checked again from what is on
    disk now, not from the plan's foresight, so that a record is renewed only after the
    ones before it were."""
    by_name = {step.name: step for step in made.steps}
    renewed = False
    for step in made.steps:
        decision = made.decisions.get(step.name)
        if decision is None or decision.action is not records.Action.RENEW:
            continue
        inputs = steps.fingerprints_of(step)
        renewal = renewals.check(step, inputs, {}, by_name)
        # a renewal that waits for a comparison again, its verdict gone, is no renewal
        if renewal.decision is None or renewal.decision.action is not records.Action.RENEW:
            print(f"{step.title}: not renewed, {renewal.note or 'it changed since the plan'}")
            continue
        renewals.renew(step, inputs)
        print(f"{step.title}: record renewed", flush=True)
        renewed = True
    return renewed


def run_steps(args: argparse.Namespace, progress: cache.Progress, area: Path, made: Plan) -> bool:
    """Runs the steps that are out of date through doit; whether all of them succeeded. Each
    tracked step whose record the workflow writes is a task, and the rebuild's steps, whose
    command writes their records, are one, all in the order of the chain."""

    def fresh() -> Plan:
        return plan.planned(args, progress, refresh=False)

    if not _earlier_rebuild_ended(args):
        return False
    tasks: list[dict] = []
    rebuild_task: dict | None = None
    # The rebuild may have created unit classes. Let clean games recheck
    # the selection before any candidate starts training on those samples.
    preparing_inputs = any(
        not step.product and made.decisions[step.name].builds for step in made.steps
    )
    for step in made.steps:
        if not step.tracked or (step.product and preparing_inputs):
            continue
        if not step.keeps_record:
            task = _own_task(step.name, fresh, args)
        elif rebuild_task is not None and tasks[-1] is rebuild_task:
            continue
        elif rebuild_task is not None:
            # one `context rebuild` runs them all, so nothing can run between two of them
            raise ValueError(f"{step.name} is a step of the rebuild apart from the others")
        else:
            task = {
                "name": REBUILD_TASK,
                "actions": [lambda: tables_and_samples(args, fresh())],
                "uptodate": [lambda: not _rebuilds(fresh())],
            }
        if any(task["name"] == earlier["name"] for earlier in tasks):
            raise ValueError(f"{step.name} is a task named {task['name']} again")
        task_dep = [tasks[-1]["name"]] if tasks else []
        tasks.append({**task, "task_dep": task_dep, "verbosity": 2})
        if step.keeps_record:
            rebuild_task = tasks[-1]
    dep_file = area / "doit.sqlite3"
    loader = _Tasks([dict_to_task(task) for task in tasks], dep_file)
    return DoitMain(loader, config_filenames=()).run(["run"]) == 0


def _earlier_rebuild_ended(args: argparse.Namespace) -> bool:
    """Waits for the rebuild or comparison an earlier run queued before any step changes
    what it reads, when it is the job this run would queue; whether it was done. A run
    stopped while it waited leaves its job in the queue, and a comparison reads the tables
    and writes the folder a comparison here would."""
    for prefix, command in (
        (JOB_NAME, list(rebuild_steps.command(args))),
        (COMPARE_JOB, _compare_command(args)),
    ):
        earlier = _unfinished(default_root(), prefix)
        if earlier is None:
            continue
        if args.in_place or earlier.commit != commit() or earlier.command != _job_command(command):
            print(
                f"job {earlier.id} of an earlier run has not ended, and the steps would change "
                "what it reads: wait for it, or cancel it (reason8 jobs cancel)",
                flush=True,
            )
            return False
        print(f"job {earlier.id} of an earlier run has not ended; waiting for it", flush=True)
        if not waiting.wait(JobQueue(default_root()), earlier.id).done:
            return False
    return True


def _own_task(name: str, fresh: Callable[[], Plan], args: argparse.Namespace) -> dict:
    return {
        "name": name.replace(" ", "_"),
        "actions": [lambda: run_recorded(name, fresh(), args)],
        "uptodate": [lambda: not fresh().decisions[name].builds],
    }


def _compares(made: Plan) -> bool:
    return any(decision.action is records.Action.COMPARE for decision in made.decisions.values())


def compare_steps(args: argparse.Namespace, made: Plan) -> bool:
    """Runs ``workflow compare`` with the rebuild's options, through the queue or here;
    whether it ended well. It writes the verdicts the next plan reads."""
    command = _compare_command(args)
    if args.in_place:
        return execute(_here(command)) == 0
    return queue_and_wait(
        made,
        f"{COMPARE_JOB}{args.suffix}",
        command,
        _unfinished(default_root(), COMPARE_JOB),
        threads=comparison.JOB_THREADS,
        memory_gb=comparison.JOB_MEMORY_GB,
    )


def _compare_command(args: argparse.Namespace) -> list[str]:
    command = ["workflow", "compare", *rebuild_steps.command(args)[2:]]
    command.remove("--replace")
    return command


def _renews(made: Plan) -> bool:
    return any(decision.action is records.Action.RENEW for decision in made.decisions.values())


def _rebuilds(made: Plan) -> bool:
    return any(made.decisions[step.name].builds for step in made.steps if step.keeps_record)


def run_recorded(name: str, made: Plan, args: argparse.Namespace) -> bool:
    """Runs the command of step `name` and records what the step was made from, unless the
    plan made just before refuses."""
    if made.failed:
        print(plan.render(made, seconds=0), flush=True)
        return False
    step = next(step for step in made.steps if step.name == name)
    if step.product and any(
        made.decisions[dep].action is not records.Action.REUSE for dep in step.product.depends
    ):
        print(f"{name}: prerequisite changed during the run, plan again", flush=True)
        return False
    inputs = steps.fingerprints_of(step)
    if step.product:
        expected = publication.digest(inputs)
        if args.in_place:
            return publication.build_and_publish(step, expected)
        estimate = made.estimates[name]
        return queue_and_wait(
            made,
            PRODUCT_JOB + name,
            [*step.command, "--expected", expected],
            None,
            threads=step.measured.processes or estimate.processes,
            memory_gb=_with_main_process(estimate),
            gpu=step.product.gpu,
            reads=tuple(dep.output for dep in made.steps if dep.name in step.product.depends),
        )
    steps.forget(step.output)
    if execute(_here(list(step.command))) != 0:
        return False
    steps.remember(step.output, inputs)
    return True


def tables_and_samples(args: argparse.Namespace, made: Plan) -> bool:
    """Runs ``context rebuild``, unless a plan after clean games refuses it."""
    if made.failed:
        print(plan.render(made, seconds=0), flush=True)
        return False
    command = list(rebuild_steps.command(args))
    earlier = _unfinished(default_root())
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


def through_queue(
    args: argparse.Namespace, made: Plan, command: list[str], earlier: Job | None
) -> bool:
    """Adds the rebuild to the job queue as a job of this host, on this commit, and waits
    for it to be done; whether it was."""
    estimates = [
        made.estimates[step.name]
        for step in made.steps
        if step.keeps_record and step.name in made.estimates
    ]
    return queue_and_wait(
        made,
        _job_name(args),
        command,
        earlier,
        threads=max((estimate.processes for estimate in estimates), default=1),
        memory_gb=max((_with_main_process(estimate) for estimate in estimates), default=0.0),
    )


def queue_and_wait(
    made: Plan,
    name: str,
    command: list[str],
    earlier: Job | None,
    *,
    threads: int,
    memory_gb: float,
    gpu: bool = False,
    reads: tuple[Path, ...] = (),
) -> bool:
    """Adds `command` to the job queue as job `name` of this host, on this commit, and waits
    for it to be done, or for `earlier`, the same job an earlier run added; whether it was."""
    if made.host is None:
        print(
            f"no host of {default_root() / 'hosts.toml'} runs here, so job {name} cannot go "
            "through the job queue: give --host, or run it here with --in-place",
            flush=True,
        )
        return False
    host = load_hosts(default_root() / "hosts.toml")[made.host]
    if not host.is_local:
        print(
            f"job {name} reads and writes the data folder of this machine, and host "
            f"{made.host} is another one: run it there, or here with --in-place",
            flush=True,
        )
        return False
    if gpu and not host.gpu:
        print(f"job {name} requires a GPU on {host.name}", flush=True)
        return False
    if changed := uncommitted():
        print(
            "the job runs the committed code, and these files differ from it: "
            f"{', '.join(changed[:5])}; commit them, or run it here with --in-place",
            flush=True,
        )
        return False
    queue = JobQueue(default_root())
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
    job = Job(
        id=new_job_id(name, 0, time.time()),
        name=name,
        command=_job_command(command),
        reads=[str(path.absolute()) for path in reads],
        threads=threads,
        memory_gb=memory_gb,
        gpu=gpu,
        hosts=[made.host],
        commit=commit(),
        submitted=round(time.time(), 3),
    )
    queue.add([job])
    print(f"added job {job.id} to {queue.root}; waiting for it (reason8 jobs wait)", flush=True)
    return waiting.wait(queue, job.id).done


def _job_name(args: argparse.Namespace) -> str:
    return f"{JOB_NAME}{args.suffix}"


def _unfinished(root: Path, prefix: str = JOB_NAME) -> Job | None:
    """The rebuild an earlier run added that has not ended, as a run stopped while it waited
    leaves it, whatever its suffix: the rebuilds of all suffixes read the one clean games
    table and unit classes. A job is in no folder for a moment while it moves or gets a new
    priority, so the folders are read in the order a job moves both ways, several times."""
    if not (root / "queued").is_dir():
        return None  # no queue here, and none is made for a run in place
    queue = JobQueue(root)
    for read in range(waiting.MISSING_READS):
        if read:
            time.sleep(waiting.MISSING_SECONDS)
        for state in ("queued", "running", "queued"):
            for job in queue.jobs(state):
                if job.name.startswith(prefix):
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
    """Files present in this checkout that differ from the commit a job would run."""
    status = _git("status", "--porcelain", "--untracked-files=all")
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
