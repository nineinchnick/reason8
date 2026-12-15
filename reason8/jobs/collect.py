"""Collect finished jobs' outputs now, or declare what to collect for jobs already queued.

    uv run reason8 jobs collect                  # every host, before the MacBook leaves
    uv run reason8 jobs collect orb              # one host
    uv run reason8 jobs collect 'export-*'
    uv run reason8 jobs set-collect 'export-*' --collect exports exports \\
        --collect-files out/collect.txt

The dispatcher collects by itself (`reason8.jobs.collection`); ``collect`` is for when it
cannot wait: right before a host leaves, or to try again a job whose collection failed or
found a conflict. It runs in the foreground, one copy per host at a time (it waits for the
dispatcher's copy of that host to end), also on a paused host; a pause asked for while it runs
stops it as it stops the dispatcher's copy. A name is a host, or a pattern matching a job's
name, batch or id (``*`` and ``?``, quoted).

``set-collect`` gives jobs that wait, run or are done the declarations ``jobs add --collect``
would have given them, replacing the ones they had; a done job is then collected by the
dispatcher. ``--collect SOURCE TARGET`` (repeat for more): SOURCE is a file or folder on the
host, relative to its data folder (``data_directory`` in ``hosts.toml``, or its
``REASON8_DATA_DIR``) or absolute; TARGET is a folder under Fractal's data folder.
``--collect-files LIST`` brings only the paths LIST names (relative to SOURCE, one a line),
where LIST is a file the job leaves among its results (``--result``). ``--collect-remove``
removes the host's copies once Fractal's are verified.

With ``--collect-on-failure``, the last attempt can publish completed files even on a
nonzero exit. The host must write LIST afresh in REASON8_JOB_DIR. Only listed files are
collected. They stay on the host too. Cancelled jobs are excluded.
"""

from __future__ import annotations

import argparse
import signal
import threading

from reason8.jobs.collection import Collector, Declaration, pending_collections
from reason8.jobs.dispatcher import add_root_argument
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import Job, JobQueue, default_root
from reason8.jobs.reprioritize import matches


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("names", nargs="*", help="hosts or job patterns (default: everything)")


def add_set_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("patterns", nargs="+", help="names, batches or ids; * and ? match")
    add_declaration_arguments(parser, required=True)


def add_declaration_arguments(parser: argparse.ArgumentParser, required: bool = False) -> None:
    parser.add_argument(
        "--collect",
        nargs=2,
        action="append",
        default=[],
        required=required,
        metavar=("SOURCE", "TARGET"),
        help="bring SOURCE on the host (data-relative or absolute) to TARGET under Fractal's data",
    )
    parser.add_argument(
        "--collect-files",
        metavar="LIST",
        help="only the paths this file of the job's results lists (one --collect only)",
    )
    parser.add_argument(
        "--collect-on-failure",
        action="store_true",
        help="also collect files listed by the last attempt after a nonzero exit",
    )
    parser.add_argument(
        "--collect-remove",
        action="store_true",
        help="remove the host's copies once Fractal's are verified",
    )


def declarations(args: argparse.Namespace) -> list[dict]:
    if args.collect_on_failure and (not args.collect_files or args.collect_remove):
        raise SystemExit("--collect-on-failure needs --collect-files and keeps the host copies")
    if args.collect_files and len(args.collect) != 1:
        raise SystemExit("--collect-files goes with exactly one --collect")
    try:
        return [
            Declaration(
                source=source,
                target=target,
                files=args.collect_files,
                remove_source=args.collect_remove,
            ).to_dict()
            for source, target in args.collect
        ]
    except ValueError as error:
        raise SystemExit(str(error)) from None


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    hosts = load_hosts(queue.root / "hosts.toml")
    host_names = [name for name in args.names if name in hosts]
    patterns = [name for name in args.names if name not in hosts]
    pending = pending_collections(queue)
    if args.names:
        pending = [
            job
            for job in pending
            if job.host in host_names or (patterns and matches(job, patterns))
        ]
    by_host: dict[str, list[Job]] = {}
    for job in pending:
        by_host.setdefault(job.host or "unknown", []).append(job)
    if not by_host:
        print("nothing waits to be collected")
        return 0
    stopping = threading.Event()
    for signal_number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signal_number, lambda *_: stopping.set())
    printing = threading.Lock()

    def report(line: str) -> None:
        with printing:
            print(line, flush=True)

    totals: dict[str, int] = {"collected": 0, "not collected": 0}

    def collect_host(name: str, jobs: list[Job]) -> None:
        if name not in hosts:
            report(f"{name}: not in hosts.toml, {len(jobs)} jobs skipped")
            totals["not collected"] += len(jobs)
            return
        collector = Collector(queue, hosts[name], hosts, should_stop=stopping.is_set)
        outcomes = collector.collect_now(jobs, report)
        with printing:
            for outcome, count in outcomes.items():
                totals[outcome] += count

    threads = [
        threading.Thread(target=collect_host, args=(name, jobs), daemon=True)
        for name, jobs in by_host.items()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        while thread.is_alive():
            thread.join(0.2)
    waiting = sum(len(jobs) for jobs in by_host.values()) - sum(totals.values())
    print(
        f"collected {totals['collected']} jobs, {totals['not collected']} not collected"
        + (f", {waiting} not tried (host held or stopped)" if waiting else "")
    )
    return 0 if totals["collected"] == sum(len(jobs) for jobs in by_host.values()) else 1


def run_set(args: argparse.Namespace) -> int:
    """Declare outputs by name pattern, including failed jobs with --collect-on-failure."""
    queue = JobQueue(args.root or default_root())
    wanted = declarations(args)
    changed = {"queued": 0, "running": 0, "done": 0, "failed": 0}

    def change(job: Job) -> None:
        job.collect = wanted
        job.collect_on_failure = args.collect_on_failure

    for job in queue.jobs("queued"):
        if matches(job, args.patterns) and queue.update_queued(job.id, change):
            changed["queued"] += 1
    for job in queue.jobs("running"):
        if not matches(job, args.patterns):
            continue
        with queue.lock(job.host or "unknown"):
            current = queue.read("running", job.id)
            if current is None:
                continue
            change(current)
            queue.write("running", current)
        changed["running"] += 1
    for state in ("done", "failed"):
        with queue.lock(state):
            for job in queue.jobs(state):
                if not matches(job, args.patterns):
                    continue
                was_enabled = job.can_collect_after_failure
                change(job)
                if state == "failed" and not (was_enabled or job.can_collect_after_failure):
                    continue
                queue.write(state, job)
                changed[state] += 1
    if not any(changed.values()):
        raise SystemExit(f"no eligible job matches {', '.join(args.patterns)}")
    queue.log("collect set", patterns=args.patterns, declarations=wanted, **changed)
    print(
        f"collect set for {changed['queued']} queued, {changed['running']} running and"
        f" {changed['done']} done jobs"
        + (f", {changed['failed']} failed jobs" if changed["failed"] else "")
    )
    return 0
