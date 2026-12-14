"""Change the priority of jobs that wait or run, by their name.

    uv run reason8 jobs reprioritize filler 'resim-*'     # bulk re-simulation makes room
    uv run reason8 jobs reprioritize urgent eval-candidate-3

A pattern matches a job's name, batch or id, with ``*`` and ``?`` as in the shell (quote it).
A queued job starts in its new order on the dispatcher's next pass; a running job keeps
running, and as ``filler`` it may be stopped and queued again to make room for others.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fnmatch import fnmatchcase

from reason8.jobs.dispatcher import add_root_argument
from reason8.jobs.queue import PRIORITIES, Job, JobQueue, default_root


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("priority", choices=PRIORITIES, help="the new priority")
    parser.add_argument("patterns", nargs="+", help="names, batches or ids; * and ? match")


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    changed: Counter[str] = Counter()
    for job in queue.jobs("queued"):
        if not matches(job, args.patterns) or job.priority == args.priority:
            continue
        if queue.update_queued(job.id, lambda queued: set_priority(queued, args.priority)):
            changed["queued"] += 1
    for job in queue.jobs("running"):
        if not matches(job, args.patterns) or job.priority == args.priority:
            continue
        with queue.lock(job.host or "unknown"):
            current = queue.read("running", job.id)
            if current is None:
                continue
            current.priority = args.priority
            queue.write("running", current)
        changed["running"] += 1
    if not changed:
        raise SystemExit(
            f"no queued or running job that is not {args.priority} yet matches"
            f" {', '.join(args.patterns)}"
        )
    queue.log("reprioritized", priority=args.priority, patterns=args.patterns, **changed)
    print(f"{args.priority}: {changed['queued']} queued and {changed['running']} running jobs")
    return 0


def matches(job: Job, patterns: list[str]) -> bool:
    names = [job.id, job.name, job.batch or ""]
    return any(fnmatchcase(name, pattern) for name in names for pattern in patterns)


def set_priority(job: Job, priority: str) -> None:
    job.priority = priority
