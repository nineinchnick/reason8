"""Cancel jobs, or put failed jobs back in the queue.

    uv run reason8 jobs cancel JOB [JOB ...]          # a job id, or a batch's name
    uv run reason8 jobs retry JOB [JOB ...]

A queued job moves to ``failed/`` at once. A running one is stopped by this command, as a
pause stops it, and then moves to ``failed/``; on a host that does not answer, the cancel is
recorded and carried out when the host answers again. ``retry`` moves failed jobs back to
the queue with their failures forgotten.
"""

from __future__ import annotations

import argparse
import os
import time

from reason8.jobs.dispatcher import HostWorker, add_root_argument
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import Job, JobQueue, default_root


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("jobs", nargs="+", help="job ids, or batch names")


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    hosts = load_hosts(queue.root / "hosts.toml")
    hosts_to_pass = set()
    for state, job in matching(queue, args.jobs, ("queued", "running")):
        if state == "queued":
            if cancel_queued(queue, job):
                print(f"{job.id}: cancelled")
            continue
        queue.request_cancel(job.id)
        with queue.lock(job.host):
            current = queue.read("running", job.id)
            if current is None:
                found = queue.find(job.id)
                if found is not None and found[0] == "queued" and cancel_queued(queue, found[1]):
                    print(f"{job.id}: cancelled")
                elif found is not None and found[1].cancelled:
                    print(f"{job.id}: cancelled")
                queue.clear_cancel(job.id)
                continue
            current.cancel_requested = True
            queue.write("running", current)
        hosts_to_pass.add(job.host)
        print(f"{job.id}: stopping on {job.host}")
    for name in sorted(hosts_to_pass):
        if not HostWorker(queue, hosts[name]).tick(force_probe=True, collect=False):
            print(f"{name} does not answer: its cancelled jobs stop when it does")
    return 0


def run_retry(args: argparse.Namespace) -> int:
    """Put failed jobs back in the queue, their failures forgotten."""
    queue = JobQueue(args.root or default_root())
    for _, job in matching(queue, args.jobs, ("failed",)):
        # A new attempt can rewrite the reports and files a collector is still reading.
        with queue.lock(f"collect-{job.host}"), queue.lock("failed"):
            current = queue.read("failed", job.id)
            if current is None or current.attempt != job.attempt:
                continue
            current.failures = 0
            current.cancel_requested = False
            current.finished = None
            current.collection = None
            current.reason = "retried by hand"
            queue.clear_cancel(current.id)
            queue.move(current, "failed", "queued", "retried")
        print(f"{job.id}: queued again")
    return 0


def matching(queue: JobQueue, names: list[str], states: tuple[str, ...]) -> list[tuple[str, Job]]:
    found = [
        (state, job)
        for state in states
        for job in queue.jobs(state)
        if job.id in names or job.batch in names or job.name in names
    ]
    if not found:
        raise SystemExit(f"no {' or '.join(states)} job matches {', '.join(names)}")
    return found


def cancel_queued(queue: JobQueue, job: Job) -> bool:
    """Move a queued job to ``failed/``; ``False`` when a host claimed it first."""
    try:
        os.rename(queue.path("queued", job.id), queue.path("failed", job.id))
    except FileNotFoundError:
        return False
    job.finished = round(time.time(), 3)
    job.reason = "cancelled"
    job.cancel_requested = True
    queue.write("failed", job)
    queue.log("cancelled", job=job.id)
    return True
