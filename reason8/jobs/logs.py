"""Show the end of a job's output.

    uv run reason8 jobs logs JOB              # the attempt running now, or the last one
    uv run reason8 jobs logs JOB --lines 200

The output of a running or finished attempt is read from its host. When the host does not
answer, the ends of the failed attempts' output kept in the job's record are shown instead.
"""

from __future__ import annotations

import argparse

from reason8.jobs.dispatcher import HostWorker, add_root_argument
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import JobQueue, default_root
from reason8.jobs.transport import HelperError, Unreachable, call_helper


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("job", help="a job id or name")
    parser.add_argument("--lines", type=int, default=40, help="lines from the end")


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    hosts = load_hosts(queue.root / "hosts.toml")
    found = queue.find(args.job) or next(
        (
            (state, job)
            for state in ("running", "queued", "done", "failed")
            for job in queue.jobs(state)
            if job.name == args.job
        ),
        None,
    )
    if found is None:
        raise SystemExit(f"no job {args.job}")
    state, job = found
    host_name = job.host or (job.history[-1]["host"] if job.history else None)
    print(f"{job.id}: {state}, attempt {job.attempt}, host {host_name or '-'}")
    if host_name in hosts and job.attempt:
        worker = HostWorker(queue, hosts[host_name])
        try:
            result = call_helper(
                hosts[host_name],
                {"action": "tail", "path": worker.prefix(job) + ".log", "lines": args.lines},
            )
            print(result["text"])
            return 0
        except (Unreachable, HelperError) as error:
            print(f"(no output from the host: {error})")
    for entry in job.history:
        print(f"--- attempt {entry['attempt']} on {entry['host']}: {entry['reason']}")
        print(entry.get("log") or "(no output kept)")
    return 0
