"""Wait for jobs of the queue to end, saying where they are meanwhile.

    uv run reason8 jobs wait 20261219-010203-rebuild-0

A job ends when it is done or has failed for good; a pause sends it back to the queue, and
the wait goes on until a host runs it again. It prints a line whenever a job moves, and
every ``--every`` seconds one with where each job is, so that a wait of hours is never
silent. It exits with 0 when every job is done, 1 when one failed or was cancelled, and 2
when a job is not in the queue at all. A cancelled job counts as failed, as the queue
keeps it.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from reason8.jobs.dispatcher import add_root_argument
from reason8.jobs.queue import Job, JobQueue, default_root

#: How often the queue's folders are read while waiting.
POLL_SECONDS = 5.0
#: How often a line says where each job is when none moved.
EVERY_SECONDS = 60.0
#: The reads in a row, this far apart, that must miss a job for it to be missing.
MISSING_READS = 3
MISSING_SECONDS = 0.5


@dataclass(frozen=True)
class Ended:
    """A job that is done, or failed for good, as the queue last recorded it."""

    job: Job
    state: str

    @property
    def done(self) -> bool:
        return self.state == "done"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("jobs", nargs="+", metavar="JOB", help="the ids of the jobs")
    parser.add_argument(
        "--every",
        type=float,
        default=EVERY_SECONDS,
        help=f"seconds between lines when nothing moves (default {EVERY_SECONDS:.0f})",
    )


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    try:
        ended = wait_all(queue, args.jobs, every_seconds=args.every)
    except LookupError as error:
        print(error, file=sys.stderr)
        return 2
    return 0 if all(end.done for end in ended) else 1


def wait(queue: JobQueue, job_id: str, **settings) -> Ended:
    """Waits until the job is done or failed, and returns it (`wait_all`)."""
    (ended,) = wait_all(queue, [job_id], **settings)
    return ended


def wait_all(
    queue: JobQueue,
    job_ids: Sequence[str],
    *,
    poll_seconds: float = POLL_SECONDS,
    every_seconds: float = EVERY_SECONDS,
    say: Callable[[str], None] = lambda line: print(line, file=sys.stderr, flush=True),
    sleep: Callable[[float], None] = time.sleep,
) -> list[Ended]:
    """Waits until every job is done or failed, and returns them in the order given; raises
    `LookupError` as soon as one is in none of the queue's folders."""
    job_ids = list(dict.fromkeys(job_ids))
    last: dict[str, tuple[str, int, str | None]] = {}
    ended: dict[str, Ended] = {}
    said = time.monotonic()
    while True:
        heartbeat = time.monotonic() - said >= every_seconds
        for job_id in job_ids:
            if job_id in ended:
                continue
            state, job = _find(queue, job_id, sleep)
            where = (state, job.attempt, job.host)
            if where != last.get(job_id) or heartbeat:
                say(f"job {job.name} ({job.id}): {describe(state, job)}")
                last[job_id] = where
            if state in ("done", "failed"):
                ended[job_id] = Ended(job, state)
        if heartbeat:
            said = time.monotonic()
        if len(ended) == len(job_ids):
            return [ended[job_id] for job_id in job_ids]
        sleep(poll_seconds)


def _find(queue: JobQueue, job_id: str, sleep: Callable[[float], None]) -> tuple[str, Job]:
    """The job's folder and record. A job is in no folder for a moment while it moves (a
    pause reads the running ones after the queued ones, a new priority takes a queued one out
    and puts it back), so it is missing only when several reads in a row miss it."""
    for read in range(MISSING_READS):
        if read:
            sleep(MISSING_SECONDS)
        if (found := queue.find(job_id)) is not None:
            return found
    raise LookupError(f"no job {job_id} in {queue.root}")


def describe(state: str, job: Job) -> str:
    match state:
        case "queued" if job.attempt:
            return f"queued again after attempt {job.attempt} ({job.reason or 'stopped'})"
        case "queued":
            return "queued, waiting for a host"
        case "running":
            since = f" for {_duration(time.time() - job.launched)}" if job.launched else ""
            return f"running on {job.host}{since}, attempt {job.attempt}"
        case "done":
            return f"done on {job.host}"
        case "failed":
            return f"failed after {job.failures} failures ({job.reason or 'no reason given'})"
        case _:
            return state


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}"
