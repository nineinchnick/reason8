"""Whether a host is paused, for work started outside the queue.

    uv run reason8 jobs is-paused fractal                    # exit 0 when paused, 1 when not
    uv run reason8 jobs is-paused fractal --assert-running   # exit 0 when it may work, else not

``jobs pause`` stops the queue's own jobs. A training, sample build or script started by hand
asks here before its next epoch or chunk and stops by itself. In a shell script use
``--assert-running``, which also stops the script when the check itself fails:

    uv run reason8 jobs is-paused fractal --assert-running || exit 1

In Python, `require_unpaused` raises `HostPaused`:

    require_unpaused("fractal")

The queue asked is the first of these:

1. the one of ``--root``, or of ``REASON8_DATA_DIR`` without it. It has to be there;
2. in a linked git worktree, the main checkout's, also when the worktree has a queue of its own;
3. this checkout's.

So a worktree's own queue is asked only when it is named, here from the worktree's folder:

    uv run reason8 jobs is-paused fractal --root data/jobs

Both forms of the command exit with 2, and Python raises `CannotTell`, when the queue named is
not there, when git's files or the folders on the way to a queue cannot be read, and when
``hosts.toml`` does not name the host or cannot be read to tell. Only a machine where no queue
was named and none is found has nothing to obey, and a running job of the queue on another host,
which the queue itself stops.

A host nobody paused or resumed yet is paused when ``hosts.toml`` marks it attended, as in the
queue. When its pause record is damaged, the host counts as paused, for the dispatcher too. So
does a host with a recorded pause when ``hosts.toml`` cannot be read. How to repair the records
without starting jobs meanwhile: "Repairing damaged pause records" in docs/reference/machines.md.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from reason8.jobs.dispatcher import add_root_argument
from reason8.jobs.hosts import host_tables
from reason8.jobs.queue import (
    HOST_STATE_FILE,
    HOSTS_FILE,
    default_root,
    pause_record,
    read_host_state,
)
from reason8.jobs.remote import TOKEN_VARIABLE, attempt_state
from reason8.jobs.status import pause_note
from reason8.paths import is_present, main_checkout


class HostPaused(Exception):
    """The host is paused, so no new work may start on it."""


class CannotTell(Exception):
    """The question names a queue or a host that does not exist, or that cannot be looked up."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("host", help="a host of hosts.toml")
    parser.add_argument(
        "--assert-running",
        action="store_true",
        help="exit 0 when the host is not paused and 1, saying why, when it is",
    )


def run(args: argparse.Namespace) -> int:
    try:
        reason = pause_reason(args.host, args.root)
        if reason is None and find_queue(args.root) is None:
            print(f"no job queue here: nothing can pause {args.host}", file=sys.stderr)
    except CannotTell as error:
        print(error, file=sys.stderr)
        return 2
    if args.assert_running:
        if reason is None:
            return 0
        print(reason, file=sys.stderr)
        return 1
    print(reason or f"{args.host} is not paused")
    return 1 if reason is None else 0


def require_unpaused(host_name: str, root: Path | None = None) -> None:
    reason = pause_reason(host_name, root)
    if reason is not None:
        raise HostPaused(reason)


def host_paused(host_name: str, root: Path | None = None) -> bool:
    return pause_reason(host_name, root) is not None


def pause_reason(host_name: str, root: Path | None = None) -> str | None:
    """Who paused the host, when and why, or ``None`` when it may work. It only reads: asking
    creates no queue on a machine that has none."""
    root = find_queue(root)
    if root is None:
        return None
    try:
        hosts, unreadable = host_tables(root / HOSTS_FILE), None
    except (OSError, ValueError) as error:
        hosts, unreadable = None, error
    if hosts is not None and host_name not in hosts:
        raise CannotTell(f"no such host: {host_name} (hosts: {', '.join(hosts)})")
    try:
        record = pause_record(read_host_state(root / HOST_STATE_FILE), host_name)
    except (OSError, ValueError) as error:
        return (
            f"{host_name} counts as paused: cannot read the queue's records: {error}"
            " (to repair them see docs/reference/machines.md)"
        )
    if hosts is None and (record is None or not record["paused"]):
        # a resume outlives the host's removal from the settings, so it does not vouch for it
        raise CannotTell(f"cannot tell whether {host_name} is a host: {unreadable}")
    paused = record["paused"] if record is not None else hosts[host_name].get("attended", False)
    return f"{host_name} {pause_note(record, time.time())}" if paused else None


def find_queue(root: Path | None = None) -> Path | None:
    """The folder of the queue to ask; ``None`` when this machine has none."""
    if root is not None:
        if not is_queue(root):
            raise CannotTell(f"no job queue at {root}")
        return root
    data = os.environ.get("REASON8_DATA_DIR")
    if data:
        if is_queue(default_root()):
            return default_root()
        if runs_in_a_job():
            return None  # the queue started this job and stops it at a pause
        raise CannotTell(f"no job queue at {default_root()}, from REASON8_DATA_DIR={data}")
    try:
        main = main_checkout()
    except (OSError, ValueError) as error:
        raise CannotTell(f"cannot find the main checkout's job queue: {error}") from error
    # the main checkout's first: a `jobs` command run in a worktree leaves an empty queue there
    candidates = [main / "data" / "jobs"] if main else []
    return next((path for path in (*candidates, default_root()) if is_queue(path)), None)


def is_queue(root: Path) -> bool:
    try:
        # both, so that a record that cannot be reached is not taken for none
        return any([is_present(root / HOSTS_FILE), is_present(root / HOST_STATE_FILE)])
    except OSError as error:
        raise CannotTell(f"cannot tell whether a job queue is at {root}: {error}") from error


def runs_in_a_job() -> bool:
    """Whether the queue started this process and still follows it. A shell opened in a job keeps
    the job's variables after its end, so the attempt's own record has to say that it runs."""
    job_id = os.environ.get("REASON8_JOB_ID")
    attempt = os.environ.get("REASON8_JOB_ATTEMPT")
    work_directory = os.environ.get("REASON8_JOB_DIR")
    token = os.environ.get(TOKEN_VARIABLE)
    if not (job_id and attempt and work_directory) or token != f"{job_id}.{attempt}":
        return False
    job_directory = Path(work_directory).parent
    if job_directory.name != job_id:
        return False
    try:
        state = attempt_state(str(job_directory / f"attempt-{attempt}"), token, processes={})
    except OSError, ValueError, KeyError, TypeError:
        return False
    return state["state"] == "running"
