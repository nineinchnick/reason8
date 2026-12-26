"""What runs where: one screen for the hosts, the running jobs and the queue.

    uv run reason8 jobs status
    uv run reason8 jobs status -v   # individual attempts, process IDs and full failure IDs

The summary shows queue totals, host resources, and running work in priority order. Each
running batch has one row with its job counts, oldest running attempt, jobs per hour
over the last two hours and estimated finish in local time.
The queue head can wait while another job fits. Holds, collections and recent failures
include the reason when known. Host readings come from the dispatcher's last pass on
each host (``<data>/jobs/hosts/``). The "seen" column gives the age of the last reply.
"""

from __future__ import annotations

import argparse
import json
import shutil
import textwrap
import time
from collections import Counter
from collections.abc import Iterable
from itertools import chain

from reason8.jobs.collection import needs_collection
from reason8.jobs.dispatcher import add_root_argument, queued_since
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import (
    PRIORITIES,
    HostPause,
    Job,
    JobQueue,
    default_root,
    start_order,
)

RATE_WINDOW_HOURS = 2


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="show individual jobs, PIDs and failure IDs"
    )
    parser.add_argument("--failed", type=int, default=3, help="newest failures to list")


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    hosts = load_hosts(queue.root / "hosts.toml")
    lines = status_lines(queue, hosts, args.failed, time.time(), verbose=args.verbose)
    width = shutil.get_terminal_size().columns
    for line in lines:
        if len(line) > width:
            line = textwrap.fill(
                line,
                width=width,
                subsequent_indent="    ",
                break_on_hyphens=False,
                break_long_words=False,
            )
        print(line)
    return 0


def status_lines(
    queue: JobQueue, hosts: dict, failures_shown: int, now: float, *, verbose: bool = False
) -> list[str]:
    running = start_order(queue.jobs("running"))
    queued = start_order(queue.jobs("queued"))
    finished = queue.jobs("failed")
    failed = [job for job in finished if not job.cancelled]
    done = queue.jobs("done")
    pauses = queue.host_pauses(hosts.values())
    paused = {name for name, pause in pauses.items() if pause.paused}
    statuses = {name: queue.host_status(name) or {} for name in hosts}
    answered = sum(bool(status.get("reachable")) for status in statuses.values())
    pid = queue.dispatcher_pid()
    dispatcher = "running" if pid else "NOT RUNNING"
    if verbose and pid:
        dispatcher += f" (PID {pid})"
    replies = f"{answered}/{len(hosts)} hosts replied"
    lines = [
        f"Dispatcher {dispatcher}  |  {len(running)} active  |  {replies}",
        f"queued {len(queued)}{priority_counts(queued)}, done {len(done)},"
        f" failed {len(failed)}, cancelled {len(finished) - len(failed)}",
    ]
    lines += host_lines(statuses, pauses, running, now, verbose)
    if running:
        lines += ["", *running_lines(running, queued, done, failed, now)]
        if verbose:
            lines += ["", *attempt_lines(running, now)]
    if queued:
        head = queued[0]
        since = queued_since(head)
        wait = f", waiting {duration(now - since)}" if since else ""
        lines.append("")
        lines.append(f"Queue head: {head.name} ({head.priority}{wait})")
        if verbose and len(queued) > 1:
            lines.append("  followed by " + ", ".join(job.name for job in queued[1:3]))
    recoverable = [job for job in failed if job.can_collect_after_failure]
    lines += collection_lines(queue, done + recoverable, paused, max(0, failures_shown), now)
    lines += recent_failures(failed, recoverable, failures_shown, now, verbose)
    return lines


def host_lines(
    statuses: dict, pauses: dict[str, HostPause], running: list[Job], now: float, verbose: bool
) -> list[str]:
    rows = [("host", "state", "seen", "jobs", "RAM free GB", "disk free GB", "GPU MiB", "load")]
    notes = []
    for name, status in statuses.items():
        jobs = sum(job.host == name for job in running)
        pause = pauses[name]
        rows.append(host_row(name, pause.paused, status, jobs, now))
        if pause.damage:
            notes.append(f"  {name} counts as paused: {pause.damage}")
        elif pause.paused:
            notes.append(f"  {name} {pause_note(pause.record, now)}")
        elif status.get("hold") and status.get("reachable"):
            notes.append(f"  {name} starts nothing: {status['hold']}")
        if status and not status.get("reachable"):
            since = status.get("unreachable_since") or status["checked"]
            note = f"  {name} unreachable for {duration(now - since)}"
            if verbose and status.get("error"):
                note += f": {status['error']}"
            notes.append(note)
        probe = status.get("probe") or {}
        if status.get("reachable") and probe.get("keep_awake_error"):
            notes.append(f"  {name} may fall asleep: {probe['keep_awake_error']}")
        outside = probe.get("engines_outside")
        if status.get("reachable") and outside:
            notes.append(f"  {name} engines outside the queue: {outside}")
    return ["", *table(rows, right={2, 3, 4, 6, 7}), *notes]


def host_row(name: str, paused: bool, status: dict, jobs: int, now: float):
    state = "paused" if paused else "resumed"
    seen = status.get("last_seen")
    if not status.get("reachable"):
        return (name, state, duration(now - seen) if seen else "never", jobs, "-", "-", "-", "-")
    probe = status.get("probe") or {}
    gpu = probe.get("gpu") or {}
    return (
        name,
        state,
        duration(now - status["checked"]),
        jobs,
        f"{probe['memory_available_gb']:.1f}/{probe['memory_total_gb']:.0f}" if probe else "-",
        disk_cell(probe.get("disk") or {}),
        f"{gpu['used_mb']}/{gpu['total_mb']}" if "used_mb" in gpu else "-",
        f"{probe['load']:.1f}" if probe else "-",
    )


def running_lines(
    running: list[Job], queued: list[Job], done: list[Job], failed: list[Job], now: float
) -> list[str]:
    # Batch names can be reused. All jobs from one add command share a submission time.
    groups = {}
    for job in running:
        key = (job.batch, job.submitted) if job.batch else job.id
        groups.setdefault(key, []).append(job)
    counts = [
        Counter((job.batch, job.submitted) for job in jobs if job.batch)
        for jobs in (queued, done, failed)
    ]
    starts = batch_starts(chain(running, queued, done, failed))
    window_start = now - RATE_WINDOW_HOURS * 3600
    recent = Counter(
        (job.batch, job.submitted)
        for job in chain(done, failed)
        if job.batch and job.finished is not None and window_start < job.finished <= now
    )
    columns = ("running work", "host", "priority")
    timing = ("oldest", f"{RATE_WINDOW_HOURS}h rate", "ETA")
    rows = [(*columns, "active", "queued", "done", "failed", *timing)]
    for key, jobs in groups.items():
        first = jobs[0]
        hosts = ",".join(sorted({job.host or "-" for job in jobs}))
        priorities = ",".join(dict.fromkeys(job.priority for job in jobs))
        oldest = min((job.launched for job in jobs if job.launched), default=None)
        waiting, successes, failures = (count[key] for count in counts)
        progress = (waiting, successes, failures) if first.batch else ("-", "-", "-")
        rows.append(
            (
                first.batch or first.name,
                hosts,
                priorities,
                len(jobs),
                *progress,
                duration(now - oldest) if oldest else "-",
                *batch_estimate(starts.get(key), recent[key], len(jobs) + waiting, now),
            )
        )
    lines = table(
        rows,
        right={3, 4, 5, 6, 7, 8, 9},
        compact_header=(*columns, "run", "wait", "done", "fail", "oldest", "rate", "ETA"),
    )
    for job in running:
        if job.cancel_requested:
            lines.append(f"  {job.name}: cancellation requested")
        elif job.exit_code == 0:
            lines.append(f"  {job.name}: copying results")
        elif not job.pid:
            lines.append(f"  {job.name}: launching")
    return lines


def batch_starts(jobs: Iterable[Job]) -> dict[tuple[str, float], float]:
    starts = {}
    for job in jobs:
        if not job.batch:
            continue
        key = (job.batch, job.submitted)
        launched = job.history[0].get("launched", job.launched) if job.history else job.launched
        if launched is not None:
            starts[key] = min(starts.get(key, launched), launched)
    return starts


def batch_estimate(
    started: float | None, finished: int, remaining: int, now: float
) -> tuple[str, str]:
    if started is None or started >= now:
        return "-", "-"
    hours = min((now - started) / 3600, RATE_WINDOW_HOURS)
    if not finished:
        return ("0.0/h" if hours == RATE_WINDOW_HOURS else "-"), "-"
    per_hour = finished / hours
    eta = time.localtime(now + remaining * 3600 / per_hour)
    return f"{per_hour:.1f}/h", time.strftime("%m-%d %H:%M", eta)


def attempt_lines(running: list[Job], now: float) -> list[str]:
    rows = [("running job", "host", "priority", "age", "attempt", "PID")]
    for job in running:
        age = duration(now - job.launched) if job.launched else "-"
        rows.append((job.name, job.host or "-", job.priority, age, job.attempt, job.pid or "-"))
    return table(rows, right={3, 4, 5})


def recent_failures(
    failed: list[Job], recoverable: list[Job], failures_shown: int, now: float, verbose: bool
) -> list[str]:
    lines = []
    recovered = [
        job.collection["files"]
        for job in recoverable
        if not needs_collection(job) and job.collection and job.collection.get("files")
    ]
    if recovered:
        lines.append("")
        files = sum(recovered)
        lines.append(
            f"collected {files} file{'s' if files != 1 else ''} from "
            f"{len(recovered)} failed job{'s' if len(recovered) != 1 else ''}"
        )
    if failed and failures_shown > 0:
        lines += ["", "Recent failures" + ("" if verbose else "  (-v for IDs)")]
        newest = sorted(failed, key=lambda job: job.finished or 0, reverse=True)[:failures_shown]
        host_width = max(len(job.host or "-") for job in newest)
        for job in newest:
            lines.extend(failure_lines(job, now, verbose, host_width))
    return lines


def failure_lines(job: Job, now: float, verbose: bool, host_width: int) -> list[str]:
    reason = job.reason
    # Older records count pauses and preemptions towards the attempt number.
    suffix = f", attempt {job.attempt} of {job.max_attempts}"
    if job.failures and reason and reason.endswith(suffix):
        reason = f"{reason.removesuffix(suffix)}, {job.failures} of {job.max_attempts} failures"
    age = f"{duration(now - job.finished)} ago" if job.finished else "-"
    line = f"  {age:>10}  {job.host or '-':<{host_width}}  {job.name}: {reason}"
    details = []
    if verbose:
        details.append(f"    {job.id}")
        log = (job.history[-1].get("log") or "").strip() if job.history else ""
        if log:
            details.append(f"    {log.splitlines()[-1]}")
    if job.can_collect_after_failure and job.collection and not needs_collection(job):
        files = job.collection["files"]
        details.append(f"    collected {files} file{'s' if files != 1 else ''}")
    return [line, *details]


def collection_lines(
    queue: JobQueue, finished: list[Job], paused: set[str], failures_shown: int, now: float
) -> list[str]:
    """Per host: how many finished jobs wait for their outputs to come to Fractal, how big they
    are as far as known, and why nothing is copied now."""
    waiting: dict[str, list[Job]] = {}
    for job in finished:
        if needs_collection(job):
            waiting.setdefault(job.host or "unknown", []).append(job)
    if not waiting:
        return []
    lines = ["", "to collect:"]
    for name, jobs in waiting.items():
        sizes = [
            (job.collection or {}).get("bytes_to_copy")
            for job in jobs
            if (job.collection or {}).get("declarations") == job.collect
        ]
        known = [size for size in sizes if size is not None]
        partial = sum(job.can_collect_after_failure for job in jobs)
        counts = []
        if len(jobs) > partial:
            counts.append(f"{len(jobs) - partial} done jobs")
        if partial:
            counts.append(f"{partial} failed job{'s' if partial != 1 else ''}")
        line = f"  {name}: {', '.join(counts)}"
        if known:
            line += f", {sum(known) / 1024**3:.2f} GB"
            if len(known) < len(jobs):
                line += f" known for {len(known)}"
        status = read_collect_status(queue, name)
        if status.get("copying"):
            line += f"; copying {status['copying']}"
        elif name in paused:
            line += "; held: host paused (collected when resumed, or with `jobs collect`)"
        elif status.get("held"):
            line += f"; held: {status['held']}"
        if status.get("checked"):
            line += f" ({duration(now - status['checked'])} ago)"
        lines.append(line)
        troubled = [
            job
            for job in jobs
            if (job.collection or {}).get("state") in ("failed", "conflict")
            and job.collection.get("declarations") == job.collect
        ]
        for job in troubled[:failures_shown]:
            collection = job.collection or {}
            lines.append(
                f"    {collection['state']} {job.name}, try {collection.get('tries', 0)}:"
                f" {collection.get('note')}"
            )
        if len(troubled) > failures_shown:
            lines.append(f"    and {len(troubled) - failures_shown} more failed or in conflict")
    return lines


def read_collect_status(queue: JobQueue, name: str) -> dict:
    path = queue.root / "collect" / f"{name}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError, json.JSONDecodeError:
        return {}


def priority_counts(jobs: list[Job]) -> str:
    """`` (urgent 2, normal 5, filler 600)``, highest first; empty for no jobs."""
    counts = Counter(job.priority for job in jobs)
    if not counts:
        return ""
    known = [priority for priority in reversed(PRIORITIES) if counts[priority]]
    others = sorted(set(counts) - set(PRIORITIES))
    return " (" + ", ".join(f"{priority} {counts[priority]}" for priority in known + others) + ")"


def pause_note(record: dict | None, now: float) -> str:
    """``paused 2026-12-14 03:35 (5h10m ago) by jwas as resim-agent: C: under 30 GB``."""
    if record is None:
        return "paused: attended, not resumed since the queue began"
    since = time.strftime("%Y-%m-%d %H:%M", time.localtime(record["since"]))
    note = f"paused {since} ({duration(now - record['since'])} ago)"
    if record.get("user"):
        note += f" by {record['user']}"
    if record.get("by"):
        note += f" as {record['by']}"
    return note + f": {record.get('reason') or 'no reason given'}"


def disk_cell(disk: dict) -> str:
    if not disk:
        return "-"
    return " ".join(
        f"{path} {state['free_gb']:.0f}" if "free_gb" in state else f"{path} ?"
        for path, state in disk.items()
    )


def table(rows: list[tuple], *, right: set[int], compact_header: tuple | None = None) -> list[str]:
    widths = [max(len(str(row[column])) for row in rows) for column in range(len(rows[0]))]
    width = shutil.get_terminal_size().columns
    gaps = len(widths) - 1
    if sum(widths) + gaps > width:
        if compact_header:
            return table([compact_header, *rows[1:]], right=right)
        return labelled_rows(rows, width)
    gap = "  " if sum(widths) + 2 * gaps <= width else " "
    return [
        gap.join(
            str(cell).rjust(widths[index]) if index in right else str(cell).ljust(widths[index])
            for index, cell in enumerate(row)
        ).rstrip()
        for row in rows
    ]


def labelled_rows(rows: list[tuple], width: int) -> list[str]:
    """When the columns cannot fit, wrap between fields so each value keeps its label."""
    lines = [rows[0][0]]
    for row in rows[1:]:
        line = str(row[0])
        for label, value in zip(rows[0][1:], row[1:], strict=True):
            field = f"{label} {value}"
            if len(line) + 2 + len(field) > width:
                lines.append(line)
                line = f"    {field}"
                continue
            line += f"  {field}"
        lines.append(line)
    return lines


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
