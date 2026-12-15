"""What runs where: one screen for the hosts, the running jobs and the queue.

    uv run reason8 jobs status

Per host: paused or resumed, whether it answered the dispatcher's last pass and when, its
free memory and disk space, load, GPU memory and engines of others; who paused a host, when
and why, or why a resumed host starts nothing (a low disk); then each running job with its
host, priority, age and attempt; then how many jobs are queued, per priority, done and
failed or cancelled, with the newest failures; then per host the jobs whose outputs are not
on Fractal yet, their size when the host has listed them, the copy that runs and why
collection is held, and jobs whose collection failed or found a conflict. The host lines come
from the dispatcher's last pass of each host (``<data>/jobs/hosts/``), so they are as old as
the age they show; when no dispatcher runs, the command says so.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from reason8.jobs.collection import needs_collection
from reason8.jobs.dispatcher import add_root_argument
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import PRIORITIES, Job, JobQueue, default_root, start_order


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("--failed", type=int, default=3, help="newest failures to list")


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    hosts = load_hosts(queue.root / "hosts.toml")
    print("\n".join(status_lines(queue, hosts, args.failed, time.time())))
    return 0


def status_lines(queue: JobQueue, hosts: dict, failures_shown: int, now: float) -> list[str]:
    pid = queue.dispatcher_pid()
    lines = [f"dispatcher: {'runs, pid ' + str(pid) if pid else 'NOT RUNNING'}", ""]
    running = queue.jobs("running")
    paused = queue.paused_hosts(hosts.values())
    header = ("host", "state", "answered", "free GB", "disk GB", "load", "GPU MiB", "other eng")
    rows = [(*header, "jobs")]
    for name in hosts:
        rows.append(host_row(name, name in paused, queue.host_status(name), running, now))
    lines += table(rows)
    lines += hold_lines(queue, hosts, paused, now)
    lines.append("")
    job_rows = [("running job", "host", "priority", "age", "attempt", "pid")]
    for job in running:
        age = duration(now - job.launched) if job.launched else "-"
        state = "copying results" if job.exit_code == 0 else str(job.pid or "launching")
        job_rows.append((job.name, job.host or "-", job.priority, age, f"{job.attempt}", state))
    lines += table(job_rows) if running else ["no job runs"]
    queued = start_order(queue.jobs("queued"))
    finished = queue.jobs("failed")
    failed = [job for job in finished if not job.cancelled]
    done = queue.jobs("done")
    lines.append("")
    lines.append(
        f"queued {len(queued)}{priority_counts(queued)}, done {len(done)},"
        f" failed {len(failed)}, cancelled {len(finished) - len(failed)}"
        + (f"; next: {', '.join(job.name for job in queued[:3])}" if queued else "")
    )
    recoverable = [job for job in failed if job.can_collect_after_failure]
    recovered = [
        job.collection["files"]
        for job in recoverable
        if not needs_collection(job) and job.collection and job.collection.get("files")
    ]
    if recovered:
        files = sum(recovered)
        lines.append(
            f"collected {files} file{'s' if files != 1 else ''} from "
            f"{len(recovered)} failed job{'s' if len(recovered) != 1 else ''}"
        )
    newest_failures = sorted(failed, key=lambda job: job.finished or 0, reverse=True)
    for job in newest_failures[: max(0, failures_shown)]:
        lines.extend(failure_lines(job))
    lines += collection_lines(queue, done + recoverable, paused, failures_shown, now)
    return lines


def failure_lines(job: Job) -> list[str]:
    reason = job.reason
    # Older records count pauses and preemptions towards the attempt number.
    suffix = f", attempt {job.attempt} of {job.max_attempts}"
    if job.failures and reason and reason.endswith(suffix):
        reason = f"{reason.removesuffix(suffix)}, {job.failures} of {job.max_attempts} failures"
    line = f"  failed {job.name} ({job.id}): {reason}"
    details = []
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


def host_row(name: str, paused: bool, status: dict | None, running: list[Job], now: float):
    jobs = str(sum(1 for job in running if job.host == name))
    state = "paused" if paused else "resumed"
    if status is None:
        return (name, state, "never", "-", "-", "-", "-", "-", jobs)
    if not status.get("reachable"):
        since = status.get("unreachable_since") or status["checked"]
        return (name, state, f"NO, for {duration(now - since)}", "-", "-", "-", "-", "-", jobs)
    answered = f"{duration(now - status['checked'])} ago"
    probe = status.get("probe") or {}
    gpu = probe.get("gpu") or {}
    return (
        name,
        state,
        answered,
        f"{probe['memory_available_gb']:.1f}/{probe['memory_total_gb']:.0f}" if probe else "-",
        disk_cell(probe.get("disk") or {}),
        f"{probe['load']:.1f}" if probe else "-",
        f"{gpu['used_mb']}/{gpu['total_mb']}" if "used_mb" in gpu else "-",
        str(probe.get("engines_outside", "-")),
        jobs,
    )


def hold_lines(queue: JobQueue, hosts: dict, paused: set[str], now: float) -> list[str]:
    """Why a host starts nothing, in plain words, one line a host: who paused it, when and
    why, or why a resumed host is held."""
    recorded = queue.read_host_state()
    lines = []
    for name in hosts:
        if name in paused:
            lines.append(f"  {name} {pause_note(recorded.get(name), now)}")
            continue
        status = queue.host_status(name) or {}
        if status.get("hold"):
            lines.append(f"  {name} starts nothing: {status['hold']}")
    return lines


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


def table(rows: list[tuple]) -> list[str]:
    widths = [max(len(str(row[column])) for row in rows) for column in range(len(rows[0]))]
    return [
        "  ".join(str(cell).ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    ]


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
