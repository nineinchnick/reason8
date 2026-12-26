"""Protect sample folders that unfinished jobs declare as inputs on this host."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from reason8.jobs.hosts import Host, load_hosts
from reason8.jobs.queue import Job, JobQueue, default_root
from reason8.jobs.stage import StageSourceMissing, local_source_path


def conflicts(outputs: Iterable[Path]) -> list[str]:
    """Reasons to refuse a rebuild of these sample folders in the current data directory."""
    folders = dict.fromkeys(outputs)
    root = default_root()
    if not folders or not (root / "queued").is_dir():
        return []

    settings = root / "hosts.toml"
    hosts = load_hosts(settings) if settings.is_file() else {}
    reasons = []
    for state, job in _unfinished(JobQueue(root)):
        staged_sources = []
        for entry in job.stage:
            try:
                staged_sources.append(local_source_path(entry["source"]))
            except StageSourceMissing:
                continue
        runs_here = _can_run_here(state, job, hosts)
        if not runs_here and not staged_sources:
            continue
        sources = list(staged_sources)
        if runs_here:
            if job.reads is None or any(not Path(path).is_absolute() for path in job.reads):
                reasons.append(
                    f"{state} job {job.id} has no absolute sample declaration. Wait for it "
                    "to finish or cancel it and resubmit with --reads or --no-samples"
                )
                continue
            sources.extend(Path(path) for path in job.reads)
        for folder in folders:
            if any(_contains(folder, path) or _contains(path, folder) for path in sources):
                reasons.append(
                    f"{state} job {job.id} reads {folder}. Wait for it to finish "
                    "or cancel it with reason8 jobs cancel"
                )
    return reasons


def _contains(directory: Path, path: Path) -> bool:
    # A reader of the parent can follow a link to samples on another disk.
    # A second link can hide that parent when resolving only the final path.
    root = directory.resolve()
    return any(part.resolve().is_relative_to(root) for part in (path, *path.parents))


def _unfinished(queue: JobQueue) -> Iterator[tuple[str, Job]]:
    # A claim moves a job to running, a pause back to queued. A priority change
    # temporarily renames a queued record to .json.changing in the same folder.
    latest = {}
    for state in ("queued", "running", "queued"):
        jobs = queue.jobs(state)
        if state == "queued":
            for path in sorted((queue.root / state).glob("*.json.changing")):
                try:
                    jobs.append(Job.from_json(path.read_text(encoding="utf-8")))
                except FileNotFoundError:
                    continue
        for job in jobs:
            latest[job.id] = state, job
    yield from latest.values()


def _can_run_here(state: str, job: Job, hosts: dict[str, Host]) -> bool:
    if not hosts:
        return True
    # A manual retry can leave the previous attempt's host on a queued job.
    names = [job.host] if state == "running" and job.host else job.hosts or hosts.keys()
    return any(name in hosts and hosts[name].is_local for name in names)
