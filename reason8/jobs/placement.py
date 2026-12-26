"""Whether a job fits on a host now, by the budgets of ``docs/reference/machines.md``.

What runs outside the queue counts too: free memory is the host's MemAvailable, engines are
every headless engine on the host, and the GPU is busy when nvidia-smi shows memory in use or
compute processes that are not ours.
"""

from __future__ import annotations

from reason8.jobs import stage
from reason8.jobs.hosts import Host
from reason8.jobs.queue import PRIORITIES, Job


def refusal(job: Job, host: Host, probe: dict, running: list[Job]) -> str | None:
    """Why the job cannot start on the host now, or ``None`` when it fits.

    ``running`` are the queue's jobs on the host. A job that started recently has not grown to
    its stated memory yet, so the part it has not reached at its peak is held back for it; a
    job that shrank after its peak, as engines do under kernel page merging, holds nothing."""
    if job.hosts and host.name not in job.hosts:
        return "not one of the job's hosts"
    if job.stage:
        if host.data_path is None:
            return "no data folder for staged inputs"
        if overlap := stage.local_stage_overlap(job, host):
            return overlap
        if conflict := stage_conflict(job, running):
            return conflict
    thread_limit = host.threads or probe["cpus"]
    threads = sum(other.threads for other in running) + job.threads
    if threads > thread_limit:
        return f"{threads} threads over {thread_limit}"
    attempts = probe.get("attempts", {})
    held_back = sum(
        max(0.0, other.memory_gb - memory_reached_gb(attempts.get(other.token, {})))
        for other in running
    )
    left = probe["memory_available_gb"] - held_back - job.memory_gb
    if left < host.memory_floor_gb:
        return f"{left:.1f} GB would be left, under the floor of {host.memory_floor_gb:g} GB"
    if job.engines and host.max_engines is not None:
        engines = probe["engines_outside"] + sum(other.engines for other in running) + job.engines
        if engines > host.max_engines:
            return f"{engines} engines over {host.max_engines}"
    if job.gpu:
        return gpu_refusal(host, probe, running)
    return None


def could_ever_run(job: Job, host: Host) -> bool:
    """Whether the job can fit on the host at all, as far as its settings alone tell."""
    if job.hosts and host.name not in job.hosts:
        return False
    if job.stage:
        if host.data_path is None:
            return False
        if stage.local_stage_overlap(job, host) is not None:
            return False
    if job.gpu and not host.gpu:
        return False
    if host.max_engines is not None and job.engines > host.max_engines:
        return False
    return host.threads is None or job.threads <= host.threads


def stage_conflict(job: Job, running: list[Job]) -> str | None:
    """Whether any running job on the host uses an overlapping staged target incompatibly."""
    for declaration in job.stage:
        target = declaration["target"]
        digest = declaration.get("digest")
        for other in running:
            for other_decl in other.stage:
                other_target = other_decl["target"]
                if not stage.targets_overlap(target, other_target):
                    continue
                if (
                    target == other_target
                    and digest is not None
                    and digest == other_decl.get("digest")
                ):
                    continue
                return f"staged target {target!r} in use by {other.name}"
    return None


def memory_reached_gb(attempt: dict) -> float:
    """The most memory the attempt's processes have held; a helper older than the peak reading
    reports only their memory now."""
    return max(attempt.get("memory_gb", 0.0), attempt.get("peak_memory_gb", 0.0))


def disk_hold(host: Host, probe: dict) -> str | None:
    """Why no job starts on the host because of its disks, or ``None`` when they have room.

    A path with only a stop floor holds the host at that floor too."""
    for path in host.disk_paths:
        floor = max(host.disk_floor_gb.get(path, 0.0), host.disk_stop_gb.get(path, 0.0))
        reason = disk_shortage(path, floor, probe)
        if reason is not None:
            return reason
    return None


def disk_stop(host: Host, probe: dict) -> str | None:
    """Why the host's running jobs must stop because of its disks, or ``None``.

    A disk that could not be checked holds new jobs back but stops none."""
    for path, floor in sorted(host.disk_stop_gb.items()):
        free = probe.get("disk", {}).get(path, {}).get("free_gb")
        if free is not None and free < floor:
            return f"disk low: {path} {free:g} GB < {floor:g} GB, the stop floor"
    return None


def disk_shortage(path: str, floor: float, probe: dict) -> str | None:
    state = probe.get("disk", {}).get(path)
    if state is None or "error" in state:
        return f"disk not checked: {path}: {(state or {}).get('error', 'no answer')}"
    if state["free_gb"] < floor:
        return f"disk low: {path} {state['free_gb']:g} GB < {floor:g} GB"
    return None


def filler_to_stop(job: Job, host: Host, probe: dict, running: list[Job]) -> list[Job] | None:
    """The fewest running filler jobs whose stop lets ``job`` start, newest first, so the least
    work is lost; ``None`` when the job is filler itself or stopping them all would not do.

    What GPU memory a stopped job frees is not known, so it never makes room on the GPU."""
    if job.rank <= PRIORITIES.index("filler"):
        return None
    fillers = sorted(
        (
            other
            for other in running
            if other.priority == "filler" and other.exit_code != 0 and not other.cancel_requested
        ),
        key=lambda other: (other.launched or 0.0, other.id),
        reverse=True,
    )
    chosen: list[Job] = []
    for filler in fillers:
        chosen.append(filler)
        if refusal(job, host, *without(probe, running, chosen)) is None:
            break
    else:
        return None
    for filler in list(chosen):
        fewer = [other for other in chosen if other is not filler]
        if refusal(job, host, *without(probe, running, fewer)) is None:
            chosen = fewer
    return chosen


def without(probe: dict, running: list[Job], stopped: list[Job]) -> tuple[dict, list[Job]]:
    """The probe and running jobs as they are once ``stopped`` have stopped: the memory they
    use is free again, and what they were held back for is no longer held."""
    stopped_ids = {job.id for job in stopped}
    attempts = probe.get("attempts", {})
    freed = sum(attempts.get(job.token, {}).get("memory_gb", 0.0) for job in stopped)
    remaining = [job for job in running if job.id not in stopped_ids]
    return {**probe, "memory_available_gb": probe["memory_available_gb"] + freed}, remaining


def gpu_refusal(host: Host, probe: dict, running: list[Job]) -> str | None:
    if not host.gpu:
        return "no GPU"
    if any(other.gpu for other in running):
        return "the GPU runs another job"
    gpu = probe.get("gpu") or {}
    if "error" in gpu or not gpu:
        return f"nvidia-smi failed: {gpu.get('error', 'no answer')}"
    if gpu["applications"]:
        return f"{gpu['applications']} other processes on the GPU"
    if gpu["used_mb"] > host.gpu_busy_mb:
        return f"{gpu['used_mb']} MiB of GPU memory in use, over {host.gpu_busy_mb}"
    return None
