"""Whether a job fits on a host now, by the budgets of ``docs/reference/machines.md``.

What runs outside the queue counts too: free memory is the host's MemAvailable, engines are
every headless engine on the host, and the GPU is busy when nvidia-smi shows memory in use or
compute processes that are not ours.
"""

from __future__ import annotations

from reason8.jobs.hosts import Host
from reason8.jobs.queue import Job


def refusal(job: Job, host: Host, probe: dict, running: list[Job]) -> str | None:
    """Why the job cannot start on the host now, or ``None`` when it fits.

    ``running`` are the queue's jobs on the host. A job that started recently has not grown to
    its stated memory yet, so the part it has not taken is held back for it."""
    if job.hosts and host.name not in job.hosts:
        return "not one of the job's hosts"
    thread_limit = host.threads or probe["cpus"]
    threads = sum(other.threads for other in running) + job.threads
    if threads > thread_limit:
        return f"{threads} threads over {thread_limit}"
    attempts = probe.get("attempts", {})
    held_back = sum(
        max(0.0, other.memory_gb - attempts.get(other.token, {}).get("memory_gb", 0.0))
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
