"""Pause or resume hosts of the job queue.

    uv run reason8 jobs pause            # before leaving: the attended hosts stop now
    uv run reason8 jobs resume           # after getting home: they take work again
    uv run reason8 jobs pause fractal    # before playing on Fractal
    uv run reason8 jobs resume --all
    uv run reason8 jobs pause fractal --by resim-agent --reason "C: under 30 GB"

``--reason`` and ``--by`` are recorded with the OS user and the time, and shown by ``jobs
status`` next to a paused host and in ``events.jsonl``. An agent always gives both, so the
maintainer can tell who paused a host and why.

Without a host name both act on the hosts marked ``attended = true`` in ``hosts.toml``. A
pause is recorded first and then carried out at once, by this command, whether or not the
dispatcher runs: every process of the host's jobs is stopped (TERM, then KILL after a few
seconds) and the jobs go back to the queue, so another host can take them. A host that does
not answer keeps its jobs as they were; the dispatcher stops them as soon as it answers
again, before it starts anything there. The paused state survives reboots and restarts.

A pause also stops a copy of finished jobs' outputs from the host within a second; the copy
continues where it was once the host is resumed (`reason8.jobs.collection`).
"""

from __future__ import annotations

import argparse
import threading
import time

from reason8.jobs.collection import stop_copy
from reason8.jobs.dispatcher import HostWorker, add_root_argument
from reason8.jobs.hosts import Host, load_hosts
from reason8.jobs.queue import JobQueue, default_root
from reason8.jobs.stage import stop_stage


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("hosts", nargs="*", help="hosts to act on (default: the attended ones)")
    parser.add_argument("--all", action="store_true", help="every host")
    parser.add_argument("--reason", help="why, shown in `jobs status` (agents must give one)")
    parser.add_argument("--by", help="who asks, beside the OS user: an agent names itself")


def run(args: argparse.Namespace) -> int:
    queue, hosts = open_queue(args)
    selected = selected_hosts(args, hosts)
    queue.set_paused([host.name for host in selected], True, args.reason, args.by)
    started = time.monotonic()
    outcomes: dict[str, str] = {}
    threads = [
        threading.Thread(target=stop_host, args=(queue, host, outcomes)) for host in selected
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for host in selected:
        print(f"{host.name}: paused, {outcomes[host.name]}")
    print(f"took {time.monotonic() - started:.1f} s")
    return 0


def run_resume(args: argparse.Namespace) -> int:
    """Resume hosts: the dispatcher starts jobs there again within seconds."""
    queue, hosts = open_queue(args)
    selected = selected_hosts(args, hosts)
    queue.set_paused([host.name for host in selected], False, args.reason, args.by)
    for host in selected:
        print(f"{host.name}: resumed")
    if queue.dispatcher_pid() is None:
        print("the dispatcher does not run: nothing starts until it does")
    return 0


def stop_host(queue: JobQueue, host: Host, outcomes: dict[str, str]) -> None:
    copy_note = "; its copy of outputs stopped" if stop_copy(queue, host.name) else ""
    stage_note = "; its input staging stopped" if stop_stage(queue, host.name) else ""
    stop_jobs(queue, host, outcomes)
    outcomes[host.name] += stage_note + copy_note


def stop_jobs(queue: JobQueue, host: Host, outcomes: dict[str, str]) -> None:
    before = {job.id for job in queue.jobs("running") if job.host == host.name}
    if not before and not host.keep_awake:
        outcomes[host.name] = "no job ran there"
        return
    # also when no job ran: the pass lets a host that is kept awake sleep again
    reachable = HostWorker(queue, host).tick(force_probe=True, collect=False)
    left = [job.id for job in queue.jobs("running") if job.host == host.name]
    if not reachable:
        outcomes[host.name] = (
            f"unreachable: its {len(left)} jobs stay recorded there and stop when it answers"
        )
        return
    if not before:
        outcomes[host.name] = "no job ran there"
        return
    requeued = sum(1 for job in queue.jobs("queued") if job.id in before)
    ended = len(before) - len(left) - requeued
    outcome = f"{requeued} jobs stopped and queued again"
    if ended:
        outcome += f", {ended} had ended (see status)"
    if left:
        outcome += f", {len(left)} not stopped yet: {', '.join(left)}"
    outcomes[host.name] = outcome


def open_queue(args: argparse.Namespace) -> tuple[JobQueue, dict[str, Host]]:
    queue = JobQueue(args.root or default_root())
    return queue, load_hosts(queue.root / "hosts.toml")


def selected_hosts(args: argparse.Namespace, hosts: dict[str, Host]) -> list[Host]:
    if args.all:
        return list(hosts.values())
    if args.hosts:
        unknown = sorted(set(args.hosts) - set(hosts))
        if unknown:
            raise SystemExit(f"no such host: {', '.join(unknown)} (hosts: {', '.join(hosts)})")
        return [hosts[name] for name in args.hosts]
    attended = [host for host in hosts.values() if host.attended]
    if not attended:
        raise SystemExit("no host is attended = true in hosts.toml: name the hosts")
    return attended
