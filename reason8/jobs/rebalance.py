"""Move selected queued jobs to a resumed host that has their inputs.

    uv run reason8 jobs rebalance --to orb 'resim-clean-*' --dry-run
    uv run reason8 jobs rebalance --from fractal --to orb --limit 4 'resim-clean-*'

By default only jobs restricted to paused hosts move. --from selects jobs pinned to
one host, even when it is busy. For resim-job.sh batches, stage the replay files and
lists from Fractal first (see docs/reference/machines.md). Other jobs must already
work on the destination with the same command, inputs and collection paths.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack

from reason8.jobs import stage
from reason8.jobs.dispatcher import add_root_argument
from reason8.jobs.hosts import Host, load_hosts
from reason8.jobs.queue import Job, JobQueue, default_root, start_order
from reason8.jobs.reprioritize import matches
from reason8.jobs.resim import prepare_replays


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("patterns", nargs="+", help="names, batches or ids; * and ? match")
    parser.add_argument(
        "--from", dest="source", help="only jobs pinned to this host, even if resumed"
    )
    parser.add_argument("--to", required=True, help="resumed host to pin the jobs to")
    parser.add_argument("--limit", type=int, help="move at most this many jobs in start order")
    parser.add_argument("--dry-run", action="store_true", help="preview without copying or moving")


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    hosts = load_hosts(queue.root / "hosts.toml")
    for name in (args.source, args.to):
        if name is not None and name not in hosts:
            raise SystemExit(f"no such host: {name} (hosts: {', '.join(hosts)})")
    if args.source == args.to:
        raise SystemExit("--from and --to must name different hosts")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")

    pauses = queue.host_pauses(hosts.values())
    for name, pause in pauses.items():
        if pause.damage:
            print(f"{name} counts as paused: {pause.damage}", file=sys.stderr)
    paused = {name for name, pause in pauses.items() if pause.paused}
    if args.to in paused:
        raise SystemExit(f"{args.to} is paused")
    sources = {args.source} if args.source else paused
    jobs = start_order(
        job
        for job in queue.jobs("queued")
        if job.hosts and sources.issuperset(job.hosts) and matches(job, args.patterns)
    )[: args.limit]
    if not jobs:
        raise SystemExit(f"no matching queued jobs pinned to {args.source or 'paused hosts'}")
    destination = hosts[args.to]
    for job in jobs:
        check_destination(job, destination)

    prepared = prepare_replays(queue.root.parent, destination, jobs, dry_run=args.dry_run)
    if args.dry_run:
        for job in jobs:
            report(job, args.to)
        print(f"Would move {len(jobs)} queued jobs")
        return 0

    moved = move_jobs(queue, hosts, jobs, prepared, args)
    for job in moved:
        report(job, args.to)
    print(f"Moved {len(moved)} queued jobs")
    if len(moved) != len(jobs):
        print(f"Skipped {len(jobs) - len(moved)} jobs that changed or resumed meanwhile")
        return 1
    return 0


def check_destination(job: Job, host: Host) -> None:
    if job.gpu and not host.gpu:
        raise SystemExit(f"{job.id} requires a GPU but {host.name} has none")
    if host.threads is not None and job.threads > host.threads:
        raise SystemExit(f"{job.id} exceeds the thread limit on {host.name}")
    if host.max_engines is not None and job.engines > host.max_engines:
        raise SystemExit(f"{job.id} exceeds the engine limit on {host.name}")
    if job.stage and host.data_path is None:
        raise SystemExit(f"{job.id} stages inputs but {host.name} has no data folder")
    if overlap := stage.local_stage_overlap(job, host):
        raise SystemExit(f"{job.id}: {overlap}")


def move_jobs(
    queue: JobQueue,
    hosts: dict[str, Host],
    jobs: list[Job],
    prepared: dict[str, Job],
    args: argparse.Namespace,
) -> list[Job]:
    moved = []
    with ExitStack() as locks:
        # A worker holds its host lock from listing eligible jobs through claiming them.
        # Wait out any old listing, but never block dispatch during a file transfer.
        for name in sorted({name for job in jobs for name in job.hosts}):
            locks.enter_context(queue.lock(name))
        locks.enter_context(queue.lock("host-state"))
        paused = queue.paused_hosts(hosts.values())
        if args.to in paused:
            raise SystemExit(f"{args.to} is paused")
        for job in jobs:
            if not args.source and not paused.issuperset(job.hosts):
                continue
            if move(queue, job, prepared.get(job.id, job), args.to):
                moved.append(job)
    return moved


def move(queue: JobQueue, job: Job, prepared: Job, destination: str) -> bool:
    changed = False

    def change(current: Job) -> None:
        nonlocal changed
        if current != job:
            return
        current.hosts = [destination]
        current.directory = None
        current.command = prepared.command
        current.collect = prepared.collect
        changed = True

    queue.update_queued(job.id, change)
    if not changed:
        return False
    queue.log("rebalanced", job=job.id, from_hosts=job.hosts, host=destination)
    return True


def report(job: Job, destination: str) -> None:
    attempts = f" (previous attempts: {job.attempt})" if job.attempt else ""
    print(f"{job.id}: {', '.join(job.hosts)} -> {destination}{attempts}")
