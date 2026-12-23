"""Wake a sleeping host now.

    uv run reason8 jobs wake ryzen
    uv run reason8 jobs wake ryzen --wait   # until it answers (exit 0) or not (exit 1)

The dispatcher wakes a resumed host by itself when jobs wait for it; this sends the packet
on demand, whatever the dispatcher last sent. It does not resume a paused host.
"""

from __future__ import annotations

import argparse
import time

from reason8.jobs import transport, wol
from reason8.jobs.dispatcher import add_root_argument
from reason8.jobs.hosts import Host, load_hosts
from reason8.jobs.queue import JobQueue, default_root

# a packet can be lost, and the person waiting asked for the host now
RESEND_SECONDS = 15.0
POLL_SECONDS = 5.0


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_root_argument(parser)
    parser.add_argument("host", help="a host of hosts.toml with wol_mac or wol_command")
    parser.add_argument("--wait", action="store_true", help="wait until the host answers")


def run(args: argparse.Namespace) -> int:
    queue = JobQueue(args.root or default_root())
    hosts = load_hosts(queue.root / "hosts.toml")
    host = hosts.get(args.host)
    if host is None:
        raise SystemExit(f"no such host: {args.host} (hosts: {', '.join(hosts)})")
    if not wol.can_wake(host):
        raise SystemExit(f"{host.name} has neither wol_mac nor wol_command in hosts.toml")
    send(queue, host)
    print(f"{host.name}: wake sent")
    if host.name in queue.paused_hosts([host]):
        print(f"{host.name} stays paused: no job starts there until `jobs resume {host.name}`")
    if not args.wait:
        return 0
    return wait_for_answer(queue, host)


def wait_for_answer(queue: JobQueue, host: Host) -> int:
    started = sent = time.monotonic()
    while not answers(host):
        now = time.monotonic()
        if now - started >= host.wol_wait_seconds:
            print(f"{host.name}: no answer in {host.wol_wait_seconds:g} s")
            return 1
        if now - sent >= RESEND_SECONDS:
            send(queue, host)
            sent = now
        time.sleep(POLL_SECONDS)
    print(f"{host.name}: answers after {time.monotonic() - started:.0f} s")
    return 0


def send(queue: JobQueue, host: Host) -> None:
    try:
        wol.wake(host)
    except wol.WakeError as error:
        raise SystemExit(f"{host.name}: {error}") from error
    queue.log("wake sent", host=host.name, asked="jobs wake")


def answers(host: Host) -> bool:
    try:
        transport.call_helper(host, {"action": "probe"}, timeout=15)
    except transport.Unreachable:
        return False
    except transport.HelperError:
        return True
    return True
