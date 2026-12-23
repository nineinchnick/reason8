"""Waking sleeping hosts and holding them awake between jobs. No test sends a packet past the
loopback interface: the dispatcher's hosts wake through a command that writes to a file."""

import socket
import time
from dataclasses import replace
from pathlib import Path

import pytest

from reason8 import cli
from reason8.jobs import status, wake, wol
from reason8.jobs.dispatcher import HostWorker
from reason8.jobs.hosts import EXAMPLE, Host, load_hosts
from tests.jobs.test_dispatcher import (
    UNREACHABLE_SSH,
    add_job,
    local_host,
    state_of,
    tick_until,
)

MAC = "aa:bb:cc:dd:ee:ff"


def sleeping_host(tmp_path: Path, **settings) -> Host:
    """A host that does not answer, whose wake command adds a line to ``wakes``."""
    command = ("sh", "-c", f"echo wake >> {tmp_path / 'wakes'}")
    return local_host(
        tmp_path, address="nowhere", ssh=UNREACHABLE_SSH, wol_command=command, **settings
    )


def wakes_sent(tmp_path: Path) -> int:
    wakes = tmp_path / "wakes"
    return len(wakes.read_text().splitlines()) if wakes.exists() else 0


def test_the_magic_packet_is_six_ff_bytes_and_the_address_sixteen_times():
    address = bytes([0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF])
    assert wol.magic_packet(MAC) == b"\xff" * 6 + address * 16
    assert wol.magic_packet("AA-BB-CC-DD-EE-FF") == wol.magic_packet(MAC)


@pytest.mark.parametrize(
    "mac",
    ["", "aa:bb:cc:dd:ee", "aa:bb:cc:dd:ee:ff:00", "aa:bb-cc:dd:ee:ff", "aabbccddeeff", "gg" * 6],
)
def test_a_malformed_mac_address_is_refused_with_the_host_named(tmp_path, mac):
    path = tmp_path / "hosts.toml"
    path.write_text(f'[hosts.ryzen]\nwol_mac = "{mac}"\n')
    with pytest.raises(SystemExit, match=r"hosts\.ryzen.*not a MAC address"):
        load_hosts(path)


@pytest.mark.parametrize(
    "setting", ["wol_broadcast = \"x'; calc; '\"", "wol_port = 70000", 'wol_port = "9"']
)
def test_a_broadcast_or_port_that_cannot_be_sent_to_is_refused(tmp_path, setting):
    path = tmp_path / "hosts.toml"
    path.write_text(f"[hosts.ryzen]\n{setting}\n")
    with pytest.raises(SystemExit, match=r"hosts\.ryzen"):
        load_hosts(path)


def test_a_wake_command_is_a_list_of_arguments_or_a_shell_line(tmp_path):
    path = tmp_path / "hosts.toml"
    path.write_text(
        '[hosts.a]\nwol_command = ["wakeonlan", "x"]\n[hosts.b]\nwol_command = "wakeonlan x"\n'
    )
    hosts = load_hosts(path)
    assert hosts["a"].wol_command == ("wakeonlan", "x")
    assert hosts["b"].wol_command == ("sh", "-c", "wakeonlan x")


def test_the_example_settings_load():
    assert wol.can_wake(load_hosts(EXAMPLE)["ryzen"])


def test_the_packet_is_sent_over_udp_to_the_broadcast_address_and_port(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(5)
        port = receiver.getsockname()[1]
        wol.wake(Host(name="h", wol_mac=MAC, wol_broadcast="127.0.0.1", wol_port=port))
        assert receiver.recv(200) == wol.magic_packet(MAC)


def test_under_wsl_powershell_sends_the_packet_with_its_input_closed(tmp_path, monkeypatch):
    powershell = tmp_path / "powershell.exe"
    received = tmp_path / "received"
    # `cat` returns only when standard input is closed
    powershell.write_text(f'#!/bin/sh\ncat > /dev/null\nprintf "%s\\n" "$@" > {received}\n')
    powershell.chmod(0o755)
    monkeypatch.setattr(wol, "WINDOWS_POWERSHELL", str(powershell))
    wol.wake(Host(name="h", wol_mac=MAC, wol_broadcast="192.0.2.255", wol_port=7))
    arguments = received.read_text()
    assert "-NonInteractive" in arguments
    assert ",".join(str(byte) for byte in wol.magic_packet(MAC)) in arguments
    assert "'192.0.2.255', 7)" in arguments


def test_a_failing_wake_command_is_reported_with_its_output():
    host = Host(name="h", wol_command=("sh", "-c", "echo no route >&2; exit 2"))
    with pytest.raises(wol.WakeError, match="exited 2: no route"):
        wol.wake(host)


def test_a_sleeping_host_with_queued_jobs_is_woken_once_per_cooldown(queue, tmp_path):
    host = sleeping_host(tmp_path, wol_cooldown_seconds=3600.0)
    job = add_job(queue, "true")
    worker = HostWorker(queue, host)
    assert worker.tick() is False
    worker.tick()
    assert wakes_sent(tmp_path) == 1
    assert state_of(queue, job)[0] == "queued"

    worker.last_wake -= 3600
    worker.tick()
    assert wakes_sent(tmp_path) == 2


def test_a_paused_host_is_not_woken(queue, tmp_path):
    host = sleeping_host(tmp_path)
    add_job(queue, "true")
    queue.set_paused([host.name], True)
    HostWorker(queue, host).tick(force_probe=True)
    assert wakes_sent(tmp_path) == 0


@pytest.mark.parametrize(
    "job_settings", [{"hosts": ["elsewhere"]}, {"gpu": True}, {"engines": 4}, {"threads": 9}]
)
def test_a_host_is_not_woken_or_held_awake_for_a_job_it_can_never_run(
    queue, tmp_path, job_settings
):
    host = sleeping_host(tmp_path, max_engines=3, threads=8)
    add_job(queue, "true", **job_settings)
    HostWorker(queue, host).tick()
    assert wakes_sent(tmp_path) == 0
    assert not keep_awake_wanted(HostWorker(queue, replace(host, keep_awake=True)))


def test_a_host_with_an_empty_queue_is_not_woken(queue, tmp_path):
    HostWorker(queue, sleeping_host(tmp_path)).tick()
    assert wakes_sent(tmp_path) == 0


def keep_awake_wanted(worker: HostWorker) -> bool:
    return worker.probe_request(worker.running_jobs(), paused=False)["keep_awake"]["wanted"]


@pytest.mark.parametrize(("command", "end"), [("true", "done"), ("false", "failed")])
def test_a_host_is_held_awake_for_the_grace_period_after_a_job_ends(queue, tmp_path, command, end):
    running = local_host(tmp_path)
    job = add_job(queue, command, max_attempts=1)
    tick_until(HostWorker(queue, running), job, end)

    kept = replace(running, keep_awake=True, keep_awake_grace_seconds=600.0)
    # a new worker, as after a dispatcher restart
    assert keep_awake_wanted(HostWorker(queue, kept))
    paused = HostWorker(queue, kept).probe_request([], paused=True)
    assert paused["keep_awake"]["wanted"] is False

    status = queue.host_status(kept.name)
    queue.write_host_status(kept.name, {**status, "job_ended": status["job_ended"] - 601})
    assert not keep_awake_wanted(HostWorker(queue, kept))


def test_a_host_that_cannot_be_kept_awake_still_runs_its_jobs(queue, tmp_path):
    # a file where the keep-awake folder belongs, so the hold cannot be set up
    host = local_host(tmp_path, keep_awake=True)
    Path(host.work_directory).mkdir()
    (Path(host.work_directory) / "keep-awake").touch()
    job = add_job(queue, "true")
    worker = HostWorker(queue, host)
    tick_until(worker, job, "done")
    worker.tick()
    lines = status.status_lines(queue, {host.name: host}, 0, time.time())
    assert any(line.startswith("  here may fall asleep: FileExistsError") for line in lines)
    assert queue.events.read_text().count('"keep awake failed"') == 1, "logged once"


def write_hosts(queue, settings: str) -> None:
    (queue.root / "hosts.toml").write_text(f"[hosts.ryzen]\n{settings}\n")


def jobs_wake(queue, *arguments: str) -> int:
    return cli.main(["jobs", "wake", "--root", str(queue.root), *arguments])


def test_jobs_wake_wakes_a_paused_host_and_says_it_stays_paused(queue, tmp_path, capsys):
    write_hosts(queue, f'attended = true\nwol_command = "echo wake >> {tmp_path / "wakes"}"')
    assert jobs_wake(queue, "ryzen") == 0
    assert wakes_sent(tmp_path) == 1
    assert "stays paused" in capsys.readouterr().out


def test_jobs_wake_wait_ends_when_the_host_answers(queue, tmp_path, capsys, monkeypatch):
    write_hosts(queue, f'wol_command = "echo wake >> {tmp_path / "wakes"}"')
    monkeypatch.setattr(wake, "RESEND_SECONDS", 0.0)
    monkeypatch.setattr(wake, "POLL_SECONDS", 0.0)
    answers = iter([False, False, True])
    monkeypatch.setattr(wake, "answers", lambda host: next(answers))
    assert jobs_wake(queue, "ryzen", "--wait") == 0
    assert wakes_sent(tmp_path) == 3
    assert "answers after" in capsys.readouterr().out


def test_jobs_wake_wait_fails_when_the_host_stays_silent(queue, tmp_path, capsys):
    write_hosts(
        queue,
        'address = "nowhere"\nwol_wait_seconds = 0\nwol_command = "true"\n'
        f"ssh = {list(UNREACHABLE_SSH)!r}",
    )
    assert jobs_wake(queue, "ryzen", "--wait") == 1
    assert "no answer" in capsys.readouterr().out


def test_a_host_answers_when_its_helper_runs(tmp_path):
    assert wake.answers(local_host(tmp_path))
    assert not wake.answers(local_host(tmp_path, address="nowhere", ssh=UNREACHABLE_SSH))


@pytest.mark.parametrize(
    ("name", "message"), [("ryzen", "neither wol_mac"), ("other", "no such host")]
)
def test_jobs_wake_refuses_a_host_it_cannot_wake(queue, name, message):
    write_hosts(queue, "gpu = true")
    with pytest.raises(SystemExit, match=message):
        jobs_wake(queue, name)
