"""The disk guard: no job starts on a host whose disk is under its floor, and its jobs stop
under the lower stop floor."""

import json
import shutil
import time
from dataclasses import replace

from reason8.jobs import status
from reason8.jobs.dispatcher import HostWorker
from reason8.jobs.hosts import load_hosts
from tests.jobs.test_dispatcher import add_job, local_host, state_of, wait_until

# a host's last pass as the dispatcher wrote it before it checked disks
STATUS_WITHOUT_DISK = {
    "host": "here",
    "paused": False,
    "checked": 1797234255.0,
    "reachable": True,
    "last_seen": 1797234255.0,
    "probe": {
        "boot_id": "b",
        "cpus": 16,
        "load": 1.5,
        "engines_outside": 0,
        "code_present": [],
        "time": 1797234255.0,
        "memory_available_gb": 30.0,
        "memory_total_gb": 56.0,
    },
    "attempts": {},
}


def free_gb(path) -> float:
    return shutil.disk_usage(path).free / 1024**3


def test_no_job_starts_on_a_host_under_its_disk_floor(queue, tmp_path):
    floor = round(free_gb(tmp_path) + 1000)
    host = local_host(tmp_path, disk_floor_gb={str(tmp_path): floor})
    job = add_job(queue, "true")
    HostWorker(queue, host).tick()
    assert state_of(queue, job)[0] == "queued"
    hold = queue.host_status("here")["hold"]
    assert hold.startswith(f"disk low: {tmp_path} ") and hold.endswith(f" GB < {floor} GB")

    lines = status.status_lines(queue, {"here": host}, 0, time.time())
    assert f"  here starts nothing: {hold}" in lines
    events = [json.loads(line) for line in queue.events.read_text().splitlines()]
    assert any(
        {"event": "held", "host": "here", "reason": hold}.items() <= event.items()
        for event in events
    )

    HostWorker(queue, replace(host, disk_floor_gb={str(tmp_path): 1})).tick()
    assert state_of(queue, job)[0] in ("running", "done")
    assert queue.host_status("here")["hold"] is None


def test_a_disk_that_cannot_be_checked_holds_the_host(queue, tmp_path):
    missing = str(tmp_path / "not-mounted")
    host = local_host(tmp_path, disk_floor_gb={missing: 1})
    job = add_job(queue, "true")
    HostWorker(queue, host).tick()
    assert state_of(queue, job)[0] == "queued"
    assert queue.host_status("here")["hold"].startswith(f"disk not checked: {missing}: ")


def test_running_jobs_stop_only_under_the_stop_floor(queue, tmp_path):
    starts = tmp_path / "starts"
    host = local_host(tmp_path)
    job = add_job(queue, f"echo $$ >> {starts}; sleep 600")
    HostWorker(queue, host).tick()
    wait_until(lambda: starts.exists())

    over_free = round(free_gb(tmp_path) + 1000)
    held = replace(host, disk_floor_gb={str(tmp_path): over_free})
    HostWorker(queue, held).tick()
    assert state_of(queue, job)[0] == "running", "a low disk alone leaves running jobs alone"

    stopping = replace(held, disk_stop_gb={str(tmp_path): over_free})
    HostWorker(queue, stopping).tick()
    state, stopped = state_of(queue, job)
    assert state == "queued" and stopped.failures == 0
    assert stopped.reason.startswith(f"disk low: {tmp_path} ")
    assert stopped.reason.endswith("the stop floor")
    HostWorker(queue, stopping).tick()
    assert state_of(queue, job)[0] == "queued", "nothing starts again under the floor"


def test_hosts_toml_with_and_without_disk_floors_loads(queue, tmp_path):
    (queue.root / "hosts.toml").write_text(
        "[hosts.fractal]\nmemory_floor_gb = 8\n"
        '[hosts.wsl]\ndisk_floor_gb = { "/" = 50, "/mnt/c" = 25 }\n'
        'disk_stop_gb = { "/mnt/c" = 10 }\n'
    )
    hosts = load_hosts(queue.root / "hosts.toml")
    assert hosts["fractal"].disk_paths == []
    assert hosts["wsl"].disk_floor_gb == {"/": 50, "/mnt/c": 25}
    assert hosts["wsl"].disk_paths == ["/", "/mnt/c"]


def test_status_reads_a_host_state_written_before_disks_were_checked(queue, tmp_path, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    queue.write_host_status("here", STATUS_WITHOUT_DISK)
    lines = status.status_lines(queue, {"here": local_host(tmp_path)}, 0, 1797234260.0)
    [row] = [line for line in lines if line.startswith("here ")]
    assert row.split() == ["here", "resumed", "5s", "0", "30.0/56", "-", "-", "1.5"]
    assert not any("starts nothing" in line for line in lines)
