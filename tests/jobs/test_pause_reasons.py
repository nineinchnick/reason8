"""Who paused or resumed a host, when and why, in the host state, events and `jobs status`."""

import json
import time

from reason8 import cli
from reason8.jobs import pause, status
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import os_user

# host-state.json as the queue wrote it before pauses had an author and a reason
HOST_STATE_WITHOUT_AUTHORS = {
    "ryzen": {"paused": False, "since": 1797232940.408},
    "fractal": {"paused": True, "since": 1797232948.815},
}


def run_command(queue, *arguments: str) -> None:
    command, *rest = arguments
    parsed = cli.make_parser().parse_args(["jobs", command, "--root", str(queue.root), *rest])
    {"pause": pause.run, "resume": pause.run_resume}[command](parsed)


def write_hosts(queue, tmp_path) -> dict:
    (queue.root / "hosts.toml").write_text(
        f'[hosts.fractal]\nwork_directory = "{tmp_path}/work-fractal"\n'
        f'[hosts.ryzen]\nattended = true\nwork_directory = "{tmp_path}/work-ryzen"\n'
    )
    return load_hosts(queue.root / "hosts.toml")


def last_event(queue) -> dict:
    return json.loads(queue.events.read_text().splitlines()[-1])


def test_a_pause_records_who_when_and_why(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    before = time.time()
    run_command(queue, "pause", "fractal", "--reason", "C: under 30 GB", "--by", "resim-agent")
    record = queue.read_host_state()["fractal"]
    assert record["paused"] and record["since"] >= round(before, 3)
    assert (record["user"], record["by"], record["reason"]) == (
        os_user(),
        "resim-agent",
        "C: under 30 GB",
    )
    event = last_event(queue)
    assert event["event"] == "paused" and event["host"] == "fractal"
    assert (event["user"], event["by"], event["reason"]) == (
        os_user(),
        "resim-agent",
        "C: under 30 GB",
    )
    lines = status.status_lines(queue, hosts, 0, record["since"] + 125)
    since = time.strftime("%Y-%m-%d %H:%M", time.localtime(record["since"]))
    expected = f"  fractal paused {since} (2m05s ago) by {os_user()} as resim-agent: C: under 30 GB"
    assert expected in lines


def test_plain_pause_and_resume_still_work_and_record_the_user(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    run_command(queue, "resume")
    run_command(queue, "pause")
    record = queue.read_host_state()["ryzen"]
    assert record["paused"] and record["user"] == os_user()
    assert record["by"] is None and record["reason"] is None
    assert queue.paused_hosts(hosts.values()) == {"ryzen"}
    lines = status.status_lines(queue, hosts, 0, time.time())
    assert any(line.endswith(f"by {os_user()}: no reason given") for line in lines)

    run_command(queue, "resume", "--all", "--reason", "back home")
    assert queue.paused_hosts(hosts.values()) == set()
    assert queue.read_host_state()["fractal"]["reason"] == "back home"
    event = last_event(queue)
    assert event["event"] == "resumed" and event["reason"] == "back home"


def test_a_host_state_written_before_authors_were_recorded_still_loads(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    queue.host_state.write_text(json.dumps(HOST_STATE_WITHOUT_AUTHORS))
    assert queue.paused_hosts(hosts.values()) == {"fractal"}
    lines = status.status_lines(queue, hosts, 0, 1797232948.815 + 60)
    [note] = [line for line in lines if line.startswith("  fractal paused")]
    assert note.endswith("(1m00s ago): no reason given")
    assert not any(line.startswith("  ryzen") for line in lines)


def test_an_attended_host_never_paused_by_hand_says_so(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    lines = status.status_lines(queue, hosts, 0, time.time())
    assert "  ryzen paused: attended, not resumed since the queue began" in lines
