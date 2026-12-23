"""Collecting done jobs' outputs end to end: real jobs on a host reached through a stand-in for
ssh, copied by rsync into a Fractal data folder of the test's own."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from reason8 import cli
from reason8.jobs import collect, collection, pause, status
from reason8.jobs.collection import Collector, Declaration, HostHeld, needs_collection
from reason8.jobs.dispatcher import HostWorker
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import Job, JobQueue
from tests.jobs.test_dispatcher import add_job, pid_alive, state_of, tick_until, wait_until

BIG_FILE_MB = 24
# the big file takes 24 s at this rate, so a copy that has just begun is caught in the middle
# on a busy machine too; the tests lift the limit once they have caught it
SLOW_COPY = "collect_mb_per_second = 1"


@pytest.fixture(autouse=True)
def fractal_data(tmp_path, monkeypatch):
    """Fractal's data folder, where collections land."""
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "fractal-data"))


def write_hosts(queue: JobQueue, tmp_path: Path, remote: str = "", fractal: str = "") -> dict:
    """``fractal`` is local, as on Fractal; ``remote`` is reached through a stand-in for ssh
    that runs the command in a local shell, and fails as ssh does while ``unreachable`` exists."""
    flag = tmp_path / "unreachable"
    (tmp_path / "remote-data").mkdir(exist_ok=True)
    ssh = (
        f"'sh', '-c', '[ -e {flag} ] && {{ echo \"connect to host: timed out\" >&2; exit 255; }};"
        " shift; exec sh -c \"$*\"', 'ssh'"
    )
    (queue.root / "hosts.toml").write_text(
        f'[hosts.fractal]\nwork_directory = "{tmp_path}/work-fractal"\nmemory_floor_gb = 0\n'
        f"{fractal}\n"
        f'[hosts.remote]\naddress = "remote"\nssh = [{ssh}]\n'
        f'work_directory = "{tmp_path}/work-remote"\nmemory_floor_gb = 0\n'
        f'data_directory = "{tmp_path}/remote-data"\nstop_grace_seconds = 1.0\n{remote}\n'
    )
    return load_hosts(queue.root / "hosts.toml")


def run_done(queue: JobQueue, hosts: dict, command: str, host: str = "remote", **settings):
    job = add_job(queue, command, hosts=[host], **settings)
    tick_until(HostWorker(queue, hosts[host]), job, "done")
    return job


def collector(queue: JobQueue, hosts: dict, tmp_path: Path, host: str = "remote") -> Collector:
    return Collector(queue, hosts[host], hosts)


def collection_of(queue: JobQueue, job) -> dict:
    return state_of(queue, job)[1].collection or {}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def big_file_job(queue, hosts, tmp_path):
    source = tmp_path / "remote-data" / "state"
    command = (
        f"mkdir -p '{source}/date=1' && head -c {BIG_FILE_MB * 1024 * 1024} /dev/urandom"
        f" > '{source}/date=1/game one.bin'"
    )
    declaration = Declaration(source="state", target="state").to_dict()
    return run_done(queue, hosts, command, collect=[declaration])


def wait_until_copying(tmp_path: Path) -> None:
    """Until rsync has written some of the big file under its temporary name."""
    folder = tmp_path / "fractal-data" / "state" / "date=1"
    wait_until(lambda: any(part.stat().st_size for part in folder.glob(".game one.bin.*")))


def run_command(queue, *arguments: str):
    command, *rest = arguments
    parsed = cli.make_parser().parse_args(["jobs", command, "--root", str(queue.root), *rest])
    runners = {
        "pause": pause.run,
        "resume": pause.run_resume,
        "collect": collect.run,
        "set-collect": collect.run_set,
    }
    return runners[command](parsed)


def test_a_done_jobs_listed_files_come_to_fractal_and_the_job_says_so(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    source = tmp_path / "remote-data" / "state"
    command = (
        f"mkdir -p '{source}/date=1' \"$REASON8_JOB_DIR/out\""
        f" && echo one > '{source}/date=1/a game.parquet'"
        f" && echo two > '{source}/date=1/b.jsonl.gz'"
        f" && echo other > '{source}/date=1/not ours.parquet'"
        ' && printf "date=1/a game.parquet\\ndate=1/b.jsonl.gz\\n" > "$REASON8_JOB_DIR/out/list"'
    )
    declaration = Declaration(source="state", target="state-v8", files="out/list").to_dict()
    job = run_done(queue, hosts, command, results=["out"], collect=[declaration])
    assert needs_collection(state_of(queue, job)[1])

    collector(queue, hosts, tmp_path).automatic_pass()

    target = tmp_path / "fractal-data" / "state-v8" / "date=1"
    assert sorted(path.name for path in target.iterdir()) == ["a game.parquet", "b.jsonl.gz"]
    assert (target / "a game.parquet").read_text() == "one\n"
    remote_time = (source / "date=1" / "b.jsonl.gz").stat().st_mtime
    assert int((target / "b.jsonl.gz").stat().st_mtime) == int(remote_time)
    state, collected = state_of(queue, job)
    assert state == "done" and collected.collection["state"] == "collected"
    assert collected.collection["files"] == 2 and not needs_collection(collected)
    assert (source / "date=1" / "a game.parquet").exists(), "host copies are kept by default"
    assert "to collect:" not in status.status_lines(queue, hosts, 3, time.time())


def test_an_unreachable_host_waits_and_is_collected_when_it_answers(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    source = tmp_path / "remote-data" / "out.txt"
    declaration = Declaration(source="out.txt", target="small").to_dict()
    job = run_done(queue, hosts, f"echo result > '{source}'", collect=[declaration])

    (tmp_path / "unreachable").touch()
    HostWorker(queue, hosts["remote"]).tick()
    collector(queue, hosts, tmp_path).automatic_pass()
    state, waiting = state_of(queue, job)
    assert state == "done" and needs_collection(waiting)
    lines = status.status_lines(queue, hosts, 3, time.time())
    assert any("remote: 1 done jobs; held: host unreachable" in line for line in lines)
    assert run_command(queue, "collect", "remote") == 1, "the command says it did not collect"
    assert collection_of(queue, job).get("tries", 0) == 0, "unreachable is not a failed try"

    (tmp_path / "unreachable").unlink()
    HostWorker(queue, hosts["remote"]).tick()
    collector(queue, hosts, tmp_path).automatic_pass()
    assert (tmp_path / "fractal-data" / "small" / "out.txt").read_text() == "result\n"
    assert collection_of(queue, job)["state"] == "collected"


def test_a_pause_stops_the_copy_at_once_and_resume_continues_it(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path, remote=SLOW_COPY)
    job = big_file_job(queue, hosts, tmp_path)
    partial = queue.root / "collect" / "remote-partial" / "game one.bin"
    copying = threading.Thread(target=collector(queue, hosts, tmp_path).automatic_pass)
    copying.start()
    wait_until_copying(tmp_path)

    run_command(queue, "pause", "remote")
    copying.join(timeout=60)
    assert not copying.is_alive()
    assert partial.exists()
    target = tmp_path / "fractal-data" / "state" / "date=1" / "game one.bin"
    assert not target.exists(), "only a complete file takes its name"
    kept = partial.stat().st_size
    assert 0 < kept < BIG_FILE_MB * 1024 * 1024
    assert state_of(queue, job)[0] == "done" and needs_collection(state_of(queue, job)[1])
    lines = status.status_lines(queue, hosts, 3, time.time())
    assert any("remote: 1 done jobs" in line and "host paused" in line for line in lines)
    collector(queue, hosts, tmp_path).automatic_pass()
    assert not target.exists(), "a paused host is not collected"

    run_command(queue, "resume", "remote")
    collector(queue, write_hosts(queue, tmp_path), tmp_path).automatic_pass()
    assert not partial.exists(), "rsync used up the part it had"
    source = tmp_path / "remote-data" / "state" / "date=1" / "game one.bin"
    assert digest(target) == digest(source)
    assert collection_of(queue, job)["state"] == "collected"


def test_a_dispatcher_killed_mid_copy_leaves_the_next_one_to_finish_it(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path, remote=SLOW_COPY)
    job = big_file_job(queue, hosts, tmp_path)
    queue.set_paused(["fractal"], True)
    record = queue.root / "collect" / "remote.copy.json"

    first = start_dispatcher(queue, tmp_path)
    try:
        wait_until_copying(tmp_path)
        orphan = collect_record_pid(record)
    finally:
        first.kill()
        first.wait()
    assert pid_alive(orphan)
    write_hosts(queue, tmp_path)
    second = start_dispatcher(queue, tmp_path)
    try:
        wait_until(lambda: collection_of(queue, job).get("state") == "collected")
    finally:
        second.send_signal(signal.SIGTERM)
        second.wait(timeout=60)
    source = tmp_path / "remote-data" / "state" / "date=1" / "game one.bin"
    target = tmp_path / "fractal-data" / "state" / "date=1" / "game one.bin"
    assert digest(target) == digest(source)
    assert not pid_alive(orphan)


def start_dispatcher(queue: JobQueue, tmp_path: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", "from reason8.cli import main; main()", "jobs", "dispatch"]
        + ["--root", str(queue.root), "--interval", "0.5"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def collect_record_pid(record: Path) -> int:
    return json.loads(record.read_text())["pid"]


def test_a_different_file_on_fractal_is_a_conflict_and_nothing_is_overwritten(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    source = tmp_path / "remote-data" / "state"
    command = (
        f"mkdir -p '{source}' && echo new > '{source}/clash' && echo same > '{source}/equal'"
        f" && echo fresh > '{source}/fresh'"
    )
    declaration = Declaration(source="state", target="state").to_dict()
    job = run_done(queue, hosts, command, collect=[declaration])
    target = tmp_path / "fractal-data" / "state"
    target.mkdir(parents=True)
    (target / "clash").write_text("old\n")
    os.utime(target / "clash", (1_000_000_000, 1_000_000_000))
    (target / "equal").write_text("same\n")
    os.utime(target / "equal", (1_000_000_000, 1_000_000_000))

    collector(queue, hosts, tmp_path).automatic_pass()
    collection = collection_of(queue, job)
    assert collection["state"] == "conflict" and "clash" in collection["note"]
    assert (target / "clash").read_text() == "old\n"
    assert not (target / "fresh").exists()
    lines = status.status_lines(queue, hosts, 3, time.time())
    assert any("conflict" in line and "clash" in line for line in lines)
    collector(queue, hosts, tmp_path).automatic_pass()
    assert collection_of(queue, job)["tries"] == 1, "a conflict waits for someone to look"

    (target / "clash").rename(target / "clash.old")
    assert run_command(queue, "collect", job.name) == 0
    assert (target / "clash").read_text() == "new\n" and (target / "clash.old").exists()
    assert (target / "fresh").read_text() == "fresh\n"
    assert int((target / "equal").stat().st_mtime) == 1_000_000_000, "same content: untouched"


def test_no_collection_below_fractals_disk_floor(queue, tmp_path):
    data = tmp_path / "fractal-data"
    data.mkdir()
    hosts = write_hosts(queue, tmp_path, fractal=f'disk_floor_gb = {{ "{data}" = 1000000 }}')
    source = tmp_path / "remote-data" / "out.txt"
    declaration = Declaration(source="out.txt", target="small").to_dict()
    job = run_done(queue, hosts, f"echo result > '{source}'", collect=[declaration])

    collector(queue, hosts, tmp_path).automatic_pass()
    state, waiting = state_of(queue, job)
    assert state == "done" and needs_collection(waiting)
    assert not (data / "small").exists()
    lines = status.status_lines(queue, hosts, 3, time.time())
    assert any("held: disk low" in line and "under the floor" in line for line in lines)


def test_a_job_on_fractal_needs_no_copy_unless_its_outputs_are_elsewhere(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    data = tmp_path / "fractal-data"
    in_place = Declaration(source=str(data / "state"), target="state").to_dict()
    elsewhere = Declaration(source=str(tmp_path / "scratch" / "state"), target="state").to_dict()
    first = run_done(
        queue,
        hosts,
        f"mkdir -p '{data}/state' && echo a > '{data}/state/a'",
        "fractal",
        collect=[in_place],
    )
    second = run_done(
        queue,
        hosts,
        f"mkdir -p '{tmp_path}/scratch/state' && echo b > '{tmp_path}/scratch/state/b'",
        "fractal",
        collect=[elsewhere],
    )
    collector(queue, hosts, tmp_path, "fractal").automatic_pass()
    assert collection_of(queue, first)["state"] == "not needed"
    assert collection_of(queue, second)["state"] == "collected"
    assert (data / "state" / "b").read_text() == "b\n"


def test_remove_after_collection_removes_only_the_collected_host_files(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    source = tmp_path / "remote-data" / "state"
    command = (
        f"mkdir -p '{source}' \"$REASON8_JOB_DIR\" && echo a > '{source}/a'"
        f" && echo b > '{source}/b' && echo a > \"$REASON8_JOB_DIR/list\""
    )
    declaration = Declaration(
        source="state", target="state", files="list", remove_source=True
    ).to_dict()
    job = run_done(queue, hosts, command, results=["list"], collect=[declaration])
    collector(queue, hosts, tmp_path).automatic_pass()
    assert collection_of(queue, job)["removed"] == 1
    assert not (source / "a").exists() and (source / "b").exists()
    assert (tmp_path / "fractal-data" / "state" / "a").read_text() == "a\n"


def test_set_collect_reaches_queued_running_and_done_jobs_by_pattern(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    source = tmp_path / "remote-data" / "out.txt"
    done = run_done(queue, hosts, f"echo result > '{source}'", name="resim-a")
    queued = add_job(queue, "true", name="resim-b", hosts=["nowhere"])
    other = add_job(queue, "true", name="eval-c", hosts=["nowhere"])

    run_command(queue, "set-collect", "resim-*", "--collect", "out.txt", "small")
    declaration = [Declaration(source="out.txt", target="small").to_dict()]
    assert state_of(queue, done)[1].collect == declaration
    assert state_of(queue, queued)[1].collect == declaration
    assert state_of(queue, other)[1].collect == []
    collector(queue, hosts, tmp_path).automatic_pass()
    assert (tmp_path / "fractal-data" / "small" / "out.txt").read_text() == "result\n"


def test_add_takes_the_declarations(tmp_path):
    from reason8.jobs import add

    arguments = cli.make_parser().parse_args(
        ["jobs", "add", "--no-samples", "--name", "resim", "--count", "2", "--result", "out"]
        + ["--collect", "state-v8", "state-v8", "--collect-files", "out/collect.txt", "true"]
    )
    jobs = add.make_jobs(arguments, None, time.time())
    expected = Declaration(source="state-v8", target="state-v8", files="out/collect.txt")
    assert [job.collect for job in jobs] == [[expected.to_dict()]] * 2


def test_collect_waits_for_the_running_copy_and_then_obeys_a_pause_and_fresh_records(
    queue, tmp_path
):
    hosts = write_hosts(queue, tmp_path)
    source = tmp_path / "remote-data" / "out.txt"
    declaration = Declaration(source="out.txt", target="small", remove_source=True).to_dict()
    job = run_done(queue, hosts, f"echo result > '{source}'", collect=[declaration])
    stale = [state_of(queue, job)[1]]
    lines: list[str] = []
    waiting = collector(queue, hosts, tmp_path)
    with queue.lock("collect-remote"):
        collecting = threading.Thread(target=waiting.collect_now, args=(stale, lines.append))
        collecting.start()
        wait_until(lambda: any("waiting" in line for line in lines))
        queue.set_paused(["remote"], True)
    collecting.join(timeout=60)
    assert not collecting.is_alive() and not (tmp_path / "fractal-data" / "small").exists()

    queue.set_paused(["remote"], False)
    collector(queue, hosts, tmp_path).automatic_pass()
    assert collection_of(queue, job)["state"] == "collected" and not source.exists()
    lines.clear()
    collector(queue, hosts, tmp_path).collect_now(stale, lines.append)
    assert lines == ["remote: job: collected meanwhile"]
    assert collection_of(queue, job)["state"] == "collected", "not tried again from a stale list"


def test_a_stopped_copy_has_ended_when_its_collector_goes_on(queue, tmp_path):
    """rsync's receiver saves the partial file after the process that started it is gone."""
    ready, saved = tmp_path / "ready", tmp_path / "saved"
    receiver = (
        f"trap 'sleep 0.5; echo > {saved}; exit' TERM; echo > {ready}; while :; do sleep 0.05; done"
    )
    command = ["sh", "-c", 'trap "exit 20" TERM; (sh -c "$0") & wait', receiver]
    hosts = write_hosts(queue, tmp_path)
    stopping = Collector(queue, hosts["remote"], hosts, should_stop=ready.exists)
    with pytest.raises(HostHeld):
        stopping.run_rsync(command, Job(id="job", name="job", command=""), None, "copying")
    assert saved.exists()


def test_a_copy_that_cannot_be_recorded_is_not_left_running(queue, tmp_path, monkeypatch):
    def disk_full(path, value):
        raise OSError("no space left")

    monkeypatch.setattr(collection, "write_json", disk_full)
    started = []

    class RecordedPopen(subprocess.Popen):
        def __init__(self, *arguments, **options):
            super().__init__(*arguments, **options)
            started.append(self)

    monkeypatch.setattr(collection.subprocess, "Popen", RecordedPopen)
    copying = collector(queue, write_hosts(queue, tmp_path), tmp_path)
    with pytest.raises(OSError, match="no space left"):
        copying.run_rsync(["sleep", "600"], Job(id="job", name="job", command=""), None, "copying")
    assert started[0].poll() is not None


def test_two_writers_of_a_hosts_status_do_not_take_each_others_file(queue, tmp_path, monkeypatch):
    path = tmp_path / "remote.json"
    replace = os.replace
    second = threading.Thread(target=collection.write_json, args=(path, {"writer": 2}))

    def replace_after_the_second_writer(source, target):
        monkeypatch.setattr(collection.os, "replace", replace)
        second.start()
        second.join()
        replace(source, target)

    monkeypatch.setattr(collection.os, "replace", replace_after_the_second_writer)
    collection.write_json(path, {"writer": 1})
    assert collection.read_json(path) == {"writer": 1}
    assert [file.name for file in tmp_path.glob("remote.json*")] == ["remote.json"]


def test_a_pause_with_an_earlier_time_than_the_collection_still_stops_it(queue, tmp_path):
    """The recorded time is rounded, and the clock can be set back between the two."""
    hosts = write_hosts(queue, tmp_path)
    job = small_file_job(queue, hosts, tmp_path)
    lines: list[str] = []
    waiting = collector(queue, hosts, tmp_path)
    with queue.lock("collect-remote"):
        collecting = threading.Thread(
            target=waiting.collect_now, args=([state_of(queue, job)[1]], lines.append)
        )
        collecting.start()
        wait_until(lambda: any("waiting" in line for line in lines))
        queue.host_state.write_text(json.dumps({"remote": {"paused": True, "since": 1.0}}))
    collecting.join(timeout=60)
    assert not collecting.is_alive() and not (tmp_path / "fractal-data" / "small").exists()


def test_a_pause_stops_a_collection_that_waits_for_another_one_to_end(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    job = small_file_job(queue, hosts, tmp_path)
    outcomes: list[dict] = []
    waiting = collector(queue, hosts, tmp_path)
    asked = threading.Event()
    read_pause = waiting.pause_record

    def pause_record():
        pause = read_pause()
        asked.set()
        return pause

    waiting.pause_record = pause_record
    with queue.lock("collect-remote-now"):
        collecting = threading.Thread(
            target=lambda: outcomes.append(
                waiting.collect_now([state_of(queue, job)[1]], lambda line: None)
            )
        )
        collecting.start()
        assert asked.wait(timeout=60)
        queue.set_paused(["remote"], True)
    collecting.join(timeout=60)
    assert outcomes == [{"collected": 0, "not collected": 0}]
    assert not (tmp_path / "fractal-data" / "small").exists()


def test_a_collection_asked_for_on_a_paused_host_runs(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    small_file_job(queue, hosts, tmp_path)
    queue.set_paused(["remote"], True)
    assert run_command(queue, "collect", "remote") == 0
    assert (tmp_path / "fractal-data" / "small" / "out.txt").read_text() == "result\n"


def small_file_job(queue, hosts, tmp_path):
    source = tmp_path / "remote-data" / "out.txt"
    declaration = Declaration(source="out.txt", target="small").to_dict()
    return run_done(queue, hosts, f"echo result > '{source}'", collect=[declaration])
