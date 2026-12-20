import os
import time
from pathlib import Path

import pytest

from reason8 import cli
from reason8.jobs import add, cancel, status
from reason8.jobs.collection import Collector, needs_collection
from reason8.jobs.dispatcher import HostWorker
from reason8.jobs.queue import Job
from tests.jobs.test_collection import run_command, write_hosts
from tests.jobs.test_dispatcher import state_of, tick_until

OPTIONS = [
    "--collect",
    "exports",
    "exports",
    "--collect-files",
    "out/collect.txt",
    "--collect-on-failure",
]


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "fractal-data"))


def test_dispatcher_collects_only_the_listed_files_without_retrying(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    failed = failed_export(queue, hosts, tmp_path, *OPTIONS)
    assert not (queue.root / "results" / failed.id).exists()
    lines = status.status_lines(queue, hosts, 3, time.time())
    assert any("1 failed job" in line for line in lines)

    collector = Collector(queue, hosts["remote"], hosts)
    collector.automatic_pass()
    state, recovered = state_of(queue, failed)
    assert state == "failed" and recovered.history == failed.history
    assert recovered.collection["files"] == 1
    assert not needs_collection(recovered)
    target = tmp_path / "fractal-data" / "exports"
    assert list(target.iterdir()) == [target / "part one.csv"]
    assert (target / "part one.csv").read_text() == "ready"
    assert (tmp_path / "remote-data/exports/part one.csv").exists()
    lines = status.status_lines(queue, hosts, 3, time.time())
    assert "collected 1 file from 1 failed job" in lines
    assert not collector.pending_jobs()

    arguments = cli.make_parser().parse_args(
        ["jobs", "retry", "--root", str(queue.root), failed.id]
    )
    cancel.run_retry(arguments)
    state, retried = state_of(queue, failed)
    assert state == "queued" and retried.collection is None
    assert collector.collect_now([failed], print)["not collected"] == 1
    assert queue.read("failed", failed.id) is None


def test_attach_to_old_failures_skips_cancellations_and_rejects_missing_files(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    failed = failed_export(queue, hosts, tmp_path)
    cancelled = Job.from_json(failed.to_json())
    cancelled.id = "cancelled"
    cancelled.cancel_requested = True
    queue.write("failed", cancelled)
    collector = Collector(queue, hosts["remote"], hosts)
    assert not collector.pending_jobs()
    run_command(queue, "set-collect", "*", *OPTIONS)
    assert [job.id for job in collector.pending_jobs()] == [failed.id]
    output = tmp_path / "remote-data/exports/part one.csv"
    output.unlink()
    assert run_command(queue, "collect") == 1
    assert "missing" in state_of(queue, failed)[1].collection["note"]
    assert not (tmp_path / "fractal-data/exports").exists()
    output.write_text("ready")
    run_command(queue, "set-collect", failed.id, *OPTIONS[:-1])
    assert not collector.pending_jobs()
    run_command(queue, "set-collect", failed.id, *OPTIONS)
    assert run_command(queue, "collect") == 0
    assert not collector.pending_jobs()


def test_empty_list_does_not_collect_the_directory(queue, tmp_path):
    hosts = write_hosts(queue, tmp_path)
    failed = failed_export(queue, hosts, tmp_path, *OPTIONS)
    (Path(failed.directory) / "work/out/collect.txt").write_text("# nothing ready")
    assert run_command(queue, "collect") == 0
    assert not (tmp_path / "fractal-data/exports").exists()
    assert state_of(queue, failed)[1].collection["files"] == 0


@pytest.mark.parametrize("problem", ["stale", "missing", "outside", "file source"])
def test_invalid_lists_never_trigger_a_folder_copy(queue, tmp_path, problem):
    hosts = write_hosts(queue, tmp_path)
    failed = failed_export(queue, hosts, tmp_path, *OPTIONS)
    listing = Path(failed.directory) / "work/out/collect.txt"
    if problem == "stale":
        os.utime(listing, (1, 1))
    elif problem == "outside":
        listing.write_text("../other")
    elif problem == "file source":
        run_command(
            queue, "set-collect", failed.id, "--collect", "exports/part one.csv", *OPTIONS[2:]
        )
    else:
        listing.unlink()
    assert run_command(queue, "collect") == 1
    assert state_of(queue, failed)[1].collection["state"] == "failed"
    assert not (tmp_path / "fractal-data/exports").exists()


@pytest.mark.parametrize("options", [OPTIONS[:3] + OPTIONS[-1:], [*OPTIONS, "--collect-remove"]])
def test_collection_on_failure_requires_a_list_and_keeps_host_files(queue, tmp_path, options):
    write_hosts(queue, tmp_path)
    with pytest.raises(SystemExit, match="--collect-on-failure"):
        run_command(queue, "set-collect", "*", *options)


def failed_export(queue, hosts, tmp_path, *options):
    source = tmp_path / "remote-data/exports"
    source.mkdir()
    (source / "part one.csv").write_text("ready")
    (source / "part two.csv").write_text("unfinished")
    command = (
        'mkdir -p "$REASON8_JOB_DIR/out" && '
        'echo "part one.csv" > "$REASON8_JOB_DIR/out/collect.txt"; exit 1'
    )
    arguments = cli.make_parser().parse_args(
        [
            "jobs",
            "add",
            "--no-samples",
            "--name",
            "batch",
            "--host",
            "remote",
            "--attempts",
            "1",
            "--result",
            "out",
            *options,
            command,
        ]
    )
    (job,) = queue.add(add.make_jobs(arguments, None, time.time()))
    tick_until(HostWorker(queue, hosts["remote"]), job, "failed")
    return state_of(queue, job)[1]
