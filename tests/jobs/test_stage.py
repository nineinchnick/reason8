"""Staging declared inputs from Fractal to a host before launching a job."""

import os
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from reason8 import cli
from reason8.jobs import cancel, placement, rebalance, stage
from reason8.jobs.dispatcher import HostWorker
from reason8.jobs.hosts import Host
from reason8.jobs.queue import Job
from reason8.jobs.stage import StageDeclaration, manifest_digest
from tests.jobs.test_dispatcher import (
    UNREACHABLE_SSH,
    add_job,
    local_host,
    pid_alive,
    state_of,
    tick_until,
    wait_until,
)

RSYNC_FAKE_SSH = ("sh", "-c", 'shift; exec sh -c "$*"', "ssh")


@pytest.fixture(autouse=True)
def fractal_data(tmp_path, monkeypatch):
    data = tmp_path / "fractal-data"
    data.mkdir()
    monkeypatch.setenv("REASON8_DATA_DIR", str(data))
    return data


def remote_host(tmp_path: Path, name: str = "remote", **settings) -> Host:
    data = tmp_path / f"{name}-data"
    data.mkdir(exist_ok=True)
    defaults = {
        "address": name,
        "ssh": RSYNC_FAKE_SSH,
        "environment": {"REASON8_DATA_DIR": str(data)},
    }
    return local_host(tmp_path, name=name, **{**defaults, **settings})


def test_directory_and_file_inputs_stage_to_remote_host_before_launch(
    queue, tmp_path, fractal_data
):
    folder = fractal_data / "inputs" / "pack"
    (folder / "nested").mkdir(parents=True)
    content_file = folder / "nested" / "with space.txt"
    content_file.write_text("packed\n", encoding="utf-8")
    script = fractal_data / "scripts" / "check.sh"
    script.parent.mkdir(parents=True)
    script.write_text(
        'cat "$REASON8_DATA_DIR/staged/pack/nested/with space.txt"\n', encoding="utf-8"
    )

    host = remote_host(tmp_path)
    staged = [
        StageDeclaration(source="inputs/pack", target="staged/pack").to_dict(),
        StageDeclaration(source=str(script), target="staged/check.sh").to_dict(),
    ]
    job = add_job(
        queue,
        'sh "$REASON8_DATA_DIR/staged/check.sh" > "$REASON8_JOB_DIR/out"',
        stage=staged,
        results=["out"],
    )
    tick_until(HostWorker(queue, host), job, "done")
    assert (queue.root / "results" / job.id / "out").read_text(encoding="utf-8") == "packed\n"

    # Same size and identical mtime still sync because rsync verifies checksums.
    old_stat = content_file.stat()
    content_file.write_text("PACKED\n", encoding="utf-8")
    os.utime(content_file, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    second = add_job(
        queue,
        'sh "$REASON8_DATA_DIR/staged/check.sh" > "$REASON8_JOB_DIR/out"',
        name="second",
        stage=staged,
        results=["out"],
    )
    tick_until(HostWorker(queue, host), second, "done")
    assert (queue.root / "results" / second.id / "out").read_text(encoding="utf-8") == "PACKED\n"


def test_local_host_skips_same_place_and_defers_overlapping_paths_to_remote(
    queue, tmp_path, fractal_data
):
    existing = fractal_data / "shared" / "engine"
    existing.mkdir(parents=True)
    (existing / "model.bin").write_text("same\n", encoding="utf-8")
    fractal = local_host(tmp_path, "fractal", environment={"REASON8_DATA_DIR": str(fractal_data)})
    remote = remote_host(tmp_path, "orb")

    same = add_job(
        queue,
        'cat "$REASON8_DATA_DIR/shared/engine/model.bin" > "$REASON8_JOB_DIR/out"',
        name="same",
        hosts=["fractal"],
        stage=[StageDeclaration(source="shared/engine", target="shared/engine").to_dict()],
        results=["out"],
    )
    overlap = add_job(
        queue,
        'cat "$REASON8_DATA_DIR/shared/engine/engine/model.bin" > "$REASON8_JOB_DIR/out"',
        name="overlap",
        hosts=["fractal", "orb"],
        stage=[StageDeclaration(source="shared", target="shared/engine").to_dict()],
        results=["out"],
    )
    tick_until(HostWorker(queue, fractal), same, "done")
    assert (queue.root / "results" / same.id / "out").read_text(encoding="utf-8") == "same\n"
    # Local host refuses the overlapping multi-host job without failing it; remote runs it.
    assert state_of(queue, overlap)[0] == "queued"
    tick_until(HostWorker(queue, remote), overlap, "done")
    assert (queue.root / "results" / overlap.id / "out").read_text(encoding="utf-8") == "same\n"


def test_missing_local_source_fails_immediately_and_lets_next_job_start(queue, tmp_path):
    host = remote_host(tmp_path)
    missing = add_job(
        queue,
        "true",
        name="missing",
        priority="urgent",
        max_attempts=3,
        stage=[StageDeclaration(source="does/not/exist", target="staged/x").to_dict()],
    )
    following = add_job(queue, "true", name="following")
    worker = HostWorker(queue, host)
    tick_until(worker, following, "done")
    state, failed = state_of(queue, missing)
    assert state == "failed" and failed.failures == 0 and "no staged input" in failed.reason


def test_unreachable_host_during_staging_requeues_job_for_another_host(
    queue, tmp_path, fractal_data
):
    payload = fractal_data / "payload.txt"
    payload.write_text("hello\n", encoding="utf-8")
    away = replace(remote_host(tmp_path, "away"), ssh=UNREACHABLE_SSH)
    healthy = remote_host(tmp_path, "healthy")
    job = add_job(
        queue,
        'cat "$REASON8_DATA_DIR/in/payload.txt" > "$REASON8_JOB_DIR/out"',
        stage=[StageDeclaration(source="payload.txt", target="in/payload.txt").to_dict()],
        results=["out"],
    )
    HostWorker(queue, away).start_jobs({"code_present": [], "cpus": 2, "memory_available_gb": 2})
    state, requeued = state_of(queue, job)
    assert state == "queued" and requeued.failures == 0 and requeued.host is None

    tick_until(HostWorker(queue, healthy), job, "done")
    assert (queue.root / "results" / job.id / "out").read_text(encoding="utf-8") == "hello\n"


def test_pausing_and_shutdown_during_staging_stop_transfer_and_requeue_job(
    queue, tmp_path, fractal_data
):
    payload = fractal_data / "payload.txt"
    payload.write_text("hello\n", encoding="utf-8")
    started = tmp_path / "rsync-started"
    slow_ssh = (
        "sh",
        "-c",
        (
            f'shift; case "$*" in *rsync*) touch {started}; exec sleep 30 ;;'
            ' *) exec sh -c "$*" ;; esac'
        ),
        "ssh",
    )
    host = remote_host(tmp_path, "orb", ssh=slow_ssh)
    job = add_job(
        queue,
        "true",
        stage=[StageDeclaration(source="payload.txt", target="in/payload.txt").to_dict()],
    )
    worker = HostWorker(queue, host)

    def pause_once_rsync_starts() -> None:
        wait_until(started.exists, timeout=10.0)
        queue.set_paused([host.name], True)

    pauser = threading.Thread(target=pause_once_rsync_starts, daemon=True)
    pauser.start()
    worker.start_jobs({"code_present": [], "cpus": 2, "memory_available_gb": 2})
    pauser.join(timeout=5.0)
    state, requeued = state_of(queue, job)
    assert state == "queued" and requeued.failures == 0 and requeued.reason == "host paused"

    # Stopping the dispatcher also interrupts staging cleanly without counting a failure.
    started.unlink()
    queue.set_paused([host.name], False)
    stopping = threading.Event()
    stopping_worker = HostWorker(queue, host, stopping=stopping)

    def stop_once_rsync_starts() -> None:
        wait_until(started.exists, timeout=10.0)
        stopping.set()

    stopper = threading.Thread(target=stop_once_rsync_starts, daemon=True)
    stopper.start()
    stopping_worker.start_jobs({"code_present": [], "cpus": 2, "memory_available_gb": 2})
    stopper.join(timeout=5.0)
    state, requeued = state_of(queue, job)
    assert state == "queued" and requeued.failures == 0 and requeued.reason == "dispatcher stopping"


def test_cancel_during_staging_aborts_transfer_and_never_runs_command(
    queue, tmp_path, fractal_data
):
    payload = fractal_data / "payload.txt"
    payload.write_text("hello\n", encoding="utf-8")
    started = tmp_path / "rsync-started"
    ran = tmp_path / "command-ran"
    slow_ssh = (
        "sh",
        "-c",
        (
            f'shift; case "$*" in *rsync*) touch {started}; exec sleep 30 ;;'
            ' *) exec sh -c "$*" ;; esac'
        ),
        "ssh",
    )
    host = remote_host(tmp_path, "orb", ssh=slow_ssh)
    (queue.root / "hosts.toml").write_text(
        f'[hosts.orb]\naddress = "orb"\nwork_directory = "{host.work_directory}"\n'
        f'memory_floor_gb = 0\ndata_directory = "{tmp_path / "orb-data"}"\n'
    )
    job = add_job(
        queue,
        f"touch {ran}",
        hosts=["orb"],
        stage=[StageDeclaration(source="payload.txt", target="in/payload.txt").to_dict()],
    )
    worker = HostWorker(queue, host)

    def cancel_once_staging() -> None:
        wait_until(started.exists, timeout=10.0)

        class Args:
            root = queue.root
            jobs = [job.id]

        cancel.run(Args())

    canceller = threading.Thread(target=cancel_once_staging, daemon=True)
    canceller.start()
    worker.tick()
    canceller.join(timeout=10.0)
    state, cancelled = state_of(queue, job)
    assert state == "failed" and cancelled.cancelled
    assert not ran.exists()


def test_mutable_overlapping_targets_serialize_while_identical_verified_targets_share(
    queue, tmp_path, fractal_data
):
    first_src = fractal_data / "first.txt"
    second_src = fractal_data / "second.txt"
    first_src.write_text("one\n", encoding="utf-8")
    second_src.write_text("two\n", encoding="utf-8")
    gate = tmp_path / "release"
    host = remote_host(tmp_path, "orb")

    job1 = add_job(
        queue,
        (
            f"until [ -e {gate} ]; do sleep 0.05; done; "
            'cat "$REASON8_DATA_DIR/shared.txt" > "$REASON8_JOB_DIR/out"'
        ),
        name="first",
        stage=[StageDeclaration(source="first.txt", target="shared.txt").to_dict()],
        results=["out"],
    )
    job2 = add_job(
        queue,
        'cat "$REASON8_DATA_DIR/shared.txt" > "$REASON8_JOB_DIR/out"',
        name="second",
        stage=[StageDeclaration(source="second.txt", target="shared.txt").to_dict()],
        results=["out"],
    )
    worker = HostWorker(queue, host)
    worker.tick()
    assert state_of(queue, job1)[0] == "running"
    assert state_of(queue, job2)[0] == "queued", "must wait while job1 reads shared.txt"
    gate.touch()
    tick_until(worker, job2, "done")
    assert (queue.root / "results" / job1.id / "out").read_text(encoding="utf-8") == "one\n"
    assert (queue.root / "results" / job2.id / "out").read_text(encoding="utf-8") == "two\n"

    # Identical verified immutable targets can run concurrently on the same host.
    pack = fractal_data / "verified-pack"
    pack.mkdir()
    (pack / "data.bin").write_text("immutable\n", encoding="utf-8")
    digest, _ = manifest_digest(pack)
    decl = [StageDeclaration(source="verified-pack", target="v/pack", digest=digest).to_dict()]
    v_gate = tmp_path / "v-release"
    v1 = add_job(queue, f"until [ -e {v_gate} ]; do sleep 0.05; done", name="v1", stage=decl)
    v2 = add_job(queue, f"until [ -e {v_gate} ]; do sleep 0.05; done", name="v2", stage=decl)
    worker.tick()
    assert state_of(queue, v1)[0] == "running"
    assert state_of(queue, v2)[0] == "running"
    v_gate.touch()
    tick_until(worker, v2, "done")
    tick_until(worker, v1, "done")


def test_verified_staging_publishes_atomically_removes_stale_files_and_rejects_mutated_source(
    queue, tmp_path, fractal_data
):
    pack = fractal_data / "engine"
    pack.mkdir()
    (pack / "a.txt").write_text("alpha\n", encoding="utf-8")
    digest, _ = manifest_digest(pack)
    host = remote_host(tmp_path, "orb")
    target_dir = tmp_path / "orb-data" / "staged" / "engine"
    target_dir.mkdir(parents=True)
    (target_dir / "stale.txt").write_text("old\n", encoding="utf-8")

    decl = [StageDeclaration(source="engine", target="staged/engine", digest=digest).to_dict()]
    job = add_job(
        queue,
        'ls "$REASON8_DATA_DIR/staged/engine" > "$REASON8_JOB_DIR/out"',
        name="verified",
        stage=decl,
        results=["out"],
    )
    worker = HostWorker(queue, host)
    tick_until(worker, job, "done")
    assert (queue.root / "results" / job.id / "out").read_text(encoding="utf-8") == "a.txt\n"
    assert not (target_dir / "stale.txt").exists()

    # A mutable write into the verified directory invalidates its marker so the next verified job
    # restores the verified contents instead of blindly skipping.
    overwrite = fractal_data / "overwrite.txt"
    overwrite.write_text("corrupted\n", encoding="utf-8")
    mutable = add_job(
        queue,
        "true",
        name="mutable",
        stage=[StageDeclaration(source="overwrite.txt", target="staged/engine/a.txt").to_dict()],
    )
    tick_until(worker, mutable, "done")
    assert (target_dir / "a.txt").read_text(encoding="utf-8") == "corrupted\n"
    restored = add_job(
        queue,
        'cat "$REASON8_DATA_DIR/staged/engine/a.txt" > "$REASON8_JOB_DIR/out"',
        name="restored",
        stage=decl,
        results=["out"],
    )
    tick_until(worker, restored, "done")
    assert (queue.root / "results" / restored.id / "out").read_text(encoding="utf-8") == "alpha\n"

    # A verified child write inside a verified directory also invalidates the parent marker.
    child_digest, _ = manifest_digest(overwrite)
    verified_child = add_job(
        queue,
        "true",
        name="verified-child",
        stage=[
            StageDeclaration(
                source="overwrite.txt", target="staged/engine/a.txt", digest=child_digest
            ).to_dict()
        ],
    )
    tick_until(worker, verified_child, "done")
    assert (target_dir / "a.txt").read_text(encoding="utf-8") == "corrupted\n"
    restored2 = add_job(
        queue,
        'cat "$REASON8_DATA_DIR/staged/engine/a.txt" > "$REASON8_JOB_DIR/out"',
        name="restored-after-verified-child",
        stage=decl,
        results=["out"],
    )
    tick_until(worker, restored2, "done")
    assert (queue.root / "results" / restored2.id / "out").read_text(encoding="utf-8") == "alpha\n"

    # Rebuilding the source fails a new job carrying the old digest without touching target_dir.
    (pack / "a.txt").write_text("mutated\n", encoding="utf-8")
    mutated = add_job(queue, "true", name="mutated", stage=decl)
    tick_until(worker, mutated, "failed")
    assert "changed since submission" in state_of(queue, mutated)[1].reason
    assert (target_dir / "a.txt").read_text(encoding="utf-8") == "alpha\n"


def test_file_source_overlapping_directory_target_is_refused_without_deleting_siblings(
    queue, tmp_path, fractal_data
):
    folder = fractal_data / "folder"
    folder.mkdir()
    (folder / "item").write_text("keep\n", encoding="utf-8")
    (folder / "sibling").write_text("sibling\n", encoding="utf-8")
    digest, _ = manifest_digest(folder / "item")
    host = local_host(tmp_path, "fractal", environment={"REASON8_DATA_DIR": str(fractal_data)})
    job = add_job(
        queue,
        "true",
        hosts=["fractal"],
        stage=[StageDeclaration(source="folder/item", target="folder", digest=digest).to_dict()],
    )
    probe = {"cpus": 2, "memory_available_gb": 2, "engines_outside": 0}
    assert placement.refusal(job, host, probe, []) is not None
    with pytest.raises(stage.HelperError, match="is a directory"):
        stage.stage_job(host, job)
    assert (folder / "sibling").read_text(encoding="utf-8") == "sibling\n"
    with pytest.raises(SystemExit, match="overlap"):
        rebalance.check_destination(job, host)


def test_symlink_escape_outside_data_directory_is_rejected_on_local_and_remote_hosts(
    queue, tmp_path, fractal_data
):
    outside = tmp_path / "outside"
    outside.mkdir()
    payload = fractal_data / "payload.txt"
    payload.write_text("secret\n", encoding="utf-8")

    for is_remote in (False, True):
        host = (
            remote_host(tmp_path, "rem-esc")
            if is_remote
            else local_host(
                tmp_path,
                "loc-esc",
                environment={"REASON8_DATA_DIR": str(tmp_path / "loc-data")},
            )
        )
        data_root = Path(host.data_path)
        data_root.mkdir(exist_ok=True)
        (data_root / "alias").symlink_to(outside)
        job = add_job(
            queue,
            "true",
            name=f"escape-{is_remote}",
            max_attempts=1,
            stage=[StageDeclaration(source="payload.txt", target="alias/outside.txt").to_dict()],
        )
        tick_until(HostWorker(queue, host), job, "failed")
        assert "symlink" in state_of(queue, job)[1].reason
        assert not (outside / "outside.txt").exists()


def test_host_data_root_rejects_relative_and_empty_contradictions():
    with pytest.raises(ValueError, match="absolute"):
        Host(name="rel", data_directory="relative/data")
    with pytest.raises(ValueError, match="absolute"):
        Host(name="rel-env", environment={"REASON8_DATA_DIR": "relative/data"})
    with pytest.raises(ValueError, match="absolute"):
        Host(name="empty-env", data_directory="/abs", environment={"REASON8_DATA_DIR": ""})


def test_data_directory_propagates_reason8_data_dir_and_rejects_mismatch(
    queue, tmp_path, fractal_data
):
    with pytest.raises(ValueError, match="differ"):
        Host(
            name="bad",
            data_directory="/one",
            environment={"REASON8_DATA_DIR": "/two"},
        )
    payload = fractal_data / "payload.txt"
    payload.write_text("from-data-dir\n", encoding="utf-8")
    worker_data = tmp_path / "only-data-dir"
    worker_data.mkdir()
    host = local_host(tmp_path, "here", data_directory=str(worker_data))
    job = add_job(
        queue,
        'cat "$REASON8_DATA_DIR/in/payload.txt" > "$REASON8_JOB_DIR/out"',
        stage=[StageDeclaration(source="payload.txt", target="in/payload.txt").to_dict()],
        results=["out"],
    )
    tick_until(HostWorker(queue, host), job, "done")
    assert (queue.root / "results" / job.id / "out").read_text(
        encoding="utf-8"
    ) == "from-data-dir\n"


def test_disk_floor_blocks_staging_without_starving_smaller_jobs_and_rechecks_after_transfer(
    queue, tmp_path, fractal_data, monkeypatch
):
    payload = fractal_data / "big.bin"
    payload.write_bytes(b"x" * (2 * 1024 * 1024))
    host = remote_host(tmp_path, "orb", disk_floor_gb={"/": 10.0})
    oversized = add_job(
        queue,
        "true",
        name="oversized",
        stage=[StageDeclaration(source="big.bin", target="in/big.bin").to_dict()],
    )
    small = add_job(queue, "true", name="small")
    worker = HostWorker(queue, host)
    low_probe = {
        "code_present": [],
        "cpus": 2,
        "memory_available_gb": 2.0,
        "engines_outside": 0,
        "disk": {"/": {"free_gb": 10.0}},
    }
    worker.start_jobs(low_probe)
    # Oversized staged job stays queued at attempt 0 while the smaller job runs.
    assert state_of(queue, oversized)[0] == "queued" and state_of(queue, oversized)[1].attempt == 0
    assert state_of(queue, small)[0] == "running"
    tick_until(worker, small, "done")

    # Multiple declarations in one job count cumulatively against the disk floor.
    second_bin = fractal_data / "big2.bin"
    second_bin.write_bytes(b"y" * (2 * 1024 * 1024))
    cumulative = Job(
        id="cum",
        name="cum",
        command="true",
        stage=[
            StageDeclaration(source="big.bin", target="in/c1.bin").to_dict(),
            StageDeclaration(source="big2.bin", target="in/c2.bin").to_dict(),
        ],
    )
    tight_probe = {"disk": {"/": {"free_gb": 10.0 + (3 * 1024 * 1024) / 1024**3}}}
    with pytest.raises(stage.StageDiskLow):
        stage.stage_job(host, cumulative, probe=tight_probe)

    # Free space drops between initial probe and post-stage recheck -> urgent job transfers
    # its input, then the fresh probe stops it from launching.
    ran = tmp_path / "ran"
    urgent_job = add_job(
        queue,
        f"touch {ran}",
        name="after-drop",
        priority="urgent",
        stage=[StageDeclaration(source="big.bin", target="in/big2.bin").to_dict()],
    )
    real_call = stage.transport.call_helper

    def fake_probe(target_host, request, timeout=60):
        if request["action"] == "probe":
            return {
                "boot_id": "b",
                "cpus": 2,
                "load": 0.1,
                "engines_outside": 0,
                "attempts": {},
                "code_present": [],
                "time": time.time(),
                "memory_available_gb": 2.0,
                "memory_total_gb": 8.0,
                "disk": {"/": {"free_gb": 9.0}},
            }
        return real_call(target_host, request, timeout=timeout)

    monkeypatch.setattr(stage.transport, "call_helper", fake_probe)
    worker.start_jobs(
        {
            "code_present": [],
            "cpus": 2,
            "memory_available_gb": 2.0,
            "engines_outside": 0,
            "disk": {"/": {"free_gb": 11.0}},
        }
    )
    assert (tmp_path / "orb-data" / "in" / "big2.bin").exists()
    assert state_of(queue, urgent_job)[0] == "queued"
    assert not ran.exists()


def test_cancel_and_pause_during_post_stage_probe_never_launch_or_drop_cancel(
    queue, tmp_path, fractal_data, monkeypatch
):
    payload = fractal_data / "payload.txt"
    payload.write_text("hello\n", encoding="utf-8")
    ran = tmp_path / "ran"
    host = remote_host(tmp_path, "orb")
    job_cancel = add_job(
        queue,
        f"touch {ran}",
        name="cancel-on-probe",
        stage=[StageDeclaration(source="payload.txt", target="in/p1.txt").to_dict()],
    )
    worker = HostWorker(queue, host)
    real_call = stage.transport.call_helper

    def fail_probe_after_cancel(target_host, request, timeout=60):
        if request["action"] == "probe":
            queue.request_cancel(job_cancel.id)
            raise stage.Unreachable("dropped")
        return real_call(target_host, request, timeout=timeout)

    monkeypatch.setattr(stage.transport, "call_helper", fail_probe_after_cancel)
    worker.start_jobs({"code_present": [], "cpus": 2, "memory_available_gb": 2.0})
    state, finished = state_of(queue, job_cancel)
    assert state == "failed" and finished.cancelled and not ran.exists()

    job_pause = add_job(
        queue,
        f"touch {ran}",
        name="pause-on-probe",
        stage=[StageDeclaration(source="payload.txt", target="in/p2.txt").to_dict()],
    )

    def pause_during_probe(target_host, request, timeout=60):
        if request["action"] == "probe":
            result = real_call(target_host, request, timeout=timeout)
            queue.set_paused([target_host.name], True)
            return result
        return real_call(target_host, request, timeout=timeout)

    monkeypatch.setattr(stage.transport, "call_helper", pause_during_probe)
    worker.start_jobs({"code_present": [], "cpus": 2, "memory_available_gb": 2.0})
    assert state_of(queue, job_pause)[0] == "queued" and not ran.exists()


def test_oversized_or_missing_staged_job_does_not_preempt_filler(queue, tmp_path, fractal_data):
    payload = fractal_data / "big.bin"
    payload.write_bytes(b"x" * (2 * 1024 * 1024))
    host = remote_host(tmp_path, "orb", max_engines=1, disk_floor_gb={"/": 10.0})
    filler = add_job(queue, "sleep 60", name="filler", priority="filler", engines=1)
    urgent = add_job(
        queue,
        "true",
        name="urgent-big",
        priority="urgent",
        engines=1,
        submitted=time.time() - 120,
        stage=[StageDeclaration(source="big.bin", target="in/big.bin").to_dict()],
    )
    missing = add_job(
        queue,
        "true",
        name="urgent-missing",
        priority="urgent",
        engines=1,
        submitted=time.time() - 120,
        stage=[StageDeclaration(source="no/such/file", target="in/missing").to_dict()],
    )
    worker = HostWorker(queue, host)
    probe = {
        "code_present": [],
        "stage_present": [],
        "cpus": 2,
        "memory_available_gb": 2.0,
        "engines_outside": 0,
        "disk": {"/": {"free_gb": 10.0}},
    }
    worker.start_jobs(probe)
    assert state_of(queue, filler)[0] == "running"
    assert state_of(queue, urgent)[0] == "queued"
    assert state_of(queue, missing)[0] == "failed"
    worker.start_jobs(probe)
    assert state_of(queue, filler)[0] == "running" and state_of(queue, urgent)[0] == "queued"
    queue.set_paused([host.name], True)
    worker.tick(force_probe=True)


def test_present_verified_input_skips_remote_disk_budget(queue, tmp_path, fractal_data):
    payload = fractal_data / "big.bin"
    payload.write_bytes(b"x" * (2 * 1024 * 1024))
    host = remote_host(tmp_path, "orb", disk_floor_gb={"/": 10.0})
    digest, _ = manifest_digest(payload)
    verified = add_job(
        queue,
        "true",
        name="verified-present",
        priority="urgent",
        stage=[StageDeclaration(source="big.bin", target="v/big.bin", digest=digest).to_dict()],
    )
    assert stage.stage_job(host, verified) is True
    worker = HostWorker(queue, host)
    worker.start_jobs(
        {
            "code_present": [],
            "stage_present": [["v/big.bin", digest]],
            "cpus": 2,
            "memory_available_gb": 2.0,
            "engines_outside": 0,
            "disk": {"/": {"free_gb": 10.0}},
        }
    )
    assert state_of(queue, verified)[0] == "running"
    tick_until(worker, verified, "done")


def test_cancel_is_honored_when_staging_raises_helper_error(
    queue, tmp_path, fractal_data, monkeypatch
):
    payload = fractal_data / "payload.txt"
    payload.write_text("hello\n", encoding="utf-8")
    host = remote_host(tmp_path, "orb")
    job = add_job(
        queue,
        "true",
        hosts=["orb"],
        max_attempts=3,
        stage=[StageDeclaration(source="payload.txt", target="in/p.txt").to_dict()],
    )
    worker = HostWorker(queue, host)

    def fail_after_cancel(*args, **kwargs):
        queue.request_cancel(job.id)
        raise stage.HelperError("prepare failed")

    monkeypatch.setattr(stage, "stage_job", fail_after_cancel)
    worker.start_jobs({"code_present": [], "cpus": 2, "memory_available_gb": 2.0})
    state, finished = state_of(queue, job)
    assert state == "failed" and finished.cancelled


def test_cancel_cli_reports_finished_cancel_and_catches_requeued_job(
    queue, tmp_path, monkeypatch, capsys
):
    host = remote_host(tmp_path, "orb")
    (queue.root / "hosts.toml").write_text(
        f'[hosts.orb]\naddress = "orb"\nwork_directory = "{host.work_directory}"\n'
        f'memory_floor_gb = 0\ndata_directory = "{tmp_path / "orb-data"}"\n'
    )
    already_cancelled = add_job(queue, "true", name="done-cancel", hosts=["orb"])
    already_cancelled.host = "orb"
    already_cancelled.cancel_requested = True
    queue.move(already_cancelled, "queued", "failed", "cancelled")
    monkeypatch.setattr(cancel, "matching", lambda *a, **k: [("running", already_cancelled)])

    class Args:
        root = queue.root
        jobs = [already_cancelled.id]

    cancel.run(Args())
    assert f"{already_cancelled.id}: cancelled" in capsys.readouterr().out

    # A running job requeued while cancel waited for the host lock is still cancelled in queued/.
    requeued = add_job(queue, "true", name="requeued-cancel", hosts=["orb"])
    stale_running = replace(requeued, host="orb")
    monkeypatch.setattr(cancel, "matching", lambda *a, **k: [("running", stale_running)])
    Args.jobs = [requeued.id]
    cancel.run(Args())
    assert f"{requeued.id}: cancelled" in capsys.readouterr().out
    state, final = state_of(queue, requeued)
    assert state == "failed" and final.cancelled


def test_check_disks_refreshes_existing_keep_awake_marker_without_creating_missing_one(tmp_path):
    from reason8.jobs import remote

    keep_awake = tmp_path / "keep-awake"
    keep_awake.mkdir()
    marker = keep_awake / "marker"
    remote.check_disks({"disk_paths": [], "keep_awake_directory": str(keep_awake)})
    assert not marker.exists()

    marker.write_text("", encoding="utf-8")
    old_time = time.time() - 300
    os.utime(marker, (old_time, old_time))
    remote.check_disks({"disk_paths": [], "keep_awake_directory": str(keep_awake)})
    assert marker.stat().st_mtime > old_time + 100


def test_local_staging_filesystem_errors_consume_failure_budget_and_advance(
    queue, tmp_path, fractal_data
):
    payload = fractal_data / "payload.txt"
    payload.write_text("hello\n", encoding="utf-8")
    target_root = tmp_path / "loc-data"
    target_root.mkdir()
    # A regular file where a parent directory is needed forces a local OSError.
    (target_root / "blocked").write_text("file\n", encoding="utf-8")
    host = local_host(tmp_path, "here", data_directory=str(target_root))
    broken = add_job(
        queue,
        "true",
        name="broken",
        priority="urgent",
        max_attempts=1,
        stage=[StageDeclaration(source="payload.txt", target="blocked/file.txt").to_dict()],
    )
    following = add_job(queue, "true", name="following")
    worker = HostWorker(queue, host)
    tick_until(worker, following, "done")
    state, failed = state_of(queue, broken)
    assert state == "failed" and failed.failures == 1 and "staging failed" in failed.reason


def test_file_symlinks_materialize_and_broken_symlinks_fail_before_transfer(
    queue, tmp_path, fractal_data
):
    real = fractal_data / "real.txt"
    real.write_text("linked-body\n", encoding="utf-8")
    link = fractal_data / "link.txt"
    link.symlink_to("real.txt")
    broken = fractal_data / "broken.txt"
    broken.symlink_to("missing.txt")

    host = remote_host(tmp_path, "orb")
    worker = HostWorker(queue, host)
    good = add_job(
        queue,
        'cat "$REASON8_DATA_DIR/staged/link.txt" > "$REASON8_JOB_DIR/out"',
        name="good-link",
        stage=[StageDeclaration(source="link.txt", target="staged/link.txt").to_dict()],
        results=["out"],
    )
    bad = add_job(
        queue,
        "true",
        name="bad-link",
        stage=[StageDeclaration(source="broken.txt", target="staged/broken.txt").to_dict()],
    )
    tick_until(worker, good, "done")
    tick_until(worker, bad, "failed")
    assert (queue.root / "results" / good.id / "out").read_text(encoding="utf-8") == "linked-body\n"
    staged_file = tmp_path / "orb-data" / "staged" / "link.txt"
    assert not staged_file.is_symlink()
    assert "no staged input" in state_of(queue, bad)[1].reason


def test_stop_stage_terminates_orphaned_staging_process(queue):
    process = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        with stage._stage_record(queue, "orb", None) as record:
            record(process.pid)
            assert pid_alive(process.pid)
            assert stage.stop_stage(queue, "orb") is True
            process.wait(timeout=5)
            assert not pid_alive(process.pid)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_staging_timeout_raises_helper_error(tmp_path, fractal_data):
    payload = fractal_data / "payload.txt"
    payload.write_text("hello\n", encoding="utf-8")
    slow_ssh = (
        "sh",
        "-c",
        'shift; case "$*" in *rsync*) exec sleep 30 ;; *) exec sh -c "$*" ;; esac',
        "ssh",
    )
    host = remote_host(tmp_path, "orb", ssh=slow_ssh)
    with pytest.raises(stage.HelperError, match="took over 0.2 s"):
        stage.stage_one(
            host,
            StageDeclaration(source="payload.txt", target="in/payload.txt"),
            timeout=0.2,
        )


def test_add_cli_expands_batch_stage_paths_and_rejects_bad_targets_and_overlaps(queue):
    (queue.root / "hosts.toml").write_text(
        '[hosts.with_data]\nenvironment = { REASON8_DATA_DIR = "~/data" }\n[hosts.no_data]\n'
    )
    base = ["jobs", "add", "--root", str(queue.root), "--no-samples", "--name", "check"]
    assert (
        cli.main(
            [
                *base,
                "--host",
                "with_data",
                "--stage",
                "raw/{item}",
                "staged/{index}/{item}",
                "--each",
                "a",
                "b",
                "--",
                "run {item}",
            ]
        )
        == 0
    )
    queued = queue.jobs("queued")
    assert [job.stage for job in queued] == [
        [{"source": "raw/a", "target": "staged/0/a"}],
        [{"source": "raw/b", "target": "staged/1/b"}],
    ]

    for bad_target in (
        "/abs/path",
        "~/home/path",
        "../escape",
        "trailing/",
        "a//b",
        "./a",
        ".reason8-stage/x",
    ):
        with pytest.raises(SystemExit):
            cli.main([*base, "--host", "with_data", "--stage", "raw/a", bad_target, "--", "true"])

    with pytest.raises(SystemExit, match="cannot resolve staged source"):
        cli.main(
            [
                *base,
                "--host",
                "with_data",
                "--stage",
                "~no_such_user_reason8_test/file",
                "staged/a",
                "--",
                "true",
            ]
        )

    with pytest.raises(SystemExit, match="overlapping stage targets"):
        cli.main(
            [
                *base,
                "--host",
                "with_data",
                "--stage",
                "raw/a",
                "staged/dir",
                "--stage",
                "raw/b",
                "staged/dir/sub",
                "--",
                "true",
            ]
        )

    with pytest.raises(SystemExit, match="data_directory or REASON8_DATA_DIR"):
        cli.main([*base, "--host", "no_data", "--stage", "raw/a", "staged/a", "--", "true"])


def test_placement_and_rebalance_require_host_data_folder_for_staged_jobs(tmp_path):
    host = local_host(tmp_path, "nodata")
    job = Job(
        id="staged-1",
        name="staged",
        command="true",
        stage=[StageDeclaration(source="a", target="b").to_dict()],
        submitted=time.time(),
    )
    probe = {"cpus": 4, "memory_available_gb": 10.0, "engines_outside": 0, "attempts": {}}
    assert placement.refusal(job, host, probe, []) == "no data folder for staged inputs"
    assert not placement.could_ever_run(job, host)
    with pytest.raises(SystemExit, match="no data folder"):
        rebalance.check_destination(job, host)
