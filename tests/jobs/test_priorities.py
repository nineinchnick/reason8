"""Priorities: the order jobs start in, and running filler jobs making room for others."""

import json
import time

from reason8 import cli
from reason8.jobs import placement, reprioritize, status
from reason8.jobs.dispatcher import PREEMPT_AFTER_SECONDS, HostWorker
from reason8.jobs.queue import Job, JobQueue
from tests.jobs.test_dispatcher import add_job, local_host, state_of

# a queued job as `jobs add` wrote it before jobs had a priority
RECORD_WITHOUT_PRIORITY = {
    "id": "20261213-224430.965-00004-resim-ryzen-0004.txt",
    "name": "resim-ryzen-0004.txt",
    "command": "bash ~/resim-bulk/resim-job.sh ryzen-0004.txt",
    "threads": 1,
    "memory_gb": 6.5,
    "gpu": False,
    "engines": 1,
    "hosts": ["ryzen"],
    "commit": "106e5678a39681205dae09eec27be08de52a6513",
    "results": ["out"],
    "max_attempts": 2,
    "batch": "resim-{item}",
    "submitted": 1797201870.966,
    "attempt": 0,
    "failures": 0,
    "host": None,
    "directory": None,
    "launched": None,
    "pid": None,
    "exit_code": None,
    "cancel_requested": False,
    "finished": None,
    "reason": None,
    "history": [],
}


def waited(**settings) -> dict:
    return {"submitted": time.time() - PREEMPT_AFTER_SECONDS - 1, **settings}


def started_names(queue: JobQueue) -> list[str]:
    lines = (queue.root / "events.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    names = {
        job.id: job.name for state in ("running", "queued", "done") for job in queue.jobs(state)
    }
    return [names[event["job"]] for event in events if event["event"] == "started"]


def stop_all(queue: JobQueue, worker: HostWorker) -> None:
    queue.set_paused([worker.host.name], True)
    worker.tick(force_probe=True)


def test_a_job_written_before_priorities_loads_as_normal(queue):
    record = json.dumps(RECORD_WITHOUT_PRIORITY)
    (queue.root / "queued" / f"{RECORD_WITHOUT_PRIORITY['id']}.json").write_text(record)
    [job] = queue.jobs("queued")
    assert job.priority == "normal" and job.rank == 1


def test_the_highest_priority_starts_first_and_the_oldest_within_it(queue, tmp_path):
    host = local_host(tmp_path, threads=1)
    for name, priority in [("filler", "filler"), ("normal-1", "normal"), ("normal-2", "normal")]:
        add_job(queue, "sleep 0.2", name=name, priority=priority)
    add_job(queue, "sleep 0.2", name="urgent", priority="urgent")
    worker = HostWorker(queue, host)
    deadline = time.monotonic() + 30
    while len(queue.jobs("done")) < 4:
        assert time.monotonic() < deadline
        worker.tick()
        time.sleep(0.1)
    assert started_names(queue) == ["urgent", "normal-1", "normal-2", "filler"]


def test_a_filler_job_is_stopped_and_queued_again_to_make_room(queue, tmp_path):
    host = local_host(tmp_path, threads=2)
    worker = HostWorker(queue, host)
    old_filler = add_job(queue, "sleep 600", name="old-filler", priority="filler")
    worker.tick()
    new_filler = add_job(queue, "sleep 600", name="new-filler", priority="filler")
    worker.tick()
    assert state_of(queue, new_filler)[0] == "running"
    normal = add_job(queue, "sleep 600", name="normal", **waited())

    worker.tick()
    assert state_of(queue, normal)[0] == "running"
    assert state_of(queue, old_filler)[0] == "running", "no more is stopped than needed"
    state, stopped = state_of(queue, new_filler)
    assert state == "queued" and stopped.failures == 0, "the newest goes, losing the least work"
    assert "make room for normal" in stopped.reason
    stop_all(queue, worker)


def test_only_filler_jobs_make_room_and_only_when_that_is_enough(queue, tmp_path):
    host = local_host(tmp_path, threads=2)
    worker = HostWorker(queue, host)
    filler = add_job(queue, "sleep 600", name="filler", priority="filler")
    normal = add_job(queue, "sleep 600", name="normal")
    worker.tick()
    too_big = add_job(queue, "sleep 600", name="too-big", threads=2, **waited(priority="urgent"))
    worker.tick()
    assert state_of(queue, too_big)[0] == "queued"
    assert state_of(queue, filler)[0] == "running", "stopping it alone would not make room"
    assert state_of(queue, normal)[0] == "running"

    fresh = add_job(queue, "sleep 600", name="fresh", priority="urgent", submitted=time.time())
    worker.tick()
    assert state_of(queue, fresh)[0] == "queued", "a host with room gets a pass to take it"
    another_filler = add_job(queue, "sleep 600", name="another-filler", **waited())
    another_filler.priority = "filler"
    assert placement.filler_to_stop(another_filler, host, {}, []) is None
    stop_all(queue, worker)


def test_reprioritize_changes_queued_and_running_jobs_by_pattern(queue, tmp_path):
    worker = HostWorker(queue, local_host(tmp_path, threads=1))
    running = add_job(queue, "sleep 600", name="resim-0")
    elsewhere = {"hosts": ["elsewhere"]}
    waiting = [add_job(queue, "true", name=f"resim-{index}", **elsewhere) for index in (1, 2)]
    other = add_job(queue, "true", name="eval-0", **elsewhere)
    worker.tick()
    assert state_of(queue, running)[0] == "running"
    arguments = cli.make_parser().parse_args(
        ["jobs", "reprioritize", "--root", str(queue.root), "filler", "resim-*"]
    )
    reprioritize.run(arguments)
    assert [state_of(queue, job)[1].priority for job in [running, *waiting]] == ["filler"] * 3
    assert state_of(queue, other)[1].priority == "normal"
    assert not list((queue.root / "queued").glob("*.changing*"))
    hosts = {worker.host.name: worker.host}
    lines = status.status_lines(queue, hosts, 0, time.time())
    assert any(line.startswith("queued 3 (normal 1, filler 2),") for line in lines)
    assert any("resim-0" in line and "filler" in line for line in lines)
    stop_all(queue, worker)


def test_a_change_to_a_claimed_job_is_dropped(queue):
    job = Job(id="claimed", name="claimed", command="true")
    queue.add([job])
    queue.claim(job.id)
    assert queue.update_queued(job.id, lambda queued: None) is None
    assert queue.find(job.id)[0] == "running"
