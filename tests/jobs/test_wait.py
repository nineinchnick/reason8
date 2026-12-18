"""Tests for waiting on jobs (`reason8.jobs.wait`): a pause does not end the wait, a final
failure does, and every move is reported."""

import argparse
import itertools

import pytest

from reason8.jobs import wait as waiting
from reason8.jobs.queue import Job


def added(queue, name="rebuild"):
    job = Job(id=f"1-{name}", name=name, command="true")
    queue.add([job])
    return job


class Dispatcher:
    """Moves the job one step at each sleep of the wait, as the dispatcher would."""

    def __init__(self, queue, job, steps):
        self.queue, self.job, self.steps = queue, job, list(steps)

    def __call__(self, _seconds):
        if not self.steps:
            raise AssertionError("the wait went on after the job ended")
        source, target, change = self.steps.pop(0)
        job = self.queue.read(source, self.job.id)
        change(job)
        self.queue.move(job, source, target, "test")


def launched(host):
    def change(job):
        job.host, job.attempt, job.launched = host, job.attempt + 1, None

    return change


def paused(job):
    job.reason = "host paused"


def failed(job):
    job.failures, job.reason = 3, "exit 1, 3 of 3 failures"


def test_a_paused_job_is_waited_for_until_it_is_done(queue):
    job = added(queue)
    lines = []
    dispatcher = Dispatcher(
        queue,
        job,
        [
            ("queued", "running", launched("fractal")),
            ("running", "queued", paused),
            ("queued", "running", launched("ryzen")),
            ("running", "done", lambda job: None),
        ],
    )
    ended = waiting.wait(queue, job.id, say=lines.append, sleep=dispatcher, every_seconds=3600)
    assert ended.done and ended.job.host == "ryzen"
    assert lines == [
        "job rebuild (1-rebuild): queued, waiting for a host",
        "job rebuild (1-rebuild): running on fractal, attempt 1",
        "job rebuild (1-rebuild): queued again after attempt 1 (host paused)",
        "job rebuild (1-rebuild): running on ryzen, attempt 2",
        "job rebuild (1-rebuild): done on ryzen",
    ]


def test_a_failed_job_ends_the_wait_as_not_done(queue):
    job = added(queue)
    dispatcher = Dispatcher(
        queue,
        job,
        [("queued", "running", launched("fractal")), ("running", "failed", failed)],
    )
    ended = waiting.wait(queue, job.id, say=lambda line: None, sleep=dispatcher)
    assert ended.state == "failed" and not ended.done


def test_a_job_that_does_not_move_is_still_reported(queue, monkeypatch):
    job = added(queue)
    clock = itertools.chain([0.0, 0.0, 30.0, 61.0, 62.0], itertools.repeat(200.0))
    monkeypatch.setattr(waiting.time, "monotonic", lambda: next(clock))
    lines = []
    sleeps = iter([None, None])

    def sleep(_seconds):
        if next(sleeps, "end") == "end":
            job_now = queue.read("queued", job.id)
            queue.move(job_now, "queued", "done", "test")

    waiting.wait(queue, job.id, say=lines.append, sleep=sleep, every_seconds=60)
    assert lines == [
        "job rebuild (1-rebuild): queued, waiting for a host",
        "job rebuild (1-rebuild): queued, waiting for a host",
        "job rebuild (1-rebuild): done on None",
    ]


@pytest.mark.parametrize(
    ("ends", "code"),
    [
        (("done", "done"), 0),
        (("done", "failed"), 1),
        (("failed", "done"), 1),
        (("done", None), 2),
        (("queued", None), 2),  # a job still waiting does not hide the missing one
    ],
)
def test_the_command_exits_with_the_jobs_outcome(queue, ends, code):
    ids = []
    for index, state in enumerate(ends):
        job = added(queue, f"job{index}")
        ids.append(job.id)
        match state:
            case "done" | "failed":
                queue.move(job, "queued", state, "test")
            case "queued":
                pass
            case None:
                queue.path("queued", job.id).unlink()
    args = argparse.Namespace(root=queue.root, jobs=ids, every=60)
    assert waiting.run(args) == code


def test_every_job_is_reported_while_the_first_still_runs(queue):
    first, second = added(queue, "first"), added(queue, "second")
    lines = []
    steps = iter(
        [
            lambda: queue.move(queue.read("queued", second.id), "queued", "done", "test"),
            lambda: queue.move(queue.read("queued", first.id), "queued", "failed", "test"),
        ]
    )
    ended = waiting.wait_all(
        queue, [first.id, second.id], say=lines.append, sleep=lambda _: next(steps)()
    )
    assert [end.state for end in ended] == ["failed", "done"]
    assert lines.index("job second (1-second): done on None") < lines.index(
        "job first (1-first): failed after 0 failures (no reason given)"
    )


def test_a_cancelled_job_ends_the_wait_as_not_done(queue):
    job = added(queue)
    job.reason = "cancelled"
    queue.move(job, "queued", "failed", "cancelled")
    ended = waiting.wait(queue, job.id, say=lambda line: None, sleep=lambda _: None)
    assert ended.state == "failed" and not ended.done


def test_a_job_between_two_folders_is_not_missing(queue, monkeypatch):
    job = added(queue)
    queue.move(queue.read("queued", job.id), "queued", "done", "test")
    found, reads = queue.find, []

    def find(job_id):
        reads.append(job_id)
        return None if len(reads) < waiting.MISSING_READS else found(job_id)

    monkeypatch.setattr(queue, "find", find)
    assert waiting.wait(queue, job.id, say=lambda line: None, sleep=lambda _: None).done
    assert len(reads) == waiting.MISSING_READS


def test_a_job_missing_from_every_read_is_missing(queue):
    reads = []
    with pytest.raises(LookupError, match="no job 1-gone"):
        waiting.wait(queue, "1-gone", say=lambda line: None, sleep=reads.append)
    assert reads == [waiting.MISSING_SECONDS] * (waiting.MISSING_READS - 1)


def test_a_job_named_twice_is_waited_for_once(queue):
    job = added(queue)
    queue.move(job, "queued", "done", "test")
    sleeps = iter(range(10))

    def sleep(_seconds):
        if next(sleeps, None) is None:
            raise AssertionError("the wait went on after the job ended")

    ended = waiting.wait_all(queue, [job.id, job.id], say=lambda line: None, sleep=sleep)
    assert [end.done for end in ended] == [True]
