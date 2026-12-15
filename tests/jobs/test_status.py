"""The summary and the per-attempt view of the same queue."""

import time

from reason8 import cli
from reason8.jobs import status
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import Job


def test_running_work_groups_by_submission_and_keeps_standalone_jobs_separate(queue, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    for index, state in enumerate(("running", "running", "queued", "done", "failed", "failed")):
        queue.write(
            state,
            Job(
                id=f"item-{index}",
                name=f"resim-{index}",
                batch="resim",
                command="true",
                host="orb" if index == 0 else "ryzen",
                priority="filler",
                submitted=100,
                launched=110 if index == 5 else 150 - index,
                finished=170 if state in ("done", "failed") else None,
                history=[{"launched": 120, "ended": 130}] if index == 3 else [],
                pid=1000 + index,
                cancel_requested=index == 5,
            ),
        )
    queue.write(
        "done",
        Job(
            id="old",
            name="resim-0",
            batch="resim",
            command="true",
            submitted=50,
            launched=60,
            finished=90,
        ),
    )
    for index in range(2):
        queue.write(
            "running", Job(id=f"train-{index}", name="train", command="true", pid=20 + index)
        )

    lines = status.status_lines(queue, {}, 0, 180)
    assert "4 active" in lines[0]
    assert "queued 1 (filler 1), done 2, failed 1, cancelled 1" in lines[1]
    work = [line.split() for line in lines if line.startswith(("train ", "resim "))]
    assert [row[0] for row in work] == ["train", "train", "resim"]
    assert work[0][-2:] == ["-", "-"]
    eta = time.strftime("%m-%d %H:%M", time.localtime(270))
    assert work[-1] == f"resim orb,ryzen filler 2 1 1 1 31s 120.0/h {eta}".split()
    assert "Queue head: resim-2 (filler, waiting 1m20s)" in lines
    assert not any("resim-0" in line for line in lines)

    verbose = status.status_lines(queue, {}, 0, 180, verbose=True)
    assert any(line.split() == work[-1] for line in verbose)
    assert any(line.split() == ["resim-0", "orb", "filler", "30s", "0", "1000"] for line in verbose)


def test_batch_estimate_needs_a_finished_job_and_elapsed_time(queue, monkeypatch):
    monkeypatch.setenv("COLUMNS", "120")
    queue.write(
        "running", Job(id="one", name="one", command="true", batch="build", launched=100, pid=1)
    )
    lines = status.status_lines(queue, {}, 0, 200)
    assert any(line.split()[-4:] == ["oldest", "2h", "rate", "ETA"] for line in lines)
    assert any(line.split()[-3:] == ["1m40s", "-", "-"] for line in lines)

    queue.write(
        "done", Job(id="two", name="two", command="true", batch="build", launched=100, finished=100)
    )
    lines = status.status_lines(queue, {}, 0, 100)
    assert any(line.split()[-3:] == ["0s", "-", "-"] for line in lines)


def test_rate_and_local_finish_time_follow_the_last_two_hours(monkeypatch):
    monkeypatch.setenv("COLUMNS", "48")
    now = time.mktime((2026, 12, 31, 23, 30, 0, 0, 0, -1))
    running = Job(id="one", name="one", command="true", batch="build", launched=now, pid=1)
    done = [
        Job(
            id=str(age),
            name="job",
            command="true",
            batch="build",
            launched=now - 12 * 3600,
            finished=now - age,
        )
        for age in (3 * 3600, 2 * 3600, 3600)
    ]
    lines = status.running_lines([running], [], done, [], now)
    assert max(map(len, lines)) <= 48
    output = "\n".join(lines)
    assert "done 3" in output
    assert "rate 0.5/h" in output
    assert "ETA 01-01 01:30" in output

    later = status.running_lines([running], [], done, [], now + 3600)
    assert "rate 0.0/h" in "\n".join(later)
    assert "ETA -" in "\n".join(later)


def test_last_reply_is_distinct_from_an_unsuccessful_probe(queue, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    (queue.root / "hosts.toml").write_text("[hosts.orb]\n")
    queue.write_host_status(
        "orb",
        {
            "checked": 199,
            "reachable": False,
            "last_seen": 80,
            "unreachable_since": 100,
            "error": "connection refused",
            "probe": {"engines_outside": 4},
        },
    )

    hosts = load_hosts(queue.root / "hosts.toml")
    lines = status.status_lines(queue, hosts, 0, 200, verbose=True)
    assert "0/1 hosts replied" in lines[0]
    assert any(line.split()[:3] == ["orb", "resumed", "2m00s"] for line in lines)
    assert "  orb unreachable for 1m40s: connection refused" in lines
    assert not any("engines outside" in line for line in lines)


def test_narrow_terminal_keeps_the_labels_and_verbose_ids(queue, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "48")
    (queue.root / "hosts.toml").write_text("[hosts.orb]\n")
    queue.write(
        "running",
        Job(
            id="job",
            name="build",
            command="true",
            host="orb",
            attempt=2,
            pid=4321,
            launched=50,
            exit_code=0,
        ),
    )
    queue.write(
        "failed",
        Job(
            id="full-failure-id",
            name="resim",
            command="false",
            host="orb",
            reason="exit code 1",
            history=[{"log": "starting\nmissing inputs\n"}],
        ),
    )
    args = cli.make_parser().parse_args(["jobs", "status", "--root", str(queue.root), "-v"])
    assert status.run(args) == 0
    output = capsys.readouterr().out
    assert max(map(len, output.splitlines())) <= 48
    assert "priority normal" in output and "attempt 2" in output and "PID 4321" in output
    assert "build: copying results" in output
    assert "full-failure-id" in output and "missing inputs" in output
