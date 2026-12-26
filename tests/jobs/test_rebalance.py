import json
import shlex
from dataclasses import replace

import pytest

from reason8 import cli
from reason8.jobs import rebalance
from reason8.jobs.dispatcher import HostWorker
from tests.jobs.test_collection import write_hosts
from tests.jobs.test_dispatcher import add_job, state_of, tick_until


@pytest.fixture
def hosts(queue):
    settings = queue.root / "hosts.toml"
    settings.write_text(
        "[hosts.away]\nattended = true\n[hosts.busy]\n[hosts.idle]\nthreads = 2\nmax_engines = 1\n"
    )
    return settings


def run(queue, *options):
    arguments = cli.make_parser().parse_args(
        ["jobs", "rebalance", "--root", str(queue.root), *options]
    )
    return rebalance.run(arguments)


def test_only_matching_jobs_restricted_to_paused_hosts_move(queue, hosts):
    queue.set_paused(["busy"], True)
    pinned = add_job(queue, "true", name="first", batch="set", hosts=["away", "busy"])
    other = add_job(queue, "true", name="second", hosts=["away"])
    unrestricted = add_job(queue, "true", name="set-any")
    shared = add_job(queue, "true", name="set-shared", hosts=["idle", "away"])
    running = add_job(queue, "true", name="set-running", hosts=["away"])
    queue.claim(running.id)
    assert run(queue, "--to", "idle", "set*") == 0
    assert state_of(queue, pinned) == ("queued", replace(pinned, hosts=["idle"]))
    for job in [other, unrestricted, shared]:
        assert state_of(queue, job) == ("queued", job)
    assert state_of(queue, running) == ("running", running)
    event = json.loads(queue.events.read_text().splitlines()[-1])
    assert event["event"] == "rebalanced" and event["job"] == pinned.id
    assert event["from_hosts"] == ["away", "busy"] and event["host"] == "idle"
    with pytest.raises(SystemExit, match="no matching queued jobs"):
        run(queue, "--to", "idle", "set*")


def test_a_damaged_record_holds_up_no_other_host(queue, hosts, capsys):
    resumed = {"paused": False, "since": 1.0}
    queue.host_state.write_text(json.dumps({"busy": None, "away": resumed, "idle": resumed}))
    damaged = add_job(queue, "true", name="a", hosts=["busy"])
    healthy = add_job(queue, "true", name="b", hosts=["away"])
    assert run(queue, "--from", "away", "--to", "idle", "*") == 0
    assert state_of(queue, healthy)[1].hosts == ["idle"]
    assert "busy counts as paused: not a pause record of busy" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="busy is paused"):
        run(queue, "--from", "idle", "--to", "busy", "*")
    assert run(queue, "--to", "idle", "*") == 0
    assert state_of(queue, damaged)[1].hosts == ["idle"]


def test_limit_uses_dispatch_order_and_explicit_source_can_be_busy(queue, hosts):
    options = dict(hosts=["busy"], priority="urgent")
    older = add_job(queue, "true", name="a", **options)
    newer = add_job(queue, "true", name="b", **options)
    filler = add_job(queue, "true", name="0", hosts=["busy"], priority="filler")
    run(queue, "--from", "busy", "--to", "idle", "--limit", "1", "*")
    assert state_of(queue, older)[1].hosts == ["idle"]
    for job in [newer, filler]:
        assert state_of(queue, job)[1].hosts == ["busy"]


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (["--from", "unknown", "--to", "idle"], "no such host"),
        (["--to", "away"], "is paused"),
        (["--from", "idle", "--to", "idle"], "different hosts"),
        (["--to", "idle", "--limit", "0"], "positive"),
    ],
)
def test_invalid_move_is_rejected(queue, hosts, options, error):
    with pytest.raises(SystemExit, match=error):
        run(queue, *options, "*")


@pytest.mark.parametrize(
    ("requirements", "error"),
    [({"gpu": True}, "GPU"), ({"threads": 3}, "thread limit"), ({"engines": 2}, "engine limit")],
)
def test_validate_all_jobs_before_moving_any(queue, hosts, requirements, error):
    movable = add_job(queue, "true", name="a", hosts=["away"])
    add_job(queue, "true", name="b", hosts=["away"], **requirements)
    with pytest.raises(SystemExit, match=error):
        run(queue, "--to", "idle", "*")
    assert state_of(queue, movable) == ("queued", movable)


def test_a_claim_during_staging_wins(queue, hosts, monkeypatch):
    job = add_job(queue, "true", hosts=["busy"])

    def claim(*args, **kwargs):
        queue.claim(job.id)
        return {}

    monkeypatch.setattr(rebalance, "prepare_replays", claim)
    assert run(queue, "--from", "busy", "--to", "idle", job.id) == 1
    assert state_of(queue, job) == ("running", job)
    assert not queue.jobs("queued")


@pytest.mark.parametrize(
    "command",
    [
        "echo resim-job.sh",
        "bash other.sh resim-job.sh bar state",
        "bash ~/copy-resim-job.sh part.txt bar state",
        "bash -c 'echo resim-job.sh'",
    ],
)
def test_runner_name_as_data_moves_without_replay_settings(queue, hosts, command):
    job = add_job(queue, command, hosts=["away"])
    assert run(queue, "--to", "idle", job.id) == 0
    assert state_of(queue, job) == ("queued", replace(job, hosts=["idle"]))


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ("part.txt bar", "expected resim-job"),
        ("part.txt bar state", "one collection file list"),
        ("'part.txt bar state", "cannot parse replay command"),
    ],
)
def test_invalid_runner_stops_the_whole_move(queue, hosts, arguments, error):
    other = add_job(queue, "true", name="other", hosts=["away"])
    job = add_job(queue, f"bash 'old runner/resim-job.sh' {arguments}", hosts=["away"])
    with pytest.raises(SystemExit, match=f"{job.id}: .*{error}"):
        run(queue, "--to", "idle", "*")
    for original in (other, job):
        assert state_of(queue, original) == ("queued", original)


@pytest.fixture
def batch(queue, tmp_path):
    runner = tmp_path / "new runner"
    runner.mkdir()
    (runner / "bar").mkdir()
    (runner / "resim-job.sh").write_text(
        'set -eu\nread -r replay < "$1"\ntest -d "$2"\nmkdir -p "$3"\ncp "$replay" "$3/result"\n'
    )
    hosts = write_hosts(queue, tmp_path)
    with (queue.root / "hosts.toml").open("a") as settings:
        settings.write("[hosts.away]\nattended = true\n")
    base = tmp_path / "scratch/resim-bulk"
    (base / "lists").mkdir(parents=True)
    (base / "rebalance.toml").write_text(f"""
lists = ["lists"]
[hosts.remote]
script = "{runner}/resim-job.sh"
replays = "{runner}/replays"
bar = "{runner}/bar"
state = "{runner}/state"
""")
    relative = "date=2026-01-02/first game.sdfz"
    replay = tmp_path / "replays" / relative
    replay.parent.mkdir(parents=True)
    replay.write_text("game")
    (base / "lists/part.txt").write_text(f"/old/replays/{relative}\n")
    job = add_job(
        queue,
        "bash 'old runner/resim-job.sh' /old/part.txt ~/bar ~/state",
        hosts=["away"],
        attempt=1,
        history=[{"host": "away", "attempt": 1}],
        directory="/old/job",
        collect=[{"source": "/old/state", "target": "state", "files": "out/list"}],
        collect_on_failure=True,
    )
    return job, runner, hosts


def test_preview_then_stage_replays_and_run_on_destination(queue, batch, capsys):
    job, runner, hosts = batch
    events = queue.events.read_text()
    run(queue, "--to", "remote", "--dry-run", job.id)
    assert job.id in capsys.readouterr().out
    assert state_of(queue, job) == ("queued", job)
    assert queue.events.read_text() == events
    assert not (runner / "replays").exists()
    assert not (runner / "rebalanced-lists").exists()

    assert run(queue, "--to", "remote", job.id) == 0
    expected = replace(
        job,
        hosts=["remote"],
        directory=None,
        command=shlex.join(
            [
                "bash",
                str(runner / "resim-job.sh"),
                str(runner / "rebalanced-lists/part.txt"),
                str(runner / "bar"),
                str(runner / "state"),
            ]
        ),
        collect=[{"source": str(runner / "state"), "target": "state", "files": "out/list"}],
    )
    assert state_of(queue, job) == ("queued", expected)
    tick_until(HostWorker(queue, hosts["remote"]), job, "done")
    assert (runner / "state/result").read_text() == "game"


def test_failed_transfer_leaves_original_job_queued(queue, batch):
    job, runner, _ = batch
    (runner / "rebalanced-lists").touch()
    with pytest.raises(SystemExit, match="rsync to remote:.*rebalanced-lists"):
        run(queue, "--to", "remote", "*")
    assert state_of(queue, job) == ("queued", job)


def test_resuming_during_staging_keeps_the_original_host(queue, hosts, monkeypatch):
    job = add_job(queue, "true", hosts=["away"])

    def resume(*args, **kwargs):
        queue.set_paused(["away"], False)
        return {}

    monkeypatch.setattr(rebalance, "prepare_replays", resume)
    assert run(queue, "--to", "idle", job.id) == 1
    assert state_of(queue, job) == ("queued", job)


def test_missing_input_prevents_a_move_before_any_transfer(queue, batch, tmp_path):
    job, runner, _ = batch
    (tmp_path / "replays/date=2026-01-02/first game.sdfz").unlink()
    with pytest.raises(SystemExit, match="missing replay .*first game.sdfz"):
        run(queue, "--to", "remote", job.id)
    assert not (runner / "replays").exists()
    assert state_of(queue, job) == ("queued", job)
