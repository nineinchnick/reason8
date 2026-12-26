"""Work started outside the queue learns from the guard whether its host is paused."""

import json
import os

import pytest

from reason8 import cli, paths
from reason8.jobs import collect, guard, status
from reason8.jobs.dispatcher import HostWorker
from reason8.jobs.guard import CannotTell, HostPaused, host_paused, require_unpaused
from reason8.jobs.hosts import load_hosts
from reason8.jobs.queue import JobQueue
from tests.jobs.test_dispatcher import add_job, local_host, state_of, tick_until, wait_until

HOSTS = "[hosts.fractal]\n[hosts.ryzen]\nattended = true\n"
RESUMED = {"paused": False, "since": 1.0}


@pytest.fixture(autouse=True)
def no_queue_of_this_machine(monkeypatch):
    monkeypatch.delenv("REASON8_DATA_DIR", raising=False)
    for name in ("ID", "ATTEMPT", "DIR", "TOKEN"):
        monkeypatch.delenv(f"REASON8_JOB_{name}", raising=False)


@pytest.fixture
def root(queue):
    (queue.root / "hosts.toml").write_text(HOSTS)
    return queue.root


@pytest.fixture
def worktree(tmp_path, monkeypatch):
    """A linked worktree as git lays it out, and the code running from it."""
    git_dir = tmp_path / "main/.git/worktrees/tree"
    git_dir.mkdir(parents=True)
    (tmp_path / "main/.git/objects").mkdir()
    (git_dir / "commondir").write_text("../..\n")
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / ".git").write_text(f"gitdir: {git_dir}\n")
    run_from(tree, monkeypatch)
    return tree


def run_from(checkout, monkeypatch) -> None:
    monkeypatch.setattr(paths, "REPO_ROOT", checkout)
    monkeypatch.setattr(guard, "main_checkout", lambda: paths.main_checkout(checkout))


def make_queue(checkout, *, paused: bool) -> JobQueue:
    queue = JobQueue(checkout / "data/jobs")
    (queue.root / "hosts.toml").write_text(HOSTS)
    queue.set_paused(["fractal"], paused)
    return queue


def is_paused(*arguments: str) -> int:
    return cli.main(["jobs", "is-paused", *arguments])


def test_a_pause_holds_until_the_resume(queue, root):
    queue.set_paused(["fractal"], True, "playing", "resim-agent")
    assert host_paused("fractal", root)
    with pytest.raises(HostPaused, match="fractal paused .* as resim-agent: playing"):
        require_unpaused("fractal", root)

    queue.set_paused(["fractal"], False)
    assert not host_paused("fractal", root)
    require_unpaused("fractal", root)


def test_the_pause_of_another_host_does_not_count(queue, root):
    queue.set_paused(["ryzen"], True)
    assert not host_paused("fractal", root)


@pytest.mark.parametrize(
    ("paused", "options", "exit_code"),
    [
        (True, [], 0),
        (False, [], 1),
        (True, ["--assert-running"], 1),
        (False, ["--assert-running"], 0),
    ],
)
def test_the_exit_code_answers_the_question_asked(queue, root, paused, options, exit_code):
    queue.set_paused(["fractal"], paused)
    assert is_paused("fractal", "--root", str(root), *options) == exit_code


def test_a_stopped_script_says_who_paused_the_host_and_why(queue, root, capsys):
    queue.set_paused(["fractal"], True, "playing", "resim-agent")
    is_paused("fractal", "--root", str(root), "--assert-running")
    output = capsys.readouterr()
    assert "as resim-agent: playing" in output.err and not output.out


def test_a_host_without_a_record_follows_attended_as_in_the_queue(root):
    assert host_paused("ryzen", root)
    assert not host_paused("fractal", root)


def test_a_worktree_obeys_the_main_checkouts_queue(tmp_path, worktree):
    queue = make_queue(tmp_path / "main", paused=True)
    JobQueue(worktree / "data/jobs")  # what a `jobs` command run in the worktree leaves
    with pytest.raises(HostPaused):
        require_unpaused("fractal")
    assert is_paused("fractal", "--assert-running") == 1
    queue.set_paused(["fractal"], False)
    require_unpaused("fractal")
    assert is_paused("fractal", "--assert-running") == 0


def test_a_worktree_whose_main_checkout_is_gone_cannot_tell(worktree):
    (worktree / ".git").write_text("gitdir: /gone/.git/worktrees/tree\n")
    with pytest.raises(CannotTell, match="points to a missing folder"):
        require_unpaused("fractal")
    assert is_paused("fractal", "--assert-running") == 2


@pytest.mark.parametrize("commondir", [None, "", "../../../gone\n"], ids=["gone", "empty", "wrong"])
def test_a_worktree_with_damaged_git_files_cannot_tell(tmp_path, worktree, commondir):
    make_queue(tmp_path / "main", paused=True)
    make_queue(worktree, paused=False)  # one it must not fall back to
    file = tmp_path / "main/.git/worktrees/tree/commondir"
    file.unlink()
    if commondir is not None:
        file.write_text(commondir)
    with pytest.raises(CannotTell, match="cannot find the main checkout's job queue"):
        require_unpaused("fractal")
    assert is_paused("fractal", "--assert-running") == 2


@pytest.mark.parametrize("own_worktree", [False, True])
def test_a_worktree_led_to_another_repository_cannot_tell(tmp_path, worktree, own_worktree):
    other = tmp_path / "other"
    (other / ".git/objects").mkdir(parents=True)
    if own_worktree:
        (other / ".git/worktrees/tree").mkdir(parents=True)  # of the same name
    make_queue(other, paused=False)
    make_queue(tmp_path / "main", paused=True)
    (tmp_path / "main/.git/worktrees/tree/commondir").write_text(f"{other}/.git\n")
    with pytest.raises(CannotTell, match="a repository without this worktree"):
        require_unpaused("fractal")
    assert is_paused("fractal", "--assert-running") == 2


def test_a_submodule_is_no_linked_worktree(tmp_path):
    (tmp_path / "git/modules/sub/objects").mkdir(parents=True)
    (tmp_path / ".git").write_text("gitdir: git/modules/sub\n")
    assert paths.main_checkout(tmp_path) is None


def forbid(path) -> None:
    path.chmod(0)


def loop(path) -> None:
    """Fails for every user, root too, with another error than a missing file."""
    path.rename(path.with_name("aside"))
    path.symlink_to(path)


def unmount(path) -> None:
    """What is left of a folder linked to a disk that is not mounted."""
    path.rename(path.with_name("aside"))
    path.symlink_to(path.with_name("not-mounted"))


@pytest.mark.parametrize("block", [forbid, loop, unmount])
@pytest.mark.parametrize("blocked", ["data", "data/jobs", ".git/worktrees/tree"])
def test_what_cannot_be_reached_is_not_taken_for_absent(tmp_path, worktree, block, blocked):
    if block is forbid and os.geteuid() == 0:
        pytest.skip("root may enter every folder")
    main = tmp_path / "main"
    make_queue(main, paused=True)
    make_queue(worktree, paused=False)  # one it must not fall back to
    block(main / blocked)
    try:
        with pytest.raises(CannotTell):
            require_unpaused("fractal")
        assert is_paused("fractal", "--assert-running") == 2
        if blocked != ".git/worktrees/tree":
            assert is_paused("fractal", "--root", str(main / "data/jobs")) == 2
    finally:
        if block is forbid:
            (main / blocked).chmod(0o700)


def test_a_record_that_leads_nowhere_is_not_taken_for_none(queue, root):
    queue.host_state.symlink_to(root / "not-mounted")
    with pytest.raises(CannotTell):
        require_unpaused("fractal", root)


def test_a_record_that_leads_nowhere_pauses_the_host_in_the_dispatcher(queue, tmp_path):
    queue.host_state.symlink_to(tmp_path / "not-mounted")
    worker = HostWorker(queue, local_host(tmp_path, "fractal", attended=False))
    job = add_job(queue, "true")
    assert worker.tick(force_probe=True)
    assert state_of(queue, job) == ("queued", job)
    assert queue.host_pauses([worker.host])["fractal"].damage


def test_a_worktrees_own_queue_is_asked_only_when_it_is_named(tmp_path, worktree, monkeypatch):
    make_queue(tmp_path / "main", paused=False)
    make_queue(worktree, paused=True)
    assert not host_paused("fractal")
    assert host_paused("fractal", worktree / "data/jobs")
    monkeypatch.setenv("REASON8_DATA_DIR", str(worktree / "data"))
    assert host_paused("fractal")


def test_a_named_queue_that_is_not_there_is_an_error(tmp_path, monkeypatch, capsys):
    run_from(tmp_path, monkeypatch)
    make_queue(tmp_path, paused=False)  # one it must not fall back to
    missing = tmp_path / "typo"
    with pytest.raises(CannotTell, match="no job queue at .*typo"):
        require_unpaused("fractal", missing)
    assert is_paused("fractal", "--root", str(missing), "--assert-running") == 2

    monkeypatch.setenv("REASON8_DATA_DIR", str(missing))
    with pytest.raises(CannotTell, match="from REASON8_DATA_DIR="):
        require_unpaused("fractal")
    assert is_paused("fractal", "--assert-running") == 2
    assert not missing.exists()


def test_the_data_directory_that_is_set_wins_over_the_main_checkout(
    tmp_path, worktree, monkeypatch
):
    make_queue(tmp_path / "main", paused=False)
    make_queue(tmp_path / "other", paused=True)
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "other/data"))
    assert host_paused("fractal")


@pytest.mark.parametrize("linked", [False, True])
def test_a_machine_without_a_queue_has_nothing_to_obey(tmp_path, monkeypatch, capsys, linked):
    if linked:
        checkout = tmp_path / "tree"
        (tmp_path / "main/.git/worktrees/tree").mkdir(parents=True)
        (tmp_path / "main/.git/objects").mkdir()
        (tmp_path / "main/.git/worktrees/tree/commondir").write_text("../..\n")
        checkout.mkdir()
        (checkout / ".git").write_text("gitdir: ../main/.git/worktrees/tree\n")
    else:
        checkout = tmp_path
    run_from(checkout, monkeypatch)
    require_unpaused("fractal")
    assert is_paused("fractal", "--assert-running") == 0
    assert "no job queue here" in capsys.readouterr().err
    assert not (checkout / "data").exists()


@pytest.fixture
def job_environment(queue, tmp_path, monkeypatch):
    """The variables the dispatcher gives a job on a host that has no queue, taken from one."""
    worker = HostWorker(
        queue, local_host(tmp_path, environment={"REASON8_DATA_DIR": str(tmp_path / "no-queue")})
    )
    job = add_job(
        queue,
        'env > "$REASON8_JOB_DIR/env.part" && mv "$REASON8_JOB_DIR/env.part" "$REASON8_JOB_DIR/env"'
        ' && until [ -e "$REASON8_JOB_DIR/end" ]; do sleep 0.1; done',
    )
    worker.tick()
    work_directory = tmp_path / "work-here/jobs" / job.id / "work"
    wait_until((work_directory / "env").exists)
    for line in (work_directory / "env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.startswith("REASON8_"):
            monkeypatch.setenv(name, value)
    yield lambda: ((work_directory / "end").touch(), tick_until(worker, job, "done"))
    (work_directory / "end").touch()


def test_a_running_job_on_a_host_without_a_queue_is_left_to_the_queue(job_environment):
    require_unpaused("fractal")
    assert is_paused("fractal", "--assert-running") == 0


@pytest.mark.parametrize("name", ["ID", "ATTEMPT", "DIR", "TOKEN"])
@pytest.mark.parametrize("value", [None, "", "2", "other.1"])
def test_a_part_of_a_jobs_environment_is_no_job(job_environment, monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(f"REASON8_JOB_{name}")
    else:
        monkeypatch.setenv(f"REASON8_JOB_{name}", value)
    with pytest.raises(CannotTell, match="from REASON8_DATA_DIR="):
        require_unpaused("fractal")


def test_another_jobs_folder_does_not_vouch_for_a_job(job_environment, monkeypatch):
    monkeypatch.setenv("REASON8_JOB_ID", "other")
    monkeypatch.setenv("REASON8_JOB_TOKEN", f"other.{os.environ['REASON8_JOB_ATTEMPT']}")
    with pytest.raises(CannotTell, match="from REASON8_DATA_DIR="):
        require_unpaused("fractal")


def test_the_environment_a_finished_job_left_behind_is_no_job(job_environment):
    end_job = job_environment
    end_job()
    with pytest.raises(CannotTell, match="from REASON8_DATA_DIR="):
        require_unpaused("fractal")
    assert is_paused("fractal", "--assert-running") == 2


DAMAGED_RECORDS = [
    None,
    True,
    {},
    {"paused": None, "since": 1.0},
    {"paused": 0, "since": 1.0},
    {"paused": "", "since": 1.0},
    {"paused": "false", "since": 1.0},
    {"paused": False},
    {"paused": False, "since": None},
    {"paused": False, "since": "yesterday"},
    {"paused": False, "since": True},
    {"paused": False, "since": -1.0},
    {"paused": False, "since": float("nan")},
    {"paused": False, "since": 1e300},
]


@pytest.mark.parametrize(
    "text",
    ["", '{"fractal": {"paus', "[]", "null"]
    + [json.dumps({"fractal": record, "ryzen": RESUMED}) for record in DAMAGED_RECORDS],
)
def test_a_damaged_record_authorises_no_work_here_or_in_the_dispatcher(queue, root, tmp_path, text):
    job = add_job(queue, "true")
    queue.host_state.write_text(text)
    assert host_paused("fractal", root)
    assert is_paused("fractal", "--root", str(root), "--assert-running") == 1
    worker = HostWorker(queue, local_host(tmp_path, "fractal"))
    assert worker.tick(force_probe=True) and worker.tick(force_probe=True)
    assert state_of(queue, job) == ("queued", job)
    damaged = [event for event in events(queue) if event["event"] == "pause record damaged"]
    assert len(damaged) == 1, "said once, not on every pass"
    assert damaged[0]["host"] == "fractal" and damaged[0]["error"]


@pytest.mark.parametrize("text", ['{"fractal": {"paused": true}}', '{"fractal": {"paus'])
def test_the_dispatcher_stops_the_jobs_of_a_host_whose_record_is_damaged(queue, tmp_path, text):
    worker = HostWorker(queue, local_host(tmp_path, "fractal"))
    job = add_job(queue, "sleep 600")
    worker.tick()
    assert state_of(queue, job)[0] == "running"
    queue.host_state.write_text(text)
    tick_until(worker, job, "queued")
    assert state_of(queue, job)[1].reason == "host paused"
    queue.set_paused(["fractal"], False) if text.endswith("}}") else queue.host_state.unlink()
    worker.tick()
    assert state_of(queue, job)[0] == "running", "it starts again once the record is repaired"


@pytest.mark.parametrize("block", ["link loop", "folder"])
def test_the_dispatcher_stops_the_jobs_when_the_records_cannot_be_read(queue, tmp_path, block):
    worker = HostWorker(queue, local_host(tmp_path, "fractal"))
    job = add_job(queue, "sleep 600")
    worker.tick()
    assert state_of(queue, job)[0] == "running"
    if block == "folder":
        queue.host_state.mkdir()
    else:
        queue.host_state.symlink_to(queue.host_state)
    tick_until(worker, job, "queued")
    assert state_of(queue, job)[1].reason == "host paused"


@pytest.mark.parametrize("text", ['{"fractal": {"paused": true}}', '{"fractal": {"paus'])
def test_a_job_can_be_cancelled_while_the_record_is_damaged(queue, tmp_path, text):
    (queue.root / "hosts.toml").write_text(
        f'[hosts.fractal]\nwork_directory = "{tmp_path}/work"\nmemory_floor_gb = 0\n'
    )
    job = add_job(queue, "sleep 600")
    HostWorker(queue, load_hosts(queue.root / "hosts.toml")["fractal"]).tick()
    queue.host_state.write_text(text)
    assert cli.main(["jobs", "cancel", "--root", str(queue.root), job.id]) == 0
    state, cancelled = state_of(queue, job)
    assert (state, cancelled.reason) == ("failed", "cancelled")


def events(queue) -> list[dict]:
    return [json.loads(line) for line in queue.events.read_text().splitlines()]


def test_a_damaged_record_holds_up_no_other_host(queue, root, tmp_path):
    queue.host_state.write_text(json.dumps({"fractal": None, "ryzen": RESUMED}))
    assert not host_paused("ryzen", root)
    hosts = [local_host(tmp_path, "fractal"), local_host(tmp_path, "ryzen", attended=True)]
    assert queue.paused_hosts(hosts) == {"fractal"}


def test_status_shows_the_healthy_hosts_beside_a_damaged_record(queue, root):
    queue.host_state.write_text(json.dumps({"fractal": {"paused": True}, "ryzen": RESUMED}))
    lines = status.status_lines(queue, load_hosts(root / "hosts.toml"), 0, 100.0)
    states = {line.split()[0]: line.split()[1] for line in lines if "never" in line}
    assert states == {"fractal": "paused", "ryzen": "resumed"}
    assert "  fractal counts as paused: not a pause record of fractal: {'paused': True}" in lines


def test_collecting_by_hand_holds_the_host_whose_record_is_damaged(queue, root, capsys):
    declaration = {"source": "out", "target": "out", "files": None, "remove_source": False}
    job = add_job(queue, "true", collect=[declaration])
    queue.claim(job.id)
    job.host = "fractal"
    queue.move(job, "running", "done", "done")
    queue.host_state.write_text('{"fractal": null}')
    arguments = cli.make_parser().parse_args(["jobs", "collect", "--root", str(root)])
    assert collect.run(arguments) == 1
    output = capsys.readouterr()
    assert "fractal: stopped: host counts as paused: not a pause record of fractal" in output.out
    assert "1 not tried" in output.out and "Traceback" not in output.err
    assert state_of(queue, job) == ("done", job)


@pytest.mark.parametrize("settings", ["[hosts.fractal", "hosts = 1\n", None])
def test_unreadable_host_settings_leave_only_a_recorded_pause(queue, root, settings):
    (root / "hosts.toml").unlink()
    if settings is not None:
        (root / "hosts.toml").write_text(settings)
    queue.set_paused(["fractal"], True)
    assert is_paused("fractal", "--root", str(root), "--assert-running") == 1
    queue.set_paused(["fractal"], False)
    for host in ("fractal", "ryzen"):  # resumed, and without a record
        with pytest.raises(CannotTell, match=f"cannot tell whether {host} is a host"):
            require_unpaused(host, root)
        assert is_paused(host, "--root", str(root), "--assert-running") == 2


def test_a_setting_only_a_newer_checkout_knows_hides_no_host(queue, root):
    (root / "hosts.toml").write_text("[hosts.fractal]\nnewer = 1\n[hosts.ryzen]\nattended = true\n")
    queue.host_state.write_text(json.dumps({"oldname": RESUMED}))
    assert not host_paused("fractal", root)
    assert host_paused("ryzen", root)
    with pytest.raises(CannotTell, match="no such host: oldname"):
        require_unpaused("oldname", root)


@pytest.mark.parametrize("options", [[], ["--assert-running"]])
@pytest.mark.parametrize("record", [None, RESUMED], ids=["misspelled", "renamed"])
def test_a_host_the_settings_do_not_name_is_neither_paused_nor_running(
    queue, root, record, options, capsys
):
    state = {"fractal": RESUMED} | ({"oldname": record} if record else {})
    queue.host_state.write_text(json.dumps(state))
    assert is_paused("oldname", "--root", str(root), *options) == 2
    assert "no such host: oldname (hosts: fractal, ryzen)" in capsys.readouterr().err
