"""The job queue end to end on localhost: jobs run through the same helper and the same code
path as over SSH, with a local shell (or a stand-in for ssh) in place of the connection."""

import ast
import itertools
import os
import time
from dataclasses import replace
from pathlib import Path

import pytest

from reason8 import cli
from reason8.jobs import add, cancel, placement, remote, status
from reason8.jobs.dispatcher import HostWorker
from reason8.jobs.hosts import Host, load_hosts
from reason8.jobs.queue import Job, JobQueue, new_job_id
from reason8.jobs.transport import HelperError, copy_results

# Stands in for ssh: drops the address and runs the script in a local shell, so a host with an
# address goes through the remote code path.
FAKE_SSH = ("sh", "-c", 'shift; exec sh -c "$1"', "ssh")
# Fails the way ssh does when the host is asleep or away.
UNREACHABLE_SSH = ("sh", "-c", "echo 'connect to host: timed out' >&2; exit 255", "ssh")


job_numbers = itertools.count()


def local_host(tmp_path: Path, name: str = "here", **settings) -> Host:
    defaults = {
        "work_directory": str(tmp_path / f"work-{name}"),
        "memory_floor_gb": 0.0,
        "stop_grace_seconds": 1.0,
    }
    return Host(name=name, **{**defaults, **settings})


def add_job(queue: JobQueue, command: str, name: str = "job", **settings) -> Job:
    # Processes are found by the job's id on the whole machine, so tests running at the same
    # time need ids that differ even for jobs added in the same millisecond.
    job = Job(
        id=f"{new_job_id(name, next(job_numbers), time.time())}-{os.getpid()}",
        name=name,
        command=command,
        memory_gb=0.01,
        **settings,
    )
    queue.add([job])
    return job


def state_of(queue: JobQueue, job: Job) -> tuple[str, Job]:
    found = queue.find(job.id)
    assert found is not None
    return found


def wait_until(condition, timeout: float = 60.0) -> None:
    """The timeout only ends a test that would hang; a busy machine must not reach it."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.1)


def tick_until(worker: HostWorker, job: Job, wanted: str) -> None:
    def reached() -> bool:
        worker.tick()
        return state_of(worker.queue, job)[0] == wanted

    wait_until(reached)


def started_pids(starts: Path) -> list[int]:
    """The PIDs jobs wrote to ``starts``, one a line; a file just created is still empty."""
    if not starts.exists():
        return []
    return [int(line) for line in starts.read_text().splitlines(keepends=True) if "\n" in line]


def wait_for_start(starts: Path, count: int = 1) -> int:
    """The PID of the ``count``-th start."""
    wait_until(lambda: len(started_pids(starts)) >= count)
    return started_pids(starts)[count - 1]


def pid_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError, ProcessLookupError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def test_a_job_runs_to_done_and_its_results_come_back(queue, tmp_path):
    host = local_host(tmp_path)
    job = add_job(
        queue,
        'mkdir -p "$REASON8_JOB_DIR/out" && echo "$REASON8_JOB_ID" > "$REASON8_JOB_DIR/out/id"',
        results=["out"],
    )
    worker = HostWorker(queue, host)
    worker.tick()
    assert state_of(queue, job)[0] == "running"
    tick_until(worker, job, "done")
    copied = queue.root / "results" / job.id / "out" / "id"
    assert copied.read_text().strip() == job.id


def test_a_job_that_leaves_no_declared_result_fails_and_frees_its_slot(queue, tmp_path):
    job = add_job(queue, "true", results=["out"])
    worker = HostWorker(queue, local_host(tmp_path, threads=1))
    tick_until(worker, job, "failed")
    failed = state_of(queue, job)[1]
    assert failed.reason == "exit code 0, but no result at out" and failed.attempt == 1
    following = add_job(queue, "true", name="following")
    tick_until(worker, following, "done")


def test_results_are_copied_later_when_the_host_stops_answering(queue, tmp_path):
    flag = tmp_path / "unreachable"
    ssh = ("sh", "-c", f'[ -e {flag} ] && exit 255; shift; exec sh -c "$*"', "ssh")
    host = local_host(tmp_path, address="vm", ssh=ssh)
    job = add_job(queue, 'echo kept > "$REASON8_JOB_DIR/out"', results=["out"])
    worker = HostWorker(queue, host)

    def exited() -> bool:
        worker.tick(collect=False)
        return state_of(queue, job)[1].exit_code == 0

    wait_until(exited)
    flag.touch()
    worker.collect_results()
    assert state_of(queue, job)[0] == "running", "the results are still on the host"
    flag.unlink()
    worker.collect_results()
    assert state_of(queue, job)[0] == "done"
    assert (queue.root / "results" / job.id / "out").read_text() == "kept\n"


def test_a_results_copy_that_takes_too_long_is_an_error_the_pass_handles(tmp_path):
    host = local_host(tmp_path, address="vm", ssh=("sh", "-c", "exec sleep 2", "ssh"))
    with pytest.raises(HelperError, match="here: copying out took over 0.1 s"):
        copy_results(host, "/jobs/work", "out", tmp_path / "results", timeout=0.1)


def test_status_counts_old_and_new_cancellations_separately_and_limits_failures(queue):
    for index, reason in enumerate(("first", "second", "cancelled", "stopped")):
        queue.write(
            "failed",
            Job(
                id=str(index),
                name=reason,
                command="false",
                finished=index,
                reason=reason,
                cancel_requested=index == 3,
            ),
        )
    lines = status.status_lines(queue, {}, 1, 61)
    assert "queued 0, done 0, failed 2, cancelled 2" in lines
    assert lines[-1].split() == ["1m00s", "ago", "-", "second:", "second"]
    assert not any("first" in line for line in lines)
    assert not any("Recent failures" in line for line in status.status_lines(queue, {}, 0, 61))


def test_status_shows_failures_against_the_limit_even_in_old_records_with_pauses(queue):
    job = Job(
        id="paused",
        name="resim",
        command="false",
        failures=2,
        max_attempts=2,
        attempt=3,
        reason="exit code 1, attempt 3 of 2",
    )
    queue.write("failed", job)
    lines = status.status_lines(queue, {}, 1, time.time(), verbose=True)
    assert lines[-2].endswith("resim: exit code 1, 2 of 2 failures")
    assert lines[-1].strip() == job.id


def test_a_failing_job_is_retried_then_failed_with_its_output(queue, tmp_path):
    host = local_host(tmp_path)
    job = add_job(queue, "echo broken; exit 3", max_attempts=2)
    worker = HostWorker(queue, host)
    tick_until(worker, job, "failed")
    state, failed = state_of(queue, job)
    assert failed.attempt == 2 and failed.failures == 2
    assert [entry["exit_code"] for entry in failed.history] == [3, 3]
    assert "broken" in failed.history[-1]["log"]


def test_pause_stops_the_job_at_once_and_resume_starts_it_again(queue, tmp_path):
    host = local_host(tmp_path)
    starts = tmp_path / "starts"
    job = add_job(queue, f"echo $$ >> {starts}; sleep 600")
    worker = HostWorker(queue, host)
    worker.tick()
    first_pid = wait_for_start(starts)
    assert pid_alive(first_pid)

    queue.set_paused([host.name], True)
    HostWorker(queue, host).tick(force_probe=True, collect=False)
    wait_until(lambda: not pid_alive(first_pid))
    state, requeued = state_of(queue, job)
    assert state == "queued" and requeued.failures == 0
    worker.tick()
    assert state_of(queue, job)[0] == "queued", "a paused host starts nothing"

    queue.set_paused([host.name], False)
    worker.tick()
    wait_for_start(starts, count=2)
    state, restarted = state_of(queue, job)
    assert state == "running" and restarted.attempt == 2
    queue.set_paused([host.name], True)
    worker.tick(force_probe=True)


def test_a_pass_that_waited_for_a_pause_to_stop_the_jobs_starts_none(queue, tmp_path, monkeypatch):
    host = local_host(tmp_path)
    job = add_job(queue, "sleep 600")
    take_lock = queue.lock

    def lock_once_paused(name: str):
        if name == host.name:
            queue.set_paused([host.name], True)
        return take_lock(name)

    monkeypatch.setattr(queue, "lock", lock_once_paused)
    HostWorker(queue, host).tick()
    assert state_of(queue, job)[0] == "queued"
    assert queue.host_status(host.name)["paused"] is True


def test_a_pause_during_a_pass_ends_it_before_the_next_job_starts(queue, tmp_path, monkeypatch):
    host = local_host(tmp_path)
    first = add_job(queue, "sleep 600", name="first", priority="urgent")
    second = add_job(queue, "sleep 600", name="second")
    worker = HostWorker(queue, host)
    launch = worker.launch

    def launch_then_pause(job: Job):
        launched = launch(job)
        queue.set_paused([host.name], True)
        return launched

    monkeypatch.setattr(worker, "launch", launch_then_pause)
    worker.tick()
    assert state_of(queue, first)[0] == "running"
    assert state_of(queue, second)[0] == "queued"
    worker.tick()
    assert state_of(queue, first)[0] == "queued"


def test_a_new_dispatcher_adopts_running_jobs_without_starting_them_again(queue, tmp_path):
    host = local_host(tmp_path)
    starts = tmp_path / "starts"
    finish = tmp_path / "finish"
    job = add_job(queue, f"echo $$ >> {starts}; until [ -e {finish} ]; do sleep 0.05; done")
    HostWorker(queue, host).tick()
    wait_for_start(starts)

    restarted = HostWorker(queue, host)
    restarted.tick()
    state, adopted = state_of(queue, job)
    assert state == "running" and adopted.attempt == 1
    finish.touch()
    tick_until(restarted, job, "done")
    assert len(started_pids(starts)) == 1


def test_a_job_claimed_but_not_launched_goes_back_to_the_queue(queue, tmp_path):
    host = local_host(tmp_path)
    job = add_job(queue, "true")
    claimed = queue.claim(job.id)
    claimed.attempt, claimed.host = 1, host.name
    queue.write("running", claimed)
    queue.set_paused([host.name], True)
    HostWorker(queue, host).tick(force_probe=True)
    state, requeued = state_of(queue, job)
    assert state == "queued" and requeued.failures == 0


def test_a_job_whose_processes_vanish_counts_as_a_failure(queue, tmp_path):
    host = local_host(tmp_path)
    starts = tmp_path / "starts"
    job = add_job(queue, f"echo $$ >> {starts}; sleep 600", max_attempts=1)
    worker = HostWorker(queue, host)
    worker.tick()
    wait_for_start(starts)
    running = state_of(queue, job)[1]
    os.killpg(running.pid, 9)
    wait_until(lambda: not pid_alive(running.pid))
    worker.tick()
    state, failed = state_of(queue, job)
    assert state == "failed"
    assert failed.history[-1]["reason"] == "its processes are gone without an exit record"


def test_stop_reaches_processes_in_sessions_of_their_own(queue, tmp_path):
    """Headless engines start in a session of their own; a pause must stop them too."""
    host = local_host(tmp_path)
    engine_pid = tmp_path / "engine"
    job = add_job(queue, f"setsid sh -c 'echo $$ > {engine_pid}; exec sleep 600' & wait")
    worker = HostWorker(queue, host)
    worker.tick()
    pid = wait_for_start(engine_pid)
    assert os.getsid(pid) != os.getsid(state_of(queue, job)[1].pid)
    queue.set_paused([host.name], True)
    worker.tick(force_probe=True)
    wait_until(lambda: not pid_alive(pid))
    assert state_of(queue, job)[0] == "queued"


def test_unanswered_launch_keeps_the_claim_and_stops_the_pass(queue, tmp_path):
    host = local_host(tmp_path, address="vm", ssh=UNREACHABLE_SSH)
    first = add_job(queue, "true", name="first", priority="urgent")
    second = add_job(queue, "true", name="second")

    HostWorker(queue, host).start_jobs({"code_present": [], "cpus": 2, "memory_available_gb": 1})

    assert state_of(queue, first)[0] == "running"
    assert state_of(queue, second)[0] == "queued"


def test_failed_launch_leaves_the_host_available_for_the_next_job(queue, tmp_path):
    host = local_host(tmp_path, python="/missing/python")
    first = add_job(queue, "true", name="first", priority="urgent", max_attempts=1)
    second = add_job(queue, "true", name="second", max_attempts=1)

    HostWorker(queue, host).start_jobs({"code_present": [], "cpus": 2, "memory_available_gb": 1})

    assert state_of(queue, first)[0] == "failed"
    assert state_of(queue, second)[0] == "failed"


def test_an_unreachable_host_keeps_its_job_and_a_pause_waits_for_it(queue, tmp_path):
    reachable = local_host(tmp_path, "orb", address="vm", ssh=FAKE_SSH)
    away = replace(reachable, ssh=UNREACHABLE_SSH)
    other = local_host(tmp_path, "fractal")
    starts = tmp_path / "starts"
    job = add_job(queue, f"echo $$ >> {starts}; sleep 600", hosts=["orb", "fractal"])
    HostWorker(queue, reachable).tick()
    wait_for_start(starts)
    pid = state_of(queue, job)[1].pid

    assert HostWorker(queue, away).tick(force_probe=True) is False
    queue.set_paused(["orb"], True)
    assert HostWorker(queue, away).tick(force_probe=True) is False
    HostWorker(queue, other).tick()
    state, kept = state_of(queue, job)
    assert state == "running" and kept.host == "orb", "never requeued blindly"
    assert queue.host_status("orb")["reachable"] is False
    assert pid_alive(pid), "it may still run, as in a frozen laptop"

    # back again: the pause asked for while it was away is carried out first
    HostWorker(queue, reachable).tick()
    wait_until(lambda: not pid_alive(pid))
    assert state_of(queue, job)[0] == "queued"
    HostWorker(queue, other).tick()
    wait_for_start(starts, count=2)
    assert state_of(queue, job)[1].host == "fractal"
    queue.set_paused(["fractal"], True)
    HostWorker(queue, other).tick(force_probe=True)


def test_two_hosts_never_run_one_job_twice(queue, tmp_path):
    first = local_host(tmp_path, "first")
    second = local_host(tmp_path, "second", address="vm", ssh=FAKE_SSH)
    starts = tmp_path / "starts"
    jobs = [add_job(queue, f"echo $$ >> {starts}; sleep 1", name=f"job{n}") for n in range(4)]
    workers = [HostWorker(queue, first), HostWorker(queue, second)]

    def all_done():
        for worker in workers:
            worker.tick()
        return all(state_of(queue, job)[0] == "done" for job in jobs)

    wait_until(all_done)
    assert len(started_pids(starts)) == 4
    events = (queue.root / "events.jsonl").read_text()
    assert events.count('"event": "started"') == 4


def test_cancel_stops_a_running_job_and_fails_it(queue, tmp_path):
    host = local_host(tmp_path)
    (queue.root / "hosts.toml").write_text(
        f'[hosts.here]\nwork_directory = "{host.work_directory}"\nmemory_floor_gb = 0\n'
    )
    starts = tmp_path / "starts"
    job = add_job(queue, f"echo $$ >> {starts}; sleep 600")
    HostWorker(queue, load_hosts(queue.root / "hosts.toml")["here"]).tick()
    wait_for_start(starts)
    pid = state_of(queue, job)[1].pid
    waiting = add_job(queue, "true", name="waiting", hosts=["nowhere"])

    class Arguments:
        root = queue.root
        jobs = [job.id, waiting.id]

    cancel.run(Arguments())
    wait_until(lambda: not pid_alive(pid))
    assert state_of(queue, job)[0] == "failed"
    assert state_of(queue, waiting)[0] == "failed"


def test_placement_keeps_the_memory_floor_and_engine_and_gpu_limits(tmp_path):
    host = local_host(tmp_path, memory_floor_gb=8, max_engines=3, gpu=True, threads=16)
    probe = {
        "cpus": 16,
        "memory_available_gb": 20.0,
        "engines_outside": 1,
        "attempts": {"other.1": {"memory_gb": 2.0}},
        "gpu": {"used_mb": 1000, "total_mb": 16000, "applications": 0},
    }
    running = [Job(id="other", name="other", command="", memory_gb=6.5, engines=1, attempt=1)]
    small = Job(id="small", name="small", command="", memory_gb=6.5, engines=1)
    # 20 GB free, 4.5 GB held back for the job that has not grown yet: 9 GB would be left
    assert placement.refusal(small, host, probe, running) is None
    big = Job(id="big", name="big", command="", memory_gb=8.0)
    assert "under the floor" in placement.refusal(big, host, probe, running)
    engines = Job(id="engines", name="engines", command="", memory_gb=1, engines=2)
    assert "engines over 3" in placement.refusal(engines, host, probe, running)
    training = Job(id="training", name="training", command="", memory_gb=1, gpu=True)
    assert placement.refusal(training, host, probe, running) is None
    busy = {**probe, "gpu": {"used_mb": 9000, "total_mb": 16000, "applications": 0}}
    assert "GPU memory in use" in placement.refusal(training, host, busy, running)
    other_training = Job(id="t", name="t", command="", gpu=True, attempt=1)
    assert "another job" in placement.refusal(training, host, probe, [other_training])
    pinned = Job(id="pinned", name="pinned", command="", hosts=["ryzen"])
    assert placement.refusal(pinned, host, probe, running) == "not one of the job's hosts"


def test_a_job_that_shrank_after_its_peak_holds_back_nothing(tmp_path):
    host = local_host(tmp_path, memory_floor_gb=4, max_engines=7, threads=16)
    running = [Job(id="games", name="games", command="", memory_gb=14.0, engines=2, attempt=1)]
    waiting = Job(id="resim", name="resim", command="", memory_gb=6.5, engines=1)
    # two engines merged down to 5 GB after loading at 13.5 GB; 17 GB of the host are free
    merged = {"memory_gb": 5.0, "peak_memory_gb": 13.5}
    probe = {"cpus": 16, "memory_available_gb": 17.0, "engines_outside": 0}
    # held back: 0.5 GB the games never reached, so 10 GB would be left
    assert (
        placement.refusal(waiting, host, {**probe, "attempts": {"games.1": merged}}, running)
        is None
    )
    loading = {"memory_gb": 5.0, "peak_memory_gb": 5.0}
    assert "under the floor" in placement.refusal(
        waiting, host, {**probe, "attempts": {"games.1": loading}}, running
    )
    older_helper = {"memory_gb": 5.0}
    assert "under the floor" in placement.refusal(
        waiting, host, {**probe, "attempts": {"games.1": older_helper}}, running
    )


def test_the_helper_reads_each_process_peak_memory():
    own = remote.read_processes()[os.getpid()]
    assert own["peak_rss_kb"] >= own["rss_kb"] > 0


def test_attended_hosts_start_paused_and_the_pause_survives_a_new_queue(queue, tmp_path):
    hosts = [local_host(tmp_path, "fractal"), local_host(tmp_path, "ryzen", attended=True)]
    assert queue.paused_hosts(hosts) == {"ryzen"}
    queue.set_paused(["fractal"], True)
    queue.set_paused(["ryzen"], False)
    assert JobQueue(queue.root).paused_hosts(hosts) == {"fractal"}


def test_a_job_with_a_commit_runs_in_that_commits_tree(queue, tmp_path):
    host = local_host(tmp_path)
    commit = add.resolve_commit("HEAD")
    job = add_job(
        queue,
        'test -f reason8/cli.py && echo "$PWD $PYTHONPATH" > "$REASON8_JOB_DIR/where"',
        commit=commit,
        results=["where"],
    )
    tick_until(HostWorker(queue, host), job, "done")
    where = (queue.root / "results" / job.id / "where").read_text().split()
    assert where == [f"{host.work_directory}/code/{commit}"] * 2


def test_a_job_whose_commit_is_gone_fails_and_the_jobs_after_it_start(queue, tmp_path):
    gone = add_job(queue, "true", name="gone", commit="0" * 40, priority="urgent")
    after = add_job(queue, "true", name="after")
    assert HostWorker(queue, local_host(tmp_path)).tick()
    state, failed = state_of(queue, gone)
    assert state == "failed" and failed.reason.startswith("no code of commit 0000000000: ")
    assert state_of(queue, after)[0] == "running"


def test_a_batch_is_one_job_per_line_with_the_item_and_index_filled_in(tmp_path):
    lists = tmp_path / "lists.txt"
    lists.write_text("# chunks\ns3.7.txt\ns3.8.txt\n")
    arguments = cli.make_parser().parse_args(
        ["jobs", "add", "--no-samples", "--name", "resim", "--each-line", str(lists)]
        + ["--engines", "4", "reason8 headless batch --list {item} # {index}"]
    )
    jobs = add.make_jobs(arguments, None, time.time())
    assert [job.name for job in jobs] == ["resim-0", "resim-1"]
    assert [job.command for job in jobs] == [
        "reason8 headless batch --list s3.7.txt # 0",
        "reason8 headless batch --list s3.8.txt # 1",
    ]
    assert all(job.reads == [] for job in jobs)
    assert {job.batch for job in jobs} == {"resim"} and jobs[0].engines == 4
    assert sorted(job.id for job in jobs) == [job.id for job in jobs]


def test_batch_declarations_protect_each_jobs_own_inputs(queue):
    (queue.root / "hosts.toml").write_text("[hosts.here]\n")
    command = ["jobs", "add", "--root", str(queue.root), "--name", "train"]
    inputs = ["--reads", "/cache/{item}", "--reads", "/data/{index}"]
    assert cli.main([*command, *inputs, "--each", "early", "late", "--", "run {item}"]) == 0
    assert [job.reads for job in queue.jobs("queued")] == [
        ["/cache/early", "/data/0"],
        ["/cache/late", "/data/1"],
    ]


def test_relative_sample_in_a_batch_rejects_the_whole_submission(queue):
    (queue.root / "hosts.toml").write_text("[hosts.here]\n")
    command = ["jobs", "add", "--root", str(queue.root), "--name", "train", "--reads", "{item}"]
    with pytest.raises(SystemExit, match="--reads.*absolute.*late"):
        cli.main([*command, "--each", "/early", "late", "--", "run {item}"])
    assert not queue.jobs("queued")


@pytest.mark.parametrize("options", [[], ["--reads", "/cache", "--no-samples"]])
def test_submission_requires_an_unambiguous_sample_declaration(options, capsys):
    with pytest.raises(SystemExit) as error:
        cli.make_parser().parse_args(["jobs", "add", "--name", "first", *options, "./wrapper"])
    assert error.value.code == 2
    assert "--reads" in capsys.readouterr().err


def test_the_helper_parses_as_python_3_12_the_oldest_python_of_the_hosts():
    source = Path(remote.__file__).read_text(encoding="utf-8")
    ast.parse(source, feature_version=(3, 12))


def test_a_local_job_gets_a_login_environment_not_the_callers(queue, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/an/agents/worktree")
    host = local_host(tmp_path, environment={"POLARS_MAX_THREADS": "4"})
    job = add_job(
        queue,
        'echo "${PYTHONPATH:-none} $POLARS_MAX_THREADS" > "$REASON8_JOB_DIR/environment"',
        results=["environment"],
    )
    tick_until(HostWorker(queue, host), job, "done")
    environment = (queue.root / "results" / job.id / "environment").read_text().split()
    assert environment == ["none", "4"]
