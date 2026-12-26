"""Tests for running the build (`reason8.workflow.run`) on tiny data directories: it starts
nothing when the plan refuses or finds nothing to do, builds only what is out of date,
waits for the rebuild through pauses of the queue, and a stop leaves no record."""

import contextlib
import dataclasses
import json
import multiprocessing
import os
import shlex
import signal
import sys
import threading
import time

import polars as pl
import pytest

from reason8 import cli
from reason8.context.rebuild_cache import MARKER, fingerprint, staged
from reason8.jobs.queue import Job, JobQueue, default_root
from reason8.openings import clean
from reason8.paths import data_dir
from reason8.workflow import plan, rebuild_steps, run, steps
from reason8.workflow.rebuild_steps import REBUILD_STEPS
from reason8.workflow.records import Action, Decision
from reason8.workflow.steps import Fixed, Measured, Step
from tests.workflow.conftest import write_state


@pytest.fixture
def commands(monkeypatch):
    """The commands the run starts, run here with the test's builders in their place."""
    started = []

    def execute(command):
        started.append(command[3:])
        if command[3] == "clean-games":
            return check_clean_games_again()
        return cli.main(command[3:])

    monkeypatch.setattr(run, "execute", execute)
    return started


def check_clean_games_again():
    """Stands in for ``clean-games --state-only``, which needs whole tables of players' games:
    it writes the table again, as the command replaces it."""
    games = clean.dataset_dir() / clean.GAMES_FILE
    pl.read_parquet(games).write_parquet(games)
    return 0


def running(args, *, in_place=True):
    args.in_place = in_place
    return run.run(args)


def actions(args):
    return {step: decision.action for step, decision in plan.make_plan(args).decisions.items()}


def test_nothing_to_do_starts_nothing(built, commands, capsys):
    args, _, calls = built
    started = time.monotonic()
    assert running(args) == 0
    assert time.monotonic() - started < 10
    assert commands == [] and not calls
    out = capsys.readouterr().out
    assert out.rstrip().endswith("nothing to do")
    assert "planning again" not in out


def test_a_refused_plan_starts_nothing(data, commands, capsys):
    args, _, calls = data
    write_state(args.state_dir, "game", game="Missing Version")
    assert running(args) == 1
    assert commands == [] and not calls
    assert "refused" in capsys.readouterr().out


def test_a_first_build_runs_the_rebuild_then_clean_games(data, commands):
    args, _, _ = data
    assert running(args) == 0
    assert [command[:2] for command in commands] == [
        ["context", "rebuild"],
        ["clean-games", "--state-only"],
    ]
    assert set(actions(args).values()) <= {Action.REUSE, Action.LEFT_OUT, Action.NOT_TRACKED}
    assert (clean.dataset_dir() / steps.RECORD).is_file()


def test_only_the_step_out_of_date_runs(built, commands):
    args, _, calls = built
    make_clean_games_out_of_date()
    assert running(args) == 0
    assert commands == [["clean-games", "--state-only", "--state", str(args.state_dir)]]
    assert not calls


def test_a_changed_input_runs_its_step_and_those_after_it(built, commands):
    """Apart from their old outputs, which the rebuild replaces: the run moves nothing aside."""
    args, _, calls = built
    write_state(args.state_dir, "game", game="Selected", tables=("visibility",))
    assert running(args) == 0
    assert [command[:2] for command in commands] == [["context", "rebuild"]]
    built_now = set(calls)
    assert rebuild_output(args, "decisions") not in built_now
    assert built_now == {
        staged(rebuild_output(args, name)) for name in ("policy", "policy samples", "army")
    }
    assert set(actions(args).values()) <= {Action.REUSE, Action.LEFT_OUT, Action.NOT_TRACKED}


def rebuild_output(args, name):
    from reason8.context import rebuild

    return rebuild.names(args.suffix)[name]


def test_the_rebuild_options_are_the_plans(built):
    args, _, _ = built
    args.only, args.memory, args.workers = "policy", 18.499999, 6
    parsed = cli.make_parser().parse_args(list(rebuild_steps.command(args)))
    for name in ("only", "memory", "workers", "suffix", "inputs"):
        assert getattr(parsed, name) == getattr(args, name), name
    assert parsed.sample == args.sample.absolute()
    assert parsed.state_dir == args.state_dir.absolute()


def test_a_failed_rebuild_starts_nothing_after_it(data, monkeypatch):
    args, _, _ = data
    started = []
    monkeypatch.setattr(run, "execute", lambda command: started.append(command[3:5]) or 1)
    assert running(args) == 1
    assert started == [["context", "rebuild"]]
    assert not (clean.dataset_dir() / steps.RECORD).exists()


def make_clean_games_out_of_date():
    """A file the record does not name, beside the table: the record stays, and the plan
    runs clean games again."""
    (clean.dataset_dir() / "extra.parquet").write_bytes(b"x")


def test_a_failed_step_ends_the_run_without_a_record(built, monkeypatch):
    args, _, _ = built
    make_clean_games_out_of_date()
    monkeypatch.setattr(run, "execute", lambda command: 1)
    assert running(args) == 1
    assert not (clean.dataset_dir() / steps.RECORD).exists()


class Dispatcher(threading.Thread):
    """Runs the queue's jobs here, as the dispatcher would, the first one paused once."""

    def __init__(self, queue, seen_paused):
        super().__init__(daemon=True)
        self.queue, self.jobs, self.stop = queue, [], threading.Event()
        self.seen_paused = seen_paused

    def run(self):
        paused = False
        while not self.stop.is_set():
            for job in self.queue.jobs("queued"):
                if paused and not self.seen_paused.wait(timeout=30):
                    raise AssertionError("the run did not see the pause")
                claimed = self.queue.claim(job.id)
                claimed.host, claimed.attempt = "here", claimed.attempt + 1
                if not paused:
                    paused = True
                    claimed.reason = "host paused"
                    self.queue.move(claimed, "running", "queued", "paused")
                    continue
                self.jobs.append(claimed)
                words = shlex.split(claimed.command)
                assert words[:3] == [
                    "env",
                    f"REASON8_DATA_DIR={os.environ['REASON8_DATA_DIR']}",
                    "reason8",
                ]
                code = cli.main(words[3:])
                claimed.exit_code = code
                self.queue.move(claimed, "running", "done" if code == 0 else "failed", "ended")
            time.sleep(0.05)


@pytest.fixture
def queued(data, monkeypatch):
    """The tiny data directory with a host here in the queue's settings, the code
    committed."""
    args, _, _ = data
    write_hosts("[hosts.here]\n")
    args.host = "here"
    monkeypatch.setattr(run, "uncommitted", lambda: [])
    monkeypatch.setattr(run, "commit", lambda: "abc123")
    return args


def write_hosts(text):
    hosts = default_root() / "hosts.toml"
    hosts.parent.mkdir(parents=True, exist_ok=True)
    hosts.write_text(text)


def test_the_rebuild_goes_through_the_queue_and_is_waited_for(queued, commands, monkeypatch):
    args = queued
    said, seen_paused = [], threading.Event()

    def say(line):
        said.append(line)
        if "queued again after attempt 1 (host paused)" in line:
            seen_paused.set()

    monkeypatch.setitem(run.waiting.wait_all.__kwdefaults__, "poll_seconds", 0.05)
    monkeypatch.setitem(run.waiting.wait_all.__kwdefaults__, "say", say)
    expected = plan.make_plan(args).estimates
    dispatcher = Dispatcher(JobQueue(default_root()), seen_paused)
    dispatcher.start()
    try:
        assert running(args, in_place=False) == 0
    finally:
        dispatcher.stop.set()
        dispatcher.join()
    (job,) = dispatcher.jobs
    assert seen_paused.is_set() and any("done on here" in line for line in said)
    assert job.attempt == 2 and job.hosts == ["here"] and job.commit == "abc123"
    rebuilt = [expected[step] for step in REBUILD_STEPS if step in expected]
    assert job.threads == max(estimate.processes for estimate in rebuilt) > 1
    assert job.memory_gb == max(
        estimate.memory_gb + (0 if estimate.main_process_known else run.MAIN_PROCESS_GB)
        for estimate in rebuilt
    )
    assert shlex.split(job.command)[3:5] == ["context", "rebuild"]
    # clean games runs here, after the rebuild made the unit classes it needs
    assert [command[:2] for command in commands] == [["clean-games", "--state-only"]]


def test_a_rebuild_an_earlier_run_queued_is_waited_for_not_added_again(
    queued, commands, monkeypatch, capsys
):
    args = queued
    command = run._job_command(list(rebuild_steps.command(args)))
    earlier = Job(id="1-earlier", name="workflow-rebuild-t", command=command, commit="abc123")
    queue = JobQueue(default_root())
    queue.add([earlier])
    queue.move(earlier, "queued", "done", "test")
    queue.move(earlier, "done", "running", "test")
    waited = []

    def wait(queue, job_id):
        waited.append(job_id)
        queue.move(queue.read("running", job_id), "running", "failed", "test")
        return run.waiting.Ended(queue.read("failed", job_id), "failed")

    monkeypatch.setattr(run.waiting, "wait", wait)
    assert running(args, in_place=False) == 1
    assert waited == ["1-earlier"]
    assert [job.id for job in queue.jobs("failed")] == ["1-earlier"]
    assert queue.jobs("queued") == []


def test_an_earlier_rebuild_of_other_code_is_not_waited_for(queued, commands, capsys):
    args = queued
    queue = JobQueue(default_root())
    queue.add([Job(id="1-earlier", name="workflow-rebuild-t", command="true", commit="old")])
    assert running(args, in_place=False) == 1
    assert "1-earlier" in capsys.readouterr().out
    assert [job.id for job in queue.jobs("queued")] == ["1-earlier"]


def test_an_earlier_rebuild_of_another_suffix_is_not_waited_for(queued, commands, capsys):
    args = queued
    queue = JobQueue(default_root())
    command = run._job_command(list(rebuild_steps.command(args)))
    earlier = Job(id="1-earlier", name="workflow-rebuild-other", command=command, commit="abc123")
    queue.add([earlier])
    args.suffix = "-u"
    assert running(args, in_place=False) == 1
    assert "1-earlier of an earlier run has not ended" in capsys.readouterr().out
    assert commands == []
    assert [job.id for job in queue.jobs("queued")] == ["1-earlier"]


def test_a_rebuild_is_not_queued_for_another_machine(queued, commands, capsys):
    args = queued
    write_hosts('[hosts.here]\n[hosts.there]\naddress = "there.example"\n')
    args.host = "there"
    assert running(args, in_place=False) == 1
    assert "host there is another one" in capsys.readouterr().out
    assert JobQueue(default_root()).jobs("queued") == []


def test_an_earlier_rebuild_still_queued_keeps_one_here_from_starting(queued, commands, capsys):
    args = queued
    queue = JobQueue(default_root())
    queue.add([Job(id="1-earlier", name="workflow-rebuild-t", command="true", commit="abc123")])
    assert running(args, in_place=True) == 1
    assert "1-earlier" in capsys.readouterr().out
    assert commands == []


def test_an_earlier_rebuild_moving_between_folders_is_found(queued, monkeypatch):
    queue = JobQueue(default_root())
    queue.add([Job(id="1-earlier", name="workflow-rebuild-t", command="true")])
    jobs, reads = JobQueue.jobs, []

    def jobs_while_it_moves(self, state):
        reads.append(state)
        return [] if len(reads) <= 3 else jobs(self, state)

    monkeypatch.setattr(JobQueue, "jobs", jobs_while_it_moves)
    assert run._unfinished(default_root()).id == "1-earlier"
    assert reads[:3] == ["queued", "running", "queued"]


def test_a_measured_main_process_is_not_counted_twice():
    measured = plan.Estimate(
        processes=2,
        minutes=1.0,
        memory_gb=10.0,
        main_process_known=True,
        peak_disk_gb=None,
        peak_is_bound=False,
        size_gb=None,
        scratch_gb=None,
    )
    assert run._with_main_process(measured) == 10.0
    unmeasured = dataclasses.replace(measured, main_process_known=False)
    assert run._with_main_process(unmeasured) == 10.0 + run.MAIN_PROCESS_GB


def test_a_queued_rebuild_needs_the_committed_code(queued, commands, monkeypatch, capsys):
    args = queued
    monkeypatch.setattr(run, "uncommitted", lambda: ["reason8/workflow/run.py"])
    assert running(args, in_place=False) == 1
    assert "reason8/workflow/run.py" in capsys.readouterr().out
    assert JobQueue(default_root()).jobs("queued") == []


def test_without_a_host_here_the_rebuild_is_not_queued(data, commands, capsys):
    args, _, _ = data
    assert running(args, in_place=False) == 1
    assert "--in-place" in capsys.readouterr().out


def test_an_input_changed_while_clean_games_runs_is_not_recorded_as_seen(built, monkeypatch):
    args, _, _ = built
    make_clean_games_out_of_date()

    def check_while_a_game_changes(command):
        write_state(args.state_dir, "game", game="Selected", tables=("events",))
        return check_clean_games_again()

    monkeypatch.setattr(run, "execute", check_while_a_game_changes)
    running(args)  # the rebuild then refuses the tables made from the earlier state
    decision = plan.make_plan(args).decisions["clean games"]
    assert decision == Decision(Action.RUN, "changed inputs (state)")


@pytest.mark.parametrize(("lost", "code"), [(run.ROUNDS - 1, 0), (run.ROUNDS, 1)])
def test_a_build_ends_after_its_rounds(built, commands, monkeypatch, lost, code):
    args, _, _ = built
    make_clean_games_out_of_date()
    remember, forgotten = steps.remember, iter([True] * lost)
    # the record is lost in the first rounds, so each of them runs clean games again
    monkeypatch.setattr(
        steps, "remember", lambda *given: next(forgotten, False) or remember(*given)
    )
    assert running(args) == code
    assert [command[:2] for command in commands] == [["clean-games", "--state-only"]] * run.ROUNDS


def test_a_plan_that_refuses_once_the_run_started_stops_clean_games(built, commands, monkeypatch):
    args, _, _ = built
    make_clean_games_out_of_date()
    planned = plan.planned

    def a_game_of_another_version_comes(*given, **settings):
        made = planned(*given, **settings)
        write_state(args.state_dir, "game", game="Missing Version")
        return made

    monkeypatch.setattr(plan, "planned", a_game_of_another_version_comes)
    assert running(args) == 1
    assert commands == []


def test_a_second_run_waits_for_the_first_to_end(built, commands, capsys):
    args, _, _ = built
    make_clean_games_out_of_date()
    (data_dir() / run.DOIT_AREA).mkdir(parents=True)
    with run._only_run(data_dir() / run.DOIT_AREA / "lock") as held:
        assert held
        assert running(args) == 1
    assert "another workflow run" in capsys.readouterr().out
    assert commands == []


def test_a_run_killed_during_a_step_leaves_no_record(built, commands, tmp_path, capsys):
    args, _, _ = built
    make_clean_games_out_of_date()
    output = clean.dataset_dir()
    started = tmp_path / "step started"
    # a new process, not a fork: polars' threads in this one would hold a fork's locks
    stopped = multiprocessing.get_context("spawn").Process(
        target=run_with_a_slow_step, args=(args, output / clean.GAMES_FILE, started)
    )
    stopped.start()
    step = None
    try:
        deadline = time.monotonic() + 60
        while not step and stopped.is_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
            step = started.exists() and int(started.read_text() or 0)
        assert step
        os.kill(stopped.pid, signal.SIGKILL)
        stopped.join()
        assert not (output / steps.RECORD).exists()
        assert not [path for path in tmp_path.rglob("*.tmp")]
        # the step outlives the run, and holds the next one back while it writes
        assert running(args) == 1
        assert "another workflow run" in capsys.readouterr().out
        assert commands == []
    finally:
        for process in (stopped.pid, step):
            if process:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(process, signal.SIGKILL)
        stopped.join()
    decision = plan.make_plan(args).decisions["clean games"]
    assert decision == Decision(Action.RUN, f"no {steps.RECORD} yet")


#: The stand-in for a step that has begun to replace the table: it says its process id and
#: sleeps.
SLOW_STEP = """
import os, sys, time
open(sys.argv[1], "wb").write(b"half written")
open(sys.argv[2], "w").write(str(os.getpid()))
time.sleep(600)
"""


def run_with_a_slow_step(args, table, started):
    """Runs the build in another process, its clean games step a process of its own."""
    execute = run.execute
    run.execute = lambda command: execute(
        [sys.executable, "-c", SLOW_STEP, str(table), str(started)]
    )
    args.in_place = True
    run.run(args)


@pytest.fixture
def made_up_step(monkeypatch):
    """A step declared here, as its own package would declare it, and listed in the chain
    after the army samples with a measured size, which the disk check needs: made from the
    clean games table, it writes one file."""
    games = clean.dataset_dir() / clean.GAMES_FILE
    step = Step(
        name="made up",
        title="made-up step",
        command=("made-up", "--games", str(games)),
        reads={"games": (games,)},
        writes=(data_dir() / "made_up",),
        after=("army samples",),
        fingerprints=lambda: {"games": fingerprint([games], contents=True)},
        measured=Measured(sources=("the test",), size_gb=Fixed(0.001)),
    )
    listed = plan.chain

    def chain(args, sample):
        found = listed(args, sample)
        after = (
            next(
                index for index, found_step in enumerate(found) if found_step.name == "army samples"
            )
            + 1
        )
        return [*found[:after], step, *found[after:]]

    monkeypatch.setattr(plan, "chain", chain)
    return step


def test_a_step_declared_outside_the_workflow_is_planned_run_and_recorded(
    built, commands, made_up_step, monkeypatch, capsys
):
    args, _, calls = built
    made = plan.make_plan(args)
    assert made.decisions["made up"] == Decision(Action.RUN, f"no {steps.RECORD} yet")
    print(plan.render(made, seconds=0))
    assert "reads games datasets/clean_games/games.parquet" in capsys.readouterr().out
    others = run.execute

    def execute(command):
        if command[3] != "made-up":
            return others(command)
        commands.append(command[3:])
        made_up_step.output.mkdir()
        (made_up_step.output / "made.parquet").write_bytes(b"x")
        return 0

    monkeypatch.setattr(run, "execute", execute)
    assert running(args) == 0
    assert commands == [list(made_up_step.command)] and not calls
    assert actions(args)["made up"] is Action.REUSE
    (made_up_step.output / "made.parquet").write_bytes(b"xy")
    assert actions(args)["made up"] is Action.RUN


def test_a_resumable_rebuild_step_declared_outside_the_plan_is_planned(built, monkeypatch):
    """A step ``context rebuild`` would make and record itself, built in a folder of its
    own and resumed from its pages: the plan asks the step, whatever its name."""
    args, _, _ = built
    output = data_dir() / "made_up_table"
    work = data_dir() / "scratch" / "made_up_work"
    needed = data_dir() / "made_up_needs.parquet"
    step = Step(
        name="made up table",
        command=("context", "rebuild"),
        reads={"table": (data_dir() / "army",)},
        writes=(output,),
        upstream={"table": "army samples"},
        fingerprints=lambda: {"table": "now"},
        keeps_record=True,
        building_in=work,
        on_unfinished_work=lambda found: Decision(
            Action.RESUME, f"goes on from {len(list(found.glob('page-*')))} pages"
        ),
        required_files=lambda _played: [needed],
        measured=Measured(sources=("the test",), size_gb=Fixed(0.001)),
    )
    listed = plan.chain
    monkeypatch.setattr(plan, "chain", lambda args, sample: [*listed(args, sample), step])
    work.mkdir(parents=True)
    (work / MARKER).write_text(json.dumps({"inputs": {"table": "now"}}))
    (work / "page-1").write_bytes(b"x")
    written = []

    def disks(writes, host):
        written.extend(writes)
        return []

    monkeypatch.setattr(plan.checks, "disks", disks)
    made = plan.make_plan(args)
    assert made.decisions["made up table"] == Decision(Action.RESUME, "goes on from 1 pages")
    failed = [(check.subject, check.problem) for check in made.checks if check.failed]
    assert failed == [("made up table input", f"{needed} is missing")]
    assert [write.target for write in written if write.step == "made up table"] == [work]
    step = dataclasses.replace(
        step, in_the_way_after_record=lambda decision, decisions: "pages of another kind"
    )
    assert plan.make_plan(args).decisions["made up table"] == Decision(
        Action.REFUSE, "pages of another kind"
    )


def test_a_first_build_runs_every_step_in_the_order_of_the_chain(
    data, commands, made_up_step, monkeypatch
):
    args, _, _ = data
    others = run.execute

    def execute(command):
        if command[3] != "made-up":
            return others(command)
        commands.append(command[3:])
        made_up_step.output.mkdir(exist_ok=True)
        (made_up_step.output / "made.parquet").write_bytes(b"x")
        return 0

    monkeypatch.setattr(run, "execute", execute)
    assert running(args) == 0
    assert [command[0] for command in commands] == ["context", "made-up", "clean-games"]
    assert (made_up_step.output / steps.RECORD).is_file()
    assert (clean.dataset_dir() / steps.RECORD).is_file()


def test_a_command_between_the_rebuilds_steps_is_refused(built, made_up_step, monkeypatch):
    args, _, _ = built
    listed = plan.chain

    def chain(args, sample):
        found = [step for step in listed(args, sample) if step.name != "made up"]
        step = dataclasses.replace(
            next(step for step in listed(args, sample) if step.name == "made up"),
            after=("decisions",),
        )
        return [*found[:2], step, *found[2:]]

    monkeypatch.setattr(plan, "chain", chain)
    with pytest.raises(ValueError, match="policy is a step of the rebuild apart"):
        run.run_steps(args, run.cache.Progress(), data_dir(), plan.make_plan(args))


def test_a_step_named_as_the_rebuilds_task_is_refused(built, made_up_step, monkeypatch):
    args, _, _ = built
    listed = plan.chain

    def chain(args, sample):
        return [
            dataclasses.replace(step, name="tables and samples") if step is made_up_step else step
            for step in listed(args, sample)
        ]

    monkeypatch.setattr(plan, "chain", chain)
    with pytest.raises(ValueError, match="tables and samples is a task named tables_and_samples"):
        run.run_steps(args, run.cache.Progress(), data_dir(), plan.make_plan(args))


def test_an_earlier_rebuild_keeps_the_steps_before_it_from_running(queued, commands, capsys):
    args = queued
    make_clean_games_out_of_date()
    queue = JobQueue(default_root())
    queue.add([Job(id="1-earlier", name="workflow-rebuild-t", command="true", commit="old")])
    assert running(args, in_place=False) == 1
    assert "1-earlier of an earlier run has not ended, and the steps" in capsys.readouterr().out
    assert commands == []


def test_an_earlier_comparison_keeps_a_run_here_from_building(queued, commands, capsys):
    """A comparison job outlives the run that queued it and reads the tables a build here
    would replace."""
    args = queued
    make_clean_games_out_of_date()
    queue = JobQueue(default_root())
    queue.add([Job(id="1-earlier", name="workflow-compare-t", command="true", commit="abc123")])
    assert running(args) == 1
    assert "1-earlier of an earlier run has not ended, and the steps" in capsys.readouterr().out
    assert commands == []
