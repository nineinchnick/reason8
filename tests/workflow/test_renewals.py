"""Tests for renewing records instead of building again (`reason8.workflow.renewals`): a
uv.lock that only gained packages makes the plan say the run renews the records that hold
it and those after them, and the run renews them and builds nothing; any other change
builds as before."""

import json
import subprocess

import pytest

from reason8.context import rebuild
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import MARKER, fingerprint, read_record, staged
from reason8.openings import clean_games_step
from reason8.paths import data_dir
from reason8.workflow import cache, lock_changes, plan, renewals, steps
from reason8.workflow.records import Action
from reason8.workflow.steps import NotTheSame, Step
from tests.workflow.test_run import commands, running  # noqa: F401  (a fixture)

#: A lock file as uv writes it: a package, the project's own entry and another editable
#: package.
LOCK = """version = 1

[[package]]
name = "polars"
version = "1.0.0"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "reason8"
version = "0.1.0"
source = { editable = "." }
dependencies = [
    { name = "polars" },
]

[package.metadata]
requires-dist = [{ name = "polars", specifier = ">=1" }]

[[package]]
name = "tools"
version = "0.1.0"
source = { editable = "tools" }
"""
#: The steps of a default build with records, in the order of the chain.
STEPS = ("clean games", "decisions", "policy", "policy samples", "army")


@pytest.fixture
def stored(data, monkeypatch, tmp_path):
    """The tiny data directory with every step built and recorded, and a repository whose
    committed uv.lock (`LOCK`) is the one the records hold."""
    args, paths, calls = data
    repository = tmp_path / "repository"
    repository.mkdir()
    (repository / "uv.lock").write_text(LOCK)
    for command in (["init", "-q"], ["add", "uv.lock"], ["commit", "-q", "-m", "lock"]):
        git(repository, *command)
    original = rebuild.decision_inputs

    def with_this_lock(*given):
        lock = fingerprint([repository / "uv.lock"], contents=True, base=repository)
        return {**original(*given), "dependencies": lock}

    monkeypatch.setattr(rebuild, "decision_inputs", with_this_lock)
    monkeypatch.setattr(clean_games_step, "REPO_ROOT", repository)
    monkeypatch.setattr(lock_changes, "REPO_ROOT", repository)
    assert rebuild.run(args) == 0
    calls.clear()
    clean_games = clean_games_step.declared(args.state_dir, decision_table.state_dir())
    steps.remember(clean_games.output, steps.fingerprints_of(clean_games))
    outputs = {"clean games": clean_games.output, **paths}
    return args, outputs, repository, calls


def git(repository, *command):
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *command],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def record_path(outputs, step):
    return outputs[step] / (steps.RECORD if step == "clean games" else MARKER)


def records(outputs):
    return {step: record_path(outputs, step).read_bytes() for step in STEPS}


def add_package(repository, name="doit", version="0.37.0"):
    lock = repository / "uv.lock"
    text = lock.read_text().replace(
        '    { name = "polars" },', f'    {{ name = "{name}" }},\n    {{ name = "polars" }},'
    )
    lock.write_text(text + f'\n[[package]]\nname = "{name}"\nversion = "{version}"\n')


def actions(args):
    return {step: plan.make_plan(args).decisions[step].action for step in STEPS}


def files_of(directory):
    plan_cache = cache.directory()
    return {
        path: path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not path.is_relative_to(plan_cache)
    }


def test_a_lock_that_only_gained_a_package_is_renewed_and_nothing_is_built(
    stored,
    commands,  # noqa: F811
    capsys,
):
    args, outputs, repository, calls = stored
    add_package(repository)
    before = files_of(data_dir())
    made = plan.make_plan(args)
    assert files_of(data_dir()) == before
    assert {step: made.decisions[step].action for step in STEPS} == dict.fromkeys(
        STEPS, Action.RENEW
    )
    shown = plan.render(made, seconds=0)
    assert shown.count("dependencies changed, but uv.lock only gained doit since") == 2
    assert (
        "policy table" in shown
        and "decisions is the decision table's record, renewed first" in (shown)
    )
    assert shown.count("the run renews the record and rebuilds nothing") == 5
    assert not made.nothing_to_do
    assert running(args) == 0
    out = capsys.readouterr().out
    assert out.count(": record renewed") == 5
    assert out.rstrip().endswith("nothing to do")
    assert commands == [] and not calls
    renewed = records(outputs)
    assert all(renewed[step] != before[record_path(outputs, step)] for step in STEPS)
    assert running(args) == 0
    out = capsys.readouterr().out
    assert "record renewed" not in out and out.rstrip().endswith("nothing to do")
    assert commands == [] and not calls
    assert records(outputs) == renewed


def test_a_changed_package_entry_still_builds(stored, commands, capsys):  # noqa: F811
    args, outputs, repository, calls = stored
    lock = repository / "uv.lock"
    lock.write_text(lock.read_text().replace('version = "1.0.0"', 'version = "1.0.1"'))
    made = plan.make_plan(args)
    assert made.decisions["decisions"].action is Action.RUN
    assert made.decisions["decisions"].reason.startswith(
        "changed rebuild inputs (dependencies): builds in .replacing/"
    )
    assert made.decisions["clean games"].action is Action.RUN
    assert not any(made.decisions[step].action is Action.RENEW for step in STEPS)
    shown = plan.render(made, seconds=0)
    assert shown.count("not renewed: dependencies changed: uv.lock: polars is locked") == 2
    before = records(outputs)
    assert running(args) == 0
    assert "record renewed" not in capsys.readouterr().out
    assert ["context", "rebuild"] in [command[:2] for command in commands]
    assert staged(outputs["decisions"]) in calls
    after = records(outputs)
    assert all(after[step] != before[step] for step in STEPS)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            lambda lock: lock + '\n[[package]]\nname = "polars"\nversion = "1.0.1"\n',
            "polars is locked otherwise, now as 1.0.0, 1.0.1",
        ),
        (
            lambda lock: (
                lock[: lock.index("[[package]]")]
                + lock[lock.index('[[package]]\nname = "reason8"') :]
            ),
            "polars was removed",
        ),
        (lambda lock: "version = 1\n", "the project's own entry was removed"),
        (lambda lock: lock.replace("version = 1\n", "version = 2\n", 1), "its version changed"),
        (
            lambda lock: lock.replace('    { name = "polars" },\n', ""),
            "the project, dependencies: {'name': 'polars'} was removed or changed",
        ),
        (
            lambda lock: lock.replace(
                '{ name = "polars" },', '{ name = "polars", marker = "os_name == \'nt\'" },'
            ),
            "the project, dependencies: {'name': 'polars'} was removed or changed",
        ),
        (
            lambda lock: lock.replace('specifier = ">=1"', 'specifier = ">=2"'),
            "the project, metadata, requires-dist: {'name': 'polars', 'specifier': '>=1'}",
        ),
        (
            lambda lock: lock.replace(
                'version = "0.1.0"\nsource = { editable = "tools" }',
                'version = "0.2.0"\nsource = { editable = "tools" }',
            ),
            "tools is locked otherwise, now as 0.2.0",
        ),
        (lambda lock: "version = [", "uv.lock cannot be read"),
    ],
    ids=[
        "a second version",
        "a removal",
        "the project's removal",
        "the lock's own field",
        "a dependency of the project",
        "a marker of the project's dependency",
        "a requirement of the project",
        "another editable package",
        "a lock that cannot be parsed",
    ],
)
def test_a_lock_that_did_more_than_gain_packages_is_not_renewed(stored, change, problem):
    args, _, repository, _ = stored
    lock = repository / "uv.lock"
    lock.write_text(change(lock.read_text()))
    made = plan.make_plan(args)
    assert made.decisions["decisions"].action is Action.RUN
    assert problem in made.notes["decisions"]
    assert problem in made.notes["clean games"]


def test_the_records_lock_is_found_in_git_by_its_fingerprint(stored):
    _, _, repository, _ = stored
    recorded = fingerprint([repository / "uv.lock"], contents=True, base=repository)
    first = git(repository, "rev-parse", "HEAD")
    add_package(repository)
    git(repository, "commit", "-q", "-am", "doit")
    assert git(repository, "rev-parse", "HEAD") != first
    assert lock_changes._earlier_lock(recorded) == (first, LOCK)
    (repository / "uv.lock").write_text(LOCK + "\n# not committed\n")
    with pytest.raises(NotTheSame, match="no commit holds the lock file"):
        lock_changes._earlier_lock(
            fingerprint([repository / "uv.lock"], contents=True, base=repository)
        )


def test_a_lock_edited_while_it_was_read_is_not_renewed(stored, monkeypatch):
    args, _, repository, _ = stored
    add_package(repository)
    look_up = lock_changes._earlier_lock

    def then_edited(recorded):
        found = look_up(recorded)
        lock = repository / "uv.lock"
        lock.write_text(lock.read_text().replace('version = "1.0.0"', 'version = "2.0.0"'))
        return found

    monkeypatch.setattr(lock_changes, "_earlier_lock", then_edited)
    made = plan.make_plan(args)
    # clean games, first in the chain, took the lock's fingerprint before the edit
    assert "uv.lock changed while it was read: plan again" in made.notes["clean games"]
    assert made.decisions["clean games"].action is Action.RUN
    assert made.decisions["decisions"].action is Action.RUN


@pytest.mark.parametrize("change", ["state", "sample"])
def test_another_changed_input_is_not_renewed(stored, monkeypatch, change):
    args, _, repository, _ = stored
    add_package(repository)
    original = rebuild.decision_inputs
    monkeypatch.setattr(
        rebuild,
        "decision_inputs",
        lambda *given: {**original(*given), change: original(*given)[change] + "-changed"},
    )
    made = plan.make_plan(args)
    # another sample is refused, any other change builds beside the old table
    expected = Action.REFUSE if change == "sample" else Action.RUN
    assert made.decisions["decisions"].action is expected
    assert made.decisions["clean games"].action is Action.RENEW
    assert made.notes["decisions"].startswith("dependencies changed, but uv.lock only gained doit")
    assert made.notes["decisions"].endswith(f"not renewed, as {change} changed too")


def test_changed_files_are_not_renewed(stored):
    args, outputs, repository, _ = stored
    add_package(repository)
    (outputs["decisions"] / "games.parquet").write_bytes(b"other")
    made = plan.make_plan(args)
    assert made.decisions["decisions"].reason.startswith("changed rebuild inputs (dependencies):")
    assert made.decisions["clean games"].action is Action.RENEW


def test_a_record_beside_an_unfinished_build_is_not_renewed(stored):
    args, outputs, repository, _ = stored
    add_package(repository)
    (outputs["policy"].with_name(outputs["policy"].name + ".building")).mkdir()
    made = plan.make_plan(args)
    assert made.decisions["decisions"].action is Action.RENEW
    assert made.decisions["policy"].action is not Action.RENEW


def test_a_record_with_other_previous_records_is_not_renewed(stored):
    args, outputs, repository, _ = stored
    marker = outputs["decisions"] / MARKER
    record = json.loads(marker.read_text())
    marker.write_text(json.dumps({**record, "previous": "one"}))
    add_package(repository)
    assert actions(args)["decisions"] is Action.RUN


def test_a_missing_clean_games_record_builds_clean_games_and_renews_the_rest(stored):
    args, outputs, repository, _ = stored
    record_path(outputs, "clean games").unlink()
    add_package(repository)
    assert actions(args) == {
        "clean games": Action.RUN,
        **dict.fromkeys(STEPS[1:], Action.RENEW),
    }


def test_renewing_stopped_after_a_step_goes_on_from_the_records(stored, monkeypatch, capsys):
    """A later record counts as renewed by what the earlier one keeps of the record it
    replaced, not by what the plan foresaw."""
    args, outputs, repository, _ = stored
    add_package(repository)
    write = renewals.renew
    written = []

    def stopped_after_two(step, inputs):
        if len(written) == 2:
            raise KeyboardInterrupt
        written.append(step.name)
        write(step, inputs)

    monkeypatch.setattr(renewals, "renew", stopped_after_two)
    with pytest.raises(KeyboardInterrupt):
        running(args)
    assert written == ["clean games", "decisions"]
    made = plan.make_plan(args)
    assert made.decisions["decisions"].action is Action.REUSE
    assert made.decisions["policy"].reason.startswith(
        "decisions is the decision table's record, renewed;"
    )
    monkeypatch.setattr(renewals, "renew", write)
    capsys.readouterr()
    assert running(args) == 0
    assert capsys.readouterr().out.count(": record renewed") == 3


def test_a_step_that_reads_two_renewed_records_is_renewed_with_them(stored, monkeypatch, capsys):
    """A step declared outside the rebuild, whose inputs of other names than the rebuild's
    hold the records of the army table and its samples."""
    args, outputs, repository, _ = stored
    args.only = "army"
    assert rebuild.run(args) == 0
    sources = {"source": outputs["army samples"] / MARKER, "units": outputs["army"] / MARKER}
    output = data_dir() / "made_up"
    step = Step(
        name="made up",
        command=("made-up",),
        reads={name: (path,) for name, path in sources.items()},
        writes=(output,),
        upstream={"source": "army samples", "units": "army"},
        fingerprints=lambda: {
            name: fingerprint([path], contents=True) for name, path in sources.items()
        },
    )
    listed = plan.chain
    monkeypatch.setattr(plan, "chain", lambda args, sample: [*listed(args, sample), step])
    output.mkdir()
    (output / "made.parquet").write_bytes(b"x")
    steps.remember(output, steps.fingerprints_of(step))
    add_package(repository)
    made = plan.make_plan(args)
    assert made.decisions["made up"].action is Action.RENEW
    assert "source is the army samples's record, renewed first" in made.decisions["made up"].reason
    assert "units is the army table's record, renewed first" in made.decisions["made up"].reason
    assert running(args) == 0
    assert capsys.readouterr().out.count(": record renewed") == 6
    renewed = read_record(output / steps.RECORD)["inputs"]
    assert renewed == {name: fingerprint([path], contents=True) for name, path in sources.items()}
    assert plan.make_plan(args).decisions["made up"].action is Action.REUSE


def test_unfinished_work_after_a_record_to_renew_is_refused_and_nothing_renewed(
    stored,
    commands,  # noqa: F811
):
    """Renewing the decision table's record would make the rebuild refuse the unfinished
    policy table, which was started from the record as it was."""
    args, outputs, repository, calls = stored
    policy = outputs["policy"]
    policy.rename(policy.with_name(policy.name + ".building"))
    assert plan.make_plan(args).decisions["policy"].action is Action.RESUME
    add_package(repository)
    made = plan.make_plan(args)
    assert made.decisions["decisions"].action is Action.RENEW
    assert made.decisions["policy"].action is Action.REFUSE
    assert "made from the decision table's record, which the run would renew" in (
        made.decisions["policy"].reason
    )
    before = {
        step: record_path(outputs, step).read_bytes() for step in ("clean games", "decisions")
    }
    assert running(args) == 1
    assert commands == [] and not calls
    after = {step: record_path(outputs, step).read_bytes() for step in ("clean games", "decisions")}
    assert after == before


def unfinished(output):
    """Leaves of a finished sample folder what a stopped build of it holds."""
    record = read_record(output / MARKER)
    del record["files"]
    (output / MARKER).write_text(json.dumps(record))
    (output / "manifest.json").unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("only", "step", "made_from"),
    [
        (None, "army samples", "army table"),
        ("policy", "army samples", "army table"),
        ("army", "policy samples", "policy table"),
    ],
)
def test_unfinished_samples_a_run_leaves_out_stop_the_renewal_of_their_table(
    stored,
    commands,  # noqa: F811
    only,
    step,
    made_from,
):
    args, outputs, repository, calls = stored
    args.only = "army"
    assert rebuild.run(args) == 0
    calls.clear()
    unfinished(outputs[step])
    args.only = only
    assert not plan.make_plan(args).failed  # nothing to renew yet

    add_package(repository)
    before = records(outputs)
    made = plan.make_plan(args)

    (stopped,) = [check for check in made.checks if check.failed]
    assert stopped.subject == step
    assert f"unfinished work made from the {made_from}'s record" in stopped.problem
    assert running(args) == 1
    assert records(outputs) == before
    assert commands == [] and not calls


def test_a_table_left_out_and_built_halfway_stops_the_renewal_before_it(stored):
    args, outputs, repository, _ = stored
    army = outputs["army"]
    army.rename(army.with_name(army.name + ".building"))
    args.only = "policy"
    add_package(repository)
    (stopped,) = [check for check in plan.make_plan(args).checks if check.failed]
    assert stopped.subject == "army table"
    assert "unfinished work made from the policy table's record" in stopped.problem


def test_unfinished_samples_of_an_earlier_table_do_not_stop_a_renewal(stored, capsys):
    """Nothing can go on with them already, so the renewal loses nothing."""
    args, outputs, repository, _ = stored
    args.only = "army"
    assert rebuild.run(args) == 0
    unfinished(outputs["army samples"])
    marker = outputs["army samples"] / MARKER
    record = read_record(marker)
    record["inputs"]["table"] = "earlier"
    marker.write_text(json.dumps(record))
    args.only = None
    add_package(repository)
    assert running(args) == 0
    assert capsys.readouterr().out.count(": record renewed") == 5


def test_a_record_left_out_of_two_renewals_is_renewed_after_both(
    stored,
    commands,  # noqa: F811
    capsys,
):
    """The army table, left out with --only policy, holds the policy table's record of two
    renewals before: the policy table's record keeps every record it replaced."""
    args, outputs, repository, calls = stored
    args.only = "policy"
    for package in ("doit", "cloudpickle"):
        add_package(repository, name=package)
        assert running(args) == 0
        git(repository, "commit", "-q", "-am", package)
    assert len(read_record(record_path(outputs, "policy"))["previous"]) == 2
    args.only = None
    made = plan.make_plan(args)
    assert made.decisions["army"].action is Action.RENEW
    assert made.decisions["army"].reason.startswith("policy is the policy table's record, renewed;")
    assert running(args) == 0
    assert capsys.readouterr().out.rstrip().endswith("nothing to do")
    assert commands == [] and not calls
