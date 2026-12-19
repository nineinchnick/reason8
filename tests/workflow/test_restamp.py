"""Tests for renewing the rebuild's records (`reason8.workflow.restamp`): a uv.lock that
only gained packages renews the records that hold it and those after them, and any other
change refuses and leaves the records as they were."""

import json
import subprocess

import pytest

from reason8.context import rebuild
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import MARKER, fingerprint, read_record
from reason8.openings import clean_games_step
from reason8.paths import data_dir
from reason8.workflow import plan, restamp, steps
from reason8.workflow import run as building
from reason8.workflow.records import Action
from reason8.workflow.steps import Step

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
#: The steps with records, in the order restamp goes through them.
STEPS = ("clean games", "decisions", "policy", "policy samples", "army", "army samples")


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
    monkeypatch.setattr(restamp, "REPO_ROOT", repository)
    assert rebuild.run(args) == 0
    calls.clear()
    clean_games = clean_games_step.declared(args.state_dir, decision_table.state_dir())
    steps.remember(clean_games.output, steps.fingerprints_of(clean_games))
    args.dry_run = False
    outputs = {"clean games": clean_games.output, **paths}
    return args, outputs, repository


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


def test_a_lock_file_that_only_gains_a_package_renews_every_record(stored, capsys):
    args, outputs, repository = stored
    add_package(repository)
    made = plan.make_plan(args)
    assert made.decisions["decisions"].builds and made.decisions["clean games"].builds
    before = records(outputs)
    assert restamp.run(args) == 0
    out = capsys.readouterr().out
    assert out.count("changed inputs (dependencies)") == 2
    assert "this one adds doit and locks every earlier package as it was" in out
    for title in ("policy table", "policy samples", "army table", "army samples"):
        assert f"{title}: changed inputs" in out
    assert out.count("  renewed ") == 6
    after = records(outputs)
    assert all(after[step] != before[step] for step in STEPS)
    made = plan.make_plan(args)
    assert not any(made.decisions[step].builds for step in STEPS)


def test_a_dry_run_says_what_it_would_renew_and_writes_nothing(stored, capsys):
    args, outputs, repository = stored
    add_package(repository)
    args.dry_run = True
    lock = data_dir() / building.DOIT_AREA / "lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.touch()
    before = files_of(data_dir())
    assert restamp.run(args) == 0
    out = capsys.readouterr().out
    assert out.count("  would renew ") == 6 and "  renewed " not in out
    assert files_of(data_dir()) == before
    args.dry_run = False
    assert restamp.run(args) == 0
    assert capsys.readouterr().out.count("  renewed ") == 6


def test_a_step_that_reads_a_renewed_record_is_renewed_by_its_own_input(
    stored, monkeypatch, capsys
):
    """A step declared outside restamp, whose inputs of other names than the rebuild's
    hold the records of the army table and its samples, is renewed with them, dry and for
    real."""
    args, outputs, repository = stored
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
    args.dry_run = True
    assert restamp.run(args) == 0
    out = capsys.readouterr().out
    assert "made up: changed inputs (source, units)" in out
    assert out.count("  would renew ") == 7
    args.dry_run = False
    before = (output / steps.RECORD).read_bytes()
    assert restamp.run(args) == 0
    out = capsys.readouterr().out
    assert "  source: the army samples's record, renewed for uv.lock alone" in out
    assert "  units: the army table's record, renewed for uv.lock alone" in out
    assert out.count("  renewed ") == 7
    assert (output / steps.RECORD).read_bytes() != before
    renewed = read_record(output / steps.RECORD)["inputs"]
    assert renewed == {name: fingerprint([path], contents=True) for name, path in sources.items()}
    assert plan.make_plan(args).decisions["made up"].action is Action.REUSE


def files_of(directory):
    return {path: path.read_bytes() for path in sorted(directory.rglob("*")) if path.is_file()}


def test_a_dry_run_refuses_what_a_run_that_writes_refuses(stored, capsys):
    args, outputs, repository = stored
    marker = outputs["decisions"] / MARKER
    marker.write_text(marker.read_text().replace('"files"', '"files" ', 1))
    add_package(repository)
    for dry_run in (True, False):
        args.dry_run = dry_run
        before = records(outputs)
        assert restamp.run(args) == 1
        assert "refused: policy table: changed inputs (decisions)" in capsys.readouterr().out
        if dry_run:
            assert records(outputs) == before


def test_a_lock_file_edited_while_restamp_read_it_is_refused(stored, monkeypatch, capsys):
    args, outputs, repository = stored
    add_package(repository)
    look_up = restamp._earlier_lock

    def then_edited(recorded):
        found = look_up(recorded)
        lock = repository / "uv.lock"
        lock.write_text(lock.read_text().replace('version = "1.0.0"', 'version = "2.0.0"'))
        return found

    monkeypatch.setattr(restamp, "_earlier_lock", then_edited)
    before = records(outputs)
    assert restamp.run(args) == 1
    assert "uv.lock changed while restamp read it" in capsys.readouterr().out
    assert records(outputs) == before


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (lambda record: record["inputs"].pop("dependencies"), "the record holds no fingerprint"),
        (lambda record: record.update(previous="one"), "not a list of fingerprints"),
    ],
    ids=["no lock fingerprint", "previous records"],
)
def test_a_record_of_another_shape_is_refused(stored, capsys, damage, problem):
    args, outputs, repository = stored
    marker = outputs["decisions"] / MARKER
    record = json.loads(marker.read_text())
    damage(record)
    marker.write_text(json.dumps(record))
    add_package(repository)
    assert restamp.run(args) == 1
    assert problem in capsys.readouterr().out


def test_a_lock_file_that_cannot_be_parsed_is_refused(stored, capsys):
    args, outputs, repository = stored
    (repository / "uv.lock").write_text("version = [")
    assert restamp.run(args) == 1
    assert "refused: uv.lock cannot be read" in capsys.readouterr().out


def test_a_second_restamp_has_nothing_to_renew(stored, capsys):
    args, outputs, repository = stored
    add_package(repository)
    assert restamp.run(args) == 0
    before = records(outputs)
    assert restamp.run(args) == 0
    assert records(outputs) == before
    assert capsys.readouterr().out.count("its record matches, nothing to renew") == 6


def test_a_restamp_stopped_after_a_step_goes_on_from_there(stored, monkeypatch, capsys):
    args, outputs, repository = stored
    add_package(repository)
    write = restamp._renew
    written = []

    def stopped_after_two(path, inputs, record, previous):
        if len(written) == 2:
            raise KeyboardInterrupt
        written.append(path)
        write(path, inputs, record, previous)

    monkeypatch.setattr(restamp, "_renew", stopped_after_two)
    with pytest.raises(KeyboardInterrupt):
        restamp.run(args)
    monkeypatch.setattr(restamp, "_renew", write)
    args.dry_run = True
    assert restamp.run(args) == 0
    assert capsys.readouterr().out.count("  would renew ") == 4
    args.dry_run = False
    assert restamp.run(args) == 0
    assert capsys.readouterr().out.count("  renewed ") == 4
    assert not any(plan.make_plan(args).decisions[step].builds for step in STEPS)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda lock: lock.replace('version = "1.0.0"', 'version = "1.0.1"'), "polars is locked"),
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
    ],
    ids=[
        "a version",
        "a second version",
        "a removal",
        "the project's removal",
        "the lock's own field",
        "a dependency of the project",
        "a marker of the project's dependency",
        "a requirement of the project",
        "another editable package",
    ],
)
def test_a_lock_file_that_did_more_than_gain_packages_is_refused(stored, capsys, change, problem):
    args, outputs, repository = stored
    lock = repository / "uv.lock"
    lock.write_text(change(lock.read_text()))
    before = records(outputs)
    assert restamp.run(args) == 1
    assert f"refused: uv.lock: {problem}" in capsys.readouterr().out
    assert records(outputs) == before


def test_the_records_lock_file_is_found_in_git_by_its_fingerprint(stored):
    _, _, repository = stored
    recorded = fingerprint([repository / "uv.lock"], contents=True, base=repository)
    first = git(repository, "rev-parse", "HEAD")
    add_package(repository)
    git(repository, "commit", "-q", "-am", "doit")
    assert git(repository, "rev-parse", "HEAD") != first
    commit, text = restamp._earlier_lock(recorded)
    assert (commit, text) == (first, LOCK)
    (repository / "uv.lock").write_text(LOCK + "\n# not committed\n")
    with pytest.raises(restamp.Refused, match="no commit holds the lock file"):
        restamp._earlier_lock(fingerprint([repository / "uv.lock"], contents=True, base=repository))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("code", "decision table: changed inputs (code)"),
        ("state", "decision table: changed inputs (state)"),
        ("sample", "decision table: changed inputs (sample)"),
    ],
)
def test_any_other_change_is_refused(stored, monkeypatch, capsys, change, reason):
    args, outputs, repository = stored
    add_package(repository)
    original = rebuild.decision_inputs
    monkeypatch.setattr(
        rebuild,
        "decision_inputs",
        lambda *given: {**original(*given), change: original(*given)[change] + "-changed"},
    )
    before = records(outputs)
    assert restamp.run(args) == 1
    out = capsys.readouterr().out
    assert f"refused: {reason}; only a uv.lock that gained packages is renewed" in out
    after = records(outputs)
    assert after["decisions"] == before["decisions"]
    assert {step: after[step] for step in STEPS[2:]} == {step: before[step] for step in STEPS[2:]}


def test_a_record_a_rebuild_rewrote_is_not_taken_for_a_renewed_one(stored, capsys):
    args, outputs, _ = stored
    marker = outputs["decisions"] / MARKER
    marker.write_text(marker.read_text().replace('"files"', '"files" ', 1))
    before = records(outputs)
    assert restamp.run(args) == 1
    assert "refused: policy table: changed inputs (decisions)" in capsys.readouterr().out
    assert records(outputs) == before


def test_changed_files_are_refused(stored, capsys):
    args, outputs, repository = stored
    add_package(repository)
    (outputs["decisions"] / "games.parquet").write_bytes(b"other")
    assert restamp.run(args) == 1
    assert "its files changed since its record was written" in capsys.readouterr().out


def test_a_record_beside_an_unfinished_build_is_refused(stored, capsys):
    args, outputs, repository = stored
    add_package(repository)
    building = outputs["policy"].with_name(outputs["policy"].name + ".building")
    building.mkdir()
    assert restamp.run(args) == 1
    assert f"a build of it is unfinished in {building}" in capsys.readouterr().out


def test_a_missing_clean_games_record_is_left_to_the_plan(stored, capsys):
    args, outputs, repository = stored
    record_path(outputs, "clean games").unlink()
    add_package(repository)
    assert restamp.run(args) == 0
    out = capsys.readouterr().out
    assert "clean games: no record yet, which the plan builds" in out
    assert out.count("  renewed ") == 5


def test_a_sample_that_cannot_be_read_is_refused(stored, tmp_path, capsys):
    args, _, _ = stored
    args.sample = tmp_path / "no sample.parquet"
    assert restamp.run(args) == 1
    assert "refused: the sample of games cannot be read" in capsys.readouterr().out


def test_an_input_that_cannot_be_read_is_refused(stored, monkeypatch, capsys):
    args, outputs, _ = stored

    def missing(*given):
        raise FileNotFoundError("the game packages' pool")

    monkeypatch.setattr(rebuild, "decision_inputs", missing)
    before = records(outputs)
    assert restamp.run(args) == 1
    assert "refused: decision table: an input cannot be read: the game packages' pool" in (
        capsys.readouterr().out
    )
    assert records(outputs) == before


def test_it_refuses_while_a_run_holds_the_lock(stored, capsys):
    args, _, _ = stored
    (data_dir() / building.DOIT_AREA).mkdir(parents=True, exist_ok=True)
    with building.only_run(data_dir() / building.DOIT_AREA / "lock") as held:
        assert held
        assert restamp.run(args) == 1
    assert "still runs" in capsys.readouterr().out
