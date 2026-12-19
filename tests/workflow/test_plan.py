"""Tests for the plan of a build (`reason8.workflow.plan`), on tiny data directories made by
the rebuild's own steps with their builders replaced (`tests.context.test_rebuild`)."""

import argparse
import dataclasses
import json
import os
import shutil
from collections import namedtuple

import polars as pl
import pytest

from reason8.context import rebuild, rebuild_cache
from reason8.headless import tables as state_tables
from reason8.replays import tables as replay_tables
from reason8.workflow import cache, checks, plan, rebuild_steps
from reason8.workflow.records import Action
from tests import synthetic
from tests.workflow.conftest import build, write_state

Usage = namedtuple("Usage", "total used free")
GB = 1024**3


def actions(made: plan.Plan) -> dict[str, Action]:
    return {step: made.decisions[step].action for step in rebuild.PEAK_GB}


def failures(made: plan.Plan) -> list[str]:
    return [f"{check.subject}: {check.problem}" for check in made.checks if check.failed]


def test_a_finished_build_has_nothing_to_do(built, capsys):
    args, _, calls = built
    assert plan.run(args) == 0
    assert capsys.readouterr().out.rstrip().endswith("nothing to do")
    assert set(actions(plan.make_plan(args)).values()) == {Action.REUSE}
    assert not calls


def numbered_earlier(tmp_path, unit_types=("armcom",)):
    """An earlier folder of policy samples, with only the manifest a numbered build reads."""
    earlier = tmp_path / "cache" / "policy_samples_v6-earlier"
    earlier.mkdir(parents=True, exist_ok=True)
    inputs = {"roles": ["builder"], "unit_types": list(unit_types), "extractors": ["armmex"]}
    (earlier / "manifest.json").write_text(json.dumps({"inputs": inputs}))
    return earlier


def test_a_build_numbered_as_an_earlier_folder_has_nothing_to_do(data, tmp_path, capsys):
    args, _, calls = data
    args.numbering_from = numbered_earlier(tmp_path)
    build(args)
    calls.clear()
    assert plan.run(args) == 0
    assert capsys.readouterr().out.rstrip().endswith("nothing to do")
    assert not calls
    made = plan.make_plan(args)
    (rebuilt,) = {step.command for step in made.steps if step.keeps_record}
    assert f"--numbering-from={args.numbering_from}" in rebuilt


def test_a_changed_earlier_folder_refuses_the_tables_numbered_as_it(data, tmp_path):
    args, paths, _ = data
    args.numbering_from = numbered_earlier(tmp_path)
    build(args)
    numbered_earlier(tmp_path, unit_types=("armcom", "armck"))
    made = plan.make_plan(args)
    assert "changed rebuild inputs (numbering)" in made.decisions["decisions"].reason
    assert made.decisions["policy"].action is Action.REFUSE
    with pytest.raises(ValueError, match=r"changed rebuild inputs \(numbering\)"):
        rebuild.run(args)


def test_a_missing_earlier_folder_is_named_and_builds_once_it_is_there(data, tmp_path):
    args, paths, _ = data
    args.numbering_from = tmp_path / "cache" / "policy_samples_v6-earlier"
    made = plan.make_plan(args)
    assert made.failed
    assert str(args.numbering_from / "manifest.json") in plan.render(made, seconds=0)
    with pytest.raises(FileNotFoundError, match="no manifest.json of an earlier sample folder"):
        rebuild.run(args)
    assert not paths["decisions"].exists()
    numbered_earlier(tmp_path)
    build(args)


@pytest.mark.parametrize("numbered_first", [True, False], ids=["then without", "then with"])
def test_plan_and_rebuild_agree_when_the_numbering_is_added_or_dropped(
    data, tmp_path, numbered_first
):
    args, _, _ = data
    earlier = numbered_earlier(tmp_path)
    args.numbering_from = earlier if numbered_first else None
    build(args)
    args.numbering_from = None if numbered_first else earlier
    made = plan.make_plan(args)
    assert "changed rebuild inputs (numbering)" in made.decisions["decisions"].reason
    with pytest.raises(ValueError, match=r"changed rebuild inputs \(numbering\)"):
        rebuild.run(args)


def test_the_plan_writes_nothing_but_its_cache(data, tmp_path, capsys):
    args, _, _ = data
    kept = cache.directory()

    def listing():
        return sorted(
            (path, path.stat().st_mtime_ns)
            for path in tmp_path.rglob("*")
            if path.is_file() and not path.is_relative_to(kept)
        ) + sorted(
            path
            for path in tmp_path.rglob("*")
            if path.is_dir() and path != kept.parent and not path.is_relative_to(kept)
        )

    before = listing()
    assert plan.run(args) == 0
    assert "ready to run" in capsys.readouterr().out
    assert listing() == before
    assert sorted(path.name for path in kept.iterdir()) == [
        cache.GAME_STATES_FILE,
        cache.REPLAY_DAYS_FILE,
        cache.UNIT_FILES_FILE,
    ]


@pytest.mark.parametrize(
    ("dependency", "step", "after"),
    [
        ("state-v8/date=unknown/game.events.parquet", "decisions", "policy"),
        ("state-v8/date=unknown/game.visibility.parquet", "policy", "army"),
        ("state-v8/date=unknown/game.damage.parquet", "army", "army samples"),
    ],
)
def test_a_changed_input_refuses_its_step_and_runs_what_follows(
    built, tmp_path, dependency, step, after
):
    args, paths, _ = built
    os.utime(tmp_path / dependency, ns=(1, 1))
    made = plan.make_plan(args)
    assert made.decisions[step].action is Action.REFUSE
    assert "changed rebuild inputs (state)" in made.decisions[step].reason
    assert made.decisions[after].action is Action.REFUSE
    assert "made from the earlier" in made.decisions[after].reason
    assert made.failed
    # what the plan says is what the rebuild does
    with pytest.raises(ValueError, match=rf"{paths[step].name}.*changed rebuild inputs \(state\)"):
        rebuild.run(args)


@pytest.mark.parametrize(
    ("table", "army"),
    [
        ("queues", Action.REUSE),
        ("hits", Action.REFUSE),  # the army table reads the hits too
    ],
)
def test_a_changed_queue_or_hit_table_refuses_the_policy_samples(built, tmp_path, table, army):
    args, paths, _ = built
    os.utime(tmp_path / f"state-v8/date=unknown/game.{table}.parquet", ns=(1, 1))
    made = plan.make_plan(args)
    assert "changed rebuild inputs (state)" in made.decisions["policy samples"].reason
    assert actions(made) == {
        "decisions": Action.REUSE,
        "policy": Action.REUSE,
        "policy samples": Action.REFUSE,
        "army": army,
        "army samples": army,
    }
    with pytest.raises(ValueError, match=r"changed rebuild inputs \(state\)"):
        rebuild.run(args)


def test_a_moved_step_runs_again_with_everything_after_it(built, tmp_path):
    args, paths, _ = built
    paths["army"].rename(tmp_path / "old-army")
    paths["army samples"].rename(tmp_path / "old-army-samples")
    made = plan.make_plan(args)
    assert actions(made) == {
        "decisions": Action.REUSE,
        "policy": Action.REUSE,
        "policy samples": Action.REUSE,
        "army": Action.RUN,
        "army samples": Action.RUN,
    }
    assert not made.failed
    assert list(made.estimates) == ["army", "army samples"]


def test_changed_output_files_are_refused(built):
    args, paths, _ = built
    (paths["policy"] / "games.parquet").unlink()
    made = plan.make_plan(args)
    assert made.decisions["policy"].action is Action.REFUSE
    assert made.decisions["policy"].reason == "missing or changed output files"


def test_a_leftover_attempt_resumes_only_when_its_record_matches(built, tmp_path):
    args, paths, _ = built
    work = paths["policy"].with_name(paths["policy"].name + ".building")
    paths["policy"].rename(work)
    record = rebuild_cache.read_record(work / rebuild_cache.MARKER)
    rebuild_cache.write_record(work / rebuild_cache.MARKER, {"inputs": record["inputs"]})
    made = plan.make_plan(args)
    assert made.decisions["policy"].action is Action.RESUME
    # the army table finished from the earlier policy table is in the way
    assert made.decisions["army"].action is Action.REFUSE

    changed = {**record["inputs"], "code": "earlier"}
    rebuild_cache.write_record(work / rebuild_cache.MARKER, {"inputs": changed})
    made = plan.make_plan(args)
    assert made.decisions["policy"].action is Action.REFUSE
    assert made.decisions["policy"].reason == (
        f"leftover {work.name}: changed rebuild inputs (code)"
    )


def test_a_changed_chunk_of_a_leftover_attempt_is_refused(built):
    args, paths, _ = built
    work = paths["policy"].with_name(paths["policy"].name + ".building")
    paths["policy"].rename(work)
    record = rebuild_cache.read_record(work / rebuild_cache.MARKER)
    rebuild_cache.write_record(work / rebuild_cache.MARKER, {"inputs": record["inputs"]})
    part = work / "parts" / "part-7-7"
    part.mkdir(parents=True)
    (part / "rows.parquet").touch()
    rebuild_cache.record_chunk(part, destination=part)
    assert plan.make_plan(args).decisions["policy"].action is Action.RESUME
    (part / "rows.parquet").write_text("changed")
    made = plan.make_plan(args)
    assert made.decisions["policy"].action is Action.REFUSE
    assert made.decisions["policy"].reason == "incomplete or changed chunk part-7-7"


def test_unfinished_samples_resume(built):
    args, paths, _ = built
    cache = paths["army samples"]
    record = rebuild_cache.read_record(cache / rebuild_cache.MARKER)
    rebuild_cache.write_record(cache / rebuild_cache.MARKER, {"inputs": record["inputs"]})
    (cache / "manifest.json").unlink()
    made = plan.make_plan(args)
    assert made.decisions["army samples"].action is Action.RESUME
    assert not made.failed


def test_only_policy_leaves_the_army_out(built):
    args, _, _ = built
    args.only = "policy"
    shutil.rmtree(rebuild.names(args.suffix)["army"])
    made = plan.make_plan(args)
    assert made.decisions["army"].action is Action.LEFT_OUT
    assert made.decisions["army samples"].action is Action.LEFT_OUT
    assert made.nothing_to_do


def test_a_game_version_that_is_not_installed_fails(data, tmp_path):
    args, _, _ = data
    assert not failures(plan.make_plan(args))
    write_state(args.state_dir, "other", game="Missing Version")
    games = pl.read_parquet(args.sample)
    extra = games.with_columns(
        match_id=pl.lit(8, games.schema["match_id"]), replay_file_name=pl.lit("other.sdfz")
    )
    pl.concat([games, extra]).write_parquet(args.sample)
    assert failures(plan.make_plan(args)) == [
        f"game versions: not installed under {tmp_path / 'bar'}: 'Missing Version' (1 games)"
    ]


def test_a_game_with_part_of_its_state_fails(data):
    args, _, _ = data
    stem = args.state_dir / "date=unknown" / "game"
    state_tables.table_path(stem, "units").unlink()
    assert failures(plan.make_plan(args)) == ["state table units: missing in 1 re-simulated games"]


def test_a_missing_input_of_a_step_to_run_fails(data, tmp_path):
    args, _, _ = data
    (tmp_path / "bar" / "maps" / "map.sd7").unlink()
    assert failures(plan.make_plan(args)) == [
        f"policy input: {tmp_path / 'bar' / 'maps' / 'map.sd7'} is missing"
    ]


def test_an_output_on_a_disk_that_is_not_mounted_fails(data, tmp_path, monkeypatch):
    args, paths, _ = data
    disk = tmp_path / "other-disk"
    (disk / "samples").mkdir(parents=True)
    paths["policy samples"].parent.mkdir(parents=True, exist_ok=True)
    paths["policy samples"].symlink_to(disk / "samples")
    monkeypatch.setattr(checks, "SEPARATE_DISKS", (disk,))
    mounted = {disk: False}
    real_ismount = os.path.ismount
    monkeypatch.setattr(
        checks.os.path, "ismount", lambda path: mounted.get(path, False) or real_ismount(path)
    )
    assert failures(plan.make_plan(args)) == [
        f"mount {disk}: not mounted, and {paths['policy samples']} lead there"
    ]
    mounted[disk] = True
    assert not failures(plan.make_plan(args))


@pytest.mark.parametrize(("spare_gb", "failed"), [(0.001, False), (-0.001, True)])
def test_a_disk_must_keep_its_floor_through_the_steps_peaks(data, monkeypatch, spare_gb, failed):
    args, _, _ = data
    # one disk: where the tests run, the Linux disk's file on /mnt/c would count as a second
    monkeypatch.setattr(checks, "DISK_FILES", {})
    hosts = checks.Path(plan.default_root() / "hosts.toml")
    hosts.parent.mkdir(parents=True, exist_ok=True)
    floor_path = args.state_dir.parent
    hosts.write_text(f'[hosts.here]\ndisk_floor_gb = {{ "{floor_path}" = 50 }}\n')
    made = plan.make_plan(args)
    one_game = (
        sum(estimate.size_gb for step, estimate in made.estimates.items() if step != "army samples")
        + made.estimates["army samples"].peak_disk_gb
    )
    free_gb = 50 + one_game + spare_gb
    monkeypatch.setattr(checks.shutil, "disk_usage", lambda path: Usage(0, 0, free_gb * GB))
    made = plan.make_plan(args)
    assert made.host == "here"
    (disk,) = [check for check in made.checks if check.subject.startswith("disk")]
    assert disk.failed is failed
    assert "during the army samples" in disk.detail


def test_writes_on_the_linux_disk_count_against_the_drive_of_its_file(tmp_path, monkeypatch):
    linux, drive = tmp_path / "linux", tmp_path / "drive"
    linux.mkdir()
    drive.mkdir()
    real_ismount = os.path.ismount
    monkeypatch.setattr(
        checks.os.path, "ismount", lambda path: path in (linux, drive) or real_ismount(path)
    )
    monkeypatch.setattr(checks, "DISK_FILES", {linux: drive})
    free = {linux: 100 * GB, drive: 30 * GB}
    monkeypatch.setattr(checks.shutil, "disk_usage", lambda path: Usage(0, 0, free[path]))
    host = checks.Host(name="here", disk_floor_gb={str(linux): 50, str(drive): 25})
    writes = [checks.Write(step="table", target=linux / "table", peak_gb=10, size_gb=6)]
    found = {check.subject: check for check in checks.disks(writes, host)}
    assert not found[f"disk {linux}"].failed
    assert found[f"disk {drive}"].failed
    assert found[f"disk {drive}"].detail == (
        "20 GB free at the lowest, during the table; floor 25 GB"
    )


def test_planning_an_interrupted_policy_samples_build_writes_no_marker(built, tmp_path):
    args, paths, _ = built
    cache = paths["policy samples"]
    record = rebuild_cache.read_record(cache / rebuild_cache.MARKER)
    cache.rename(tmp_path / "old-samples")
    # what the rebuild leaves when it stops before it checks the players
    cache.mkdir()
    rebuild_cache.write_record(cache / rebuild_cache.MARKER, {"inputs": record["inputs"]})
    made = plan.make_plan(args)
    assert made.decisions["policy samples"].action is Action.RESUME
    assert sorted(path.name for path in cache.iterdir()) == [rebuild_cache.MARKER]


def test_saved_steps_of_an_earlier_attempt_are_refused(built, tmp_path):
    args, paths, calls = built
    cache = paths["policy samples"]
    cache.rename(tmp_path / "old-samples")
    steps = rebuild.data_dir() / "scratch" / f"{cache.name}-steps"
    steps.mkdir(parents=True)
    (steps / "part-train-000000.parquet").touch()
    made = plan.make_plan(args)
    assert made.decisions["policy samples"].action is Action.REFUSE
    assert str(steps) in made.decisions["policy samples"].reason


def test_changed_players_refuse_the_policy_samples(built):
    args, _, _ = built
    games = pl.read_parquet(args.sample)
    synthetic.write_clean_games(rebuild.clean.dataset_dir(), games, unclean=[7])
    made = plan.make_plan(args)
    assert made.decisions["policy samples"].action is Action.REFUSE
    assert made.decisions["policy samples"].reason == "changed rebuild inputs (selection)"
    with pytest.raises(ValueError, match="selection"):
        rebuild.run(args)


def test_stale_unit_classes_refuse_a_new_army_table(built, tmp_path):
    args, paths, _ = built
    paths["army"].rename(tmp_path / "old-army")
    paths["army samples"].rename(tmp_path / "old-army-samples")
    classes = tmp_path / "answering" / "unit_classes.parquet"
    pl.read_parquet(classes).write_parquet(classes, metadata={"reason8.classes": "earlier"})
    made = plan.make_plan(args)
    assert made.decisions["army"].action is Action.REFUSE
    assert "unit definitions or classification rules changed" in made.decisions["army"].reason
    with pytest.raises(ValueError, match="classification rules changed"):
        rebuild.run(args)


def test_missing_unit_classes_refuse_a_finished_army_table(built, tmp_path):
    args, _, _ = built
    (tmp_path / "answering" / "unit_classes.parquet").unlink()
    made = plan.make_plan(args)
    assert made.decisions["army"].action is Action.REFUSE
    assert "unit_classes.parquet is missing" in made.decisions["army"].reason


def test_army_samples_of_other_targets_are_refused(built):
    args, paths, _ = built
    (paths["army samples"] / rebuild.army_samples.TARGETS_FILE).write_text("all\n")
    record = rebuild_cache.read_record(paths["army samples"] / rebuild_cache.MARKER)
    rebuild_cache.write_record(
        paths["army samples"] / rebuild_cache.MARKER,
        record | {"files": plan.records.output_files(paths["army samples"])},
    )
    made = plan.make_plan(args)
    assert made.decisions["army samples"].action is Action.REFUSE
    assert made.decisions["army samples"].reason == "holds the targets 'all'"


def test_a_file_where_a_step_folder_belongs_is_refused(data):
    args, paths, _ = data
    work = paths["decisions"].with_name(paths["decisions"].name + ".building")
    work.parent.mkdir(parents=True, exist_ok=True)
    work.write_text("")
    made = plan.make_plan(args)
    assert made.decisions["decisions"].action is Action.REFUSE
    assert made.decisions["decisions"].reason == f"{work} is a file, where a folder belongs"


def test_an_army_chunk_with_an_unreadable_file_is_refused(built, tmp_path):
    args, paths, _ = built
    army = paths["army"]
    work = army.with_name(army.name + ".building")
    record = rebuild_cache.read_record(army / rebuild_cache.MARKER)
    army.rename(tmp_path / "old-army")
    paths["army samples"].rename(tmp_path / "old-army-samples")
    work.mkdir()
    rebuild_cache.write_record(work / rebuild_cache.MARKER, {"inputs": record["inputs"]})
    chunk = work / "parts" / "7-7"
    chunk.mkdir(parents=True)
    (chunk / "failed.json").write_text("[]")
    (chunk / "steps.parquet").write_text("not parquet")
    rebuild_cache.record_chunk(chunk, destination=chunk)
    made = plan.make_plan(args)
    assert made.decisions["army"].action is Action.REFUSE
    assert made.decisions["army"].reason.startswith("army chunk 7-7: unreadable steps.parquet")


def test_games_without_parsed_replays_fail(data, tmp_path):
    args, _, _ = data
    shutil.rmtree(replay_tables.tables_dir())
    assert "replay tables: none of 1 re-simulated games parsed" in failures(plan.make_plan(args))


def test_the_army_state_is_checked_where_the_army_reads_it(data, tmp_path):
    args, _, _ = data
    other = tmp_path / "trial-state"
    shutil.copytree(args.state_dir, other)
    shutil.rmtree(args.state_dir)
    args.state_dir = other
    assert failures(plan.make_plan(args)) == [
        f"army state {tmp_path / 'state-v8'}: 1 of the games re-simulated in {other} "
        "have no state here, where the army table reads it"
    ]
    args.only = "policy"
    assert not failures(plan.make_plan(args))


def test_the_army_state_is_checked_for_the_same_games_not_as_many(data, tmp_path):
    args, _, _ = data
    games = pl.read_parquet(args.sample)
    extra = games.with_columns(
        match_id=pl.lit(8, games.schema["match_id"]), replay_file_name=pl.lit("other.sdfz")
    )
    pl.concat([games, extra]).write_parquet(args.sample)
    other = tmp_path / "trial-state"
    shutil.copytree(args.state_dir, other)
    shutil.rmtree(args.state_dir)
    write_state(args.state_dir, "other", game="Selected")
    args.state_dir = other
    assert (
        f"army state {tmp_path / 'state-v8'}: 1 of the games re-simulated in {other} "
        "have no state here, where the army table reads it"
    ) in failures(plan.make_plan(args))
    args.only = "policy"
    assert not [problem for problem in failures(plan.make_plan(args)) if "army" in problem]


def test_only_policy_does_not_need_the_army_disk(data, tmp_path, monkeypatch):
    args, paths, _ = data
    args.only = "policy"
    disk = tmp_path / "other-disk"
    disk.mkdir()
    paths["army samples"].parent.mkdir(parents=True, exist_ok=True)
    paths["army samples"].symlink_to(disk)
    monkeypatch.setattr(checks, "SEPARATE_DISKS", (disk,))
    assert not [problem for problem in failures(plan.make_plan(args)) if "mount" in problem]


def mounted_at(monkeypatch, *mounts):
    real_ismount = os.path.ismount
    monkeypatch.setattr(
        checks.os.path, "ismount", lambda path: path in mounts or real_ismount(path)
    )


def test_a_peak_above_the_final_size_counts_only_while_its_step_runs(tmp_path, monkeypatch):
    disk = tmp_path / "disk"
    disk.mkdir()
    mounted_at(monkeypatch, disk)
    monkeypatch.setattr(checks.shutil, "disk_usage", lambda path: Usage(0, 0, 100 * GB))
    host = checks.Host(name="here", disk_stop_gb={str(disk): 40})
    writes = [
        checks.Write(step="table", target=disk / "table", peak_gb=50, size_gb=20),
        checks.Write(step="samples", target=disk / "samples", peak_gb=30, size_gb=30),
    ]
    # 100 - 50 = 50 during the table, then 100 - 20 - 30 = 50 during the samples
    (found,) = checks.disks(writes, host)
    assert found.detail == "50 GB free at the lowest, during the table; floor 40 GB"
    assert not found.failed
    writes[1] = checks.Write(step="samples", target=disk / "samples", peak_gb=45, size_gb=45)
    (found,) = checks.disks(writes, host)
    assert found.failed
    assert found.detail == "35 GB free at the lowest, during the samples; floor 40 GB"


def test_floors_of_paths_on_one_disk_keep_the_highest(tmp_path, monkeypatch):
    disk = tmp_path / "disk"
    (disk / "home").mkdir(parents=True)
    mounted_at(monkeypatch, disk)
    monkeypatch.setattr(checks.shutil, "disk_usage", lambda path: Usage(0, 0, 60 * GB))
    floors = {str(disk): 50, str(disk / "home"): 20}
    host = checks.Host(name="here", disk_floor_gb=floors)
    writes = [checks.Write(step="table", target=disk / "home" / "t", peak_gb=15, size_gb=15)]
    (found,) = checks.disks(writes, host)
    assert found.failed
    assert found.detail.endswith("floor 50 GB")


def test_a_floor_on_a_path_that_cannot_be_found_fails(tmp_path):
    host = checks.Host(name="here", disk_floor_gb={str(tmp_path / "gone"): 25})
    (found,) = checks.disks([], host)
    assert found.failed
    assert found.problem == "has a floor, but cannot be found"


def _finished(output):
    output.mkdir(parents=True)
    (output / "games.parquet").write_text("rows")
    (output / "manifest.json").write_text("{}")
    rebuild_cache.write_record(output / rebuild_cache.MARKER, {"inputs": INPUTS})
    rebuild_cache.finish(output, INPUTS)


def _leftover(record):
    def make(output):
        work = output.with_name(output.name + ".building")
        work.mkdir(parents=True)
        (work / "roles.json").write_text("[]")
        if record is not None:
            rebuild_cache.write_record(work / rebuild_cache.MARKER, {"inputs": record})

    return make


def _changed_files(output):
    _finished(output)
    (output / "games.parquet").write_text("other rows")


def _without_completion(output):
    output.mkdir(parents=True)
    rebuild_cache.write_record(output / rebuild_cache.MARKER, {"inputs": INPUTS})


def _with_manifest(output):
    _without_completion(output)
    (output / "manifest.json").write_text("{}")


def _a_file(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("")


INPUTS = {"code": "now", "state": "now"}
RECORD_CASES = {
    "not built": ("army", lambda output: None),
    "leftover with its record": ("army", _leftover(INPUTS)),
    "leftover of other inputs": ("army", _leftover({**INPUTS, "code": "earlier"})),
    "leftover without a record": ("army", _leftover(None)),
    "finished": ("army", _finished),
    "finished from other inputs": (
        "army",
        lambda output: (
            _finished(output),
            rebuild_cache.write_record(
                output / rebuild_cache.MARKER,
                rebuild_cache.read_record(output / rebuild_cache.MARKER)
                | {"inputs": {**INPUTS, "state": "earlier"}},
            ),
        ),
    ),
    "finished with changed files": ("army", _changed_files),
    "table without its completion record": ("army", _without_completion),
    "unfinished samples": ("army samples", _without_completion),
    "samples with a manifest but no completion record": ("army samples", _with_manifest),
    "a file where the folder belongs": ("army samples", _a_file),
}


@pytest.mark.parametrize("case", RECORD_CASES)
def test_the_plan_judges_a_record_as_the_rebuild_does(tmp_path, case):
    """`records.decide` repeats the rules of `rebuild_cache.complete` without its writes;
    this holds the two together, run on copies of one folder."""
    name, make = RECORD_CASES[case]
    for side in ("plan", "rebuild"):
        make(tmp_path / side / "out")
    step = _written_to(name, tmp_path / "plan" / "out")
    decision = plan.records.decide(step, INPUTS)
    try:
        # the rebuild builds its tables beside their outputs, its samples in them
        reused = rebuild_cache.complete(
            tmp_path / "rebuild" / "out", INPUTS, table=name != "army samples"
        )
    except ValueError, OSError:
        expected = {Action.REFUSE}
    else:
        expected = {Action.REUSE} if reused else {Action.RUN, Action.RESUME}
    assert decision.action in expected


def _written_to(name, output):
    """The rebuild's step `name`, writing to `output`."""
    options = argparse.Namespace(
        memory=1,
        workers=1,
        sample=output / "sample.parquet",
        state_dir=output / "state",
        suffix="",
        inputs=None,
        only=None,
        numbering_from=None,
    )
    found = next(
        step for step in rebuild_steps.declared(options, pl.DataFrame()) if step.name == name
    )
    building = output.with_name(output.name + ".building") if found.building_in else None
    return dataclasses.replace(found, writes=(output,), building_in=building)


def test_a_decision_table_of_other_games_is_named(built):
    args, _, _ = built
    assert plan.make_plan(args).notes == {}
    write_state(args.state_dir, "other", game="Selected")
    games = pl.read_parquet(args.sample)
    extra = games.with_columns(
        match_id=pl.lit(8, games.schema["match_id"]), replay_file_name=pl.lit("other.sdfz")
    )
    pl.concat([games, extra]).write_parquet(args.sample)
    made = plan.make_plan(args)
    assert made.decisions["decisions"].reason.startswith("changed rebuild inputs (")
    table = rebuild.names(args.suffix)["decisions"].name
    assert made.notes == {
        "decisions": f"{table} was made for 1 games, 1 of them among the sample's 2: "
        "is --sample the one it was built from?"
    }
    assert made.notes["decisions"] in plan.render(made, seconds=0)


def test_an_unreadable_list_of_games_leaves_out_only_the_note(built):
    args, _, _ = built
    games = rebuild.names(args.suffix)["decisions"] / "games.parquet"
    games.write_bytes(b"")
    assert plan.make_plan(args).notes == {}
