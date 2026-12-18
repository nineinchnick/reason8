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


def test_a_changed_earlier_folder_builds_the_tables_numbered_as_it_anew(data, tmp_path):
    args, paths, _ = data
    args.numbering_from = numbered_earlier(tmp_path)
    build(args)
    numbered_earlier(tmp_path, unit_types=("armcom", "armck"))
    made = plan.make_plan(args)
    assert made.decisions["decisions"].reason.startswith(
        "changed rebuild inputs (numbering): builds in .replacing/"
    )
    # the policy table records the numbering too, and is built anew with the decisions
    assert made.decisions["policy"].action is Action.RUN
    assert "builds in .replacing/" in made.decisions["policy"].reason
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
def test_a_changed_input_builds_its_step_and_what_follows_apart_from_the_old_ones(
    built, tmp_path, dependency, step, after
):
    args, paths, _ = built
    os.utime(tmp_path / dependency, ns=(1, 1))
    made = plan.make_plan(args)
    name = paths[step].name
    assert made.decisions[step].action is Action.RUN
    assert made.decisions[step].reason.startswith(
        f"changed rebuild inputs (state): builds in .replacing/{name}/{name} and puts it in "
        f"the place of the old {name} once complete. Nothing may read the "
        "old folder then: the run cannot see a training that does"
    )
    assert made.decisions[after].action is Action.RUN
    assert "builds in .replacing/" in made.decisions[after].reason
    assert not made.failed
    # what the plan says is what the rebuild does: by hand it refuses, as the run it replaces
    with pytest.raises(ValueError, match=rf"{paths[step].name}.*changed rebuild inputs \(state\)"):
        rebuild.run(args)
    args.replace = True
    assert rebuild.run(args) == 0
    assert not plan.make_plan(args).decisions[step].builds


def test_another_sample_is_refused_not_replaced(built):
    args, _, _ = built
    games = pl.read_parquet(args.sample)
    games.with_columns(map=pl.lit("Other")).write_parquet(args.sample)
    made = plan.make_plan(args)
    assert made.decisions["decisions"].action is Action.REFUSE
    assert made.decisions["decisions"].reason == "changed rebuild inputs (sample)"


def test_an_output_to_replace_is_freed_on_the_disk_once_replaced(built, tmp_path):
    args, paths, _ = built
    os.utime(tmp_path / "state-v8/date=unknown/game.events.parquet", ns=(1, 1))
    made = plan.make_plan(args)
    writes = plan._writes(
        made.steps[[step.name for step in made.steps].index("decisions")],
        made.estimates["decisions"],
        made.decisions["decisions"],
    )
    held = sum(path.stat().st_size for path in paths["decisions"].rglob("*") if path.is_file())
    # freed last, on the output's disk, once the new table and its scratch are written
    assert [write.freed_gb for write in writes[:-1]] == [0.0] * (len(writes) - 1)
    assert writes[-1].target == paths["decisions"]
    assert writes[-1].freed_gb == pytest.approx(held / plan.checks.GB)


def test_a_swap_stopped_between_its_renames_is_resumed_not_refused(built):
    """Its chunks name the staged folder, which a complete record outweighs."""
    args, paths, calls = built
    samples = paths["army samples"]
    staged = rebuild_cache.staged(samples)
    staged.parent.mkdir(parents=True)
    samples.rename(staged)
    made = plan.make_plan(args)
    assert made.decisions["army samples"].action is Action.RESUME
    assert made.decisions["army samples"].reason == (
        f"puts the complete .replacing/{samples.name}/{samples.name} in its place"
    )
    args.replace = True
    assert rebuild.run(args) == 0
    assert not calls
    assert plan.make_plan(args).decisions["army samples"].action is Action.REUSE


def test_a_linked_output_is_replaced_on_the_disk_its_link_leads_to(built, tmp_path):
    args, paths, calls = built
    samples = paths["army samples"]
    real = tmp_path / "samples-disk" / samples.name
    real.parent.mkdir()
    samples.rename(real)
    samples.symlink_to(real)
    os.utime(tmp_path / "state-v8/date=unknown/game.hits.parquet", ns=(1, 1))
    made = plan.make_plan(args)
    (write, *_) = plan._writes(
        next(step for step in made.steps if step.name == "army samples"),
        made.estimates["army samples"],
        made.decisions["army samples"],
    )
    assert write.target == real.parent / ".replacing" / samples.name / samples.name
    args.replace = True
    assert rebuild.run(args) == 0
    assert samples.readlink() == real
    assert (real / rebuild_cache.MARKER).is_file()
    assert write.target in calls
    assert not (real.parent / ".replacing").exists()
    assert not list(samples.parent.rglob(".replacing"))


def test_a_link_to_a_missing_folder_is_refused(built, tmp_path):
    args, paths, _ = built
    samples = paths["army samples"]
    shutil.rmtree(samples)
    samples.symlink_to(tmp_path / "gone")
    made = plan.make_plan(args)
    assert made.decisions["army samples"].action is Action.REFUSE
    assert (
        made.decisions["army samples"].reason == f"a link to {tmp_path / 'gone'}, which is missing"
    )
    args.replace = True
    with pytest.raises(ValueError, match="which is missing"):
        rebuild.run(args)
    assert not (tmp_path / "gone").exists()


def test_a_rerun_refuses_an_output_without_a_record(built, tmp_path):
    """The rebuild replaces only an output it knows the inputs of."""
    args, paths, _ = built
    os.utime(tmp_path / "state-v8/date=unknown/game.hits.parquet", ns=(1, 1))
    (paths["army samples"] / rebuild_cache.MARKER).unlink()
    made = plan.make_plan(args)
    assert made.decisions["army"].action is Action.RUN
    assert made.decisions["army samples"].action is Action.REFUSE


@pytest.mark.parametrize(
    ("table", "army"),
    [
        ("queues", Action.REUSE),
        ("hits", Action.RUN),  # the army table reads the hits too
    ],
)
def test_a_changed_queue_or_hit_table_builds_the_policy_samples_anew(built, tmp_path, table, army):
    args, paths, _ = built
    os.utime(tmp_path / f"state-v8/date=unknown/game.{table}.parquet", ns=(1, 1))
    made = plan.make_plan(args)
    assert made.decisions["policy samples"].reason.startswith(
        "changed rebuild inputs (state): builds in .replacing/"
    )
    assert actions(made) == {
        "decisions": Action.REUSE,
        "policy": Action.REUSE,
        "policy samples": Action.RUN,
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
    # the army table finished from the earlier policy table is built again beside it
    assert made.decisions["army"].action is Action.RUN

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


@pytest.mark.parametrize(
    ("file_gb", "drive_lowest_gb"),
    [(0, 20), (196, 26), (200, 30), (205, 30)],
    ids=["file that can grow", "file near its size", "file at its size", "file above it"],
)
def test_writes_on_the_linux_disk_count_on_the_drive_as_far_as_its_file_grows(
    tmp_path, monkeypatch, file_gb, drive_lowest_gb
):
    linux, drive = tmp_path / "linux", tmp_path / "drive"
    linux.mkdir()
    drive.mkdir()
    disk_file = drive / "ext4.vhdx"
    disk_file.write_bytes(b"")
    os.truncate(disk_file, file_gb * GB)
    mounted_at(monkeypatch, linux, drive)
    usage = {linux: Usage(200 * GB, 0, 100 * GB), drive: Usage(0, 0, 30 * GB)}
    monkeypatch.setattr(checks.shutil, "disk_usage", lambda path: usage[path])
    host = checks.Host(
        name="here",
        disk_floor_gb={str(linux): 50, str(drive): 25},
        disk_files={str(linux): str(disk_file)},
    )
    writes = [
        checks.Write(step="table", target=linux / "table", peak_gb=10, size_gb=6),
        checks.Write(step="samples", target=linux / "samples", peak_gb=0, size_gb=0),
    ]
    found = {check.subject: check for check in checks.disks(writes, host)}
    assert not found[f"disk {linux}"].failed
    assert found[f"disk {drive}"].detail.startswith(f"{drive_lowest_gb} GB free at the lowest")
    assert found[f"disk {drive}"].failed is (drive_lowest_gb < 25)
    # with no disk file named, the drive is not charged
    without = checks.Host(name="here", disk_floor_gb=host.disk_floor_gb)
    assert f"disk {drive}" not in {check.subject for check in checks.disks(writes, without)}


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
    assert made.decisions["policy samples"].action is Action.RUN
    assert made.decisions["policy samples"].reason.startswith(
        "changed rebuild inputs (selection): builds in .replacing/"
    )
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


def test_an_old_output_is_freed_only_after_its_step_has_written_everything(tmp_path, monkeypatch):
    disk = tmp_path / "disk"
    disk.mkdir()
    mounted_at(monkeypatch, disk)
    monkeypatch.setattr(checks.shutil, "disk_usage", lambda path: Usage(0, 0, 100 * GB))
    host = checks.Host(name="here", disk_stop_gb={str(disk): 40})
    writes = [
        checks.Write(step="samples", target=disk / "staged", peak_gb=40, size_gb=40),
        checks.Write(step="samples", target=disk / "scratch", peak_gb=30, size_gb=0),
        checks.Write(step="samples", target=disk / "samples", peak_gb=0, size_gb=0, freed_gb=40),
    ]
    # the new samples fit, but not with their scratch beside both copies
    (found,) = checks.disks(writes, host)
    assert found.problem == (
        "30 GB free at the lowest, during the samples; floor 40 GB: would fall under the "
        "floor, 10 GB short"
    )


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
    # a record no finish writes, but one a person may
    "finished with failed games": (
        "army",
        lambda output: (
            _finished(output),
            (output / "manifest.json").write_text('{"counts": {"failed": 1}}'),
        ),
    ),
    "table without its completion record": ("army", _without_completion),
    "unfinished samples": ("army samples", _without_completion),
    "samples with a manifest but no completion record": ("army samples", _with_manifest),
    "a file where the folder belongs": ("army samples", _a_file),
}


@pytest.mark.parametrize("staged", [False, True], ids=["in its output", "staged"])
@pytest.mark.parametrize("case", RECORD_CASES)
def test_the_plan_judges_a_record_as_the_rebuild_does(tmp_path, case, staged):
    """`records.decide` repeats the rules of `rebuild_cache.complete` and `swap_in` without
    their writes; this holds them together, run on copies of one folder, there or where a
    replacement is staged with no output left."""
    name, make = RECORD_CASES[case]
    for side in ("plan", "rebuild"):
        out = tmp_path / side / "out"
        made_in = rebuild_cache.staged(out) if staged else out
        made_in.parent.mkdir(parents=True, exist_ok=True)
        make(made_in)
    step = _written_to(name, tmp_path / "plan" / "out")
    decision = plan.records.decide(step, INPUTS)
    try:
        # as the run gives it, with --replace
        target = rebuild_cache.built_in(out, INPUTS, replace=True)
        reused = rebuild_cache.complete(target, INPUTS, table=name != "army samples")
        if reused and target != out:
            rebuild_cache.check_finished(target)
    except ValueError, OSError:
        expected = {Action.REFUSE}
    else:
        if not reused:
            expected = {Action.RUN, Action.RESUME}
        else:
            expected = {Action.RESUME} if target != out else {Action.REUSE}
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
