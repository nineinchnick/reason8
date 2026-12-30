"""Tests for the rebuild of the tables (`reason8.context.rebuild`)."""

import gzip
import json
import shutil

import numpy as np
import polars as pl
import pytest

from reason8.context import rebuild, rebuild_cache
from reason8.openings import clean
from tests import synthetic
from tests.bot.test_build import write_rapid_package


def test_workers_fit_in_the_memory_and_at_least_one_runs():
    peak = rebuild.PEAK_GB["army"]
    assert rebuild.workers_for("army", 10 * peak + 0.1, 8) == 8
    assert rebuild.workers_for("army", 3 * peak, 8) == 3
    assert rebuild.workers_for("army", 0.5 * peak, 8) == 1


def test_the_policy_table_leaves_room_for_its_heaviest_chunk():
    peak, largest = rebuild.PEAK_GB["policy"], rebuild.LARGEST_GB["policy"]
    assert largest > 2 * peak
    # one process with the heaviest chunk and the others with a usual one
    assert rebuild.workers_for("policy", largest + 2 * peak, 8) == 3
    assert rebuild.workers_for("policy", largest + 2 * peak - 0.1, 8) == 2
    assert rebuild.workers_for("policy", largest, 8) == 1
    assert rebuild.workers_for("policy", 1, 8) == 1
    # under the documented 24 GB the processes fit with the heaviest chunk among them
    workers = rebuild.workers_for("policy", 24, 6)
    assert largest + (workers - 1) * peak <= 24


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    parser = rebuild.argparse.ArgumentParser()
    rebuild.add_arguments(parser)
    args = parser.parse_args(["--suffix=-t", "--workers", "6"])
    games = pl.DataFrame(
        {"match_id": [7], "replay_file_name": ["game.sdfz"], "map": ["Map"], "split": ["train"]}
    )
    args.sample.parent.mkdir()
    games.write_parquet(args.sample)
    synthetic.write_clean_games(clean.dataset_dir(), games)
    definition = rebuild.inputs_and_answers.InputsAndAnswers("t", [], "?", [], {}, {})
    monkeypatch.setattr(rebuild.inputs_and_answers, "load", lambda path: definition)
    monkeypatch.setattr(rebuild.army_analysis.classes, "game_unit_defs", lambda directory, game: {})
    calls = {}
    # the rows each table holds of the game, which a comparison of code compares
    rows = games.select("match_id", value=pl.lit(1))

    def table(out, *args, workers, **settings):
        calls[out] = workers
        work = out.with_name(out.name + ".building")
        games.with_columns(replay=pl.lit("game"), game=pl.lit("version")).write_parquet(
            work / "games.parquet"
        )
        if out.name.startswith("policy"):
            pl.DataFrame({"unit_def": ["mobile"]}).write_parquet(work / "unit_types.parquet")
        rows.write_parquet(work / "train.parquet")
        # as the decision table's builder: the roles of a resumed build are kept
        roles = work / "roles.json"
        kept = json.loads(roles.read_text()) if roles.is_file() else ["mobile"]
        roles.unlink(missing_ok=True)
        (work / "manifest.json").write_text(json.dumps({"unit_roles": {"roles": kept}}))
        # as the builders end: the old table goes only once the new one is complete
        if out.exists():
            shutil.rmtree(out)
        work.rename(out)

    def policy_samples(decisions, policy, inputs, out, workers, **settings):
        calls[out] = workers
        rebuild.policy_samples.check_player_selection(policy, out)
        (out / "manifest.json").write_text("{}")

    def army_samples(army, decisions, out, workers, **settings):
        calls[out] = workers
        # one chunk published as the workers do, recorded against the folder it is in
        chunk = out / "train" / "part-0"
        chunk.mkdir(parents=True, exist_ok=True)
        (chunk / "samples.npz").write_bytes(b"0")
        rebuild_cache.record_chunk(chunk, destination=chunk)
        (out / "manifest.json").write_text("{}")

    monkeypatch.setattr(rebuild.decision_table, "build_table", table)
    monkeypatch.setattr(rebuild.policy, "build_policy_table", table)
    monkeypatch.setattr(rebuild.army, "build", table)
    monkeypatch.setattr(rebuild.policy_samples, "prepare", policy_samples)
    monkeypatch.setattr(rebuild.army_samples, "prepare", army_samples)
    return args, rebuild.names(args.suffix), calls


def build_every_step(args):
    """The default rebuild, then the army model's samples, which it leaves out."""
    for only in (None, "army"):
        args.only = only
        assert rebuild.run(args) == 0
    args.only = None


def test_the_default_rebuild_leaves_out_the_army_samples(pipeline):
    args, paths, calls = pipeline
    assert rebuild.run(args) == 0
    assert list(calls) == [
        paths[name] for name in ("decisions", "policy", "policy samples", "army")
    ]


def test_only_army_builds_the_army_samples_and_the_tables_they_need(pipeline):
    args, paths, calls = pipeline
    args.only = "army"
    assert rebuild.run(args) == 0
    assert list(calls) == [paths[name] for name in ("decisions", "policy", "army", "army samples")]
    calls.clear()
    args.only = None
    assert rebuild.run(args) == 0
    assert list(calls) == [paths["policy samples"]]


def test_replace_builds_apart_from_what_other_inputs_made_and_swaps_it_in(pipeline, monkeypatch):
    """With --replace a changed input rebuilds every step after it in a staged folder,
    which stays as it was until the new one is complete. Without it the rebuild refuses."""
    args, paths, calls = pipeline
    build_every_step(args)
    calls.clear()
    old = {name: (path / rebuild_cache.MARKER).read_bytes() for name, path in paths.items()}
    original = rebuild.policy_inputs
    monkeypatch.setattr(
        rebuild, "policy_inputs", lambda *given: {**original(*given), "state": "changed"}
    )
    with pytest.raises(ValueError, match="changed rebuild inputs"):
        rebuild.run(args)
    args.replace = True
    seen = {}

    def samples_seen_staged(army, decisions, out, workers, **settings):
        seen["old army samples"] = (paths["army samples"] / rebuild_cache.MARKER).read_bytes()
        calls[out] = workers
        (out / "manifest.json").write_text("{}")

    monkeypatch.setattr(rebuild.army_samples, "prepare", samples_seen_staged)
    build_every_step(args)
    assert seen["old army samples"] == old["army samples"]
    assert set(calls) == {
        rebuild_cache.staged(paths[name])
        for name in ("policy", "policy samples", "army", "army samples")
    }
    for name, path in paths.items():
        assert (path / rebuild_cache.MARKER).read_bytes() != old[name] or name == "decisions"
        assert not path.with_name(path.name + ".building").exists()
    assert not rebuild_cache.staged(paths["policy"]).parent.parent.exists()
    calls.clear()
    build_every_step(args)
    assert not calls


def test_a_swap_stopped_between_its_renames_is_finished_by_the_next_rebuild(pipeline):
    args, paths, calls = pipeline
    args.replace = True
    args.only = "army"
    assert rebuild.run(args) == 0
    samples = paths["army samples"]
    staged = rebuild_cache.staged(samples)
    staged.parent.mkdir(parents=True)
    samples.rename(staged)
    calls.clear()
    assert rebuild.run(args) == 0
    assert not calls
    assert (samples / rebuild_cache.MARKER).is_file()
    assert not staged.exists()


def test_a_replacement_with_a_failed_game_leaves_the_old_output(pipeline, monkeypatch):
    """The rebuild refuses a table with failed games before it takes the old one's place."""
    args, paths, calls = pipeline
    args.replace = True
    assert rebuild.run(args) == 0
    old = (paths["army"] / rebuild_cache.MARKER).read_bytes()
    built = rebuild.army.build

    def failing(out, *given, **settings):
        built(out, *given, **settings)
        (out / "manifest.json").write_text(json.dumps({"counts": {"failed": 1}}))

    monkeypatch.setattr(rebuild.army, "build", failing)
    original = rebuild.army_inputs
    monkeypatch.setattr(rebuild, "army_inputs", lambda *given: {**original(*given), "x": "1"})
    with pytest.raises(ValueError, match="failed"):
        rebuild.run(args)
    assert (paths["army"] / rebuild_cache.MARKER).read_bytes() == old


def test_a_linked_output_is_replaced_behind_its_link_on_the_disk_it_leads_to(tmp_path):
    elsewhere, output = tmp_path / "other-disk" / "samples", tmp_path / "data" / "samples"
    for folder in (elsewhere, output.parent):
        folder.mkdir(parents=True)
    (elsewhere / "manifest.json").write_text('{"old": true}')
    output.symlink_to(elsewhere)
    built = rebuild_cache.staged(output)
    assert built == tmp_path / "other-disk" / ".replacing" / "samples" / "samples"
    built.mkdir(parents=True)
    (built / "manifest.json").write_text("{}")
    rebuild_cache.swap_in(built, output)
    assert output.readlink() == elsewhere
    assert (elsewhere / "manifest.json").read_text() == "{}"
    assert not (tmp_path / "other-disk" / ".replacing").exists()


def test_a_swap_refuses_a_staged_build_with_failed_games(tmp_path):
    output, built = tmp_path / "out", rebuild_cache.staged(tmp_path / "out")
    for folder, manifest in ((output, "{}"), (built, '{"counts": {"failed": 1}}')):
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(manifest)
    with pytest.raises(ValueError, match="some games failed"):
        rebuild_cache.swap_in(built, output)
    assert (output / "manifest.json").read_text() == "{}"
    assert built.is_dir()


def test_an_old_output_left_by_a_stopped_swap_goes_at_the_next_rebuild(pipeline):
    args, paths, calls = pipeline
    args.replace = True
    assert rebuild.run(args) == 0
    replaced = rebuild_cache.staged(paths["army"]).with_name(paths["army"].name + ".replaced")
    replaced.mkdir(parents=True)
    (replaced / "games.parquet").write_text("old rows")
    calls.clear()
    assert rebuild.run(args) == 0
    assert not calls
    assert not replaced.parent.exists()


@pytest.mark.parametrize(("memory", "workers"), [(3 * rebuild.PEAK_GB["decisions"], 3), (1, 1)])
def test_the_decision_table_gets_the_processes_that_fit(pipeline, memory, workers):
    args, paths, calls = pipeline
    args.memory = memory
    args.only = "policy"
    rebuild.run(args)
    assert calls[paths["decisions"]] == workers
    assert paths["army"] not in calls


def test_rebuild_only_skips_cache_for_the_current_players(pipeline):
    args, paths, calls = pipeline
    assert rebuild.run(args) == 0
    assert list(calls) == [path for name, path in paths.items() if name != "army samples"]
    calls.clear()
    args.workers = 1
    assert rebuild.run(args) == 0
    assert not calls

    synthetic.write_clean_games(clean.dataset_dir(), pl.read_parquet(args.sample), unclean=[7])
    with pytest.raises(ValueError, match="selection"):
        rebuild.run(args)
    assert not calls


@pytest.mark.parametrize(
    ("source", "step"),
    [
        ("context/builders.py", "decisions"),
        ("context/entities.py", "policy"),
        ("context/sql/team_views/units.sql", "policy samples"),
        ("analysis/threat_outcomes.py", "army"),
        ("analysis/unit_births.sql", "army"),
        ("analysis/target_sight.sql", "army"),
        ("army/sql/sample_entities/01_moment_places.sql", "army samples"),
    ],
)
def test_rebuild_rejects_changed_code_for_each_step(pipeline, tmp_path, source, step, monkeypatch):
    args, paths, calls = pipeline
    root = tmp_path / "reason8"
    monkeypatch.setattr(rebuild, "__file__", str(root / "context" / "rebuild.py"))
    path = root / source
    path.parent.mkdir(parents=True)
    path.write_text("before")
    args.only = "army" if step == "army samples" else None
    rebuild.run(args)
    calls.clear()
    path.write_text("after!")
    with pytest.raises(ValueError, match=rf"{paths[step].name}.*code"):
        rebuild.run(args)
    assert not calls


@pytest.mark.parametrize("step", rebuild.PEAK_GB)
def test_rebuild_rejects_missing_or_changed_files_even_with_a_manifest(pipeline, step):
    args, paths, _ = pipeline
    args.only = "army" if step == "army samples" else None
    rebuild.run(args)
    directory = paths[step]
    if step.endswith("samples"):
        (directory / "manifest.json").write_text('{"samples": {}}')
    else:
        (directory / "games.parquet").unlink()
    with pytest.raises(ValueError, match=rf"{directory.name}.*output files"):
        rebuild.run(args)


@pytest.mark.parametrize(
    ("dependency", "step"),
    [
        ("models/whole_game/inputs_and_answers_v2.json", "decisions"),
        ("datasets/openings_v2/train.parquet", "decisions"),
        ("tables/date=unknown/unknown.commands.parquet", "decisions"),
        ("state-v8/date=unknown/game.events.parquet", "decisions"),
        ("state-v8/date=unknown/game.visibility.parquet", "policy"),
        ("state-v8/date=unknown/game.hits.parquet", "army"),
    ],
)
def test_new_source_files_invalidate_the_first_step_that_reads_them(
    pipeline, tmp_path, dependency, step
):
    args, paths, _ = pipeline
    rebuild.run(args)
    path = tmp_path / dependency
    path.parent.mkdir(exist_ok=True, parents=True)
    path.touch()
    with pytest.raises(ValueError, match=rf"{paths[step].name}.*changed rebuild inputs"):
        rebuild.run(args)


def test_partial_build_checks_inputs_before_reusing_chunks(tmp_path):
    out = tmp_path / "decisions"
    work = tmp_path / "decisions.building"
    assert not rebuild_cache.complete(out, {"sample": "first"}, table=True)
    (work / "roles.json").write_text("[]")
    assert not rebuild_cache.complete(out, {"sample": "first"}, table=True)
    with pytest.raises(ValueError, match="sample"):
        rebuild_cache.complete(out, {"sample": "changed"}, table=True)
    (work / rebuild_cache.MARKER).unlink()
    with pytest.raises(ValueError, match="missing or invalid rebuild.json"):
        rebuild_cache.complete(out, {"sample": "first"}, table=True)


def test_sample_chunk_checks_every_array_on_resume(tmp_path):
    assert not rebuild_cache.complete(tmp_path, {}, table=False)
    part = tmp_path / "train" / "part-0000"
    arrays = {"first": np.arange(2), rebuild.policy_samples.LAST_ARRAY: np.arange(2)}
    rebuild.policy_samples.write_part(part, arrays)
    rebuild._check_samples(tmp_path)
    (part / "first.npy").unlink()
    assert rebuild.policy_samples.complete(part)
    with pytest.raises(ValueError, match="incomplete or changed chunk"):
        rebuild._check_samples(tmp_path)


def test_steps_must_include_every_part_from_the_same_build(tmp_path):
    out, steps = tmp_path / "out", tmp_path / "steps"
    out.mkdir()
    steps.mkdir()
    samples = rebuild.policy_samples
    assert not samples._steps_complete(steps, out)
    first, last = steps / "part-train-000000.parquet", steps / "part-test-000000.parquet"
    first.touch()
    with pytest.raises(ValueError, match="missing steps record"):
        samples._steps_complete(steps, out)
    last.touch()
    rebuild_cache.write_record(steps / "steps.json", samples._steps_record(steps, out))
    assert samples._steps_complete(steps, out)
    last.unlink()
    with pytest.raises(ValueError, match="incomplete steps"):
        samples._steps_complete(steps, out)


def test_replacing_a_finished_table_invalidates_its_dependents(pipeline, tmp_path):
    args, paths, calls = pipeline
    rebuild.run(args)
    calls.clear()
    paths["policy"].rename(tmp_path / "previous-policy")
    with pytest.raises(ValueError, match="changed rebuild inputs .*table"):
        rebuild.run(args)
    assert list(calls) == [paths["policy"]]


def test_an_army_chunk_with_failed_games_cannot_finish(tmp_path):
    out = tmp_path / "army"
    assert not rebuild_cache.complete(out, {}, table=True)
    (tmp_path / "army.building").rename(out)
    (out / "manifest.json").write_text('{"counts": {"failed": 1}}')
    with pytest.raises(ValueError, match="games failed"):
        rebuild_cache.finish(out, {})
    with pytest.raises(ValueError, match="missing completion record"):
        rebuild_cache.complete(out, {}, table=True)


def test_rebuild_refuses_an_incomplete_policy_timeline(pipeline, tmp_path):
    args, paths, calls = pipeline
    rebuild.run(args)
    calls.clear()
    tables = paths["policy"]
    tables.rename(tmp_path / "old")
    inputs = rebuild.policy_inputs(paths["decisions"], args.state_dir, pl.read_parquet(args.sample))
    assert not rebuild_cache.complete(tables, inputs, table=True)
    part = tables.with_name(tables.name + ".building") / "parts" / "part-7-7"
    part.mkdir(parents=True)
    (part / "rows.parquet").touch()
    (part / "units.parquet").touch()
    rebuild_cache.record_chunk(part, destination=part)
    (part / "units.parquet").unlink()
    with pytest.raises(ValueError, match="incomplete or changed chunk"):
        rebuild.run(args)
    assert not calls


@pytest.mark.parametrize(
    ("split", "name"),
    [
        ("validation", "part-validation-000000"),
        ("validation", "part-train-000000"),
        ("train", "part-train-000025"),
    ],
)
def test_sample_chunk_must_stay_in_its_split_and_slot(tmp_path, split, name):
    assert not rebuild_cache.complete(tmp_path, {}, table=False)
    part = tmp_path / "train" / "part-train-000000"
    rebuild.policy_samples.write_part(part, {rebuild.policy_samples.LAST_ARRAY: np.arange(2)})
    rebuild._check_samples(tmp_path)
    moved = tmp_path / split / name
    moved.parent.mkdir(exist_ok=True)
    part.rename(moved)
    with pytest.raises(ValueError, match="incomplete or changed chunk"):
        rebuild._check_samples(tmp_path)


def test_policy_table_chunk_cannot_replace_another_game_range(tmp_path):
    part = tmp_path / "parts" / "part-7-7"
    part.mkdir(parents=True)
    rebuild_cache.write_record(tmp_path / rebuild_cache.MARKER, {"inputs": {}})
    rebuild_cache.record_chunk(part, destination=part)
    moved = part.rename(part.with_name("part-8-8"))
    with pytest.raises(ValueError, match="incomplete or changed chunk"):
        rebuild_cache.check_chunk(moved)


def test_first_army_build_can_resume_after_creating_classes(pipeline, monkeypatch, tmp_path):
    args, paths, calls = pipeline
    args.only = "army"
    build = rebuild.army.build

    def stop_after_classes(out, *, data, policy_dir, **kwargs):
        rebuild.army_analysis.prepare_classes(data, policy_dir)
        raise InterruptedError("before first chunk")

    monkeypatch.setattr(rebuild.army, "build", stop_after_classes)
    with pytest.raises(InterruptedError, match="before first chunk"):
        rebuild.run(args)
    classes = tmp_path / "answering" / "unit_classes.parquet"
    assert classes.is_file()
    calls.clear()
    monkeypatch.setattr(rebuild.army, "build", build)
    assert rebuild.run(args) == 0
    assert list(calls) == [paths["army"], paths["army samples"]]

    metadata = pl.read_parquet_metadata(classes)
    pl.read_parquet(classes).with_columns(pl.lit(42.0).alias("range")).write_parquet(
        classes, metadata={"reason8.classes": metadata["reason8.classes"]}
    )
    with pytest.raises(ValueError, match="changed rebuild inputs .*classes"):
        rebuild.run(args)


@pytest.mark.parametrize("damaged", [b"{", b"\xff", b"[]"])
def test_broken_step_record_identifies_the_directory_and_recovery(tmp_path, damaged):
    steps = tmp_path / "saved-steps"
    steps.mkdir()
    (steps / "steps.json").write_bytes(damaged)
    with pytest.raises(ValueError, match=r"saved-steps: .*invalid steps\.json.*Move"):
        rebuild.policy_samples._steps_complete(steps, tmp_path / "out")


@pytest.fixture
def installed_game(pipeline, tmp_path):
    args, _, _ = pipeline
    path = args.state_dir / "date=unknown" / "game.game.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        [{"replay": "game", "game": "Selected"}], schema=rebuild.state_tables.TABLE_SCHEMAS["game"]
    ).write_parquet(path)
    content = tmp_path / "bar"
    write_rapid_package(content, "Selected", {"units/armcom.lua": b"return {armcom = {a = 1}}"})
    rebuild.run(args)
    return content


def test_rebuild_rejects_changed_unit_files_even_with_unchanged_package_index(
    pipeline, installed_game
):
    args, paths, _ = pipeline
    (pooled,) = (installed_game / "pool").glob("*/*.gz")
    pooled.write_bytes(gzip.compress(b"return {armcom = {a = 2}}"))
    with pytest.raises(ValueError, match=rf"{paths['decisions'].name}.*packages"):
        rebuild.run(args)


def test_installing_an_unrelated_game_does_not_invalidate_the_sample(pipeline, installed_game):
    args, _, calls = pipeline
    calls.clear()
    (installed_game / "packages" / "ffff.sdp").write_bytes(gzip.compress(b""))
    (versions,) = installed_game.glob("rapid/*/*/versions.gz")
    with gzip.open(versions, "ab") as file:
        file.write(b"tag,ffff,,Another Game\n")
    assert rebuild.run(args) == 0
    assert not calls


def test_rebuild_checks_which_package_supplies_the_selected_game(pipeline, installed_game):
    args, _, _ = pipeline
    (installed_game / "packages" / "ffff.sdp").write_bytes(gzip.compress(b""))
    (versions,) = installed_game.glob("rapid/*/*/versions.gz")
    versions.write_bytes(gzip.compress(b"tag,ffff,,Selected\n"))
    with pytest.raises(ValueError, match="packages"):
        rebuild.run(args)


def test_army_chunk_cannot_replace_another_game_range(pipeline, monkeypatch):
    args, paths, _ = pipeline
    args.only = "policy"
    rebuild.run(args)
    tables = paths["policy"]
    classes = rebuild.army_analysis.prepare_classes(rebuild.data_dir(), tables)
    assert not rebuild_cache.complete(
        paths["army"], rebuild.army_inputs(tables, classes), table=True
    )
    parts = paths["army"].with_name(paths["army"].name + ".building") / "parts"
    parts.mkdir()
    monkeypatch.setattr(rebuild.army, "game_tables", lambda row, settings: {})
    rebuild.army._chunk(parts / "8-8", [{"match_id": 8}], {})
    (parts / "8-8").rename(parts / "7-7")
    with pytest.raises(ValueError, match="incomplete or changed chunk"):
        rebuild.rebuild_army(args, lambda message: None)


def test_the_decision_table_takes_given_roles_in_place_of_its_own(pipeline):
    args, paths, _ = pipeline
    sample = rebuild.pl.read_parquet(args.sample)
    rebuild.build_decisions(args, paths, sample, print, roles=["given"])
    manifest = json.loads((paths["decisions"] / "manifest.json").read_text())
    assert manifest["unit_roles"]["roles"] == ["given"]
