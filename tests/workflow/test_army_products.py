import argparse
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from reason8.context import rebuild
from reason8.context.rebuild_cache import fingerprint
from reason8.openings import clean_games_step
from reason8.workflow import army_products, checks, steps
from tests import synthetic
from tests.bot.test_build import write_rapid_package


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    root = tmp_path / "candidate build"
    tables = rebuild.names("-trial")
    states = tmp_path / "selected state"
    clean = tmp_path / "clean games"
    products = army_products.declared(root=root, tables=tables, state_dir=states, clean=clean)
    return root, tables, states, clean, products


def test_each_product_names_its_own_inputs_and_published_files(candidate):
    root, tables, _, clean, products = candidate
    examples, pack, fit, export, retreat, model = products
    assert examples.depends == retreat.depends == ("policy", "clean games")
    assert pack.depends == (examples.name, "policy")
    assert fit.depends == (pack.name,)
    assert export.depends == (fit.name, pack.name, examples.name, "policy")
    assert model.depends == (retreat.name, export.name, "policy")
    assert model.name == "army-model"
    assert [product.name for product in products if product.gpu] == [fit.name, model.name]
    assert examples.inputs == retreat.inputs == ()  # no policy or clean games yet
    assert "model/vectors.json" in export.required
    assert set(export.required) < set(model.required)
    assert {
        "model/retreat_report.json",
        "model/retreat_trees.json",
        "model/retreat_units.json",
    } <= set(model.required)
    for product in products:
        assert all(path.is_absolute() and not path.is_relative_to(root) for path in product.inputs)
        assert not set(product.inputs).intersection([clean, *tables.values()])
        assert all(not Path(name).is_absolute() for name in product.required)


def test_only_selected_replays_and_their_unrecorded_state_count(candidate, tmp_path):
    root, tables, states, clean, _ = candidate
    games = pl.DataFrame(
        {
            "match_id": range(5),
            "map": "Map",
            "game": "Version",
            "split": ["train", "validation", "test", "train", "train"],
            "replay": [f"2026-05-23_{i}" for i in range(5)],
        }
    )
    synthetic.write_clean_games(
        clean, games.with_columns(replay_file_name=pl.col("replay") + ".sdfz"), unclean=[3]
    )
    tables["policy"].mkdir(parents=True)
    games.head(4).write_parquet(tables["policy"] / "games.parquet")
    write_rapid_package(tmp_path / "bar", "Version", {})
    (package,) = (tmp_path / "bar/packages").glob("*.sdp")
    (package.parent / "unrelated.sdp").touch()
    day = states / "date=2026-05-23"
    day.mkdir(parents=True)
    products = army_products.declared(root=root, tables=tables, state_dir=states, clean=clean)
    general, retreat = products[0].inputs, products[-2].inputs
    extra = (
        "hits damage unit_damage queues army_queues unit_states targets stockpiles team_stats"
    ).split()
    assert set(general) == {package} | {
        day / f"2026-05-23_{i}.{name}.parquet" for i in (0, 1) for name in extra
    }
    assert set(retreat) == {
        day / f"2026-05-23_{i}.{name}.parquet"
        for i in (0, 1, 2)
        for name in ("unit_damage", "army_queues")
    }
    before = fingerprint(general), fingerprint(retreat)
    (day / "2026-05-23_4.army_queues.parquet").touch()
    assert (fingerprint(general), fingerprint(retreat)) == before
    (day / "2026-05-23_0.team_stats.parquet").touch()
    assert fingerprint(general) != before[0] and fingerprint(retreat) == before[1]
    (day / "2026-05-23_2.unit_damage.parquet").touch()
    assert fingerprint(retreat) != before[1]


def test_clean_games_tracks_the_unit_classes_both_extracts_read(candidate, tmp_path):
    _, _, states, _, products = candidate
    upstream = clean_games_step.declared(states, states)
    assert all(upstream.name in product.depends for product in (products[0], products[-2]))
    classes = tmp_path / "answering/unit_classes.parquet"
    classes.parent.mkdir()
    classes.write_bytes(b"old")
    before = steps.fingerprints_of(upstream)
    classes.write_bytes(b"new")
    assert steps.fingerprints_of(upstream)["classes"] != before["classes"]


@pytest.mark.parametrize(("free_gb", "refused"), [(44, True), (60, False)])
def test_disk_check_counts_archives_beside_the_pack(candidate, monkeypatch, free_gb, refused):
    root, _, _, _, products = candidate
    usage = SimpleNamespace(free=free_gb * checks.GB)
    monkeypatch.setattr(checks.shutil, "disk_usage", lambda path: usage)
    writes = []
    for product in products:
        measured = product.measured
        assert measured.sources and measured.processes == 4
        assert measured.main_process_gb > 0
        writes.append(
            checks.Write(
                step=product.name,
                target=root / product.name,
                peak_gb=measured.peak_disk_gb.scaled(3446),
                size_gb=measured.size_gb.scaled(3446),
            )
        )
    (disk,) = checks.disks(writes, host=None)
    assert disk.failed is refused
    assert "during the army-pack" in disk.detail


def test_disk_budgets_cover_the_saved_runs_and_checkpoint_replacement(candidate):
    *_, products = candidate
    data, pack, fit, export, retreat, model = (product.measured for product in products)
    assert data.size_gb.scaled(3446) * checks.GB >= 14_568_103_956
    assert pack.size_gb.scaled(3446) * checks.GB >= 17_713_260_244 + 994_354_129
    assert retreat.size_gb.scaled(2174) * checks.GB >= 1_141_272_244
    for games in (64, 5520):
        assert fit.size_gb.scaled(games) * checks.GB >= 39_125_921 + 13_048_370
        assert fit.peak_disk_gb.scaled(games) * checks.GB >= 2 * 39_125_921
        assert export.size_gb.scaled(games) * checks.GB >= 14_221_025
        assert model.size_gb.scaled(games) * checks.GB >= 18_646_148
        for measured in (data, pack, fit, export, retreat, model):
            assert measured.peak_disk_gb.scaled(games) >= measured.size_gb.scaled(games)


def test_more_games_increase_extraction_and_packing_but_keep_the_same_network(candidate):
    *_, products = candidate
    data, pack, fit, export, retreat, model = (product.measured for product in products)
    for measured in (data, pack, retreat):
        assert measured.size_gb.scaled(5520) > measured.size_gb.scaled(3446)
        assert measured.minutes.scaled(5520) > measured.minutes.scaled(3446)
    for measured in (fit, export, model):
        assert measured.size_gb.scaled(5520) == measured.size_gb.scaled(3446)
    assert fit.minutes.scaled(5520) == fit.minutes.scaled(3446)
    assert model.minutes.scaled(5520) > model.minutes.scaled(3446)


def test_general_uses_clean_policy_games_and_the_v4_recipe(candidate, monkeypatch):
    root, tables, states, clean, products = candidate
    examples, pack, fit, export, _, _ = products
    for command, split in zip(examples.commands, ("train", "validation"), strict=True):
        args = _parse(monkeypatch, command, "tools.army_general_data")
        assert args.out == root / "army-data.building"
        assert args.split == split
        assert args.whole_games and not args.steps
        assert args.policy == tables["policy"] and args.policy_games
        assert args.state == states and args.from_state == clean
        assert args.matches is None and args.games is None

    (command,) = pack.commands
    packed = _parse(monkeypatch, command, "tools.army_general_train")
    assert packed.command == "pack" and packed.games == root / "army-data"
    assert packed.packed == root / "army-pack.building"
    assert packed.policy == tables["policy"]
    assert (packed.placed_classes, packed.last_losing_minute) == (9, 18)
    (command,) = fit.commands
    training = _parse(monkeypatch, command, "tools.army_general_train")
    assert training.command == "fit" and training.packed == root / "army-pack"
    assert training.run == root / "army-fit.building"
    assert training.checkpoint == training.run / "state.pt"
    assert (training.width, training.blocks, training.seed) == (128, 10, 0)
    assert (training.steps, training.checks, training.batch) == (24032, 8, 1024)
    assert (training.emd, training.home, training.hide) == (0.9, 0.3, 0.5)
    assert training.without == ["heading"]
    assert (training.births, training.late_share, training.last_minute) == (0.5, 0.39, 18)
    (command,) = export.commands
    exported = _parse(monkeypatch, command, "tools.export_army_general")
    assert exported.packed == root / "army-pack"
    assert exported.run == root / "army-fit"
    assert exported.unit_classes == root / "army-data/unit_kinds.parquet"
    assert exported.policy == tables["policy"]
    assert exported.out == root / "army-export.building/model"
    assert exported.retreat is None


def test_retreat_reads_the_same_games_and_adds_trees_only_to_the_final_model(
    candidate, monkeypatch
):
    root, tables, states, clean, products = candidate
    retreat, model = products[-2:]
    (command,) = retreat.commands
    players = _parse(monkeypatch, command, "tools.learned_retreat_data")
    assert players.source == "players"
    assert players.clean_games == clean / "games.parquet"
    assert players.policy == tables["policy"] and players.policy_games
    assert players.state == states
    assert players.out == root / "retreat-data.building/players-all"
    assert players.spill == root / "retreat-data.building/spill"
    (command,) = model.commands
    trees = _parse(monkeypatch, command, "tools.learned_retreat_train")
    assert trees.folder / trees.players == root / "retreat-data/players-all"
    assert trees.general == root / "army-export/model"
    assert trees.policy == tables["policy"]
    assert trees.out == root / "army-model.building/model"
    assert trees.published == root / "army-model/model"
    assert trees.spill == root / "army-model.building/spill"
    assert trees.cut == 0.8 and trees.device == "cuda"


def _parse(monkeypatch, command, module):
    class Parsed(Exception):
        pass

    parse = argparse.ArgumentParser.parse_args

    def stop_after_parsing(parser, *args, **kwargs):
        raise Parsed(parse(parser, *args, **kwargs))

    assert command[0] == module and all(isinstance(arg, str) for arg in command)
    tool = importlib.import_module(module)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", list(command))
        patch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parsing)
        with pytest.raises(Parsed) as parsed:
            tool.main()
    return parsed.value.args[0]
