import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from reason8.army import general, general_data
from reason8.army.general_data import (
    KNOWLEDGE_SETTINGS,
    MOMENT_KINDS,
    SETTINGS,
    unit_classes_sha256,
)
from reason8.bot import provenance
from reason8.game import maps
from reason8.game.unitdefs import UnitDef
from tests.portable import assert_no_local_paths
from tools import army_general_data
from tools import army_general_train as train
from tools import export_army_general as export


def test_vectors_hold_for_their_files():
    assert export.check(export.SYNTHETIC)["general"] <= export.TOLERANCE


def test_export_supports_both_ping_and_non_ping_models(tmp_path):
    with_pings = tmp_path / "with_pings"
    export.write_synthetic(with_pings, seed=41, pings=True)
    assert export.check(with_pings)["general"] <= export.TOLERANCE
    manifest = json.loads((with_pings / "manifest.json").read_text())
    assert manifest["general"]["outputs"] == ["log_shares", "ping_logits"]
    assert tuple(manifest["pings"]["kinds"]) == general.PING_KINDS
    assert manifest["pings"]["thresholds"] == list(export.DEFAULT_PING_THRESHOLDS)

    without_pings = tmp_path / "without_pings"
    export.write_synthetic(without_pings, seed=41, pings=False)
    assert export.check(without_pings)["general"] <= export.TOLERANCE
    plain = json.loads((without_pings / "manifest.json").read_text())
    assert plain["general"]["outputs"] == ["log_shares"]
    assert "pings" not in plain

    with pytest.raises(ValueError, match="Ping thresholds"):
        export.base_manifest(pings=True, ping_thresholds=(0.4, 0.6, 0.8))
    with pytest.raises(ValueError, match="Ping thresholds"):
        export.base_manifest(pings=True, ping_thresholds=(0.49999999, 0.6, 0.8))
    with pytest.raises(ValueError, match="Ping thresholds"):
        export.base_manifest(pings=True, ping_thresholds=(0.5, 0.6, 0.99999999))


@pytest.mark.parametrize("pings", [True, False])
def test_exported_files_name_nothing_of_the_exporting_machine(tmp_path, pings):
    export.write_synthetic(tmp_path, seed=41, pings=pings)
    assert export.check(tmp_path)["general"] <= export.TOLERANCE
    for path in tmp_path.iterdir():
        assert_no_local_paths(path)


def test_a_bottleneck_general_exports_the_same_contract_every_time(tmp_path):
    torch.manual_seed(7)
    model = general.General(
        width=16,
        blocks=2,
        placed_classes=len(general.PLACED_CLASSES),
        pings=True,
        bottleneck=6,
        attention_layers=1,
        dropout=0.5,
    )
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    on_map = np.zeros((2, general.CELLS), bool)
    on_map[:, :100] = True
    shape = (2, len(general.CHANNELS), general.SIDE, general.SIDE)
    inputs = np.random.default_rng(7).normal(size=shape).astype(np.float32)
    cases = [
        {"inputs": inputs, "on_map": on_map},
        {"inputs": inputs[:1], "on_map": on_map[:1]},  # the library runs one moment at a time
    ]
    export.write_synthetic(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    network = export.write_network(tmp_path, model, cases)

    assert network == {key: manifest["general"][key] for key in ("file", "inputs", "outputs")}
    export.write_manifest(tmp_path, manifest | {"general": network})
    assert export.check(tmp_path)["general"] <= export.TOLERANCE
    assert_no_local_paths(tmp_path / "general.onnx")

    again = tmp_path / "again"
    again.mkdir()
    export.write_network(again, model, cases)
    for name in ("general.onnx", "vectors.json"):
        assert (again / name).read_bytes() == (tmp_path / name).read_bytes()


def test_committed_files_name_nothing_of_the_exporting_machine():
    for path in export.SYNTHETIC.iterdir():
        assert_no_local_paths(path)


def test_manifest_names_the_channels_and_settings_the_training_used():
    manifest = json.loads((export.SYNTHETIC / "manifest.json").read_text())
    channels = manifest["channels"]
    assert (*channels["cells"], *channels["static"], *channels["global"]) == general.CHANNELS
    assert tuple(manifest["classes"]) == general.PLACED_CLASSES
    assert manifest["settings"] == {**SETTINGS, "last_frame": None}
    assert manifest["knowledge"] == KNOWLEDGE_SETTINGS
    assert tuple(manifest["moment_kinds"]) == MOMENT_KINDS
    assert manifest["played_horizon"] == general.HORIZONS[export.PLAYED_HORIZON]


def test_the_opponent_across_the_front_is_a_start_spot_paired_one_to_one():
    starts = pl.DataFrame(
        {
            "team": [0, 1, 2, 3],
            "ally_team": [0, 0, 1, 1],
            "x": [1000.0, 5000.0, 1200.0, 4800.0],
            "z": [1000.0, 1500.0, 9000.0, 9500.0],
        }
    )
    # the spots of the other side, with one nobody took (spot 4 for ally team 0)
    enemy_starts = pl.DataFrame(
        {
            "ally_team": [0, 0, 0, 1, 1],
            "spot": [2, 3, 4, 0, 1],
            "x": [1200.0, 4800.0, 3000.0, 1000.0, 5000.0],
            "z": [9000.0, 9500.0, 9200.0, 1000.0, 1500.0],
        }
    )
    pairs = general.across_front("All That Glitters v2.2.3", starts, enemy_starts, (6144, 10240))
    assert pairs == {0: 2, 1: 3, 2: 0, 3: 1}


def test_earth_movers_distance_is_how_far_the_metal_moves():
    distances = general.cell_distances(torch.device("cpu"))
    here = torch.zeros(2, general.CELLS)
    there = torch.zeros(2, general.CELLS)
    here[0, 0] = 1
    there[0, 0] = 1
    here[1, 0] = 1
    there[1, 0] = 0.5
    there[1, 2] = 0.5
    result = general.earth_movers(here, there, distances)
    torch.testing.assert_close(result, torch.tensor([0.0, 1024.0]), rtol=1e-5, atol=5)


def test_only_simultaneous_triggers_set_the_first_moments_kinds():
    import duckdb

    from reason8.army.general_data import SQL

    with duckdb.connect() as connection:
        for name, value in {
            **SETTINGS,
            "moment_kinds": list(MOMENT_KINDS),
            "game": 1,
            "game_end_frame": 5000,
        }.items():
            connection.execute(f"set variable {name} = ?", [value])
        connection.execute("""
            create table teams as select 1 as team;
            create table events as select * from (values
                (1,1051,'help'), (1,1051,'ping'), (1,1052,'loss')) t(team,frame,kind);
            create table general_lives as select 1 as team, true as is_army, 10 as metal,
                0 as available_frame, 5000 as until_frame;
        """)
        connection.execute((SQL / "05_moments.sql").read_text())
        assert connection.sql(
            "select frame, kinds from candidate_moments where not tick"
        ).fetchall() == [(1051, ["help", "ping"])]


@pytest.mark.parametrize("share", [np.nan, np.inf, -np.inf])
def test_predictions_require_finite_shares_on_the_map(share):
    mask = np.array([[True, False]])
    predictions = np.array([share, -np.inf]).reshape(1, 1, 1, 2)
    with pytest.raises(ValueError, match="non-finite share on the map"):
        export.validate_predictions(predictions, mask)


@pytest.mark.parametrize("share", [np.nan, np.inf, 0.0])
def test_predictions_require_negative_infinity_off_the_map(share):
    mask = np.array([[True, False]])
    predictions = np.array([0.0, share]).reshape(1, 1, 1, 2)
    with pytest.raises(ValueError, match="cell off the map has a share"):
        export.validate_predictions(predictions, mask)


def test_check_verifies_vectors_sha256(tmp_path):
    from pathlib import Path

    exported = tmp_path / "army_general"
    exported.mkdir()
    for path in Path("tests/models/army_general").iterdir():
        (exported / path.name).write_bytes(path.read_bytes())
    (exported / "vectors.json").write_text("{}\n")
    with pytest.raises(ValueError, match="vectors.json: SHA-256"):
        export.check(exported)


def test_the_retreat_of_another_general_comes_with_its_files_checked(tmp_path):
    import hashlib
    import shutil
    from pathlib import Path

    exported = tmp_path / "new"
    shutil.copytree(Path("tests/models/army_general"), exported)
    older = tmp_path / "older"
    older.mkdir()
    files = {"trees": "retreat_trees.json", "units": "retreat_units.json"}
    retreat = {"cut": 0.8, "inputs": ["metal"]}
    for key, name in files.items():
        content = f'{{"{key}": true}}\n'.encode()
        (older / name).write_bytes(content)
        retreat[key] = {"file": name, "sha256": hashlib.sha256(content).hexdigest()}
    (older / "manifest.json").write_text(json.dumps({"retreat": retreat}))
    export.carry_retreat(exported, older)
    manifest = json.loads((exported / "manifest.json").read_text())
    assert manifest["retreat"] == retreat
    assert (exported / "retreat_units.json").read_bytes() == (
        older / "retreat_units.json"
    ).read_bytes()
    export.check(exported)
    (older / "retreat_trees.json").write_text("{}\n")
    with pytest.raises(ValueError, match="retreat_trees.json: not the SHA-256"):
        export.carry_retreat(tmp_path / "new", older)


def test_a_general_without_scouts_keeps_the_input_layout(tmp_path):
    export.write_synthetic(tmp_path, placed_classes=len(general.CLASSES))
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert tuple(manifest["classes"]) == general.CLASSES
    assert manifest["channels"] == export.base_manifest()["channels"]
    assert export.check(tmp_path)["general"] < export.TOLERANCE


def test_scouts_leave_the_army_score_alone():
    scout = general.PLACED_CLASSES.index("scout")
    metal = torch.zeros(1, len(general.PLACED_CLASSES))
    metal[0, 0], metal[0, scout] = 10, 100
    shares = torch.zeros(1, len(general.PLACED_CLASSES), 2)
    shares[0, 0, 0] = shares[0, scout, 1] = 1
    assert torch.equal(general.army_shares(shares, metal), shares[:, 0])


def test_manifest_lists_only_the_channels_the_network_reads():
    kept = tuple(name for name in general.CHANNELS if name not in general.HEADING_CHANNELS)
    channels = export.base_manifest(channels=kept)["channels"]
    assert (*channels["cells"], *channels["static"], *channels["global"]) == kept
    with pytest.raises(ValueError, match="not in the order"):
        export.base_manifest(channels=(general.GLOBAL[0], general.CELL_CHANNELS[0]))


def test_packing_scout_destinations_does_not_change_any_input(tmp_path, monkeypatch):
    _flat_ground(monkeypatch)
    _write_game(tmp_path / "1")
    spots = pl.DataFrame({"map": ["All That Glitters"], "x": [400], "z": [400]})
    old, new = (
        general.OnDevice(
            general.pack(tmp_path, [1], spots, placed_classes=count), torch.device("cpu")
        )
        for count in (len(general.CLASSES), len(general.PLACED_CLASSES))
    )
    moments = torch.tensor([0])
    scout = general.PLACED_CLASSES.index("scout")
    assert torch.equal(old.inputs(moments), new.inputs(moments))
    assert torch.equal(old.class_targets(moments), new.class_targets(moments)[:, :scout])
    assert new.class_metal[0, scout] == 20
    assert new.class_targets(moments)[0, scout, 2, 2 * general.SIDE + 1] == 1


@pytest.mark.parametrize("custom_policy", [False, True])
def test_repacking_without_first_preserves_disjoint_evaluation_games(
    tmp_path, monkeypatch, custom_policy
):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    _flat_ground(monkeypatch)
    _write_spots(tmp_path)
    policy = None
    if custom_policy:
        policy = (tmp_path / "datasets/policy_v2").rename(tmp_path / "policy-sample")
    games = tmp_path / "games"
    packed = tmp_path / "packed"
    first = tmp_path / "first"
    (first / "validation").mkdir(parents=True)
    (first / "validation/2.steps").touch()
    for name in ("train/1", "validation/2", "validation/3"):
        _write_game(games / name)
        (games / name / "done.json").write_text(
            json.dumps(
                {
                    "unit_classes_sha256": "abc",
                    "whole_games": True,
                    "extraction_sha256": army_general_data.extraction_sha256(),
                    "inputs_sha256": "test",
                    "outputs": army_general_data.output_sizes(games / name),
                }
            )
        )

    train.pack(
        games, packed, placed_classes=len(general.PLACED_CLASSES), first=first, policy=policy
    )
    with pytest.raises(ValueError, match="already has a validation split"):
        train.pack(games, packed, placed_classes=len(general.PLACED_CLASSES), first=None)

    for name, match in (("train", 1), ("heldout", 2), ("validation", 3)):
        split = general.Packed.load(packed / name)
        assert split.moments["match_id"].to_list() == [match]
        assert split.unit_classes_sha256 == "abc"
    assert json.loads((packed / "pack.json").read_text())["starts"] == "map_spots"


@pytest.mark.parametrize("validation_hash", ["different", ""])
def test_pack_rejects_mixed_unit_classes_before_writing(tmp_path, validation_hash):
    for name, digest in (("train/1", "abc"), ("validation/2", validation_hash)):
        game = tmp_path / name
        game.mkdir(parents=True)
        (game / "done.json").write_text(
            json.dumps({"unit_classes_sha256": digest, "whole_games": True})
        )
    with pytest.raises(ValueError, match="unit classes differ between games"):
        train.pack(
            tmp_path, tmp_path / "packed", placed_classes=len(general.PLACED_CLASSES), first=None
        )
    assert not (tmp_path / "packed").exists()


def test_export_requires_the_training_unit_classes_even_with_an_override(tmp_path, monkeypatch):
    _flat_ground(monkeypatch)
    _write_spots(tmp_path)
    table = tmp_path / "classes.parquet"
    kinds = pl.DataFrame(
        {
            "unit_def": ["armscab", "armflea"],
            "class": ["support", "scout"],
            "metal": [1150, 21],
            "extractor": [False, False],
        }
    )
    settings = {
        "placed_classes": len(general.PLACED_CLASSES),
        "unit_classes_sha256": unit_classes_sha256(kinds),
    }
    kinds.with_columns(pl.col("class").replace("support", "artillery")).write_parquet(table)
    with pytest.raises(ValueError, match="unit classes differ from training"):
        export.write_tables(tmp_path, tmp_path / "datasets", settings, unit_classes=table)
    assert not (tmp_path / "unit_classes.json").exists()

    kinds.reverse().write_parquet(table)
    policy = (tmp_path / "datasets/policy_v2").rename(tmp_path / "policy-sample")
    export.write_tables(
        tmp_path, tmp_path / "datasets", settings, unit_classes=table, policy=policy
    )
    assert json.loads((tmp_path / "maps.json").read_text())["metal_spots"] == {
        "All That Glitters": [[400.0, 400.0]]
    }
    assert export.file_sha256(tmp_path / "unit_classes.json") == settings["unit_classes_sha256"]


def test_only_legacy_default_export_can_omit_the_training_hash(tmp_path, monkeypatch):
    _flat_ground(monkeypatch)
    _write_spots(tmp_path)
    datasets = tmp_path / "datasets"
    table = datasets / "army_v5/unit_classes.parquet"
    table.parent.mkdir()
    pl.DataFrame(
        {"unit_def": ["armflea"], "class": ["scout"], "metal": [21], "extractor": [False]}
    ).write_parquet(table)
    with pytest.raises(ValueError, match="did not record unit classes"):
        export.write_tables(tmp_path, datasets, {}, unit_classes=table)
    with pytest.raises(ValueError, match="did not record unit classes"):
        export.write_tables(tmp_path, datasets, {"placed_classes": len(general.PLACED_CLASSES)})
    export.write_tables(tmp_path, datasets, {})
    assert json.loads((tmp_path / "unit_classes.json").read_text())["armflea"]["class"] == "scout"


def test_maps_carry_each_cells_ground_as_the_examples_round_it(tmp_path, monkeypatch):
    ground = np.full((10, 6, len(general.TERRAIN)), 1 / 3, np.float32)
    monkeypatch.setattr(export.terrain, "cell_terrain", lambda name, cell: ground)
    _write_spots(tmp_path)
    table = tmp_path / "datasets/army_v5/unit_classes.parquet"
    table.parent.mkdir()
    pl.DataFrame(
        {"unit_def": ["armflea"], "class": ["scout"], "metal": [21], "extractor": [False]}
    ).write_parquet(table)
    export.write_tables(tmp_path, tmp_path / "datasets", {})
    maps = json.loads((tmp_path / "maps.json").read_text())
    assert "start_spots" not in maps
    written = np.array(maps["terrain"]["All That Glitters"])
    assert written.shape == ground.shape
    np.testing.assert_allclose(written, np.float16(1 / 3), rtol=1e-5)


def test_maps_carry_the_start_spots_numbered_as_the_examples_number_them(tmp_path, monkeypatch):
    monkeypatch.setattr(
        export.terrain, "cell_terrain", lambda name, cell: np.zeros((10, 6, 3), np.float32)
    )

    def point(name, x, z):
        return maps.SpawnPoint(id=name, x=x, z=z, role=None)

    two_sides = maps.Layout(
        2,
        2,
        (
            (point("P1", 1000.0, 1000.0), point("P2", 5000.0, 1000.0)),
            (point("P3", 5100.0, 9100.0), point("P4", 900.0, 9300.0)),
        ),
    )
    four_sides = maps.Layout(4, 1, tuple((point(f"Q{n}", n, n),) for n in range(4)))
    listed = {
        "All That Glitters": maps.MapMetadata(
            maps.StartPositions((four_sides, two_sides)), None, {}
        )
    }
    monkeypatch.setattr(maps, "load_map_list", lambda path=None: listed)
    _write_spots(tmp_path)
    table = tmp_path / "datasets/army_v5/unit_classes.parquet"
    table.parent.mkdir()
    pl.DataFrame(
        {"unit_def": ["armflea"], "class": ["scout"], "metal": [21], "extractor": [False]}
    ).write_parquet(table)
    export.write_tables(tmp_path, tmp_path / "datasets", {}, start_spots=True)
    (written,) = json.loads((tmp_path / "maps.json").read_text())["start_spots"][
        "All That Glitters"
    ]
    assert written["players_per_side"] == 2
    teams = pl.DataFrame({"team": [0, 1, 2, 3], "ally_team": [0, 0, 1, 1]})
    numbered = general_data.start_spots("All That Glitters", teams, 7).sort("spot")
    flattened = [spot for side in written["sides"] for spot in side]
    assert flattened == [list(row) for row in numbered.select("x", "z").iter_rows()]
    assert [len(side) for side in written["sides"]] == [2, 2]


@pytest.mark.parametrize(
    ("checkpoint", "pack", "expected"),
    [
        ({"starts": "map_spots"}, {}, "map_spots"),
        ({}, {"starts": "map_spots"}, "map_spots"),
        ({"starts": "script"}, {}, "script"),
        ({}, {}, None),
    ],
)
def test_the_start_rule_is_the_one_the_training_recorded(tmp_path, checkpoint, pack, expected):
    settings = checkpoint | {"pack_sha256": _write_pack(tmp_path, pack)}
    assert export.recorded_start_rule(settings, tmp_path) == expected
    manifest = export.base_manifest(starts=expected)
    assert manifest.get("starts") == ("map_spots" if expected == "map_spots" else None)


def test_a_checkpoint_takes_no_rule_from_a_pack_it_did_not_train_on(tmp_path):
    _write_pack(tmp_path, {"starts": "map_spots"})
    assert export.recorded_start_rule({"pack_sha256": "another pack"}, tmp_path) is None


def test_a_pack_of_the_current_examples_must_record_its_start_rule(tmp_path):
    current = {"extraction_sha256": army_general_data.extraction_sha256(), "steps": False}
    settings = {"pack_sha256": _write_pack(tmp_path, current)}
    with pytest.raises(ValueError, match="pass --games"):
        export.recorded_start_rule(settings, tmp_path)


def test_the_examples_give_the_rule_of_a_pack_without_its_record(tmp_path):
    for name in ("train/1", "validation/2"):
        (tmp_path / "games" / name).mkdir(parents=True)
        (tmp_path / "games" / name / "enemy_starts.parquet").write_bytes(b"")
    pack = {
        "extraction_sha256": army_general_data.extraction_sha256(),
        "steps": False,
        "splits": {"train": [1], "heldout": [2]},
    }
    settings = {"pack_sha256": _write_pack(tmp_path, pack)}
    assert export.recorded_start_rule(settings, tmp_path, tmp_path / "games") == "map_spots"


@pytest.mark.parametrize(
    ("checkpoint", "pack"),
    [({"starts": "map_spots"}, {"starts": "script"}), ({"starts": "map_spot"}, {})],
)
def test_other_or_unknown_start_rules_are_refused(tmp_path, checkpoint, pack):
    settings = checkpoint | {"pack_sha256": _write_pack(tmp_path, pack)}
    with pytest.raises(ValueError, match="record other enemy starts|unknown rule"):
        export.recorded_start_rule(settings, tmp_path)


def test_the_examples_start_rule_is_read_from_their_enemy_starts(tmp_path):
    spots, script = tmp_path / "spots", tmp_path / "script"
    for folder in (spots, script):
        folder.mkdir()
    (spots / "enemy_starts.parquet").write_bytes(b"")
    assert train.start_rule([spots, spots]) == "map_spots"
    assert train.start_rule([script]) == "script"
    with pytest.raises(ValueError, match="both rules"):
        train.start_rule([spots, script])


def test_an_export_refuses_a_map_without_start_spots_for_two_sides(tmp_path, monkeypatch):
    monkeypatch.setattr(maps, "load_map_list", lambda path=None: {})
    with pytest.raises(ValueError, match="All That Glitters: the map list has no start spots"):
        export.map_start_spots(["All That Glitters"])


def _flat_ground(monkeypatch):
    """Maps of level, dry, passable ground, for tests without the maps' archives."""
    monkeypatch.setattr(
        general.terrain,
        "cell_terrain",
        lambda name, cell: np.array([[[0.0, 0.0, 1.0]] * 12] * 12, np.float32),
    )


def _write_pack(directory, description) -> str:
    """A pack.json of `description` in `directory`, with the SHA-256 a training records."""
    manifest = directory / "pack.json"
    manifest.write_text(json.dumps(description))
    return export.file_sha256(manifest)


def _write_spots(directory):
    policy = directory / "datasets/policy_v2"
    policy.mkdir(parents=True)
    pl.DataFrame({"map": ["All That Glitters"], "spot": [0], "x": [400], "z": [400]}).write_parquet(
        policy / "metal_spots.parquet"
    )


def _write_game(game):
    game.mkdir(parents=True)
    moment = {"team": 0, "frame": 900}
    pl.DataFrame(
        [
            {
                **moment,
                "match_id": int(game.name),
                "columns": 6,
                "rows": 10,
                "map": "All That Glitters",
                "tick": True,
                "kinds": [],
                "metal": 100.0,
                "units": 1,
            }
        ]
    ).write_parquet(game / "moments.parquet")
    pl.DataFrame([{"team": 0, "ally_team": 0, "x": 400, "z": 400}]).write_parquet(
        game / "starts.parquet"
    )
    pl.DataFrame([{"ally_team": 0, "spot": 1, "x": 5600.0, "z": 9600.0}]).write_parquet(
        game / "enemy_starts.parquet"
    )
    pl.DataFrame(
        [
            {**moment, "cx": 0, "cz": 0, "name": "own_army", "value": 100.0},
            {**moment, "cx": 1, "cz": 0, "name": "own_scouts", "value": 20.0},
        ],
        schema_overrides={"value": pl.Float32},
    ).write_parquet(game / "cells.parquet")
    pl.DataFrame(
        [
            {
                **moment,
                "cx": int(scout),
                "cz": index,
                "class": "scout" if scout else "raider",
                "is_scout": scout,
                "metal": 20.0 if scout else 100.0,
                "horizon": horizon,
            }
            for scout in (False, True)
            for index, horizon in enumerate(general.HORIZONS)
        ]
    ).write_parquet(game / "targets.parquet")


def test_an_aircraft_that_only_fights_aircraft_is_a_fighter(tmp_path, monkeypatch):
    monkeypatch.setattr(general_data, "game_unit_defs", lambda content_dir, game: {})
    army_classes = pl.DataFrame(
        {
            "unit_def": ["armfig", "armthund", "armpw"],
            "class": ["air", "air", "raider"],
            "detail": ["fighter", "bomber", None],
            "metal": [80.0, 150.0, 54.0],
            "extractor": [False, False, False],
            "range": [500.0, 100.0, 180.0],
        }
    )
    found = general_data.general_kinds(army_classes, tmp_path, ["a game"])
    assert found["class"].to_list() == ["fighter", "air", "raider"]


def unit_kinds(*names: str) -> pl.DataFrame:
    return pl.DataFrame({"unit_def": names})


def test_kinds_say_what_the_newest_game_shows_an_enemy(tmp_path, monkeypatch):
    versions = {
        "game 1": {
            "cormaw": UnitDef("cormaw", {"decoyfor": "corfort"}),
            "armclaw": UnitDef("armclaw", {"decoyfor": "armdrag"}),
        },
        "game 2": {
            "cormaw": UnitDef("cormaw", {"decoyfor": "cordrag"}),
            "armpw": UnitDef("armpw", {}),
        },
    }
    monkeypatch.setattr(general_data, "game_unit_defs", lambda content, game: versions[game])
    kinds = unit_kinds("cormaw", "cordrag", "armclaw", "armdrag", "armpw", "corfort")
    found = general_data.with_disguises(kinds, tmp_path, ["game 1", "game 2"])
    assert found["shown_as"].to_list() == ["cordrag", None, "armdrag", None, None, None]


def test_only_the_disguises_of_types_played_need_a_kind(tmp_path, monkeypatch):
    units = {
        "corscavdtf": UnitDef("corscavdtf", {"decoyfor": "scavdrag"}),
        "cormaw": UnitDef("cormaw", {"decoyfor": "cordrag"}),
        "armclaw": UnitDef("armclaw", {"decoyfor": "armdrag"}),
    }
    monkeypatch.setattr(general_data, "game_unit_defs", lambda content, game: units)
    names = unit_kinds("corscavdtf", "cormaw", "armclaw", "armdrag", "armpw")
    kinds = general_data.with_disguises(names, tmp_path, ["a game"])

    general_data.check_disguises(kinds, ["armclaw", "armpw"])
    with pytest.raises(ValueError, match=r"No unit kinds for \['cordrag'\]"):
        general_data.check_disguises(kinds, ["armclaw", "armpw", "cormaw"])


def test_disguises_are_searched_again_only_when_the_classes_change(tmp_path, monkeypatch):
    shown = {"tower": "wall"}
    searches = []

    def unit_defs(content, game):
        searches.append(game)
        return {name: UnitDef(name, {"decoyfor": wall}) for name, wall in shown.items()}

    monkeypatch.setattr(general_data, "game_unit_defs", unit_defs)
    path = tmp_path / "answering" / "unit_disguises.parquet"

    def disguises(kinds, *, games=("game 1", "game 2"), signature="classes 1"):
        searches.clear()
        found = general_data.cached_disguises(
            path, kinds, content=tmp_path, games=games, classes_signature=signature
        )
        assert found.equals(kinds.with_columns(shown_as=found["shown_as"]))
        return found["shown_as"].to_list()

    # no version has the files of "unknown", so all of them are searched
    kinds = unit_kinds("tower", "wall", "fort", "unknown")
    assert disguises(kinds) == ["wall", None, None, None]
    assert searches == ["game 2", "game 1"]
    shown["tower"] = "fort"
    assert disguises(kinds) == ["wall", None, None, None]
    assert searches == []

    assert disguises(kinds, signature="classes 2") == ["fort", None, None, None]
    assert searches == ["game 2", "game 1"]
    assert disguises(kinds, games=["game 3"], signature="classes 2") == ["fort", None, None, None]
    assert searches == ["game 3"]
    fewer = unit_kinds("fort", "tower", "unknown")
    assert disguises(fewer, games=["game 3"], signature="classes 2") == [None, "fort", None]
    assert searches == ["game 3"]
    assert [file.name for file in path.parent.iterdir()] == [path.name]


def test_disguises_of_games_given_once_are_found_and_kept(tmp_path, monkeypatch):
    units = {"tower": UnitDef("tower", {"decoyfor": "wall"})}
    monkeypatch.setattr(general_data, "game_unit_defs", lambda content, game: units)
    path = tmp_path / "unit_disguises.parquet"
    games = ["game 1", "game 2"]

    def disguises(selected):
        return general_data.cached_disguises(
            path,
            unit_kinds("tower", "wall"),
            content=tmp_path,
            games=selected,
            classes_signature="classes",
        )["shown_as"].to_list()

    assert disguises(game for game in games) == ["wall", None]
    assert pl.read_parquet(path)["shown_as"].to_list() == ["wall", None]
    units.clear()
    assert disguises(games) == ["wall", None]


def test_disguises_replaced_while_read_do_not_mix_with_the_older_signature(tmp_path, monkeypatch):
    units = {"tower": UnitDef("tower", {"decoyfor": "wall"})}
    monkeypatch.setattr(general_data, "game_unit_defs", lambda content, game: units)
    path, newer = tmp_path / "unit_disguises.parquet", tmp_path / "newer.parquet"

    def disguises(file, signature):
        return general_data.cached_disguises(
            file,
            unit_kinds("tower", "wall", "fort"),
            content=tmp_path,
            games=["a game"],
            classes_signature=signature,
        )["shown_as"].to_list()

    assert disguises(path, "classes 1") == ["wall", None, None]
    units["tower"] = UnitDef("tower", {"decoyfor": "fort"})
    assert disguises(newer, "classes 2") == ["fort", None, None]
    read_metadata = pl.read_parquet_metadata

    def read_metadata_then_replace(source):
        found = read_metadata(source)
        newer.replace(path)
        return found

    monkeypatch.setattr(general_data.pl, "read_parquet_metadata", read_metadata_then_replace)
    assert disguises(path, "classes 1") == ["wall", None, None]
    assert not newer.exists()


def test_the_librarys_unit_classes_leave_out_what_enemies_are_shown():
    kinds = pl.DataFrame(
        {"unit_def": ["cormaw"], "class": ["defence"], "metal": [290.0], "extractor": [False]}
    )
    disguised = kinds.with_columns(shown_as=pl.lit("cordrag"))
    assert general_data.unit_classes_json(disguised) == general_data.unit_classes_json(kinds)


@pytest.mark.parametrize("validation_window", [False, None])
def test_pack_rejects_mixed_or_unknown_windows(tmp_path, validation_window):
    for name, window in (("train/1", True), ("validation/2", validation_window)):
        game = tmp_path / name
        game.mkdir(parents=True)
        (game / "done.json").write_text(
            json.dumps({"unit_classes_sha256": "abc", "whole_games": window})
        )
    with pytest.raises(ValueError, match="extraction windows"):
        train.pack(
            tmp_path, tmp_path / "packed", placed_classes=len(general.PLACED_CLASSES), first=None
        )


def _step_examples(root, steps_by_game, recipe_steps):
    for name, steps in steps_by_game:
        game = root / name
        game.mkdir(parents=True)
        (game / "done.json").write_text(
            json.dumps(
                {
                    "unit_classes_sha256": "abc",
                    "whole_games": True,
                    "steps": steps,
                    "extraction_sha256": army_general_data.extraction_sha256(steps=recipe_steps),
                    "inputs_sha256": "inputs",
                    "outputs": {},
                }
            )
        )


def test_pack_rejects_step_and_tick_examples_together(tmp_path):
    _step_examples(tmp_path / "games", [("train/1", True), ("validation/2", False)], False)
    with pytest.raises(ValueError, match="step and tick moments mixed"):
        train.pack(
            tmp_path / "games",
            tmp_path / "packed",
            placed_classes=len(general.PLACED_CLASSES),
            first=None,
        )


def test_step_examples_are_judged_by_the_recipe_with_the_answers(tmp_path):
    assert army_general_data.extraction_sha256(steps=True) != army_general_data.extraction_sha256()
    # step examples carrying the recipe of tick examples are stale
    _step_examples(tmp_path / "games", [("train/1", True), ("validation/2", True)], False)
    with pytest.raises(ValueError, match="stale or incomplete"):
        train.pack(
            tmp_path / "games",
            tmp_path / "packed",
            placed_classes=len(general.PLACED_CLASSES),
            first=None,
        )


def test_an_old_pack_fails_before_loading_it_onto_the_device(tmp_path):
    np.savez(
        tmp_path / "arrays.npz",
        static=np.zeros((1, 9, general.CELLS)),
        globals=np.zeros((1, 5)),
        class_metal=np.zeros((1, 8)),
    )
    with pytest.raises(ValueError, match="repack the split"):
        general.Packed.load(tmp_path)


def test_a_manifest_says_the_general_reads_the_whole_game():
    assert export.base_manifest()["settings"] == {**SETTINGS, "last_frame": None}


@pytest.fixture
def exported_window(small_training, tmp_path, monkeypatch):
    """Trains with options on a pack that records `whole_games` and exports up to the check
    of the window, which raises LookupError once it passed."""

    def train_and_export(*options, whole_games):
        pack = tmp_path / "pack.json"
        pack.write_text(json.dumps(json.loads(pack.read_text()) | {"whole_games": whole_games}))
        train.main([*small_training, *options])
        export.export(tmp_path / "out", tmp_path / "run", tmp_path)

    def stop_at_the_next_step(*_):
        raise LookupError("the training window was accepted")

    monkeypatch.setattr(export, "recorded_start_rule", stop_at_the_next_step)
    return train_and_export


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(["--last-minute", "18", "--late-share", "0.5"], id="with late moments"),
        pytest.param(["--last-minute", "0"], id="every moment"),
    ],
)
def test_a_general_trained_on_whole_games_is_exported(exported_window, options):
    with pytest.raises(LookupError, match="was accepted"):
        exported_window(*options, whole_games=True)


@pytest.mark.parametrize("whole_games", [False, None], ids=["cut games", "no record"])
def test_every_moment_of_cut_games_is_not_whole_games(exported_window, whole_games):
    with pytest.raises(ValueError, match="examples stop at 18:00"):
        exported_window("--last-minute", "0", whole_games=whole_games)


def test_a_general_trained_up_to_a_minute_is_not_exported(exported_window):
    with pytest.raises(ValueError, match="minute 18.0 only"):
        exported_window("--last-minute", "18", whole_games=True)


def test_another_pack_cannot_vouch_for_the_games(exported_window, tmp_path):
    with pytest.raises(LookupError):
        exported_window("--last-minute", "0", whole_games=True)
    pack = tmp_path / "pack.json"
    pack.write_text(json.dumps(json.loads(pack.read_text()) | {"summary": "another"}))
    with pytest.raises(ValueError, match="not the pack"):
        export.export(tmp_path / "out", tmp_path / "run", tmp_path)


def test_a_late_share_too_small_for_one_example_is_refused(small_training):
    # a batch of 2, of which a fifth rounds to none
    with pytest.raises(ValueError, match="puts no example in a batch of 2"):
        train.main([*small_training, "--late-share", "0.2"])


@pytest.fixture
def small_training(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    _flat_ground(monkeypatch)
    (tmp_path / "pack.json").write_text(
        json.dumps({"extraction_sha256": army_general_data.extraction_sha256()})
    )
    for match in (1, 2):
        _write_game(tmp_path / str(match))
    spots = pl.DataFrame({"map": ["All That Glitters"], "x": [400], "z": [400]})
    packed = general.pack(tmp_path, [1, 2], spots, unit_classes_sha256="original")
    packed.moments = packed.moments.with_columns(frame=pl.Series([900, 36000]), won=True)
    for split in ("train", "heldout"):
        packed.save(tmp_path / split)
    return [
        "fit",
        str(tmp_path),
        str(tmp_path / "run"),
        "--steps",
        "2",
        "--checks",
        "1",
        "--batch",
        "2",
        "--width",
        "4",
        "--blocks",
        "1",
        "--checkpoint",
        str(tmp_path / "state.pt"),
    ]


@pytest.mark.parametrize("recorded", [{"starts": "map_spots"}, {}])
def test_a_checkpoint_keeps_the_start_rule_its_pack_recorded(small_training, tmp_path, recorded):
    manifest = tmp_path / "pack.json"
    manifest.write_text(json.dumps(json.loads(manifest.read_text()) | recorded))
    train.main(small_training)
    saved = torch.load(tmp_path / "run" / "model.pt", map_location="cpu")
    assert saved["settings"]["starts"] == recorded.get("starts")


def test_a_bottleneck_training_resumes_and_loads_as_it_was_trained(small_training, tmp_path):
    settings = ["--bottleneck", "2", "--attention-layers", "1", "--dropout", "0.1"]
    files = ["--cpu-inputs", "--inputs-folder", str(tmp_path / "inputs")]
    train.main([*small_training, *settings, *files])
    first = torch.load(tmp_path / "run" / "model.pt", map_location="cpu")["state"]
    train.main([*small_training, *settings])  # already complete: loads the checkpoint
    model, loaded = train.load_model(tmp_path / "run", torch.device("cpu"))
    assert (loaded["bottleneck"], loaded["attention_layers"], loaded["dropout"]) == (2, 1, 0.1)
    assert not model.training
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, first[name])


def test_a_training_records_its_command_without_paths_of_the_machine(
    small_training, tmp_path, tmp_path_factory, monkeypatch
):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    elsewhere = tmp_path_factory.mktemp("disk", numbered=False)
    train.main([*small_training, "--cpu-inputs", "--inputs-folder", str(elsewhere)])
    record = json.loads((tmp_path / "run" / "history.json").read_text())
    assert record["command"] == (
        "python -m tools.army_general_train fit $DATA_DIR $DATA_DIR/run --steps 2 --checks 1 "
        "--batch 2 --width 4 --blocks 1 --checkpoint $DATA_DIR/state.pt "
        "--cpu-inputs --inputs-folder <disk>"
    )
    assert record["code"] == provenance.code_version()
    assert "command" not in record["settings"]  # these go into the manifest the bot gets


@pytest.mark.parametrize("finished", [True, False], ids=["finished", "interrupted"])
@pytest.mark.parametrize("legacy", [False, True], ids=["recorded", "legacy"])
def test_a_resumed_training_is_not_credited_to_the_later_code(
    small_training, tmp_path, monkeypatch, finished, legacy
):
    options = [*small_training, "--checks", "2"]
    first, later = ({"commit": digit * 40, "dirty": False} for digit in "12")
    monkeypatch.setattr(provenance, "code_version", lambda: first)
    if finished:
        train.main(options)
    else:
        save = torch.save

        def stop_after_the_first_check(state, path):
            save(state, path)
            Path(path).replace(tmp_path / "state.pt")
            raise KeyboardInterrupt

        with monkeypatch.context() as interrupted:
            interrupted.setattr(torch, "save", stop_after_the_first_check)
            with pytest.raises(KeyboardInterrupt):
                train.main(options)
    checkpoint = torch.load(tmp_path / "state.pt", map_location="cpu")
    assert checkpoint["checks"] == (2 if finished else 1)
    if legacy:
        del checkpoint["made_by"]
        torch.save(checkpoint, tmp_path / "state.pt")

    monkeypatch.setattr(provenance, "code_version", lambda: later)
    train.main([*options, "--cpu-inputs"])

    record = json.loads((tmp_path / "run" / "history.json").read_text())
    assert len(record["history"]) == 2
    if legacy:
        assert not {"command", "code"} & set(record)
        return
    assert record["code"] == first
    assert record["command"].endswith("--checks 2")


def test_a_checkpoint_from_before_bottleneck_blocks_resumes_as_dense(small_training, tmp_path):
    train.main(small_training)
    trained = torch.load(tmp_path / "run" / "model.pt", map_location="cpu")["state"]
    checkpoint = tmp_path / "state.pt"
    saved = torch.load(checkpoint, map_location="cpu")
    for name in ("bottleneck", "attention_layers", "attention_heads", "dropout"):
        del saved["arguments"][name]
    torch.save(saved, checkpoint)

    train.main(small_training)

    model, settings = train.load_model(tmp_path / "run", torch.device("cpu"))
    assert settings["resumed_at_checks"] == [1]
    torch.testing.assert_close(dict(model.state_dict()), dict(trained), rtol=0, atol=0)
    for changed in (["--bottleneck", "2"], ["--rate", "1e-3"], ["--seed", "1"]):
        with pytest.raises(ValueError, match="training with other arguments"):
            train.main([*small_training, *changed])


def test_files_for_inputs_on_the_gpu_are_refused(small_training, tmp_path):
    with pytest.raises(ValueError, match="needs --cpu-inputs"):
        train.main([*small_training, "--inputs-folder", str(tmp_path / "inputs")])


def test_only_selected_games_supply_late_wins(small_training):
    with pytest.raises(ValueError, match="No winning side's moments"):
        train.main([*small_training, "--train-games", "1", "--late-share", "0.5"])


def test_a_completed_checkpoint_cannot_relabel_the_model_after_repacking(small_training, tmp_path):
    train.main(small_training)
    for split in ("train", "heldout"):
        np.save(tmp_path / split / "arrays/unit_classes_sha256.npy", "changed")
    with pytest.raises(ValueError, match="checkpoint unit classes differ"):
        train.main(small_training)


def test_a_checkpoint_cannot_resume_on_other_games_with_the_same_classes(small_training, tmp_path):
    train.main(small_training)
    manifest = tmp_path / "pack.json"
    changed = json.loads(manifest.read_text())
    changed["examples_sha256"] = "changed"
    manifest.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="packed examples changed"):
        train.main(small_training)


def test_packing_refuses_examples_from_before_the_visibility_fix(tmp_path):
    for name in ("train/1", "validation/2"):
        game = tmp_path / name
        game.mkdir(parents=True)
        (game / "done.json").write_text(
            json.dumps({"unit_classes_sha256": "abc", "whole_games": True})
        )
    with pytest.raises(ValueError, match="stale or incomplete"):
        train.pack(
            tmp_path, tmp_path / "packed", placed_classes=len(general.PLACED_CLASSES), first=None
        )
