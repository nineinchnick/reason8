import json

import numpy as np
import polars as pl
import pytest
import torch

from reason8.army import general
from reason8.army.general_data import MOMENT_KINDS, SETTINGS
from tools import export_army_general as export


def test_vectors_hold_for_their_files():
    assert export.check(export.SYNTHETIC)["general"] <= export.TOLERANCE


def test_manifest_names_the_channels_and_settings_the_training_used():
    manifest = json.loads((export.SYNTHETIC / "manifest.json").read_text())
    channels = manifest["channels"]
    assert (*channels["cells"], *channels["static"], *channels["global"]) == general.CHANNELS
    assert tuple(manifest["classes"]) == general.CLASSES
    assert manifest["settings"] == SETTINGS
    assert tuple(manifest["moment_kinds"]) == MOMENT_KINDS
    assert manifest["played_horizon"] == general.HORIZONS[export.PLAYED_HORIZON]


def test_the_opponent_across_the_front_is_paired_one_to_one():
    starts = pl.DataFrame(
        {
            "team": [0, 1, 2, 3],
            "ally_team": [0, 0, 1, 1],
            "x": [1000.0, 5000.0, 1200.0, 4800.0],
            "z": [1000.0, 1500.0, 9000.0, 9500.0],
        }
    )
    pairs = general.across_front("All That Glitters v2.2.3", starts, (6144, 10240))
    assert pairs == {0: 2, 2: 0, 1: 3, 3: 1}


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
                0 as finished_frame, 5000 as until_frame;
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


def test_scout_outputs_preserve_the_input_layout_and_army_score(tmp_path):
    export.write_synthetic(tmp_path, placed_classes=8)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert tuple(manifest["classes"]) == (*general.CLASSES, "scout")
    assert manifest["channels"] == export.base_manifest()["channels"]
    assert export.check(tmp_path)["general"] < export.TOLERANCE
    metal = torch.tensor([[10, 0, 0, 0, 0, 0, 0, 100]])
    shares = torch.zeros(1, 8, 2)
    shares[0, 0, 0] = shares[0, 7, 1] = 1
    assert torch.equal(general.army_shares(shares, metal), shares[:, 0])


def test_packing_scout_destinations_does_not_change_any_input(tmp_path):
    game = tmp_path / "1"
    game.mkdir()
    moment = {"team": 0, "frame": 900}
    pl.DataFrame(
        [
            {
                **moment,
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
    spots = pl.DataFrame({"map": ["All That Glitters"], "x": [400], "z": [400]})
    old, new = (
        general.OnDevice(
            general.pack(tmp_path, [1], spots, placed_classes=count), torch.device("cpu")
        )
        for count in (7, 8)
    )
    moments = torch.tensor([0])
    assert torch.equal(old.inputs(moments), new.inputs(moments))
    assert torch.equal(old.class_targets(moments), new.class_targets(moments)[:, :7])
    assert new.class_metal[0, 7] == 20
    assert new.class_targets(moments)[0, 7, 2, 2 * general.SIDE + 1] == 1
