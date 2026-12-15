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
