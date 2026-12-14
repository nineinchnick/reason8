"""The general's examples: arrivals, the front, the packed arrays and the distance."""

import json

import numpy as np
import polars as pl
import pytest
import torch

from reason8.army import general
from reason8.context import views_sql
from tools.army_general_data import SQL


def _lives(connection, rows):
    connection.execute(
        "create table lives as select * from (values "
        + ", ".join(rows)
        + ") as data(unit_id, from_frame, finished_frame, until_frame, team, ally_team, moves,"
        " created_x, created_z, type)"
    )
    connection.execute(
        "create table unit_types as select * from (values (0, 'tank'), (1, 'mex'), (2, 'com'))"
        " as data(type, unit_def)"
    )
    connection.execute(
        "create table kinds as select * from (values ('tank', 'assault', 500.0, false),"
        " ('mex', 'structure', 50.0, true), ('com', 'commander', 0.0, false))"
        " as data(unit_def, class, metal, extractor)"
    )
    settings = {
        "cell": 1024,
        "columns": 4,
        "rows": 4,
        "army_classes": ["assault"],
        "end_frame": 1800,
        "snapshot_frames": 150,
        "arrival_frames": 450,
        "arrival_share": 0.15,
        "arrival_metal": 300,
    }
    for name, value in settings.items():
        connection.execute(f"set variable {name} = ?", [value])
    connection.execute((SQL / "02_army.sql").read_text())


def test_an_army_arrives_once_and_a_new_unit_does_not():
    with views_sql.temporary_database(threads=1) as connection:
        _lives(
            connection,
            [
                # walks from the first cell to the second at frame 600
                "(1, 0, 0, 100000, 0, 0, true, 100.0, 100.0, 0)",
                # finishes in the third cell at frame 900: it left a factory, not arrived
                "(2, 0, 900, 100000, 0, 0, true, 2100.0, 100.0, 0)",
                "(3, 0, 0, 100000, 0, 0, false, 500.0, 500.0, 2)",
            ],
        )
        connection.execute(
            "create table positions as select * from (values"
            " (1, 300, 100, 100), (1, 600, 1100, 100), (1, 900, 1100, 100),"
            " (1, 1200, 1100, 100), (2, 900, 2100, 100)) as data(unit_id, frame, x, z)"
        )
        connection.execute((SQL / "03_snapshots.sql").read_text())
        arrivals = connection.sql("select frame, team, x, z from arrivals").fetchall()
        starts = connection.sql("select team, x, z from starts").fetchall()
    assert arrivals == [(600, 0, 1536.0, 512.0)]
    assert starts == [(0, 500.0, 500.0)]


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
    assert torch.allclose(result, torch.tensor([0.0, 1024.0]), atol=5)


def _game(directory):
    directory.mkdir(parents=True)
    pl.DataFrame(
        {
            "team": [0, 1],
            "frame": [900, 900],
            "tick": [True, False],
            "kinds": [[], ["ping"]],
            "metal": [1000.0, 500.0],
            "units": [2, 1],
            "match_id": [1, 1],
            "map": ["All That Glitters v2.2.3"] * 2,
            "columns": [6, 6],
            "rows": [10, 10],
        }
    ).write_parquet(directory / "moments.parquet")
    pl.DataFrame(
        {
            "team": [0, 1],
            "ally_team": [0, 1],
            "x": [500.0, 5600.0],
            "z": [500.0, 9700.0],
        }
    ).write_parquet(directory / "starts.parquet")
    pl.DataFrame(
        {
            "team": [0, 0, 1],
            "frame": [900, 900, 900],
            "cx": [0, 1, 5],
            "cz": [0, 0, 9],
            "name": ["own_army", "event_ping", "own_army"],
            "value": [1000.0, 0.5, 500.0],
        },
        schema_overrides={"value": pl.Float32},
    ).write_parquet(directory / "cells.parquet")
    pl.DataFrame(
        {
            "team": [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
            "frame": [900] * 12,
            "horizon": [0, 900, 1800, 3600] * 3,
            "is_scout": [False] * 12,
            "class": ["assault"] * 8 + ["artillery"] * 4,
            "cx": [0, 0, 1, 2, 5, 5, 4, 4, 0, 0, 0, 0],
            "cz": [0, 0, 0, 0, 9, 9, 9, 8, 0, 0, 0, 0],
            "metal": [750.0] * 4 + [500.0] * 4 + [250.0] * 4,
        }
    ).write_parquet(directory / "targets.parquet")
    (directory / "done.json").write_text(json.dumps({}))


def test_packed_players_start_in_the_low_corner(tmp_path):
    _game(tmp_path / "1")
    spots = pl.DataFrame({"map": ["All That Glitters v2.2.3"], "x": [600.0], "z": [600.0]})
    packed = general.pack(tmp_path, [1], spots)
    assault, artillery = general.CLASSES.index("assault"), general.CLASSES.index("artillery")
    assert packed.class_metal[:, assault].tolist() == [750, 500]
    assert packed.class_metal[:, artillery].tolist() == [250, 0]
    targets = packed.class_targets(np.arange(2))
    assert targets.shape == (2, len(general.CLASSES), len(general.HORIZONS), general.CELLS)
    np.testing.assert_allclose(targets[0, [assault, artillery]].sum(axis=2), 1, atol=1e-3)
    assert targets[1, artillery].sum() == 0
    # the second player starts in the far corner: flipped, its army stands at cell 0
    assert targets[1, assault, 0, 0] == 1
    assert targets[1, assault, 3, general.SIDE + 1] == 1
    # the whole army: the classes weighed by their metal
    army = packed.army_targets(np.arange(2))
    assert army[0, 3, 2] == 0.75 and army[0, 3, 0] == 0.25
    own_start = general.STATIC.index("own_start")
    assert packed.static[:, own_start, 0].tolist() == [1, 1]
    on_map = packed.static[0, general.STATIC.index("on_map")].reshape(general.SIDE, general.SIDE)
    assert on_map[:10, :6].all() and not on_map[10:].any() and not on_map[:, 6:].any()

    data = general.OnDevice(packed, torch.device("cpu"))
    moments = torch.arange(2)
    inputs = data.inputs(moments).flatten(2)
    share = general.CHANNELS.index("own_share")
    ping = general.CHANNELS.index("event_ping")
    assert inputs[0, share, 0] == 1 and inputs[0, ping, 1] == 0.5
    hidden = data.inputs(moments, hidden=torch.tensor([True, False])).flatten(2)
    assert hidden[0, share].sum() == 0 and hidden[1, share, 0] == 1
    assert hidden[0, general.CHANNELS.index("hidden")].max() == 1
    quiet = data.inputs(moments, events=False).flatten(2)
    assert quiet[0, ping].sum() == 0 and quiet[1, general.CHANNELS.index("ping")].sum() == 0

    torch.testing.assert_close(data.army_targets(moments), torch.from_numpy(army))

    model = general.General(width=8, blocks=1)
    predicted = model(data.inputs(moments), data.on_map(moments))
    assert predicted.shape == (2, len(general.CLASSES), len(general.HORIZONS) - 1, general.CELLS)
    torch.testing.assert_close(predicted.exp().sum(3), torch.ones(2, len(general.CLASSES), 3))
    assert torch.isinf(predicted[0, 0, 0, 11])


def test_the_army_at_home_moves_each_class_with_it():
    cells = torch.zeros(1, len(general.CELL_CHANNELS), general.CELLS)
    own_artillery = general.CELL_CHANNELS.index("own_artillery")
    ally_raider = general.CELL_CHANNELS.index("ally_raider")
    cells[0, own_artillery, 5] = np.log1p(3.0)
    cells[0, ally_raider, 7] = np.log1p(2.0)
    cells[0, general.CELL_CHANNELS.index("ally_army"), 7] = np.log1p(2.0)
    globals_ = torch.zeros(1, len(general.GLOBAL))
    globals_[0, general.GLOBAL.index("army_metal")] = np.log1p(0.3)
    own_layout = torch.zeros(1, general.CELLS)
    own_layout[0, 0] = 1
    ally_layout = torch.zeros(1, general.CELLS)
    ally_layout[0, [1, 2]] = 1

    general.replace_army(cells, globals_, torch.tensor([True]), own_layout, ally_layout)

    metal = torch.expm1(cells[0]) * 100
    assert metal[own_artillery, 0].item() == pytest.approx(300)
    assert metal[own_artillery, 5].item() == pytest.approx(0, abs=1e-4)
    assert metal[ally_raider, [1, 2]].tolist() == pytest.approx([100, 100])
