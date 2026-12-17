import base64

import numpy as np
import polars as pl
import pytest

from reason8.army import general
from reason8.bot import events, general_inputs
from reason8.context import entities
from reason8.headless import tables


def decision(moment: int, tick: bool, kinds: list[str]) -> events.Event:
    return events.make(
        "general_decision", frame=moment + 1, team=3, moment=moment, tick=tick, kinds=kinds
    )


def logged_grid(moment: int, values: np.ndarray) -> events.Event:
    grid = base64.b64encode(values.astype("<f2").tobytes()).decode()
    return events.make("general_inputs", frame=moment + 1, team=3, moment=moment, grid=grid)


def test_a_logged_grid_decodes_to_its_half_precision_values():
    values = np.linspace(-2, 2, len(general.CHANNELS) * general.CELLS).astype(np.float32)
    decoded = general_inputs.decode(logged_grid(900, values).grid)
    np.testing.assert_allclose(decoded, values, rtol=1e-5, atol=2e-3, equal_nan=False)


def test_moments_are_matched_by_tick_and_by_stretch():
    queried = pl.DataFrame(
        {
            "team": [3, 3, 3, 3],
            "frame": [900, 1003, 1310, 1800],
            "tick": [True, False, False, True],
            "kinds": [[], ["threat"], ["sighting"], []],
        }
    )
    library = [
        decision(900, True, []),
        decision(1010, False, ["threat"]),
        decision(1600, False, ["ping"]),
        decision(1800, True, []),
    ]
    found = general_inputs.compare_moments(library, queried, 3)
    assert found["ticks"] == {"library": 2, "queries": 2, "both": 2}
    assert found["events"]["library"] == 2
    assert found["events"]["queries"] == 2
    assert found["events"]["same_stretch"] == 1
    assert found["events"]["same_frame"] == 0
    assert found["events"]["same_kinds"] == 1
    assert found["events"]["first_missed"] == [(1310, ["sighting"])]
    assert found["events"]["first_extra"] == [(1600, ["ping"])]


def test_inputs_differ_only_beyond_half_precision():
    size = len(general.CHANNELS) * general.CELLS
    theirs = np.full(size, 0.5, np.float32)
    mine = theirs.copy()
    channel = general.CHANNELS.index("event_sighting")
    mine[channel * general.CELLS + 7] = 0.0
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    found = general_inputs.compare_inputs([logged_grid(900, mine)], theirs[None], frames, 3)
    assert found["compared"] == 1
    assert list(found["channels_differ"]) == ["event_sighting"]
    sighting = found["channels_differ"]["event_sighting"]
    assert sighting["moments"] == 1
    assert sighting["first"]["cells"] == [[7, 0.0, 0.5]]
    assert sighting["difference_share"] == round(0.5 / (0.5 * general.CELLS), 4)


def test_only_the_channels_the_network_reads_are_compared():
    size = len(general.CHANNELS) * general.CELLS
    theirs = np.full(size, 0.5, np.float32)
    mine = theirs.copy()
    for name in ("own_heading", "wreck_metal"):
        mine[general.CHANNELS.index(name) * general.CELLS] = 0.0
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    read = [name for name in general.CHANNELS if name != "own_heading"]
    found = general_inputs.compare_inputs(
        [logged_grid(900, mine)], theirs[None], frames, 3, channels=read
    )
    assert list(found["channels_differ"]) == ["wreck_metal"]


def test_late_positions_keep_moving_when_only_the_time_input_is_clamped(tmp_path, monkeypatch):
    from types import SimpleNamespace

    # level, dry, passable ground, for a test without the map's archive
    monkeypatch.setattr(
        general.terrain,
        "cell_terrain",
        lambda name, cell: np.array([[[0.0, 0.0, 1.0]] * 2] * 2, np.float32),
    )

    span = 21 * 60 * general.SECOND
    units = pl.DataFrame(
        {
            "unit_id": [1, 2],
            "team": [3, 4],
            "unit_def": ["tank", "tank"],
            "moves": [True, True],
        }
    ).with_columns(match_id=0, from_frame=0, finished_frame=0, until_frame=span + 1, x=10, z=10)
    positions = pl.DataFrame(
        {
            "frame": [35970, span - 30] * 2,
            "unit_id": [1, 1, 2, 2],
            "x": [10, 1200] * 2,
        }
    ).with_columns(match_id=0, z=10, health_pct=pl.lit(None, pl.Int16))
    game = SimpleNamespace(
        span=span,
        map_name="Map",
        timelines={
            "units": units,
            "positions": positions,
            "sight": pl.DataFrame(
                schema={
                    "match_id": pl.Int64,
                    "unit_id": pl.Int32,
                    "ally_team": pl.Int32,
                    "sense": pl.String,
                    "from_frame": pl.Int32,
                    "until_frame": pl.Int32,
                }
            ),
            "places": pl.DataFrame(schema=entities.PLACE_SCHEMA),
            "coverage": pl.DataFrame(schema=entities.COVERAGE_SCHEMA),
            "features": pl.DataFrame(schema=entities.FEATURE_SCHEMA),
            "reclaim": pl.DataFrame(schema=entities.RECLAIM_SCHEMA),
        },
        army_queues=pl.DataFrame(schema=tables.TABLE_SCHEMAS["army_queues"]),
        visibility=pl.DataFrame(schema=tables.TABLE_SCHEMAS["visibility"]),
        resources=pl.DataFrame(schema=tables.TABLE_SCHEMAS["resources"]),
        teams=pl.DataFrame({"team": [3, 4], "ally_team": [0, 1]}).with_columns(
            match_id=0, map_x=2048, map_z=2048
        ),
        kinds=pl.DataFrame(
            {
                "unit_def": ["tank"],
                "class": ["assault"],
                "metal": [100.0],
                "extractor": [False],
                "building": [None],
                "tech": [1],
                "range": [300.0],
            },
            schema_overrides={"building": pl.String, "tech": pl.Int8},
        ),
        spots=pl.DataFrame(schema={"map": pl.String, "x": pl.Int32, "z": pl.Int32}),
        threats=pl.DataFrame(
            schema={
                "match_id": pl.Int64,
                "player_slot": pl.Int32,
                "frame": pl.Int32,
                "kind": pl.String,
                "x": pl.Int32,
                "z": pl.Int32,
                "enemy_metal": pl.Float32,
            }
        ),
        hurt=units.with_columns(frame=0, how=pl.lit("lost"), metal=100)
        .with_columns(pl.lit("assault").alias("class"))
        .clear(),
    )
    decisions = {team: [decision(span, True, [])] for team in (3, 4)}
    result = general_inputs.GameTables.run(game, tmp_path, decisions, [], {4})
    assert result["queried"]["frame"].max() == span
    grids = result["inputs"].reshape(2, len(general.CHANNELS), general.CELLS)
    np.testing.assert_allclose(
        grids[:, general.CHANNELS.index("minute"), 0],
        [0.90, 1.05],
        rtol=1e-5,
        atol=0.001,
        equal_nan=False,
    )
    army = grids[:, general.CHANNELS.index("own_army")]
    assert (army[:, 0] == 0).all() and (army[:, 1] > 0).all()


def test_a_channel_fails_only_beyond_its_groups_limit():
    def differ(share: float, moments: int) -> dict:
        return {"moments": moments, "difference_share": share}

    compared = 100
    found = {
        "own_fighter": differ(0.06, 30),
        "own_buildings_energy": differ(0.16, 60),
        "enemy_remembered_blips": differ(0.54, 98),
        "event_loss": differ(1.0, 12),
        "enemy_support": differ(1.0, 1),
        "ping": differ(13.0, 8),
        "sighting": differ(0.2, 16),
    }
    failed = general_inputs.beyond_tolerance(found, compared)
    assert failed == ["own_buildings_energy", "event_loss", "sighting"]


def test_a_comparison_names_the_channels_beyond_tolerance():
    size = len(general.CHANNELS) * general.CELLS
    theirs = np.full(size, 0.5, np.float32)
    mine = theirs.copy()
    channel = general.CHANNELS.index("own_army")
    mine[channel * general.CELLS : (channel + 1) * general.CELLS] = 0.0
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    found = general_inputs.compare_inputs([logged_grid(900, mine)], theirs[None], frames, 3)
    assert found["beyond_tolerance"] == ["own_army"]


def compare_channel(name: str, theirs_value: float, mine_value: float) -> dict:
    size = len(general.CHANNELS) * general.CELLS
    theirs = np.zeros(size, np.float32)
    channel = general.CHANNELS.index(name)
    theirs[channel * general.CELLS : (channel + 1) * general.CELLS] = theirs_value
    mine = theirs.copy()
    mine[channel * general.CELLS : (channel + 1) * general.CELLS] = mine_value
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    return general_inputs.compare_inputs([logged_grid(900, mine)], theirs[None], frames, 3)


def test_a_channel_the_queries_leave_empty_fails():
    found = compare_channel("wreck_metal", 0.0, 3.0)
    assert found["channels_differ"]["wreck_metal"]["difference_share"] is None
    assert found["beyond_tolerance"] == ["wreck_metal"]


def test_a_sampled_channel_is_judged_in_metal_not_in_its_logarithm():
    # 2,000 metal in every cell, packed as the logarithm of hundreds of metal; the
    # logged grid's half precision moves the shares by a few thousandths
    doubled = compare_channel("enemy_army", np.log1p(20.0), np.log1p(40.0))
    assert doubled["channels_differ"]["enemy_army"]["difference_share"] == pytest.approx(
        1.0, abs=5e-3
    )
    assert doubled["beyond_tolerance"] == ["enemy_army"]
    higher = compare_channel("enemy_army", np.log1p(20.0), np.log1p(30.0))
    assert higher["channels_differ"]["enemy_army"]["difference_share"] == pytest.approx(
        0.5, abs=5e-3
    )
    assert higher["beyond_tolerance"] == []


def test_the_sampled_channels_are_inputs_and_leave_out_the_map():
    assert general_inputs.SAMPLED <= set(general.CHANNELS)
    assert "enemy_starts" not in general_inputs.SAMPLED
    assert "enemy_starts_uncleared" in general_inputs.SAMPLED
