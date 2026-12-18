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
        mine[general.CHANNELS.index(name) * general.CELLS] = (
            np.nan if name == "own_heading" else 0.0
        )
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    read = [name for name in general.CHANNELS if name != "own_heading"]
    found = general_inputs.compare_inputs(
        [logged_grid(900, mine)], theirs[None], frames, 3, channels=read
    )
    assert list(found["channels_differ"]) == ["wreck_metal"]
    assert found["non_finite"] == {}


def tiny_game(span: int, units: pl.DataFrame, positions: pl.DataFrame):
    """A game of two teams on a map of 2,048 map units, for `GameTables.run`."""
    from types import SimpleNamespace

    return SimpleNamespace(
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
                "unit_def": ["tank", "commander"],
                "class": ["assault", "commander"],
                "metal": [100.0, 1500.0],
                "extractor": [False, False],
                "building": [None, None],
                "tech": [1, 1],
                "range": [300.0, 300.0],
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


def test_late_positions_keep_moving_when_only_the_time_input_is_clamped(tmp_path, monkeypatch):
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
    game = tiny_game(span, units, positions)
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

    missing = tmp_path / "missing"
    missing.mkdir()
    rebuilt = general_inputs.GameTables.run(
        game, missing, {5: [decision(span, True, [])]}, [], set()
    )
    assert rebuilt["frames"].is_empty()
    assert len(rebuilt["inputs"]) == 0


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


def test_a_sparse_difference_on_an_empty_channel_always_fails():
    empty = {"moments": 1, "difference_share": None}
    assert general_inputs.beyond_tolerance({"enemy_support": empty}, 20) == ["enemy_support"]


@pytest.mark.parametrize(("mine", "theirs"), [(np.nan, 0), (0, np.inf), (-np.inf, -np.inf)])
def test_non_finite_inputs_fail_at_the_first_affected_moment(mine, theirs):
    found = compare_channel("own_army", theirs, mine)
    assert found["non_finite"] == {"own_army": 900}
    assert general_inputs.comparison_errors(3, found) == [
        "team 3 non-finite general input own_army at moment 900"
    ]


def test_a_match_for_another_team_cannot_pass_the_check():
    grid = np.zeros(len(general.CHANNELS) * general.CELLS, np.float32)
    frames = pl.DataFrame({"team": [4], "frame": [900]})
    found = general_inputs.compare_inputs([logged_grid(900, grid)], grid[None], frames, 3)
    assert general_inputs.comparison_errors(3, found) == [
        "team 3 has no matching general inputs (1 logged)"
    ]


def test_global_inputs_are_compared_in_metal_and_counts():
    found = compare_channel("army_metal", np.log1p(20), np.log1p(25))
    assert found["channels_differ"]["army_metal"]["difference_share"] == pytest.approx(
        0.25, abs=0.002
    )
    assert found["beyond_tolerance"] == ["army_metal"]
    names = (
        "army_units",
        "scout_metal",
        "own_metal_income",
        "team_metal_income",
        "own_energy_income",
        "team_energy_income",
        "largest_enemy_army",
        "metal_spots",
    )
    indices = [general.CHANNELS.index(name) for name in names]
    grid = np.full((len(general.CHANNELS), 1), np.log1p(3))
    grid[indices[0]] /= 5
    np.testing.assert_allclose(
        general_inputs.in_units(grid)[indices, 0], [3, 300, 30, 30, 300, 300, 3000, 3]
    )


def test_a_commander_on_a_cells_edge_may_stand_across_it_live(tmp_path, monkeypatch):
    monkeypatch.setattr(
        general.terrain,
        "cell_terrain",
        lambda name, cell: np.array([[[0.0, 0.0, 1.0]] * 2] * 2, np.float32),
    )
    span = 60 * general.SECOND
    # the export has the commander's base exactly on the edge between rows 0 and 1, the
    # library its middle, which can be a map unit or two the other side; the tanks give
    # each player an army, and so moments, and stand far from any edge
    units = pl.DataFrame(
        {
            "unit_id": [1, 2, 3],
            "team": [3, 3, 4],
            "unit_def": ["commander", "tank", "tank"],
            "moves": True,
        }
    ).with_columns(
        match_id=0,
        from_frame=0,
        finished_frame=0,
        until_frame=span + 1,
        x=pl.Series([500, 1500, 1700]),
        z=pl.Series([1024, 1500, 1700]),
    )
    positions = pl.DataFrame(
        {
            "frame": [span - 30] * 3,
            "unit_id": [1, 2, 3],
            "x": [500, 1500, 1700],
            "z": [1024, 1500, 1700],
        }
    ).with_columns(match_id=0, health_pct=pl.lit(None, pl.Int16))
    decisions = {3: [decision(span, True, [])]}
    result = general_inputs.GameTables.run(
        tiny_game(span, units, positions), tmp_path, decisions, [], set()
    )
    assert result["edges"][(3, span)] == frozenset({(0, general.SIDE)})


def test_a_count_moved_across_an_edge_is_a_position_point_not_a_difference():
    size = len(general.CHANNELS) * general.CELLS
    theirs = np.zeros(size, np.float32)
    channel = general.CHANNELS.index("own_commander")
    commander = channel * general.CELLS
    # Glitters, one check game: the queries' commander in cell 51, the library's in 39
    theirs[commander + 51] = np.log1p(1.0)
    mine = np.zeros(size, np.float32)
    mine[commander + 39] = np.log1p(1.0)
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    edges = {(3, 900): frozenset({(39, 51)})}
    found = general_inputs.compare_inputs(
        [logged_grid(900, mine)], theirs[None], frames, 3, edges=edges
    )
    assert found["position_points"] == {"own_commander": 1}
    assert "own_commander" not in found["channels_differ"]
    assert found["beyond_tolerance"] == []
    # with no unit near that edge, or a count that did not just move, it differs
    elsewhere = general_inputs.compare_inputs(
        [logged_grid(900, mine)], theirs[None], frames, 3, edges={(3, 900): frozenset({(38, 50)})}
    )
    assert elsewhere["position_points"] == {}
    assert elsewhere["channels_differ"]["own_commander"]["moments"] == 1
    mine[commander + 39] = np.log1p(2.0)
    doubled = general_inputs.compare_inputs(
        [logged_grid(900, mine)], theirs[None], frames, 3, edges=edges
    )
    assert doubled["position_points"] == {}
    assert doubled["channels_differ"]["own_commander"]["moments"] == 1
