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


# the line test_events.cpp's TestThreatLine writes
THREAT_LINE = (
    '{"v":1,"frame":1801,"team":1,"ai":3,"kind":"general_threat","moment":1800,'
    '"threat_frame":1790,"own":true,"x":1000.9,"z":7300.25,"metal":2140.5,"enemies":[512,77]}'
)

# the line test_events.cpp's TestForgottenLine writes
FORGOTTEN_LINE = (
    '{"v":1,"frame":1801,"team":4,"ai":2,"kind":"structure_forgotten","moment":1800,'
    '"unit":14733,"unit_def":"cormex","x":8640,"z":5648.5,"until":1500,"half":24,'
    '"under_water":true,"ground":-82.75,"sonar":false,"cell":32,"cells":[269,175,270,177]}'
)


def test_each_structure_the_memory_forgot_comes_as_a_row_with_what_the_rule_read():
    found = general_inputs.structure_forgets({4: [events.parse_line(FORGOTTEN_LINE)]})
    assert found.to_dicts() == [
        {
            "team": 4,
            "moment": 1800,
            "unit": 14733,
            "unit_def": "cormex",
            "x": 8640.0,
            "z": 5648.5,
            "until": 1500,
            "half": 24.0,
            "under_water": True,
            "ground": -82.75,
            "sonar": False,
            "cell": 32.0,
            "cells": [269, 175, 270, 177],
        }
    ]
    assert general_inputs.structure_forgets({4: []}).is_empty()


def test_the_threats_a_general_read_come_as_rows_with_their_units():
    lines = {
        1: [events.parse_line(THREAT_LINE)],
        5: [
            events.make(
                "general_threat",
                frame=2402,
                team=5,
                moment=2400,
                threat_frame=2380,
                own=False,
                x=900,
                z=1200,
                metal=0.0,
                enemies=[],
            )
        ],
    }
    found = general_inputs.threat_openings(lines)
    assert found.to_dicts() == [
        {
            "team": 1,
            "frame": 1801,
            "moment": 1800,
            "threat_frame": 1790,
            "own": True,
            "x": pytest.approx(1000.9),
            "z": 7300.25,
            "metal": 2140.5,
            "enemies": [512, 77],
        },
        {
            "team": 5,
            "frame": 2402,
            "moment": 2400,
            "threat_frame": 2380,
            "own": False,
            "x": 900.0,
            "z": 1200.0,
            "metal": 0.0,
            "enemies": [],
        },
    ]
    # an enemy at x 2200.5 is within the reach of 1,200 from the logged place, not
    # from the place cut to whole map units
    reach = 1200
    assert 2200.5 - found["x"][0] <= reach < 2200.5 - int(found["x"][0])
    assert general_inputs.threat_openings({3: []}).height == 0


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
            "unit_id": [1, 2, 3],
            "team": [3, 4, 3],
            "unit_def": ["tank", "tank", "tank"],
            "moves": [True, True, True],
        }
    ).with_columns(match_id=0, from_frame=0, finished_frame=0, until_frame=span + 1, x=10, z=10)
    positions = pl.DataFrame(
        {
            "frame": [35970, span - 30] * 3,
            "unit_id": [1, 1, 2, 2, 3, 3],
            # the late place 3 map units past the edge of the first cell; unit 3 waits in
            # the middle of the second cell, far from its edges
            "x": [10, 1027] * 2 + [1500, 1500],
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
        submerged=pl.DataFrame(
            schema={"match_id": pl.Int64, "unit_id": pl.Int32, "from_frame": pl.Int32}
        ),
        start_spots=pl.DataFrame(
            {"match_id": [0, 0], "side": [0, 1], "spot": [0, 1], "x": [100.0, 1900.0]},
            schema_overrides={"match_id": pl.Int64, "side": pl.Int16, "spot": pl.Int16},
        ).with_columns(z=pl.col("x"), x=pl.col("x").cast(pl.Float32)),
        kinds=pl.DataFrame(
            {
                "unit_def": ["tank"],
                "class": ["assault"],
                "metal": [100.0],
                "extractor": [False],
                "building": [None],
                "tech": [1],
                "range": [300.0],
                "map_weapon": [False],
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
    near = result["units"]["friendly"].filter(pl.col("team") == 3)
    assert near.sort("name").select("unit_id", "x", "cx", "name", "value").rows() == [
        (1, 1027, 1, "own_army", 100.0),
        (1, 1027, 1, "own_assault", 100.0),
    ]
    # the training's cells of the channels the unit near an edge counts in, unlogged,
    # with the unit far from the edges in them too
    totals = result["units"]["friendly_totals"].filter(pl.col("team") == 3)
    assert totals.sort("name").select("cx", "name", "value").rows() == [
        (1, "own_army", 200.0),
        (1, "own_assault", 200.0),
    ]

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


def logged_units(
    moment: int, enemies: list[list[int]], remembered: list[list[int]]
) -> events.Event:
    return events.make(
        "general_inputs",
        frame=moment + 1,
        team=3,
        moment=moment,
        grid="",
        enemies=enemies,
        remembered=remembered,
    )


def queried_units(enemies: list[tuple], remembered: list[tuple]) -> dict[str, pl.DataFrame]:
    return {
        "enemies": pl.DataFrame(
            enemies,
            schema={
                "team": pl.Int16,
                "frame": pl.Int32,
                "unit_id": pl.Int32,
                "in_sight": pl.Boolean,
                "mobile_army": pl.Boolean,
                "cx": pl.Int32,
                "cz": pl.Int32,
            },
            orient="row",
        ),
        "remembered": pl.DataFrame(
            remembered,
            schema={
                "team": pl.Int16,
                "frame": pl.Int32,
                "unit_id": pl.Int32,
                "x": pl.Float64,
                "z": pl.Float64,
                "age": pl.Int32,
                "moves": pl.Boolean,
                "typed": pl.Boolean,
                "mobile_army": pl.Boolean,
            },
            orient="row",
        ),
    }


def test_units_are_compared_by_how_each_side_holds_them():
    # unit 7 is back in sight for the queries but still remembered by the library;
    # unit 8 both remember, the library 82 frames older and a cell to the east;
    # unit 9 both see in the same cell; unit 10 only the library has on radar and
    # unit 11 only the queries remember; both remember the structure 12; another
    # team's unit and a moment the queries do not have are left out
    logged = [
        logged_units(
            300,
            enemies=[[9, 500, 500, 1, 1], [10, 2500, 2500, 0, 0]],
            remembered=[
                [7, 1500, 500, 400, 1, 1],
                [8, 2100, 500, 682, 1, 1],
                [12, 500, 500, 90, 0, 0],
            ],
        ),
        logged_units(600, enemies=[[9, 500, 500, 1, 1]], remembered=[]),
    ]
    queried = queried_units(
        enemies=[
            (3, 300, 7, True, True, 1, 0),
            (3, 300, 9, True, True, 0, 0),
            (4, 300, 13, True, True, 0, 0),
        ],
        remembered=[
            (3, 300, 8, 1900, 500, 600, True, True, True),
            (3, 300, 11, 3000, 3000, 50, True, True, True),
            (3, 300, 12, 500, 500, 90, False, True, False),
        ],
    )
    frames = pl.DataFrame({"team": [3, 4], "frame": [300, 300]})

    units = general_inputs.compare_units(logged, queried, frames, 3, (4, 4))

    assert units["moments"] == {"compared": 1, "library_only": 1, "queries_only": 0}
    assert units["states"] == {
        "queries in sight, library in sight": 1,
        "queries in sight, library remembered": 1,
        "queries not held, library on radar": 1,
        "queries remembered, library not held": 1,
        "queries remembered, library remembered": 2,
    }
    assert units["states_structures"] == {"queries remembered, library remembered": 1}
    assert units["places"] == {
        "in sight": {"units": 1, "same_cell": 1},
        "remembered": {"units": 2, "same_cell": 1},
    }
    assert units["age_gap"]["units"] == 2
    assert units["age_gap"]["equal"] == 1
    assert units["duplicates"] == {"library": {}, "queries": {}, "excluded": 0}
    assert units["classes"] == {"moves_differ": 0, "typed_differ": 0, "army_differ": 0}


def test_a_unit_listed_twice_is_counted_apart_and_held_by_neither_side():
    # the library lists unit 9 twice in sight, and unit 8 both in sight and
    # remembered; the queries list unit 10 twice; each has one row on the other side,
    # which must not count as a unit only that side holds; unit 7, listed twice by
    # both sides, is one key left out
    logged = [
        logged_units(
            300,
            enemies=[
                [9, 500, 500, 1, 1],
                [9, 500, 500, 1, 1],
                [8, 500, 500, 1, 1],
                [10, 500, 500, 1, 0],
                [7, 500, 500, 1, 1],
                [7, 500, 500, 1, 1],
            ],
            remembered=[[8, 500, 500, 30, 1, 1, 1]],
        )
    ]
    queried = queried_units(
        enemies=[
            (3, 300, 9, True, True, 0, 0),
            (3, 300, 8, True, True, 0, 0),
            (3, 300, 10, True, True, 0, 0),
            (3, 300, 10, True, True, 0, 0),
            (3, 300, 7, True, True, 0, 0),
            (3, 300, 7, True, True, 0, 0),
        ],
        remembered=[],
    )
    frames = pl.DataFrame({"team": [3], "frame": [300]})

    units = general_inputs.compare_units(logged, queried, frames, 3, (4, 4))

    assert units["duplicates"] == {
        "library": {"in sight and in sight": 2, "in sight and remembered": 1},
        "queries": {"in sight and in sight": 2},
        "excluded": 4,
    }
    assert units["states"] == {}
    assert units["places"]["in sight"] == {"units": 0, "same_cell": 0}
    assert units["classes"] == {"moves_differ": 0, "typed_differ": 0, "army_differ": 0}


def test_an_empty_view_is_a_moment_and_a_moment_one_side_lacks_is_counted_apart():
    # at 300 the library logged an empty view; 600 only the queries have, 900 only the
    # library, and an older line without unit lists at 1200 is no moment of either
    logged = [
        logged_units(300, enemies=[], remembered=[]),
        logged_units(900, enemies=[[9, 500, 500, 1, 1]], remembered=[]),
        logged_grid(1200, np.zeros(4, np.float32)),
    ]
    queried = queried_units(
        enemies=[(3, 300, 9, True, True, 0, 0), (3, 600, 9, True, True, 0, 0)],
        remembered=[],
    )
    frames = pl.DataFrame({"team": [3, 3, 3], "frame": [300, 600, 1200]})

    units = general_inputs.compare_units(logged, queried, frames, 3, (4, 4))

    assert units["moments"] == {"compared": 1, "library_only": 1, "queries_only": 2}
    assert units["states"] == {"queries in sight, library not held": 1}


def test_classes_the_two_sides_disagree_on_are_counted():
    # unit 12 the library remembers as a structure and the queries as moving; unit 9 is
    # army to the queries only; unit 14 only the library remembers, a structure; the
    # blip 15 is army to the queries only, as the library cannot know its type on radar;
    # the library has forgotten what unit 16 was, which the queries remember as army
    logged = [
        logged_units(
            300,
            enemies=[[9, 500, 500, 1, 0], [15, 500, 500, 0, 0]],
            remembered=[
                [12, 500, 500, 90, 0, 0],
                [14, 500, 500, 90, 0, 0],
                [16, 500, 500, 90, 1, 0, 0],
            ],
        )
    ]
    queried = queried_units(
        enemies=[(3, 300, 9, True, True, 0, 0), (3, 300, 15, False, True, 0, 0)],
        remembered=[
            (3, 300, 12, 500, 500, 90, True, True, False),
            (3, 300, 16, 500, 500, 90, True, True, True),
        ],
    )
    frames = pl.DataFrame({"team": [3], "frame": [300]})

    units = general_inputs.compare_units(logged, queried, frames, 3, (4, 4))

    assert units["classes"] == {"moves_differ": 1, "typed_differ": 1, "army_differ": 1}
    assert units["states_structures"] == {
        "queries not held, library remembered": 1,
        "queries remembered, library remembered": 1,
    }


def test_units_are_not_compared_without_logged_enemies():
    logged = [logged_grid(300, np.zeros(4, np.float32))]
    queried = queried_units(enemies=[], remembered=[])
    frames = pl.DataFrame({"team": [3], "frame": [300]})

    assert general_inputs.compare_units(logged, queried, frames, 3, (4, 4)) is None


def commander_grids(queries_cell: int, library_cell: int) -> tuple[np.ndarray, np.ndarray]:
    """The library's and the queries' grids with one own commander, each in its cell."""
    size = len(general.CHANNELS) * general.CELLS
    channel = general.CHANNELS.index("own_commander") * general.CELLS
    mine, theirs = np.zeros(size, np.float32), np.zeros(size, np.float32)
    mine[channel + library_cell] = np.log1p(1)
    theirs[channel + queries_cell] = np.log1p(1)
    return mine, as_packed(theirs)


def near_edges(*units: tuple) -> pl.DataFrame:
    """Friendly parts near edges at frame 900 of team 3: (unit id, type, x, z, channel,
    value) each."""
    rows = [
        {
            "team": 3,
            "frame": 900,
            "unit_id": unit_id,
            "unit_def": unit_def,
            "x": x,
            "z": z,
            "cx": int(x // 1024),
            "cz": int(z // 1024),
            "name": name,
            "value": value,
        }
        for unit_id, unit_def, x, z, name, value in units
    ]
    return pl.DataFrame(rows)


def training_totals(*cells: tuple[str, int, float]) -> pl.DataFrame:
    """The training's cells at frame 900 of team 3, unflipped: (channel, grid cell, metal
    or count) each."""
    rows = [
        {
            "team": 3,
            "frame": 900,
            "cx": cell % general.SIDE,
            "cz": cell // general.SIDE,
            "name": name,
            "value": value,
        }
        for name, cell, value in cells
    ]
    return pl.DataFrame(
        rows,
        schema={
            "team": pl.Int64,
            "frame": pl.Int64,
            "cx": pl.Int64,
            "cz": pl.Int64,
            "name": pl.String,
            "value": pl.Float64,
        },
    )


def as_packed(grid: np.ndarray) -> np.ndarray:
    """The grid in the half precision the samples hold."""
    return grid.astype(np.float16).astype(np.float32)


def commander_middles(x, z, unit_def="armcom", flips=(False, False), grid=(12, 12), gap=3.0):
    """The commander where the export has it, in map cell (1, 8), armcom's middle measured
    `gap` map units from its base."""
    return general_inputs.Middles(
        near_edges=near_edges((7, unit_def, x, z, "own_commander", 1.0)),
        totals=training_totals(("own_commander", 8 * general.SIDE + 1, 1.0)),
        gaps={"armcom": gap},
        flips=flips,
        grid=grid,
    )


def compare_commander(library_cell: int, middles, queries_cell: int | None = None) -> dict:
    # the export has the commander at map cell (1, 8) unless told otherwise
    queries_cell = middles.cell(1, 8) if queries_cell is None else queries_cell
    mine, theirs = commander_grids(queries_cell, library_cell)
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    return general_inputs.compare_inputs(
        [logged_grid(900, mine)], theirs[None], frames, 3, middles=middles
    )


def test_a_unit_within_its_gap_of_an_edge_is_accepted_and_counted():
    # 2 map units below the edge at x 2048 that armcom's middle, 3 away, can cross:
    # map cell (1, 8) is grid cell 8 * 12 + 1, the next one over 8 * 12 + 2
    middles = commander_middles(2046, 8404)
    found = compare_commander(98, middles, queries_cell=97)
    assert found["channels_differ"] == {}
    assert found["accepted"] == {"own_commander": {"moments": 1, "units": 1}}
    assert general_inputs.comparison_notes(3, found) == [
        "team 3 general input own_commander: accepted moments 1, "
        "units moved in the explanations found 1"
    ]


@pytest.mark.parametrize(
    ("flips", "queries_cell", "library_cell"),
    [
        # a map 5 cells wide and 10 deep; the commander's map cell (1, 8), the next (2, 8),
        # with x flipped grid columns 3 and 2, with z flipped grid rows 1 and 1
        ((True, False), 8 * 12 + 3, 8 * 12 + 2),
        ((False, True), 1 * 12 + 1, 1 * 12 + 2),
    ],
)
def test_a_flipped_grid_moves_the_unit_to_the_flipped_cell(flips, queries_cell, library_cell):
    middles = commander_middles(2046, 8404, flips=flips, grid=(5, 10))
    found = compare_commander(library_cell, middles, queries_cell=queries_cell)
    assert found["accepted"] == {"own_commander": {"moments": 1, "units": 1}}


def test_the_truncated_base_lets_a_middle_reach_one_more_unit_past_the_upper_edge():
    # a base truncated to 2046 is below 2047; a middle 1.2 further reaches 2048
    middles = commander_middles(2046, 8404, gap=1.2)
    found = compare_commander(98, middles, queries_cell=97)
    assert found["accepted"] == {"own_commander": {"moments": 1, "units": 1}}
    beyond = compare_commander(98, commander_middles(2045, 8404, gap=1.2), queries_cell=97)
    assert beyond["accepted"] == {}


def test_a_unit_on_the_lower_edge_is_accepted_within_its_gap():
    # 2 map units above the edge at z 8192: the middle, 3 away, can lie below it
    middles = commander_middles(1500, 8194)
    found = compare_commander(7 * 12 + 1, middles, queries_cell=97)
    assert found["accepted"] == {"own_commander": {"moments": 1, "units": 1}}


@pytest.mark.parametrize(("z", "gap"), [(8195, 3.0), (8192, 0.0)])
def test_a_base_its_gap_above_the_lower_edge_cannot_cross_it(z, gap):
    # the base lies at or above z; a middle at most the gap below stays on the edge or above
    middles = commander_middles(1500, z, gap=gap)
    found = compare_commander(7 * 12 + 1, middles, queries_cell=97)
    assert found["accepted"] == {}


def test_a_unit_one_cell_over_but_far_from_the_edge_fails():
    middles = commander_middles(1500, 8404)
    found = compare_commander(98, middles, queries_cell=97)
    assert found["accepted"] == {}
    assert list(found["channels_differ"]) == ["own_commander"]
    assert general_inputs.comparison_errors(3, found) == [
        "team 3 general inputs differ beyond tolerance: own_commander"
    ]


def test_a_unit_two_cells_over_fails():
    middles = commander_middles(2046, 8404)
    found = compare_commander(99, middles, queries_cell=97)
    assert found["accepted"] == {}
    assert list(found["channels_differ"]) == ["own_commander"]


def test_a_unit_of_a_type_never_measured_fails_and_is_named():
    middles = commander_middles(2046, 8404, unit_def="armnewcom")
    found = compare_commander(98, middles, queries_cell=97)
    assert found["accepted"] == {}
    assert found["unmeasured"] == {"own_commander": ["armnewcom"]}
    errors = general_inputs.comparison_errors(3, found)
    assert errors[1].startswith(
        "team 3 general input own_commander: units of armnewcom stand near the edge"
    )


def compare_grids(
    mine: np.ndarray, theirs: tuple[tuple[str, int, float], ...], units: pl.DataFrame
) -> dict:
    """The library's grid `mine` against the training's cells `theirs` (channel, grid
    cell, metal or count), packed as the samples pack them."""
    middles = general_inputs.Middles(
        near_edges=units,
        totals=training_totals(*theirs),
        gaps={"armpw": 3.0},
        flips=(False, False),
        grid=(12, 12),
    )
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    return general_inputs.compare_inputs(
        [logged_grid(900, mine.reshape(-1))],
        as_packed(trained(*theirs)).reshape(1, -1),
        frames,
        3,
        middles=middles,
    )


def trained(*cells: tuple[str, int, float]) -> np.ndarray:
    """A grid with metal in the given channels and cells, logged as the training logs
    them, many rows to a frame."""
    rows = pl.DataFrame(
        {
            "name": [name for name, _, _ in cells] + ["own_army"],
            "value": [m for *_, m in cells] + [0],
        },
        schema={"name": pl.String, "value": pl.Float32},
    )
    logged = rows.select(general.logged_cells()).to_series().to_numpy()
    grid = np.zeros((len(general.CHANNELS), general.CELLS), np.float32)
    for (name, cell, _), value in zip(cells, logged, strict=False):
        grid[general.CHANNELS.index(name), cell] = value
    return grid


def army(*cells: tuple[str, int, float]) -> np.ndarray:
    """A grid with metal in the given channels and cells, as the library logs them."""
    grid = np.zeros((len(general.CHANNELS), general.CELLS), np.float32)
    for name, cell, metal in cells:
        # in single precision, as the training logs its cells
        scale = np.float32(general_inputs.LOG_SCALES[name])
        grid[general.CHANNELS.index(name), cell] = np.log1p(np.float32(metal) / scale)
    return grid


def test_a_move_does_not_hide_a_difference_in_a_cell_no_unit_moved():
    units = near_edges((7, "armpw", 2046, 8404, "own_army", 100.0))
    theirs = (("own_army", 97, 100.0), ("own_army", 30, 100.0))
    mine = army(("own_army", 98, 100.0), ("own_army", 30, 101.0))
    found = compare_grids(mine, theirs, units)
    assert found["accepted"] == {}
    assert list(found["channels_differ"]) == ["own_army"]
    alone = compare_grids(mine, (("own_army", 97, 100.0), ("own_army", 30, 101.0)), units)
    assert alone["accepted"] == {"own_army": {"moments": 1, "units": 1}}


def test_the_units_that_explain_a_difference_are_found_whatever_their_order():
    # 100 metal moved from map cell (1, 8) to (2, 8): the unit worth 100, not the one
    # worth 40, whichever the queries list first
    for first, second in [(40.0, 100.0), (100.0, 40.0)]:
        units = near_edges(
            (7, "armpw", 2046, 8404, "own_army", first),
            (8, "armpw", 2046, 8500, "own_army", second),
        )
        theirs = (("own_army", 97, 140.0),)
        mine = army(("own_army", 97, 40.0), ("own_army", 98, 100.0))
        assert compare_grids(mine, theirs, units)["accepted"] == {
            "own_army": {"moments": 1, "units": 1}
        }


def test_a_unit_moves_to_the_same_cell_in_every_channel_it_counts_in():
    # near the corner of map cell (1, 8): east in own_army, north in own_assault, or only
    # in one channel, is no one middle
    corner = near_edges(
        (7, "armpw", 2046, 9214, "own_army", 100.0),
        (7, "armpw", 2046, 9214, "own_assault", 100.0),
    )
    theirs = (("own_army", 97, 100.0), ("own_assault", 97, 100.0))
    both_east = army(("own_army", 98, 100.0), ("own_assault", 98, 100.0))
    apart = army(("own_army", 98, 100.0), ("own_assault", 109, 100.0))
    one_only = army(("own_army", 98, 100.0), ("own_assault", 97, 100.0))
    assert compare_grids(both_east, theirs, corner)["accepted"] == {
        "own_army": {"moments": 1, "units": 1},
        "own_assault": {"moments": 1, "units": 1},
    }
    assert compare_grids(apart, theirs, corner)["accepted"] == {}
    assert compare_grids(one_only, theirs, corner)["accepted"] == {}


def test_a_difference_in_a_channel_the_unit_does_not_count_in_stays_apart():
    # the commander counts in own_commander only: its move explains that channel, and a
    # difference in own_army where no unit stands neither blocks it nor is hidden
    units = near_edges(
        (7, "armpw", 2046, 8404, "own_commander", 1.0),
        (8, "armpw", 1500, 8500, "own_army", 100.0),
    )
    theirs = (("own_army", 30, 100.0), ("own_commander", 97, 1.0))
    mine = army(("own_army", 30, 101.0))
    mine[general.CHANNELS.index("own_commander"), 98] = np.log1p(1)
    found = compare_grids(mine, theirs, units)
    assert found["accepted"] == {"own_commander": {"moments": 1, "units": 1}}
    assert list(found["channels_differ"]) == ["own_army"]


def test_a_row_of_units_crossing_through_cells_that_agree_is_found():
    # map cells (1, 8) to (4, 8): each unit crosses into the next one's cell, so the two
    # middle cells hold one unit on both sides, and the middle unit touches no cell that
    # differs
    units = near_edges(
        (7, "armpw", 2046, 8404, "own_army", 100.0),
        (8, "armpw", 3070, 8404, "own_army", 100.0),
        (9, "armpw", 4094, 8404, "own_army", 100.0),
    )
    theirs = tuple(("own_army", cell, 100.0) for cell in (97, 98, 99))
    mine = army(*[("own_army", cell, 100.0) for cell in (98, 99, 100)])
    assert compare_grids(mine, theirs, units)["accepted"] == {
        "own_army": {"moments": 1, "units": 3}
    }


@pytest.mark.parametrize(("assault", "raider"), [(7, 8), (8, 7)])
def test_the_choice_that_explains_the_differing_channels_wins(assault, raider):
    # either unit's move explains own_army; only the raider's explains own_raider too. The
    # assault unit's move keeps own_assault and own_support within tolerance of their
    # 50,000, so a search that credited channels which agree would choose it. The scout's
    # channel is never explained, so the search tries every choice.
    units = near_edges(
        (assault, "armpw", 2046, 8404, "own_army", 100.0),
        (assault, "armpw", 2046, 8404, "own_assault", 100.0),
        (assault, "armpw", 2046, 8404, "own_support", 100.0),
        (raider, "armpw", 2046, 8500, "own_army", 100.0),
        (raider, "armpw", 2046, 8500, "own_raider", 100.0),
        (9, "armpw", 7166, 2548, "own_scouts", 50.0),
    )
    background = [
        (name, cell, 50000.0) for name in ("own_assault", "own_support") for cell in (97, 98)
    ]
    theirs = (
        ("own_army", 97, 200.0),
        ("own_raider", 97, 100.0),
        ("own_scouts", 30, 50.0),
        *background,
    )
    mine = army(
        ("own_army", 97, 100.0),
        ("own_army", 98, 100.0),
        ("own_raider", 98, 100.0),
        ("own_scouts", 30, 77.0),
        *background,
    )
    found = compare_grids(mine, theirs, units)
    assert found["accepted"] == {
        "own_army": {"moments": 1, "units": 1},
        "own_raider": {"moments": 1, "units": 1},
    }
    assert list(found["channels_differ"]) == ["own_scouts"]


@pytest.mark.filterwarnings("ignore:overflow encountered in expm1:RuntimeWarning")
def test_a_value_beyond_what_a_float_holds_is_never_explained():
    units = near_edges((7, "armpw", 2046, 8404, "own_army", 100.0))
    theirs = (("own_army", 97, 100.0),)
    mine = army()
    mine[general.CHANNELS.index("own_army"), 98] = 1000.0
    found = compare_grids(mine, theirs, units)
    assert found["accepted"] == {}
    assert "own_army" in found["channels_differ"]


def test_units_swapped_across_an_edge_explain_no_difference():
    # one unit each side of the edge at x 2048, each able to cross it: the swap changes
    # neither cell, so a difference in both stays
    units = near_edges(
        (7, "armpw", 2046, 8404, "own_army", 100.0),
        (8, "armpw", 2049, 8404, "own_army", 100.0),
    )
    theirs = (("own_army", 97, 100.0), ("own_army", 98, 100.0))
    mine = army(("own_army", 97, 101.0), ("own_army", 98, 101.0))
    found = compare_grids(mine, theirs, units)
    assert found["accepted"] == {}
    assert list(found["channels_differ"]) == ["own_army"]


def test_many_units_crossing_together_are_found_without_trying_every_choice(monkeypatch):
    # 14 units have 2 ** 14 choices; the first one tried explains the channel, and a
    # channel that agrees, of a type never measured, does not keep the search going
    monkeypatch.setattr(general_inputs, "CROSSING_SEARCH", 100)
    units = near_edges(
        *[(unit_id, "armpw", 2046, 8404, "own_army", 100.0) for unit_id in range(14)],
        (99, "armsolar", 2046, 8300, "own_structures", 150.0),
    )
    theirs = (("own_army", 97, 1400.0), ("own_structures", 97, 150.0))
    mine = army(("own_army", 98, 1400.0), ("own_structures", 97, 150.0))
    assert compare_grids(mine, theirs, units)["accepted"] == {
        "own_army": {"moments": 1, "units": 14}
    }


def test_a_search_past_its_limit_explains_nothing(monkeypatch):
    # the unit worth 100 is the one that crossed: the choices are tried with both moved,
    # the first alone, then the second alone; cut short after two, nothing is accepted
    monkeypatch.setattr(general_inputs, "CROSSING_SEARCH", 2)
    units = near_edges(
        (7, "armpw", 2046, 8404, "own_army", 40.0),
        (8, "armpw", 2046, 8500, "own_army", 100.0),
    )
    theirs = (("own_army", 97, 140.0),)
    mine = army(("own_army", 97, 40.0), ("own_army", 98, 100.0))
    assert compare_grids(mine, theirs, units)["accepted"] == {}


def test_a_gain_in_both_cells_is_no_crossing():
    # the library holds 150 more metal in each cell: moving a unit of 40 leaves more than
    # the comparison's tolerance in the cell it leaves
    units = near_edges(
        (7, "armpw", 2046, 8404, "own_army", 40.0),
        (7, "armpw", 2046, 8404, "own_raider", 40.0),
    )
    channels = ("own_army", "own_raider")
    theirs = tuple((name, cell, 5500.0) for name in channels for cell in (97, 98))
    mine = army(*[(name, cell, 5650.0) for name in channels for cell in (97, 98)])
    found = compare_grids(mine, theirs, units)
    assert found["accepted"] == {}
    assert sorted(found["channels_differ"]) == ["own_army", "own_raider"]


def test_a_unit_that_vanished_is_no_crossing():
    # the unit is gone from its cell and the next cell holds no more
    units = near_edges((7, "armpw", 2046, 8404, "own_army", 100.0))
    theirs = (("own_army", 97, 100.0), ("own_army", 98, 5500.0))
    mine = army(("own_army", 98, 5500.0))
    found = compare_grids(mine, theirs, units)
    assert found["accepted"] == {}
    assert list(found["channels_differ"]) == ["own_army"]


def test_a_crossing_of_all_a_cells_metal_leaves_nothing_behind():
    # packed, 1,400 metal reads back as 1,401.4: the move is made in the training's metal,
    # so the cell it leaves holds nothing
    units = near_edges(
        *[(unit_id, "armpw", 2046, 8404, "own_army", 100.0) for unit_id in range(14)]
    )
    found = compare_grids(army(("own_army", 98, 1400.0)), (("own_army", 97, 1400.0),), units)
    assert found["accepted"] == {"own_army": {"moments": 1, "units": 14}}


def test_a_unit_that_vanished_beside_metal_the_packing_rounds_is_no_crossing():
    # 4,485 metal after the move packs one step above the 4,445 the library logged, though
    # the packed 4,445 read back and moved would agree with it
    units = near_edges((7, "armpw", 2046, 8404, "own_army", 40.0))
    theirs = (("own_army", 97, 40.0), ("own_army", 98, 4445.0))
    found = compare_grids(army(("own_army", 98, 4445.0)), theirs, units)
    assert found["accepted"] == {}
    assert list(found["channels_differ"]) == ["own_army"]


def test_a_unit_that_vanished_is_judged_in_the_trainings_single_precision():
    # 58,484 metal after the move logs as 6.375 in single precision, the training's, and
    # beyond the tolerance of the library's 57,584 (6.359375); in double precision it
    # would log as 6.37109375, within it
    after = np.log1p(np.float32(58484) / np.float32(100)).astype(np.float16)
    library = np.log1p(np.float32(57584) / np.float32(100)).astype(np.float16)
    assert (float(after), float(library)) == (6.375, 6.359375)
    assert float(np.log1p(584.84).astype(np.float16)) == 6.37109375
    units = near_edges((7, "armpw", 2046, 8404, "own_army", 900.0))
    theirs = (("own_army", 97, 900.0), ("own_army", 98, 57584.0))
    found = compare_grids(army(("own_army", 98, 57584.0)), theirs, units)
    assert found["accepted"] == {}
    assert list(found["channels_differ"]) == ["own_army"]


@pytest.mark.parametrize(("library", "accepted"), [(268483.0, False), (258483.0, True)])
def test_a_crossing_is_judged_by_the_trainings_logarithm(library, accepted):
    # 263,483 metal after the move: the training's logarithm packs it as 7.875 and
    # NumPy's as 7.87890625. The library's 268,483 (7.89453125) lies beyond the
    # tolerance of the first and 258,483 (7.859375) within it, the other way round for
    # the second.
    after = pl.DataFrame(
        {"name": ["own_army"] * 2, "value": [263483.0, 0.0]},
        schema={"name": pl.String, "value": pl.Float32},
    )
    logged = after.select(general.logged_cells()).to_series().to_numpy().astype(np.float16)
    assert float(logged[0]) == 7.875
    assert float(np.log1p(np.float32(263483) / np.float32(100)).astype(np.float16)) == 7.87890625
    units = near_edges((7, "armpw", 2046, 8404, "own_army", 40.0))
    theirs = (("own_army", 97, 40.0), ("own_army", 98, 263443.0))
    found = compare_grids(army(("own_army", 98, library)), theirs, units)
    assert found["accepted"] == ({"own_army": {"moments": 1, "units": 1}} if accepted else {})


def test_a_small_unit_that_vanished_beside_much_metal_passes_within_the_tolerance():
    # the comparison's tolerance, not the search, decides: 5,540 metal logs within it of
    # 5,500, so a unit of 40 that vanished there reads as one that crossed
    units = near_edges((7, "armpw", 2046, 8404, "own_army", 40.0))
    theirs = (("own_army", 97, 40.0), ("own_army", 98, 5500.0))
    found = compare_grids(army(("own_army", 98, 5500.0)), theirs, units)
    assert found["accepted"] == {"own_army": {"moments": 1, "units": 1}}


def test_a_moment_with_a_value_the_library_could_not_give_is_never_explained():
    units = near_edges((7, "armpw", 2046, 8404, "own_army", 100.0))
    theirs = (("own_army", 97, 100.0),)
    mine = army(("own_army", 98, 100.0))
    mine[general.CHANNELS.index("own_army"), 30] = np.nan
    found = compare_grids(mine, theirs, units)
    assert found["accepted"] == {}
    assert found["non_finite"] == {"own_army": 900}


def test_the_limit_counts_whole_choices():
    # 13 units of 40 and the one of 100 that crossed, last in the search: each unit is
    # moved before it is kept, so its choice is the 16,383rd of 16,384 whole choices,
    # within the limit, though the search passes some 32,000 partial ones on the way
    units = near_edges(
        *[(unit_id, "armpw", 2046, 8404, "own_army", 40.0) for unit_id in range(13)],
        (99, "armpw", 2046, 8500, "own_army", 100.0),
    )
    theirs = (("own_army", 97, 620.0),)
    mine = army(("own_army", 97, 520.0), ("own_army", 98, 100.0))
    assert compare_grids(mine, theirs, units)["accepted"] == {
        "own_army": {"moments": 1, "units": 1}
    }


@pytest.mark.parametrize("extra", [0, 1])
def test_too_many_units_near_edges_explain_nothing(extra):
    # as many units as the limit, each worth one metal, cross together; one more and the
    # search does not start
    count = general_inputs.CROSSING_UNITS + extra
    units = near_edges(
        *[(unit_id, "armpw", 2046, 8404, "own_army", 1.0) for unit_id in range(count)]
    )
    theirs = (("own_army", 97, float(count)),)
    mine = army(("own_army", 98, float(count)))
    accepted = compare_grids(mine, theirs, units)["accepted"]
    assert accepted == ({} if extra else {"own_army": {"moments": 1, "units": count}})


def test_the_measured_gaps_are_small_and_cover_the_commanders():
    gaps = general_inputs.unit_middles()
    assert gaps["armcom"] == 3.01
    assert {"armcom", "corcom"} <= gaps.keys()
    assert all(0 < gap < 10 for gap in gaps.values())
