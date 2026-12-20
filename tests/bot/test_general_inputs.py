import base64
import json

import duckdb
import numpy as np
import polars as pl
import pytest

from reason8.army import general
from reason8.bot import events, general_inputs
from reason8.context import entities
from reason8.headless import tables
from reason8.paths import REPO_ROOT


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

    # an orders network decides at its steps, between the ticks too, and never at a tick
    stepped = tmp_path / "steps"
    stepped.mkdir()
    two_steps = {3: [decision(span - 150, False, []), decision(span, False, [])], 4: decisions[4]}
    stepped_run = general_inputs.GameTables.run(game, stepped, two_steps, [], {4}, 150)
    steps = stepped_run["queried"]
    assert steps.height > 0 and not steps["tick"].any()
    # the tanks are assault without orders, so each is headed where it stands; a step
    # reads where the army was headed when it came, and a first step reads nothing
    headed = stepped_run["headed"]
    assert headed.shape == (3, len(general.CLASSES), general.CELLS)
    rows = {key: row for row, key in enumerate(stepped_run["frames"].iter_rows())}
    assert (headed[rows[(3, span - 150)]] == 0).all() and (headed[rows[(4, span)]] == 0).all()
    later = headed[rows[(3, span)], general.CLASSES.index("assault")]
    assert later.sum() == pytest.approx(1.0) and later.max() == pytest.approx(1.0)
    # by then the tank had moved from (10, 10) to (1200, 10), the next cell
    assert later[1] == pytest.approx(1.0)
    assert result["headed"] is None
    assert (steps["frame"] % 150 == 0).all()
    assert (steps["frame"] % general_inputs.training.SETTINGS["tick_frames"] != 0).any()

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
    channel = general.CHANNELS.index("own_buildings_energy")
    mine[channel * general.CELLS : (channel + 1) * general.CELLS] = 0.0
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    found = general_inputs.compare_inputs([logged_grid(900, mine)], theirs[None], frames, 3)
    assert found["beyond_tolerance"] == ["own_buildings_energy"]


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


def test_the_threats_leave_the_channel_limits_and_unit_positions_keep_them():
    empty = {"moments": 3, "difference_share": None}
    found = {"own_army": empty, "event_big": empty, "wreck_metal": empty}
    assert general_inputs.beyond_tolerance(found, 20) == ["own_army", "wreck_metal"]


def one_unit(cell: int | None) -> np.ndarray:
    """A grid with 200 metal of the player's army in `cell`, or none."""
    grid = np.zeros(len(general.CHANNELS) * general.CELLS, np.float32)
    if cell is not None:
        grid[general.CHANNELS.index("own_army") * general.CELLS + cell] = np.log1p(2.0)
    return grid


@pytest.mark.parametrize(("mine_cell", "accepted"), [(1, True), (None, False)])
def test_a_unit_in_the_next_cell_is_a_position_and_a_missing_one_fails(mine_cell, accepted):
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    found = general_inputs.compare_inputs(
        [logged_grid(900, one_unit(mine_cell))], one_unit(0)[None], frames, 3
    )
    assert found["kinds"]["unit positions"] == int(accepted)
    assert found["beyond_tolerance"] == ([] if accepted else ["own_army"])


def test_the_kinds_judged_over_the_game_and_their_limits():
    expected = {"unit positions": 0.25, "own threats": 0.20, "allies' threats": 0.65}
    assert general_inputs.KIND_LIMITS == expected


@pytest.mark.parametrize(
    ("kind", "limit"), [("unit positions", 25), ("own threats", 20), ("allies' threats", 65)]
)
def test_a_kind_fails_beyond_its_share_of_the_games_moments(kind, limit):

    def differing(moments_by_team: dict[int, tuple[int, int]]) -> dict:
        return {
            team: {
                "compared": compared,
                "kinds": dict.fromkeys(general_inputs.ACCEPTED_KINDS, 0) | {kind: moments},
            }
            for team, (compared, moments) in moments_by_team.items()
        }

    # one team differs in all of its moments; over the game's 100 it is the limit
    assert general_inputs.kind_errors(differing({3: (10, 10), 4: (90, limit - 10)})) == []
    assert general_inputs.kind_errors(differing({3: (10, 10), 4: (90, limit - 9)})) == [
        f"general inputs, {kind}: differ in {limit + 1} of 100 team-moments, more than {limit}%"
    ]


def test_the_notes_count_each_moment_once_per_kind_and_only_read_channels():
    size = len(general.CHANNELS) * general.CELLS
    theirs = np.full(size, np.log1p(0.9), np.float32)
    mine = theirs.copy()
    for name in ("event_threat", "big", "event_ally_threat", "damaged"):
        channel = general.CHANNELS.index(name)
        mine[channel * general.CELLS : (channel + 1) * general.CELLS] = np.log1p(1.8)
    # a unit of each counted one cell over: the channel's total stays the same
    for name in ("own_army", "ally_raider"):
        start = general.CHANNELS.index(name) * general.CELLS
        mine[start : start + 2] = [0.0, np.log1p(1.8)]
    frames = pl.DataFrame({"team": [3], "frame": [900]})
    read = [name for name in general.CHANNELS if name != "damaged"]
    found = general_inputs.compare_inputs(
        [logged_grid(900, mine)], theirs[None], frames, 3, channels=read
    )
    assert found["kinds"]["unit positions"] == 1
    assert found["kinds"]["own threats"] == 1
    assert found["kinds"]["allies' threats"] == 1
    assert found["kinds"]["damaged"] == 0
    assert found["beyond_tolerance"] == []
    notes = general_inputs.kind_notes({3: found, 4: found})
    assert "general inputs, unit positions: differ in 2 of 2 team-moments" in notes
    assert "general inputs, damaged: differ in 0 of 2 team-moments" in notes


def test_the_accepted_kinds_name_inputs():
    for channels in general_inputs.ACCEPTED_KINDS.values():
        assert channels
        assert set(channels) <= set(general.CHANNELS)
    assert set(general_inputs.KIND_LIMITS) <= set(general_inputs.ACCEPTED_KINDS)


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


def logged_headed(moment: int, shares: np.ndarray) -> events.Event:
    encoded = base64.b64encode(shares.astype("<f2").tobytes()).decode()
    return events.make(
        "general_inputs", frame=moment + 1, team=3, moment=moment, grid="", headed=encoded
    )


def test_where_the_army_is_headed_fails_beyond_the_own_units_limit():
    frames = pl.DataFrame({"team": [3] * 20, "frame": [150 * (step + 1) for step in range(20)]})
    theirs = np.zeros((20, 2, general.CELLS), np.float32)
    theirs[:, 0, 5] = 1.0
    alike = [logged_headed(150 * (step + 1), theirs[step]) for step in range(20)]
    # at two steps of twenty, the raiders are all headed elsewhere
    apart = theirs.copy()
    apart[:2, 0, 5], apart[:2, 0, 6] = 0.0, 1.0
    differ = [logged_headed(150 * (step + 1), apart[step]) for step in range(20)]
    # at a third, the library has assault the queries do not
    missing = apart.copy()
    missing[2, 1, 7] = 1.0
    more = [logged_headed(150 * (step + 1), missing[step]) for step in range(20)]

    same = general_inputs.compare_headed(alike, theirs, frames, 3)
    two = general_inputs.compare_headed(differ, theirs, frames, 3)
    three = general_inputs.compare_headed(more, theirs, frames, 3)

    assert (same["compared"], same["moments"], same["beyond_tolerance"]) == (20, 0, False)
    assert general_inputs.headed_errors(3, same) == []
    # 10% of the steps, but a tenth of the metal: at the limit, not beyond it
    assert (two["moments"], two["mean_share_elsewhere"], two["beyond_tolerance"]) == (2, 0.1, False)
    assert three["moments"] == 3 and three["beyond_tolerance"]
    assert "beyond tolerance" in general_inputs.headed_errors(3, three)[0]


def test_a_network_reading_where_the_army_is_headed_must_log_it():
    frames = pl.DataFrame({"team": [3], "frame": [150]})
    logged = [logged_grid(150, np.zeros(4, np.float32))]

    found = general_inputs.compare_headed(logged, np.zeros((1, 2, general.CELLS)), frames, 3)

    assert (found["compared"], found["missing"]) == (1, 1)
    assert "logged no headed shares at 1 of 1 steps" in general_inputs.headed_errors(3, found)[0]


def test_one_logged_step_does_not_cover_steps_logged_without_where_the_army_is_headed():
    frames = pl.DataFrame({"team": [3] * 20, "frame": [150 * (step + 1) for step in range(20)]})
    theirs = np.zeros((20, 2, general.CELLS), np.float32)
    logged = [logged_headed(150, theirs[0])]
    logged += [logged_grid(150 * (step + 1), np.zeros(4, np.float32)) for step in range(1, 20)]

    found = general_inputs.compare_headed(logged, theirs, frames, 3)

    assert (found["compared"], found["missing"], found["moments"]) == (20, 19, 0)
    assert general_inputs.headed_errors(3, found) != []


def test_a_quarter_of_every_class_headed_elsewhere_at_every_step_fails():
    frames = pl.DataFrame({"team": [3] * 20, "frame": [150 * (step + 1) for step in range(20)]})
    theirs = np.zeros((20, 2, general.CELLS), np.float32)
    theirs[:, :, 5] = 1.0
    mine = theirs.copy()
    mine[:, :, 5], mine[:, :, 6] = 0.75, 0.25
    logged = [logged_headed(150 * (step + 1), mine[step]) for step in range(20)]

    found = general_inputs.compare_headed(logged, theirs, frames, 3)

    assert (found["moments"], found["mean_share_elsewhere"]) == (20, 0.25)
    assert "beyond tolerance" in general_inputs.headed_errors(3, found)[0]


def test_only_a_bundle_whose_network_reads_where_the_army_is_headed_is_checked_for_it(tmp_path):
    models = REPO_ROOT / "tests" / "models"
    plain = tmp_path / "plain"
    plain.mkdir()
    manifest = json.loads((models / "army_orders" / "manifest.json").read_text())
    (plain / "manifest.json").write_text(json.dumps(manifest | {"headed": False}))

    assert general_inputs.bundle_headed(models / "army_orders")
    assert not general_inputs.bundle_headed(plain)
    assert not general_inputs.bundle_headed(models / "army_general")


def test_the_bundle_says_which_moments_its_network_decides_at():
    models = REPO_ROOT / "tests" / "models"
    assert general_inputs.bundle_step_frames(models / "army_orders") == 150
    assert general_inputs.bundle_step_frames(models / "army_general") == 0


@pytest.mark.parametrize(("step_frames", "kinds"), [(150, ["sighting"]), (0, [])])
def test_a_live_step_has_the_kinds_of_the_events_of_the_step_before_it(step_frames, kinds):
    query = general_inputs.LIVE_MOMENTS.read_text().split(";")[0]
    connection = duckdb.connect()
    connection.execute("set variable step_frames = ?", [step_frames])
    connection.execute("set variable debounce_frames = 150")
    connection.execute("set variable moment_kinds = ['loss', 'sighting']")
    connection.execute("create table live_moments as select 3 as team, 300 as frame, false as tick")
    # a sighting between the steps at 150 and 300, and a loss before the step at 150
    connection.execute(
        "create table events as select * from (values (3, 200, 'sighting'), (3, 140, 'loss'))"
        " as event(team, frame, kind)"
    )
    connection.execute(query)

    found = connection.execute("select kinds from candidate_moments").fetchone()[0]

    assert found == kinds


def test_the_check_gives_the_queries_every_setting_the_training_gives():
    # a step's threat sizes read `threat_reach`: left unset, no threat of the check is big
    settings = general_inputs.live_settings(9000)
    for given in (
        general_inputs.training.SETTINGS,
        general_inputs.training.KNOWLEDGE_SETTINGS,
        general_inputs.training.ANSWER_SETTINGS,
    ):
        for name, value in given.items():
            if name in ("end_frame", "last_frame"):
                continue
            assert settings[name] == value, name
    assert settings["end_frame"] == settings["last_frame"] == 9000
