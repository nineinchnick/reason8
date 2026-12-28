import base64
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from reason8.army import general
from reason8.army.own_games import chains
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


@pytest.fixture
def flat_ground(monkeypatch):
    # level, dry, passable ground, for a test without the map's archive
    monkeypatch.setattr(
        general.terrain,
        "cell_terrain",
        lambda name, cell: np.array([[[0.0, 0.0, 1.0]] * 2] * 2, np.float32),
    )


def small_game(
    span: int,
    units: pl.DataFrame,
    positions: pl.DataFrame,
    kinds: pl.DataFrame,
    *,
    ally_teams: dict[int, int],
    sight: pl.DataFrame | None = None,
    reaches: dict[str, float] | None = None,
) -> SimpleNamespace:
    """What `GameTables.run` reads of a game on a map of 2 by 2 cells."""
    sight_schema = {
        "match_id": pl.Int64,
        "unit_id": pl.Int32,
        "ally_team": pl.Int32,
        "sense": pl.String,
        "from_frame": pl.Int32,
        "until_frame": pl.Int32,
    }
    return SimpleNamespace(
        span=span,
        map_name="Map",
        timelines={
            "units": units,
            "positions": positions,
            "sight": pl.DataFrame(schema=sight_schema)
            if sight is None
            else sight.select(*sight_schema).cast(sight_schema),
            "places": pl.DataFrame(schema=entities.PLACE_SCHEMA),
            "coverage": pl.DataFrame(schema=entities.COVERAGE_SCHEMA),
            "features": pl.DataFrame(schema=entities.FEATURE_SCHEMA),
            "reclaim": pl.DataFrame(schema=entities.RECLAIM_SCHEMA),
        },
        army_queues=pl.DataFrame(schema=tables.TABLE_SCHEMAS["army_queues"]),
        visibility=pl.DataFrame(schema=tables.TABLE_SCHEMAS["visibility"]),
        resources=pl.DataFrame(schema=tables.TABLE_SCHEMAS["resources"]),
        teams=pl.DataFrame(
            {"team": list(ally_teams), "ally_team": list(ally_teams.values())}
        ).with_columns(match_id=0, map_x=2048, map_z=2048),
        submerged=pl.DataFrame(
            schema={"match_id": pl.Int64, "unit_id": pl.Int32, "from_frame": pl.Int32}
        ),
        start_spots=pl.DataFrame(
            {"match_id": [0, 0], "side": [0, 1], "spot": [0, 1], "x": [100.0, 1900.0]},
            schema_overrides={"match_id": pl.Int64, "side": pl.Int16, "spot": pl.Int16},
        ).with_columns(z=pl.col("x"), x=pl.col("x").cast(pl.Float32)),
        kinds=kinds,
        middle_reaches=pl.DataFrame(
            list((reaches or {}).items()), schema=general_inputs.REACH_SCHEMA, orient="row"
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


def kinds_of(rows: list[tuple]) -> pl.DataFrame:
    """The unit kinds of a game, from name, class, metal and kind of building. None is shown to
    an enemy as another."""
    return pl.DataFrame(
        [
            {
                "unit_def": name,
                "class": unit_class,
                "metal": metal,
                "extractor": building == "extractors",
                "building": building,
                "tech": 1,
                "range": 300.0,
                "map_weapon": False,
                "shown_as": None,
            }
            for name, unit_class, metal, building in rows
        ],
        schema_overrides={"building": pl.String, "tech": pl.Int8, "shown_as": pl.String},
    )


def test_only_an_older_librarys_clamped_team_reads_a_late_minute_as_the_eighteenth(
    tmp_path, flat_ground
):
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
    kinds = kinds_of([("tank", "assault", 100.0, None)])
    game = small_game(span, units, positions, kinds, ally_teams={3: 0, 4: 1})
    clamped = {"frame": span + 1, "team": 3, "ai": 0, "moment": span, "tick": True, "kinds": []}
    line = json.dumps({"v": 1, "kind": "general_decision", "clamped": True, **clamped})
    decisions = {3: [events.parse_line(line)], 4: [decision(span, True, [])]}
    result = general_inputs.GameTables.run(game, tmp_path, decisions, [])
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
    rebuilt = general_inputs.GameTables.run(game, missing, {5: [decision(span, True, [])]}, [])
    assert rebuilt["frames"].is_empty()
    assert len(rebuilt["inputs"]) == 0


#: One of each of what the general counts of a side's units and buildings.
COUNTED_KINDS = kinds_of(
    [
        ("commander", "commander", 2700.0, None),
        ("tank", "assault", 200.0, None),
        ("scout", "scout", 30.0, None),
        ("engineer", "builder", 110.0, None),
        ("extractor", "structure", 50.0, "extractors"),
        ("lab", "factory", 470.0, "production"),
        ("tower", "defence", 90.0, "towers"),
    ]
)


def counted_game(
    span: int, places: list[tuple[int, int, str, int, int]], reaches: dict[str, float]
) -> SimpleNamespace:
    """A game of units that stand still: id, team, type and place of each. Teams 3 and 5
    are allies and always see team 4's units but for those numbered from 100, which they
    lose from sight halfway."""
    moving = {"commander", "tank", "scout", "engineer"}
    units = pl.DataFrame(
        [
            {"unit_id": unit, "team": team, "unit_def": name, "moves": name in moving}
            | {"x": x, "z": z}
            for unit, team, name, x, z in places
        ]
    ).with_columns(match_id=0, from_frame=0, finished_frame=0, until_frame=span + 1)
    positions = pl.DataFrame(
        schema={
            "match_id": pl.Int64,
            "unit_id": pl.Int32,
            "frame": pl.Int32,
            "x": pl.Int32,
            "z": pl.Int32,
            "health_pct": pl.Int16,
        }
    )
    sight = units.filter(pl.col("team") == 4).select(
        "match_id",
        "unit_id",
        pl.lit(0).alias("ally_team"),
        pl.lit("los").alias("sense"),
        "from_frame",
        pl.when(pl.col("unit_id") >= 100)
        .then(span // 2)
        .otherwise("until_frame")
        .alias("until_frame"),
    )
    return small_game(
        span,
        units,
        positions,
        COUNTED_KINDS,
        ally_teams={3: 0, 5: 0, 4: 1},
        sight=sight,
        reaches=reaches,
    )


def test_every_quantity_of_the_queries_is_known_at_a_cells_edge(tmp_path, monkeypatch, flat_ground):
    # units whose middle can fall anywhere on the map: all that the queries count can
    # leave its cell, and so has to equal what they count, channel by channel
    monkeypatch.setattr(general, "mirrored", lambda name, x, z, size: (x, z))
    names = COUNTED_KINDS["unit_def"].to_list()
    places = [
        (10 * team + index, team, name, 300 + 1100 * (index % 2), 1500)
        for team in (3, 5)
        for index, name in enumerate(names)
    ]
    places += [(40, 4, "commander", 200, 200), (41, 4, "tower", 200, 200)]
    places += [(100, 4, "lab", 1500, 200), (101, 4, "extractor", 200, 1500)]
    span = 60 * general.SECOND
    game = counted_game(span, places, dict.fromkeys(names, 5000.0))

    built = general_inputs.GameTables.run(game, tmp_path, {3: [decision(span, True, [])]}, [])

    queried = general_inputs.in_units(
        built["inputs"][0].reshape(len(general.CHANNELS), general.CELLS)
    )
    lowest, _ = general_inputs.edge_bounds(queried, built["edges"])
    channels = [general.CHANNELS.index(name) for name in general_inputs.EDGE_CHANNELS]
    np.testing.assert_allclose(lowest[channels], 0, atol=1.5)
    counted = {
        name for name in general_inputs.EDGE_CHANNELS if queried[general.CHANNELS.index(name)].any()
    }
    assert counted == {
        *("own_army", "own_scouts", "own_builders", "own_commander", "own_extractors"),
        *("own_structures", "own_assault", "own_buildings_extractors"),
        *("own_buildings_production", "own_buildings_towers"),
        *("ally_army", "ally_extractors", "ally_structures", "ally_assault"),
        *("ally_buildings_extractors", "ally_buildings_production", "ally_buildings_towers"),
        "enemy_seen_buildings_towers",
        *("enemy_remembered_buildings_production", "enemy_remembered_buildings_extractors"),
    }


@pytest.mark.parametrize(
    ("x", "reach", "cells"),
    [
        pytest.param(1024, 0.0, {0, 1}, id="base and middle on the edge"),
        pytest.param(1024, 3.0, {0, 1}, id="base on the edge"),
        pytest.param(1021, 3.0, {0, 1}, id="middle reaches the edge"),
        pytest.param(1016, 3.0, set(), id="middle stays short of the edge"),
        pytest.param(1032, 3.0, set(), id="middle stays past the edge"),
    ],
)
def test_a_building_can_count_in_the_cells_its_middle_can_fall_in(
    tmp_path, flat_ground, x, reach, cells
):
    span = 60 * general.SECOND
    places = [(1, 3, "tank", 200, 200), (2, 3, "lab", x, 200)]
    game = counted_game(span, places, {"lab": reach})
    game.start_spots = game.start_spots.clear()

    built = general_inputs.GameTables.run(game, tmp_path, {3: [decision(span, True, [])]}, [])

    channel = general.CHANNELS.index("own_buildings_production")
    edges = built["edges"].filter(pl.col("channel") == channel)
    assert set(edges["cell"]) == cells
    if cells:
        base = x // 1024
        assert edges.filter(pl.col("cell") == base)["leaving"].to_list() == [470.0]
        assert edges.filter(pl.col("cell") != base)["entering"].to_list() == [470.0]


def test_only_disguises_in_the_game_need_a_kind(tmp_path, flat_ground):
    span = 60 * general.SECOND
    game = counted_game(span, [(1, 3, "tank", 200, 200), (40, 4, "tower", 1500, 200)], {})
    decisions = {3: [decision(span, True, [])]}

    def shown(**types):
        return COUNTED_KINDS.with_columns(
            shown_as=pl.col("unit_def").replace_strict(types, default=None)
        )

    game.kinds = shown(lab="scavdrag")
    unused = general_inputs.GameTables.run(game, tmp_path, decisions, [])
    assert len(unused["inputs"]) == 1

    game.kinds = shown(lab="scavdrag", tower="cordrag")
    with pytest.raises(ValueError, match=r"No unit kinds for \['cordrag'\]"):
        general_inputs.GameTables.run(game, tmp_path, decisions, [])


HALFWAY = 30 * general.SECOND


def coverage_with_square(frame: int, x: int, z: int) -> dict:
    """A sample of the first side's sight with only the 256-unit square of a place seen."""
    columns = 2048 // 256
    bits = ["0"] * (columns * columns)
    bits[z // 256 * columns + x // 256] = "1"
    grid = f"{int(''.join(bits), 2):0{len(bits) // 4}x}"
    sample = {"match_id": 0, "ally_team": 0, "frame": frame, "cell": 256, "columns": columns}
    return sample | {"los": grid, "radar": grid}


def tower_grid(
    tmp_path,
    library_remembers: list[int],
    *,
    destroyed: bool = True,
    looked_at: bool = True,
) -> tuple[dict, np.ndarray]:
    """The queries' run and grid at the end of a game in which team 3 lost sight of the
    enemy tower 100, which then may be destroyed and its place seen again."""
    span = 60 * general.SECOND
    game = counted_game(span, [(1, 3, "tank", 200, 200), (100, 4, "tower", 1500, 200)], {})
    if destroyed:
        game.timelines["units"] = game.timelines["units"].with_columns(
            until_frame=pl.when(pl.col("unit_id") == 100)
            .then(HALFWAY + 60)
            .otherwise("until_frame")
        )
    place = (1500, 200) if looked_at else (100, 1900)
    game.timelines["coverage"] = pl.DataFrame(
        [coverage_with_square(HALFWAY + 300, *place)], schema=entities.COVERAGE_SCHEMA
    )
    logged = logged_units(span, [], [[unit, 1500, 200, 900, 0, 0, 1] for unit in library_remembers])
    built = general_inputs.GameTables.run(
        game,
        tmp_path,
        {3: [decision(span, True, [])]},
        [],
        structures=general_inputs.remembered_structures({3: [logged]}),
    )
    grid = general_inputs.in_units(built["inputs"][0].reshape(len(general.CHANNELS), general.CELLS))
    return built, grid


@pytest.mark.parametrize(
    ("library_remembers", "metal"),
    [
        pytest.param([100], 90, id="the library still remembers it"),
        pytest.param([], 0, id="the library forgot it too"),
        pytest.param([555], 0, id="the library remembers a building that never was"),
    ],
)
def test_a_dead_building_counts_for_the_queries_only_while_the_library_remembers_it(
    tmp_path, flat_ground, library_remembers, metal
):
    built, grid = tower_grid(tmp_path, library_remembers)

    towers = grid[general.CHANNELS.index("enemy_remembered_buildings_towers")]
    assert towers.sum() == pytest.approx(metal, abs=1)
    assert bool(grid[general.CHANNELS.index("enemy_tower_reach")].any()) is bool(metal)
    assert general_inputs.forgotten_structures(built["forgotten"], 3) == {
        "buildings": 1,
        "kept": {100: 1.0} if metal else {},
    }
    added = {
        name: (before, after)
        for _, name, before, after in built["memory"].iter_rows()
        if before != after
    }
    if metal:
        assert added["enemy_remembered_buildings_towers"] == (0, metal)
    else:
        assert added == {}


@pytest.mark.parametrize(
    ("destroyed", "looked_at"),
    [
        pytest.param(False, True, id="it still stands"),
        pytest.param(True, False, id="its place was not seen again"),
    ],
)
def test_a_building_the_library_forgets_too_early_stays_with_the_queries(
    tmp_path, flat_ground, destroyed, looked_at
):
    built, grid = tower_grid(tmp_path, [], destroyed=destroyed, looked_at=looked_at)

    towers = grid[general.CHANNELS.index("enemy_remembered_buildings_towers")]
    assert towers.sum() == pytest.approx(90, abs=1)
    assert built["forgotten"].is_empty()


@pytest.mark.parametrize(
    ("once_in_sight", "typed"),
    [pytest.param(True, True, id="seen before"), pytest.param(False, False, id="never seen")],
)
def test_radar_moves_only_a_building_the_team_never_saw(
    tmp_path, flat_ground, once_in_sight, typed
):
    span = 60 * general.SECOND
    game = counted_game(span, [(1, 3, "tank", 200, 200), (100, 4, "tower", 1500, 200)], {})
    contacts = [("los", 0, 300)] * once_in_sight + [("radar", 600, 900)]
    game.timelines["sight"] = pl.DataFrame(
        [
            {"match_id": 0, "unit_id": 100, "ally_team": 0, "sense": sense}
            | {"from_frame": start, "until_frame": end}
            for sense, start, end in contacts
        ],
        schema=game.timelines["sight"].schema,
    )

    built = general_inputs.GameTables.run(game, tmp_path, {3: [decision(span, True, [])]}, [])

    (remembered,) = built["units"]["remembered"].to_dicts()
    assert remembered["typed"] is typed
    assert ((remembered["x"], remembered["z"]) == (1500, 200)) is once_in_sight


def test_each_building_weighs_by_the_share_of_the_moments_it_was_kept():
    forgotten = pl.DataFrame(
        [(3, 300, 7, True), (3, 600, 7, True), (3, 600, 8, True), (3, 900, 8, False)]
        + [(3, 900, 9, False), (4, 900, 7, True)],
        schema=["team", "frame", "unit_id", "kept"],
        orient="row",
    )
    assert general_inputs.forgotten_structures(forgotten, 3) == {
        "buildings": 3,
        "kept": {7: 1.0, 8: 0.5},
    }


def forgotten_report(buildings: int, kept: dict[int, float], shot: int | None = 0) -> dict:
    return {"forgotten": {"buildings": buildings, "kept": kept}, "unseen_shooters": shot}


@pytest.mark.parametrize(
    ("reports", "fails"),
    [
        pytest.param({3: (0, {}), 4: (0, {})}, False, id="no dead building"),
        pytest.param({3: (1, {7: 1.0}), 4: (1, {7: 1.0})}, False, id="one building for all teams"),
        pytest.param({3: (2, {7: 1.0, 8: 1.0})}, False, id="two buildings, never forgotten"),
        pytest.param({3: (9, {6: 1.0, 7: 1.0, 8: 1.0})}, False, id="three of many"),
        pytest.param({3: (9, dict.fromkeys(range(9), 0.2))}, False, id="all a little late"),
        pytest.param({3: (9, dict.fromkeys(range(9), 0.8))}, True, id="all very late"),
        pytest.param({3: (9, dict.fromkeys(range(9), 1.0))}, True, id="none ever forgotten"),
        pytest.param({3: (2, {6: 1.0, 7: 1.0}), 4: (1, {8: 1.0})}, True, id="three over two teams"),
    ],
)
def test_a_library_that_keeps_many_dead_buildings_fails(reports, fails):
    found = {team: forgotten_report(*report) for team, report in reports.items()}
    assert bool(general_inputs.memory_errors(found)) is fails


def test_the_notes_count_what_the_queries_took_from_the_library():
    reports = {3: forgotten_report(6, {7: 0.1}, 2), 4: forgotten_report(4, {7: 1.0, 8: 0.2}, 1)}
    assert general_inputs.memory_notes(reports) == [
        "general inputs, dead buildings: the library forgets 3 of 10 later than the queries, "
        "counted per team",
        "general inputs, units shot by an enemy that died first: 3 counted as lost",
    ]
    without_table = general_inputs.memory_notes({3: forgotten_report(0, {}, None)})
    assert "tools/own_games_weapons.py" in without_table[1]


SHOT, EXPLOSION, CRASH = 218, 857, -8


def destroyed_unit(
    unit: int, weapon: int | None, by_team: int = -1, *, reclaimed: bool = False
) -> dict:
    return {"kind": "destroyed", "unit_id": unit, "team": 3, "by_team": by_team} | {
        "weapon_def": weapon,
        "reclaimed": reclaimed,
    }


def test_the_notes_say_what_the_librarys_memory_changed():
    towers, reach = "enemy_remembered_buildings_towers", "enemy_tower_reach"
    reports = {
        3: {"library_memory": {towers: {"queries": 100.0, "with_library": 130.0}}},
        4: {
            "library_memory": {
                towers: {"queries": 100.0, "with_library": 90.0},
                reach: {"queries": 0.0, "with_library": 5.0},
            }
        },
        5: {"library_memory": {towers: {"queries": 200.0, "with_library": 200.0}}},
    }
    assert general_inputs.library_memory_notes(reports) == [
        f"general inputs, taken from the library's memory: {towers} +5.0%, {reach} from nothing"
    ]
    assert general_inputs.library_memory_notes({5: reports[5]}) == [
        "general inputs, taken from the library's memory: nothing"
    ]


def class_report(**differ: int) -> dict:
    none = dict.fromkeys(general_inputs.CLASS_QUESTIONS, 0)
    return {"units": {"classes": {"units": 1000, **none, **differ}}}


@pytest.mark.parametrize("question", general_inputs.CLASS_QUESTIONS)
def test_enemies_classed_differently_fail_beyond_a_thousandth_of_the_game(question):
    whole = {3: class_report(**{question: 2}), 4: class_report(), 5: {"units": None}}
    assert general_inputs.class_errors(whole) == []
    whole[4] = class_report(**{question: 1})
    (error,) = general_inputs.class_errors(whole)
    assert f"{general_inputs.CLASS_QUESTIONS[question]} of 3 of the 2000" in error


def test_the_signed_sums_are_of_the_teams_own_moments_and_in_metal():
    size = len(general.CHANNELS) * general.CELLS
    army, scouts = (general.CHANNELS.index(name) for name in ("enemy_army", "own_scouts"))
    theirs = np.zeros((3, size), np.float32)
    theirs[:, army * general.CELLS + 5] = np.log1p(400 / 100)
    theirs[0] = 1.0  # another team's
    mine = theirs[1].copy()
    mine[army * general.CELLS + 5] = np.log1p(300 / 100)
    mine[scouts * general.CELLS] = np.nan
    frames = pl.DataFrame({"team": [4, 3, 3], "frame": [900, 900, 1800]})
    logged = [logged_grid(900, mine), logged_grid(1800, mine), logged_grid(2700, mine)]
    read = [name for name in general.CHANNELS if name != "own_army"]

    found = general_inputs.signed_sums(logged, theirs, frames, 3, channels=read)

    assert found["moments"] == 2
    assert found["channels"]["enemy_army"] == pytest.approx([600, 800], rel=1e-3)
    assert found["channels"]["own_scouts"] == [0, 0]
    assert "own_army" not in found["channels"]
    assert found["facts"] is None
    nothing = general_inputs.signed_sums(logged, theirs, frames, 5)
    assert nothing == {"moments": 0, "channels": {}, "facts": None}


def test_only_a_shot_without_a_shooter_is_given_to_the_enemy():
    events_schema = {
        "kind": pl.String,
        "unit_id": pl.Int32,
        "team": pl.Int16,
        "by_team": pl.Int16,
        "weapon_def": pl.Int32,
        "reclaimed": pl.Boolean,
    }
    found = pl.DataFrame(
        [
            destroyed_unit(1, SHOT),
            destroyed_unit(2, EXPLOSION),
            destroyed_unit(3, CRASH),
            destroyed_unit(4, SHOT, reclaimed=True),
            destroyed_unit(5, SHOT, by_team=5),
            destroyed_unit(6, None),
            destroyed_unit(7, SHOT) | {"kind": "created"},
        ],
        schema=events_schema,
    )
    allies = {3: 0, 5: 0, 4: 1}

    named, counts = general_inputs.name_unseen_shooters(found, allies, {EXPLOSION})

    assert named["by_team"].to_list() == [4, -1, -1, -1, 5, -1, -1]
    assert counts == {3: 1}
    unknown, uncounted = general_inputs.name_unseen_shooters(found, allies, None)
    assert unknown.equals(found)
    assert uncounted is None


def test_the_explosions_come_from_the_games_weapon_table(tmp_path):
    folder = chains.weapon_folder(tmp_path, "Game 1")
    folder.mkdir(parents=True)
    (folder / chains.NAMES_FILE).write_text(
        "weapon_def\tname\tarea_of_effect\n218\trocket\t64\n857\tboom\t90\n900\tselfd\t90\n"
    )
    (folder / chains.UNIT_WEAPONS_FILE).write_text(
        "unit_def\trole\tweapon\ntank\tshot\trocket\ntank\texplosion\tboom\n"
        "tank\tself_destruct\tselfd\n"
    )
    assert general_inputs.explosion_weapons(tmp_path, "Game 1") == {857, 900}
    assert general_inputs.explosion_weapons(tmp_path, "Game 2") is None


def test_how_far_a_middle_lies_from_its_base_counts_height_only_for_units_that_tilt(monkeypatch):
    units = {"lab": SimpleNamespace(is_static=True), "tank": SimpleNamespace(is_static=False)}
    monkeypatch.setattr(general_inputs.unitdefs, "game_unit_defs", lambda *_: units)
    monkeypatch.setattr(
        general_inputs.models, "unit_middles", lambda *_: dict.fromkeys(units, (3.0, 12.0, 4.0))
    )
    found = general_inputs.middle_reaches(None, "game")
    assert dict(found.iter_rows()) == {"lab": 5.0, "tank": 13.0}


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


def edge_of(metal: float, moments: list[int]) -> pl.DataFrame:
    """A unit of the player's army of `metal` that can count in cell 0 or 1."""
    return pl.DataFrame(
        [
            {"team": 3, "frame": moment, "channel": general.CHANNELS.index("own_army")}
            | {"cell": cell, "leaving": leaving, "entering": entering}
            for moment in moments
            for cell, leaving, entering in ((0, metal, 0.0), (1, 0.0, metal))
        ],
        schema=general_inputs.EDGE_SCHEMA,
    )


@pytest.mark.parametrize(
    ("mine_cell", "edge_metal", "edges", "positions", "failed"),
    [
        pytest.param(1, 200.0, 20, 0, [], id="a unit on the edge"),
        pytest.param(2, 200.0, 0, 20, [], id="a unit on the edge in a cell it cannot reach"),
        pytest.param(1, 50.0, 0, 20, [], id="more metal than stands on the edge"),
        pytest.param(None, 200.0, 0, 0, ["own_army"], id="a unit on the edge is missing"),
    ],
)
def test_only_a_unit_that_can_stand_over_the_edge_is_no_difference(
    mine_cell, edge_metal, edges, positions, failed
):
    # a building counts there at every moment of the game
    moments = list(range(900, 900 + 20 * 30, 30))
    frames = pl.DataFrame({"team": [3] * 20, "frame": moments})
    found = general_inputs.compare_inputs(
        [logged_grid(moment, one_unit(mine_cell)) for moment in moments],
        np.stack([one_unit(0)] * 20),
        frames,
        3,
        edges=edge_of(edge_metal, moments),
    )
    assert found["kinds"][general_inputs.EDGE_KIND] == edges
    assert found["kinds"]["unit positions"] == positions
    assert found["beyond_tolerance"] == failed
    assert bool(general_inputs.kind_errors({3: found})) is bool(positions)


def test_the_kinds_judged_over_the_game_and_their_limits():
    expected = {
        "unit positions": 0.05,
        "own threats": 0.20,
        "big threats": 0.75,
        "allies' threats": 0.65,
    }
    assert general_inputs.KIND_LIMITS == expected


@pytest.mark.parametrize(
    ("kind", "limit"),
    [("unit positions", 5), ("own threats", 20), ("big threats", 75), ("allies' threats", 65)],
)
def test_a_kind_fails_beyond_its_share_of_the_games_moments(kind, limit):

    def differing(moments_by_team: dict[int, tuple[int, int]]) -> dict:
        return {
            team: {
                "compared": compared,
                "kinds": dict.fromkeys(general_inputs.ACCEPTED_KINDS, 0) | {kind: moments},
                "lit": dict.fromkeys(general_inputs.LIT_KINDS, compared),
            }
            for team, (compared, moments) in moments_by_team.items()
        }

    # one team differs in all of its moments; over the game's 100 it is the limit
    assert general_inputs.kind_errors(differing({3: (5, 5), 4: (95, limit - 5)})) == []
    judged = "team-moments that have one" if kind in general_inputs.LIT_KINDS else "team-moments"
    assert general_inputs.kind_errors(differing({3: (5, 5), 4: (95, limit - 4)})) == [
        f"general inputs, {kind}: differ in {limit + 1} of 100 {judged}, more than {limit}%"
    ]


@pytest.mark.parametrize(
    ("live", "offline", "fails"),
    [
        # one side sizes a few of the moments' threats below the line
        pytest.param([1] * 6 + [0] * 14, [1] * 10 + [0] * 10, False, id="sized near the line"),
        pytest.param([0] * 20, [1] * 4 + [0] * 16, True, id="library never lights it"),
        pytest.param([1] * 20, [1] * 4 + [0] * 16, True, id="library lights every threat"),
    ],
)
def test_big_threats_are_judged_over_the_moments_that_have_one(live, offline, fails):
    channel = general.CHANNELS.index("event_big") * general.CELLS
    frames = pl.DataFrame({"team": [3] * 20, "frame": list(range(0, 600, 30))})

    def grid(lit: int) -> np.ndarray:
        values = np.zeros(len(general.CHANNELS) * general.CELLS, np.float32)
        values[channel] = lit
        return values

    found = general_inputs.compare_inputs(
        [logged_grid(frame, grid(lit)) for frame, lit in zip(frames["frame"], live, strict=True)],
        np.stack([grid(lit) for lit in offline]),
        frames,
        3,
    )

    assert found["beyond_tolerance"] == []
    assert bool(general_inputs.kind_errors({3: found})) is fails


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
    assert found["kinds"]["big threats"] == 1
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
    assert units["classes"] == {
        "units": 4,
        "moves_differ": 0,
        "typed_differ": 0,
        "army_differ": 0,
    }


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
    assert units["classes"] == {
        "units": 0,
        "moves_differ": 0,
        "typed_differ": 0,
        "army_differ": 0,
    }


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

    assert units["classes"] == {
        "units": 4,
        "moves_differ": 1,
        "typed_differ": 1,
        "army_differ": 1,
    }
    assert units["states_structures"] == {
        "queries not held, library remembered": 1,
        "queries remembered, library remembered": 1,
    }


def test_units_are_not_compared_without_logged_enemies():
    logged = [logged_grid(300, np.zeros(4, np.float32))]
    queried = queried_units(enemies=[], remembered=[])
    frames = pl.DataFrame({"team": [3], "frame": [300]})

    assert general_inputs.compare_units(logged, queried, frames, 3, (4, 4)) is None
