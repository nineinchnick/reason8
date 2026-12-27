import shutil
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from reason8.army import general, general_data
from reason8.context import views_sql
from reason8.game import terrain
from reason8.game.unitdefs import UnitDef
from tools import army_general_data

MATCH = 7
NEVER = None
#: A 4 x 4 grid of cells: the coverage squares are cells too.
SIZE = 4096
CELL = 1024
END = 9000


def orders(*points, command=10):
    return [{"command": command, "params": [x, 0, z]} for x, z in points]


def write(path, rows, schema):
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path)
    return str(path)


def coverage_row(frame, squares, radar=()):
    """The coverage sample of ally team 0: a bit per square, four to a hex digit, of the
    squares in sight and those on radar."""
    return (MATCH, 0, frame, CELL, 4, square_digits(squares), square_digits(radar))


def square_digits(squares):
    bits = [0] * 16
    for square in squares:
        bits[square] = 1
    return "".join(
        "0123456789abcdef"[int("".join(map(str, bits[index : index + 4])), 2)]
        for index in range(0, 16, 4)
    )


@pytest.fixture
def game(tmp_path, monkeypatch):
    return build(tmp_path, monkeypatch)


@pytest.fixture
def stepped_game(tmp_path, monkeypatch):
    return build(tmp_path, monkeypatch, steps=True)


def build(
    tmp_path,
    monkeypatch,
    *,
    steps=False,
    threats=(),
    towers=False,
    handover=False,
    contacts=False,
    cycled=False,
    spare_spot=False,
    submerged=False,
    sonar_first=False,
    patrol_ordered=False,
    given_unordered=False,
    decoys=False,
    popups=False,
    commanders=(),
    reused_id=None,
    command_lag=0,
    factory_lag=10,
):
    """Team 0 (the viewer, ally team 0) with one tank and two new tanks later; team 1 (ally
    team 1) with two extractors the viewer saw once and that are destroyed at frame
    2000, one of whose squares the viewer sees after that, and a tower seen only on
    radar. `threats` are team 0's: frame, x, z and the enemy metal at the first event.
    With `towers`, the viewer also sees from frame 100 to 1000 a tower of team 1 at
    (3600, 3600) and a silo whose missiles strike the whole map at (3600, 600). With
    `handover`, team 0 sends a tank at 1510 and gives it to team 1 at 1530. With
    `contacts`, a tank of team 1 at (2560, 512) is in sight from 100 to 200 and on radar
    until 800, then on radar only from 1000 to 1100. With `cycled`, tank 1's queue moves
    on at 1620 with no command of the player behind it, as a patrol does. The player's
    commands reach every other queue change the frame it is made, but that of tank 21,
    `factory_lag` frames after it is finished at 1600, which is its factory's. The map's
    start spots are those of the three teams' and one more next to team 0; with
    `spare_spot`, one more on the enemy's side at (2600, 3600), where nobody started.
    With `submerged`, the extractor at (3600, 600) stands under water, and the viewer
    has its square on sonar from frame 3000; with `sonar_first`, on sonar from 2100 and
    in sight only from 3000. With `patrol_ordered`, a command of the player is behind
    the patrol too; with `given_unordered`, none is behind team 1's first order to tank
    20, given to it 20 frames after it was finished. The commands reach the queues
    `command_lag` frames before their changes (after them when negative). With `decoys`,
    teams 0 and 1 each have a decoy commander, and the viewer sees team 1's at (2600, 1500)
    from 840 to 870. `commanders` are more of them at (2600, 1500): the teams that own one,
    by the frame each got it, the frame it is destroyed, and the viewer's stretches of it,
    each a sense and its two frames. `reused_id` is a tank under the id of the first of
    them: its team and the frames it is created and destroyed. With `popups`, the viewer
    has a pop-up tower at (1500, 1500) and sees one of team 1 at (2600, 1500) from 100 to
    1000; an enemy is shown a piece of wall."""
    units = [
        (MATCH, 1, "tank", 0, 500, 500, 0, 0, NEVER, True),
        (MATCH, 2, "com", 0, 600, 600, 0, 0, NEVER, True),
        (MATCH, 3, "com", 1, 3500, 3500, 0, 0, NEVER, True),
        (MATCH, 4, "com", 2, 1500, 3500, 0, 0, NEVER, True),
        (MATCH, 10, "mex", 1, 2600, 2600, 0, 0, 2000, False),
        (MATCH, 11, "mex", 1, 3600, 600, 0, 0, 2000, False),
        (MATCH, 12, "tower", 1, 600, 3600, 0, 0, NEVER, False),
        (MATCH, 20, "tank", 0, 500, 500, 1000, 1500, 1520, True),
        (MATCH, 20, "tank", 1, 500, 500, 1520, 1500, NEVER, True),
        (MATCH, 22, "tank", 1, 500, 500, 0, 0, NEVER, True),
        (MATCH, 23, "mex", 1, 1500, 500, 0, 100, 1200, False),
        (MATCH, 23, "mex", 0, 1500, 500, 1200, 100, NEVER, False),
        (MATCH, 21, "tank", 0, 500, 500, 1100, 1600, NEVER, True),
    ]
    if handover:
        units += [
            (MATCH, 25, "tank", 0, 500, 500, 1000, 1500, 1530, True),
            (MATCH, 25, "tank", 1, 500, 500, 1530, 1500, NEVER, True),
        ]
    if decoys:
        units += [
            (MATCH, 40, "cordecom", 0, 1500, 1500, 0, 0, NEVER, True),
            (MATCH, 41, "cordecom", 1, 2600, 1500, 0, 0, NEVER, True),
        ]
    if popups:
        units += [
            (MATCH, 50, "popup", 0, 1500, 1500, 0, 0, NEVER, False),
            (MATCH, 51, "popup", 1, 2600, 1500, 0, 0, NEVER, False),
        ]
    for unit_id, (owners, destroyed, _) in enumerate(commanders, start=60):
        units += [
            (MATCH, unit_id, "com", team, 2600, 1500, since, 0, until, True)
            for (since, team), until in zip(
                owners.items(), [*list(owners)[1:], destroyed], strict=True
            )
        ]
    if reused_id is not None:
        team, created, destroyed = reused_id
        units.append((MATCH, 60, "tank", team, 500, 500, created, created, destroyed, True))
    if contacts:
        units.append((MATCH, 24, "tank", 1, 2560, 512, 0, 0, NEVER, True))
    if towers:
        units += [
            (MATCH, 30, "tower", 1, 3600, 3600, 0, 0, NEVER, False),
            (MATCH, 31, "silo", 1, 3600, 600, 0, 0, NEVER, False),
        ]
    sight = [
        (MATCH, 22, 0, "los", 790, 820),
        (MATCH, 22, 0, "los", 895, 1250),
        (MATCH, 3, 0, "los", 840, 870),
        (MATCH, 10, 0, "los", 100, 400),
        (MATCH, 11, 0, "los", 100, 400),
        (MATCH, 12, 0, "radar", 100, 400),
    ]
    if decoys:
        sight += [(MATCH, 40, 0, "los", 840, 870), (MATCH, 41, 0, "los", 840, 870)]
    sight += [
        (MATCH, unit_id, 0, *stretch)
        for unit_id, (*_, stretches) in enumerate(commanders, start=60)
        for stretch in stretches
    ]
    if popups:
        sight.append((MATCH, 51, 0, "los", 100, 1000))
    if contacts:
        sight += [
            (MATCH, 24, 0, "los", 100, 200),
            (MATCH, 24, 0, "radar", 100, 800),
            (MATCH, 24, 0, "radar", 1000, 1100),
        ]
    if towers:
        sight += [(MATCH, 30, 0, "los", 100, 1000), (MATCH, 31, 0, "los", 100, 1000)]
    # the viewer sees the start of team 2 from frame 3000, with the tank there
    coverage = [
        coverage_row(
            frame,
            [0] if frame < 2100 else [0, 3] if frame < 3000 else [0, 3, 9, 12, 13],
            radar=[3] if frame >= 3000 else [],
        )
        if not sonar_first
        else coverage_row(
            frame,
            [0] if frame < 3000 else [0, 3, 9, 12, 13],
            radar=[3] if frame >= 2100 else [],
        )
        for frame in range(0, END, 150)
    ]
    queues = [
        (100, 1, 0, "set", None, orders((3000, 500))),
        (1510, 20, 0, "set", None, orders((2500, 2500))),
        (1520, 20, 1, "set", None, orders((3000, 3000))),
        (1600 + factory_lag, 21, 0, "set", None, orders((700, 500))),
    ]
    if handover:
        queues.append((1510, 25, 0, "set", None, orders((2000, 2000))))
    if cycled:
        queues.append((1620, 1, 0, "set", None, orders((500, 3500))))
    unordered = {(1600 + factory_lag, 21)}
    unordered |= {(1620, 1)} if not patrol_ordered else set()
    unordered |= {(1520, 20)} if given_unordered else set()
    commanded = [
        (MATCH, unit_id, frame - command_lag)
        for frame, unit_id, *_ in queues
        if (frame, unit_id) not in unordered
    ]
    files = {
        "units_file": write(
            tmp_path / "units.parquet",
            units,
            {
                "match_id": pl.Int64,
                "unit_id": pl.Int32,
                "unit_def": pl.String,
                "team": pl.Int16,
                "x": pl.Int16,
                "z": pl.Int16,
                "from_frame": pl.Int32,
                "finished_frame": pl.Int32,
                "until_frame": pl.Int32,
                "moves": pl.Boolean,
            },
        ),
        "positions_file": write(
            tmp_path / "positions.parquet",
            [
                (MATCH, 22, 810, 2500, 500, 15),
                (MATCH, 22, 870, 3500, 500, 10),
                (MATCH, 3, 840, 2500, 2500, 100),
                (MATCH, 3, 870, 3500, 2500, 100),
                (MATCH, 1, 30, 500, 500, 100),
                (MATCH, 1, 3000, 1500, 3400, 100),
            ],
            {
                "match_id": pl.Int64,
                "unit_id": pl.Int32,
                "frame": pl.Int32,
                "x": pl.Int16,
                "z": pl.Int16,
                "health_pct": pl.Int16,
            },
        ),
        "places_file": write(
            tmp_path / "places.parquet",
            [],
            {
                "match_id": pl.Int64,
                "unit_id": pl.Int32,
                "frame": pl.Int32,
                "x": pl.Int16,
                "z": pl.Int16,
                "health_pct": pl.Int16,
                "build_pct": pl.Int16,
            },
        ),
        "sight_file": write(
            tmp_path / "sight.parquet",
            sight,
            {
                "match_id": pl.Int64,
                "unit_id": pl.Int32,
                "ally_team": pl.Int16,
                "sense": pl.String,
                "from_frame": pl.Int32,
                "until_frame": pl.Int32,
            },
        ),
        "commanded_file": write(
            tmp_path / "commanded.parquet",
            commanded,
            {"match_id": pl.Int64, "unit_id": pl.Int32, "frame": pl.Int32},
        ),
        "start_spots_file": write(
            tmp_path / "start_spots.parquet",
            [
                (MATCH, side, spot, x, z)
                for spot, (side, x, z) in enumerate(
                    [(0, 600, 600), (0, 600, 1500), (1, 3500, 3500), (1, 1500, 3500)]
                    + ([(1, 2600, 3600)] if spare_spot else [])
                )
            ],
            {
                "match_id": pl.Int64,
                "side": pl.Int16,
                "spot": pl.Int16,
                "x": pl.Float32,
                "z": pl.Float32,
            },
        ),
        "teams_file": write(
            tmp_path / "teams.parquet",
            [(MATCH, 0, 0, SIZE, SIZE), (MATCH, 1, 1, SIZE, SIZE), (MATCH, 2, 1, SIZE, SIZE)],
            {
                "match_id": pl.Int64,
                "team": pl.Int16,
                "ally_team": pl.Int16,
                "map_x": pl.Int32,
                "map_z": pl.Int32,
            },
        ),
        "threats_file": write(
            tmp_path / "threats.parquet",
            [(MATCH, 0, frame, "front", x, z, metal) for frame, x, z, metal in threats],
            {
                "match_id": pl.Int64,
                "player_slot": pl.Int32,
                "frame": pl.Int32,
                "kind": pl.String,
                "x": pl.Int32,
                "z": pl.Int32,
                "enemy_metal": pl.Float32,
            },
        ),
        "hurt_file": write(
            tmp_path / "hurt.parquet",
            [],
            {
                "match_id": pl.Int64,
                "team": pl.Int32,
                "frame": pl.Int32,
                "unit_id": pl.Int32,
                "x": pl.Float32,
                "z": pl.Float32,
                "how": pl.String,
                "class": pl.String,
                "metal": pl.Float32,
                "moves": pl.Boolean,
            },
        ),
        "coverage_file": write(
            tmp_path / "coverage.parquet",
            coverage,
            {
                "match_id": pl.Int64,
                "ally_team": pl.Int16,
                "frame": pl.Int32,
                "cell": pl.Int32,
                "columns": pl.Int16,
                "los": pl.String,
                "radar": pl.String,
            },
        ),
        "features_file": write(
            tmp_path / "features.parquet",
            [(MATCH, 1, "tank_dead", 1500, 1500, 1200, None, 40.0, 0.0, "tank")],
            {
                "match_id": pl.Int64,
                "feature_id": pl.Int32,
                "feature_def": pl.String,
                "x": pl.Int16,
                "z": pl.Int16,
                "created_frame": pl.Int32,
                "destroyed_frame": pl.Int32,
                "metal": pl.Float32,
                "energy": pl.Float32,
                "resurrect_as": pl.String,
            },
        ),
        "reclaim_file": write(
            tmp_path / "reclaim.parquet",
            [],
            {
                "match_id": pl.Int64,
                "feature_id": pl.Int32,
                "team": pl.Int16,
                "from_frame": pl.Int32,
                "frame": pl.Int32,
                "metal": pl.Float32,
                "energy": pl.Float32,
            },
        ),
    }
    state = {
        "visibility": write(
            tmp_path / "visibility.parquet",
            [(22, 0, "los", True, 895, 1200, 500), (3, 0, "los", True, 840, 2200, 2500)],
            {
                "unit_id": pl.Int32,
                "ally_team": pl.Int16,
                "sense": pl.String,
                "entered": pl.Boolean,
                "frame": pl.Int32,
                "x": pl.Int32,
                "z": pl.Int32,
            },
        ),
        "game": write(tmp_path / "game.parquet", [([0],)], {"winners": pl.List(pl.Int16)}),
        "army_queues": write(
            tmp_path / "army_queues.parquet",
            queues,
            {
                "frame": pl.Int32,
                "unit_id": pl.Int32,
                "team": pl.Int16,
                "change": pl.String,
                "dropped": pl.Int16,
                "orders": pl.List(pl.Struct({"command": pl.Int32, "params": pl.List(pl.Int32)})),
            },
        ),
        "resources": write(
            tmp_path / "resources.parquet",
            [(0, 0, 2.0, 20.0), (0, 1, 3.0, 30.0)],
            {
                "frame": pl.Int32,
                "team": pl.Int16,
                "metal_income": pl.Float32,
                "energy_income": pl.Float32,
            },
        ),
    }
    kinds = pl.DataFrame(
        {
            "unit_def": ["tank", "com", "mex", "tower", "silo", "cordecom", "wall", "popup"],
            "class": [
                *("assault", "commander", "structure", "defence", "defence", "builder"),
                *("structure", "defence"),
            ],
            "metal": [100.0, 1000.0, 50.0, 300.0, 8000.0, 750.0, 8.0, 340.0],
            "extractor": [False, False, True, False, False, False, False, False],
            "building": [None, None, "extractors", "towers", "towers", None, None, "towers"],
            "tech": [1, 1, 1, 1, 2, 1, 1, 1],
            "range": [300.0, 300.0, 0.0, 600.0, 72000.0, 300.0, 0.0, 400.0],
            "map_weapon": [False, False, False, False, True, False, False, False],
            "shown_as": [None, None, None, None, None, "com", None, "wall"],
        },
        schema_overrides={"tech": pl.Int8},
    )
    sources = SimpleNamespace(
        folder=tmp_path,
        kinds=kinds,
        variables=lambda: files,
        state_file=lambda replay, table: state[table],
    )
    write(
        tmp_path / "submerged.parquet",
        [(MATCH, 11, 0)] if submerged else [],
        {"match_id": pl.Int64, "unit_id": pl.Int32, "from_frame": pl.Int32},
    )
    monkeypatch.setattr(army_general_data, "team_pings", empty_pings)
    record = {"match_id": MATCH, "replay": "r", "until_frame": END, "map": "Map"}
    return army_general_data.build_game(sources, record, threads=1, steps=steps)


def empty_pings(connection, sources, replay, *, max_frame):
    connection.execute(
        "create temp table pings (team integer, frame integer, x float, z float, help boolean)"
    )


def cells_named(tables, name, frame):
    return (
        tables["knowledge"]
        .filter((pl.col("name") == name) & (pl.col("team") == 0) & (pl.col("frame") == frame))
        .select("cx", "cz", "value")
        .sort("cx", "cz")
        .rows()
    )


def test_a_building_destroyed_unseen_stays_remembered(game):
    assert cells_named(game, "enemy_remembered_buildings_extractors", 2700) == [(2, 2, 50.0)]


def test_a_building_seen_gone_is_forgotten(game):
    before = cells_named(game, "enemy_remembered_buildings_extractors", 1800)
    assert (3, 0, 50.0) in before
    assert (3, 0, 50.0) not in cells_named(game, "enemy_remembered_buildings_extractors", 2700)


@pytest.mark.parametrize("sonar_first", [False, True])
def test_a_building_under_water_is_seen_gone_only_with_sonar(tmp_path, monkeypatch, sonar_first):
    # the extractor's square has sight from 2100 and sonar from 3000, or the other way
    tables = build(tmp_path, monkeypatch, submerged=True, sonar_first=sonar_first)
    assert (3, 0, 50.0) in cells_named(tables, "enemy_remembered_buildings_extractors", 2700)
    assert (3, 0, 50.0) not in cells_named(tables, "enemy_remembered_buildings_extractors", 3600)


def test_a_radar_blip_has_no_type(game):
    assert cells_named(game, "enemy_remembered_blips", 900) == [(0, 3, 1.0)]
    assert cells_named(game, "enemy_remembered_buildings_towers", 900) == []
    assert cells_named(game, "enemy_tower_reach", 900) == []

    assert cells_named(game, "enemy_remembered_blips", 4500) == []


def test_a_unit_found_again_on_radar_after_contact_broke_is_a_blip(tmp_path, monkeypatch):
    tables = build(tmp_path, monkeypatch, contacts=True)
    # last seen at the end of a contact that held a sighting: of its type
    assert (2, 0, 100.0) in cells_named(tables, "enemy_remembered_army", 900)
    assert (2, 0, 1.0) not in cells_named(tables, "enemy_remembered_blips", 900)
    # last seen in a radar contact after the break: the engine gives no type
    army = cells_named(tables, "enemy_remembered_army", 1800)
    assert [cell for cell in army if cell[:2] == (2, 0)] == []
    assert (2, 0, 1.0) in cells_named(tables, "enemy_remembered_blips", 1800)


def test_a_weapon_that_strikes_the_whole_map_is_counted_apart_from_local_towers(
    tmp_path, monkeypatch
):
    game = build(tmp_path, monkeypatch, towers=True)
    everywhere = [(cx, cz) for cx in range(4) for cz in range(4)]
    near_tower = [(2, 3), (3, 2), (3, 3)]

    local = cells_named(game, "enemy_local_tower_reach", 900)
    assert local == [(*cell, 300.0) for cell in near_tower]
    assert cells_named(game, "enemy_map_weapon_reach", 900) == [
        (*cell, 8000.0) for cell in everywhere
    ]
    assert cells_named(game, "enemy_tower_reach", 900) == [
        (*cell, 8300.0 if cell in near_tower else 8000.0) for cell in everywhere
    ]


def test_reentry_resets_the_enemy_position_and_health(game):
    assert cells_named(game, "enemy_army_damage", 900) == []
    assert cells_named(game, "enemy_army_before", 1800) == [(1, 0, 100.0)]


def test_commander_memory_excludes_the_exit_frame(game):
    assert cells_named(game, "enemy_commanders", 900) == [
        (2, 2, pytest.approx(1 / (1 + 30 / 1800)))
    ]


@pytest.mark.parametrize(
    ("owners", "destroyed", "stretches", "remembered"),
    [
        # the engine tells a destruction to a team with the unit in sight or on radar, whose
        # stretch then lasts until the frame after it
        pytest.param({0: 1}, 850, [("los", 100, 851)], False, id="destroyed in sight"),
        pytest.param(
            {0: 1},
            850,
            [("los", 100, 700), ("los", 850, 851)],
            False,
            id="in sight again as it died",
        ),
        pytest.param({0: 1}, 850, [("los", 100, 850)], True, id="left sight before it died"),
        pytest.param(
            {0: 1},
            850,
            [("los", 100, 850), ("radar", 100, 850)],
            True,
            id="left sight and radar before it died",
        ),
        pytest.param(
            {0: 1},
            850,
            [("los", 100, 850), ("radar", 100, 851)],
            False,
            id="left for radar as it died",
        ),
        pytest.param(
            {0: 1},
            850,
            [("los", 100, 849), ("radar", 100, 851)],
            False,
            id="on radar for a frame",
        ),
        pytest.param(
            {0: 1},
            850,
            [("los", 100, 848), ("radar", 100, 851)],
            True,
            id="long on radar only",
        ),
        pytest.param({0: 1}, NEVER, [("los", 100, NEVER)], True, id="alive in sight"),
        pytest.param({0: 1}, 1000, [("los", 100, 1001)], True, id="destroyed later"),
        pytest.param({0: 1, 850: 0}, NEVER, [("los", 100, 850)], False, id="given to the viewer"),
        pytest.param(
            {0: 1, 850: 0}, NEVER, [("los", 100, 400)], False, id="given to the viewer unseen"
        ),
        pytest.param(
            {0: 1, 850: 0, 870: 1},
            NEVER,
            [("los", 100, 400)],
            False,
            id="given to the viewer and back",
        ),
        # nobody tells the team that a commander changed hands among the enemy
        pytest.param(
            {0: 1, 850: 2},
            NEVER,
            [("los", 100, 849), ("radar", 100, NEVER)],
            True,
            id="given among the enemy on radar",
        ),
        pytest.param(
            {0: 1, 850: 2},
            880,
            [("los", 100, 849), ("radar", 100, 881)],
            True,
            id="given among the enemy, destroyed long on radar only",
        ),
        pytest.param(
            {0: 1, 850: 2},
            880,
            [("los", 100, 849), ("los", 870, 881)],
            False,
            id="given among the enemy, destroyed in sight",
        ),
        pytest.param(
            {0: 1, 850: 2, 880: 0},
            NEVER,
            [("los", 100, 849)],
            False,
            id="given among the enemy, then to the viewer",
        ),
    ],
)
def test_a_commander_is_forgotten_when_the_team_is_told_its_end(
    tmp_path, monkeypatch, owners, destroyed, stretches, remembered
):
    tables = build(tmp_path, monkeypatch, commanders=[(owners, destroyed, stretches)])
    cells = {(cx, cz) for cx, cz, _ in cells_named(tables, "enemy_commanders", 900)}
    assert cells == ({(2, 1), (2, 2)} if remembered else {(2, 2)})


@pytest.mark.parametrize(
    ("stretches", "unseen_frames"),
    [
        pytest.param([("los", 100, NEVER)], 0, id="in sight all along"),
        pytest.param([("los", 100, 849), ("radar", 100, NEVER)], 51, id="on radar since"),
        pytest.param(
            [("los", 100, 849), ("radar", 100, NEVER), ("los", 880, NEVER)], 0, id="in sight again"
        ),
        pytest.param(
            [("los", 100, 849), ("radar", 100, NEVER), ("los", 880, 890)],
            10,
            id="in sight again and gone",
        ),
    ],
)
def test_a_commander_given_among_the_enemy_is_counted_once(
    tmp_path, monkeypatch, stretches, unseen_frames
):
    tables = build(tmp_path, monkeypatch, commanders=[({0: 1, 850: 2}, NEVER, stretches)])
    assert cells_named(tables, "enemy_commanders", 900) == [
        (2, 1, pytest.approx(1 / (1 + unseen_frames / 1800))),
        (2, 2, pytest.approx(1 / (1 + 30 / 1800))),
    ]


@pytest.mark.parametrize(
    ("reused_id", "tank_stretches", "remembered"),
    [
        pytest.param((0, 870, NEVER), [], False, id="the team's tank"),
        pytest.param((0, 870, 890), [], False, id="the team's tank, lost since"),
        pytest.param((0, 910, NEVER), [], True, id="the team's tank, built later"),
        pytest.param((1, 870, NEVER), [], True, id="an enemy tank"),
        pytest.param((1, 870, 890), [("los", 870, 891)], True, id="an enemy tank seen dying"),
    ],
)
def test_a_commander_that_died_unseen_is_forgotten_once_its_id_is_a_friendly_unit(
    tmp_path, monkeypatch, reused_id, tank_stretches, remembered
):
    commander = ({0: 1}, 860, [("los", 100, 850), *tank_stretches])
    tables = build(tmp_path, monkeypatch, commanders=[commander], reused_id=reused_id)
    cells = {(cx, cz) for cx, cz, _ in cells_named(tables, "enemy_commanders", 900)}
    assert cells == ({(2, 1), (2, 2)} if remembered else {(2, 2)})


def test_an_enemy_decoy_commander_is_remembered_as_a_commander(tmp_path, monkeypatch):
    tables = build(tmp_path, monkeypatch, decoys=True)
    weight = pytest.approx(1 / (1 + 30 / 1800))
    # the enemy's commander (2, 2) and decoy (2, 1); the viewer's own decoy is no commander
    assert cells_named(tables, "enemy_commanders", 900) == [(2, 1, weight), (2, 2, weight)]


@pytest.mark.parametrize("frame", [900, 1800], ids=["in sight", "remembered"])
def test_an_enemy_pop_up_tower_is_a_piece_of_wall(tmp_path, monkeypatch, frame):
    tables = build(tmp_path, monkeypatch, popups=True)
    for name in (
        "enemy_seen_buildings_towers",
        "enemy_remembered_buildings_towers",
        "enemy_tower_reach",
        "enemy_local_tower_reach",
    ):
        assert cells_named(tables, name, frame) == [], name
    # the player knows its own for what it is
    assert cells_named(tables, "own_buildings_towers", frame) == [(1, 1, 340.0)]


def test_an_enemy_pop_up_tower_in_sight_is_worth_a_piece_of_wall(tmp_path, monkeypatch):
    tables = build(tmp_path, monkeypatch, popups=True)
    structures = tables["cells"].filter(
        (pl.col("name") == "enemy_structures") & (pl.col("team") == 0) & (pl.col("frame") == 900)
    )
    assert structures.select("cx", "cz", "value").rows() == [(2, 1, 8.0)]


def test_sight_is_the_coverage_of_the_last_sample(game):
    assert cells_named(game, "in_sight", 1800) == [(0, 0, 1.0)]
    assert (3, 0, 1.0) in cells_named(game, "in_sight", 2700)
    # never seen: as unknown as it gets
    assert (1, 1, 1.0) in cells_named(game, "unseen_age", 2700)
    assert all(cell[:2] != (0, 0) for cell in cells_named(game, "unseen_age", 2700))


def test_heading_is_the_end_of_the_queue(game):
    assert cells_named(game, "own_heading", 900) == [(2, 0, 100.0)]


def test_wrecks_lie_where_they_fell(game):
    assert cells_named(game, "wreck_metal", 900) == []
    assert cells_named(game, "wreck_metal", 1800) == [(1, 1, 40.0)]


def test_income_is_the_players_and_its_teams(game):
    found = dict(
        game["globals"]
        .filter((pl.col("team") == 0) & (pl.col("frame") == 900))
        .select("name", "value")
        .rows()
    )
    assert found["own_metal_income"] == pytest.approx(2.0)
    assert found["team_metal_income"] == pytest.approx(2.0)


def test_transfers_do_not_count_as_births_or_early_ownership(game):
    assert cells_named(game, "own_buildings_extractors", 900) == []
    assert cells_named(game, "own_buildings_extractors", 1800) == [(1, 0, 50.0)]
    births = game["births"].filter(pl.col("frame") == 900, pl.col("unit_id") == 20)
    assert births.select("team", "x").rows() == [(0, 2500.0)]
    before = game["moments"].filter(pl.col("team") == 1, pl.col("frame") == 900)
    assert before["units"].to_list() == [1]


def test_a_new_unit_is_sent_only_beyond_the_factory_exit(game):
    births = game["births"].filter(pl.col("frame") == 900).sort("unit_id")
    assert births["unit_id"].to_list() == [20, 21]
    assert births["sent"].to_list() == [True, False]
    assert births.row(0, named=True)["x"] == 2500


def test_an_enemy_start_is_uncleared_until_the_team_has_seen_it_empty(game):
    assert cells_named(game, "enemy_starts_uncleared", 2700) == [(1, 3, 1.0), (3, 3, 1.0)]
    assert cells_named(game, "enemy_starts_uncleared", 3600) == [(3, 3, 1.0)]


def test_every_start_spot_on_the_enemys_side_is_a_start(tmp_path, monkeypatch):
    # nobody started at (2600, 3600), which the team has never seen
    tables = build(tmp_path, monkeypatch, spare_spot=True)
    assert cells_named(tables, "enemy_starts_uncleared", 3600) == [(2, 3, 1.0), (3, 3, 1.0)]
    assert tables["enemy_starts"].filter(pl.col("ally_team") == 0)["spot"].to_list() == [2, 3, 4]


def test_the_player_decides_at_every_step(stepped_game):
    frames = stepped_game["moments"].filter(pl.col("team") == 0)["frame"].to_list()
    assert frames[:3] == [150, 300, 450]
    assert not stepped_game["moments"]["tick"].any()


def answer(tables, frame, team=0):
    return (
        tables["answers"]
        .filter((pl.col("team") == team) & (pl.col("frame") == frame))
        .row(0, named=True)
    )


def test_a_step_counts_the_metal_sent_anew_in_it(stepped_game):
    # tank 1 was sent at frame 100 and tank 21 at 1610; tank 20, sent at 1510, went to
    # team 1 at 1520, so team 0's step at 1650 has two tanks and one sent anew
    assert answer(stepped_game, 150)["sent_share"] == 1.0
    assert answer(stepped_game, 300)["sent_share"] == 0.0
    assert answer(stepped_game, 1650)["sent_share"] == pytest.approx(1 / 2)


def test_a_unit_sent_by_its_previous_owner_is_not_sent_by_the_new_one(tmp_path, monkeypatch):
    # team 1 holds tanks 20 (it sent at 1520), 22 and 25 (team 0 sent it at 1510)
    tables = build(tmp_path, monkeypatch, steps=True, handover=True)
    assert answer(tables, 1650, team=1)["sent_share"] == pytest.approx(1 / 3)


def test_a_unit_given_soon_after_it_was_finished_has_no_factorys_order(tmp_path, monkeypatch):
    # tank 20 is team 1's from 1520, 20 frames after it was finished: its order then is
    # no factory's, and without a command behind it team 1 sent none of its three tanks
    tables = build(tmp_path, monkeypatch, steps=True, handover=True, given_unordered=True)
    assert answer(tables, 1650, team=1)["sent_share"] == 0


def test_a_queue_moving_on_without_the_players_order_sends_nothing(tmp_path, monkeypatch):
    # tank 1's patrol moves on at 1620: still team 0's two tanks, one sent anew (tank 21,
    # by its factory), as without the patrol
    tables = build(tmp_path, monkeypatch, steps=True, cycled=True)
    assert answer(tables, 1650)["sent_share"] == pytest.approx(1 / 2)


@pytest.mark.parametrize(("command_lag", "sent_share"), [(3, 1.0), (4, 0.5), (-1, 0.5)])
def test_a_send_is_the_players_when_their_command_reached_the_unit_just_before(
    tmp_path, monkeypatch, command_lag, sent_share
):
    # tank 1's patrol moves on at 1620 with a command of the player behind it
    tables = build(
        tmp_path,
        monkeypatch,
        steps=True,
        cycled=True,
        patrol_ordered=True,
        command_lag=command_lag,
    )
    assert answer(tables, 1650)["sent_share"] == pytest.approx(sent_share)


@pytest.mark.parametrize(("factory_lag", "sent"), [(90, True), (91, False)])
def test_a_factorys_order_counts_for_three_seconds_after_the_unit_is_finished(
    tmp_path, monkeypatch, factory_lag, sent
):
    tables = build(tmp_path, monkeypatch, steps=True, factory_lag=factory_lag)
    assert (answer(tables, 1800)["sent_share"] > 0) is sent


def test_a_new_units_first_order_is_its_factorys(stepped_game):
    # tank 21, finished at 1600, has no command of the player behind its order at 1610
    assert answer(stepped_game, 1650)["sent_share"] > 0


def test_a_unit_near_the_end_of_its_queue_is_held_where_it_stands(stepped_game):
    destinations = (
        stepped_game["destinations"]
        .filter((pl.col("team") == 0) & (pl.col("frame") == 1650))
        .select("class", "cx", "cz", "metal")
        .rows()
    )
    # tank 21 was sent 200 map units on: it is held at (500, 500)
    assert destinations == [
        ("assault", 0, 0, 100.0),
        ("assault", 2, 0, 100.0),
    ]


def test_the_main_target_is_the_centre_of_the_heaviest_block_of_destinations(stepped_game):
    found = answer(stepped_game, 1650)
    # the two destinations, (500, 500) and (3000, 500), share the block around cell (1, 0)
    assert (found["plan_x"], found["plan_z"]) == pytest.approx((1750, 500))
    assert (found["plan_cx"], found["plan_cz"], found["plan_share"]) == (1, 0, 1.0)
    assert found["second_share"] == 0


def kinds_at(tables, frame):
    moment = tables["moments"].filter((pl.col("team") == 0) & (pl.col("frame") == frame))
    return moment["kinds"].to_list()[0]


def test_a_step_sizes_a_threat_by_the_enemy_army_in_sight_at_the_step(tmp_path, monkeypatch):
    # tank 22 (100 metal) is out of sight at 880, when the first threat opens, and in
    # sight from 895 at (1200, 500): within reach of the first threat at the step of 900,
    # out of reach of the second at the step of 1200 whatever its first event saw
    monkeypatch.setitem(general_data.SETTINGS, "big_metal", 100)
    tables = build(
        tmp_path,
        monkeypatch,
        steps=True,
        threats=[(880, 1500, 600, 0.0), (1180, 3400, 3400, 5000.0)],
    )
    assert "big" in kinds_at(tables, 900)
    assert kinds_at(tables, 1200) == ["threat"]


def test_a_tick_sizes_a_threat_by_the_enemy_army_at_its_first_event(tmp_path, monkeypatch):
    monkeypatch.setitem(general_data.SETTINGS, "big_metal", 100)
    tables = build(
        tmp_path, monkeypatch, threats=[(1200, 1500, 600, 0.0), (2000, 3400, 3400, 5000.0)]
    )
    assert kinds_at(tables, 1200) == ["threat"]
    assert kinds_at(tables, 2000) == ["big", "threat"]


def test_general_spills_on_the_disk_holding_the_game(tmp_path, monkeypatch):
    numbering = army_general_data.set_numbering
    spill = []

    def record_spill(connection, *args):
        spill.extend(connection.execute("select current_setting('temp_directory')").fetchall())
        numbering(connection, *args)

    monkeypatch.setattr(army_general_data, "set_numbering", record_spill)
    build(tmp_path, monkeypatch)
    assert spill == [(str(tmp_path / "spill"),)]


def test_moments_know_whether_the_side_won(game):
    assert game["moments"].select("team", "won").unique().sort("team").rows() == [
        (0, True),
        (1, False),
    ]
    assert (game["moments"]["game_end_frame"] == END).all()


def test_every_input_channel_has_a_name_of_its_own():
    # a new channel named like an old one would add its values to the old one's cells
    assert len(set(general.CHANNELS)) == len(general.CHANNELS)
    knowledge_names = {f"own_buildings_{kind}" for kind in general_data.BUILDING_KINDS}
    assert knowledge_names.isdisjoint(general.BASE_CHANNELS)


@pytest.mark.parametrize("from_file", [True, False])
def test_queue_ends_follow_set_head_and_drop(tmp_path, from_file):
    queues = pl.DataFrame(
        [
            (10, 1, "set", None, orders((100, 100), (200, 200))),
            (20, 1, "head", None, orders((150, 150))),
            (30, 1, "drop", 1, []),
            (40, 1, "drop", 1, orders((400, 400), command=20)),
            (50, 1, "drop", 1, []),
            (60, 1, "set", None, orders((10, 20))),
            (60, 1, "head", None, orders((30, 40), command=15)),
            (60, 1, "drop", 0, orders((50, 60), command=21)),
            (70, 1, "head", None, [{"command": 20, "params": [12]}]),
            (80, 1, "set", None, []),
            (10, 2, "set", None, orders((70, 80), command=16)),
        ],
        schema={
            "frame": pl.Int32,
            "unit_id": pl.Int32,
            "change": pl.String,
            "dropped": pl.Int16,
            "orders": pl.List(pl.Struct({"command": pl.Int32, "params": pl.List(pl.Int32)})),
        },
        orient="row",
    )
    source = queues
    if from_file:
        source = tmp_path / "queues.parquet"
        queues.write_parquet(source)
    with views_sql.temporary_database() as connection:
        general_data.load_queue_ends(connection, source)
        ends = connection.table("queue_ends").fetchall()
    # an ATTACK on the ground is a place in the queue but does not send the unit
    assert ends == [
        (1, 10, 200, 200, 200, 200),
        (1, 20, 200, 200, 200, 200),
        (1, 30, 200, 200, 200, 200),
        (1, 40, 400, 400, None, None),
        (1, 50, None, None, None, None),
        (1, 60, 50, 60, 30, 40),
        (1, 70, 50, 60, None, None),
        (1, 80, None, None, None, None),
        (2, 10, 70, 80, 70, 80),
    ]


@pytest.mark.parametrize("steps", [False, True])
@pytest.mark.parametrize(
    "query", ["sight_entries", "knowledge_inputs", "coverage_sonar", "queue_ends"]
)
def test_input_queries_invalidate_general_examples(tmp_path, monkeypatch, steps, query):
    sql = shutil.copytree(general_data.SQL, tmp_path / "sql")
    monkeypatch.setattr(army_general_data, "SQL", sql)
    previous = army_general_data.extraction_sha256(steps=steps)
    path = sql / f"{query}.sql"
    path.write_text(path.read_text() + "-- changed\n")
    assert army_general_data.extraction_sha256(steps=steps) != previous


def test_buildings_are_told_apart_by_what_builds_them():
    def unit(**fields):
        return UnitDef("unit", fields)

    assert general_data.building_kind(unit(extractsmetal=0.001)) == "extractors"
    assert general_data.building_kind(unit(energymake=1000)) == "energy"
    assert general_data.building_kind(unit(buildoptions=["armpw"], workertime=100)) == (
        "production"
    )
    assert general_data.building_kind(unit(weapondefs={"gun": {}})) == "towers"
    interceptor = {"interceptor": 1, "range": 72000}
    assert general_data.building_kind(unit(weapondefs={"shield": interceptor})) is None
    assert (
        general_data.building_kind(unit(weapondefs={"shield": interceptor, "gun": {}})) == "towers"
    )
    anti_air = unit(weapondefs={"gun": {}}, customparams={"unitgroup": "aa"})
    assert general_data.building_kind(anti_air) == "antiair"
    assert general_data.building_kind(unit(speed=50, weapondefs={"gun": {}})) is None


def test_terrain_tells_water_and_steep_ground_apart():
    heights = np.zeros((129, 257), np.float32)
    heights[:, :128] = -100
    # the right half rises 20 units every 8: about 68 degrees
    heights[:, 128:] = np.arange(129)[None, :] * 20
    found = terrain.heights_terrain(heights, 1024)
    assert found.shape == (1, 2, 3)
    assert found[0, 0, 1] == pytest.approx(1.0)
    assert found[0, 0, 2] == pytest.approx(0.0)
    assert found[0, 1, 1] == pytest.approx(0.0)
    assert found[0, 1, 2] == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize("old_window", [False, None])
def test_whole_games_cannot_reuse_a_short_or_unmarked_extraction(tmp_path, monkeypatch, old_window):
    import json

    sources = SimpleNamespace(kinds=None, chosen=lambda matches, count: [{"match_id": MATCH}])
    monkeypatch.setattr(army_general_data, "Sources", lambda *args, **kwargs: sources)
    monkeypatch.setattr(army_general_data, "unit_classes_sha256", lambda kinds: "same")
    game = tmp_path / "validation" / str(MATCH)
    game.mkdir(parents=True)
    (game / "done.json").write_text(
        json.dumps({"whole_games": old_window, "unit_classes_sha256": "same"})
    )
    with pytest.raises(ValueError, match="extraction window changed or unknown"):
        army_general_data.main([str(tmp_path), "--whole-games"])


def test_cached_kinds_require_the_same_ranges_and_game_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(general_data, "game_unit_defs", lambda content, version: {})
    classes = pl.DataFrame(
        {
            "unit_def": ["armamd"],
            "class": ["structure"],
            "detail": [None],
            "metal": [1500],
            "extractor": [False],
            "range": [0.0],
        }
    )
    path = tmp_path / "unit_kinds.parquet"
    general_data.cached_general_kinds(path, classes, content=tmp_path, games=["game"])
    with pytest.raises(ValueError, match="unit kinds changed"):
        general_data.cached_general_kinds(path, classes, content=tmp_path, games=["new"])
    with pytest.raises(ValueError, match="unit kinds changed"):
        general_data.cached_general_kinds(
            path, classes.with_columns(range=72000.0), content=tmp_path, games=["game"]
        )
