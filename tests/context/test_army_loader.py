"""Tests for the army table's loader (`reason8.context.army_loader`) on a tiny game."""

import numpy as np
import polars as pl

from reason8.context.army import SECOND
from reason8.context.army_loader import CLASS_INDEX, ORDER_COMMANDS, ArmyGame, pad
from reason8.context.entities import TIMELINES, GameEntities
from reason8.headless.tables import WORK_TASKS

SPOTS = pl.DataFrame(
    schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
)


def timelines() -> dict[str, pl.DataFrame]:
    """A tiny game: team 0 (ally team 0) with two army units and a structure, team 1 (ally
    team 1) with a raider seen from frame 10 to 100 and a structure seen once, on radar."""
    units = [
        {"unit_id": 1, "unit_def": "armpw", "team": 0, "x": 100, "z": 100, "moves": True},
        {"unit_id": 2, "unit_def": "armpw", "team": 0, "x": 120, "z": 100, "moves": True},
        {"unit_id": 3, "unit_def": "armsolar", "team": 0, "x": 50, "z": 50, "moves": False},
        {"unit_id": 7, "unit_def": "corak", "team": 1, "x": 900, "z": 900, "moves": True},
        {"unit_id": 8, "unit_def": "corsolar", "team": 1, "x": 990, "z": 990, "moves": False},
    ]
    units = [
        {"match_id": 1, "from_frame": 0, "finished_frame": 0, "until_frame": None, **row}
        for row in units
    ]
    places = [
        {"match_id": 1, "unit_id": 7, "frame": frame, "x": x, "z": 900, "health_pct": 100}
        | {"build_pct": 100}
        for frame, x in ((0, 900), (90, 700), (150, 500))
    ]
    sight = [
        {"match_id": 1, "unit_id": 7, "ally_team": 0, "sense": "los"}
        | {"from_frame": 10, "until_frame": 100},
        {"match_id": 1, "unit_id": 8, "ally_team": 0, "sense": "radar"}
        | {"from_frame": 10, "until_frame": 20},
    ]
    # the loader reads no work lines, but a game always has some
    work = [{"match_id": 1, "unit_id": 3, "frame": 0, "task": WORK_TASKS[0]}]
    tables = {"units": units, "places": places, "sight": sight, "work": work}
    return {
        name: pl.DataFrame(tables.get(name, []), schema=schema)
        for name, schema in TIMELINES.items()
    }


def test_loader_army_orders_hurt_and_memory():
    vocabulary = ["armpw", "armsolar", "corak", "corsolar", "<radar>"]
    type_class = np.array(
        [CLASS_INDEX[name] for name in ("assault", "structure", "raider", "structure", "other")],
        np.int16,
    )
    entities = GameEntities(timelines(), {0: 0, 1: 1}, SPOTS, vocabulary, [])
    steps = pl.DataFrame(
        {
            "unit_ids": [[1, 2], [2]],
            "frame": [40, 80],
            "command": ["MOVE", "FIGHT"],
            "point_x": [500.0, 600.0],
            "point_z": [500.0, 600.0],
            "group_id": [0, 1],
        },
        schema_overrides={"unit_ids": pl.List(pl.Int32)},
    )
    hurt = pl.DataFrame(
        {
            "team": [0, 0, 1],
            "frame": [50, 150, 60],
            "unit_id": [3, 1, 7],
            "class": ["structure", "assault", "raider"],
            "x": [50.0, 100.0, 900.0],
            "z": [50.0, 100.0, 900.0],
            "how": ["hit", "damaged", "hit"],
            "moves": [False, True, True],
        }
    )
    game = ArmyGame(entities, steps, hurt, type_class)

    during = game.at(60, 0)
    assert sorted(during.army["unit_id"].tolist()) == [1, 2]
    orders = dict(zip(during.army["unit_id"].tolist(), during.army["order"].tolist(), strict=True))
    assert orders == {1: ORDER_COMMANDS.index("MOVE"), 2: ORDER_COMMANDS.index("MOVE")}
    assert during.enemies["unit_id"].tolist() == [7]
    assert during.enemies["class"].tolist() == [CLASS_INDEX["raider"]]
    assert during.hurt["unit_id"].tolist() == [3]

    later = game.at(120, 0)
    orders = dict(zip(later.army["unit_id"].tolist(), later.army["order"].tolist(), strict=True))
    assert orders[2] == ORDER_COMMANDS.index("FIGHT")
    assert later.enemies["unit_id"].size == 0
    remembered = dict(zip(later.remembered["unit_id"].tolist(), range(9), strict=False))
    assert set(remembered) == {7, 8}
    raider = remembered[7]
    assert later.remembered["x"][raider] == 700  # where it was when last seen
    assert later.remembered["age"][raider] == 20
    structure = remembered[8]
    assert later.remembered["class"][structure] == -1  # seen on radar only

    # the structure seen on radar only is a blip, forgotten as a raider is
    assert 8 in game.at(20 + 120 * SECOND, 0).remembered["unit_id"].tolist()
    assert 8 not in game.at(21 + 120 * SECOND, 0).remembered["unit_id"].tolist()
    gone = game.at(100 + 121 * SECOND, 0)
    assert gone.remembered["unit_id"].size == 0  # the raider too

    batch = pad([during, later], centres=[(0.0, 0.0), None])
    assert batch["army_mask"].shape == (2, 2)
    assert batch["enemies_mask"].tolist() == [[True], [False]]


def test_radar_blips_show_only_what_radar_tells():
    from reason8.context.army_loader import RADAR_ERROR, radar_error

    vocabulary = ["armpw", "armsolar", "corak", "corsolar", "<radar>"]
    type_class = np.zeros(len(vocabulary), np.int16)
    entities = GameEntities(timelines(), {0: 0, 1: 1}, SPOTS, vocabulary, [])
    steps = pl.DataFrame(
        schema={
            "unit_ids": pl.List(pl.Int32),
            "frame": pl.Int64,
            "command": pl.String,
            "point_x": pl.Float64,
            "point_z": pl.Float64,
            "group_id": pl.Int64,
        }
    )
    hurt = pl.DataFrame(
        schema={
            "team": pl.Int32,
            "frame": pl.Int64,
            "unit_id": pl.Int32,
            "class": pl.String,
            "x": pl.Float64,
            "z": pl.Float64,
            "how": pl.String,
            "moves": pl.Boolean,
        }
    )
    game = ArmyGame(entities, steps, hurt, type_class)
    view = game.at(15, 0)
    by_id = {unit: index for index, unit in enumerate(view.enemies["unit_id"].tolist())}
    blip, raider = by_id[8], by_id[7]
    # the structure on radar only: no type, health or mobility, off its place by radar's error
    assert not view.enemies["in_sight"][blip]
    assert view.enemies["class"][blip] == -1 and np.isnan(view.enemies["health"][blip])
    assert view.enemies["moves"][blip]
    error_x, error_z = radar_error(np.array([8], np.int32), 15)
    assert view.enemies["x"][blip] == np.float32(990 + error_x[0])
    assert 0 < np.hypot(view.enemies["x"][blip] - 990, view.enemies["z"][blip] - 990) <= RADAR_ERROR
    # the raider in sight: as it is
    assert view.enemies["health"][raider] == 1.0 and view.enemies["x"][raider] == 900
    # remembered after radar only: radar's place, not known to stand still
    later = game.at(30, 0)
    index = later.remembered["unit_id"].tolist().index(8)
    assert later.remembered["moves"][index]
    assert later.remembered["x"][index] != 990


def test_a_structure_destroyed_out_of_sight_is_forgotten_once_its_place_is_seen():
    vocabulary = ["armpw", "armsolar", "corak", "corsolar", "<radar>"]
    found = timelines()
    # the solar at (990, 990), here in sight, dies at 200; ally team 0 sees its square at
    # 300 (one seen on radar only is a blip and forgotten as a unit that moves)
    found["sight"] = found["sight"].with_columns(
        pl.when(pl.col("unit_id") == 8).then(pl.lit("los")).otherwise("sense").alias("sense")
    )
    found["units"] = found["units"].with_columns(
        pl.when(pl.col("unit_id") == 8)
        .then(200)
        .otherwise(pl.col("until_frame"))
        .alias("until_frame")
    )
    columns, cell = 4, 256
    square = (990 // cell) * columns + 990 // cell
    bits = "".join("1" if index == square else "0" for index in range(columns * columns))
    found["coverage"] = pl.DataFrame(
        {"match_id": [1], "ally_team": [0], "frame": [300], "cell": [cell]}
        | {"columns": [columns], "los": [f"{int(bits, 2):04x}"], "radar": ["0000"]},
        schema=TIMELINES["coverage"],
    )
    entities = GameEntities(found, {0: 0, 1: 1}, SPOTS, vocabulary, [])
    steps = pl.DataFrame(
        schema={
            "unit_ids": pl.List(pl.Int32),
            "frame": pl.Int64,
            "command": pl.String,
            "point_x": pl.Float64,
            "point_z": pl.Float64,
            "group_id": pl.Int64,
        }
    )
    hurt = pl.DataFrame(
        schema={
            "team": pl.Int32,
            "frame": pl.Int64,
            "unit_id": pl.Int32,
            "class": pl.String,
            "x": pl.Float64,
            "z": pl.Float64,
            "how": pl.String,
            "moves": pl.Boolean,
        }
    )
    game = ArmyGame(entities, steps, hurt, np.zeros(len(vocabulary), np.int16))
    assert 8 in game.at(250, 0).remembered["unit_id"].tolist()  # dead, not seen since
    assert 8 not in game.at(310, 0).remembered["unit_id"].tolist()
