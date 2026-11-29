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
    team 1) with a raider seen from frame 10 to 100 and a structure seen once."""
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

    gone = game.at(100 + 121 * SECOND, 0)
    assert gone.remembered["unit_id"].tolist() == [8]  # the raider is forgotten

    batch = pad([during, later], centres=[(0.0, 0.0), None])
    assert batch["army_mask"].shape == (2, 2)
    assert batch["enemies_mask"].tolist() == [[True], [False]]
