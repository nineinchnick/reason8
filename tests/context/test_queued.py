"""Tests for what a team has queued (`reason8.context.queued`), on made-up games."""

import polars as pl

from reason8.context import builders, queued
from reason8.game.unitdefs import UnitDef
from reason8.headless import tables

REPLAY = "2026-11-01_10-00-00-000_Test Valley 1.0_2026.09.03"
GAME = "Test 1"
LAB, CK, COM = 100, 200, 300  # unit ids
FACTORY_ROLES = ["pw", "ck", queued.OTHER]
CONSTRUCTION_ROLES = ["mex", "lab", queued.OTHER]


def unit(name, **fields):
    return UnitDef(name, fields)


UNIT_DEFS = {
    "armcom": unit(
        "armcom",
        workertime=300,
        speed=37.5,
        buildoptions=["armmex", "armlab"],
        customparams={"iscommander": True},
    ),
    "armlab": unit("armlab", workertime=150, buildoptions=["armpw", "armck"]),
    "armck": unit("armck", workertime=80, speed=36, buildoptions=["armmex", "armsolar"]),
    "armpw": unit("armpw", speed=80),
    "armmex": unit("armmex"),
    "armsolar": unit("armsolar"),
}
UNIT_DEF_IDS = {"armcom": 1, "armlab": 2, "armck": 3, "armpw": 4, "armmex": 5, "armsolar": 6}


def types() -> pl.DataFrame:
    return pl.DataFrame(
        builders.builder_type_rows(GAME, UNIT_DEFS), schema=builders.BUILDER_TYPE_SCHEMA
    )


def states() -> pl.DataFrame:
    """The ``game`` row: teams 0 and 1 allied, 2 the enemy."""
    return pl.DataFrame(
        {
            "replay": [REPLAY],
            "game": [GAME],
            "teams": [
                [
                    {"team": 0, "ally_team": 0, "ai": False, "side": "arm", "gaia": False},
                    {"team": 1, "ally_team": 0, "ai": False, "side": "arm", "gaia": False},
                    {"team": 2, "ally_team": 1, "ai": False, "side": "arm", "gaia": False},
                ]
            ],
            "unit_defs": [
                [
                    {"unit_def_id": unit_def_id, "name": name}
                    for name, unit_def_id in UNIT_DEF_IDS.items()
                ]
            ],
        }
    )


def event(frame, kind, unit_id, unit_def, team, builder=None):
    return {
        "replay": REPLAY,
        "frame": frame,
        "kind": kind,
        "unit_id": unit_id,
        "unit_def": unit_def,
        "team": team,
        "builder": builder,
    }


def events(*rows) -> pl.DataFrame:
    return pl.DataFrame(
        list(rows),
        schema={
            "replay": pl.String,
            "frame": pl.Int32,
            "kind": pl.String,
            "unit_id": pl.Int32,
            "unit_def": pl.String,
            "team": pl.Int16,
            "builder": pl.Int32,
        },
    )


def orders(*rows) -> pl.DataFrame:
    """Factory orders of the decision table: (frame, factory, unit, count)."""
    return pl.DataFrame(
        [
            {
                "replay": REPLAY,
                "frame": frame,
                "kind": queued.FACTORY_ORDER,
                "builder_id": factory,
                "unit": name,
                "count": count,
            }
            for frame, factory, name, count in rows
        ],
        schema={
            "replay": pl.String,
            "frame": pl.Int32,
            "kind": pl.String,
            "builder_id": pl.Int32,
            "unit": pl.String,
            "count": pl.Int32,
        },
    )


def commands(*rows) -> pl.DataFrame:
    """``REPEAT`` commands: (frame, unit, on)."""
    return pl.DataFrame(
        [
            {
                "replay": REPLAY,
                "frame": frame,
                "command": queued.REPEAT_COMMAND,
                "targets": [target],
                "params": [1.0 if on else 0.0],
            }
            for frame, target, on in rows
        ],
        schema={
            "replay": pl.String,
            "frame": pl.Int32,
            "command": pl.String,
            "targets": pl.List(pl.Int32),
            "params": pl.List(pl.Float32),
        },
    )


def no_queues() -> pl.DataFrame:
    return pl.DataFrame(schema=tables.TABLE_SCHEMAS["queues"])


def sums(order_rows, command_rows, event_rows, queue_rows=None) -> pl.DataFrame:
    return queued.queued_sums(
        order_rows,
        command_rows,
        event_rows,
        no_queues() if queue_rows is None else queue_rows,
        states(),
        types(),
        FACTORY_ROLES,
        CONSTRUCTION_ROLES,
    )


def at(found: pl.DataFrame, team: int, frame: int) -> dict[str, float]:
    """The team's columns as of `frame` (0 before any change)."""
    rows = found.filter(pl.col("team") == team, pl.col("frame") <= frame).sort("frame")
    if rows.is_empty():
        return {}
    return {name: value for name, value in rows.row(-1, named=True).items() if value} | {
        "frame": None
    }


def values(found, team, frame) -> dict[str, float]:
    return {
        name: value
        for name, value in at(found, team, frame).items()
        if name not in ("replay", "team", "frame")
    }


def lab_events(*more):
    return events(
        event(10, "created", LAB, "armlab", 0), event(40, "finished", LAB, "armlab", 0), *more
    )


def test_the_types_of_the_columns():
    roles = ["pw", "ck", "mex", "lab", "solar", "com", "other"]
    assert queued.factory_roles(types(), roles) == ["pw", "ck", "other"]
    assert queued.construction_roles(types(), roles) == ["mex", "lab", "solar", "other"]
    assert queued.columns(["pw", "other"], ["mex", "other"]) == [
        "factory_queued_pw",
        "factory_queued_other",
        *queued.TOTALS,
        "construction_queued_mex",
        "construction_queued_other",
    ]


def test_a_unit_leaves_the_queue_when_finished():
    found = sums(
        orders((50, LAB, "armpw", 5), (50, LAB, "armck", 1)),
        commands(),
        lab_events(
            event(60, "created", 1, "armpw", 0, builder=LAB),
            event(90, "finished", 1, "armpw", 0),
        ),
    )
    # an empty finished factory, and one still being built, which is not counted
    assert values(found, 0, 20) == {}
    assert values(found, 0, 45) == {"factories_empty": 1}
    started = {
        "factory_queued_pw": 5,
        "factory_queued_ck": 1,
        "factory_queued_total": 6,
        "factory_queued_constructors": 1,
    }
    assert values(found, 0, 60) == started  # under construction: still in the queue
    assert values(found, 0, 90) == started | {"factory_queued_pw": 4, "factory_queued_total": 5}


def test_repeat_put_on_while_the_last_unit_is_built_keeps_it():
    found = sums(
        orders((50, LAB, "armpw", 1)),
        commands((55, LAB, True), (200, LAB, False)),
        lab_events(
            event(51, "created", 1, "armpw", 0, builder=LAB),
            event(90, "finished", 1, "armpw", 0),
            event(91, "created", 2, "armpw", 0, builder=LAB),
            event(150, "finished", 2, "armpw", 0),
            event(151, "created", 3, "armpw", 0, builder=LAB),
            event(250, "finished", 3, "armpw", 0),
        ),
    )
    cycling = {"factory_queued_pw": 1, "factory_queued_total": 1, "factories_on_repeat": 1}
    assert values(found, 0, 160) == cycling
    assert values(found, 0, 200) == {"factory_queued_pw": 1, "factory_queued_total": 1}
    assert values(found, 0, 250) == {"factories_empty": 1}


def test_a_removal_takes_off_at_most_what_is_queued():
    found = sums(
        orders((50, LAB, "armpw", 3), (60, LAB, "armpw", -100), (70, LAB, "armpw", 1)),
        commands(),
        lab_events(),
    )
    assert values(found, 0, 65) == {"factories_empty": 1}
    assert values(found, 0, 70) == {"factory_queued_pw": 1, "factory_queued_total": 1}


def test_a_queue_goes_with_its_factory_to_an_ally_not_to_an_enemy():
    to_ally = sums(
        orders((50, LAB, "armpw", 2)),
        commands((50, LAB, True)),
        lab_events(event(80, "given", LAB, "armlab", 1)),
    )
    assert values(to_ally, 0, 80) == {}
    assert values(to_ally, 1, 80) == {
        "factory_queued_pw": 2,
        "factory_queued_total": 2,
        "factories_on_repeat": 1,
    }
    to_enemy = sums(
        orders((50, LAB, "armpw", 2)),
        commands(),
        lab_events(event(80, "given", LAB, "armlab", 2)),
    )
    assert values(to_enemy, 0, 80) == {}
    assert values(to_enemy, 2, 80) == {"factories_empty": 1}


def test_a_destroyed_factory_takes_its_queue_and_its_id_starts_again():
    found = sums(
        orders((50, LAB, "armpw", 2), (150, LAB, "armck", 1)),
        commands(),
        lab_events(
            event(100, "destroyed", LAB, "armlab", 0),
            event(140, "created", LAB, "armlab", 0),
        ),
    )
    assert values(found, 0, 100) == {}
    assert values(found, 0, 150) == {
        "factory_queued_ck": 1,
        "factory_queued_total": 1,
        "factory_queued_constructors": 1,
    }


def test_orders_to_units_that_are_not_factories_are_left_out():
    found = sums(
        orders((50, CK, "armpw", 2)),
        commands((50, CK, True)),
        events(event(10, "created", CK, "armck", 0)),
    )
    assert found.is_empty() or values(found, 0, 100) == {}


def order_of(order) -> dict:
    """An order of a queue: a command, or a build order (command, x, z) with its place."""
    if isinstance(order, tuple):
        command, x, z = order
        return {"command": command, "params": [x, 0, z, 0]}
    return {"command": order, "params": []}


def queue_row(frame, unit_id, team, change, orders_of=(), dropped=None):
    return {
        "replay": REPLAY,
        "frame": frame,
        "unit_id": unit_id,
        "team": team,
        "change": change,
        "dropped": dropped,
        "orders": [order_of(order) for order in orders_of],
    }


def queues(*rows) -> pl.DataFrame:
    schema = tables.TABLE_SCHEMAS["queues"]
    return pl.DataFrame(
        list(rows), schema={name: schema[name] for name in schema if name != "date"}
    )


MOVE, REPAIR = 10, 40
MEX, MEX_2, LAB_BUILD, SOLAR = (-5, 100, 100), (-5, 200, 100), (-2, 500, 500), (-6, 300, 300)


def test_builders_queues_follow_set_drop_and_head():
    found = sums(
        orders(),
        commands(),
        events(event(10, "created", CK, "armck", 0), event(20, "finished", CK, "armck", 0)),
        queues(
            queue_row(30, CK, 0, "set", [MOVE, MEX, MEX_2, SOLAR]),
            queue_row(40, CK, 0, "drop", [LAB_BUILD], dropped=2),  # move and a mex done
            queue_row(50, CK, 0, "head", [REPAIR]),  # the mex replaced by a repair
        ),
    )
    assert values(found, 0, 30) == {"construction_queued_mex": 2, "construction_queued_other": 1}
    assert values(found, 0, 40) == {
        "construction_queued_mex": 1,
        "construction_queued_other": 1,
        "construction_queued_lab": 1,
    }
    assert values(found, 0, 50) == {"construction_queued_other": 1, "construction_queued_lab": 1}


def test_builders_queues_go_with_them_and_end_with_them():
    life = [event(10, "created", CK, "armck", 0), event(20, "finished", CK, "armck", 0)]
    rows = queues(queue_row(30, CK, 0, "set", [MEX]))
    to_ally = sums(orders(), commands(), events(*life, event(40, "given", CK, "armck", 1)), rows)
    assert values(to_ally, 0, 40) == {}
    assert values(to_ally, 1, 40) == {"construction_queued_mex": 1}
    to_enemy = sums(orders(), commands(), events(*life, event(40, "given", CK, "armck", 2)), rows)
    assert values(to_enemy, 2, 40) == {}
    destroyed = sums(
        orders(), commands(), events(*life, event(40, "destroyed", CK, "armck", 0)), rows
    )
    assert values(destroyed, 0, 30) == {"construction_queued_mex": 1}
    assert values(destroyed, 0, 40) == {}


def test_a_structure_planned_by_several_builders_counts_once():
    life = [
        event(10, "created", CK, "armck", 0),
        event(20, "finished", CK, "armck", 0),
        event(10, "created", COM, "armcom", 0),
        event(20, "finished", COM, "armcom", 0),
    ]
    found = sums(
        orders(),
        commands(),
        events(*life, event(60, "destroyed", CK, "armck", 0)),
        queues(
            # one list given to both builders
            queue_row(30, CK, 0, "set", [MEX, SOLAR]),
            queue_row(30, COM, 0, "set", [MEX, SOLAR]),
            queue_row(50, CK, 0, "set", [MEX, MEX_2]),  # the solar off one of them only
            queue_row(70, COM, 0, "drop", [], dropped=1),  # the commander starts the solar
        ),
    )
    assert values(found, 0, 30) == {"construction_queued_mex": 1, "construction_queued_other": 1}
    assert values(found, 0, 50) == {"construction_queued_mex": 2, "construction_queued_other": 1}
    # the construction bot gone: the commander still has the mex and the solar
    assert values(found, 0, 60) == {"construction_queued_mex": 1, "construction_queued_other": 1}
    assert values(found, 0, 70) == {"construction_queued_other": 1}
