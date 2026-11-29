"""Tests for `reason8 eval breakdown` (no engine or game files needed)."""

import polars as pl

from reason8.evaluation.breakdown import _idle_build_power, _places, unit_kind
from reason8.game.unitdefs import UnitDef

WEAPON = {"weapons": {1: {"def": "gun"}}}


def test_unit_kinds():
    kinds = {
        "armmex": UnitDef("armmex", {"extractsmetal": 0.001}),
        "armwin": UnitDef("armwin", {"windgenerator": 25}),
        "armmakr": UnitDef("armmakr", {"customparams": {"energyconv_capacity": 70}}),
        "armlab": UnitDef("armlab", {"workertime": 150, "buildoptions": {1: "armpw"}}),
        "armnanotc": UnitDef("armnanotc", {"workertime": 200}),
        "armllt": UnitDef("armllt", WEAPON),
        "armdrag": UnitDef("armdrag", {}),
        "armcom": UnitDef("armcom", {"speed": 40, "customparams": {"iscommander": True}}),
        "armck": UnitDef("armck", {"speed": 40, "builder": True, "workertime": 80}),
        "armpw": UnitDef("armpw", {"speed": 80, "metalcost": 54, "energycost": 900, **WEAPON}),
        "armflea": UnitDef("armflea", {"speed": 110, "metalcost": 17, "energycost": 300, **WEAPON}),
        "armfig": UnitDef(
            "armfig", {"speed": 300, "canfly": True, "metalcost": 76, "energycost": 2900, **WEAPON}
        ),
        "armpt": UnitDef(
            "armpt",
            {"speed": 90, "movementclass": "BOAT3", "metalcost": 90, "energycost": 900, **WEAPON},
        ),
    }
    assert {name: unit_kind(unit) for name, unit in kinds.items()} == {
        "armmex": ("extractor", None),
        "armwin": ("energy", None),
        "armmakr": ("converter", None),
        "armlab": ("factory", None),
        "armnanotc": ("turret", None),
        "armllt": ("defence", None),
        "armdrag": ("structure", None),
        "armcom": ("commander", "land"),
        "armck": ("builder", "land"),
        "armpw": ("fighter", "land"),
        "armflea": ("scout", "land"),
        "armfig": ("fighter", "air"),
        "armpt": ("fighter", "sea"),
    }


def test_places():
    starts = pl.DataFrame(
        {"team": [0, 1], "start_x": [0, 10000], "start_z": [0, 0], "ally": [0, 1]},
        schema={"team": pl.Int16, "start_x": pl.Int32, "start_z": pl.Int32, "ally": pl.Int16},
    )
    points = pl.DataFrame(
        {"team": [0, 0, 0, 0, 1], "x": [500, 3000, 5000, 8000, 8000], "z": [0, 0, 0, 0, 0]},
        schema={"team": pl.Int16, "x": pl.Int32, "z": pl.Int32},
    )
    assert _places(points, starts)["place"].to_list() == ["base", "own", "middle", "enemy", "own"]


def test_idle_build_power():
    # a turret (power 200) finished at frame 0 works from 900 to 1800 of the first minute;
    # a builder (power 100) finished at 0 never works
    lives = pl.DataFrame(
        {
            "event": ["finished", "finished"],
            "unit_id": [1, 2],
            "created_frame": [0, 0],
            "team": [0, 0],
            "unit_def": ["armnanotc", "armck"],
            "frame": [0, 0],
        },
        schema_overrides={"team": pl.Int16},
    )
    work = pl.DataFrame(
        {"unit_id": [1, 1], "frame": [900, 1800], "task": ["build", "none"]},
    )
    typed = pl.DataFrame({"unit_def": ["armnanotc", "armck"], "kind": ["turret", "builder"]})
    frames = pl.DataFrame(
        {"minute": [1], "at": [1800]}, schema={"minute": pl.Int32, "at": pl.Int32}
    )
    idle = _idle_build_power(work, lives, {"armnanotc": 200.0, "armck": 100.0}, typed, frames, 3600)
    row = idle.row(0, named=True)
    assert row["idle_turret"] == 0.5
    assert row["idle_mobile"] == 1.0
    assert abs(row["idle_all"] - (1 - 100 / 300)) < 1e-9
    assert row["power_turret"] == 200.0
