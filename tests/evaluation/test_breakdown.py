"""Tests for `reason8 eval breakdown` (no engine or game files needed)."""

from pathlib import Path

import polars as pl

from reason8.evaluation.breakdown import (
    _idle_build_power,
    _places,
    build,
    game_breakdown,
    kinds_table,
    summary,
    unit_kind,
)
from reason8.game.unitdefs import UnitDef
from reason8.headless import tables as state_tables
from reason8.replays.replay import GAME_SPEED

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


def _write_state_game(
    stem: Path, *, last_frame: int, extra_events: list[dict] | None = None
) -> None:
    """Write minimal Parquet state tables for a 2-team game ending at `last_frame`."""
    game = pl.DataFrame(
        {
            "last_frame": [last_frame],
            "teams": [
                [
                    {"team": 0, "ally_team": 0, "gaia": False},
                    {"team": 1, "ally_team": 1, "gaia": False},
                ]
            ],
            "unit_defs": [
                [
                    {"name": "armcom", "build_power": 300.0},
                    {"name": "armmex", "build_power": 0.0},
                ]
            ],
        }
    )
    base_events = [
        {
            "frame": 0,
            "kind": "created",
            "unit_id": 1,
            "unit_def": "armcom",
            "team": 0,
            "x": 1000,
            "z": 1000,
            "builder": -1,
            "from_team": -1,
            "built": False,
            "by_team": -1,
            "attacker": -1,
            "weapon_def": -1,
            "reclaimed": False,
            "resurrected_from": None,
        },
        {
            "frame": 0,
            "kind": "finished",
            "unit_id": 1,
            "unit_def": "armcom",
            "team": 0,
            "x": 1000,
            "z": 1000,
            "builder": -1,
            "from_team": -1,
            "built": False,
            "by_team": -1,
            "attacker": -1,
            "weapon_def": -1,
            "reclaimed": False,
            "resurrected_from": None,
        },
        {
            "frame": 0,
            "kind": "created",
            "unit_id": 2,
            "unit_def": "armcom",
            "team": 1,
            "x": 9000,
            "z": 9000,
            "builder": -1,
            "from_team": -1,
            "built": False,
            "by_team": -1,
            "attacker": -1,
            "weapon_def": -1,
            "reclaimed": False,
            "resurrected_from": None,
        },
        {
            "frame": 0,
            "kind": "finished",
            "unit_id": 2,
            "unit_def": "armcom",
            "team": 1,
            "x": 9000,
            "z": 9000,
            "builder": -1,
            "from_team": -1,
            "built": False,
            "by_team": -1,
            "attacker": -1,
            "weapon_def": -1,
            "reclaimed": False,
            "resurrected_from": None,
        },
    ]
    events = pl.DataFrame(
        base_events + (extra_events or []),
        schema={
            "frame": pl.Int32,
            "kind": pl.String,
            "unit_id": pl.Int32,
            "unit_def": pl.String,
            "team": pl.Int16,
            "x": pl.Int32,
            "z": pl.Int32,
            "builder": pl.Int32,
            "from_team": pl.Int16,
            "built": pl.Boolean,
            "by_team": pl.Int16,
            "attacker": pl.Int32,
            "weapon_def": pl.Int32,
            "reclaimed": pl.Boolean,
            "resurrected_from": pl.Int32,
        },
    )
    units = pl.DataFrame(
        schema={
            "frame": pl.Int32,
            "unit_id": pl.Int32,
            "unit_def": pl.String,
            "team": pl.Int16,
            "x": pl.Int32,
            "z": pl.Int32,
            "health_pct": pl.Int16,
            "build_pct": pl.Int16,
        }
    )
    resource_frames = list(range(GAME_SPEED, last_frame + 1, 60 * GAME_SPEED))
    resources = pl.DataFrame(
        [
            {
                "frame": frame,
                "team": team,
                "metal": 500,
                "metal_storage": 1000,
                "metal_income": 10.0,
                "metal_expense": 10.0,
                "energy": 500,
                "energy_storage": 1000,
                "energy_income": 100.0,
                "energy_expense": 100.0,
            }
            for team in (0, 1)
            for frame in resource_frames
        ],
        schema={
            "frame": pl.Int32,
            "team": pl.Int16,
            "metal": pl.Int32,
            "metal_storage": pl.Int32,
            "metal_income": pl.Float32,
            "metal_expense": pl.Float32,
            "energy": pl.Int32,
            "energy_storage": pl.Int32,
            "energy_income": pl.Float32,
            "energy_expense": pl.Float32,
        },
    )
    hits = pl.DataFrame(
        schema={
            "frame": pl.Int32,
            "unit_id": pl.Int32,
            "unit_def": pl.String,
            "team": pl.Int16,
            "by_def": pl.String,
            "by_team": pl.Int16,
        }
    )
    work = pl.DataFrame(
        {"unit_id": [1], "frame": [0], "task": ["build"]},
        schema={"unit_id": pl.Int32, "frame": pl.Int32, "task": pl.String},
    )
    for name, frame in (
        ("game", game),
        ("events", events),
        ("units", units),
        ("resources", resources),
        ("hits", hits),
        ("work", work),
    ):
        frame.write_parquet(state_tables.table_path(stem, name))


def _minimal_kinds() -> pl.DataFrame:
    return kinds_table(
        {
            "armcom": UnitDef(
                "armcom", {"speed": 40, "metalcost": 2700, "customparams": {"iscommander": True}}
            ),
            "armmex": UnitDef("armmex", {"extractsmetal": 0.001, "metalcost": 50}),
        }
    )


def test_game_breakdown_20_minute_game_unchanged(tmp_path: Path):
    stem = tmp_path / "state"
    _write_state_game(stem, last_frame=int(20.5 * 60 * GAME_SPEED))
    tables = game_breakdown(stem, _minimal_kinds())
    minutes = tables["minutes"].filter(pl.col("team") == 0)["minute"].sort().to_list()
    assert minutes == list(range(1, 21))


def test_game_breakdown_extends_past_20_minutes(tmp_path: Path):
    stem = tmp_path / "state"
    minute_25_frame = 25 * 60 * GAME_SPEED
    extra_events = [
        {
            "frame": minute_25_frame - 300,
            "kind": "created",
            "unit_id": 10,
            "unit_def": "armmex",
            "team": 0,
            "x": 1200,
            "z": 1200,
            "builder": 1,
            "from_team": -1,
            "built": False,
            "by_team": -1,
            "attacker": -1,
            "weapon_def": -1,
            "reclaimed": False,
            "resurrected_from": None,
        },
        {
            "frame": minute_25_frame,
            "kind": "finished",
            "unit_id": 10,
            "unit_def": "armmex",
            "team": 0,
            "x": 1200,
            "z": 1200,
            "builder": -1,
            "from_team": -1,
            "built": False,
            "by_team": -1,
            "attacker": -1,
            "weapon_def": -1,
            "reclaimed": False,
            "resurrected_from": None,
        },
    ]
    _write_state_game(stem, last_frame=45 * 60 * GAME_SPEED, extra_events=extra_events)
    kinds = _minimal_kinds()

    tables = game_breakdown(stem, kinds)
    team0 = tables["minutes"].filter(pl.col("team") == 0).sort("minute")
    assert team0["minute"].to_list() == list(range(1, 46))
    assert team0.filter(pl.col("minute") == 20)["standing_extractor_count"].item() == 0
    assert team0.filter(pl.col("minute") == 25)["standing_extractor_count"].item() == 1
    assert team0.filter(pl.col("minute") == 45)["standing_extractor_count"].item() == 1

    # explicit minutes still caps cleanly
    capped = game_breakdown(stem, kinds, minutes=range(1, 21))
    assert capped["minutes"].filter(pl.col("team") == 0)["minute"].sort().to_list() == list(
        range(1, 21)
    )

    # build + summary defaults to the game's last minute (45) and respects an explicit cap
    out_dir = tmp_path / "out"
    info = {
        "run": "full",
        "game": "001-a",
        "seed": 1,
        "teams": {
            0: {"ai": "Reason8", "faction": "Armada", "position": "P5", "ally_team": 0},
            1: {"ai": "BARb", "faction": "Cortex", "position": "P13", "ally_team": 1},
        },
    }
    build([(stem, info)], kinds, out_dir, log=lambda _: None)
    full_summary = summary(out_dir)
    assert full_summary["Reason8"]["minute"] == 45.0
    assert full_summary["Reason8"]["extractors_standing"] == 1.0

    capped_summary = summary(out_dir, minute=20)
    assert capped_summary["Reason8"]["minute"] == 20.0
    assert capped_summary["Reason8"]["extractors_standing"] == 0.0


def test_build_propagates_errors_instead_of_skipping_broken_games(tmp_path: Path):
    import json

    import pytest

    from reason8.evaluation.breakdown import eval_games

    missing_stem = tmp_path / "missing" / "state"
    info = {"run": "broken", "game": "001-a", "seed": 1, "teams": {}}
    with pytest.raises(FileNotFoundError):
        build([(missing_stem, info)], _minimal_kinds(), tmp_path / "out", log=lambda _: None)

    run_dir = tmp_path / "eval-run"
    failed = run_dir / "001-a"
    failed.mkdir(parents=True)
    (failed / "result.json").write_text(json.dumps({"ok": False, "game": "001-a"}))
    ok_missing = run_dir / "002-a"
    ok_missing.mkdir(parents=True)
    (ok_missing / "result.json").write_text(
        json.dumps({"ok": True, "game": "002-a", "seed": 2, "teams": []})
    )
    with pytest.raises(FileNotFoundError, match=r"state\.events\.parquet"):
        eval_games(run_dir)
