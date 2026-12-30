"""Focused unit tests for `scenario_measure`, `scenario_events`, and `scenario_report`."""

import dataclasses
import gzip
import json
from collections import Counter

import pytest

from reason8.bot import events
from reason8.evaluation import scenario_events, scenario_measure, scenario_report
from reason8.evaluation.scenario_events import (
    army_commander,
    army_problems,
    events_are_complete,
    general_decisions,
    governor_ok,
    max_decision_ms,
    with_army_check,
)
from reason8.evaluation.scenario_measure import measure, spread, state_problems
from reason8.evaluation.scenario_report import (
    MEASURE_SPECS,
    MEASURES,
    StartContext,
    spread_text,
)
from reason8.evaluation.unit_roles import (
    builder_build_power,
    is_combat_fighter,
    is_crawling_bomb,
)
from reason8.game.unitdefs import UnitDef
from reason8.headless.state import EndRecordError
from tests.openings.test_contact import write_state

WEAPON = {"weapons": [{"name": "laser"}]}


def _rich_defs() -> dict[str, UnitDef]:
    return {
        "armcom": UnitDef(
            "armcom",
            {
                "speed": 40,
                "metalcost": 2700,
                "energycost": 26000,
                "workertime": 250,
                "customparams": {"iscommander": True},
                **WEAPON,
            },
        ),
        "corcom": UnitDef(
            "corcom",
            {
                "speed": 40,
                "metalcost": 2700,
                "energycost": 26000,
                "workertime": 300,
                "customparams": {"iscommander": True},
                **WEAPON,
            },
        ),
        "armlab": UnitDef(
            "armlab",
            {
                "metalcost": 600,
                "energycost": 1200,
                "workertime": 100,
                "buildoptions": ["armpw"],
                "customparams": {"techlevel": 1},
            },
        ),
        "armalab": UnitDef(
            "armalab",
            {
                "metalcost": 2900,
                "energycost": 15000,
                "workertime": 300,
                "buildoptions": ["armzeus"],
                "customparams": {"techlevel": 2},
            },
        ),
        "armnanotc": UnitDef("armnanotc", {"metalcost": 210, "workertime": 150}),
        "armrectr": UnitDef(
            "armrectr",
            {
                "speed": 60,
                "metalcost": 100,
                "workertime": 200,
                "canassist": False,
                "canresurrect": True,
            },
        ),
        "armatlas": UnitDef("armatlas", {"speed": 100, "canfly": True, "metalcost": 130}),
        "armpw": UnitDef("armpw", {"speed": 80, "metalcost": 54, "energycost": 900, **WEAPON}),
        "armzeus": UnitDef(
            "armzeus", {"speed": 50, "metalcost": 350, "energycost": 6000, **WEAPON}
        ),
        "corak": UnitDef("corak", {"speed": 80, "metalcost": 43, "energycost": 820, **WEAPON}),
        "armvader": UnitDef(
            "armvader",
            {
                "speed": 84,
                "metalcost": 65,
                "energycost": 5800,
                "selfdestructcountdown": 0,
                "customparams": {"instantselfd": True, "unitgroup": "explo"},
                **WEAPON,
            },
        ),
        "corroach": UnitDef(
            "corroach",
            {
                "speed": 80,
                "metalcost": 69,
                "energycost": 5800,
                "selfdestructcountdown": 0,
                "customparams": {"instantselfd": True, "unitgroup": "explo"},
                **WEAPON,
            },
        ),
        "kamikaze_drone": UnitDef(
            "kamikaze_drone",
            {"speed": 90, "metalcost": 120, "kamikaze": True},
        ),
        "armmine1": UnitDef(
            "armmine1",
            {
                "metalcost": 7,
                "customparams": {"instantselfd": True, "unitgroup": "explo"},
                **WEAPON,
            },
        ),
        "armmex": UnitDef(
            "armmex",
            {"metalcost": 50, "energycost": 500, "extractsmetal": 0.001},
        ),
        "armmoho": UnitDef(
            "armmoho",
            {"metalcost": 600, "energycost": 7200, "extractsmetal": 0.004},
        ),
    }


def _governor_ok_events(team: int, *, mode: str = "defer", actions: list[int] | None = None):
    frames = [100, 200] if actions is None else actions
    return [
        events.make(
            "start",
            frame=0,
            team=team,
            engine="2026.09",
            built_for="2026.09",
            options={"command_budget": mode, "army_control": "general"},
        ),
        events.make("governor_mode", frame=0, team=team, mode=mode, band="30-40", revision=2),
        events.make(
            "governor_minute",
            frame=1800,
            team=team,
            minute=1,
            seen=len(frames),
            sent_at_once=len(frames),
            sent_later=0,
            deferred=0,
            collapsed=0,
            withdrawn=0,
            expired=0,
            dropped=0,
            failed=0,
            actions=len(frames),
            worst_delay=0,
            held=0,
            action_frames=frames,
        ),
        events.make(
            "governor_total",
            frame=3600,
            team=team,
            seen=len(frames),
            sent_at_once=len(frames),
            sent_later=0,
            deferred=0,
            collapsed=0,
            withdrawn=0,
            expired=0,
            dropped=0,
            failed=0,
            actions=len(frames),
            worst_delay=0,
            held=0,
        ),
    ]


def _minimal_state(tmp_path, records):
    rich_defs = _rich_defs()
    names = {str(index): name for index, name in enumerate(rich_defs)}
    header = {"t": "header", "v": 8, "unitdefs": names, "static": [], "builders": [0, 1]}
    return write_state(tmp_path / "state.jsonl.gz", [header, *records]), rich_defs


def test_diagnostic_measures_combat_economy_and_events(tmp_path):
    rich_defs = _rich_defs()
    names = {str(index): name for index, name in enumerate(rich_defs)}
    ids = {name: int(index) for index, name in names.items()}
    header = {
        "t": "header",
        "v": 8,
        "teams": [
            {"team": 1, "ally": 0, "ai": True, "side": "Armada", "gaia": False},
            {"team": 2, "ally": 0, "ai": True, "side": "Armada", "gaia": False},
            {"team": 9, "ally": 1, "ai": True, "side": "Cortex", "gaia": False},
        ],
        "unitdefs": names,
        "static": [ids["armlab"], ids["armalab"], ids["armnanotc"]],
        "builders": [ids["armcom"], ids["corcom"], ids["armnanotc"], ids["armrectr"]],
        "loaded": {
            str(ids["armcom"]): {"bp": 300.0, "options": [ids["armlab"]], "can": "mapr"},
            str(ids["corcom"]): {"bp": 300.0, "options": [], "can": "mapr"},
            str(ids["armlab"]): {"bp": 150.0, "options": [ids["armpw"]], "can": "mp"},
            str(ids["armalab"]): {"bp": 600.0, "options": [ids["armzeus"]], "can": "mp"},
            str(ids["armnanotc"]): {"bp": 200.0, "options": [], "can": "apr"},
            str(ids["armrectr"]): {"bp": 200.0, "options": [], "can": "mprz"},
            str(ids["armatlas"]): {"bp": 0.0, "options": [], "can": "m"},
            str(ids["armpw"]): {"bp": 0.0, "options": [], "can": "m"},
            str(ids["armzeus"]): {"bp": 0.0, "options": [], "can": "m"},
            str(ids["corak"]): {"bp": 0.0, "options": [], "can": "m"},
        },
    }
    records = [
        header,
        {"t": "created", "f": 0, "u": 1, "d": ids["armcom"], "team": 1, "x": 1000, "z": 1000},
        {"t": "finished", "f": 0, "u": 1, "d": ids["armcom"], "team": 1, "x": 1000, "z": 1000},
        {"t": "created", "f": 0, "u": 2, "d": ids["armlab"], "team": 1, "x": 1000, "z": 1000},
        {"t": "finished", "f": 0, "u": 2, "d": ids["armlab"], "team": 1, "x": 1000, "z": 1000},
        {"t": "created", "f": 0, "u": 3, "d": ids["armnanotc"], "team": 1, "x": 1000, "z": 1000},
        {"t": "finished", "f": 0, "u": 3, "d": ids["armnanotc"], "team": 1, "x": 1000, "z": 1000},
        {"t": "created", "f": 0, "u": 4, "d": ids["armpw"], "team": 1, "x": 2000, "z": 2000},
        {"t": "finished", "f": 0, "u": 4, "d": ids["armpw"], "team": 1, "x": 2000, "z": 2000},
        {"t": "created", "f": 0, "u": 5, "d": ids["armzeus"], "team": 2, "x": 500, "z": 500},
        {"t": "finished", "f": 0, "u": 5, "d": ids["armzeus"], "team": 2, "x": 500, "z": 500},
        {"t": "created", "f": 0, "u": 6, "d": ids["armalab"], "team": 2, "x": 1200, "z": 1000},
        {"t": "finished", "f": 0, "u": 6, "d": ids["armalab"], "team": 2, "x": 1200, "z": 1000},
        {"t": "created", "f": 0, "u": 7, "d": ids["armatlas"], "team": 1, "x": 1950, "z": 2000},
        {"t": "finished", "f": 0, "u": 7, "d": ids["armatlas"], "team": 1, "x": 1950, "z": 2000},
        {"t": "created", "f": 0, "u": 8, "d": ids["armrectr"], "team": 2, "x": 1200, "z": 1050},
        {"t": "finished", "f": 0, "u": 8, "d": ids["armrectr"], "team": 2, "x": 1200, "z": 1050},
        {"t": "created", "f": 0, "u": 90, "d": ids["corcom"], "team": 9, "x": 2100, "z": 2000},
        {"t": "finished", "f": 0, "u": 90, "d": ids["corcom"], "team": 9, "x": 2100, "z": 2000},
        {"t": "created", "f": 0, "u": 91, "d": ids["corak"], "team": 9, "x": 2050, "z": 2000},
        {"t": "finished", "f": 0, "u": 91, "d": ids["corak"], "team": 9, "x": 2050, "z": 2000},
        {"t": "created", "f": 100, "u": 10, "d": ids["armpw"], "team": 1, "x": 1000, "z": 1000},
        {
            "t": "hit",
            "f": 600,
            "u": 4,
            "d": ids["armpw"],
            "team": 1,
            "x": 2000,
            "z": 2000,
            "by": 91,
            "by_team": 9,
        },
        {"t": "created", "f": 900, "u": 11, "d": ids["armzeus"], "team": 2, "x": 1200, "z": 1000},
        {
            "t": "s",
            "f": 1500,
            "units": [
                [1, ids["armcom"], 1, 1000, 1000, 82.0, 100],
                [4, ids["armpw"], 1, 2000, 2000, 60.0, 100],
                [5, ids["armzeus"], 2, 1900, 1900, 100.0, 100],
                [7, ids["armatlas"], 1, 2000, 2000, 100.0, 100],
            ],
        },
        {
            "t": "destroyed",
            "f": 1600,
            "u": 4,
            "d": ids["armpw"],
            "team": 1,
            "x": 2000,
            "z": 2000,
            "built": True,
            "by_team": 9,
        },
        {
            "t": "destroyed",
            "f": 1650,
            "u": 91,
            "d": ids["corak"],
            "team": 9,
            "x": 2050,
            "z": 2000,
            "built": True,
            "by_team": 2,
        },
        {
            "t": "destroyed",
            "f": 1700,
            "u": 90,
            "d": ids["corcom"],
            "team": 9,
            "x": 2100,
            "z": 2000,
            "built": True,
            "by_team": 2,
        },
        {"t": "finished", "f": 1800, "u": 10, "d": ids["armpw"], "team": 1, "x": 1000, "z": 1000},
        {"t": "finished", "f": 1800, "u": 11, "d": ids["armzeus"], "team": 2, "x": 1200, "z": 1000},
        {
            "t": "r",
            "f": 3600,
            "wind": 5.0,
            "teams": [[1, 100, 1000, 10.0, 5], [2, 100, 1000, 15.0, 5]],
        },
        {"t": "end", "f": 3600, "reason": "shutdown", "winners": []},
    ]
    path = write_state(tmp_path / "state.jsonl.gz", records)
    bot_events_list = [
        *_governor_ok_events(1, mode="defer"),
        *_governor_ok_events(2, mode="defer"),
        events.make("general_decision", frame=300, team=1, ms=12.4),
        events.make("general_times", frame=3600, team=1, decisions=1, max_ms=12.4),
        events.make("general_minute", frame=1800, team=2, minute=1, decisions=3, max_ms=31.5),
        events.make("decision_times", frame=3600, team=2, final=True, max_ms=27.35),
    ]
    found = measure(
        path,
        bot_events_list,
        rich_defs,
        bot_teams=(1, 2),
        enemy_teams=(9,),
        bot_ally=0,
        options={"command_budget": "defer"},
    )
    assert found["enemy_commander_lost"] == 1.0
    assert found["commander_health"] == 82.0
    assert "commander_min_health" not in found
    assert found["fighter_exchange_pct"] == round(100.0 * 43 / (43 + 54), 1)
    assert found["army_arrived_30s"] == 350.0
    assert found["fighting_army_metal_end"] == 754.0
    assert found["build_power_per_metal_s"] == 20.0
    assert found["governor_ok"] == 1.0
    assert found["max_decision_ms"] == 31.5
    assert found["general_decisions"] == 4


def test_losses_of_units_that_only_carry_a_work_rate_are_not_builder_losses(tmp_path):
    """The engine lists the Webber (`armspid`) as a builder, though it only fights."""
    webber = UnitDef(
        "armspid",
        {"speed": 50, "metalcost": 250, "workertime": 150, "canassist": False, **WEAPON},
    )
    unit_defs = _rich_defs() | {"armspid": webber}
    ids = {name: index for index, name in enumerate(unit_defs)}
    lost = ("armspid", "armrectr")
    records = [
        {
            "t": "header",
            "v": 8,
            "unitdefs": {str(index): name for name, index in ids.items()},
            "static": [],
            "builders": [ids[name] for name in lost],
        },
        *(
            {
                "t": "destroyed",
                "f": 400,
                "u": unit_id,
                "d": ids[name],
                "team": 0,
                "x": 2000,
                "z": 2000,
                "built": True,
                "by_team": 1,
                "weapon": 5,
            }
            for unit_id, name in enumerate(lost)
        ),
        {"t": "end", "f": 900, "winners": []},
    ]
    found = measure(write_state(tmp_path / "losses.jsonl.gz", records), [], unit_defs)
    assert found["fighters_lost"] == 1
    assert found["builders_lost"] == 1


def test_an_extractor_leaves_build_power_to_its_attached_turret(tmp_path):
    """The game spawns the construction turret of a Legion extractor as a unit of its own, and
    lists both as builders that assist."""
    unit_defs = {
        "legmohocon": UnitDef(
            "legmohocon", {"builder": True, "workertime": 400, "extractsmetal": 0.004}
        ),
        "legmohoconct": UnitDef(
            "legmohoconct", {"builder": True, "workertime": 400, "canassist": True}
        ),
        "legmohobp": UnitDef(
            "legmohobp", {"builder": True, "workertime": 1, "extractsmetal": 0.004}
        ),
        "legmohobpct": UnitDef("legmohobpct", {"builder": True, "workertime": 400}),
        "raptor_matriarch_basic": UnitDef(
            "raptor_matriarch_basic", {"speed": 50, "builder": False, "workertime": 5000, **WEAPON}
        ),
    }
    names = dict(enumerate(unit_defs))
    header = {
        "t": "header",
        "v": 8,
        "unitdefs": {str(index): name for index, name in names.items()},
        "static": [0, 1, 2, 3],
        "builders": [0, 1, 2, 3],
    }
    loaded = {
        str(index): {"bp": unit_defs[name].number("workertime"), "options": [], "can": "apr"}
        for index, name in names.items()
    }
    game = [
        *(
            {"t": "finished", "f": 30, "u": index, "d": index, "team": 0, "x": 1000, "z": 1000}
            for index in names
        ),
        {"t": "r", "f": 900, "wind": 5.0, "teams": [[0, 100, 1000, 10.0, 5]]},
        {"t": "end", "f": 900, "reason": "shutdown", "winners": []},
    ]
    for label, first in (("static", header), ("live", header | {"loaded": loaded})):
        path = write_state(tmp_path / f"{label}.jsonl.gz", [first, *game])
        assert measure(path, [], unit_defs)["build_power_per_metal_s"] == 800 / 10, label


def test_crawling_bombs_and_kamikaze_count_as_own_side_combat_losses(tmp_path):
    rich_defs = _rich_defs()
    assert is_crawling_bomb(rich_defs["armvader"])
    assert is_crawling_bomb(rich_defs["corroach"])
    assert is_crawling_bomb(rich_defs["kamikaze_drone"])
    assert not is_crawling_bomb(rich_defs["armmine1"])
    assert not is_crawling_bomb(rich_defs["armpw"])
    assert is_combat_fighter(rich_defs["armvader"])
    assert is_combat_fighter(rich_defs["kamikaze_drone"])

    names = {str(index): name for index, name in enumerate(rich_defs)}
    ids = {name: int(index) for index, name in names.items()}
    header = {
        "t": "header",
        "v": 8,
        "unitdefs": names,
        "static": [ids["armmine1"]],
        "builders": [ids["armcom"], ids["corcom"]],
    }
    records = [
        header,
        # Bot armvader (65m) detonates via unit script (-17, by_team=-1): counts as bot loss
        {
            "t": "destroyed",
            "f": 400,
            "u": 10,
            "d": ids["armvader"],
            "team": 1,
            "x": 2000,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -17,
        },
        # Bot kamikaze_drone (120m) detonates via kamikaze (-18, by_team=-1): counts as bot loss
        {
            "t": "destroyed",
            "f": 420,
            "u": 11,
            "d": ids["kamikaze_drone"],
            "team": 1,
            "x": 2020,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -18,
        },
        # Enemy corroach (69m) self-destructs (-10, by_team=-1): counts as enemy loss
        {
            "t": "destroyed",
            "f": 440,
            "u": 90,
            "d": ids["corroach"],
            "team": 9,
            "x": 2040,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -10,
        },
        # Enemy corroach (69m) killed by bot directly (by_team=1): counted once, not doubled
        {
            "t": "destroyed",
            "f": 460,
            "u": 91,
            "d": ids["corroach"],
            "team": 9,
            "x": 2060,
            "z": 2000,
            "built": True,
            "by_team": 1,
        },
        # Decayed (-19) and reclaimed bombs must NOT count
        {
            "t": "destroyed",
            "f": 480,
            "u": 12,
            "d": ids["armvader"],
            "team": 1,
            "x": 2080,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -19,
        },
        {
            "t": "destroyed",
            "f": 490,
            "u": 13,
            "d": ids["armvader"],
            "team": 1,
            "x": 2080,
            "z": 2000,
            "built": True,
            "reclaimed": True,
            "by_team": -1,
        },
        {"t": "end", "f": 2000, "reason": "shutdown", "winners": []},
    ]
    path = write_state(tmp_path / "bombs.jsonl.gz", records)
    found = measure(path, [], rich_defs, bot_teams=(1,), enemy_teams=(9,))
    expected_pct = round(100.0 * (69 + 69) / (69 + 69 + 65 + 120), 1)
    assert found["fighter_exchange_pct"] == expected_pct


def test_extractor_upgrades_with_script_removal_are_not_counted_as_losses(tmp_path):
    rich_defs = _rich_defs()
    names = {str(index): name for index, name in enumerate(rich_defs)}
    ids = {name: int(index) for index, name in names.items()}
    header = {
        "t": "header",
        "v": 8,
        "unitdefs": names,
        "static": [ids["armmex"], ids["armmoho"]],
        "builders": [ids["armcom"]],
    }
    records = [
        header,
        # Mex 100 upgraded via created(moho) -> destroyed(mex, -21) -> finished(moho)
        {"t": "created", "f": 0, "u": 100, "d": ids["armmex"], "team": 1, "x": 1000, "z": 1000},
        {"t": "finished", "f": 0, "u": 100, "d": ids["armmex"], "team": 1, "x": 1000, "z": 1000},
        # Mex 101 upgraded via destroyed(mex, -21) -> created(moho) within 60 frames
        {"t": "created", "f": 0, "u": 101, "d": ids["armmex"], "team": 1, "x": 2000, "z": 2000},
        {"t": "finished", "f": 0, "u": 101, "d": ids["armmex"], "team": 1, "x": 2000, "z": 2000},
        # Mex 102 genuinely destroyed by enemy fire later at frame 900
        {"t": "created", "f": 0, "u": 102, "d": ids["armmex"], "team": 1, "x": 3000, "z": 3000},
        {"t": "finished", "f": 0, "u": 102, "d": ids["armmex"], "team": 1, "x": 3000, "z": 3000},
        # Upgrade #1: moho 200 created before old mex 100 is removed with -21 at frame 300
        {"t": "created", "f": 200, "u": 200, "d": ids["armmoho"], "team": 1, "x": 1000, "z": 1000},
        {
            "t": "destroyed",
            "f": 300,
            "u": 100,
            "d": ids["armmex"],
            "team": 1,
            "x": 1000,
            "z": 1000,
            "built": True,
            "by_team": -1,
            "weapon": -21,
        },
        {"t": "finished", "f": 300, "u": 200, "d": ids["armmoho"], "team": 1, "x": 1000, "z": 1000},
        # Upgrade #2: mex 101 removed with -21 at frame 450, moho 201 created 30 frames later
        {
            "t": "destroyed",
            "f": 450,
            "u": 101,
            "d": ids["armmex"],
            "team": 1,
            "x": 2000,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -21,
        },
        {"t": "created", "f": 480, "u": 201, "d": ids["armmoho"], "team": 1, "x": 2010, "z": 2000},
        {"t": "finished", "f": 600, "u": 201, "d": ids["armmoho"], "team": 1, "x": 2010, "z": 2000},
        # Real enemy kill on mex 102 at frame 900 (30.0 s)
        {
            "t": "destroyed",
            "f": 900,
            "u": 102,
            "d": ids["armmex"],
            "team": 1,
            "x": 3000,
            "z": 3000,
            "built": True,
            "by_team": 9,
            "weapon": 586,
        },
        {"t": "end", "f": 1800, "reason": "shutdown", "winners": []},
    ]
    path = write_state(tmp_path / "mex_upgrades.jsonl.gz", records)
    found = measure(path, [], rich_defs, bot_teams=(1,), enemy_teams=(9,))
    assert found["extractors_lost"] == 1.0
    assert found["structures_lost"] == 1.0
    assert found["lost_value"] == round(50 + 500 / 60, 1)
    assert found["first_loss_s"] == 30.0
    assert found["extractors_end"] == 2

    # Unreplaced -21 removal is flushed as a real loss and updates first_loss_s if earlier.
    unreplaced_records = [
        header,
        {"t": "created", "f": 0, "u": 100, "d": ids["armmex"], "team": 1, "x": 1000, "z": 1000},
        {"t": "finished", "f": 0, "u": 100, "d": ids["armmex"], "team": 1, "x": 1000, "z": 1000},
        {"t": "created", "f": 0, "u": 102, "d": ids["armmex"], "team": 1, "x": 3000, "z": 3000},
        {"t": "finished", "f": 0, "u": 102, "d": ids["armmex"], "team": 1, "x": 3000, "z": 3000},
        {
            "t": "destroyed",
            "f": 300,
            "u": 100,
            "d": ids["armmex"],
            "team": 1,
            "x": 1000,
            "z": 1000,
            "built": True,
            "by_team": -1,
            "weapon": -21,
        },
        {
            "t": "destroyed",
            "f": 900,
            "u": 102,
            "d": ids["armmex"],
            "team": 1,
            "x": 3000,
            "z": 3000,
            "built": True,
            "by_team": 9,
            "weapon": 586,
        },
        {"t": "end", "f": 1800, "reason": "shutdown", "winners": []},
    ]
    unreplaced = measure(
        write_state(tmp_path / "mex_unreplaced.jsonl.gz", unreplaced_records),
        [],
        rich_defs,
        bot_teams=(1,),
        enemy_teams=(9,),
    )
    assert unreplaced["extractors_lost"] == 2.0
    assert unreplaced["first_loss_s"] == 10.0


def test_same_frame_final_income_does_not_mix_frames(tmp_path):
    rich_defs = _rich_defs()
    names = {str(index): name for index, name in enumerate(rich_defs)}
    ids = {name: int(index) for index, name in names.items()}
    header_v8 = {
        "t": "header",
        "v": 8,
        "unitdefs": names,
        "static": [],
        "builders": [ids["armcom"]],
    }
    base_units = [
        {"t": "created", "f": 0, "u": 1, "d": ids["armcom"], "team": 1, "x": 1000, "z": 1000},
        {"t": "finished", "f": 0, "u": 1, "d": ids["armcom"], "team": 1, "x": 1000, "z": 1000},
    ]

    mixed_frames = write_state(
        tmp_path / "mixed_income.jsonl.gz",
        [
            header_v8,
            *base_units,
            {
                "t": "r",
                "f": 3570,
                "wind": 5.0,
                "teams": [[1, 100, 1000, 10.0, 5], [2, 100, 1000, 15.0, 5]],
            },
            {
                "t": "r",
                "f": 3600,
                "wind": 5.0,
                "teams": [[2, 100, 1000, 16.0, 5]],
            },
            {"t": "end", "f": 3600, "reason": "shutdown", "winners": []},
        ],
    )
    mixed = measure(mixed_frames, [], rich_defs, bot_teams=(1, 2), enemy_teams=(9,))
    assert mixed["metal_income"] is None
    assert mixed["build_power_per_metal_s"] is None

    snapshot_without_r = write_state(
        tmp_path / "snapshot_no_r.jsonl.gz",
        [
            header_v8,
            *base_units,
            {
                "t": "r",
                "f": 3570,
                "wind": 5.0,
                "teams": [[1, 100, 1000, 10.0, 5], [2, 100, 1000, 15.0, 5]],
            },
            {
                "t": "s",
                "f": 3600,
                "units": [[1, ids["armcom"], 1, 1000, 1000, 100.0, 100]],
            },
            {"t": "end", "f": 3600, "reason": "shutdown", "winners": []},
        ],
    )
    preserved = measure(snapshot_without_r, [], rich_defs, bot_teams=(1, 2), enemy_teams=(9,))
    assert preserved["metal_income"] == 25.0
    assert preserved["build_power_per_metal_s"] == 10.0


def test_governor_ok_returns_none_when_off_or_count_and_checks_defer_windows(tmp_path):
    path, rich_defs = _minimal_state(
        tmp_path, [{"t": "end", "f": 3600, "reason": "shutdown", "winners": []}]
    )
    # Passing defer across all active seats -> 1.0
    both_defer = [*_governor_ok_events(1, mode="defer"), *_governor_ok_events(2, mode="defer")]
    assert governor_ok(both_defer, frozenset({1, 2}), expected_mode="defer") == 1.0
    assert governor_ok(both_defer, frozenset({1, 2})) == 1.0

    # Effective mode "off" or "count" returns None (never 1.0) because no windows are enforced.
    all_off = [
        events.make("start", frame=0, team=1, engine="2026.09", built_for="2026.09", options={}),
        events.make("governor_mode", frame=0, team=1, mode="off", band="30-40", revision=2),
        events.make("start", frame=0, team=2, engine="2026.09", built_for="2026.09", options={}),
        events.make("governor_mode", frame=0, team=2, mode="off", band="30-40", revision=2),
    ]
    assert governor_ok(all_off, frozenset({1, 2})) is None
    assert governor_ok(all_off, frozenset({1, 2}), expected_mode="off") is None

    all_count = [*_governor_ok_events(1, mode="count"), *_governor_ok_events(2, mode="count")]
    assert governor_ok(all_count, frozenset({1, 2})) is None
    assert governor_ok(all_count, frozenset({1, 2}), expected_mode="count") is None
    assert governor_ok([], frozenset({1, 2}), expected_mode="count") is None

    # Missing seat 2 under defer fails
    only_seat1 = _governor_ok_events(1, mode="defer")
    assert (
        measure(path, only_seat1, rich_defs, bot_teams=(1, 2), options={"command_budget": "defer"})[
            "governor_ok"
        ]
        == 0.0
    )
    # Mode mismatch (off when defer requested, or defer when off requested) fails
    wrong_mode = [*_governor_ok_events(1, mode="off"), *_governor_ok_events(2, mode="off")]
    assert (
        measure(path, wrong_mode, rich_defs, bot_teams=(1, 2), options={"command_budget": "defer"})[
            "governor_ok"
        ]
        == 0.0
    )
    assert governor_ok(both_defer, frozenset({1, 2}), expected_mode="off") == 0.0

    # Over budget (>8 actions in 1 s window for 30-40 band) fails
    over_budget = [
        *_governor_ok_events(1, mode="defer", actions=[100 + offset for offset in range(9)]),
        *_governor_ok_events(2, mode="defer"),
    ]
    assert governor_ok(over_budget, frozenset({1, 2}), expected_mode="defer") == 0.0

    # Requested defer with no governor records fails (not None)
    assert governor_ok([], frozenset({1, 2}), expected_mode="defer") == 0.0

    # Mixed modes across seats fails
    mixed_no_expected = [
        events.make("start", frame=0, team=1, engine="2026.09", built_for="2026.09", options={}),
        events.make("governor_mode", frame=0, team=1, mode="off", band="30-40", revision=2),
        events.make("start", frame=0, team=2, engine="2026.09", built_for="2026.09", options={}),
        events.make("governor_mode", frame=0, team=2, mode="defer", band="30-40", revision=2),
        *_governor_ok_events(2, mode="defer")[2:],
    ]
    assert governor_ok(mixed_no_expected, frozenset({1, 2})) == 0.0

    # Duplicate governor_mode or governor_total fails
    duplicate_governor_mode = [
        events.make("governor_mode", frame=0, team=1, mode="off", band="30-40", revision=2),
        *_governor_ok_events(1, mode="defer"),
    ]
    assert governor_ok(duplicate_governor_mode, frozenset({1}), expected_mode="defer") == 0.0


def test_combat_attribution_arrival_window_commander_health_and_incomplete_inputs(tmp_path):
    rich_defs = _rich_defs()
    names = {str(index): name for index, name in enumerate(rich_defs)}
    ids = {name: int(index) for index, name in names.items()}
    header = {
        "t": "header",
        "v": 8,
        "unitdefs": names,
        "static": [],
        "builders": [ids["armcom"], ids["corcom"]],
    }
    records = [
        header,
        {"t": "created", "f": 0, "u": 1, "d": ids["armcom"], "team": 1, "x": 1000, "z": 1000},
        {"t": "finished", "f": 0, "u": 1, "d": ids["armcom"], "team": 1, "x": 1000, "z": 1000},
        {"t": "created", "f": 0, "u": 2, "d": ids["armpw"], "team": 1, "x": 2000, "z": 2000},
        {"t": "finished", "f": 0, "u": 2, "d": ids["armpw"], "team": 1, "x": 2000, "z": 2000},
        {"t": "created", "f": 0, "u": 3, "d": ids["armzeus"], "team": 1, "x": 500, "z": 500},
        {"t": "finished", "f": 0, "u": 3, "d": ids["armzeus"], "team": 1, "x": 500, "z": 500},
        {"t": "created", "f": 0, "u": 4, "d": ids["armpw"], "team": 1, "x": 9000, "z": 9000},
        {"t": "finished", "f": 0, "u": 4, "d": ids["armpw"], "team": 1, "x": 9000, "z": 9000},
        {"t": "created", "f": 0, "u": 91, "d": ids["corak"], "team": 9, "x": 2050, "z": 2000},
        {"t": "finished", "f": 0, "u": 91, "d": ids["corak"], "team": 9, "x": 2050, "z": 2000},
        {
            "t": "destroyed",
            "f": 300,
            "u": 4,
            "d": ids["armpw"],
            "team": 1,
            "x": 9000,
            "z": 9000,
            "built": True,
            "by_team": 1,
        },
        {"t": "s", "f": 300, "units": [[1, ids["armcom"], 1, 1000, 1000, 70.0, 100]]},
        {"t": "given", "f": 400, "u": 1, "d": ids["armcom"], "team": 9, "from": 1},
        {"t": "p", "f": 420, "units": [[1, 1000, 1000, 20.0]]},
        {
            "t": "destroyed",
            "f": 500,
            "u": 1,
            "d": ids["armcom"],
            "team": 9,
            "x": 1000,
            "z": 1000,
            "built": True,
            "by_team": 9,
        },
        {"t": "created", "f": 520, "u": 1, "d": ids["armpw"], "team": 1, "x": 1000, "z": 1000},
        {"t": "finished", "f": 540, "u": 1, "d": ids["armpw"], "team": 1, "x": 1000, "z": 1000},
        {"t": "p", "f": 570, "units": [[1, 1000, 1000, 15.0]]},
        {
            "t": "dmg",
            "f": 600,
            "rows": [[91, ids["corak"], 9, 2, ids["armpw"], 1, 1, 50.0, 0.0]],
        },
        {
            "t": "destroyed",
            "f": 700,
            "u": 92,
            "d": ids["corak"],
            "team": 9,
            "x": 8000,
            "z": 8000,
            "built": True,
            "by_team": 1,
        },
        {
            "t": "destroyed",
            "f": 710,
            "u": 4,
            "d": ids["armpw"],
            "team": 1,
            "x": 8020,
            "z": 8000,
            "built": True,
            "by_team": 9,
        },
        {
            "t": "destroyed",
            "f": 800,
            "u": 91,
            "d": ids["corak"],
            "team": 9,
            "x": 2050,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -8,
        },
        {"t": "p", "f": 1530, "units": [[3, 2000, 2000, 100.0]]},
        {"t": "r", "f": 2000, "wind": 3.0, "teams": [[1, 100, 1000, 10.0, 5]]},
        {"t": "end", "f": 2000, "reason": "shutdown", "winners": []},
    ]
    path = write_state(tmp_path / "combat.jsonl.gz", records)
    found = measure(path, [], rich_defs, bot_teams=(1, 2), enemy_teams=(9,))
    assert found["commander_health"] == 70.0
    assert found["commander_lost"] == 0.0
    assert found["army_arrived_30s"] == 0.0
    assert found["fighter_exchange_pct"] == round(100.0 * (2 * 43) / (2 * 43 + 54), 1)
    assert found["metal_income"] is None
    assert found["build_power_per_metal_s"] is None

    bad_end = write_state(
        tmp_path / "bad_end.jsonl.gz",
        [header, {"t": "end", "f": True, "reason": "shutdown", "winners": []}],
    )
    with pytest.raises(EndRecordError):
        measure(bad_end, [], rich_defs, bot_teams=(1,))


def test_noncombat_deaths_recency_and_negative_coord_sentinel(tmp_path):
    rich_defs = _rich_defs()
    names = {str(index): name for index, name in enumerate(rich_defs)}
    ids = {name: int(index) for index, name in names.items()}
    header = {
        "t": "header",
        "v": 8,
        "unitdefs": names,
        "static": [],
        "builders": [ids["armcom"], ids["corcom"]],
    }
    noncombat_records = [
        header,
        {"t": "created", "f": 0, "u": 2, "d": ids["armpw"], "team": 1, "x": 2000, "z": 2000},
        {"t": "finished", "f": 0, "u": 2, "d": ids["armpw"], "team": 1, "x": 2000, "z": 2000},
        {"t": "created", "f": 0, "u": 3, "d": ids["armzeus"], "team": 1, "x": 2050, "z": 2000},
        {"t": "finished", "f": 0, "u": 3, "d": ids["armzeus"], "team": 1, "x": 2050, "z": 2000},
        {"t": "created", "f": 0, "u": 4, "d": ids["armpw"], "team": 1, "x": 2020, "z": 2000},
        {"t": "finished", "f": 0, "u": 4, "d": ids["armpw"], "team": 1, "x": 2020, "z": 2000},
        {"t": "created", "f": 0, "u": 91, "d": ids["corak"], "team": 9, "x": 2100, "z": 2000},
        {"t": "finished", "f": 0, "u": 91, "d": ids["corak"], "team": 9, "x": 2100, "z": 2000},
        {
            "t": "hit",
            "f": 600,
            "u": 2,
            "d": ids["armpw"],
            "team": 1,
            "x": 2000,
            "z": 2000,
            "by": 91,
            "by_team": 9,
        },
        {
            "t": "dmg",
            "f": 600,
            "rows": [
                [3, ids["armzeus"], 1, 91, ids["corak"], 9, 1, 20.0, 0.0],
                [4, ids["armpw"], 1, 91, ids["corak"], 9, 1, 10.0, 0.0],
            ],
        },
        {
            "t": "destroyed",
            "f": 650,
            "u": 4,
            "d": ids["armpw"],
            "team": 1,
            "x": 2020,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -19,
        },
        {
            "t": "destroyed",
            "f": 700,
            "u": 2,
            "d": ids["armpw"],
            "team": 1,
            "x": 2000,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -10,
        },
        {
            "t": "destroyed",
            "f": 4200,
            "u": 3,
            "d": ids["armzeus"],
            "team": 1,
            "x": 2050,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -8,
        },
        {"t": "end", "f": 4500, "reason": "shutdown", "winners": []},
    ]
    noncombat = measure(
        write_state(tmp_path / "noncombat.jsonl.gz", noncombat_records),
        [],
        rich_defs,
        bot_teams=(1,),
        enemy_teams=(9,),
    )
    assert noncombat["fighter_exchange_pct"] is None

    sentinel_records = [
        header,
        {"t": "created", "f": 0, "u": 2, "d": ids["armpw"], "team": 1, "x": -1, "z": -1},
        {"t": "finished", "f": 0, "u": 2, "d": ids["armpw"], "team": 1, "x": -1, "z": -1},
        {"t": "created", "f": 0, "u": 3, "d": ids["armzeus"], "team": 1, "x": 100, "z": 100},
        {"t": "finished", "f": 0, "u": 3, "d": ids["armzeus"], "team": 1, "x": 100, "z": 100},
        {
            "t": "hit",
            "f": 300,
            "u": 2,
            "d": ids["armpw"],
            "team": 1,
            "x": -1,
            "z": -1,
            "by": 91,
            "by_team": 9,
        },
        {
            "t": "hit",
            "f": 600,
            "u": 2,
            "d": ids["armpw"],
            "team": 1,
            "x": 5000,
            "z": 5000,
            "by": 91,
            "by_team": 9,
        },
        {
            "t": "destroyed",
            "f": 700,
            "u": 91,
            "d": ids["corak"],
            "team": 9,
            "x": 5050,
            "z": 5000,
            "built": True,
            "by_team": 1,
        },
        {"t": "end", "f": 2000, "reason": "shutdown", "winners": []},
    ]
    sentinel = measure(
        write_state(tmp_path / "sentinel.jsonl.gz", sentinel_records),
        [],
        rich_defs,
        bot_teams=(1,),
        enemy_teams=(9,),
    )
    assert sentinel["fighter_exchange_pct"] == 100.0
    assert sentinel["army_arrived_30s"] == 0.0


def test_delayed_damage_flush_does_not_restore_attribution_after_transfer_or_id_reuse(tmp_path):
    rich_defs = _rich_defs()
    names = {str(index): name for index, name in enumerate(rich_defs)}
    ids = {name: int(index) for index, name in names.items()}
    header = {
        "t": "header",
        "v": 8,
        "damage_frames": 30,
        "unitdefs": names,
        "static": [],
        "builders": [ids["armcom"], ids["corcom"]],
    }
    transfer_records = [
        header,
        {"t": "created", "f": 0, "u": 2, "d": ids["armpw"], "team": 1, "x": 2000, "z": 2000},
        {"t": "finished", "f": 0, "u": 2, "d": ids["armpw"], "team": 1, "x": 2000, "z": 2000},
        {"t": "created", "f": 0, "u": 50, "d": ids["corak"], "team": 9, "x": 2020, "z": 2000},
        {"t": "finished", "f": 0, "u": 50, "d": ids["corak"], "team": 9, "x": 2020, "z": 2000},
        {
            "t": "hit",
            "f": 580,
            "u": 50,
            "d": ids["corak"],
            "team": 9,
            "x": 2020,
            "z": 2000,
            "by": 2,
            "by_team": 1,
        },
        {"t": "given", "f": 590, "u": 50, "d": ids["corak"], "team": 1, "from": 9},
        {
            "t": "dmg",
            "f": 600,
            "rows": [[50, ids["corak"], 9, 2, ids["armpw"], 1, 1, 20.0, 0.0]],
        },
        {
            "t": "destroyed",
            "f": 620,
            "u": 50,
            "d": ids["corak"],
            "team": 1,
            "x": 2020,
            "z": 2000,
            "built": True,
            "by_team": -1,
            "weapon": -8,
        },
        {"t": "end", "f": 2000, "reason": "shutdown", "winners": []},
    ]
    transfer = measure(
        write_state(tmp_path / "delayed_damage_transfer.jsonl.gz", transfer_records),
        [],
        rich_defs,
        bot_teams=(1,),
        enemy_teams=(9,),
    )
    assert transfer["fighter_exchange_pct"] is None


def test_multiseat_army_problems_army_commander_and_stock_ai_exemption():
    both_ok = events.GameEvents(
        source="events",
        paths=[],
        events=[
            events.make("start", team=1, options={"army_control": "general"}),
            events.make("army_control", team=1, mode="general"),
            events.make("start", team=2, options={"army_control": "general"}),
            events.make("army_control", team=2, mode="general"),
        ],
    )
    assert army_commander(both_ok) == "general"
    assert army_problems(both_ok, {"army_control": "general"}, teams={1, 2}) == []

    missing_team2 = events.GameEvents(
        source="events",
        paths=[],
        events=[
            events.make("start", team=1, options={"army_control": "general"}),
            events.make("army_control", team=1, mode="general"),
            events.make("start", team=2, options={"army_control": "general"}),
        ],
    )
    problems = army_problems(missing_team2, {"army_control": "general"}, teams={1, 2})
    assert len(problems) == 1 and problems[0].startswith("team 2:")

    disagreeing = events.GameEvents(
        source="events",
        paths=[],
        events=[
            events.make("start", team=1, options={"army_control": "general"}),
            events.make("army_control", team=1, mode="general"),
            events.make("start", team=2, options={"army_control": "barb"}),
        ],
    )
    disagree_problems = army_problems(disagreeing, {}, teams={1, 2})
    assert len(disagree_problems) == 1 and "disagreed" in disagree_problems[0]

    empty = events.GameEvents(source="engine log", paths=[], events=[])
    assert army_commander(empty) == scenario_events.BARB_CONTROL
    assert army_problems(empty, {}, teams={1, 2}, ai="BARb") == []
    reason8_empty = army_problems(empty, {}, teams={1, 2}, ai="Reason8")
    assert len(reason8_empty) == 2 and all("no records" in problem for problem in reason8_empty)

    reason8_result = with_army_check({"ok": True, "ai": "Reason8", "options": {}}, empty, teams={0})
    assert not reason8_result["ok"] and "no records" in reason8_result["army_problems"][0]
    barb_result = with_army_check({"ok": True, "ai": "BARb", "options": {}}, empty, teams={0})
    assert barb_result["ok"] and barb_result["army_problems"] == []


def unified_records(
    *extra: events.Event, options: dict[str, str] | None = None
) -> events.GameEvents:
    """The records of a seat whose build had the army's general too."""
    start = {"army_control": "general", "unified_player": "auto"} if options is None else options
    lines = [
        events.make("start", team=1, options=start),
        events.make("unified_model", team=1, tag="unified_player_v1"),
        events.make("unified_decision", team=1, action="MOVE", decision_ms=4.25),
        *extra,
        events.make("unified_times", team=1, decisions=1, max_ms=7.5),
    ]
    return events.GameEvents(source="events", paths=[], events=lines)


def test_the_unified_player_has_the_army_whatever_the_builds_default_is():
    played = unified_records()
    assert army_commander(played) == scenario_events.UNIFIED_CONTROL == "unified"
    for options in ({}, {"unified_player": "auto"}):
        assert army_problems(played, options, teams={1}) == []
    explicit_on = unified_records(options={"army_control": "general", "unified_player": "on"})
    assert army_problems(explicit_on, {"unified_player": "on"}, teams={1}) == []
    assert general_decisions(played.events, frozenset({1})) == 0


def test_a_game_of_another_controller_than_the_unified_player_is_refused():
    (problem,) = army_problems(unified_records(), {"army_control": "general"}, teams={1})
    assert "army_control=general was asked for, the records show unified" in problem
    (problem,) = army_problems(
        unified_records(options={"army_control": "barb", "unified_player": "off"}),
        {"unified_player": "off"},
        teams={1},
    )
    assert "unified_player=off was asked for, the records show unified" in problem
    (problem,) = army_problems(
        unified_records(options={"army_control": "barb", "unified_player": "off"}),
        {},
        teams={1},
    )
    assert "unified_player=off was asked for, the records show unified" in problem
    (problem,) = army_problems(unified_records(), {"unified_player": "off"}, teams={1})
    assert "unified_player=off was asked for, start record shows auto" in problem
    general = events.make("army_control", team=1, mode="general")
    (problem,) = army_problems(unified_records(general), {}, teams={1})
    assert "conflicting army_control records ['general', 'unified']" in problem

    options = {"army_control": "barb"}
    start = events.make("start", team=1, options=options)
    barb = events.GameEvents(source="events", paths=[], events=[start])
    (problem,) = army_problems(barb, {"unified_player": "on"}, teams={1})
    assert "unified_player=on was asked for, the records show barb" in problem
    failed = events.make("notice", team=1, code="unified_player_failed", text="no such file")
    barb.events.append(failed)
    assert army_problems(barb, {}, teams={1}) == ["no such file"]


def test_the_unified_players_times_count_among_the_slowest():
    one = frozenset({1})
    assert max_decision_ms(unified_records().events, one) == 7.5
    slow = events.make("unified_decision", team=1, action="STOP", decision_ms=61.0)
    assert max_decision_ms(unified_records(slow).events, one) == 61.0
    for damaged in (True, float("nan"), "61", None):
        record = events.make("unified_decision", team=1, action="STOP", decision_ms=damaged)
        assert max_decision_ms(unified_records(record).events, one) == 7.5


def test_the_governor_of_the_unified_player_writes_its_mode_twice():
    start, mode, *tallies = _governor_ok_events(1)
    barb, player = (dataclasses.replace(mode, control=who) for who in ("barb", "player"))
    records = [start, barb, player, *tallies]
    assert governor_ok(records, frozenset({1}), expected_mode="defer") == 1.0
    assert governor_ok([player, *records], frozenset({1}), expected_mode="defer") == 0.0


def test_state_problems_checks_missing_truncated_bulk_and_short_exports(tmp_path):
    assert "missing" in state_problems(tmp_path / "absent.jsonl.gz", min_frame=100)[0]

    truncated_bulk = tmp_path / "truncated.jsonl.gz"
    with gzip.open(truncated_bulk, "wt", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"t": "end", "f": 3600, "reason": "shutdown", "winners": []}) + "\n"
        )
        handle.write('{"t":"p","f":3600,"units":[[1,')
    assert "incomplete or unreadable" in state_problems(truncated_bulk, min_frame=3599)[0]

    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps({"t": "end", "f": 3600, "reason": "shutdown", "winners": []}) + "\n",
        encoding="utf-8",
    )
    assert state_problems(good, min_frame=3599) == []
    assert "before frame" in state_problems(good, min_frame=3601)[0]


def test_general_decisions_max_ms_and_events_completeness():
    null_times = [
        events.make("start", team=1, options={"army_control": "general"}),
        events.make("general_decision", team=1),
        events.make("general_times", team=1, decisions=None),
    ]
    assert general_decisions(null_times, frozenset({1})) is None

    for bad_decisions in (None, -1, 1.5, True):
        bad_minutes = [
            events.make("start", team=1, options={"army_control": "general"}),
            events.make("general_minute", frame=1800, team=1, minute=1, decisions=3),
            events.make("general_minute", frame=3600, team=1, minute=2, decisions=bad_decisions),
        ]
        assert general_decisions(bad_minutes, frozenset({1})) is None

    complete = events.GameEvents(source="events", paths=[], events=[])
    assert events_are_complete(complete)
    with_unknown = events.GameEvents(
        source="events", paths=[], events=[], unknown_kinds=Counter({"future_kind": 1})
    )
    assert not events_are_complete(with_unknown)

    mixed = [
        events.make("general_decision", frame=100, team=-1, ms=999.0),
        events.make("general_times", frame=3600, team=-1, decisions=1, max_ms=888.0),
        events.make("general_decision", frame=200, team=1, ms=12.4),
    ]
    assert max_decision_ms(mixed, frozenset({1})) == 12.4
    assert max_decision_ms([mixed[0]], frozenset({1})) is None


def test_measure_specs_units_guides_and_builder_build_power():
    assert "commander_min_health" not in MEASURES
    for name, spec in MEASURE_SPECS.items():
        assert spec.unit, f"{name} missing unit"
        assert spec.guide, f"{name} missing guide"
        assert spec.meaning, f"{name} missing meaning"
    assert MEASURE_SPECS["build_power_per_metal_s"].unit == "BP per metal/s"
    assert MEASURE_SPECS["build_power_per_metal_s"].guide == "reference: 40-60 in 8v8"
    assert MEASURE_SPECS["army_arrived_30s"].guide == ">0 local gain, <0 drop"
    assert MEASURE_SPECS["general_decisions"].unit == "decisions"

    defs = _rich_defs()
    assert builder_build_power(defs["armcom"]) == 250.0
    assert builder_build_power(defs["armnanotc"]) == 150.0
    assert builder_build_power(defs["armlab"]) == 0.0
    assert builder_build_power(defs["armrectr"]) == 0.0


def test_is_combat_fighter_includes_armed_scouts_and_excludes_unarmed_units():
    armed_scout = UnitDef(
        "armflea",
        {
            "metalcost": 21,
            "maxvelocity": 4.4,
            "weapons": [{"def": "laser"}],
            "customparams": {"unitgroup": "weapon"},
        },
    )
    unarmed_scout = UnitDef(
        "armpeep",
        {
            "metalcost": 50,
            "canfly": True,
            "maxvelocity": 13.0,
            "customparams": {"unitgroup": "util"},
        },
    )
    transport = UnitDef(
        "armatlas",
        {
            "metalcost": 70,
            "canfly": True,
            "transportcapacity": 1,
            "customparams": {"unitgroup": "util"},
        },
    )
    assert is_combat_fighter(armed_scout)
    assert not is_combat_fighter(unarmed_scout)
    assert not is_combat_fighter(transport)


def test_spread_text_health_checks_outcome_and_general_decisions_visibility():
    healthy = dict.fromkeys(MEASURES, 0.0) | {
        "fighter_exchange_pct": 58.0,
        "army_arrived_30s": -1055.0,  # M2: negative arrival is NOT a hard-health failure
        "build_power_per_metal_s": 120.0,  # M1: high BP ratio is NOT a hard-health failure
        "extractors_lost": 5.0,
        "extractors_end": 7.0,
        "commander_lost": 0.0,
        "commander_health": 84.0,
        "enemy_commander_lost": 1.0,
        "fighting_army_metal_end": 1450.0,
        "governor_ok": 1.0,
        "max_decision_ms": 14.5,
        "general_decisions": 60.0,
        "first_threat_s": None,
        "first_answer_s": None,
        "first_send_s": None,
    }
    context = StartContext(
        minutes=5.0,
        bot_seats=1,
        bot_fighting_metal=1200,
        bot_build_power=700,
        bot_extractors=4,
        enemy_fighting_metal=1100,
        enemy_has_commander=True,
    )
    clean_table = spread([{"ok": True, "measures": healthy}])
    clean_text = spread_text(
        clean_table,
        played_games=1,
        ok_games=1,
        general_requested=True,
        start_context=context,
    )
    assert clean_text.startswith(
        "Health checks: all clear (governor pass 1/1; latency worst 14.5 ms <= 50 ms)\n"
    )
    assert (
        "Outcome: extractors lost 5 (start 4, end 7); bot com survived (min 84% HP); "
        "enemy com killed (1/game); fighter trade 58%; fighting army 1,200 -> 1,450 metal"
    ) in clean_text
    assert "5/4" not in clean_text
    assert "general_decisions" in clean_text
    assert "first_threat_s" not in clean_text

    # Minor 6: When bot starts without a commander, never print "bot com survived".
    no_com_context = StartContext(
        minutes=5.0,
        bot_seats=1,
        bot_fighting_metal=1200,
        bot_build_power=700,
        bot_extractors=4,
        enemy_fighting_metal=1100,
        enemy_has_commander=False,
        bot_has_commander=False,
    )
    no_com_text = spread_text(clean_table, played_games=1, ok_games=1, start_context=no_com_context)
    assert "bot com survived" not in no_com_text
    assert "enemy com killed" not in no_com_text

    # H1: Failed games must NEVER print "all clear", even if the passing game cleared all checks.
    with_failure = spread_text(
        clean_table,
        played_games=2,
        ok_games=1,
        general_requested=True,
        start_context=context,
    )
    assert "all clear" not in with_failure
    assert "Health checks: 1/2 failed; governor pass 1/1; latency worst 14.5 ms <= 50 ms" in (
        with_failure
    )

    # H1: Partial health-check coverage (< ok_games) must NEVER print "all clear".
    partial_table = spread(
        [
            {"ok": True, "measures": healthy},
            {"ok": True, "measures": healthy | {"governor_ok": None, "max_decision_ms": None}},
        ]
    )
    partial_text = spread_text(partial_table, played_games=2, ok_games=2)
    assert "all clear" not in partial_text
    assert "governor partial 1/2" in partial_text
    assert "latency partial 1/2" in partial_text

    # M3 + H1: When command_budget is off/count (governor_ok is None), never print "all clear".
    no_gov_table = spread([{"ok": True, "measures": healthy | {"governor_ok": None}}])
    no_gov_text = spread_text(no_gov_table, played_games=1, ok_games=1)
    assert "all clear" not in no_gov_text
    assert "governor limits not enforced / unavailable" in no_gov_text

    # Failing governor and latency print explicit FAILED reasons.
    failing_table = spread(
        [
            {
                "ok": True,
                "measures": healthy
                | {"governor_ok": 0.0, "max_decision_ms": 64.2, "commander_lost": 1.0},
            }
        ]
    )
    failing_text = spread_text(failing_table, played_games=1, ok_games=1)
    assert "all clear" not in failing_text
    assert "governor FAILED (min 0, mean 0)" in failing_text
    assert "latency FAILED (worst 64.2 ms > 50 ms)" in failing_text
    assert "bot com lost (1/game)" in failing_text

    # M7: general_requested=True with general_decisions games==0 stays visible with note.
    broken_events_table = spread([{"ok": True, "measures": healthy | {"general_decisions": None}}])
    general_broken_text = spread_text(
        broken_events_table, played_games=1, ok_games=1, general_requested=True
    )
    assert "general_decisions" in general_broken_text
    assert "(event data incomplete)" in general_broken_text
    non_general_text = spread_text(
        broken_events_table, played_games=1, ok_games=1, general_requested=False
    )
    assert "general_decisions" not in non_general_text

    # Empty and sparse custom tables render safely without "all clear".
    assert spread_text({}) == "No measures to display."
    sparse_text = spread_text({"custom_metric": {"games": 1, "mean": 2.5}})
    assert "all clear" not in sparse_text
    assert "custom_metric" in sparse_text
    assert len(scenario_report._HEALTH_CHECKS) == 2
    assert scenario_measure.MEASURES is MEASURES
