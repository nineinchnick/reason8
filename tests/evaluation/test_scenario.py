"""Tests for `reason8 eval scenario` (no engine needed)."""

import argparse
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from reason8.bot import events
from reason8.evaluation import games, scenario, scenario_compare, scenario_layout
from reason8.evaluation.scenario import (
    BOT_TEAM,
    ENEMY_TEAM,
    MEASURES,
    ResolvedSeats,
    ScenarioError,
    measure,
    orders_setting,
    parse_scenario,
    resolve_seats,
    scenario_script,
    spread,
    unit_loadout,
)
from reason8.game.maps import Layout, SpawnPoint, decode_option
from reason8.game.unitdefs import UnitDef, game_unit_defs
from reason8.headless import run as headless_run
from tests.evaluation.test_games import install_fake_ai
from tests.openings.test_contact import write_state

TEXT = """
description = "Two raiders at one extractor"
map = "Some Map 1.0"
minutes = 2
layout = "1v1"

[bot]
side = "Armada"
start = [1000, 2000]
units = [["armcom", 1000, 2000], ["armmex", 1200, 2200], ["armpw", 1040, 2000]]

[enemy]
side = "Cortex"
start = [5000, 6000]
units = [["corak", 4000, 4000], ["CORAK", 4040, 4000]]

[[enemy.orders]]
second = 10
order = "fight"
path = [[1200, 2200], [1000, 2000]]

[[enemy.orders]]
second = 60.5
order = "move"
path = [[5000, 6000]]
"""

WEAPON = {"weapons": [{"name": "laser"}]}
UNIT_DEFS = {
    "armcom": UnitDef(
        "armcom",
        {
            "speed": 40,
            "metalcost": 2700,
            "energycost": 26000,
            "workertime": 300,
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
    "armmex": UnitDef("armmex", {"metalcost": 50, "energycost": 500, "extractsmetal": 0.001}),
    "armrad": UnitDef("armrad", {"metalcost": 60, "energycost": 630}),
    "armck": UnitDef(
        "armck",
        {"speed": 40, "builder": True, "workertime": 80, "metalcost": 110, "energycost": 1600},
    ),
    "armpw": UnitDef("armpw", {"speed": 80, "metalcost": 54, "energycost": 900, **WEAPON}),
    "corak": UnitDef("corak", {"speed": 80, "metalcost": 43, "energycost": 820, **WEAPON}),
}
#: The state header's unit types: 1 and 2 cannot move, 0 and 3 build.
UNIT_NAMES = {"0": "armcom", "1": "armmex", "2": "armrad", "3": "armck", "4": "armpw", "5": "corak"}
DEF_IDS = {name: int(number) for number, name in UNIT_NAMES.items()}


def test_every_scenario_of_the_repo_parses():
    files = sorted(scenario.SCENARIO_DIR.glob("*.toml"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "track b" not in text.lower(), f"{path.name} contains internal Track B label"
        parsed = parse_scenario(path.stem, text)
        assert parsed.enemy.orders, path.name
        assert parsed is not None and scenario.load_scenario(path.stem.replace("_", "-")) == parsed
        if parsed.layout == scenario.LAYOUT_8V8 and len(parsed.bot_teams) == 1:
            assert dict(parsed.ai_options).get("share_builders") == "off", (
                f"{path.name} must disable share_builders on single-seat 8v8 drills"
            )


def test_no_8v8_scenario_starts_with_enemy_in_bot_sight_or_radar():
    """Enemy groups in 8v8 drills must start outside bot sight and radar ranges."""
    min_starting_separation_elmos = 650.0
    bar_dir = Path(os.environ.get("REASON8_DATA_DIR", "data")) / "bar"
    unit_defs = None
    if bar_dir.is_dir():
        try:
            unit_defs = game_unit_defs(bar_dir, "Beyond All Reason test-32018-ad135b9")
        except OSError, SystemExit:
            unit_defs = None

    eight_v_eight_count = 0
    for name in scenario.scenario_names():
        parsed = scenario.load_scenario(name)
        if parsed.layout != scenario.LAYOUT_8V8:
            continue
        eight_v_eight_count += 1
        for bot_team in parsed.bot_teams:
            for bot_name, bot_x, bot_z in bot_team.units:
                for enemy_name, enemy_x, enemy_z in parsed.enemy.units:
                    distance = math.hypot(bot_x - enemy_x, bot_z - enemy_z)
                    assert distance > min_starting_separation_elmos, (
                        f"{name}: {enemy_name} at ({enemy_x}, {enemy_z}) starts {distance:.1f} "
                        f"elmos from bot {bot_name} at ({bot_x}, {bot_z})"
                    )
                    if unit_defs is None:
                        continue
                    bot_def = unit_defs[bot_name]
                    enemy_def = unit_defs[enemy_name]
                    sight = bot_def.number("sightdistance")
                    if enemy_def.fields.get("canfly"):
                        sight = max(sight, bot_def.number("airsightdistance"))
                    assert distance > sight, (
                        f"{name}: {enemy_name} starts inside {bot_name} sight "
                        f"({distance:.1f} <= {sight:.1f})"
                    )
                    radar = bot_def.number("radardistance")
                    assert distance > radar, (
                        f"{name}: {enemy_name} starts inside {bot_name} radar "
                        f"({distance:.1f} <= {radar:.1f})"
                    )
    assert eight_v_eight_count == 13


def test_parse_scenario():
    parsed = parse_scenario("two-raiders", TEXT)
    assert (parsed.map_name, parsed.minutes, parsed.frames) == ("Some Map 1.0", 2.0, 3600)
    assert parsed.bot.side == "Armada" and parsed.bot.start == (1000.0, 2000.0)
    assert parsed.enemy.units == (("corak", 4000.0, 4000.0), ("corak", 4040.0, 4000.0))
    assert [(order.second, order.kind, order.x, order.queued) for order in parsed.enemy.orders] == [
        (10.0, "fight", 1200.0, False),
        (10.0, "fight", 1000.0, True),
        (60.5, "move", 5000.0, False),
    ]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('map = "Some Map 1.0"', "", "map"),
        ("minutes = 2", "minutes = 0", "minutes"),
        ('side = "Cortex"', 'side = "Raptors"', "enemy.side"),
        ("start = [1000, 2000]", "start = [1000]", "bot.start"),
        ('["armpw", 1040, 2000]', '["armpw", 1040]', "bot.units"),
        ('order = "fight"', 'order = "dance"', "enemy.orders"),
        ("second = 10", "second = 1.5", "second must be a number of at least 2"),
        ("second = 60.5", "second = 120", "after the game's end"),
        ("path = [[5000, 6000]]", "path = []", "path"),
        ("[bot]", "[robot]", "unknown keys robot"),
        ("minutes = 2", "minutes = ", "Invalid value"),
        ("minutes = 2", "minutes = true", "minutes"),
        ("minutes = 2", "minutes = nan", "minutes"),
        ("minutes = 2", "minutes = inf", "minutes"),
        ("start = [1000, 2000]", "start = [true, 2000]", "bot.start"),
        ("start = [1000, 2000]", "start = [nan, 2000]", "bot.start"),
        ("start = [1000, 2000]", "start = [inf, 2000]", "bot.start"),
        ('["armpw", 1040, 2000]', '["armpw", false, 2000]', "bot.units"),
        ('["armpw", 1040, 2000]', '["armpw", inf, 2000]', "bot.units"),
        ("second = 10", "second = true", "second must be a number"),
        ("second = 10", "second = nan", "second must be a number"),
        ("second = 10", "second = inf", "second must be a number"),
        ("path = [[5000, 6000]]", "path = [[false, 6000]]", "enemy.orders path"),
        ("path = [[5000, 6000]]", "path = [[nan, 6000]]", "enemy.orders path"),
    ],
)
def test_a_scenario_that_cannot_be_played_says_why(old, new, message):
    assert old in TEXT
    with pytest.raises(ScenarioError, match=re.escape(message)):
        parse_scenario("broken", TEXT.replace(old, new))


def test_the_bot_gets_no_orders():
    text = TEXT.replace("[[enemy.orders]]", "[[bot.orders]]", 1)
    with pytest.raises(ScenarioError, match="the bot gives its own orders"):
        parse_scenario("broken", text)


def test_unknown_unit_types_stop_the_run():
    parsed = parse_scenario("two-raiders", TEXT)
    scenario.check_units(parsed, UNIT_DEFS)
    with pytest.raises(SystemExit, match="no unit type armmex, armpw"):
        scenario.check_units(parsed, {name: UNIT_DEFS[name] for name in ("armcom", "corak")})


def test_script_carries_the_units_as_the_games_loadout():
    parsed = parse_scenario("two-raiders", TEXT)
    script = scenario_script(
        parsed, game="Game 1", ai="Reason8", seed=7, options={"army_control": "threats"}
    )
    assert "MapName=Some Map 1.0;" in script and "GameType=Game 1;" in script
    assert "FixedRNGSeed=7;" in script
    assert "[TEAM0] { Side=Armada; Handicap=0; AllyTeam=0; TeamLeader=0; StartPosX=1000;" in script
    assert "[TEAM1] { Side=Cortex; Handicap=0; AllyTeam=1; TeamLeader=0; StartPosX=5000;" in script
    assert "ShortName=Reason8; Team=0; [OPTIONS] { army_control=threats; } }" in script
    assert "ShortName=NullAI; Version=0.1; Team=1; }" in script
    assert "debugcommands=1:cheat 1|2:godmode 3|3600:quitforce;" in script
    # the game reads the option as base64url(zlib(json)), one unit per entry
    encoded = re.search(r"scenariooptions=([A-Za-z0-9_-]+);", script)[1]
    loadout = decode_option(encoded)["unitloadout"]
    assert loadout == unit_loadout(parsed)
    assert loadout[1] == {"name": "armmex", "x": 1200.0, "y": 0, "z": 2200.0, "rot": 0, "team": 0}
    assert [unit["team"] for unit in loadout] == [BOT_TEAM] * 3 + [ENEMY_TEAM] * 2
    # the speed the run adds goes into the same section
    assert "MaxSpeed=100;" in headless_run.with_speed(script, 100)


def test_orders_setting_encodes_frames_and_queued_waypoints():
    parsed = parse_scenario("two-raiders", TEXT)
    setting = orders_setting(parsed)
    assert setting == "300,1,fight,1200,2200,0|300,1,fight,1000,2000,1|1815,1,move,5000,6000,0"
    # the pattern of readOrders() in the widget, as a regular expression
    for part in setting.split("|"):
        assert re.fullmatch(r"\d+,\d+,[a-z]+,-?[\d.]+,-?[\d.]+,[01]", part)


@pytest.mark.skipif(shutil.which("lua5.1") is None, reason="widget tests require lua5.1")
@pytest.mark.parametrize("command", scenario.ORDER_KINDS)
def test_widget_issues_each_waypoint_to_the_enemy_at_its_frame(command):
    parsed = parse_scenario("two-raiders", TEXT.replace('order = "fight"', f'order = "{command}"'))
    result = subprocess.run(
        [
            "lua5.1",
            Path(__file__).with_name("scenario_orders.lua"),
            scenario.ORDERS_WIDGET,
            scenario.ORDERS_SETTING,
            orders_setting(parsed),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    assert result.stdout.splitlines() == [
        f"300 12,17 {command} 1200,42,2200",
        f"300 12,17 {command} 1000,42,2000 shift",
        "1815 12,17 move 5000,42,6000",
    ]


def finished(frame, team, name, unit):
    return {
        "t": "finished",
        "f": frame,
        "u": unit,
        "d": DEF_IDS[name],
        "team": team,
        "x": 0,
        "z": 0,
    }


def destroyed(frame, team, name, built=True, **extra):
    return {
        "t": "destroyed",
        "f": frame,
        "u": frame,
        "d": DEF_IDS[name],
        "team": team,
        "x": 0,
        "z": 0,
        "built": built,
        "by_team": 1 - team,
        "by": 1,
        **extra,
    }


def damage(frame, *rows):
    return {
        "t": "dmg",
        "f": frame,
        "rows": [
            [10, DEF_IDS[victim], team, 20, DEF_IDS[attacker], by_team, 1, amount, 0.0]
            for victim, team, attacker, by_team, amount in rows
        ],
    }


def resources(frame, income):
    return {
        "t": "r",
        "f": frame,
        "wind": 3.0,
        "teams": [[BOT_TEAM, 100, 1000, income, 5], [ENEMY_TEAM, 0, 1000, 0, 0]],
    }


def state(tmp_path, records):
    header = {
        "t": "header",
        "v": 8,
        "unitdefs": UNIT_NAMES,
        "static": [1, 2],
        "builders": [0, 3],
    }
    return write_state(tmp_path / "state.jsonl.gz", [header, *records])


def test_measure(tmp_path):
    path = state(
        tmp_path,
        [
            finished(0, BOT_TEAM, "armcom", unit=5),
            finished(0, BOT_TEAM, "armmex", unit=700),
            finished(0, BOT_TEAM, "armmex", unit=2),
            finished(0, ENEMY_TEAM, "armmex", unit=3),  # not the bot's
            resources(30, 12.0),
            {"t": "p", "f": 900, "units": [[5, 0, 0, 62.5], [9, 0, 0, 10]]},
            {"t": "p", "f": 930, "units": [[5, 0, 0, 80]]},
            {"t": "radar", "f": 450, "u": 30, "ally": BOT_TEAM, "in": True, "x": 0, "z": 0},
            {"t": "los", "f": 300, "u": 5, "ally": ENEMY_TEAM, "in": True, "x": 0, "z": 0},
            {"t": "los", "f": 600, "u": 30, "ally": BOT_TEAM, "in": True, "x": 0, "z": 0},
            # the commander shoots first, an army unit later; the enemy hits an extractor
            damage(630, ("corak", ENEMY_TEAM, "armcom", BOT_TEAM, 40.0)),
            damage(
                660,
                ("armmex", BOT_TEAM, "corak", ENEMY_TEAM, 100.0),
                ("corak", ENEMY_TEAM, "armpw", BOT_TEAM, 25.5),
                ("armpw", BOT_TEAM, "armpw", BOT_TEAM, 3.0),  # its own side's: not counted
            ),
            destroyed(700, BOT_TEAM, "armmex"),
            destroyed(710, BOT_TEAM, "armmex", built=False),  # not finished: not counted
            destroyed(720, BOT_TEAM, "armrad"),
            destroyed(730, BOT_TEAM, "armck"),
            destroyed(740, BOT_TEAM, "armpw"),
            destroyed(750, BOT_TEAM, "armmex", reclaimed=True),  # taken down by its owner
            destroyed(800, ENEMY_TEAM, "corak"),
            destroyed(810, ENEMY_TEAM, "corak"),
            resources(3600, 4.25),
        ],
    )
    records = [
        events.make("threat_begins", frame=640, team=0, threat=1, threat_kind="economy"),
        events.make("threat_begins", frame=900, team=0, threat=2, threat_kind="sighted"),
        events.make("answer_given", frame=660, team=0, threat=2, answer="in_place", units=[1]),
        events.make("answer_given", frame=1200, team=0, threat=2, answer="send", units=[7]),
        events.make("answer_given", frame=690, team=0, threat=1, answer="send", units=[1, 2, 3]),
    ]
    measures = measure(path, records, UNIT_DEFS)
    assert list(measures) == list(MEASURES)
    assert measures == {
        "extractors_lost": 1,
        "extractors_end": 1,
        "extractors_mean": round((2 * 700 + 2900) / 3600, 2),
        "structures_lost": 2,
        "fighters_lost": 1,
        "builders_lost": 1,
        "commander_lost": 0,
        "commander_health": 62.5,
        "enemy_commander_lost": 0.0,
        "lost_value": round(50 + 500 / 60 + 60 + 630 / 60 + 110 + 1600 / 60 + 54 + 900 / 60, 1),
        "enemy_killed": 2,
        "killed_value": round(2 * (43 + 820 / 60), 1),
        "fighter_exchange_pct": round(100.0 * (2 * 43) / (2 * 43 + 54), 1),
        "army_arrived_30s": 0.0,
        "damage_dealt": 65.5,
        "damage_taken": 100.0,
        "metal_income": 4.25,
        "fighting_army_metal_end": 0.0,
        "build_power_per_metal_s": round(300 / 4.25, 1),
        "governor_ok": None,
        "max_decision_ms": None,
        "general_decisions": None,
        "seen_s": 15.0,
        "first_hurt_s": 22.0,
        "first_loss_s": 23.3,
        "fighters_hit_s": 22.0,
        "threats": 2,
        "first_threat_s": 21.3,
        "answers": 3,
        "first_answer_s": 22.0,
        "sends": 2,
        "first_send_s": 23.0,
        "units_sent": 3,
    }


def test_measure_of_a_game_where_nothing_happened(tmp_path):
    measures = measure(state(tmp_path, [resources(3600, 9.0)]), [], UNIT_DEFS)
    assert measures["metal_income"] == 9.0
    assert measures["extractors_lost"] == 0 and measures["threats"] == 0
    assert measures["extractors_end"] == 0 and measures["extractors_mean"] == 0
    for name in ("seen_s", "first_hurt_s", "first_loss_s", "fighters_hit_s", "first_send_s"):
        assert measures[name] is None
    assert measures["commander_health"] is None


@pytest.fixture
def scenario_args(tmp_path, monkeypatch):
    engine = tmp_path / "engine" / "recoil_test"
    for ai in ("Reason8", "Other", "NullAI"):
        folder = install_fake_ai(engine, ai).parent
        (folder / "libSkirmishAI.so").write_text(ai)
    (engine / "spring-headless").write_text("engine")
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps/some_map_1.0.sd7").write_text("map")
    package = tmp_path / "game.sdp"
    package.write_text("game")
    monkeypatch.setattr(games, "find_game_package", lambda data_dir, game: package)
    monkeypatch.setattr(headless_run, "play", launch_game)
    parser = argparse.ArgumentParser()
    scenario.add_arguments(parser)
    return parser.parse_args(
        [
            "raid",
            "--data-dir",
            str(tmp_path),
            "--game",
            "Game 1",
            "--seeds",
            "1",
            "--out",
            str(tmp_path / "out"),
            "--free-memory",
            "0",
        ]
    )


def launch_game(args):
    run = Path(args.run_dir)
    run.mkdir()
    (run / "infolog.txt").write_text(
        "[GodModeAction] god-mode enabled (all teams)\n" + "[R8] scenario order: given\n" * 3
    )
    event_dir = run / events.DIRECTORY
    event_dir.mkdir(parents=True, exist_ok=True)
    events.write_file(
        event_dir / "2026-12-29_00-00-00_1_Reason8.jsonl",
        [
            events.make("file", frame=-1, team=-1, ai=-1, short_name="Reason8"),
            events.make("start", frame=0, team=BOT_TEAM, ai=0, options={"army_control": "barb"}),
        ],
    )
    end = {"t": "end", "f": 3600, "reason": "shutdown", "winners": []}
    Path(args.out).write_bytes(gzip.decompress(state(run, [end]).read_bytes()))
    return {"exit_code": 0, "timed_out": False, "frames": 3600}


def test_a_game_played_before_is_not_played_again_but_can_be_measured_again(
    scenario_args, monkeypatch
):
    args = scenario_args
    parsed = parse_scenario("raid", TEXT)
    assert not scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    monkeypatch.setattr(headless_run, "play", lambda args: pytest.fail("unexpected launch"))
    state(
        args.out / "001-1",
        [
            destroyed(700, BOT_TEAM, "armmex"),
            {"t": "end", "f": 3600, "reason": "shutdown", "winners": []},
        ],
    )
    scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    assert scenario.collect(args.out)[0]["measures"]["extractors_lost"] == 0
    args.measure_again = True
    scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    again = scenario.collect(args.out)[0]
    assert again["measures"]["extractors_lost"] == 1 and list(again["measures"]) == list(MEASURES)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ("ai", "ai"),
        ("options", "options"),
        ("orders", "settings"),
        ("units", "script_sha256"),
        ("library", "content"),
        ("widget", "content"),
        ("timeout", "timeout"),
        ("legacy", "identity"),
    ],
)
def test_changed_inputs_stop_before_launch_or_remeasurement(
    scenario_args, change, field, monkeypatch
):
    args = scenario_args
    scenario.play_scenario(parse_scenario("raid", TEXT), args.out, args, UNIT_DEFS)
    path = args.out / "001-1" / scenario.RESULT_NAME
    text = TEXT
    match change:
        case "ai":
            args.ai = "Other"
        case "options":
            args.ai_option = ["army_control=threats"]
        case "orders":
            text = TEXT.replace("second = 10", "second = 11")
        case "units":
            text = TEXT.replace("1040", "1050")
        case "library":
            library = "engine/recoil_test/AI/Skirmish/Reason8/0.1/libSkirmishAI.so"
            (Path(args.data_dir) / library).write_text("new")
        case "widget":
            monkeypatch.setattr(scenario, "ORDERS_WIDGET", Path(args.data_dir) / "game.sdp")
        case "timeout":
            args.timeout += 1
        case "legacy":
            path.write_text("{}")
    before = path.read_bytes()
    args.seeds = "2,1"
    for args.measure_again in (False, True):
        with pytest.raises(SystemExit, match=field):
            scenario.play_scenario(parse_scenario("raid", text), args.out, args, UNIT_DEFS)
    assert path.read_bytes() == before
    assert not (args.out / "002-1").exists()


def test_shorter_run_selects_only_requested_games_for_spread_and_compare(scenario_args, capsys):
    args = scenario_args
    parsed = parse_scenario("raid", TEXT)
    args.seeds = "3"
    args.repeats = 2
    scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    args.seeds = "3,1"
    args.repeats = 1
    scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    assert [game["game"] for game in scenario.collect(args.out)] == ["003-1", "001-1"]
    assert (args.out / "002-2" / scenario.RESULT_NAME).exists()
    table = json.loads((args.out / scenario.SPREAD_NAME).read_text())
    assert table["extractors_lost"]["games"] == 2
    other = args.out.parent / "other"
    scenario.play_scenario(parsed, other, args, UNIT_DEFS)
    capsys.readouterr()
    scenario_compare.run(argparse.Namespace(first=args.out, second=other, games=10))
    assert "out: 2 games; other: 2 games" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("code", "failed"),
    [
        ("general_no_start_spots", True),
        ("army_unreadable", True),
        ("army_missing", True),
        ("army_control_unknown", True),
        ("army_off", False),
    ],
)
def test_a_game_without_the_army_controller_asked_for_fails(
    scenario_args, monkeypatch, capsys, code, failed
):
    notice = events.make("notice", team=0, code=code, text="the reason it gives")
    recorded = events.GameEvents(source="events", paths=[], events=[started("barb"), notice])
    monkeypatch.setattr(events, "load", lambda *_, **__: recorded)
    parsed = parse_scenario("two-raiders", TEXT)
    names = scenario.play_scenario(parsed, scenario_args.out, scenario_args, UNIT_DEFS)
    assert names == (["two-raiders 001-1"] if failed else [])
    assert ("army control: the reason it gives" in capsys.readouterr().out) == failed


def started(army_control):
    return events.make("start", team=0, options={"army_control": army_control})


GENERAL_PLAYS = events.make("army_control", team=0, mode="general")
MODEL_ANSWERS = events.make("model", team=0, role="army", name="army_v6")
NO_EVENT_FILE = events.make("notice", team=0, code="no_event_file", text="no event file")
EVENTS_WRITTEN = events.make("notice", team=0, code="event_file", text="events to a file")


@pytest.mark.parametrize(
    ("ai", "source", "options", "found", "problem"),
    [
        ("Reason8", "events", {}, [started("general"), GENERAL_PLAYS], None),
        (
            "Reason8",
            "events",
            {"army_control": "threats"},
            [started("threats"), MODEL_ANSWERS],
            None,
        ),
        ("Reason8", "events", {}, [started("barb")], None),
        ("Reason8", "events", {}, [started("")], None),
        ("Reason8", "events", {}, [started("general")], "army_control=general was asked for"),
        (
            "Reason8",
            "events",
            {"army_control": "threats"},
            [started("threats")],
            "the records show barb",
        ),
        (
            "Reason8",
            "events",
            {"army_control": "barb"},
            [GENERAL_PLAYS],
            "the records show general",
        ),
        # Reason8 with zero records and omitted army_control must fail instead of passing as BARb
        ("Reason8", "engine log", {}, [], "no records"),
        ("Reason8", "engine log", {"army_control": "general"}, [], "no records"),
        # stock BARb has no such option and writes no records
        ("BARb", "engine log", {}, [], None),
        ("BARb", "engine log", {"army_control": "general"}, [], "the records show barb"),
        # event_file=off: the engine log names the army model and nothing else that has the army
        (
            "Reason8",
            "engine log",
            {"army_control": "threats"},
            [NO_EVENT_FILE, MODEL_ANSWERS],
            None,
        ),
        ("Reason8", "engine log", {"army_control": "barb"}, [NO_EVENT_FILE], None),
        (
            "Reason8",
            "engine log",
            {"army_control": "general"},
            [NO_EVENT_FILE],
            "has no event file",
        ),
        ("Reason8", "engine log", {}, [NO_EVENT_FILE], "has no event file"),
        # the file was written and is gone
        ("Reason8", "engine log", {}, [EVENTS_WRITTEN], "has no event file"),
    ],
)
def test_the_records_must_show_that_the_controller_asked_for_had_the_army(
    ai, source, options, found, problem
):
    records = events.GameEvents(source=source, paths=[], events=found)
    problems = scenario.army_problems(records, options, ai=ai)
    assert len(problems) == (problem is not None)
    assert problem is None or problem in problems[0]


@pytest.mark.parametrize("use", ["resumed", "measured again", "compared"])
def test_a_game_saved_before_the_army_was_checked_is_checked_when_used(
    scenario_args, monkeypatch, capsys, use
):
    args = scenario_args
    args.ai_option = ["event_file=off", "army_control=general"]
    parsed = parse_scenario("raid", TEXT)
    monkeypatch.setattr(headless_run, "play", launch_game_without_event_file)
    scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    path = args.out / "001-1" / scenario.RESULT_NAME
    result = json.loads(path.read_text())
    assert not result["ok"] and result.pop("army_problems")
    path.write_text(json.dumps(result | {"ok": True}))
    monkeypatch.setattr(headless_run, "play", lambda args: pytest.fail("unexpected launch"))
    capsys.readouterr()

    if use == "compared":
        [collected] = scenario.collect(args.out)
        assert not collected["ok"] and "no event file" in collected["army_problems"][0]
        return
    args.measure_again = use == "measured again"
    assert scenario.play_scenario(parsed, args.out, args, UNIT_DEFS) == ["raid 001-1"]
    assert "army control: nothing shows" in capsys.readouterr().out
    assert json.loads((args.out / scenario.SPREAD_NAME).read_text())["threats"]["games"] == 0


def test_the_first_results_are_checked_without_the_ai_and_options_they_lack(tmp_path):
    run = tmp_path / "001-1" / "run"
    run.mkdir(parents=True)
    log = "Skirmish AI <Reason8-0.1>: Reason8 army: team 0: "
    (run / "infolog.txt").write_text(f"{log}no army model in reason8/army.r8army\n")
    result = {"scenario": "raid", "game": "001-1", "seed": 1, "run": {}, "ok": True}
    (run.parent / scenario.RESULT_NAME).write_text(json.dumps(result))
    [collected] = scenario.collect(tmp_path)
    assert not collected["ok"]
    assert collected["army_problems"] == ["no army model in reason8/army.r8army"]


def launch_game_without_event_file(args):
    played = launch_game(args)
    shutil.rmtree(Path(args.run_dir) / events.DIRECTORY, ignore_errors=True)
    with (Path(args.run_dir) / "infolog.txt").open("a") as log:
        log.write(
            "[f=-000001] Skirmish AI <Reason8-0.1>: Reason8 library: team 0: "
            "no event file (the AI option event_file)\n"
        )
    return played


def test_comparison_refuses_a_missing_selection_or_replaced_game(scenario_args):
    args = scenario_args
    scenario.play_scenario(parse_scenario("raid", TEXT), args.out, args, UNIT_DEFS)
    path = args.out / "001-1" / scenario.RESULT_NAME
    result = json.loads(path.read_text())
    result["identity"]["timeout"] += 1
    path.write_text(json.dumps(result))
    with pytest.raises(SystemExit, match="Changed inputs: timeout"):
        scenario.collect(args.out)
    (args.out / scenario.SELECTION_NAME).unlink()
    with pytest.raises(SystemExit, match="Missing .*selection.json"):
        scenario.collect(args.out)


def test_commander_lost(tmp_path):
    records = [
        finished(0, BOT_TEAM, "armcom", unit=900),
        {"t": "p", "f": 600, "units": [[900, 0, 0, 40]]},
        destroyed(900, BOT_TEAM, "armcom"),
    ]
    measures = measure(state(tmp_path, records), [], UNIT_DEFS)
    assert measures["commander_lost"] == 1 and measures["builders_lost"] == 1
    assert measures["commander_health"] == 0


def test_god_mode_and_orders_are_read_from_the_engine_log(tmp_path):
    log = tmp_path / "infolog.txt"
    log.write_text(
        "[f=0000030] [GodModeAction] god-mode enabled (all teams)\n"
        "[f=0000300] [R8] scenario order: frame 300, team 1, 8 units, fight to 5720, 6184\n"
        "[f=0000300] [R8] scenario order: frame 300, team 1, 8 units, fight to 1, 2, queued\n"
        "[f=0000900] [R8] scenario order: frame 900, team 1, 0 units, move to 1, 2\n",
        encoding="utf-8",
    )
    assert scenario.god_mode_on(log) and scenario.orders_given(log) == 2
    log.write_text(
        "[f=0000030] [GodModeAction] god-mode enabled (allied teams)\n", encoding="utf-8"
    )
    assert not scenario.god_mode_on(log) and scenario.orders_given(log) == 0


def test_wait_for_memory(monkeypatch):
    available = iter([3.0, 7.9, 8.5])
    monkeypatch.setattr(scenario, "available_gigabytes", lambda: next(available))
    said, slept = [], []
    scenario.wait_for_memory(8, log=lambda text, **_: said.append(text), sleep=slept.append)
    assert slept == [30, 30] and said == ["waiting: 3.0 GB of memory available, 8 wanted"]
    monkeypatch.setattr(scenario, "available_gigabytes", lambda: None)  # not known: no wait
    scenario.wait_for_memory(8, sleep=slept.append)
    assert len(slept) == 2


def test_all_names_every_scenario():
    assert "raid_on_extractors" in scenario.scenario_names()
    assert scenario.ALL not in scenario.scenario_names()


def test_spread_leaves_out_failed_games_and_missing_values():
    def result(ok, lost, send):
        measures = dict.fromkeys(MEASURES, 0) | {"extractors_lost": lost, "first_send_s": send}
        return {"ok": ok, "measures": measures}

    table = spread([result(True, 4, 30.0), result(True, 2, None), result(False, 0, 1.0)])
    assert table["extractors_lost"] == {"games": 2, "mean": 3.0, "sd": 1.41, "min": 2, "max": 4}
    assert table["first_send_s"] == {"games": 1, "mean": 30.0, "sd": None, "min": 30.0, "max": 30.0}
    rendered = scenario.spread_text(table)
    assert "Health checks:" in rendered
    assert "Outcome:" in rendered
    assert "unit" in rendered and "guide" in rendered and "meaning" in rendered
    assert "extractors_lost" in rendered
    assert "2        3    1.41        2        4" in rendered
    assert MEASURES["extractors_lost"] in rendered
    assert MEASURES["fighter_exchange_pct"] in rendered
    assert "50 = even, >50 favorable" in rendered


def test_play_scenario_parallel_jobs_and_memory_guard(scenario_args, monkeypatch):
    args = scenario_args
    parsed = parse_scenario("two-raiders", TEXT)
    out_dir = args.out
    # Pre-populate seed 1 so only seeds 2, 3, 4 trigger wait_for_memory.
    scenario.play_scenario(parsed, out_dir, args, UNIT_DEFS)
    memory_checks: list[float] = []
    monkeypatch.setattr(scenario, "wait_for_memory", lambda gb: memory_checks.append(gb))

    barrier = threading.Barrier(3, timeout=5)
    active = 0
    max_active = 0
    state_lock = threading.Lock()

    def fake_play_game(args):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            # Verify all 3 unplayed games run concurrently when jobs=3.
            barrier.wait()
            result = launch_game(args)
            result["timed_out"] = Path(args.target).parent.name == "003-1"
            return result
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(headless_run, "play", fake_play_game)
    args.jobs = 3
    args.seeds = "4"
    args.free_memory = 8
    failed = scenario.play_scenario(parsed, out_dir, args, UNIT_DEFS)
    assert failed == ["two-raiders 003-1"]
    assert max_active == 3
    assert memory_checks == [8, 8, 8]
    saved_spread = json.loads((out_dir / scenario.SPREAD_NAME).read_text(encoding="utf-8"))
    assert saved_spread["extractors_lost"]["games"] == 3


def test_scenario_cli_jobs_flag():
    parser = argparse.ArgumentParser()
    scenario.add_arguments(parser)
    args = parser.parse_args(
        [
            "raid_on_extractors",
            "--data-dir",
            "data/bar",
            "--game",
            "BAR",
            "--out",
            "out",
            "--jobs",
            "6",
            "--layout",
            "8v8",
        ]
    )
    assert args.jobs == 6 and args.layout == "8v8"


def _fake_8v8_layout() -> Layout:
    side0 = tuple(
        SpawnPoint(id=f"P{index + 1}", x=1000.0 + index * 200.0, z=1000.0, role="front")
        for index in range(8)
    )
    side1 = tuple(
        SpawnPoint(id=f"P{index + 9}", x=1000.0 + index * 200.0, z=9000.0, role="front")
        for index in range(8)
    )
    return Layout(team_count=2, players_per_team=8, sides=(side0, side1))


def test_layout_defaults_to_8v8():
    omitted_layout = TEXT.replace('layout = "1v1"\n', "")
    parsed = parse_scenario("default-8v8", omitted_layout)
    assert parsed.layout == "8v8"


def test_8v8_layout_script_loadout_and_orders():
    text = """
description = "8v8 raid"
map = "Some Map 1.0"
minutes = 4
layout = "8v8"

[ai_options]
command_budget = "defer"

[bot]
seat = 3
side = "Armada"
start = [1600, 1000]
units = [["armcom", 1600, 1000], ["armpw", 1650, 1050]]

[enemy]
seat = 11
side = "Cortex"
start = [1600, 9000]
units = [["corak", 1600, 5000]]

[[enemy.orders]]
second = 20
order = "fight"
path = [[1600, 1000]]
"""
    parsed = parse_scenario("raid-8v8", text)
    assert parsed.layout == "8v8"
    assert parsed.ai_options == (("command_budget", "defer"),)
    layout = _fake_8v8_layout()
    seats = resolve_seats(parsed, map_layout=layout)
    assert seats.bot_team_ids == (3,)
    assert seats.enemy_team == 11
    assert (seats.bot_ally_team, seats.enemy_ally_team) == (0, 1)

    script = scenario_script(
        parsed,
        game="Game 1",
        ai="Reason8",
        seed=5,
        options={"army_control": "general", "command_budget": "defer"},
        map_layout=layout,
    )
    for team_id in range(16):
        assert f"[TEAM{team_id}]" in script
        assert f"[AI{team_id}]" in script
    assert "[TEAM3] { Side=Armada; Handicap=0; AllyTeam=0; TeamLeader=0; StartPosX=1600;" in script
    assert "[TEAM11] { Side=Cortex; Handicap=0; AllyTeam=1; TeamLeader=0; StartPosX=1600;" in script
    assert "Name=Reason8-P4; ShortName=Reason8; Team=3; [OPTIONS]" in script
    assert "Name=Scripted; ShortName=NullAI; Version=0.1; Team=11;" in script
    assert "Name=Passive-P1; ShortName=NullAI; Version=0.1; Team=0;" in script
    assert script.count("ShortName=Reason8;") == 1
    assert script.count("ShortName=NullAI;") == 15

    encoded = re.search(r"scenariooptions=([A-Za-z0-9_-]+);", script)[1]
    loadout = decode_option(encoded)["unitloadout"]
    assert [unit["team"] for unit in loadout] == [3, 3, 11]
    assert orders_setting(parsed, seats) == "600,11,fight,1600,1000,0"


def test_8v8_inferred_seats_and_ally_team_one():
    text = """
description = "Ally 1 push"
map = "Some Map 1.0"
minutes = 5

[bot]
side = "Cortex"
start = [1810, 8990]
units = [["corak", 1810, 8990]]

[enemy]
side = "Armada"
start = [1820, 1010]
units = [["armcom", 1820, 1010]]

[[enemy.orders]]
second = 15
order = "fight"
path = [[1820, 1010]]
"""
    parsed = parse_scenario("ally1-push", text)
    seats = resolve_seats(parsed, map_layout=_fake_8v8_layout())
    assert seats.bot_team_ids == (12,)
    assert seats.enemy_team == 4
    assert (seats.bot_ally_team, seats.enemy_ally_team) == (1, 0)


def test_multiseat_bots_and_seat_inference_order():
    text = """
description = "Reversed bots ordering"
map = "Some Map 1.0"
minutes = 4

[[bots]]
side = "Armada"
start = [1400, 1000]
units = [["armpw", 1400, 1000]]

[[bots]]
seat = 2
side = "Armada"
start = [1400, 1000]
units = [["armcom", 1400, 1000]]

[enemy]
seat = 10
side = "Cortex"
start = [1400, 9000]
units = [["corak", 1400, 5000]]

[[enemy.orders]]
second = 10
order = "fight"
path = [[1400, 1000]]
"""
    parsed = parse_scenario("reversed-bots", text)
    seats = resolve_seats(parsed, map_layout=_fake_8v8_layout())
    assert seats.bot_team_ids == (1, 2)
    assert seats.enemy_team == 10
    assert (seats.bot_ally_team, seats.enemy_ally_team) == (0, 1)
    with pytest.raises(TypeError):
        ResolvedSeats((), 1, 0, 1, ())


def test_malformed_8v8_map_layouts_and_invalid_options_rejected():
    parsed = parse_scenario("default-8v8", TEXT.replace('layout = "1v1"\n', ""))
    side_nine = tuple(
        SpawnPoint(id=f"P{index + 1}", x=1000.0 + index * 200.0, z=1000.0, role="front")
        for index in range(9)
    )
    side_seven = tuple(
        SpawnPoint(id=f"P{index + 10}", x=1000.0 + index * 200.0, z=9000.0, role="front")
        for index in range(7)
    )
    unbalanced = Layout(team_count=2, players_per_team=8, sides=(side_nine, side_seven))
    with pytest.raises(ScenarioError, match=r"expected 2 sides of 8 start spots, got \[9, 7\]"):
        resolve_seats(parsed, map_layout=unbalanced)

    with pytest.raises(ScenarioError, match="layout"):
        parse_scenario("bad", TEXT.replace('layout = "1v1"', 'layout = "4v4"'))
    with pytest.raises(ScenarioError, match="ai_options.command_budget"):
        parse_scenario("bad", TEXT + "\n[ai_options]\ncommand_budget = 1\n")
    with pytest.raises(ScenarioError, match="not both"):
        parse_scenario(
            "bad",
            TEXT + '\n[[bots]]\nside = "Armada"\nstart = [0, 0]\nunits = [["armcom", 0, 0]]\n',
        )


def test_invalid_seats_rejected():
    base = """
description = "Bad seats"
map = "Some Map 1.0"
minutes = 4

[[bots]]
seat = {first_seat}
side = "Armada"
start = [0, 0]
units = [["armcom", 0, 0]]

[[bots]]
seat = {second_seat}
side = "Armada"
start = [100, 0]
units = [["armpw", 100, 0]]

[enemy]
seat = {enemy_seat}
side = "Cortex"
start = [5000, 5000]
units = [["corak", 5000, 5000]]

[[enemy.orders]]
second = 10
order = "fight"
path = [[0, 0]]
"""
    with pytest.raises(ScenarioError, match="duplicate seat"):
        parse_scenario("duplicate", base.format(first_seat=1, second_seat=1, enemy_seat=9))
    with pytest.raises(ScenarioError, match="same ally team"):
        parse_scenario("mixed", base.format(first_seat=1, second_seat=9, enemy_seat=10))
    with pytest.raises(ScenarioError, match="opposite ally team"):
        parse_scenario("same-side", base.format(first_seat=1, second_seat=2, enemy_seat=3))


def test_scenario_ai_options_defaults_and_cli_override(scenario_args):
    args = scenario_args
    ai_dir = Path(args.data_dir) / "engine" / "recoil_test" / "AI" / "Skirmish" / "Reason8" / "0.1"
    (ai_dir / "AIOptions.lua").write_text(
        "return {\n"
        "  { key = 'command_budget', type = 'list', def = 'defer',\n"
        "    items = { { key = 'defer' }, { key = 'off' } } },\n"
        "}\n",
        encoding="utf-8",
    )
    text = TEXT + '\n[ai_options]\ncommand_budget = "defer"\n'
    parsed = parse_scenario("budget", text)
    scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    saved = scenario.collect(args.out)[0]
    assert saved["options"]["command_budget"] == "defer"

    args.ai_option = ["command_budget=off"]
    other_out = args.out.parent / "override"
    scenario.play_scenario(parsed, other_out, args, UNIT_DEFS)
    overridden = scenario.collect(other_out)[0]
    assert overridden["options"]["command_budget"] == "off"


def test_truncated_state_export_fails_run_and_remeasure(scenario_args, monkeypatch):
    args = scenario_args
    parsed = parse_scenario("raid", TEXT)

    def launch_truncated(launch_args):
        played = launch_game(launch_args)
        Path(launch_args.out).write_bytes(
            gzip.decompress(state(Path(launch_args.run_dir), []).read_bytes())
        )
        return played

    monkeypatch.setattr(headless_run, "play", launch_truncated)
    failed = scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    assert failed == ["raid 001-1"]
    saved = json.loads((args.out / "001-1" / scenario.RESULT_NAME).read_text(encoding="utf-8"))
    assert not saved["ok"] and "no end record" in saved["state_problems"][0]

    valid_out = args.out.parent / "valid"
    args.out = valid_out
    monkeypatch.setattr(headless_run, "play", launch_game)
    assert not scenario.play_scenario(parsed, valid_out, args, UNIT_DEFS)
    state(valid_out / "001-1", [{"t": "end", "f": 1000, "reason": "shutdown", "winners": []}])
    args.measure_again = True
    assert scenario.play_scenario(parsed, valid_out, args, UNIT_DEFS) == ["raid 001-1"]
    remeasured = json.loads(
        (valid_out / "001-1" / scenario.RESULT_NAME).read_text(encoding="utf-8")
    )
    assert not remeasured["ok"] and "before frame" in remeasured["state_problems"][0]


def test_explicit_failure_reasons_are_printed(scenario_args, monkeypatch, capsys):
    parsed = parse_scenario("raid", TEXT)

    # Non-zero exit code + timed out + ended early + missing state export
    def launch_broken(launch_args):
        Path(launch_args.run_dir).mkdir(parents=True, exist_ok=True)
        return {"exit_code": 2, "timed_out": True, "frames": 100}

    monkeypatch.setattr(headless_run, "play", launch_broken)
    capsys.readouterr()
    assert scenario.play_scenario(parsed, scenario_args.out, scenario_args, UNIT_DEFS) == [
        "raid 001-1"
    ]
    out = capsys.readouterr().out
    assert "FAILED:" in out
    assert "exit code 2" in out
    assert "timed out" in out
    assert "ended early at frame 100 < 3599" in out
    assert "missing state export" in out
    assert "all clear" not in out

    # God mode off + wrong orders_given count
    def launch_bad_orders(launch_args):
        played = launch_game(launch_args)
        (Path(launch_args.run_dir) / "infolog.txt").write_text("[R8] scenario order: given\n")
        return played

    monkeypatch.setattr(headless_run, "play", launch_bad_orders)
    capsys.readouterr()
    orders_out = scenario_args.out.parent / "bad-orders"
    assert scenario.play_scenario(parsed, orders_out, scenario_args, UNIT_DEFS) == ["raid 001-1"]
    out2 = capsys.readouterr().out
    assert "god mode off" in out2
    assert "orders given 1 != 3" in out2


def test_run_layout_selection_and_upfront_validation(scenario_args, monkeypatch):
    args = scenario_args
    args.scenario = scenario.ALL
    one_v_one = parse_scenario("legacy_one", TEXT)
    eight_v_eight = parse_scenario("drill_eight", TEXT.replace('layout = "1v1"\n', ""))
    by_name = {"legacy_one": one_v_one, "drill_eight": eight_v_eight}
    monkeypatch.setattr(scenario, "evaluation_unit_defs", lambda *_: UNIT_DEFS)
    monkeypatch.setattr(scenario, "scenario_names", lambda: sorted(by_name))
    monkeypatch.setattr(scenario, "load_scenario", lambda name: by_name[name])
    monkeypatch.setattr(scenario_layout, "team_game_layout", lambda *_: _fake_8v8_layout())

    played_names: list[str] = []
    monkeypatch.setattr(
        scenario,
        "play_scenario",
        lambda sc, out_dir, args, defs: played_names.append(sc.name) or [],
    )

    # Default with army_control=general selects only 8v8 scenarios.
    args.layout = None
    args.ai_option = ["army_control=general"]
    assert scenario.run(args) == 0
    assert played_names == ["drill_eight"]

    # Default without army_control=general selects all scenarios.
    played_names.clear()
    args.ai_option = ["army_control=barb"]
    assert scenario.run(args) == 0
    assert played_names == ["drill_eight", "legacy_one"]

    # Explicit --layout 1v1 overrides auto-selection.
    played_names.clear()
    args.layout = "1v1"
    args.ai_option = ["army_control=general"]
    assert scenario.run(args) == 0
    assert played_names == ["legacy_one"]

    # Upfront validation stops BEFORE launching the first game when a later scenario fails seats
    # or options validation.
    played_names.clear()
    args.layout = "all"
    args.ai_option = []
    monkeypatch.setattr(
        scenario,
        "resolve_seats",
        lambda sc: (
            (_ for _ in ()).throw(ScenarioError("bad 8v8 seats"))
            if sc.name == "drill_eight"
            else ResolvedSeats(
                bot_teams=((0, sc.bot),),
                enemy_team=1,
                bot_ally_team=0,
                enemy_ally_team=1,
                starts=(),
            )
        ),
    )
    with pytest.raises(SystemExit, match="drill_eight: bad 8v8 seats"):
        scenario.run(args)
    assert played_names == []


def test_scenario_summary_header_includes_build_power_and_enemy_commander():
    parsed = parse_scenario("raid", TEXT)
    context = scenario._start_context(parsed, UNIT_DEFS)
    header = scenario._scenario_summary_header(parsed, [{"ok": True}, {"ok": False}], context)
    assert header == (
        "raid: 1/2 games ok (2 min; start: 1 bot seat, 54 metal fighting army, "
        "300 BP, 1 extractor; enemy: 86 metal fighters)"
    )

    with_enemy_com = parse_scenario(
        "closing",
        TEXT.replace('["CORAK", 4040, 4000]', '["corcom", 4040, 4000]'),
    )
    com_context = scenario._start_context(with_enemy_com, UNIT_DEFS)
    assert com_context.enemy_has_commander is True
    assert com_context.bot_has_commander is True
    com_header = scenario._scenario_summary_header(with_enemy_com, [{"ok": True}], com_context)
    assert "enemy: 43 metal fighters + commander)" in com_header

    no_bot_com = parse_scenario(
        "no-bot-com",
        TEXT.replace('["armcom", 1000, 2000], ', ""),
    )
    assert scenario._start_context(no_bot_com, UNIT_DEFS).bot_has_commander is False


def test_installed_default_general_selects_8v8_and_marks_general_requested(
    scenario_args, monkeypatch, capsys
):
    args = scenario_args
    ai_dir = Path(args.data_dir) / "engine" / "recoil_test" / "AI" / "Skirmish" / "Reason8" / "0.1"
    (ai_dir / "AIOptions.lua").write_text(
        "return {\n"
        "  { key = 'army_control', type = 'list', def = 'general',\n"
        "    items = { { key = 'barb' }, { key = 'general' } } },\n"
        "}\n",
        encoding="utf-8",
    )

    one_v_one = parse_scenario("legacy_one", TEXT)
    eight_v_eight = parse_scenario("drill_eight", TEXT.replace('layout = "1v1"\n', ""))
    by_name = {"legacy_one": one_v_one, "drill_eight": eight_v_eight}
    played_names: list[str] = []
    with monkeypatch.context() as scoped:
        scoped.setattr(scenario, "evaluation_unit_defs", lambda *_: UNIT_DEFS)
        scoped.setattr(scenario, "scenario_names", lambda: sorted(by_name))
        scoped.setattr(scenario, "load_scenario", lambda name: by_name[name])
        scoped.setattr(scenario_layout, "team_game_layout", lambda *_: _fake_8v8_layout())
        scoped.setattr(
            scenario,
            "play_scenario",
            lambda sc, out_dir, args, defs: played_names.append(sc.name) or [],
        )
        args.scenario = scenario.ALL
        args.layout = None
        args.ai_option = []
        assert scenario.run(args) == 0
        assert played_names == ["drill_eight"]

        # Explicit --ai-option army_control=barb overrides the installed default.
        played_names.clear()
        args.ai_option = ["army_control=barb"]
        assert scenario.run(args) == 0
        assert played_names == ["drill_eight", "legacy_one"]

    # play_scenario uses the installed default so incomplete general_decisions stays visible.
    args.ai_option = []
    args.out = Path(args.data_dir) / "default-general-out"

    def launch_general_without_counts(launch_args):
        played = launch_game(launch_args)
        run_dir = Path(launch_args.run_dir)
        events.write_file(
            run_dir / events.DIRECTORY / "2026-12-29_00-00-00_1_Reason8.jsonl",
            [
                events.make("file", frame=-1, team=-1, ai=-1, short_name="Reason8"),
                events.make(
                    "start", frame=0, team=BOT_TEAM, ai=0, options={"army_control": "general"}
                ),
                events.make("army_control", frame=0, team=BOT_TEAM, ai=0, mode="general"),
            ],
        )
        return played

    monkeypatch.setattr(headless_run, "play", launch_general_without_counts)
    capsys.readouterr()
    assert scenario.play_scenario(one_v_one, args.out, args, UNIT_DEFS) == []
    printed = capsys.readouterr().out
    assert "general_decisions" in printed
    assert "(event data incomplete)" in printed


@pytest.mark.parametrize(
    ("addition", "match"),
    [
        ('\nextra_top = "oops"\n', "unknown keys extra_top"),
        ('side = "Armada"\n', 'side = "Armada"\nextra_bot = 1\n'),
    ],
)
def test_unknown_toml_keys_are_rejected(addition, match):
    if addition.startswith("\n"):
        with pytest.raises(ScenarioError, match=match):
            parse_scenario("bad", TEXT + addition)
        return
    with pytest.raises(ScenarioError, match="bot: unknown keys extra_bot"):
        parse_scenario("bad", TEXT.replace(addition, match, 1))


def test_unknown_enemy_and_order_toml_keys_are_rejected():
    with pytest.raises(ScenarioError, match="enemy: unknown keys extra_enemy"):
        parse_scenario("bad", TEXT.replace('side = "Cortex"', 'side = "Cortex"\nextra_enemy = 1'))
    with pytest.raises(ScenarioError, match="enemy.orders: unknown keys typo"):
        parse_scenario("bad", TEXT.replace('order = "fight"', 'order = "fight"\ntypo = 1'))


def test_corrupt_or_incomplete_event_file_fails_scenario_gate(scenario_args, monkeypatch, capsys):
    args = scenario_args
    parsed = parse_scenario("raid", TEXT)

    def launch_corrupt_events(launch_args):
        played = launch_game(launch_args)
        event_path = (
            Path(launch_args.run_dir) / events.DIRECTORY / "2026-12-29_00-00-00_1_Reason8.jsonl"
        )
        with event_path.open("a", encoding="utf-8") as handle:
            handle.write('{"v":1,"frame":10,"team":0,"ai":0,"kind":"order","typo_field":1}\n')
            handle.write('{"v":1,"frame":20,"team":0\n')
        return played

    monkeypatch.setattr(headless_run, "play", launch_corrupt_events)
    capsys.readouterr()
    failed = scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    assert failed == ["raid 001-1"]
    saved = json.loads((args.out / "001-1" / scenario.RESULT_NAME).read_text(encoding="utf-8"))
    assert saved["ok"] is False
    assert any("damaged or cut off" in problem for problem in saved["event_problems"])
    assert any("order.typo_field" in problem for problem in saved["event_problems"])
    output = capsys.readouterr().out
    assert "events:" in output

    # Resolving the event problem and running --measure-again recovers ok=True.
    event_path = (
        args.out / "001-1" / "run" / events.DIRECTORY / "2026-12-29_00-00-00_1_Reason8.jsonl"
    )
    events.write_file(
        event_path,
        [
            events.make("file", frame=-1, team=-1, ai=-1, short_name="Reason8"),
            events.make("start", frame=0, team=BOT_TEAM, ai=0, options={"army_control": "barb"}),
        ],
    )
    monkeypatch.setattr(headless_run, "play", lambda _: pytest.fail("unexpected relaunch"))
    args.measure_again = True
    assert scenario.play_scenario(parsed, args.out, args, UNIT_DEFS) == []
    recovered = json.loads((args.out / "001-1" / scenario.RESULT_NAME).read_text(encoding="utf-8"))
    assert recovered["ok"] is True
    assert recovered["event_problems"] == []

    # A game that failed play checks (god_mode=False) stays ok=False on --measure-again.
    recovered["god_mode"] = False
    (args.out / "001-1" / scenario.RESULT_NAME).write_text(json.dumps(recovered), encoding="utf-8")
    assert scenario.play_scenario(parsed, args.out, args, UNIT_DEFS) == ["raid 001-1"]
    still_failed = json.loads(
        (args.out / "001-1" / scenario.RESULT_NAME).read_text(encoding="utf-8")
    )
    assert still_failed["ok"] is False
