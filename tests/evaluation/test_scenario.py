"""Tests for `reason8 eval scenario` (no engine needed)."""

import argparse
import gzip
import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from reason8.bot import events
from reason8.evaluation import games, scenario, scenario_compare
from reason8.evaluation.scenario import (
    BOT_TEAM,
    ENEMY_TEAM,
    MEASURES,
    ScenarioError,
    measure,
    orders_setting,
    parse_scenario,
    scenario_script,
    spread,
    unit_loadout,
)
from reason8.game.maps import decode_option
from reason8.game.unitdefs import UnitDef
from reason8.headless import run as headless_run
from tests.evaluation.test_games import install_fake_ai
from tests.openings.test_contact import write_state

TEXT = """
description = "Two raiders at one extractor"
map = "Some Map 1.0"
minutes = 2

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
            "customparams": {"iscommander": True},
            **WEAPON,
        },
    ),
    "armmex": UnitDef("armmex", {"metalcost": 50, "energycost": 500, "extractsmetal": 0.001}),
    "armrad": UnitDef("armrad", {"metalcost": 60, "energycost": 630}),
    "armck": UnitDef("armck", {"speed": 40, "builder": True, "metalcost": 110, "energycost": 1600}),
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
        parsed = parse_scenario(path.stem, path.read_text(encoding="utf-8"))
        assert parsed.enemy.orders, path.name
        assert parsed is not None and scenario.load_scenario(path.stem.replace("_", "-")) == parsed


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
        ("[bot]", "[robot]", "[bot]"),
        ("minutes = 2", "minutes = ", "Invalid value"),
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
        "build_power_per_metal_s": 0.0,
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
    Path(args.out).write_bytes(gzip.decompress(state(run, []).read_bytes()))
    return {"exit_code": 0, "timed_out": False, "frames": 3600}


def test_a_game_played_before_is_not_played_again_but_can_be_measured_again(
    scenario_args, monkeypatch
):
    args = scenario_args
    parsed = parse_scenario("raid", TEXT)
    assert not scenario.play_scenario(parsed, args.out, args, UNIT_DEFS)
    monkeypatch.setattr(headless_run, "play", lambda args: pytest.fail("unexpected launch"))
    state(args.out / "001-1", [destroyed(700, BOT_TEAM, "armmex")])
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
        ]
    )
    assert args.jobs == 6
