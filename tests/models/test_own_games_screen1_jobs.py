"""Tests for the jobs of Screen 1 (`tools/own_games_screen1_jobs.sh` and the job it adds,
`tools/own_games_screen1_job.sh`), with stand-ins for ``reason8`` and ``uv``, and for the
checks they run (`tools/own_games_screen1_check.py`)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import own_games_screen1_check as check  # noqa: E402

DRAW_OPTION = "general_missions=draw"
#: A stand-in that records its arguments and the game folders there are when it runs.
RECORDER = """#!/usr/bin/env bash
{{ echo "$*"; find "$REASON8_JOB_DIR/games" -mindepth 1 -maxdepth 1 -type d | sort; }} >> {log}
"""
#: The draw as a list option of the AI's ``AIOptions.lua``, off by default.
DRAW = """\
\t{
\t\tkey = 'general_missions',
\t\tname = 'General missions',
\t\tdesc = 'Draw the target, and hold it.\\nkey: general_missions',
\t\ttype = 'list',
\t\tdef = 'off',
\t\titems = {
\t\t\t{
\t\t\t\tkey = 'off',
\t\t\t\tname = 'Off',
\t\t\t},
\t\t\t{
\t\t\t\tkey = 'draw',
\t\t\t\tname = 'Draw',
\t\t\t},
\t\t},
\t},
"""
SWITCH = "\t{\n\t\tkey = 'team_pings',\n\t\ttype = 'bool',\n\t\tdef = true,\n\t},\n"


def stand_in(folder: Path, name: str, log: Path) -> None:
    path = folder / name
    path.write_text(RECORDER.format(log=log))
    path.chmod(0o755)


def install(engine: Path, ai: str, options: str) -> None:
    path = engine / "AI/Skirmish" / ai / "0.1/AIOptions.lua"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"local options = {{\n{options}}}\n\nreturn options\n")


@pytest.fixture
def host(tmp_path):
    """A host with the engine copy, a job folder and a ``reason8`` that records."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "calls.txt"
    stand_in(bin_dir, "reason8", log)
    install(tmp_path / "data/bar/engine-variants/draw", "Reason8", DRAW + SWITCH)
    environment = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "REASON8_DATA_DIR": str(tmp_path / "data"),
        "REASON8_JOB_DIR": str(tmp_path / "job"),
    }
    return tmp_path, environment, log


def run_job(environment, draw_option=DRAW_OPTION, variant="draw"):
    return subprocess.run(
        [
            "bash",
            str(TOOLS / "own_games_screen1_job.sh"),
            variant,
            draw_option,
            "201|Rosetta 1.4.4|Armada Cortex",
        ],
        env=environment,
        capture_output=True,
        text=True,
    )


def test_a_job_run_again_keeps_the_games_that_ended_well_and_plays_the_others(host):
    root, environment, log = host
    games = root / "job/games"
    results = {
        "201-a": {"ok": True, "identity": {}, "run": {}, "teams": [{}]},
        "202-a": {"ok": False, "identity": {}, "run": {}},
    }
    for name, result in results.items():
        (games / name).mkdir(parents=True)
        (games / name / "result.json").write_text(json.dumps(result))
    (games / "201-b").mkdir()
    (games / "201-b/result.json").write_text('{"ok": tr')
    (games / "202-b/run").mkdir(parents=True)
    result = run_job(environment)
    assert result.returncode == 0, result.stderr
    call, *folders = log.read_text().splitlines()
    assert folders == [str(games / "201-a")]
    for option in ("army_control=general", "log_inputs=on", DRAW_OPTION):
        assert f"--ai-option {option}" in call
    assert "--sides Armada Cortex" in call and "--seeds 201-201" in call


@pytest.mark.parametrize(
    ("draw_option", "message"),
    [
        ("general_missions=off", "not 'general_missions=off'"),
        ("target_draw=on", "not 'target_draw=on'"),
    ],
)
def test_a_job_stops_unless_it_plays_with_the_missions_drawn(host, draw_option, message):
    _, environment, log = host
    result = run_job(environment, draw_option)
    assert result.returncode == 3
    assert message in result.stderr
    assert not log.exists()


def test_an_option_of_another_ai_does_not_count(host):
    root, environment, log = host
    engine = root / "data/bar/engine-variants/other"
    install(engine, "Reason8", SWITCH)
    install(engine, "BARb", DRAW)
    result = run_job(environment, variant="other")
    assert result.returncode == 3
    assert "Reason8 of" in result.stderr and "no option 'general_missions'" in result.stderr
    assert not log.exists()


def add_jobs(environment, **changes):
    settings = {
        "ADD": "1",
        "DRAW_OPTION": DRAW_OPTION,
        "ENGINE_VARIANT": "draw",
        "COMMIT": "abc123",
        "SMOKE_GAME": "smoke/201-a",
        **changes,
    }
    return subprocess.run(
        ["bash", str(TOOLS / "own_games_screen1_jobs.sh")],
        env={**environment, **settings},
        capture_output=True,
        text=True,
    )


def test_the_batch_is_added_once_after_the_smoke_game_is_checked(host):
    root, environment, log = host
    stand_in(root / "bin", "uv", log)
    (root / "data/scratch").mkdir(parents=True)
    first = add_jobs(environment)
    assert first.returncode == 0, first.stderr
    calls = log.read_text()
    assert f"own_games_screen1_check.py smoke smoke/201-a {DRAW_OPTION}" in calls
    assert calls.count("jobs add --name targets-screen1") == 1
    assert "54 jobs" in first.stdout
    done = root / "data/jobs/done"
    done.mkdir(parents=True)
    (done / "job.json").write_text('{"name": "targets-screen1-0", "batch": "targets-screen1"}')
    again = add_jobs(environment)
    assert again.returncode == 2 and "already has jobs" in again.stderr
    assert log.read_text().count("jobs add") == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"SMOKE_GAME": ""}, "set SMOKE_GAME"),
        ({"COMMIT": ""}, "set COMMIT"),
        ({"DRAW_OPTION": "general_missions=off"}, "not 'general_missions=off'"),
    ],
)
def test_no_job_is_added_before_the_option_and_the_smoke_game_pass(host, changes, message):
    root, environment, log = host
    stand_in(root / "bin", "uv", log)
    (root / "data/scratch").mkdir(parents=True)
    result = add_jobs(environment, **changes)
    assert result.returncode == 2
    assert message in result.stderr
    assert not log.exists()


def smoke_game(
    folder: Path, options: dict, lines: list[dict], ok: bool = True, reason8_teams=(3,)
) -> Path:
    teams = [
        {"team": 0, "ai": "BARb"},
        *({"team": team, "ai": "Reason8"} for team in reason8_teams),
    ]
    identity = {"ais": ["BARb", "Reason8"], "options": [{}, options]}
    result = {"ok": ok, "identity": identity, "teams": teams}
    folder.mkdir(parents=True)
    (folder / "result.json").write_text(json.dumps(result))
    events = folder / "run/reason8/events/20261218-000000_1_0.jsonl"
    events.parent.mkdir(parents=True)
    events.write_text("".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines))
    return folder


def draw_lines() -> list[dict]:
    """A team that draws once, at frame 100, and is released at 4600 by the limit."""
    candidates = [
        {"cell": cell, "x": x, "z": 512.0, "p": p}
        for cell, x, p in ((1, 512.0, 0.5), (2, 2560.0, 0.3), (3, 4608.0, 0.2))
    ]
    target = {key: candidates[1][key] for key in ("cell", "x", "z")}
    common = {"team": 3, "orders": [], "main_target": target, "reorder_p": 0.4}
    return [
        {"kind": "general_models", "frame": 0, "team": 3, "missions": "draw"},
        {
            "kind": "general_decision",
            "frame": 100,
            "moment": 95,
            **common,
            "target_change": True,
            "candidates": candidates,
            "first_choice": 0,
            "drawn": 1,
            "draw_p": 1 / 3,
            "mission": 0,
            "target_held": True,
        },
        {"kind": "general_inputs", "frame": 100, "team": 3, "moment": 95, "grid": []},
        {
            "kind": "general_mission",
            "frame": 4600,
            "team": 3,
            "mission": 0,
            "reason": "limit",
            "contact_frame": None,
            "released_frame": 4600,
        },
        {
            "kind": "general_decision",
            "frame": 4700,
            "moment": 4695,
            **common,
            "target_change": True,
            "mission": None,
            "target_held": False,
        },
    ]


LOGGED = {"general_missions": "draw", "log_inputs": "on", "army_control": "general"}


def test_a_smoke_game_with_draws_and_inputs_passes(tmp_path):
    found = check.check_smoke(smoke_game(tmp_path / "201-a", LOGGED, draw_lines()), DRAW_OPTION)
    assert "1 draws, 1 holds ended, 1 inputs logged, 1 missions" in found


@pytest.mark.parametrize(
    ("options", "keep", "ok", "message"),
    [
        (LOGGED, lambda line: line["kind"] != "general_inputs", True, "no general_inputs"),
        (LOGGED, lambda line: line["kind"] != "general_mission", True, "no general_mission"),
        (LOGGED, lambda line: line["kind"] != "general_models", True, "no general_models"),
        ({**LOGGED, "general_missions": "off"}, lambda _: True, True, "general_missions=off"),
        ({**LOGGED, "log_inputs": "off"}, lambda _: True, True, "log_inputs=off"),
        (LOGGED, lambda _: True, False, "did not end well"),
    ],
)
def test_a_smoke_game_without_what_the_batch_needs_fails(tmp_path, options, keep, ok, message):
    lines = [line for line in draw_lines() if keep(line)]
    game = smoke_game(tmp_path / "201-a", options, lines, ok=ok)
    with pytest.raises(check.CheckFailed, match=message):
        check.check_smoke(game, DRAW_OPTION)


def other_team(lines: list[dict], missions: str) -> list[dict]:
    """A second team of Reason8, 4, which logs `missions` and decides without drawing."""
    decision = {**lines[-1], "team": 4, "target_change": False}
    if missions == "off":
        decision = {
            key: value for key, value in decision.items() if key not in ("mission", "target_held")
        }
    return [*lines, {**lines[0], "team": 4, "missions": missions}, decision]


def moved_inputs(**fields):
    def move(lines: list[dict]) -> list[dict]:
        return [{**line, **fields} if line["kind"] == "general_inputs" else line for line in lines]

    return move


@pytest.mark.parametrize(
    ("change", "teams", "message"),
    [
        (moved_inputs(moment=90), (3,), "draw at frame 100 has no general_inputs of moment 95"),
        (moved_inputs(team=4), (3,), "draw at frame 100 has no general_inputs of moment 95"),
        (lambda lines: other_team(lines, "off"), (3, 4), r"teams \[4\] log no draw option"),
        (
            lambda lines: [*lines, *({**line, "team": 4} for line in lines[:3])],
            (3, 4),
            "team 4, mission 0 at frame 100: no general_mission releases it",
        ),
        (lambda lines: lines, (3, 4), r"teams \[4\] log no draw option"),
        (
            lambda lines: [{**line, "draw_p": 0.5} if "drawn" in line else line for line in lines],
            (3,),
            "draw_p",
        ),
    ],
)
def test_a_smoke_game_whose_draws_break_the_contract_fails(tmp_path, change, teams, message):
    game = smoke_game(tmp_path / "201-a", LOGGED, change(draw_lines()), reason8_teams=teams)
    with pytest.raises(check.CheckFailed, match=message):
        check.check_smoke(game, DRAW_OPTION)


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (DRAW.replace("def = 'off'", "def = 'draw'"), "no list option with the default 'off'"),
        (DRAW.replace("type = 'list'", "type = 'bool'"), "no list option"),
        (DRAW.replace("key = 'draw'", "key = 'on'"), "no item 'draw'"),
    ],
)
def test_a_job_stops_unless_reason8_lists_draw_beside_off(host, option, message):
    root, environment, log = host
    install(root / "data/bar/engine-variants/other", "Reason8", option)
    result = run_job(environment, variant="other")
    assert result.returncode == 3
    assert message in result.stderr
    assert not log.exists()


def test_teams_without_an_army_beside_one_that_draws_are_counted_not_refused(tmp_path):
    """Team 4 never has an army unit, team 5 has one but never changes target."""
    no_army = {**draw_lines()[-1], "main_target": None, "target_change": False}
    lines = [
        *draw_lines(),
        *({**draw_lines()[0], "team": team} for team in (4, 5)),
        {**no_army, "team": 4},
        {**draw_lines()[-1], "team": 5, "target_change": False},
    ]
    game = smoke_game(tmp_path / "201-a", LOGGED, lines, reason8_teams=(3, 4, 5))
    assert "1 missions; 2 of 3 teams drew nothing [4, 5]" in check.check_smoke(game, DRAW_OPTION)
