"""Tests for `reason8 eval games` and `reason8 eval report` (no engine needed)."""

import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import threading
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from reason8.data.matches import DEFAULT_MAPS
from reason8.evaluation import breakdown, openings
from reason8.evaluation import fights as evaluation_fights
from reason8.evaluation import games as evaluation_games
from reason8.evaluation.games import (
    DEFAULT_MINUTES,
    DEFAULT_TIMEOUT,
    FULL_GAME_MINUTES,
    FULL_GAME_TIMEOUT,
    TEAM_SCHEMA,
    CompareTask,
    add_arguments,
    collect,
    end_problem,
    game_specs,
    installed_ais,
    interleave_tasks,
    map_slug,
    measure_again_many,
    parse_seeds,
    read_outcome,
    require_installed_ais,
    resolve_maps,
    resolve_timing,
    team_measures,
)
from reason8.evaluation.report import (
    load_outcomes,
    pairs,
    report,
    seeds_for,
    share_interval,
    wilson_interval,
    win_rate_lines,
)
from reason8.game.maps import Layout, SpawnPoint
from reason8.game.metal_spots import archive_name
from reason8.game.unitdefs import UnitDef
from reason8.headless import tables
from reason8.headless.state import EndRecordError
from tests.openings.test_contact import hit, state_lines, write_state

CONVERT = tables.convert  # `launches` stubs it out
AI_OPTIONS = Path(__file__).parents[2] / "ai/Reason8/AIOptions.lua"
UNIT_DEFS = {
    "armcom": UnitDef("armcom", {"metalcost": 1000, "energycost": 10000}),
    "cormex": UnitDef("cormex", {"metalcost": 50, "energycost": 500}),
    "corak": UnitDef("corak", {"metalcost": 40, "energycost": 900}),
}


def test_parse_seeds():
    assert parse_seeds("3") == [1, 2, 3]
    assert parse_seeds("5-7") == [5, 6, 7]
    assert parse_seeds("2,9") == [2, 9]


def test_game_specs_swap_the_ais():
    specs = game_specs([4], "Reason8", "BARb", ("Armada", "Cortex"))
    assert [(spec.name, spec.ais) for spec in specs] == [
        ("004-a", ("Reason8", "BARb")),
        ("004-b", ("BARb", "Reason8")),
    ]


def snapshot(frame, teams, units):
    return {"t": "s", "f": frame, "wind": 3.0, "teams": teams, "units": units}


def resources(team, metal_income, energy_income):
    return [team, 100, 1000, metal_income, 5.0, 500, 1000, energy_income, 20.0]


def test_team_measures(tmp_path):
    lines = state_lines([hit(3000, 0, "armcom", 2, "corak")])
    lines[1:2] = [
        snapshot(
            2850,
            [resources(0, 3.0, 30.0), resources(2, 4.0, 40.0)],
            [
                [1, 1, 0, 0, 0, 100, 100],  # armcom, finished
                [2, 4, 0, 0, 0, 100, 100],  # cormex of team 0, finished
                [3, 4, 0, 0, 0, 50, 40],  # cormex still being built
                [4, 5, 2, 0, 0, 100, 100],  # corak of team 2
            ],
        ),
        snapshot(3150, [resources(0, 9.0, 90.0), resources(2, 8.0, 80.0)], []),
    ]
    measures = team_measures(write_state(tmp_path / "s.jsonl.gz", lines), UNIT_DEFS)
    # team 0 met the enemy at frame 3000: the snapshot before it counts
    assert measures[0] == {
        "contact_frame": 3000,
        "measured_frame": 2850,
        "metal_income": 3.0,
        "energy_income": 30.0,
        "built_metal": 1050.0,
        "built_energy": 10500.0,
        "units": 2,
    }
    # team 2 had no contact: its opening runs to the window, past the last snapshot
    assert measures[2]["contact_frame"] is None and measures[2]["measured_frame"] == 3150
    assert measures[2]["units"] == 0


def team_rows(seed, built):
    """The 4 team rows of the two games of a seed: positions P1 (ally 0) and P9 (ally 1).
    `built` gives the evaluated AI's and the opponent's built metal."""
    ours, theirs = built
    rows = []
    for game in ("a", "b"):
        for ally_team, position, faction in ((0, "P1", "Armada"), (1, "P9", "Cortex")):
            evaluated = (game == "a") == (ally_team == 0)
            value = ours if evaluated else theirs
            rows.append(
                {
                    "seed": seed,
                    "game": game,
                    "team": ally_team,
                    "ally_team": ally_team,
                    "ai": "Reason8" if evaluated else "BARb",
                    "faction": faction,
                    "position": position,
                    "contact_frame": 4000,
                    "measured_frame": 3900,
                    "metal_income": 10.0,
                    "energy_income": 100.0,
                    "built_metal": value,
                    "built_energy": 1000.0,
                    "units": 10,
                }
            )
    return rows


def test_pairs_and_shares():
    rows = team_rows(1, (1250.0, 1000.0)) + team_rows(2, (800.0, 1000.0))
    teams = pl.DataFrame(rows, schema=TEAM_SCHEMA)
    paired = pairs(teams)
    assert paired.height == 4
    assert set(paired["ai"]) == {"Reason8"} and set(paired["opponent"]) == {"BARb"}
    share, low, high = share_interval(paired, "built_metal")
    assert share == pytest.approx(1.0) and low < 1.0 < high
    assert share_interval(paired, "metal_income")[0] == pytest.approx(1.0)
    assert seeds_for(paired, "built_metal") is None  # too few seeds to tell
    assert "| built_metal |" in report(teams)

    # Per-game Student's t interval on raw teams (4 games -> df=3) matches t_quantile(3).
    game_share, game_low, game_high = share_interval(teams, "built_metal")
    expected_logs = np.log(np.array([1.25, 1.25, 0.8, 0.8]))
    expected_half = (
        evaluation_fights.t_quantile(3) * float(expected_logs.std(ddof=1)) / math.sqrt(4)
    )
    assert game_share == pytest.approx(1.0)
    assert game_low == pytest.approx(math.exp(-expected_half))
    assert game_high == pytest.approx(math.exp(expected_half))
    # Per-game interval (df=3) is narrower than per-seed interval (df=1, t=12.71).
    assert (game_high - game_low) < (high - low)


def test_seeds_for_grows_with_the_spread():
    narrow = [team_rows(seed, (1000.0 + seed, 1000.0)) for seed in range(1, 9)]
    wide = [team_rows(seed, (1000.0 + 100 * (-1) ** seed, 1000.0)) for seed in range(1, 9)]
    narrow_pairs = pairs(pl.DataFrame(sum(narrow, []), schema=TEAM_SCHEMA))
    wide_pairs = pairs(pl.DataFrame(sum(wide, []), schema=TEAM_SCHEMA))
    assert seeds_for(narrow_pairs, "built_metal") < seeds_for(wide_pairs, "built_metal")


def test_team_measures_at_a_fixed_frame(tmp_path):
    lines = state_lines([hit(3000, 0, "armcom", 2, "corak")])
    lines[1:2] = [
        snapshot(2850, [resources(0, 3.0, 30.0), resources(2, 4.0, 40.0)], []),
        snapshot(3150, [resources(0, 9.0, 90.0), resources(2, 8.0, 80.0)], []),
    ]
    measures = team_measures(write_state(tmp_path / "s.jsonl.gz", lines), UNIT_DEFS, at_frame=3200)
    # every team at the same frame, whatever its contact
    assert measures[0]["measured_frame"] == measures[2]["measured_frame"] == 3150
    assert measures[0]["contact_frame"] == 3000 and measures[0]["metal_income"] == 9.0


def test_interleave_tasks_alternates_baseline_and_candidate(tmp_path):
    specs_a = game_specs([1, 2], "Reason8", "BARb", ("Armada", "Cortex"))
    specs_b = game_specs([1, 2], "Reason8", "BARb", ("Armada", "Cortex"))
    tasks_a = [CompareTask("A", spec, tmp_path / "a", None, {"m": "off"}) for spec in specs_a]
    tasks_b = [CompareTask("B", spec, tmp_path / "b", None, {"m": "on"}) for spec in specs_b]
    scheduled = interleave_tasks(tasks_a, tasks_b)
    assert [(task.label, task.spec.name) for task in scheduled] == [
        ("A", "001-a"),
        ("B", "001-a"),
        ("A", "001-b"),
        ("B", "001-b"),
        ("A", "002-a"),
        ("B", "002-a"),
        ("A", "002-b"),
        ("B", "002-b"),
    ]


def install_fake_ai(
    engine_dir: Path, short_name: str, version: str = "0.1", *, info_short_name: str | None = None
) -> Path:
    """Create a minimal ``AI/Skirmish/<short_name>/<version>/AIInfo.lua`` under `engine_dir`,
    next to the menu of options of this repo's AI."""
    ai_dir = engine_dir / "AI" / "Skirmish" / short_name / version
    ai_dir.mkdir(parents=True, exist_ok=True)
    declared = short_name if info_short_name is None else info_short_name
    ai_info = ai_dir / "AIInfo.lua"
    ai_info.write_text(
        "local infos = {\n"
        f"\t{{ key = 'shortName', value = '{declared}' }},\n"
        f"\t{{ key = 'version', value = '{version}' }},\n"
        "}\n"
        "return infos\n",
        encoding="utf-8",
    )
    shutil.copyfile(AI_OPTIONS, ai_dir / "AIOptions.lua")
    return ai_info


@pytest.fixture
def installed_engine(tmp_path, monkeypatch):
    engine = tmp_path / "engine" / "recoil_test"
    for name in ("Reason8", "BARb", "BARbLimited"):
        folder = install_fake_ai(engine, name, "stable" if name == "BARb" else "0.1").parent
        for relative in ("libSkirmishAI.so", "script/main.as", "config/hard.json"):
            path = folder / relative
            path.parent.mkdir(exist_ok=True)
            path.write_text(name)
    bot = engine / "AI/Skirmish/Reason8/0.1"
    (bot / "reason8").mkdir()
    (bot / "reason8/policy.r8onnx").write_bytes(b"weights")
    (bot / "reason8_build.json").write_text('{"library_sha256": "stale"}')
    (engine / "spring-headless").write_bytes(b"engine")
    (tmp_path / "maps").mkdir()
    for name in DEFAULT_MAPS:
        (tmp_path / "maps" / archive_name(name)).write_text(name)
    package = tmp_path / "game.sdp"
    package.write_bytes(b"game")
    monkeypatch.setattr(evaluation_games, "find_game_package", lambda data_dir, game: package)
    monkeypatch.setattr(evaluation_games, "game_unit_defs", lambda data_dir, game: UNIT_DEFS)
    layout = Layout(
        2,
        1,
        ((SpawnPoint(id="P1", x=1, z=2, role=None),), (SpawnPoint(id="P2", x=3, z=4, role=None),)),
    )
    monkeypatch.setattr(evaluation_games, "team_game_layout", lambda name: layout)
    return engine


@pytest.fixture
def launches(installed_engine, monkeypatch):
    played = []

    def launch(args):
        played.append(args)
        cap = int(re.search(r"debugcommands=(\d+):quitforce", args.script)[1])
        lines = state_lines([])
        lines[1] = snapshot(150, [resources(0, 3, 30), resources(1, 4, 40)], [])
        lines[-1] = {"t": "end", "f": cap, "reason": "shutdown", "winners": []}
        Path(args.out).write_text("".join(json.dumps(line) + "\n" for line in lines))
        return {"exit_code": 0, "timed_out": False, "desyncs": 0, "frames": cap}

    monkeypatch.setattr(evaluation_games.headless_run, "play", launch)
    monkeypatch.setattr(evaluation_games.tables, "convert", lambda _: None)
    return played


def test_run_compare_interleaves_with_memory_guard_and_writes_both_dirs(
    tmp_path, monkeypatch, installed_engine
):
    out_a = tmp_path / "baseline"
    out_b = tmp_path / "candidate"
    memory_checks: list[float] = []
    monkeypatch.setattr(evaluation_games, "wait_for_memory", lambda gb: memory_checks.append(gb))

    call_order: list[tuple[str, str, dict]] = []
    lock = threading.Lock()

    def fake_play_game(spec, *, out_dir, options, engine_dir, **kwargs):
        with lock:
            call_order.append((out_dir.name, spec.name, dict(options or {})))
        game_dir = out_dir / spec.name
        game_dir.mkdir(parents=True, exist_ok=True)
        built = (1000.0, 1000.0) if out_dir == out_a else (1200.0, 1000.0)
        rows = [row for row in team_rows(spec.seed, built) if row["game"] == spec.game]
        result = {
            "game": spec.name,
            "seed": spec.seed,
            "ais": list(spec.ais),
            "run": {"wall_seconds": 1.0, "peak_rss_mb": 100},
            "teams": rows,
            "ok": True,
        }
        (game_dir / evaluation_games.RESULT_NAME).write_text(json.dumps(result), encoding="utf-8")
        return result

    monkeypatch.setattr(evaluation_games, "play_game", fake_play_game)

    args = argparse.Namespace(
        data_dir=str(tmp_path),
        game="BAR",
        engine_dir=None,
        engine_dir_a=None,
        engine_dir_b=None,
        map="Supreme Isthmus v2.1",
        opponent="BARb",
        sides=("Armada", "Cortex"),
        seeds="2",
        minutes=20.5,
        jobs=1,  # single worker makes interleaving order deterministic
        timeout=10,
        free_memory=8,
        threads=1,
        ai_a="Reason8",
        ai_option_a=["army_control=barb"],
        out_a=out_a,
        ai_b="Reason8",
        ai_option_b=["army_control=threats"],
        out_b=out_b,
    )
    assert evaluation_games.run_compare(args) == 0
    assert [entry[:2] for entry in call_order] == [
        ("baseline", "001-a"),
        ("candidate", "001-a"),
        ("baseline", "001-b"),
        ("candidate", "001-b"),
        ("baseline", "002-a"),
        ("candidate", "002-a"),
        ("baseline", "002-b"),
        ("candidate", "002-b"),
    ]
    assert call_order[0][2]["army_control"] == "barb"
    assert call_order[1][2]["army_control"] == "threats"
    assert memory_checks == [8] * 8

    teams_a = pl.read_parquet(out_a / evaluation_games.TEAMS_NAME)
    teams_b = pl.read_parquet(out_b / evaluation_games.TEAMS_NAME)
    assert teams_a.height == 8 and teams_b.height == 8


def test_measure_again_many_reads_each_game_once(tmp_path, monkeypatch):
    game_dir = tmp_path / "001-a"
    game_dir.mkdir()
    lines = state_lines([hit(3000, 0, "armcom", 2, "corak")])
    lines[1:2] = [
        snapshot(2850, [resources(0, 3.0, 30.0), resources(2, 4.0, 40.0)], []),
        snapshot(3150, [resources(0, 9.0, 90.0), resources(2, 8.0, 80.0)], []),
    ]
    write_state(game_dir / evaluation_games.STATE_NAME, lines)
    result = {
        "game": "001-a",
        "seed": 1,
        "ais": ["Reason8", "BARb"],
        "ok": True,
        "teams": [
            {
                "seed": 1,
                "game": "a",
                "team": 0,
                "ally_team": 0,
                "ai": "Reason8",
                "faction": "Armada",
                "position": "P1",
            },
            {
                "seed": 1,
                "game": "a",
                "team": 2,
                "ally_team": 1,
                "ai": "BARb",
                "faction": "Cortex",
                "position": "P9",
            },
        ],
    }
    (game_dir / evaluation_games.RESULT_NAME).write_text(json.dumps(result), encoding="utf-8")

    read_calls = 0
    real_read_records = evaluation_games.read_records

    def counting_read_records(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return real_read_records(*args, **kwargs)

    monkeypatch.setattr(evaluation_games, "read_records", counting_read_records)

    measured = measure_again_many(tmp_path, UNIT_DEFS, [2900, 3200])
    assert read_calls == 1
    assert set(measured) == {2900, 3200}
    at_early = measured[2900].sort("team")
    at_late = measured[3200].sort("team")
    assert at_early["metal_income"].to_list() == [3.0, 4.0]
    assert at_late["metal_income"].to_list() == [9.0, 8.0]


def test_resolve_maps_and_timing():
    assert resolve_maps() == [DEFAULT_MAPS[0]]
    assert resolve_maps("Rosetta 1.4.4") == ["Rosetta 1.4.4"]
    assert resolve_maps(["Map A", "Map B"]) == ["Map A", "Map B"]
    assert resolve_maps(maps_arg="all") == list(DEFAULT_MAPS)
    assert resolve_maps(maps_arg="Map A, Map B, Map A") == ["Map A", "Map B"]
    assert resolve_maps(["Map B"], maps_arg="Map A") == ["Map A", "Map B"]

    assert resolve_timing(None, None, full_game=False) == (DEFAULT_MINUTES, DEFAULT_TIMEOUT)
    assert resolve_timing(None, None, full_game=True) == (FULL_GAME_MINUTES, FULL_GAME_TIMEOUT)
    assert resolve_timing(35.0, 4000.0, full_game=True) == (35.0, 4000.0)


def test_game_specs_single_vs_multi_map():
    single = game_specs(
        [1], "Reason8", "BARbLimited", ("Armada", "Cortex"), maps=["Supreme Isthmus v2.1"]
    )
    assert [(spec.name, spec.map_name, spec.ais) for spec in single] == [
        ("001-a", "Supreme Isthmus v2.1", ("Reason8", "BARbLimited")),
        ("001-b", "Supreme Isthmus v2.1", ("BARbLimited", "Reason8")),
    ]

    multi = game_specs(
        [1],
        "Reason8",
        "BARb",
        ("Armada", "Cortex"),
        maps=["Supreme Isthmus v2.1", "Rosetta 1.4.4"],
    )
    assert [(spec.name, spec.map_name) for spec in multi] == [
        (f"{map_slug('Supreme Isthmus v2.1')}/001-a", "Supreme Isthmus v2.1"),
        (f"{map_slug('Supreme Isthmus v2.1')}/001-b", "Supreme Isthmus v2.1"),
        (f"{map_slug('Rosetta 1.4.4')}/001-a", "Rosetta 1.4.4"),
        (f"{map_slug('Rosetta 1.4.4')}/001-b", "Rosetta 1.4.4"),
    ]


def test_eval_games_cli_parsing():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(
        [
            "--data-dir",
            "data/bar",
            "--game",
            "BAR",
            "--maps",
            "all",
            "--opponent",
            "BARbLimited",
            "--full-game",
            "--out",
            "out",
        ]
    )
    assert resolve_maps(args.map, args.maps) == list(DEFAULT_MAPS)
    assert args.opponent == "BARbLimited"
    assert args.full_game is True
    assert args.deathmode is None
    assert resolve_timing(args.minutes, args.timeout, full_game=args.full_game) == (
        FULL_GAME_MINUTES,
        FULL_GAME_TIMEOUT,
    )
    override_args = parser.parse_args(
        [
            "--data-dir",
            "data/bar",
            "--game",
            "BAR",
            "--full-game",
            "--deathmode",
            "builders",
            "--out",
            "out",
        ]
    )
    assert override_args.deathmode == "builders"


def test_read_outcome_variants(tmp_path):
    # Missing file
    assert read_outcome(tmp_path / "missing.jsonl.gz", ais=("Reason8", "BARb")) is None

    # Corrupt gzip file
    corrupt = tmp_path / "corrupt.jsonl.gz"
    corrupt.write_bytes(b"not valid gzip")
    assert read_outcome(corrupt, ais=("Reason8", "BARb")) is None

    # Gameover win by ally team 0
    win_lines = state_lines([])
    win_lines[-1] = {"t": "end", "f": 54000, "reason": "gameover", "winners": [0]}
    win_path = write_state(tmp_path / "win.jsonl.gz", win_lines)
    assert read_outcome(win_path, ais=("Reason8", "BARb")) == {
        "end_reason": "gameover",
        "end_frame": 54000,
        "winning_ally_teams": [0],
        "winner_ai": "Reason8",
    }
    assert read_outcome(win_path)["winner_ai"] is None

    # Gameover loss (ally team 1 wins)
    loss_lines = state_lines([])
    loss_lines[-1] = {"t": "end", "f": 45000, "reason": "gameover", "winners": [1]}
    loss_path = write_state(tmp_path / "loss.jsonl.gz", loss_lines)
    assert read_outcome(loss_path, ais=("Reason8", "BARbLimited")) == {
        "end_reason": "gameover",
        "end_frame": 45000,
        "winning_ally_teams": [1],
        "winner_ai": "BARbLimited",
    }

    # Gameover draw (>1 winner)
    draw_lines = state_lines([])
    draw_lines[-1] = {"t": "end", "f": 60000, "reason": "gameover", "winners": [0, 1]}
    draw_path = write_state(tmp_path / "draw.jsonl.gz", draw_lines)
    assert read_outcome(draw_path, ais=("Reason8", "BARb"))["winner_ai"] == "draw"

    # Shutdown cap (empty winners)
    cap_lines = state_lines([])
    cap_lines[-1] = {"t": "end", "f": 90000, "reason": "shutdown", "winners": []}
    cap_path = write_state(tmp_path / "cap.jsonl.gz", cap_lines)
    assert read_outcome(cap_path, ais=("Reason8", "BARb")) == {
        "end_reason": "shutdown",
        "end_frame": 90000,
        "winning_ally_teams": [],
        "winner_ai": "draw",
    }


def ended(reason="shutdown", frame=1800, winners=(), *, simulated=1800):
    """A result of a game capped at frame 1800, as far as its end goes."""
    return {
        "identity": {"frames": 1800, "ais": ["Reason8", "BARb"]},
        "run": {} if simulated is None else {"frames": simulated},
        "outcome": {"end_reason": reason, "end_frame": frame, "winning_ally_teams": [*winners]},
    }


@pytest.mark.parametrize(
    "result",
    [
        ended("gameover", 900, [1], simulated=900),
        ended("gameover", 1800, [0]),  # won on the cap's frame
        ended("gameover", 900, [0, 1]),  # a shared victory
        ended("gameover", 900, []),  # nobody left to win
        ended("shutdown"),
        ended("maxframe"),
    ],
)
def test_a_game_may_end_by_the_rules_or_at_its_cap(result):
    assert end_problem(result) is None


@pytest.mark.parametrize(
    ("result", "problem"),
    [
        (ended("shutdown", 900), "shutdown at frame 900, not at the cap"),
        (ended("gameover", -1, [0]), "negative frame -1"),
        (ended("maxframe", 900), "maxframe at frame 900, not at the cap"),
        (ended("shutdown", 1801, simulated=1801), "not at the cap"),
        (ended("gameover", 1801, [0], simulated=1801), "after the cap"),
        (ended("shutdown", winners=[0]), "names the winners"),
        (ended("gameover", 900, [2]), "did not play"),
        (ended("gameover", 900, [-1]), "did not play"),
        (ended("timeout"), "unknown end reason"),
        (ended(simulated=1700), "the engine ran to frame 1700"),
        (ended(simulated=None), "the engine ran to frame None"),
        ({"identity": {"frames": 1800}, "run": {"frames": 1800}}, "no end record"),
    ],
)
def test_an_end_no_game_can_have_is_named(result, problem):
    assert problem in end_problem(result)


@pytest.mark.parametrize(
    ("end", "problem"),
    [
        ({"t": "end", "f": 900, "reason": "shutdown", "winners": []}, "not at the cap"),
        (None, "no end record"),
    ],
)
def test_a_game_cut_short_is_not_ok(tmp_path, launches, monkeypatch, end, problem):
    def cut_short(args):
        lines = state_lines([])
        lines[1] = snapshot(150, [resources(0, 3, 30), resources(1, 4, 40)], [])
        lines[-1:] = [end] if end else []
        Path(args.out).write_text("".join(json.dumps(line) + "\n" for line in lines))
        return {"exit_code": 0, "timed_out": False, "desyncs": 0, "frames": 900}

    monkeypatch.setattr(evaluation_games.headless_run, "play", cut_short)
    args = suite_args(tmp_path)
    assert evaluation_games.run(args) == 1
    saved = json.loads((args.out / "001-a" / "result.json").read_text())
    assert saved["ok"] is False
    assert problem in saved["end_problem"]
    assert collect(args.out).is_empty()


def test_resume_refuses_a_saved_game_that_counted_a_premature_end(tmp_path, launches):
    args = suite_args(tmp_path)
    assert evaluation_games.run(args) == 0
    path = args.out / "001-b" / "result.json"
    saved = json.loads(path.read_text())
    saved["outcome"]["end_frame"] = 900
    path.write_text(json.dumps(saved))
    with pytest.raises(SystemExit, match="Cannot resume .*001-b: shutdown at frame 900"):
        evaluation_games.run(args)
    assert len(launches) == 2
    assert json.loads(path.read_text()) == saved


def end_record(**changes):
    return {"t": "end", "f": 900, "reason": "gameover", "winners": [0]} | changes


@pytest.mark.parametrize(
    ("ends", "problem"),
    [
        ([end_record(), end_record(winners=[1])], "2 end records"),
        ([end_record(winners=None)], "winners are None"),
        ([{"t": "end", "f": 900, "reason": "gameover"}], "winners are None"),
        ([end_record(winners=[True])], r"winners are \[True\]"),
        ([end_record(winners=[0.0])], r"winners are \[0.0\]"),
        ([end_record(winners=["0"])], r"winners are \['0'\]"),
        ([end_record(winners=[0, 0])], "name an ally team twice"),
        ([end_record(f=900.5)], "frame is 900.5"),
        ([end_record(f="900")], "frame is '900'"),
        ([end_record(f=True)], "frame is True"),
        ([end_record(f=-1)], "frame is -1"),
        ([{"t": "end", "reason": "gameover", "winners": [0]}], "frame is None"),
    ],
)
def test_an_end_record_the_widget_cannot_write_is_not_converted(tmp_path, ends, problem):
    path = write_state(tmp_path / "state.jsonl.gz", state_lines([])[:-1] + ends)
    with pytest.raises(EndRecordError, match=problem):
        tables.convert(path)
    assert not tables.converted(path)
    assert read_outcome(path) is None


def write_raw_state(path, tail):
    """A state whose end record is followed by `tail`, written as it is."""
    lines = state_lines([])[:-1] + [end_record()]
    with gzip.open(path, "wt", encoding="utf-8", newline="") as file:
        file.write("".join(json.dumps(line, separators=(",", ":")) + "\n" for line in lines) + tail)
    return path


SECOND_END = '{"t":"end","f":900,"reason":"gameover","winners":[1]}'


@pytest.mark.parametrize(
    "tail",
    [
        SECOND_END,
        f"{SECOND_END} \n",
        f"{SECOND_END}\t\r\n",
        f"\n{SECOND_END}\n",
        f"  {SECOND_END}\n",
    ],
)
def test_a_second_end_record_is_not_lost_to_the_space_around_it(tmp_path, tail):
    path = write_raw_state(tmp_path / "state.jsonl.gz", tail)
    with pytest.raises(EndRecordError, match="2 end records"):
        tables.convert(path)


@pytest.mark.parametrize("tail", [SECOND_END[:-1], '{"t":"damage","by":{}'])
def test_a_cut_off_last_line_is_left_out(tmp_path, tail):
    path = write_raw_state(tmp_path / "state.jsonl.gz", tail)
    tables.convert(path)
    assert read_outcome(path)["winning_ally_teams"] == [0]


def test_a_damaged_line_does_not_hide_what_follows_it(tmp_path):
    path = write_raw_state(tmp_path / "state.jsonl.gz", f'{{"t":"dam\n{SECOND_END}\n')
    with pytest.raises(EndRecordError, match="a line of the state cannot be read"):
        tables.convert(path)
    assert not tables.converted(path)


@pytest.mark.parametrize(
    ("ends", "problem"),
    [
        ([end_record(), end_record()], "2 end records"),
        ([end_record(winners=None)], "winners are None"),
        ([end_record(f=900.5)], "frame is 900.5"),
    ],
)
def test_a_game_with_a_broken_end_record_is_not_ok(tmp_path, launches, monkeypatch, ends, problem):
    def broken(args):
        lines = state_lines([])
        lines[1] = snapshot(150, [resources(0, 3, 30), resources(1, 4, 40)], [])
        lines[-1:] = ends
        Path(args.out).write_text("".join(json.dumps(line) + "\n" for line in lines))
        return {"exit_code": 0, "timed_out": False, "desyncs": 0, "frames": 900}

    monkeypatch.setattr(evaluation_games.tables, "convert", CONVERT)
    monkeypatch.setattr(evaluation_games.headless_run, "play", broken)
    args = suite_args(tmp_path)
    assert evaluation_games.run(args) == 1
    saved = json.loads((args.out / "001-a" / "result.json").read_text())
    assert saved["ok"] is False
    assert problem in saved["end_problem"]
    assert not tables.converted(args.out / "001-a" / evaluation_games.STATE_NAME)


def test_an_empty_state_file_fails_only_that_game(tmp_path, launches, monkeypatch):
    def empty_state(args):
        Path(args.out).write_text("", encoding="utf-8")
        return {"exit_code": 0, "timed_out": False, "desyncs": 0, "frames": 900}

    monkeypatch.setattr(evaluation_games.tables, "convert", CONVERT)
    monkeypatch.setattr(evaluation_games.headless_run, "play", empty_state)
    args = suite_args(tmp_path)
    assert evaluation_games.run(args) == 1
    saved = json.loads((args.out / "001-a" / "result.json").read_text())
    assert saved["ok"] is False
    assert "no 'header' record" in saved["end_problem"]
    assert not tables.converted(args.out / "001-a" / evaluation_games.STATE_NAME)


def rewrite_end_records(game_dir, *ends):
    path = game_dir / evaluation_games.STATE_NAME
    with gzip.open(path, "rt") as file:
        lines = [json.loads(line) for line in file]
    write_state(path, [line for line in lines if line["t"] != "end"] + list(ends))


def saved_end(game_dir):
    with gzip.open(game_dir / evaluation_games.STATE_NAME, "rt") as file:
        return next(line for line in map(json.loads, file) if line["t"] == "end")


def repeat_end_spaced(game_dir):
    path = game_dir / evaluation_games.STATE_NAME
    contradiction = json.dumps(saved_end(game_dir) | {"winners": [1]}, separators=(" ,", " : "))
    with gzip.open(path, "at") as file:
        file.write(contradiction + "\n")


def damage_a_line(game_dir):
    with gzip.open(game_dir / evaluation_games.STATE_NAME, "at") as file:
        file.write('{"t":"dam\n')


def add_table_row(game_dir):
    path = tables.table_path(game_dir / evaluation_games.STATE_NAME, "game")
    game = pl.read_parquet(path)
    pl.concat([game, game.with_columns(end_reason=pl.lit("shutdown"))]).write_parquet(path)


def drop_export(game_dir):
    (game_dir / evaluation_games.STATE_NAME).unlink()
    for table in game_dir.glob("*.parquet"):
        table.unlink()


def truncate_lines(game_dir):
    path = game_dir / evaluation_games.STATE_NAME
    path.write_bytes(path.read_bytes()[:-20])


def truncate_table(game_dir):
    path = tables.table_path(game_dir / evaluation_games.STATE_NAME, "game")
    path.write_bytes(path.read_bytes()[:-20])


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (drop_export, "the export is gone"),
        (truncate_lines, "state.jsonl.gz cannot be read or has no end record"),
        (truncate_table, "state.game.parquet cannot be read or has no end record"),
        (lambda game: rewrite_end_records(game), "state.jsonl.gz cannot be read or has no"),
        (
            lambda game: rewrite_end_records(game, saved_end(game) | {"winners": [1]}),
            "state.jsonl.gz ends otherwise than result.json says",
        ),
        # tables that an earlier version converted from the last of two records look fine
        (
            lambda game: rewrite_end_records(game, saved_end(game), saved_end(game)),
            "state.jsonl.gz: 2 end records",
        ),
        (repeat_end_spaced, "state.jsonl.gz: 2 end records"),
        (damage_a_line, "state.jsonl.gz: a line of the state cannot be read"),
        (add_table_row, "state.game.parquet: 2 rows in the game table, not one"),
    ],
)
def test_resume_refuses_a_saved_game_whose_export_no_longer_backs_it(
    tmp_path, launches, monkeypatch, damage, problem
):
    monkeypatch.setattr(evaluation_games.tables, "convert", CONVERT)
    args = suite_args(tmp_path)
    assert evaluation_games.run(args) == 0
    path = args.out / "001-b" / "result.json"
    saved = path.read_bytes()
    damage(path.parent)
    with pytest.raises(SystemExit, match=f"Cannot resume .*001-b: {problem}"):
        evaluation_games.run(args)
    assert len(launches) == 2
    assert path.read_bytes() == saved


def forget_identity(game_dir):
    (game_dir / evaluation_games.RESULT_NAME).write_text("{}")


@pytest.mark.parametrize(
    ("damage_a", "damage_b", "stops_with"),
    [
        (drop_export, add_table_row, "Cannot resume .*001-a: the export is gone"),
        (add_table_row, drop_export, "Cannot resume .*001-a: state.game.parquet: 2 rows"),
        # what stops a later game at once does not overtake an earlier game's export
        (drop_export, forget_identity, "Cannot resume .*001-a: the export is gone"),
        (lambda _: None, forget_identity, "No verified identity in .*001-b"),
    ],
)
def test_resume_names_the_first_game_in_order_that_cannot_be_reused(
    tmp_path, launches, monkeypatch, damage_a, damage_b, stops_with
):
    monkeypatch.setattr(evaluation_games.tables, "convert", CONVERT)
    monkeypatch.setattr(evaluation_games.os, "process_cpu_count", lambda: 4)
    args = suite_args(tmp_path)
    assert evaluation_games.run(args) == 0
    damage_a(args.out / "001-a")
    damage_b(args.out / "001-b")
    with pytest.raises(SystemExit, match=stops_with):
        evaluation_games.run(args)
    assert len(launches) == 2


def refuse_to_list(monkeypatch, folder):
    iterdir = Path.iterdir

    def refusing(path):
        if path == folder.resolve():
            raise PermissionError(f"{path} cannot be listed")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", refusing)


@pytest.mark.parametrize(
    ("damage_a", "raised", "stops_with"),
    [
        (drop_export, SystemExit, "Cannot resume .*001-a: the export is gone"),
        (lambda _: None, PermissionError, "001-b cannot be listed"),
    ],
)
def test_a_later_folder_that_cannot_be_listed_does_not_overtake_an_earlier_export(
    tmp_path, launches, monkeypatch, damage_a, raised, stops_with
):
    monkeypatch.setattr(evaluation_games.tables, "convert", CONVERT)
    args = suite_args(tmp_path)
    assert evaluation_games.run(args) == 0
    damage_a(args.out / "001-a")
    refuse_to_list(monkeypatch, args.out / "001-b")
    with pytest.raises(raised, match=stops_with):
        evaluation_games.run(args)
    assert len(launches) == 2


def capped_result():
    result = ended("shutdown")
    result["outcome"]["winner_ai"] = "draw"
    return result


def write_export(game_dir, *, winners=(), hits=0):
    game_dir.mkdir()
    lines = state_lines([hit(900, 0, "armcom", 2, "corak")] * hits)
    lines[-1] = {"t": "end", "f": 1800, "reason": "shutdown", "winners": list(winners)}
    write_state(game_dir / evaluation_games.STATE_NAME, lines)
    return game_dir


@pytest.mark.parametrize(("max_workers", "processes"), [(8, 3), (2, 2)])
def test_export_problems_come_in_the_order_of_the_games(
    tmp_path, monkeypatch, max_workers, processes
):
    started = []
    pool = evaluation_games.ProcessPoolExecutor

    def counted_pool(workers, **kwargs):
        started.append(workers)
        return pool(workers, **kwargs)

    monkeypatch.setattr(evaluation_games.os, "process_cpu_count", lambda: 4)
    monkeypatch.setattr(evaluation_games, "ProcessPoolExecutor", counted_pool)
    entries = [
        # takes the longest to read, so the others are done before it
        (write_export(tmp_path / "long", winners=[1], hits=50_000), capped_result()),
        (tmp_path / "gone", capped_result()),
        (write_export(tmp_path / "good"), capped_result()),
    ]
    assert list(evaluation_games.export_problems(entries, max_workers=max_workers)) == [
        "state.jsonl.gz ends otherwise than result.json says",
        "the export is gone: no state.jsonl.gz and no tables of it",
        None,
    ]
    assert started == [processes]


@pytest.mark.parametrize(("games", "max_workers"), [(0, 8), (1, 8), (3, 1)])
def test_a_single_game_or_worker_is_read_in_this_process(tmp_path, monkeypatch, games, max_workers):
    monkeypatch.setattr(evaluation_games.os, "process_cpu_count", lambda: 4)
    monkeypatch.setattr(evaluation_games, "ProcessPoolExecutor", None)  # cannot be started
    entries = [(write_export(tmp_path / str(game)), capped_result()) for game in range(games)]
    problems = evaluation_games.export_problems(entries, max_workers=max_workers)
    assert list(problems) == [None] * games


def test_collect_and_measure_again_discover_flat_and_nested_layouts(tmp_path):
    # Legacy flat layout (no "map" field in result.json)
    flat_dir = tmp_path / "flat"
    flat_game = flat_dir / "001-a"
    flat_game.mkdir(parents=True)
    lines = state_lines([hit(3000, 0, "armcom", 2, "corak")])
    lines[1:2] = [snapshot(2850, [resources(0, 3.0, 30.0), resources(2, 4.0, 40.0)], [])]
    write_state(flat_game / evaluation_games.STATE_NAME, lines)
    flat_result = {
        "game": "001-a",
        "seed": 1,
        "ais": ["Reason8", "BARb"],
        "ok": True,
        "teams": [row for row in team_rows(1, (1100.0, 1000.0)) if row["game"] == "a"],
    }
    (flat_game / evaluation_games.RESULT_NAME).write_text(json.dumps(flat_result), encoding="utf-8")
    flat_df = collect(flat_dir)
    assert flat_df.height == 2
    assert flat_df["map"].to_list() == [None, None]

    # Multi-map nested layout
    nested_dir = tmp_path / "nested"
    for map_name in ("Supreme Isthmus v2.1", "Rosetta 1.4.4"):
        game_dir = nested_dir / map_slug(map_name) / "001-a"
        game_dir.mkdir(parents=True)
        write_state(game_dir / evaluation_games.STATE_NAME, lines)
        nested_result = {
            "game": f"{map_slug(map_name)}/001-a",
            "map": map_name,
            "seed": 1,
            "ais": ["Reason8", "BARb"],
            "ok": True,
            "teams": [
                {
                    "seed": 1,
                    "game": "a",
                    "team": 0,
                    "ally_team": 0,
                    "ai": "Reason8",
                    "faction": "Armada",
                    "position": "P1",
                    "contact_frame": 3000,
                    "measured_frame": 2850,
                    "metal_income": 3.0,
                    "energy_income": 30.0,
                    "built_metal": 1000.0,
                    "built_energy": 10000.0,
                    "units": 5,
                },
                {
                    "seed": 1,
                    "game": "a",
                    "team": 2,
                    "ally_team": 1,
                    "ai": "BARb",
                    "faction": "Cortex",
                    "position": "P9",
                    "contact_frame": None,
                    "measured_frame": 2850,
                    "metal_income": 4.0,
                    "energy_income": 40.0,
                    "built_metal": 900.0,
                    "built_energy": 9000.0,
                    "units": 4,
                },
            ],
        }
        (game_dir / evaluation_games.RESULT_NAME).write_text(
            json.dumps(nested_result), encoding="utf-8"
        )

        (game_dir / "state.events.parquet").touch()
    assert len(breakdown.eval_games(nested_dir)) == 2
    nested_df = collect(nested_dir)
    assert nested_df.height == 4
    assert set(nested_df["map"].to_list()) == {"Supreme Isthmus v2.1", "Rosetta 1.4.4"}

    remeasured = measure_again_many(nested_dir, UNIT_DEFS, [2900])[2900]
    assert remeasured.height == 4
    assert set(remeasured["map"].to_list()) == {"Supreme Isthmus v2.1", "Rosetta 1.4.4"}


def test_wilson_interval():
    low, high = wilson_interval(0, 0)
    assert math.isnan(low) and math.isnan(high)

    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(1.0 - high)
    assert 0.23 < low < 0.24 and 0.76 < high < 0.77

    low_zero, high_zero = wilson_interval(0, 10)
    assert low_zero == 0.0 and 0.2 < high_zero < 0.35

    low_all, high_all = wilson_interval(10, 10)
    assert 0.65 < low_all < 0.8 and high_all == pytest.approx(1.0)


def test_report_multi_map_pairing_and_by_map_table():
    rows = []
    for map_name, built in (
        ("Supreme Isthmus v2.1", (1200.0, 1000.0)),
        ("Rosetta 1.4.4", (900.0, 1000.0)),
    ):
        for seed in (1, 2):
            for row in team_rows(seed, built):
                rows.append({"map": map_name, **row})
    teams = pl.DataFrame(rows, schema=TEAM_SCHEMA)
    paired = pairs(teams)
    # 2 maps * 2 seeds * 2 positions = 8 pairs (no cross-map pairing)
    assert paired.height == 8
    text = report(teams, when="at 10:00")
    assert "2 maps, 2 seeds, 8 pairs" in text
    assert "## By map" in text
    assert "| Rosetta 1.4.4 |" in text
    assert "| Supreme Isthmus v2.1 |" in text


def test_win_rate_lines_and_per_map_breakdown(tmp_path):
    # Regular economy run (shutdown only, full_game=False) -> no Win rate section
    econ_dir = tmp_path / "econ"
    (econ_dir / "001-a").mkdir(parents=True)
    (econ_dir / "001-a" / evaluation_games.RESULT_NAME).write_text(
        json.dumps(
            {
                "game": "001-a",
                "map": "Supreme Isthmus v2.1",
                "ok": True,
                "outcome": {
                    "end_reason": "shutdown",
                    "end_frame": 36900,
                    "winning_ally_teams": [],
                    "winner_ai": "draw",
                },
            }
        ),
        encoding="utf-8",
    )
    assert win_rate_lines(econ_dir) == []

    # Multi-map full-game run with wins, losses, and a cap
    full_dir = tmp_path / "full"
    entries = [
        # Map A: 2 wins (game a ally 0 wins, game b ally 1 wins)
        ("Supreme Isthmus v2.1", "001-a", "gameover", 36000, [0]),  # 20:00 win
        ("Supreme Isthmus v2.1", "001-b", "gameover", 54000, [1]),  # 30:00 win
        # Map B: 1 loss (game a ally 1 wins) and 1 shutdown cap
        ("Rosetta 1.4.4", "001-a", "gameover", 45000, [1]),  # 25:00 loss
        ("Rosetta 1.4.4", "001-b", "shutdown", 90000, []),  # 50:00 draw/cap
    ]
    for map_name, name, reason, end_frame, winners in entries:
        game_dir = full_dir / map_slug(map_name) / name
        game_dir.mkdir(parents=True)
        (game_dir / evaluation_games.RESULT_NAME).write_text(
            json.dumps(
                {
                    "game": f"{map_slug(map_name)}/{name}",
                    "map": map_name,
                    "full_game": True,
                    "ok": True,
                    "outcome": {
                        "end_reason": reason,
                        "end_frame": end_frame,
                        "winning_ally_teams": winners,
                        "winner_ai": "draw" if len(winners) != 1 else "Reason8",
                    },
                }
            ),
            encoding="utf-8",
        )

    lines = win_rate_lines(full_dir)
    text = "\n".join(lines)
    assert "## Win rate" in text
    # Overall: 4 games, 2 wins, 1 loss, 1 draw/cap -> decisive 66.7%, overall 50.0%, median 27:30
    assert "| overall" in text
    assert "| overall | 4 | 2 | 1 | 1 |" in text
    assert "66.7% (" in text
    assert "50.0% (" in text
    assert "| 27:30" in text
    # Per-map rows present
    assert "| Rosetta 1.4.4" in text
    assert "| Supreme Isthmus v2.1" in text


def test_installed_ais_and_require_installed_ais_valid_engine(tmp_path):
    engine_dir = tmp_path / "engine"
    install_fake_ai(engine_dir, "Reason8", version="0.1")
    install_fake_ai(engine_dir, "BARb", version="stable")
    install_fake_ai(engine_dir, "BARbLimited", version="0.1")
    install_fake_ai(engine_dir, "NullAI", version="0.1")

    assert installed_ais(engine_dir) == {"Reason8", "BARb", "BARbLimited", "NullAI"}
    require_installed_ais(engine_dir, ("Reason8", "BARbLimited"))
    require_installed_ais(engine_dir, ("BARb", "BARb"))

    # ShortName matching is case-sensitive in Recoil.
    with pytest.raises(FileNotFoundError, match="barblimited"):
        require_installed_ais(engine_dir, ("barblimited",))


def test_eval_games_fails_loudly_when_opponent_missing(tmp_path, monkeypatch):
    engine_dir = tmp_path / "engine"
    install_fake_ai(engine_dir, "Reason8", version="0.1")
    install_fake_ai(engine_dir, "BARb", version="stable")

    play_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal play_called
        play_called = True
        raise AssertionError("play_game should not be called when an AI is missing")

    monkeypatch.setattr(evaluation_games, "play_game", fail_if_called)

    args = argparse.Namespace(
        data_dir=str(tmp_path),
        game="BAR",
        engine_dir=str(engine_dir),
        map="Supreme Isthmus v2.1",
        maps=None,
        ai="Reason8",
        opponent="BARbLimited",
        sides=("Armada", "Cortex"),
        seeds="1",
        minutes=20.5,
        jobs=1,
        timeout=10,
        ai_option=[],
        out=tmp_path / "out",
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        evaluation_games.run(args)

    message = str(exc_info.value)
    assert "BARbLimited" in message
    assert str(engine_dir.resolve()) in message
    assert "BARb, Reason8" in message
    assert (
        "reason8 bot build --limits-only --short-name BARbLimited "
        f"--skirmish-dir {engine_dir.resolve() / 'AI' / 'Skirmish'}"
    ) in message
    assert not play_called


def test_eval_compare_fails_loudly_when_ai_missing_in_either_engine(tmp_path, monkeypatch):
    engine_a = tmp_path / "engine-a"
    engine_b = tmp_path / "engine-b"
    install_fake_ai(engine_a, "Reason8", version="0.1")
    install_fake_ai(engine_a, "BARb", version="stable")
    install_fake_ai(engine_b, "BARb", version="stable")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("play_game should not be called when an AI is missing")

    monkeypatch.setattr(evaluation_games, "play_game", fail_if_called)

    def make_args(*, ai_a: str, ai_b: str, dir_a: Path, dir_b: Path) -> argparse.Namespace:
        return argparse.Namespace(
            data_dir=str(tmp_path),
            game="BAR",
            engine_dir=None,
            engine_dir_a=str(dir_a),
            engine_dir_b=str(dir_b),
            map="Supreme Isthmus v2.1",
            maps=None,
            opponent="BARb",
            sides=("Armada", "Cortex"),
            seeds="1",
            minutes=20.5,
            jobs=1,
            timeout=10,
            ai_a=ai_a,
            ai_option_a=[],
            out_a=tmp_path / "out-a",
            ai_b=ai_b,
            ai_option_b=[],
            out_b=tmp_path / "out-b",
        )

    # Missing AI in engine_dir_b
    with pytest.raises(FileNotFoundError) as exc_b:
        evaluation_games.run_compare(
            make_args(ai_a="Reason8", ai_b="Reason8", dir_a=engine_a, dir_b=engine_b)
        )
    assert "Reason8" in str(exc_b.value)
    assert str(engine_b.resolve()) in str(exc_b.value)
    assert "Installed AIs: BARb" in str(exc_b.value)

    # Missing AI in engine_dir_a
    with pytest.raises(FileNotFoundError) as exc_a:
        evaluation_games.run_compare(
            make_args(ai_a="Reason8", ai_b="BARb", dir_a=engine_b, dir_b=engine_a)
        )
    assert "Reason8" in str(exc_a.value)
    assert str(engine_b.resolve()) in str(exc_a.value)


def test_installed_ais_ignores_nested_skirmish_directory(tmp_path):
    engine_dir = tmp_path / "engine"
    install_fake_ai(engine_dir, "Reason8", version="0.1")
    nested = (
        engine_dir
        / "AI"
        / "Skirmish"
        / "BARbLimited"
        / "0.1"
        / "BARbLimited"
        / "0.1"
        / "AIInfo.lua"
    )
    nested.parent.mkdir(parents=True)
    nested.write_text(
        "local infos = { { key = 'shortName', value = 'BARbLimited' } }\nreturn infos\n",
        encoding="utf-8",
    )

    assert installed_ais(engine_dir) == {"Reason8"}
    with pytest.raises(FileNotFoundError, match="BARbLimited"):
        require_installed_ais(engine_dir, ("Reason8", "BARbLimited"))


def suite_args(root, *, compare=False, nested=False):
    parser = argparse.ArgumentParser()
    if compare:
        evaluation_games.add_compare_arguments(parser)
        output = ["--out-a", str(root / "a"), "--out-b", str(root / "b")]
    else:
        add_arguments(parser)
        output = ["--out", str(root / "a")]
    maps = ["--maps", ",".join(DEFAULT_MAPS[:2])] if nested else []
    return parser.parse_args(
        ["--data-dir", str(root), "--game", "BAR", "--jobs", "1", "--seeds", "1", *maps, *output]
    )


@pytest.mark.parametrize("compare", [False, True])
def test_threads_reach_every_engine(tmp_path, launches, compare):
    args = suite_args(tmp_path, compare=compare)
    args.threads = 4
    assert (evaluation_games.run_compare if compare else evaluation_games.run)(args) == 0
    settings = [request.settings["WorkerThreadCount"] for request in launches]
    assert settings == [4] * (4 if compare else 2)


def test_threads_default_to_one_and_refuse_the_engine_default(capsys):
    parser = argparse.ArgumentParser()
    evaluation_games.add_threads_argument(parser)
    assert parser.parse_args([]).threads == 1
    with pytest.raises(SystemExit):
        parser.parse_args(["--threads", "0"])
    assert "at least 1 thread" in capsys.readouterr().err


def test_play_game_records_real_files_and_canonical_script(
    tmp_path, installed_engine, launches, monkeypatch
):
    monkeypatch.setattr(evaluation_games, "SNAPSHOT_SECONDS", 0.25)
    spec = game_specs([1], "Reason8", "BARb", ("Armada", "Cortex"))[1]
    kwargs = dict(
        out_dir=tmp_path / "out",
        map_name=DEFAULT_MAPS[0],
        game="BAR",
        data_dir=tmp_path,
        engine_dir=None,
        minutes=1,
        timeout=60,
        unit_defs=UNIT_DEFS,
        full_game=True,
    )
    options = {"reaction_delays": "off", "batch_cap": "1"}
    first = evaluation_games.play_game(spec, **kwargs, options=options)
    assert first["ok"]
    identity = first["identity"]
    assert identity["options"] == [{}, options]
    assert identity["deathmode"] == "com"
    assert identity["frames"] == 1800
    files = identity["bots"]["Reason8"]["files_sha256"]
    assert files["libSkirmishAI.so"] == hashlib.sha256(b"Reason8").hexdigest()
    assert files["reason8/policy.r8onnx"] == hashlib.sha256(b"weights").hexdigest()
    request = launches[0]
    script = evaluation_games.headless_run.with_speed(request.target.read_text(), 100)
    assert request.script == script
    assert identity["settings"] == request.settings
    assert identity["settings"]["Reason8SnapshotFrames"] == 7
    assert identity["timeout"] == request.timeout
    assert identity["script_sha256"] == hashlib.sha256(script.encode()).hexdigest()
    again = evaluation_games.play_game(
        spec, **kwargs, options=dict(reversed(options.items())), deathmode="com"
    )
    assert again == first
    with pytest.raises(SystemExit, match="options"):
        evaluation_games.play_game(spec, **kwargs, options={})
    assert len(launches) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"map": [DEFAULT_MAPS[2]]},
        {"game": "other"},
        {"ai_option": ["log_inputs=off"]},
        {"minutes": 10},
        {"opponent": "BARbLimited"},
        {"sides": ["Legion", "Cortex"]},
        {"deathmode": "builders"},
        {"full_game": True},
        {"timeout": 1},
        {"threads": 2},
    ],
)
def test_run_rejects_changed_request_without_touching_results(tmp_path, launches, change):
    args = suite_args(tmp_path)
    assert evaluation_games.run(args) == 0
    before = {path: path.read_bytes() for path in args.out.rglob("*") if path.is_file()}
    with pytest.raises(SystemExit, match="fresh output"):
        evaluation_games.run(argparse.Namespace(**(vars(args) | change)))
    assert len(launches) == 2
    assert all(path.read_bytes() == contents for path, contents in before.items())


@pytest.mark.parametrize(
    "relative",
    [
        "AI/Skirmish/Reason8/0.1/libSkirmishAI.so",
        "AI/Skirmish/Reason8/0.1/reason8/policy.r8onnx",
        "AI/Skirmish/Reason8/0.1/script/main.as",
        "AI/Skirmish/BARb/stable/config/hard.json",
        "AI/Skirmish/BARb/stable/AIOptions.lua",
        "AI/Skirmish/BARb/stable/libSkirmishAI.so",
        "spring-headless",
        "../../game.sdp",
        "../../maps/supreme_isthmus_v2.1.sd7",
    ],
)
def test_installed_files_rechecked_even_with_unchanged_manifest(
    tmp_path, installed_engine, launches, relative
):
    args = suite_args(tmp_path)
    assert evaluation_games.run(args) == 0
    path = installed_engine / relative
    path.write_bytes(b"replacement")
    with pytest.raises(SystemExit, match="Changed inputs"):
        evaluation_games.run(args)
    assert len(launches) == 2


@pytest.mark.parametrize("compare", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_resume_selects_only_requested_games_for_reports(tmp_path, launches, compare, nested):
    args = suite_args(tmp_path, compare=compare, nested=nested)
    run = evaluation_games.run_compare if compare else evaluation_games.run
    args.seeds = "2"
    assert run(args) == 0
    args.seeds = "1"
    outputs = [args.out_a, args.out_b] if compare else [args.out]
    for folder in outputs:
        for path in evaluation_games.result_paths(folder):
            (path.parent / "state.events.parquet").touch()
    launches.clear()
    assert run(args) == 0
    assert not launches
    count = 4 if nested else 2
    for folder in outputs:
        assert len(list(folder.rglob("result.json"))) == 2 * count
        assert len(evaluation_games.result_paths(folder)) == count
        assert pl.read_parquet(folder / "teams.parquet")["seed"].to_list() == [1] * (count * 2)
        assert collect(folder).height == count * 2
        assert measure_again_many(folder, UNIT_DEFS, [150])[150].height == count * 2
        assert len(load_outcomes(folder)) == count
        assert len(breakdown.eval_games(folder)) == count
        assert openings.bot_builds(folder, DEFAULT_MAPS[0]).height == 2


@pytest.mark.parametrize("nested", [False, True])
def test_comparison_checks_both_arms_before_launch(tmp_path, launches, nested):
    args = suite_args(tmp_path, compare=True, nested=nested)
    assert evaluation_games.run_compare(args) == 0
    args.out_a = tmp_path / "new"
    args.ai_option_b = ["log_inputs=off"]
    launches.clear()
    with pytest.raises(SystemExit, match="options"):
        evaluation_games.run_compare(args)
    assert not launches and not args.out_a.exists()


@pytest.mark.parametrize("option", ["army_model=on", "army_controls=general"])
def test_an_option_the_installed_ai_lacks_stops_before_launch(tmp_path, launches, option):
    args = suite_args(tmp_path)
    args.ai_option = [option]
    with pytest.raises(SystemExit, match="has no option"):
        evaluation_games.run(args)
    args = suite_args(tmp_path, compare=True)
    args.ai_option_b = [option]
    with pytest.raises(SystemExit, match="has no option"):
        evaluation_games.run_compare(args)
    assert not launches


def test_compare_checks_each_arms_options_against_its_own_build(
    tmp_path, installed_engine, launches
):
    branch = tmp_path / "branch"
    shutil.copytree(installed_engine, branch)
    menu = branch / "AI/Skirmish/Reason8/0.1/AIOptions.lua"
    menu.write_text("return { { key = 'branch_only', type = 'string', def = '' } }")
    args = suite_args(tmp_path, compare=True)
    args.engine_dir_b = str(branch)
    args.ai_option_b = ["branch_only=on"]
    assert evaluation_games.run_compare(args) == 0
    args.ai_option_a = ["branch_only=on"]
    with pytest.raises(SystemExit, match="has no option 'branch_only'"):
        evaluation_games.run_compare(args)


def test_compare_rejects_equivalent_or_nested_folders(tmp_path, launches):
    args = suite_args(tmp_path, compare=True)
    alias = tmp_path / "alias"
    alias.symlink_to(args.out_a, target_is_directory=True)
    for path in (args.out_a, alias, args.out_a / "sub", tmp_path, tmp_path / "b/../a"):
        args.out_b = path
        with pytest.raises(SystemExit, match="overlap"):
            evaluation_games.run_compare(args)
    assert not launches and not args.out_a.exists()


@pytest.mark.parametrize("contents", [None, "{", '{"ok": true, "teams": []}'])
def test_unverified_game_preserved_before_any_launch(tmp_path, launches, contents):
    args = suite_args(tmp_path)
    game = args.out / "001-b"
    game.mkdir(parents=True)
    (game / "script.txt").write_text("keep")
    if contents:
        (game / "result.json").write_text(contents)
    with pytest.raises(SystemExit, match="fresh output"):
        evaluation_games.run(args)
    assert not launches
    assert (game / "script.txt").read_text() == "keep"
    assert not (args.out / "001-a").exists()


def test_comparison_checks_replaced_candidate_before_starting_a_new_baseline(
    tmp_path, installed_engine, launches
):
    args = suite_args(tmp_path, compare=True)
    candidate = tmp_path / "candidate"
    shutil.copytree(installed_engine, candidate)
    args.engine_dir_b = str(candidate)
    assert evaluation_games.run_compare(args) == 0
    args.out_a = tmp_path / "new"
    (candidate / "AI/Skirmish/Reason8/0.1/libSkirmishAI.so").write_bytes(b"other")
    launches.clear()
    with pytest.raises(SystemExit, match="bots"):
        evaluation_games.run_compare(args)
    assert not launches and not args.out_a.exists()


def test_refuse_ambiguous_installed_player(tmp_path, installed_engine, launches):
    install_fake_ai(installed_engine, "Reason8", version="other")
    with pytest.raises(SystemExit, match="unique Reason8"):
        evaluation_games.run(suite_args(tmp_path))
    assert not launches
