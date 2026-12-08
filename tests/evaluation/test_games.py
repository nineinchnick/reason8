"""Tests for `reason8 eval games` and `reason8 eval report` (no engine needed)."""

import argparse
import json
import math
import threading

import numpy as np
import polars as pl
import pytest

from reason8.evaluation import fights as evaluation_fights
from reason8.evaluation import games as evaluation_games
from reason8.evaluation.games import (
    TEAM_SCHEMA,
    CompareTask,
    game_specs,
    interleave_tasks,
    measure_again_many,
    parse_seeds,
    team_measures,
)
from reason8.evaluation.report import pairs, report, seeds_for, share_interval
from reason8.game.unitdefs import UnitDef
from tests.openings.test_contact import hit, state_lines, write_state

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


def test_run_compare_interleaves_with_memory_guard_and_writes_both_dirs(tmp_path, monkeypatch):
    out_a = tmp_path / "baseline"
    out_b = tmp_path / "candidate"
    monkeypatch.setattr(evaluation_games, "game_unit_defs", lambda data_dir, game: UNIT_DEFS)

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
        ai_a="Reason8",
        ai_option_a=["army_model=off"],
        out_a=out_a,
        ai_b="Reason8",
        ai_option_b=["army_model=on"],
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
    assert call_order[0][2]["army_model"] == "off"
    assert call_order[1][2]["army_model"] == "on"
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
