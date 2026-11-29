"""Tests for measuring a trial of a state format."""

import json

from reason8.analysis import state_trial
from reason8.headless import tables
from tests.headless.test_tables import lines_v8, write_state


def test_verify_checks_each_game_once_and_prunes(tmp_path):
    trial = tmp_path / "trial"
    path = write_state(trial / "state" / "date=2026-11-21" / "2026-11-21_game.jsonl.gz", lines_v8())
    tables.convert(path)
    assert state_trial.verify(trial, prune=True, log=lambda message: None) == 1
    assert not path.exists() and tables.converted(path)
    assert state_trial.verify(trial, prune=True, log=lambda message: None) == 0
    (row,) = state_trial.read_json_lines(trial / "checks.jsonl")
    assert row["replay"] == "2026-11-21_game"
    assert row["checks"]["army"]["queues"]["rows"] == 4
    assert row["bytes_by_kind"]["dmg"] > 0


def test_cost_rows_pair_each_game_with_its_earlier_run(tmp_path):
    trial = tmp_path / "trial"
    trial.mkdir()
    game = {
        "target": "2026-11-21_game.sdfz",
        "replay_map": "M",
        "ok": True,
        "desyncs": 0,
        "frames": 54000,
        "wall_seconds": 900.0,
        "cpu_seconds": 950.0,
        "load_seconds": 40.0,
        "sim_seconds": 850.0,
        "minute_seconds": [float(minute * 20) for minute in range(31)],
        "widget_seconds": 5.0,
        "peak_rss_mb": 6144,
        "state_bytes": 10_000_000,
        "tables": {"units": 1_000_000, "game": 30_000},
    }
    (trial / "batch.log").write_text(json.dumps(game) + "\n" + '{"target": "x", "skipped": true}\n')
    baseline = tmp_path / "batch-v7.log"
    earlier = {**game, "frames": 36000, "wall_seconds": 300.0, "tables": {"units": 400_000}}
    baseline.write_text(json.dumps(earlier) + "\n")
    rows = state_trial.cost_rows(trial, baseline)
    assert rows.height == 1
    row = rows.row(0, named=True)
    assert (row["minutes"], row["sim_20"], row["v7_wall"], row["v7_minutes"]) == (30, 400, 300, 20)
    assert row["tables_mb"] == 1.03 and row["table_units"] == 1_000_000
