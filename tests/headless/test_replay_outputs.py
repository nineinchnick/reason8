import json
import os

import polars as pl
import pytest

from reason8.headless.tables import TABLES
from reason8.openings.clean import dataset_dir
from tools.replay_outputs import write_list


def test_only_successful_clean_games_with_checked_state_are_listed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    dataset_dir().mkdir(parents=True)
    names = ["good.sdfz", "excluded.sdfz", "bad.sdfz"]
    pl.DataFrame({"replay_file_name": names, "clean": [True, False, True]}).write_parquet(
        dataset_dir() / "games.parquet"
    )
    state = tmp_path / "state"
    batch = tmp_path / "batch.jsonl"
    batch.write_text(
        "\n".join(
            [
                json.dumps({"target": "good.sdfz", "ok": True, "skipped": True}),
                json.dumps({"target": "excluded.sdfz", "ok": True}),
                json.dumps(
                    {"target": "bad.sdfz", "ok": False, "desyncs": 2, "first_desync_frame": 120}
                ),
            ]
        )
    )
    checks = tmp_path / "check.jsonl"
    checks.write_text(
        json.dumps(
            {"state_file": str(state / "date=unknown/good.jsonl.gz"), "counts": {"snapshots": 20}}
        )
    )
    listing = tmp_path / "collect.txt"
    os.utime(checks, (1, 1))
    with pytest.raises(ValueError, match="predates"):
        write_list(state, tmp_path)
    checks.touch()
    with pytest.raises(ValueError, match="no table check"):
        write_list(tmp_path / "other", tmp_path)
    assert not listing.exists()

    write_list(state, tmp_path)
    assert "bad.sdfz: desync at frame 120" in capsys.readouterr().err
    assert set(listing.read_text().splitlines()) == {
        "date=unknown/good.jsonl.gz",
        *(f"date=unknown/good.{table}.parquet" for table in TABLES),
    }


def test_all_failed_batch_publishes_an_empty_list_without_a_check_report(tmp_path):
    (tmp_path / "batch.jsonl").write_text(json.dumps({"target": "bad.sdfz", "ok": False}))
    write_list(tmp_path / "state", tmp_path)
    assert (tmp_path / "collect.txt").read_text() == ""
