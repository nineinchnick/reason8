"""Tests for the batch's list of replays."""

import argparse
from pathlib import Path

from reason8.headless import batch


def test_read_list_skips_comments_and_empty_lines(tmp_path):
    listed = tmp_path / "replays.txt"
    listed.write_text(
        "# from the context sample\n"
        "/replays/date=2026-11-01/a.sdfz\n"
        "\n"
        "  /replays/date=2026-11-02/b.sdfz  \n"
        "#/replays/date=2026-11-03/c.sdfz\n"
    )
    assert batch.read_list(listed) == [
        Path("/replays/date=2026-11-01/a.sdfz"),
        Path("/replays/date=2026-11-02/b.sdfz"),
    ]


def test_play_passes_the_options_to_the_engine_run_and_keeps_the_state(tmp_path, monkeypatch):
    seen = {}

    def fake_play(arguments):
        seen["arguments"] = arguments
        Path(arguments.out).write_text('{"t":"header"}\n')
        return {"exit_code": 0, "timed_out": False, "desyncs": 0}

    monkeypatch.setattr(batch.headless_run, "play", fake_play)
    monkeypatch.setattr(batch.tables, "convert", lambda path: {"bytes": {"game": 1}})
    target = tmp_path / "date=2026-11-01" / "a.jsonl.gz"
    target.parent.mkdir()
    options = batch.PlayOptions(
        data_dir=tmp_path / "bar", max_frame=36000, timeout=60, settings=("A=1",)
    )
    result = batch.play(tmp_path / "a.sdfz", target, options)
    assert result["ok"] and result["state_file"] == str(target) and target.is_file()
    arguments = seen["arguments"]
    assert (arguments.max_frame, arguments.timeout, arguments.set) == (36000, 60, ["A=1"])
    assert arguments.data_dir == str(tmp_path / "bar") and arguments.snapshots


def test_a_game_with_tables_but_no_state_file_is_not_played_again(tmp_path, monkeypatch, capsys):
    out = tmp_path / "state"
    stem = out / "date=2026-11-01" / "2026-11-01_a"
    stem.parent.mkdir(parents=True)
    batch.tables.table_path(stem, "game").write_bytes(b"")  # pruned: tables only
    monkeypatch.setattr(batch, "fetch_content", lambda *arguments: [])
    monkeypatch.setattr(batch, "play", lambda *arguments: {"ok": True, "played": True})
    replay = tmp_path / "replays" / "date=2026-11-01" / "2026-11-01_a.sdfz"
    arguments = ["--data-dir", str(tmp_path / "bar"), "--out-dir", str(out), str(replay)]
    parser = argparse.ArgumentParser()
    batch.add_arguments(parser)
    assert batch.run(parser.parse_args(arguments)) == 0
    assert '"skipped": true, "converted": false' in capsys.readouterr().out
