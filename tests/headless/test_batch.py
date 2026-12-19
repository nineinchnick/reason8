"""Tests for the batch's list of replays."""

import argparse
import json
from pathlib import Path
from threading import Event

import pytest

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


@pytest.mark.parametrize("failure", [OSError("disk full"), SystemExit("no engine"), None])
def test_failed_replay_fails_batch_and_keeps_other_results(tmp_path, monkeypatch, capsys, failure):
    def play(replay, target, options):
        if replay == broken and failure is not None:
            raise failure
        return {"target": replay.name, "ok": replay != broken}

    broken = tmp_path / "2026-11-01_broken.sdfz"
    other = tmp_path / "2026-11-01_other.sdfz"
    monkeypatch.setattr(batch, "play", play)
    parser = argparse.ArgumentParser()
    batch.add_arguments(parser)
    arguments = [
        "--data-dir",
        str(tmp_path / "bar"),
        "--out-dir",
        str(tmp_path / "state"),
        "--no-fetch",
        "--jobs",
        "1",
        str(broken),
        str(other),
    ]

    assert batch.run(parser.parse_args(arguments)) == 1
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(results) == 2
    by_target = {result["target"]: result for result in results}
    assert by_target[other.name]["ok"] is True
    assert by_target[broken.name]["ok"] is False
    if failure is not None:
        assert str(failure) in by_target[broken.name]["error"]


def test_batch_streams_completed_games_while_fetching_the_next(tmp_path, monkeypatch):
    first = tmp_path / "2026-11-01_first.sdfz"
    second = tmp_path / "2026-11-01_second.sdfz"
    reported = Event()
    targets = []

    def fetch_content(data_dir, replay):
        if replay == second:
            assert reported.wait(timeout=5)
        return []

    def record(line, *, flush):
        assert flush
        targets.append(json.loads(line)["target"])
        reported.set()

    def play(replay, target, options):
        return {"target": replay.name, "ok": True}

    monkeypatch.setattr(batch, "fetch_content", fetch_content)
    monkeypatch.setattr(batch, "play", play)
    monkeypatch.setattr(batch, "print", record, raising=False)
    parser = argparse.ArgumentParser()
    batch.add_arguments(parser)
    arguments = [
        "--data-dir",
        str(tmp_path / "bar"),
        "--out-dir",
        str(tmp_path / "state"),
        str(first),
        str(second),
    ]
    assert batch.run(parser.parse_args(arguments)) == 0
    assert targets == [first.name, second.name]
