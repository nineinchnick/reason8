"""Read saved commands independently of the experiments that use them."""

import json

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from reason8.army import orders
from tools import army_clock, army_clock_roster, army_selection


def test_roster_checks_format_before_resolving_timelines(tmp_path):
    (tmp_path / "manifest.json").write_text('{"format": "unknown"}')
    with pytest.raises(ValueError, match="Expected player army orders"):
        army_clock_roster.build(tmp_path, tmp_path / "windows", tmp_path / "out")


def test_only_timeline_readers_require_the_original_policy_build(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    manifest = {
        "format": orders.FORMAT,
        "policy_table": {"name": "policy", "built_at": "original"},
        "repeat_frames": army_clock.WIDTH,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    policy = tmp_path / "datasets" / "policy"
    policy.mkdir(parents=True)
    (policy / "manifest.json").write_text('{"built_at": "replacement"}')
    assert orders.read_manifest(tmp_path) == manifest
    with pytest.raises(ValueError, match="different builds"):
        army_selection.load(tmp_path)
    with pytest.raises(ValueError, match="different builds"):
        army_clock_roster.build(tmp_path, tmp_path / "windows", tmp_path / "out")
    (policy / "manifest.json").write_text('{"built_at": "original"}')
    assert orders.policy_table(manifest) == policy


def test_development_games_are_unique_and_cover_both_splits(tmp_path):
    games = pl.DataFrame({"match_id": [13, 1], "split": ["validation", "train"]})
    path = tmp_path / "games.parquet"
    games.write_parquet(path)
    assert_frame_equal(orders.read_development_games(tmp_path), games.reverse())
    for invalid in [games.head(1), pl.concat([games, games])]:
        invalid.write_parquet(path)
        with pytest.raises(ValueError, match="unique training and validation"):
            orders.read_development_games(tmp_path)


def test_packet_file_must_contain_only_the_requested_game(tmp_path):
    directory = tmp_path / "train"
    directory.mkdir()
    packets = pl.DataFrame({"match_id": [1], "split": ["train"]})
    path = directory / "1.parquet"
    packets.write_parquet(path)
    assert_frame_equal(orders.read_packets(tmp_path, "train", 1), packets)
    for invalid in [
        packets.clear(),
        packets.with_columns(match_id=2),
        packets.with_columns(split=pl.lit("validation")),
    ]:
        invalid.write_parquet(path)
        with pytest.raises(ValueError, match="Incorrect army orders"):
            orders.read_packets(tmp_path, "train", 1)
    with pytest.raises(ValueError, match="Incorrect split"):
        orders.read_packets(tmp_path, "validation", 1)
