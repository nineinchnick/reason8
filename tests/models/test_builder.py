"""Training and scoring the builder model on a whole-game decision table."""

from __future__ import annotations

import dataclasses

import numpy as np
import polars as pl

from reason8.models import builder


def test_the_inputs_the_game_cannot_give_are_left_out():
    config = builder.Config()
    assert "decision_index" in config.drop
    assert "ordered_reclaim" in config.drop
    assert "idle_build_power_factory" in config.drop
    assert "step_idx" not in config.drop


def steps_file(tmp_path):
    rows = pl.DataFrame(
        {
            "match_id": np.repeat(np.arange(10), 20),
            "player_slot": np.zeros(200, dtype=np.int32),
            "step_idx": np.tile(np.arange(20), 10),
            "builder_index": np.zeros(200, dtype=np.int32),
            "split": ["train"] * 160 + ["validation"] * 40,
            "unit": ["armmex"] * 200,
        },
        schema_overrides={"match_id": pl.Int64},
    )
    path = tmp_path / "steps.parquet"
    rows.write_parquet(path)
    return path


def test_training_games_are_nested_draws(tmp_path):
    path = steps_file(tmp_path)
    config = builder.Config()
    assert builder.training_games(path, dataclasses.replace(config, training_games=None)) is None
    three = builder.training_games(path, dataclasses.replace(config, training_games=3))
    six = builder.training_games(path, dataclasses.replace(config, training_games=6))
    assert len(three) == 3 and len(six) == 6
    assert set(three) <= set(six) <= set(range(8))
    rows = builder.training_split(
        path, dataclasses.replace(config, training_games=3), ["match_id", "unit"]
    )
    assert sorted(rows["match_id"].unique().to_list()) == three
    assert rows.height == 60


def test_a_share_of_the_steps(tmp_path):
    path = steps_file(tmp_path)
    config = dataclasses.replace(builder.Config(), step_share=0.5)
    rows = builder.training_split(path, config, ["match_id", "step_idx"])
    assert 50 < rows.height < 110
    assert rows.equals(builder.training_split(path, config, ["match_id", "step_idx"]))


def test_counts_of_types_a_model_does_not_know_are_other():
    frame = pl.DataFrame(
        {
            "own_done_mex": [1],
            "own_done_fus": [2],
            "own_done_other": [3],
            "ordered_mex": [4],
            "ordered_fus": [5],
            "ordered_other": [6],
            "ordered_reclaim": [7],
            "allies_building_fus": [8],
            "allies_building_other": [9],
        }
    )
    folded = builder.with_types_of(frame, {"mex", "com"})
    assert folded.row(0, named=True) == {
        "own_done_mex": 1,
        "own_done_fus": 2,
        "own_done_other": 5,
        "ordered_mex": 4,
        "ordered_fus": 5,
        "ordered_other": 11,  # the jobs are no unit type
        "ordered_reclaim": 7,
        "allies_building_fus": 8,
        "allies_building_other": 17,
    }
    assert builder.with_types_of(frame, {"mex", "fus"}).equals(frame)


def test_minute_buckets():
    frames = np.array([0, 7199, 7200, 30 * 60 * 19, 36000, 40000, 30 * 60 * 41, 30 * 60 * 95])
    assert builder.minute_buckets(frames).tolist() == [0, 0, 1, 4, 5, 5, 7, 7]


def test_only_a_whole_game_table_scores_every_step():
    assert builder.whole_game({"span": {"seconds": 1200}})
    assert not builder.whole_game({"span": {"seconds": None}})
    assert not builder.whole_game({})  # a table of openings built before the span
