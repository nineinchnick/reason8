"""Tests for the baseline of what a mission's situation predicts
(`reason8.army.own_games.baseline`)."""

import numpy as np
import polars as pl

from reason8.army.own_games import baseline


def missions(count: int = 2000, games: int = 40) -> pl.DataFrame:
    """Missions whose trade follows the enemy army alone, and a target column that is
    noise."""
    random = np.random.default_rng(1)
    enemy = random.uniform(0, 1, count)
    return pl.DataFrame(
        {
            "game": [f"game-{index % games}" for index in range(count)],
            "situation_enemy_army": enemy,
            "target_noise": random.uniform(0, 1, count),
            "trade": 1 - 2 * enemy + random.normal(0, 0.1, count),
        }
    )


def test_a_game_is_in_one_fold_and_every_fold_has_games():
    rows = missions()
    fold = baseline.game_folds(rows["game"])
    per_game = (
        pl.DataFrame({"game": rows["game"], "fold": fold})
        .group_by("game")
        .agg(pl.col("fold").n_unique())
    )
    assert per_game["fold"].max() == 1
    assert sorted(set(fold)) == list(range(baseline.FOLDS))


def test_the_situation_explains_what_it_decides_on_games_not_fitted():
    found = baseline.fit(missions(), baseline.BASELINE, threads=1)
    share, low, high = found.explained
    # the noise of 0.1 against a spread of 2 / sqrt(12) leaves about 97% to explain
    assert share > 0.9 and low < share < high
    assert len(found.folds) == baseline.FOLDS


def test_without_the_situation_nothing_is_explained():
    found = baseline.fit(missions(), (baseline.PLACE,), threads=1)
    assert found.explained[0] < 0.05
