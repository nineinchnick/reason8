"""No current selections or same-match training answers in the group comparison."""

import numpy as np
import polars as pl
from polars import col

from tools.forecast_alternatives import OBSERVATIONS, alternatives, folds


def test_replacement_matches_original_picker_without_using_target():
    observations = {name: [1.0, 2.0, 3.0, 4.0] for name in OBSERVATIONS}
    rows = pl.DataFrame(
        dict(
            match_id=[1] * 4,
            player_slot=[1] * 4,
            step_index=[0, 0, 1, 1],
            unit_id=[9, 2, 9, 2],
            repeat=[0, 1, 0, 1],
            selected=[True, False, True, False],
            **observations,
        )
    )
    probabilities = np.array([0.5, 0.9, 0.3, 0.3])
    result = alternatives(rows, probabilities)
    assert result["proposal"].to_list() == [[2, 9], [2]]
    assert result["other_motion"].to_list() == [1.5, 4.0]
    assert result["prior_motion"].to_list() == [2.0, 4.0]
    assert result.equals(alternatives(rows.with_columns(~col("selected")), probabilities))


def test_folds_hold_out_whole_games_across_maps():
    games = pl.DataFrame(dict(map=["a"] * 8 + ["b"] * 8 + ["c"] * 8, match_id=range(24)))
    groups = list(folds(pl.concat([games, games])))
    assert [len(group) for group in groups] == [8, 8, 8]
    assert sorted(sum(groups, [])) == list(range(24))
    for group in groups:
        assert games.filter(col("match_id").is_in(group))["map"].n_unique() == 3
