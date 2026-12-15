"""Use the player's past at the interval boundary, including held commands."""

import numpy as np
import polars as pl
import torch
from polars import col
from polars.testing import assert_series_equal

from reason8.context import views_sql
from tools.army_clock import windows
from tools.forecast_army_clock import Clock, evaluate, features, proposal


def packets():
    return pl.DataFrame(
        dict(
            player_slot=[1] * 7,
            step_index=[0, 0, 1, 1, 2, 3, 4],
            frame=[3, 6, 7, 7, 8, 18, 24],
            gesture_seq=[1, 2, 3, 3, 5, 6, 7],
            command=["MOVE"] * 5 + ["FIGHT", "MOVE"],
            origin=["formation"] * 7,
            shift=[False] * 7,
            unit_ids=[[10], [10], [11], [12], [10], [11], [10]],
            params=[[float(x), 0.0, 10.0] for x in range(7)],
        )
    )


def test_window_counts_first_new_step_only_and_keeps_quiet_players():
    with views_sql.temporary_database(threads=1) as db:
        rows = windows(db, packets(), pl.DataFrame({"team": [1, 2]}), end=24)
    assert rows["start"].to_list() == [0, 6, 12, 18] * 2
    assert rows["label"].to_list() == [2, 3, 0, 1, 0, 0, 0, 0]
    assert rows["step_index"].to_list()[:4] == [0, 1, None, 3]
    assert rows["last_move_frame"].to_list()[:4] == [None, 3, 8, 8]
    assert rows["last_move_frame"].to_list()[4:] == [None] * 4
    assert rows["updates"][2] == 3
    assert rows["orders"][2] == 2


def test_future_packets_and_labels_cannot_change_past_inputs():
    def earlier(rows):
        with views_sql.temporary_database(threads=1) as db:
            return windows(db, rows, pl.DataFrame({"team": [1]}), end=24).head(2)

    original = earlier(packets())
    short = earlier(packets().filter(col("frame") < 6))
    assert original["label"][1] != short["label"][1]
    np.testing.assert_array_equal(features(original), features(short))


def test_memory_carries_across_chunks_without_looking_ahead():
    model = Clock(3, True)
    inputs = torch.randn(2, 8, 3)
    whole, _ = model(inputs)
    first, state = model(inputs[:, :3])
    second, _ = model(inputs[:, 3:], state)
    torch.testing.assert_close(torch.cat([first, second], 1), whole)


def test_switch_ranking_is_conditional_on_proposed_moves():
    probabilities = np.array([[0.2, 0, 0.4, 0.4], [0.4, 0, 0.25, 0.35], [0.5, 0, 0, 0.5]])
    actions, _ = proposal(probabilities, 2, 1)
    assert actions.tolist() == [2, 3, 0]
    train = pl.DataFrame({"label": [2, 3, 0]})
    changed = pl.DataFrame({"label": [2, 0, 0]})
    a, cuts = evaluate(train, probabilities, train, probabilities)
    b, other = evaluate(train, probabilities, changed, probabilities)
    assert cuts == other
    assert_series_equal(a["calibrated"], b["calibrated"], check_exact=True)
    assert b["ranked"].to_list() == [2, 0, 0]


def test_training_round_trip_writes_both_comparisons(tmp_path, monkeypatch):
    from tools import forecast_army_clock as clock

    monkeypatch.setattr(clock, "PASSES", 1)
    with views_sql.temporary_database(threads=1) as db:
        data = windows(db, packets(), pl.DataFrame({"team": [1]}), end=24)
    inputs = torch.from_numpy(features(data)).unsqueeze(0)
    labels = torch.tensor(data["label"].to_list()).unsqueeze(0)
    split = data.with_columns(pl.lit("test").alias("map")), inputs, labels
    for memory, name in [(True, "memory"), (False, "latest")]:
        clock.fit(split, split, memory, tmp_path)
        result = pl.read_parquet(tmp_path / f"{name}.parquet")
        assert (result["ranked"] >= 2).sum() == 2
        assert (result["ranked"] == 3).sum() == 1
