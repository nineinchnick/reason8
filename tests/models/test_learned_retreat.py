import numpy as np
import polars as pl
import pytest
import xgboost
from polars.testing import assert_frame_equal

from tools import learned_retreat_train as retreat


def test_only_units_that_neither_left_nor_received_a_retreat_order_train_the_trees():
    rows = pl.DataFrame({"position_10s": [False, True, False], "order_10s": [False, False, True]})
    assert_frame_equal(retreat.stayed(rows), rows.head(1), check_exact=True)


@pytest.mark.parametrize("inputs", [retreat.LEGACY_INPUTS, retreat.INPUTS])
def test_export_preserves_the_predictions_for_missing_and_observed_health(inputs):
    rows = np.zeros((90, len(inputs)), dtype=np.float32)
    rows[:, -1] = np.tile([np.nan, 10, 90], 30)
    training = xgboost.DMatrix(rows, label=rows[:, -1] < 50, nthread=1)
    model = xgboost.train({"objective": "binary:logistic", "nthread": 1}, training, 3)
    exported = retreat.tree_document(model)
    assert exported["inputs"] == list(inputs)
    np.testing.assert_allclose(
        retreat.tree_margins(exported, rows),
        model.inplace_predict(rows, predict_type="margin"),
        atol=retreat.MARGIN_TOLERANCE,
    )
    assert retreat.DEFAULT_CUT == 0.80


def test_health_handles_fewer_than_300_rounds():
    rows = np.zeros((30, len(retreat.INPUTS)), dtype=np.float32)
    training = xgboost.DMatrix(rows, label=np.tile([0, 1], 15), nthread=1)
    model = xgboost.train({"objective": "binary:logistic", "nthread": 1}, training, 5)
    curve = {
        "train": {"logloss": [0.69, 0.65, 0.62, 0.60, 0.59]},
        "held_out": {"logloss": [0.70, 0.67, 0.65, 0.64, 0.63]},
    }
    summary = retreat.health(model, curve, pl.DataFrame({"x": range(30)}))
    assert summary["rounds"] == 5
    assert summary["held_out_loss_at_100_300_600"] == [0.63, 0.63, 0.63]
