import numpy as np
import polars as pl
import xgboost

from tools import learned_retreat_train as retreat


def test_only_units_that_neither_left_nor_received_a_retreat_order_train_the_trees():
    rows = pl.DataFrame({"position_10s": [False, True, False], "order_10s": [False, False, True]})
    assert retreat.stayed(rows).equals(rows.head(1))


def test_export_preserves_the_predictions_for_missing_and_observed_health():
    rows = np.zeros((90, len(retreat.INPUTS)), dtype=np.float32)
    rows[:, 0] = np.tile([np.nan, 10, 90], 30)
    training = xgboost.DMatrix(rows, label=rows[:, 0] < 50, nthread=1)
    model = xgboost.train({"objective": "binary:logistic", "nthread": 1}, training, 3)
    exported = retreat.tree_document(model)
    np.testing.assert_allclose(
        retreat.tree_margins(exported, rows),
        model.inplace_predict(rows, predict_type="margin"),
        atol=retreat.MARGIN_TOLERANCE,
    )
    assert retreat.DEFAULT_CUT == 0.80
