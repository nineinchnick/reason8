import numpy as np
import polars as pl
import xgboost
from polars.testing import assert_frame_equal

from reason8.army.retreat_trees import INPUTS, tree_margins
from tools import learned_retreat_train as retreat


def test_only_units_that_neither_left_nor_received_a_retreat_order_train_the_trees():
    rows = pl.DataFrame({"position_10s": [False, True, False], "order_10s": [False, False, True]})
    assert_frame_equal(retreat.stayed(rows), rows.head(1), check_exact=True)


def test_export_preserves_the_predictions_for_missing_and_observed_health():
    rows = np.zeros((90, len(INPUTS)), dtype=np.float32)
    rows[:, 0] = np.tile([np.nan, 10, 90], 30)
    training = xgboost.DMatrix(rows, label=rows[:, 0] < 50, nthread=1)
    model = xgboost.train({"objective": "binary:logistic", "nthread": 1}, training, 3)
    exported = retreat.tree_document(model)
    np.testing.assert_allclose(
        tree_margins(exported, rows),
        model.inplace_predict(rows, predict_type="margin"),
        atol=retreat.MARGIN_TOLERANCE,
    )
    assert retreat.DEFAULT_CUT == 0.80


def test_health_handles_fewer_than_300_rounds():
    rows = np.zeros((30, len(INPUTS)), dtype=np.float32)
    training = xgboost.DMatrix(rows, label=np.tile([0, 1], 15), nthread=1)
    model = xgboost.train({"objective": "binary:logistic", "nthread": 1}, training, 5)
    curve = {
        "train": {"logloss": [0.69, 0.65, 0.62, 0.60, 0.59]},
        "held_out": {"logloss": [0.70, 0.67, 0.65, 0.64, 0.63]},
    }
    summary = retreat.health(model, curve, pl.DataFrame({"x": range(30)}))
    assert summary["rounds"] == 5
    assert summary["held_out_loss_at_100_300_600"] == [0.63, 0.63, 0.63]


def test_retreat_export_rejects_an_old_generals_ranges(tmp_path):
    import json

    import pytest

    (tmp_path / "manifest.json").write_text(json.dumps({"unit_classes": {"file": "kinds.json"}}))
    fighter = {"class": "fighter", "range": 700, "metal": 100}
    (tmp_path / "kinds.json").write_text(json.dumps({"unit": fighter}))
    plane = {**fighter, "class": "air"}
    retreat.verify_general(tmp_path, {"units": {"unit": plane}})
    with pytest.raises(ValueError, match="disagree on unit"):
        retreat.verify_general(tmp_path, {"units": {"unit": {**plane, "range": 0}}})
