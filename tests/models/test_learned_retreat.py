import hashlib
import json
from argparse import Namespace

import numpy as np
import polars as pl
import pytest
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
    training = xgboost.DMatrix(rows, label=rows[:, 0] < 50, nthread=1, feature_names=list(INPUTS))
    model = xgboost.train({"objective": "binary:logistic", "nthread": 1}, training, 3)
    exported = retreat.tree_document(model)
    np.testing.assert_allclose(
        tree_margins(exported, rows),
        model.inplace_predict(rows, predict_type="margin"),
        atol=retreat.MARGIN_TOLERANCE,
    )
    assert retreat.DEFAULT_CUT == 0.80
    model.feature_names = list(reversed(INPUTS))
    with pytest.raises(ValueError, match="input names"):
        retreat.tree_document(model)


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
    (tmp_path / "manifest.json").write_text(json.dumps({"unit_classes": {"file": "kinds.json"}}))
    fighter = {"class": "fighter", "range": 700, "metal": 100}
    (tmp_path / "kinds.json").write_text(json.dumps({"unit": fighter}))
    plane = {**fighter, "class": "air"}
    retreat.verify_general(tmp_path, {"units": {"unit": plane}})
    with pytest.raises(ValueError, match="disagree on unit"):
        retreat.verify_general(tmp_path, {"units": {"unit": {**plane, "range": 0}}})


@pytest.fixture
def worker_export(tmp_path):
    source, army = tmp_path / "source", tmp_path / "army"
    source.mkdir()
    stats = {"metal": 50, "range": 0}
    classes = {"com": {"class": "commander", **stats}, "ck": {"class": "builder", **stats}}
    content = json.dumps(classes).encode()
    (source / "classes.json").write_bytes(content)
    entry = {"file": "classes.json", "sha256": hashlib.sha256(content).hexdigest()}
    (source / "manifest.json").write_text(json.dumps({"unit_classes": entry}))
    kinds = pl.DataFrame({"unit_def": list(classes), "worker_role": ["commander", "ground"]})
    kinds = kinds.with_columns(health=100, speed=30, metal=50, range=None)
    rows = pl.concat([worker_hits("commander", 7, 1), worker_hits("ground", 8, 3)])
    model, _ = retreat.fit(rows, rows, 3, "cpu", rounds=1)
    original = retreat.tree_document(model)
    units = {"classes": list(retreat.CLASSES), "units": {}}
    retreat.write_export(
        Namespace(general=source, out=army), {"inputs": list(INPUTS), "cut": 0.8}, original, units
    )
    return army, kinds, rows, original


@pytest.mark.parametrize(
    ("problem", "error", "message"),
    [
        ("existing output", FileExistsError, "already exists"),
        ("changed classes", ValueError, "SHA-256 differs"),
        ("different policy", ValueError, "Invalid retreat worker ck"),
        ("overlap", ValueError, "worker retreat bundle"),
    ],
)
def test_worker_export_rejects_bad_inputs_before_loading_hits(
    tmp_path, worker_export, monkeypatch, problem, error, message
):
    army, kinds, _, _ = worker_export
    out = tmp_path / "out"
    match problem:
        case "existing output":
            out.mkdir()
        case "changed classes":
            (army / "classes.json").write_text("{}")
        case "different policy":
            kinds = kinds.with_columns(metal=60)
        case "overlap":
            units = army / "retreat_units.json"
            units.write_text(json.dumps({"units": {"ck": {}}}))
            path = army / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["retreat"]["units"]["sha256"] = hashlib.sha256(units.read_bytes()).hexdigest()
            path.write_text(json.dumps(manifest))

    def unexpected(*args, **kwargs):
        pytest.fail("worker export started loading hits or training")

    monkeypatch.setattr(retreat, "moments", unexpected)
    monkeypatch.setattr(retreat, "choose_model", unexpected)
    monkeypatch.setattr(retreat.learned_retreat_data, "training_kinds", lambda *a, **kw: kinds)
    with pytest.raises(error, match=message):
        retreat.main([str(tmp_path), "--workers", "--general", str(army), "--out", str(out)])


def test_worker_training_keeps_the_army_and_exports_each_best_round(
    tmp_path, worker_export, monkeypatch
):
    from reason8.army.general_export import verify_retreat_bundle

    army, kinds, rows, original = worker_export
    out = tmp_path / "out"
    monkeypatch.setattr(retreat.learned_retreat_data, "training_kinds", lambda *a, **kw: kinds)
    monkeypatch.setattr(retreat, "moments", lambda *args, **kwargs: rows)
    retreat.main(
        [str(tmp_path), "--workers", "--general", str(army), "--out", str(out), "--device", "cpu"]
    )
    assert verify_retreat_bundle(out)["cut"] == 0.8
    units = json.loads((out / "retreat_units.json").read_text())
    assert units["workers"]["ck"]["range"] == 0.0
    trees = json.loads((out / "retreat_trees.json").read_text())
    workers = trees.pop("workers")
    assert trees == original
    report = json.loads((out / "worker_retreat_report.json").read_text())
    assert workers["commander"]["base_margin"] < 0 < workers["builders"]["base_margin"]
    for name, document in workers.items():
        summary = report[name]
        assert len(document["trees"]) == summary[f"depth {summary['chosen_depth']}"]["best_round"]
        assert summary["worst_margin_difference"] <= 1e-4


def worker_hits(role, index, deaths):
    splits = pl.DataFrame({"split": ["train", "validation", "test"]}).with_row_index("game")
    hits = pl.DataFrame({"class": role, "risk": [i < deaths for i in range(4)]}).with_row_index(
        "unit_id"
    )
    return hits.join(splits, how="cross").with_columns(
        **dict.fromkeys(INPUTS[1:-1], 0.0),
        class_index=index,
        map=pl.lit("Map"),
        frame=30,
        episode=1,
        from_frame=0,
        position_10s=False,
        order_10s=False,
        died_2s=False,
        death_frame=pl.when("risk").then(300),
        health_pct=pl.when("risk").then(60).otherwise(100),
    )
