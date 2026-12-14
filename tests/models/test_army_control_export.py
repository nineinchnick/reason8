import json

import numpy as np
import onnx
import polars as pl
import pytest
import torch
import xgboost as xgb

from tools import export_army_control as export
from tools.army_map_model import ArmyMap
from tools.forecast_army_clock import HIDDEN, Clock, RosterClock

TREE_FILES = ("selection_state.json", "selection_replacement.json")


def test_vectors_hold_for_their_files():
    report = export.check(export.SYNTHETIC)
    assert report["destination_center"] <= export.CENTER_TOLERANCE
    assert all(
        value <= export.TOLERANCE for name, value in report.items() if name != "destination_center"
    )


def test_manifest_names_every_input_in_order():
    manifest = json.loads((export.SYNTHETIC / "manifest.json").read_text())
    assert manifest["clock"]["inputs"]["history"] == export.CLOCK_INPUTS
    assert len(export.CLOCK_INPUTS) == 26
    assert manifest["selection"]["inputs"] == export.SELECTION_INPUTS
    assert len(export.SELECTION_INPUTS) == 38
    assert manifest["destination"]["inputs"]["grid"] == export.MAP_CHANNELS
    assert ArmyMap(True, True).unit[0].in_features == len(export.MAP_UNIT_INPUTS)
    assert len(export.MAP_GROUP) == 10


def test_one_clock_step_at_a_time_follows_the_sequence():
    torch.manual_seed(5)
    clock = RosterClock(Clock(len(export.CLOCK_INPUTS) - 7, True))
    for parameter in clock.adjust.parameters():
        torch.nn.init.normal_(parameter)
    clock.eval()
    history = torch.rand(3, 20, len(export.CLOCK_INPUTS))
    step = export.ClockStep(clock)
    state = torch.zeros(3, HIDDEN)
    with torch.no_grad():
        expected, _ = clock(history)
        for index in range(history.shape[1]):
            logits, probabilities, state = step(history[:, index], state)
            torch.testing.assert_close(logits, expected[:, index], atol=1e-6, rtol=0)
            torch.testing.assert_close(probabilities.sum(-1), torch.ones(3))


def test_trees_give_xgboost_margins_to_the_bit():
    rng = np.random.default_rng(4)
    rows = rng.normal(size=(2000, len(export.SELECTION_INPUTS))).astype(np.float32)
    labels = (rows[:, 0] + rows[:, 3] * rows[:, 5] > 0).astype(np.float32)
    rows[rng.random(rows.shape) < 0.2] = np.nan
    data = xgb.DMatrix(rows, label=labels)
    model = xgb.train(
        {"objective": "binary:logistic", "max_leaves": 7, "tree_method": "hist", "nthread": 1},
        data,
        8,
    )
    document = export.tree_document(model, "test")
    margin, probability = export.tree_margins(document, rows)
    expected_margin, expected_probability = export.xgboost_outputs(model, rows)
    assert np.array_equal(margin, expected_margin)
    np.testing.assert_allclose(probability, expected_probability, atol=1.2e-7, rtol=0)
    leaves = sum(feature == -1 for tree in document["trees"] for feature in tree["feature"])
    assert leaves == sum(tree.count('"leaf"') for tree in model.get_dump(dump_format="json"))


def test_trees_refuse_other_objectives():
    rows = np.random.default_rng(1).normal(size=(50, len(export.SELECTION_INPUTS)))
    model = xgb.train({"objective": "reg:squarederror"}, xgb.DMatrix(rows, label=rows[:, 0]), 2)
    with pytest.raises(ValueError, match="binary logistic"):
        export.tree_document(model, "test")


def test_first_move_needs_a_unit():
    model = export.FirstMove([0.0] * 12, [1.0] * 12, [3.0] + [0.0] * 12)
    history = torch.zeros(2, len(export.CLOCK_INPUTS))
    history[0, -7] = 1  # one finished unit
    with torch.no_grad():
        chance = model(history)
    assert chance[0] == pytest.approx(torch.tensor(3.0).sigmoid().item())
    assert chance[1] == 0


def test_tensors_keep_missing_values_and_single_precision():
    values = np.array([[0.1, np.nan], [1e-8, 3.0]], dtype=np.float32)
    document = json.loads(json.dumps(export.as_tensor(values)))
    assert document["values"][1] is None
    restored = export.tensor(document)
    assert np.array_equal(np.isnan(restored), np.isnan(values))
    assert np.array_equal(restored[~np.isnan(values)], values[~np.isnan(values)])
    assert export.tensor(export.as_tensor(np.array([True, False]))).dtype == np.bool_


def test_selection_vectors_include_missing_inputs():
    frame = pl.DataFrame(
        {
            **{name: [1.0, 2.0, 3.0] for name in export.SELECTION_INPUTS},
            "match_id": [1, 1, 2],
            "player_slot": [0, 0, 0],
            "step_index": [0, 0, 0],
        }
    ).with_columns(pl.Series("gap", [1.0, None, 3.0]))
    rows = export.selection_vectors(frame, decisions=1)
    assert rows.shape == (3, len(export.SELECTION_INPUTS))
    assert np.isnan(rows[2, export.SELECTION_INPUTS.index("gap")])


def test_fixtures_are_what_write_synthetic_writes(tmp_path):
    """Rewrite the committed fixtures with `write_synthetic()` when this fails."""
    export.write_synthetic(tmp_path)
    for name in ("manifest.json", "vectors.json", *TREE_FILES):
        expected = json.loads((export.SYNTHETIC / name).read_text())
        assert_same(json.loads((tmp_path / name).read_text()), expected, name)
    for name in ("clock.onnx", "first_move.onnx", "destination.onnx"):
        written = onnx.load(tmp_path / name)
        committed = onnx.load(export.SYNTHETIC / name)
        assert graph_bytes(written) == graph_bytes(committed), name


def assert_same(actual, expected, where):
    """Equal JSON documents, numbers within the export's tolerance; file hashes are left out
    since the ONNX files carry the exporting checkout's paths."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), where
        for key in expected:
            if key != "sha256":
                assert_same(actual[key], expected[key], f"{where}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), where
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            assert_same(left, right, f"{where}[{index}]")
    elif isinstance(expected, float) and isinstance(actual, float):
        assert export.difference(actual, expected) <= export.TOLERANCE, where
    else:
        assert actual == expected, where


def graph_bytes(model) -> bytes:
    """The graph without the source paths and stack traces the exporter records."""
    for node in model.graph.node:
        node.ClearField("metadata_props")
        node.doc_string = ""
    model.ClearField("metadata_props")
    model.graph.doc_string = ""
    return model.graph.SerializeToString(deterministic=True)
