import json
from dataclasses import replace

import numpy as np
import onnx
import pytest
import torch

from reason8.policy import export, network


def test_vectors_hold_for_their_file():
    assert export.check_vectors(export.VECTORS)


@pytest.mark.parametrize(
    ("attention", "skill_quantiles"),
    [(False, {"0.9": 45.5}), (True, {})],
    ids=["plain", "attention"],
)
def test_file_evaluates_to_the_same_logits(tmp_path, attention, skill_quantiles):
    model, inputs = export.synthetic_model(seed=3, attention=attention)
    path = tmp_path / "policy.r8onnx"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": skill_quantiles})
    policy = export.OnnxPolicy.load(path)
    batch = export.synthetic_batch(inputs, 3, seed=4)
    expected = export.decision_vectors(model, batch, orders=2)
    for sample, written in enumerate(expected):
        got = policy.evaluate_decision(
            {name: batch[name][sample : sample + 1] for name in export.SAMPLE_ARRAYS},
            written["orders"],
        )
        for expected_order, actual_order in zip(written["orders"], got, strict=True):
            for head in ("what", "stop", "facing", "target", "spot", "anchors", "cell"):
                np.testing.assert_allclose(
                    actual_order[head],
                    expected_order[head],
                    rtol=1e-3,
                    atol=1e-3,
                    equal_nan=False,
                    err_msg=head,
                )


def test_the_file_limits_extreme_numbers_as_the_network_does(tmp_path):
    model, inputs = with_clip(6.0)
    path = tmp_path / "clipped.r8onnx"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    assert export.read_header(path)["shape"]["numeric_clip"] == 6.0
    assert "Clip" in _encoder_operators(path)
    policy = export.OnnxPolicy.load(path)
    batch = {
        name: array[:1]
        for name, array in export.synthetic_batch(inputs, 1, seed=4).items()
        if name in export.SAMPLE_ARRAYS
    }

    def encoded(sigma):
        spiked = batch | {"numeric": _numbers_off_the_mean(model, sigma)}
        with torch.no_grad():
            expected, _ = model.encode({name: torch.tensor(a) for name, a in spiked.items()})
        found = policy.encode(spiked)
        np.testing.assert_allclose(found["torso"], expected.numpy(), rtol=0, atol=1e-5)
        return found

    # six deviations come out a rounding error below the clip, seven above it
    limit, beyond, spike = encoded(6.0), encoded(7.0), encoded(50.0)
    for name in limit:
        np.testing.assert_array_equal(spike[name], beyond[name], err_msg=name)
        np.testing.assert_allclose(spike[name], limit[name], rtol=0, atol=1e-5, err_msg=name)
    assert not np.allclose(encoded(3.0)["torso"], limit["torso"])


def test_a_policy_without_a_clip_exports_as_before(tmp_path):
    model, inputs = with_clip(None)
    path = tmp_path / "unlimited.r8onnx"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    committed = export.VECTORS.with_suffix(export.SUFFIX)
    shape_before = export.read_header(committed)["shape"]
    assert shape_before.pop("scaled_pointers") is False  # a former switch, no longer written
    assert export.read_header(path)["shape"] == shape_before
    assert _encoder_operators(path) == _encoder_operators(committed)


def with_clip(clip):
    """The small random network with `clip`; the weights are the same for every clip."""
    model, inputs = export.synthetic_model()
    clipped = network.Policy(replace(model.shape, numeric_clip=clip))
    clipped.load_state_dict(model.state_dict())
    return clipped.eval(), inputs


def _numbers_off_the_mean(model, sigma):
    signs = np.resize([1.0, -1.0], model.shape.numeric)
    numbers = model.numeric_mean.numpy() + signs * sigma * model.numeric_scale.numpy()
    return numbers[np.newaxis].astype(np.float32)


def test_header_names_the_inputs(tmp_path):
    model, inputs = export.synthetic_model()
    path = tmp_path / "policy.r8onnx"
    size = export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    data = path.read_bytes()
    assert size == len(data)
    assert data[:8] == export.MAGIC
    length = int.from_bytes(data[8:12], "little")
    header = json.loads(data[12 : 12 + length])
    assert header["format"] == export.FORMAT
    assert header["inputs"]["answers"] == inputs["answers"]
    assert set(header["models"]) == {"encode", "order", "heads", "cell"}
    payload = data[12 + length :]
    assert len(payload) == header["model_bytes"]
    native_example = export.VECTORS.with_suffix(export.SUFFIX).read_bytes()
    assert _encoder_inputs(data) == _encoder_inputs(native_example)
    for meta in header["models"].values():
        proto = onnx.load_from_string(payload[meta["offset"] : meta["offset"] + meta["size"]])
        onnx.checker.check_model(proto)


def _encoder_inputs(data):
    return [(value.name, value.type.tensor_type) for value in _encoder(data).graph.input]


def _encoder_operators(path):
    return [node.op_type for node in _encoder(path.read_bytes()).graph.node]


def _encoder(data):
    header_end = 12 + int.from_bytes(data[8:12], "little")
    encoder = json.loads(data[12:header_end])["models"]["encode"]
    start = header_end + encoder["offset"]
    return onnx.load_from_string(data[start : start + encoder["size"]])


def test_header_names_the_state_format_of_the_entities(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "_onnx_subgraphs", lambda _model: {})
    model, inputs = export.synthetic_model()
    extra = {"name": "test", "skill_quantiles": {}}
    export.write_file(tmp_path / "old.r8onnx", model, inputs, extra)
    export.write_file(tmp_path / "new.r8onnx", model, inputs, extra, entities_format=8)
    # a file that does not say is of format 7 to the library
    assert "state_format" not in export.read_header(tmp_path / "old.r8onnx")["settings"]
    assert export.read_header(tmp_path / "new.r8onnx")["settings"]["state_format"] == 8


def test_attention_vectors_hold_for_their_file():
    assert export.read_header(export.ATTENTION_VECTORS.with_suffix(export.SUFFIX))["shape"][
        "attention_layers"
    ]
    assert export.check_vectors(export.ATTENTION_VECTORS)
