import json

import numpy as np
import onnx

from reason8.policy import export


def test_vectors_hold_for_their_file():
    assert export.check_vectors(export.VECTORS)


def test_file_evaluates_to_the_same_logits(tmp_path):
    model, inputs = export.synthetic_model(seed=3)
    path = tmp_path / "policy.r8onnx"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {"0.9": 45.5}})
    policy = export.OnnxPolicy.load(path)
    batch = export.synthetic_batch(inputs, 3, seed=4)
    expected = export.decision_vectors(model, batch, orders=2)
    for sample, written in enumerate(expected):
        got = policy.evaluate_decision(
            {name: batch[name][sample : sample + 1] for name in export.SAMPLE_ARRAYS},
            written["orders"],
        )
        for first, second in zip(written["orders"], got, strict=True):
            for head in ("what", "stop", "facing", "target", "spot", "anchors", "cell"):
                assert np.allclose(first[head], second[head], rtol=1e-3, atol=1e-3), head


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
    header_end = 12 + int.from_bytes(data[8:12], "little")
    encoder = json.loads(data[12:header_end])["models"]["encode"]
    start = header_end + encoder["offset"]
    model = onnx.load_from_string(data[start : start + encoder["size"]])
    return [(value.name, value.type.tensor_type) for value in model.graph.input]


def test_header_names_the_state_format_of_the_entities(tmp_path):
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


def test_a_file_with_attention_evaluates_to_the_same_logits(tmp_path):
    model, inputs = export.synthetic_model(seed=3, attention=True)
    path = tmp_path / "policy.r8onnx"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    policy = export.OnnxPolicy.load(path)
    batch = export.synthetic_batch(inputs, 3, seed=4)
    expected = export.decision_vectors(model, batch, orders=2)
    for sample, written in enumerate(expected):
        got = policy.evaluate_decision(
            {name: batch[name][sample : sample + 1] for name in export.SAMPLE_ARRAYS},
            written["orders"],
        )
        for first, second in zip(written["orders"], got, strict=True):
            for head in ("what", "stop", "facing", "target", "spot", "anchors", "cell"):
                assert np.allclose(first[head], second[head], rtol=1e-3, atol=1e-3), head
