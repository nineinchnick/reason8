import json
from dataclasses import replace

import numpy as np
import onnx
import pytest

from reason8.policy import export


def test_vectors_hold_for_their_file():
    assert export.check_vectors(export.VECTORS)


@pytest.mark.parametrize(
    ("attention", "factory", "skill_quantiles"),
    [(False, False, {"0.9": 45.5}), (True, False, {}), (True, True, {})],
    ids=["plain", "attention", "factory"],
)
def test_file_evaluates_to_the_same_logits(tmp_path, attention, factory, skill_quantiles):
    model, inputs = export.synthetic_model(seed=3, attention=attention, factory=factory)
    path = tmp_path / "policy.r8onnx"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": skill_quantiles})
    policy = export.OnnxPolicy.load(path)
    batch = export.synthetic_batch(inputs, 3, seed=4)
    expected = export.decision_vectors(model, batch, orders=2)
    order_heads = ["what", "stop", "facing", "target", "spot", "anchors", "cell"]
    if factory:
        order_heads += ["repeat", "replace"]
    for sample, written in enumerate(expected):
        sample_inputs = {name: batch[name][sample : sample + 1] for name in export.SAMPLE_ARRAYS}
        encoded = policy.encode(sample_inputs)
        assert ("change" in encoded) == ("change" in written) == factory
        if factory:
            np.testing.assert_allclose(
                encoded["change"], written["change"], rtol=1e-3, atol=1e-3, equal_nan=False
            )
        got = policy.evaluate_decision(sample_inputs, written["orders"])
        for expected_order, actual_order in zip(written["orders"], got, strict=True):
            assert sorted(actual_order) == sorted(order_heads)
            for head in order_heads:
                np.testing.assert_allclose(
                    actual_order[head],
                    expected_order[head],
                    rtol=1e-3,
                    atol=1e-3,
                    equal_nan=False,
                    err_msg=head,
                )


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


def test_a_policy_that_answers_about_queues_has_a_format_older_libraries_refuse():
    plain, _ = export.synthetic_model(attention=True)
    factory, _ = export.synthetic_model(factory=True)
    assert export.file_format(plain.shape) == export.FORMAT
    assert export.file_format(factory.shape) == export.FACTORY_FORMAT != export.FORMAT
    for answer in ("factory_change", "factory_repeat", "factory_replace"):
        assert export.file_format(replace(plain.shape, **{answer: True})) == export.FACTORY_FORMAT


def test_factory_vectors_hold_for_their_file():
    header = export.read_header(export.FACTORY_VECTORS.with_suffix(export.SUFFIX))
    assert header["format"] == export.FACTORY_FORMAT
    assert export.check_vectors(export.FACTORY_VECTORS)


def _with_header(source, target, change):
    data = source.read_bytes()
    start = len(export.MAGIC) + 4
    length = int.from_bytes(data[len(export.MAGIC) : start], "little")
    header = json.loads(data[start : start + length])
    change(header)
    text = json.dumps(header).encode()
    payload = data[start + length :]
    target.write_bytes(export.MAGIC + len(text).to_bytes(4, "little") + text + payload)
    return target


@pytest.mark.parametrize("vectors", [export.VECTORS, export.FACTORY_VECTORS])
@pytest.mark.parametrize("answer", ["factory_change", "factory_replace", "factory_repeat"])
def test_a_file_whose_shape_and_graphs_differ_is_refused(tmp_path, vectors, answer):
    def change(header):
        header["format"] = export.FACTORY_FORMAT
        header["shape"][answer] = not header["shape"].get(answer, False)

    path = _with_header(vectors.with_suffix(export.SUFFIX), tmp_path / "p.r8onnx", change)
    with pytest.raises(ValueError, match="its graphs give"):
        export.OnnxPolicy.load(path)


@pytest.mark.parametrize(
    ("vectors", "wrong"),
    [(export.VECTORS, export.FACTORY_FORMAT), (export.FACTORY_VECTORS, export.FORMAT)],
)
def test_a_file_of_the_other_format_is_refused(tmp_path, vectors, wrong):
    path = _with_header(
        vectors.with_suffix(export.SUFFIX),
        tmp_path / "p.r8onnx",
        lambda header: header.update(format=wrong),
    )
    with pytest.raises(ValueError, match="has the format"):
        export.OnnxPolicy.load(path)


def test_vectors_with_an_answer_their_file_lacks_do_not_hold(tmp_path):
    document = json.loads(export.VECTORS.read_text())
    document["decisions"][0]["orders"][0]["replace"] = 0.5
    copied = tmp_path / export.VECTORS.name
    copied.write_text(json.dumps(document))
    model_file = export.VECTORS.with_suffix(export.SUFFIX)
    (tmp_path / model_file.name).write_bytes(model_file.read_bytes())
    assert not export.check_vectors(copied)


def test_vectors_without_an_answer_of_their_file_do_not_hold(tmp_path):
    document = json.loads(export.FACTORY_VECTORS.read_text())
    for order in document["decisions"][0]["orders"]:
        del order["replace"]
    copied = tmp_path / export.FACTORY_VECTORS.name
    copied.write_text(json.dumps(document))
    model_file = export.FACTORY_VECTORS.with_suffix(export.SUFFIX)
    (tmp_path / model_file.name).write_bytes(model_file.read_bytes())
    assert not export.check_vectors(copied)


def test_a_policy_that_never_looks_at_a_factory_on_repeat_again_is_not_written(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(export, "_onnx_subgraphs", lambda _model: {})
    model, inputs = export.synthetic_model(factory=True)
    model.shape = replace(model.shape, factory_change=False)
    with pytest.raises(ValueError, match="without factory_change"):
        export.write_file(
            tmp_path / "policy.r8onnx", model, inputs, {"name": "test", "skill_quantiles": {}}
        )


def test_a_file_that_never_looks_at_a_factory_on_repeat_again_is_not_read(tmp_path, monkeypatch):
    model, inputs = export.synthetic_model(factory=True)
    model.shape = replace(model.shape, factory_change=False)
    path = tmp_path / "policy.r8onnx"
    with monkeypatch.context() as unchecked:
        unchecked.setattr(export, "_check_repeat_is_revisited", lambda _shape: None)
        export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
        export.OnnxPolicy.load(path)  # its shape, graphs and format agree
    with pytest.raises(ValueError, match="without factory_change"):
        export.OnnxPolicy.load(path)
