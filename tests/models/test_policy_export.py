import json

import numpy as np
import torch

from reason8.policy import export


def test_vectors_hold_for_their_file():
    assert export.check_vectors(export.VECTORS)


def test_file_reads_back_to_the_same_network(tmp_path):
    model, inputs = export.synthetic_model(seed=3)
    path = tmp_path / "policy.r8policy"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {"0.9": 45.5}})
    read = export.read_file(path)
    for name, tensor in model.state_dict().items():
        assert torch.equal(read.state_dict()[name], tensor), name
    batch = export.synthetic_batch(inputs, 3, seed=4)
    first = export.decision_vectors(model, batch, orders=2)
    second = export.decision_vectors(read, batch, orders=2)
    assert first == second


def test_header_names_the_inputs(tmp_path):
    model, inputs = export.synthetic_model()
    path = tmp_path / "policy.r8policy"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    data = path.read_bytes()
    assert data[:8] == export.MAGIC
    length = int.from_bytes(data[8:12], "little")
    header = json.loads(data[12 : 12 + length])
    assert header["inputs"]["answers"] == inputs["answers"]
    assert len(data) == 12 + length + 4 * header["floats"]
    assert np.isclose(
        np.frombuffer(data, "<f4", offset=12 + length)[0],
        model.state_dict()[header["tensors"][0]["name"]].ravel()[0].item(),
    )


def test_header_names_the_state_format_of_the_entities(tmp_path):
    model, inputs = export.synthetic_model()
    extra = {"name": "test", "skill_quantiles": {}}
    export.write_file(tmp_path / "old.r8policy", model, inputs, extra)
    export.write_file(tmp_path / "new.r8policy", model, inputs, extra, entities_format=8)
    # a file that does not say is of format 7 to the library
    assert "state_format" not in export.read_header(tmp_path / "old.r8policy")["settings"]
    assert export.read_header(tmp_path / "new.r8policy")["settings"]["state_format"] == 8


def test_attention_vectors_hold_for_their_file():
    assert export.read_header(export.ATTENTION_VECTORS.with_suffix(export.SUFFIX))["shape"][
        "attention_layers"
    ]
    assert export.check_vectors(export.ATTENTION_VECTORS)


def test_a_file_with_attention_reads_back_to_the_same_network(tmp_path):
    model, inputs = export.synthetic_model(seed=3, attention=True)
    path = tmp_path / "policy.r8policy"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    read = export.read_file(path)
    assert read.shape == model.shape
    batch = export.synthetic_batch(inputs, 3, seed=4)
    assert export.decision_vectors(model, batch, orders=2) == export.decision_vectors(
        read, batch, orders=2
    )
