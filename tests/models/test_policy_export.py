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
