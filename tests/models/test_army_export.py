import json

import numpy as np
import torch

from reason8.army import export, samples


def test_vectors_hold_for_their_file():
    assert export.check_vectors(export.VECTORS)


def test_file_reads_back_to_the_same_network(tmp_path):
    model, inputs = export.synthetic_model(seed=3)
    path = tmp_path / "army.r8army"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {"0.9": 45.5}})
    read = export.read_file(path)
    for name, tensor in model.state_dict().items():
        assert torch.equal(read.state_dict()[name], tensor), name
    batch = export.synthetic_batch(inputs, 3, seed=4)
    assert export.decision_vectors(model, batch) == export.decision_vectors(read, batch)


def test_header_names_the_inputs(tmp_path):
    model, inputs = export.synthetic_model()
    path = tmp_path / "army.r8army"
    export.write_file(path, model, inputs, {"name": "test", "skill_quantiles": {}})
    data = path.read_bytes()
    assert data[:8] == export.MAGIC
    length = int.from_bytes(data[8:12], "little")
    header = json.loads(data[12 : 12 + length])
    assert header["inputs"]["answers"] == list(samples.ANSWERS)
    assert header["inputs"]["type_class"] == inputs["type_class"]
    assert header["settings"]["limits"] == samples.LIMITS
    assert len(data) == 12 + length + 4 * header["floats"]
    assert np.isclose(
        np.frombuffer(data, "<f4", offset=12 + length)[0],
        model.state_dict()[header["tensors"][0]["name"]].ravel()[0].item(),
    )


def test_vectors_cover_every_group_and_a_point_without_a_vector():
    document = json.loads(export.VECTORS.read_text())
    decisions = document["decisions"]
    for group in samples.GROUPS:
        assert any(decision["inputs"][f"{group}_dx"] for decision in decisions), group
    assert any(decision["inputs"]["vector_index"] < 0 for decision in decisions)
    assert any(any(decision["chosen"]) for decision in decisions)


def test_header_names_the_state_format_of_the_entities(tmp_path):
    model, inputs = export.synthetic_model()
    extra = {"name": "test", "skill_quantiles": {}}
    export.write_file(tmp_path / "old.r8army", model, inputs, extra)
    export.write_file(tmp_path / "new.r8army", model, inputs, extra, entities_format=8)
    # a file that does not say is of format 7 to the library
    assert "state_format" not in export.read_header(tmp_path / "old.r8army")["settings"]
    assert export.read_header(tmp_path / "new.r8army")["settings"]["state_format"] == 8
