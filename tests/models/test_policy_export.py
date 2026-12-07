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


def test_header_names_the_units_of_the_factory_queue(tmp_path):
    model, inputs = export.synthetic_model()
    extra = {"name": "test", "skill_quantiles": {}}
    export.write_file(tmp_path / "queue.r8policy", model, inputs, extra)
    header = export.read_header(tmp_path / "queue.r8policy")
    assert header["shape"]["quantities"] == 3
    assert header["factory_queue"]["units"] == inputs["queue_units"]
    vectors = export.decision_vectors(model, export.synthetic_batch(inputs, 2), orders=1)
    assert len(vectors[0]["orders"][0]["quantity"]) == 3
    assert len(vectors[0]["orders"][0]["repeat"]) == 1


def test_header_says_how_to_play_the_factory_visits(tmp_path):
    model, inputs = export.synthetic_model()
    extra = {"name": "test", "skill_quantiles": {}}
    export.write_file(tmp_path / "visits.r8policy", model, inputs, extra)
    header = export.read_header(tmp_path / "visits.r8policy")
    assert header["factory_visits"] == {
        "poll_frames": 300,
        "queue_slots": 8,
        "remove_units": [0, 1, 2, 3, 5, 10, 15, 20, 100, -1],
    }
    batch = export.synthetic_batch(inputs, 4)
    for vector, slots in zip(
        export.decision_vectors(model, batch, orders=1),
        (batch["queue_what"] >= 0).sum(axis=1),
        strict=True,
    ):
        assert len(vector["inputs"]["queue_what"]) == slots
        assert len(vector["act"]) == 1 and len(vector["adds"]) == 1
        assert len(vector["visit_repeat"]) == 1
        assert len(vector["remove"]) == slots * 10  # each slot's classes, slot by slot
