"""Tests for the samples and the network of the army model (`reason8.army.samples`,
`reason8.army.network`)."""

import numpy as np
import torch

from reason8.army import export, samples, training
from reason8.context.army_loader import ORDER_COMMANDS


def entities() -> dict[str, dict[str, np.ndarray]]:
    """Three own army units and two open threats, the other groups empty."""
    found = {
        group: {name: np.zeros(0, kind) for name, kind in fields.items()}
        for group, fields in samples.FIELDS.items()
    }
    found["army"] = {name: np.zeros(3, kind) for name, kind in samples.FIELDS["army"].items()} | {
        "unit_id": np.array([11, 12, 13], np.int32),
        "order": np.full(3, -1, np.int8),
    }
    found["threats"] = {
        name: np.zeros(2, kind) for name, kind in samples.FIELDS["threats"].items()
    } | {"dx": np.array([0, 3000], np.int16)}
    return found


def gesture(position: int, answer: str, threat: int, units: list[int], x: float) -> dict:
    return {
        "position": position,
        "answer": answer,
        "threat_number": threat,
        "unit_ids": units,
        "command": "FIGHT",
        "point_x": x,
        "point_z": 0.0,
    }


def test_a_moment_gives_a_sample_per_gesture_and_one_for_nothing_more():
    writer = samples.Writer()
    answers = [gesture(0, "send", 1, [11, 12], 3100.0), gesture(1, "in_place", 0, [13], 50.0)]
    fixed = {"match_id": 1, "player_slot": 0, "frame": 300}
    count = samples.moment_samples(
        writer,
        entities(),
        {"threats_open": 3, "since_last_moment_s": 5.0},
        answers,
        (0.0, 0.0),
        fixed,
    )
    assert count == 3
    arrays = writer.arrays(samples.MOMENT_TYPES)
    assert arrays["answer"].tolist() == [samples.SEND, samples.IN_PLACE, samples.NONE]
    assert arrays["threat_label"].tolist() == [1, 0, -1]
    assert arrays["position"].tolist() == [0, 1, 2]
    # the second gesture sees the first's units given an attack-move to its place
    given = arrays["army_given"].reshape(3, 3)
    assert given.tolist() == [[0, 0, 0], [1, 1, 0], [1, 1, 1]]
    order = arrays["army_order"].reshape(3, 3)
    assert order[1].tolist() == [ORDER_COMMANDS.index("FIGHT")] * 2 + [-1]
    assert arrays["army_order_dx"].reshape(3, 3)[1, 0] == 3100
    answered = arrays["threats_answered"].reshape(3, 2)
    assert answered.tolist() == [[0, 0], [0, 1], [1, 1]]
    chosen = arrays["army_chosen"].reshape(3, 3)
    assert chosen.tolist() == [[1, 1, 0], [0, 0, 1], [0, 0, 0]]


def test_no_more_than_the_most_gestures():
    writer = samples.Writer()
    answers = [gesture(k, "send", 0, [11 + k], 0.0) for k in range(4)]
    count = samples.moment_samples(
        writer, entities(), {"threats_open": 1, "since_last_moment_s": 60.0}, answers, (0, 0), {}
    )
    # the fourth is left out, and with as many gestures as kept there is no "nothing more"
    assert count == samples.MAX_GESTURES


def test_network_learns_and_leaves_given_units_out():
    model, inputs = export.synthetic_model()
    batch = training.to_tensors(export.synthetic_batch(inputs, 6), pin=False)
    batch["true_units"] = batch["army_chosen"].sum(1).to(torch.int16)
    for name in ("command", "has_place", "place_dx", "place_dz"):
        batch[name] = torch.zeros(6, dtype=torch.int16)
    found = training.losses(model, batch)
    assert set(found) == set(training.HEADS)
    assert all(torch.isfinite(value) for value, _ in found.values())
    out = model(batch)
    given = (batch["army_given"] > 0) & batch["army_mask"]
    assert (out["units"][given] < -1e8).all()
    assert (out["threat"][~batch["threats_mask"]] < -1e8).all()
