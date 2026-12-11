"""Cancellation decisions have no next-order answer in the mixed sample cache."""

import json

import numpy as np
import torch

from reason8.policy import draws, rollout, scoring, training
from tests.policy.test_training import directory  # noqa: F401


def test_order_evaluations_skip_cancel_rows_even_across_batches(directory):  # noqa: F811
    manifest = json.loads((directory / "manifest.json").read_text())
    inputs = manifest["inputs"]
    parts = training.parts_of(directory, "validation")
    for part in parts:
        for name, value in [("what", -1), ("orders_what", -1), ("cancel_label", 1)]:
            values = np.load(part / f"{name}.npy", mmap_mode="r+")
            values[:4] = value
            values.flush()
    model = training.make_model(manifest, training.Config()).eval()
    device = torch.device("cpu")
    meta = scoring.held_out_meta(parts)
    assert len(meta["what"]) == 72
    assert (meta["what"] >= 0).all()
    predictions = scoring.predict(
        model,
        parts,
        training.mask_table(manifest, device),
        device,
        batch=4,
        strategies=scoring.drawn_strategies(parts, 1),
    )
    assert len(predictions["what_rank"]) == 72
    _, drawn, _ = draws.first_order_probabilities(model, parts, inputs, minutes=30)
    assert np.array_equal(drawn["what"], meta["what"])
    rolled = rollout.load_steps(directory, "validation", parts=2, limit=40)
    assert np.array_equal(rolled["orders_what"][:, 0], meta["what"][:40])
