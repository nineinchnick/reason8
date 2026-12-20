"""Losses and order scores when the policy reads separate looks at idle units."""

import numpy as np
import pytest
import torch

from reason8.policy import sample_set, samples, training
from tests.policy.test_look_rows import ROWS, write_folder


@pytest.fixture
def folders(tmp_path):
    generator = np.random.default_rng(0)
    return (
        write_folder(tmp_path / "steps", samples.ALL_ROWS, generator),
        write_folder(tmp_path / "looks", samples.LOOK_ROWS, generator),
    )


def test_training_and_validation_average_each_answer_by_its_weight(folders, tmp_path, monkeypatch):
    # Compare both passes at CPU precision. CUDA trains in bfloat16.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # At zero learning rate the final model can score the very same training examples.
    config = training.Config(
        arm=training.LEAVE_APART,
        epochs=1,
        batch=ROWS,
        learning_rate=0,
        parts_at_once=1,
        evaluations_per_epoch=1,
        use_entities=False,
        use_strategy=False,
    )
    first_looks = sample_set.parts_of(folders[1], "train")[0]
    np.save(first_looks / "sample_weight.npy", np.ones(ROWS, np.float32))
    path = training.train(folders, tmp_path, config, log=lambda _: None)
    device = torch.device("cpu")
    model, document = training.load(path, device)
    data = sample_set.open_set(folders)
    manifest = data.manifest
    arm = training.arm_settings(config.arm, manifest)
    expected = training.evaluate_losses(
        model,
        data.parts("train"),
        [*training.array_names(False, False, arm), samples.LOOK_LEFT],
        training.mask_table(manifest, device, arm),
        device,
        arm_rows=training.ArmRows(arm, manifest, looks=True),
    )
    del expected["total"]
    assert document["training"]["history"][-1]["train"] == pytest.approx(expected, rel=1e-5)
