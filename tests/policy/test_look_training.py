"""Losses and order scores when the policy reads separate looks at idle units."""

import numpy as np
import pytest
import torch

from reason8.policy import sample_set, samples, scoring, training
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


def test_order_scores_ignore_looks_before_reading_answers(folders, tmp_path):
    steps, looks = folders
    config = training.Config(arm=training.LEAVE_APART, epochs=1, batch=128, use_entities=False)
    path = training.train(folders, tmp_path, config, log=lambda _: None)
    reference = scoring.score(steps, [path], "validation", rounds=5)
    mixed = scoring.score([looks, steps], [path], "validation", rounds=5)
    assert "1 games, 30 steps" in mixed
    assert mixed.partition("## The answer")[2] == reference.partition("## The answer")[2]


def test_only_models_trained_with_looks_exclude_the_old_idle_checks(folders, tmp_path):
    steps, _ = folders
    config = training.Config(arm=training.LEAVE_APART, epochs=1, batch=128, use_entities=False)
    path = training.train(steps, tmp_path / "ordinary", config, log=lambda _: None)
    assert "1 games, 40 steps" in scoring.score(folders, [path], "validation", rounds=5)

    mixed = training.train(folders, tmp_path / "mixed", config, log=lambda _: None)
    document = torch.load(mixed, weights_only=False)
    del document["samples"]["has_looks"]
    torch.save(document, mixed)
    assert "1 games, 30 steps" in scoring.score(steps, [mixed], "validation", rounds=5)


@pytest.mark.parametrize("weighting", training.LOSS_WEIGHTINGS)
def test_a_batch_of_looks_counts_the_mean_leave_loss_once(weighting):
    found = {
        "what": training.HeadLoss(torch.tensor(0.0), torch.tensor(0), torch.tensor(0.0)),
        "leave": training.HeadLoss(torch.tensor(0.5), torch.tensor(1024), torch.tensor(8192.0)),
    }
    torch.testing.assert_close(training.combine_losses(found, weighting), torch.tensor(0.5))


@pytest.mark.parametrize(("weighting", "expected"), [("frequency", 4.0), ("sqrt", 3.0)])
def test_with_orders_their_count_still_sets_the_frequency(weighting, expected):
    found = {
        "what": training.HeadLoss(torch.tensor(2.0), torch.tensor(4), torch.tensor(4.0)),
        "leave": training.HeadLoss(torch.tensor(0.5), torch.tensor(16), torch.tensor(16.0)),
    }
    torch.testing.assert_close(training.combine_losses(found, weighting), torch.tensor(expected))
