"""Tests for training and scoring the neural policy, on synthetic samples."""

import json

import numpy as np
import pytest
import torch

from reason8.policy import network, samples, scoring, training

ANSWERS = ["armck", "armmex", "armsolar", "assist", "reclaim", "<unknown>"]


def inputs() -> samples.Inputs:
    return samples.Inputs(
        answers=ANSWERS,
        numeric=["time_s", "metal"],
        categorical={"faction": ["Armada", "Cortex"], "position": ["P1", "P2"]},
        roles=["mex", "solar", "other"],
        unit_types=["armck", "armmex", "<radar>"],
        masks=[list(range(len(ANSWERS))), [1, 2, 3, 4, 5]],
        mask_index={},
        extractors=["armmex"],
        maps=["Map"],
    )


def synthetic_part(count: int, match_id: int, generator: np.random.Generator) -> dict:
    arrays = samples._empty(count)
    arrays["numeric"] = generator.random((count, 2)).astype(np.float16)
    arrays["categorical"] = generator.integers(0, 3, (count, 2)).astype(np.int16)
    arrays["mask"] = generator.integers(0, 2, count).astype(np.int16)
    units = 20
    arrays["units_type"][:, :units] = generator.integers(0, 3, (count, units))
    arrays["units_side"][:, :units] = generator.integers(0, 3, (count, units))
    arrays["units_dx"][:, :units] = generator.integers(-500, 500, (count, units))
    arrays["units_flags"][:, :units] = samples.UNIT_PRESENT | samples.UNIT_FINISHED
    arrays["features_present"][:, :30] = 1
    arrays["features_metal"][:, :30] = 50
    arrays["spots_state"][:, :10] = generator.integers(0, 4, (count, 10))
    arrays["spots_dx"][:, :10] = generator.integers(-900, 900, (count, 10))
    arrays["orders_what"][:, :3] = generator.integers(0, 5, (count, 3))
    arrays["orders_kind"][:, 0] = samples.EXTRACTOR
    arrays["orders_spot"][:, 0] = generator.integers(0, 10, count)
    arrays["orders_kind"][:, 1] = samples.STRUCTURE
    arrays["orders_anchor"][:, 1] = 0
    arrays["orders_cell"][:, 1] = generator.integers(0, samples.GRID**2, count)
    arrays["orders_facing"][:, :2] = generator.integers(0, 4, (count, 2))
    arrays["orders_has_place"][:, :2] = 1
    arrays["orders_dx"][:, :2] = generator.integers(-300, 300, (count, 2))
    arrays["orders_kind"][:, 2] = samples.RECLAIM_FEATURE
    arrays["orders_target"][:, 2] = samples.MAX_UNITS + generator.integers(0, 30, count)
    arrays["orders_stop"][:, :3] = [0, 0, 1]
    arrays["orders_baseline"][:, [0, 2]] = generator.integers(0, 2, (count, 2))
    # the factory queue's targets on some orders, as if they were a factory's
    queued = generator.random(count) < 0.5
    arrays["orders_quantity"][queued, 0] = generator.integers(0, 3, int(queued.sum()))
    arrays["orders_repeat"][queued, 0] = generator.integers(0, 2, int(queued.sum()))
    # a busy factory's queue, and whether the player came back to it and what they did there
    busy = generator.random(count) < 0.3
    slots = int(busy.sum())
    arrays["queue_what"][busy, :2] = generator.integers(0, 5, (slots, 2))
    arrays["queue_units"][busy, :2] = generator.integers(1, 20, (slots, 2))
    arrays["factory_repeat"][busy] = generator.integers(0, 2, slots)
    arrays["factory_since"][busy] = generator.integers(0, 120, slots)
    arrays["act"][busy] = generator.integers(0, 2, slots)
    arrays["act_weight"][busy] = generator.choice([1, 10], slots)
    came = busy & (arrays["act"] == 1)
    arrays["adds"][came] = generator.integers(0, 2, int(came.sum()))
    arrays["visit_repeat"][came] = generator.integers(0, 2, int(came.sum()))
    arrays["remove"][came, :2] = generator.integers(0, 10, (int(came.sum()), 2))
    arrays["match_id"] = np.full(count, match_id, np.int64)
    arrays["player_slot"] = generator.integers(0, 3, count).astype(np.int16)
    arrays["step_idx"] = np.arange(count, dtype=np.int32)
    arrays["frame"] = generator.integers(0, 36000, count).astype(np.int32)
    arrays["what"] = arrays["orders_what"][:, 0].copy()
    arrays["builder_kind"] = generator.integers(0, 5, count).astype(np.int8)
    arrays["map"] = np.zeros(count, np.int8)
    arrays["in_opening"] = generator.integers(0, 2, count).astype(np.uint8)
    arrays["clicked"] = generator.integers(0, 2, count).astype(np.uint8)
    arrays["strategy_opening"] = generator.integers(-1, 3, (count, samples.OPENING))
    arrays["strategy_opening"] = arrays["strategy_opening"].astype(np.int16)
    arrays["strategy_factories"] = np.full((count, samples.FACTORIES), -1, np.int16)
    arrays["strategy_roles"] = generator.integers(0, 2, (count, 2, 3)).astype(np.uint8)
    arrays["strategy_known"] = np.ones((count, 2), np.uint8)
    return arrays


@pytest.fixture
def directory(tmp_path):
    generator = np.random.default_rng(0)
    for split, games in (("train", 3), ("validation", 2)):
        for game in range(games):
            out = tmp_path / split / f"part-{split}-{game:06d}"
            out.mkdir(parents=True)
            for name, array in synthetic_part(40, 100 + game, generator).items():
                np.save(out / f"{name}.npy", array)
    manifest = {
        "built_at": "now",
        "inputs": inputs().to_json(),
        "settings": {
            "factory_queue": {"units": [1, 5, 20]},
            "factory_visits": {"queue_slots": 8, "remove_classes": 10, "poll_frames": 300},
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_the_network_stays_small():
    shape = network.Shape(
        answers=561, unit_types=598, roles=161, numeric=502, categories=(4, 4, 17, 6, 561)
    )
    assert network.weights(network.Policy(shape)) < 700_000
    assert network.multiply_adds(shape) < 4_000_000


def test_a_wider_policy_trains_and_keeps_its_shape(directory, tmp_path):
    config = training.Config(name="wide", epochs=1, batch=16, warmup_steps=2, width=1.5)
    path = training.train(directory, tmp_path / "models", config, log=lambda _: None)
    document = torch.load(path, weights_only=False)
    shape = network.Shape.from_json(document["shape"])
    assert (shape.torso, shape.entity, shape.query) == (288, 96, 48)
    network.Policy(shape).load_state_dict(document["state"])


def test_every_loss_is_finite(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    model = training.make_model(manifest, training.Config())
    names = training.array_names(True, True, factory_queue=True, factory_visits=True)
    batch = next(
        training.batches(
            training.parts_of(directory, "train"), names, 16, np.random.default_rng(0), 1
        )
    )
    batch = training.with_strategy_kept(batch, 0.8, 0.5)
    found = training.losses(model, batch, training.mask_table(manifest, torch.device("cpu")))
    assert set(found) == {*training.HEADS, *training.QUEUE_HEADS, *training.VISIT_HEADS}
    for value, count in found.values():
        assert torch.isfinite(value) and count > 0


def test_samples_without_the_factory_queue_train_a_network_without_its_heads(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    assert training.make_model(manifest, training.Config()).shape.quantities == 3
    assert training.make_model(manifest, training.Config(factory_queue=False)).shape.quantities == 0
    manifest["settings"] = {}
    model = training.make_model(manifest, training.Config())
    assert model.shape.quantities == 0 and not hasattr(model, "quantity")


def test_samples_without_factory_visits_train_a_network_without_the_queue(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    assert training.make_model(manifest, training.Config()).shape.queue_slots == 8
    config = training.Config(factory_visits=False)
    assert training.make_model(manifest, config).shape.queue_slots == 0
    del manifest["settings"]["factory_visits"]
    model = training.make_model(manifest, training.Config())
    assert model.shape.queue_slots == 0 and not hasattr(model, "act")


def test_a_batch_of_polls_only_has_finite_losses(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    model = training.make_model(manifest, training.Config())
    names = training.array_names(True, True, factory_queue=True, factory_visits=True)
    batch = next(
        training.batches(
            training.parts_of(directory, "train"), names, 16, np.random.default_rng(0), 1
        )
    )
    batch["orders_what"][:] = -1  # polls: no orders, only whether to act now
    batch["act"][:] = 0
    batch = training.with_strategy_kept(batch, 1.0, 1.0)
    found = training.losses(model, batch, training.mask_table(manifest, torch.device("cpu")))
    for value, _ in found.values():
        assert torch.isfinite(value)
    assert found["act"][1] == 16 and found["stop"][1] == 0


@pytest.mark.parametrize("entities", [True, False])
def test_train_and_score(directory, tmp_path, entities):
    config = training.Config(name="tiny", epochs=2, batch=16, warmup_steps=2, use_entities=entities)
    path = training.train(directory, tmp_path / "models", config, log=lambda _: None)
    document = torch.load(path, weights_only=False)
    assert document["training"]["history"]
    text = scoring.score(directory, [path], "validation", rounds=20)
    assert "## The answer of the step" in text
    assert "tiny, strategy not shown" in text
    assert "tiny, strategy of another player" in text
    assert ("### Places of structures" in text) == entities
    assert "top-1 vs tiny" in text  # paired against the first policy scored
    assert "## A factory's queue: `tiny`" in text
    assert "## Coming back to a busy factory: `tiny`" in text
    assert "### Calibration" in text


def test_training_resumes_from_its_checkpoint(directory, tmp_path):
    config = training.Config(name="tiny", epochs=2, batch=16, warmup_steps=2, seed=1)
    out = tmp_path / "models"
    messages = []
    training.train(directory, out, config, log=messages.append)
    assert not (out / "tiny.checkpoint.pt").exists()
    # a run that stopped after its first evaluation leaves its checkpoint
    model = training.make_model(json.loads((directory / "manifest.json").read_text()), config)
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    optimiser = torch.optim.AdamW(model.parameters())
    torch.save(
        {
            "config": config.to_json(),
            "model": state,
            "optimiser": optimiser.state_dict(),
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimiser, lambda _: 1.0).state_dict(),
            "step": 3,
            "history": [],
            "best": None,
            "best_state": None,
            "minutes": 1.0,
        },
        out / "tiny.checkpoint.pt",
    )
    messages.clear()
    path = training.train(directory, out, config, log=messages.append)
    assert any("resumed" in message for message in messages)
    assert torch.load(path, weights_only=False)["training"]["steps"] > 3
