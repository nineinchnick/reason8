"""Tests for attention between the entities of the policy network."""

import json

import numpy as np
import pytest
import torch

from reason8.policy import network, samples, training
from tests.policy.test_training import directory  # noqa: F401  the synthetic samples


def model_and_batch(directory, layers: int, entity: int = 32):  # noqa: F811
    manifest = json.loads((directory / "manifest.json").read_text())
    config = training.Config(attention_layers=layers, attention_heads=4, entity=entity)
    torch.manual_seed(0)
    model = training.make_model(manifest, config).eval()
    names = training.array_names(True, True)
    parts = training.parts_of(directory, "train")
    batch = next(training.batches(parts, names, 8, np.random.default_rng(0), 1, shuffle=False))
    return model, training.with_strategy_kept(batch, 1.0, 1.0), manifest


def test_attention_keeps_the_outputs_shapes(directory):  # noqa: F811
    plain, batch, _ = model_and_batch(directory, 0)
    attending, _, _ = model_and_batch(directory, 2)
    with torch.no_grad():
        expected, found = plain(batch), attending(batch)
    assert set(found) == set(expected)
    for name, value in expected.items():
        assert found[name].shape == value.shape, name
        assert torch.isfinite(found[name]).all(), name


def test_an_entity_that_is_not_there_changes_nothing(directory):  # noqa: F811
    model, batch, _ = model_and_batch(directory, 2)
    with torch.no_grad():
        before = model(batch)
    changed = dict(batch)
    generator = torch.Generator().manual_seed(1)
    absent_units = (batch["units_flags"].int() & samples.UNIT_PRESENT) == 0
    for name, high in (("units_type", 3), ("units_dx", 900), ("units_age", 75), ("units_side", 3)):
        noise = torch.randint(0, high, batch[name].shape, generator=generator)
        changed[name] = torch.where(absent_units, noise.to(batch[name].dtype), batch[name])
    absent_spots = batch["spots_state"] < 0
    noise = torch.randint(-900, 900, batch["spots_dx"].shape, generator=generator)
    changed["spots_dx"] = torch.where(absent_spots, noise.to(torch.int16), batch["spots_dx"])
    absent_features = batch["features_present"] == 0
    noise = torch.rand(batch["features_metal"].shape, generator=generator) * 500
    changed["features_metal"] = torch.where(
        absent_features, noise.to(batch["features_metal"].dtype), batch["features_metal"]
    )
    assert absent_units.any() and absent_spots.any() and absent_features.any()
    with torch.no_grad():
        after = model(changed)
    for name in ("what", "stop", "facing", "target", "spot", "anchor", "given"):
        assert torch.allclose(before[name], after[name], atol=1e-5), name
    present = ~absent_units
    units = slice(2, 2 + samples.MAX_UNITS)
    assert torch.allclose(
        before["anchor_entities"][:, units][present],
        after["anchor_entities"][:, units][present],
        atol=1e-5,
    )


def test_entities_see_each_other_only_with_attention(directory):  # noqa: F811
    for layers, sees in ((0, False), (1, True)):
        model, batch, _ = model_and_batch(directory, layers)
        with torch.no_grad():
            before = model.entities(batch)["units"][:, 0]
            changed = dict(batch, units_dx=batch["units_dx"].clone())
            changed["units_dx"][:, 1] += 300  # a unit other than the first moves
            torso, entities = model.encode(changed)
            _, unchanged = model.encode(batch)
        first_after, first_before = entities["units"][:, 0], unchanged["units"][:, 0]
        assert torch.allclose(model.entities(changed)["units"][:, 0], before)
        assert (not torch.allclose(first_after, first_before)) == sees


def test_a_policy_with_attention_trains_and_loads(directory, tmp_path):  # noqa: F811
    config = training.Config(
        name="attending",
        epochs=1,
        batch=16,
        warmup_steps=2,
        entity=32,
        attention_layers=1,
        attention_heads=4,
    )
    path = training.train(directory, tmp_path / "models", config, log=lambda _: None)
    model, document = training.load(path, torch.device("cpu"))
    assert document["shape"]["attention_layers"] == 1
    assert document["config"]["entity"] == 32
    assert model.shape.entity == 32 and len(model.attention) == 1


def test_files_without_attention_stay_as_they_were():
    shape = network.Shape(answers=5, unit_types=3, roles=2, numeric=2, categories=(3,))
    assert "attention_layers" not in shape.to_json()
    assert network.Shape.from_json(shape.to_json()) == shape
    config = training.Config().to_json()
    assert not {"entity", "attention_layers", "attention_heads"} & set(config)


def test_entity_size_must_split_into_heads():
    shape = network.Shape(
        answers=5, unit_types=3, roles=2, numeric=2, categories=(3,), entity=30, attention_layers=1
    )
    with pytest.raises(ValueError, match="heads"):
        network.Policy(shape)
