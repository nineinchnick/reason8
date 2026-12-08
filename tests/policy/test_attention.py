"""Tests for attention between the entities of the policy network."""

import json

import numpy as np
import pytest
import torch

from reason8.policy import network, samples, training
from tests.policy.test_training import directory  # noqa: F401  the synthetic samples


def model_and_batch(
    directory,  # noqa: F811
    layers: int,
    entity: int = 32,
    nearest: int = 0,
    spots: int = 0,
    summary: bool = False,
    norm_attended: bool = False,
):
    manifest = json.loads((directory / "manifest.json").read_text())
    config = training.Config(
        attention_layers=layers,
        attention_heads=4,
        entity=entity,
        attention_nearest=nearest,
        attention_spots=spots,
        attention_summary=summary,
        attention_norm_attended=norm_attended,
    )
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


@pytest.mark.parametrize(("nearest", "spots"), [(0, 0), (8, 0), (8, 3)])
def test_an_entity_that_is_not_there_changes_nothing(directory, nearest, spots):  # noqa: F811
    model, batch, _ = model_and_batch(directory, 2, nearest=nearest, spots=spots)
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
    assert not {"attention_layers", "attention_nearest", "attention_spots"} & set(shape.to_json())
    assert network.Shape.from_json(shape.to_json()) == shape
    config = training.Config().to_json()
    assert not {
        "entity",
        "attention_layers",
        "attention_heads",
        "attention_nearest",
        "attention_spots",
    } & set(config)


def test_entity_size_must_split_into_heads():
    shape = network.Shape(
        answers=5, unit_types=3, roles=2, numeric=2, categories=(3,), entity=30, attention_layers=1
    )
    with pytest.raises(ValueError, match="heads"):
        network.Policy(shape)


def test_the_nearest_entities_attend_as_all_would(directory):  # noqa: F811
    # the synthetic samples have 20 units, 30 features and 10 spots: 60 entities
    every, batch, _ = model_and_batch(directory, 2)
    nearest, _, _ = model_and_batch(directory, 2, nearest=60)
    nearest.load_state_dict(every.state_dict())
    with torch.no_grad():
        expected, found = every(batch), nearest(batch)
    for name in ("what", "target", "spot", "anchor", "given"):
        assert torch.allclose(expected[name], found[name], atol=1e-5), name


def test_an_entity_beyond_the_nearest_is_not_attended_to(directory):  # noqa: F811
    model, batch, _ = model_and_batch(directory, 1, nearest=8)
    farthest = batch["units_dx"].abs().argmax(1)
    rows = torch.arange(len(farthest))
    changed = dict(batch, units_type=batch["units_type"].clone())
    changed["units_type"][rows, farthest] = (batch["units_type"][rows, farthest] + 1) % 3
    with torch.no_grad():
        _, before = model.encode(batch)
        _, after = model.encode(changed)
    others = torch.ones_like(before["units_present"])
    others[rows, farthest] = False
    assert torch.allclose(before["units"][others], after["units"][others], atol=1e-6)
    assert torch.allclose(before["spots"], after["spots"], atol=1e-6)
    assert not torch.allclose(before["units"][rows, farthest], after["units"][rows, farthest])


@pytest.mark.parametrize(("spots", "seen"), [(0, False), (3, True)])
def test_the_nearest_spots_attend_when_asked(directory, spots, seen):  # noqa: F811
    # the 30 features lie at the builder: without a share for spots they fill the 8
    model, batch, _ = model_and_batch(directory, 1, nearest=8, spots=spots)
    changed = dict(batch, spots_metal=batch["spots_metal"] + 3)
    with torch.no_grad():
        _, before = model.encode(batch)
        _, after = model.encode(changed)
    attended = before["features_present"]
    differs = not torch.allclose(before["features"][attended], after["features"][attended])
    assert differs == seen


@pytest.mark.parametrize(("summary", "norm_attended"), [(True, False), (False, True), (True, True)])
def test_the_summary_and_the_attended_norm_keep_absent_entities_out(
    directory,  # noqa: F811
    summary,
    norm_attended,
):
    model, batch, _ = model_and_batch(
        directory, 2, nearest=8, spots=3, summary=summary, norm_attended=norm_attended
    )
    plain, _, _ = model_and_batch(directory, 2, nearest=8, spots=3)
    assert model.torso[0].in_features == plain.torso[0].in_features + 32 * summary
    changed = dict(batch, units_dx=batch["units_dx"].clone())
    absent = (batch["units_flags"].int() & samples.UNIT_PRESENT) == 0
    assert absent.any()
    changed["units_dx"][absent] = 777
    with torch.no_grad():
        before, after = model(batch), model(changed)
    for name in ("what", "target", "spot", "anchor"):
        assert torch.isfinite(before[name]).all(), name
        assert torch.allclose(before[name], after[name], atol=1e-5), name


def test_the_summary_follows_what_attends(directory):  # noqa: F811
    # the context token, after it attended, changes with an entity that attended
    model, batch, _ = model_and_batch(directory, 1, nearest=8, spots=3, summary=True)
    changed = dict(batch, spots_metal=batch["spots_metal"] + 3)
    with torch.no_grad():
        _, entities = model.encode(batch)
        _, changed_entities = model.encode(changed)
    assert entities["summary"].shape == (batch["numeric"].shape[0], 32)
    assert not torch.allclose(entities["summary"], changed_entities["summary"])


def test_the_attended_norm_leaves_the_others_as_encoded(directory):  # noqa: F811
    model, batch, _ = model_and_batch(directory, 1, nearest=8, norm_attended=True)
    with torch.no_grad():
        raw = model.entities(batch)
        _, attended = model.encode(batch)
    # the farthest unit of each sample did not attend: its encoding is the encoder's
    farthest = batch["units_dx"].abs().argmax(1)
    rows = torch.arange(len(farthest))
    assert torch.allclose(raw["units"][rows, farthest], attended["units"][rows, farthest])


def test_files_without_the_summary_and_the_norm_stay_as_they_were():
    shape = network.Shape(answers=5, unit_types=3, roles=2, numeric=2, categories=(3,))
    assert not {"attention_summary", "attention_norm_attended"} & set(shape.to_json())
    config = training.Config().to_json()
    assert not {"attention_summary", "attention_norm_attended"} & set(config)
