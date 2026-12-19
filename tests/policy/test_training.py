"""Tests for training and scoring the neural policy, on synthetic samples."""

import dataclasses
import json

import numpy as np
import pytest
import torch
from torch import nn

from reason8.policy import network, sample_set, samples, scoring, training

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
    manifest = {"built_at": "now", "inputs": inputs().to_json()}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_the_network_stays_small():
    shape = network.Shape(
        answers=561, unit_types=598, roles=161, numeric=502, categories=(4, 4, 17, 6, 561)
    )
    assert network.weights(network.Policy(shape)) < 700_000
    assert network.multiply_adds(shape) < 4_000_000


def test_multiply_adds_count_every_remembered_and_lost_structure_the_samples_keep():
    shape = network.Shape(
        answers=561, unit_types=598, roles=161, numeric=502, categories=(4, 4, 17, 6, 561)
    )
    with_memories = dataclasses.replace(shape, memories=True)
    encoders = network.Policy(with_memories).entities

    def linear(module):
        return sum(
            m.in_features * m.out_features for m in module.modules() if isinstance(m, nn.Linear)
        )

    pooled = 2 * len(network.MEMORY_GROUPS) * shape.entity * shape.torso
    expected = (
        linear(encoders.remembered) * samples.MAX_REMEMBERED
        + linear(encoders.lost) * samples.MAX_LOST
        + pooled
    )
    assert network.multiply_adds(with_memories) - network.multiply_adds(shape) == expected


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
    names = training.array_names(True, True)
    batch = next(
        training.batches(
            sample_set.parts_of(directory, "train"), names, 16, np.random.default_rng(0), 1
        )
    )
    batch = training.with_strategy_kept(batch, 0.8, 0.5)
    found = training.losses(model, batch, training.mask_table(manifest, torch.device("cpu")))
    assert set(found) == set(training.HEADS)
    for loss in found.values():
        assert torch.isfinite(loss.mean) and loss.count > 0 and loss.weight > 0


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


def test_masked_losses_match_indexed_reference_and_handle_empty():
    torch.manual_seed(0)
    logits = torch.randn(4, 3, 5, requires_grad=True)
    labels = torch.tensor([[1, 2, -1], [0, -1, 4], [3, 1, 2], [-1, -1, -1]])
    where = labels >= 0

    loss, count, _ = training._cross_entropy(logits, labels, where)
    assert isinstance(count, torch.Tensor) and int(count.item()) == int(where.sum())
    ref = torch.nn.functional.cross_entropy(logits[where], labels[where])
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-8)
    (grad,) = torch.autograd.grad(loss, logits, retain_graph=True)
    (ref_grad,) = torch.autograd.grad(ref, logits)
    torch.testing.assert_close(grad, ref_grad, rtol=1e-5, atol=1e-8)

    empty = torch.zeros_like(where)
    empty_loss, empty_count, _ = training._cross_entropy(logits, labels, empty)
    assert empty_loss.item() == 0.0 and int(empty_count.item()) == 0
    (empty_grad,) = torch.autograd.grad(empty_loss, logits)
    assert torch.equal(empty_grad, torch.zeros_like(logits))

    stop_logits = torch.randn(4, 3, requires_grad=True)
    stop_labels = torch.randint(0, 2, (4, 3)).float()
    bce, bce_count, _ = training._binary_cross_entropy(stop_logits, stop_labels, where)
    assert isinstance(bce_count, torch.Tensor) and int(bce_count.item()) == int(where.sum())
    ref_bce = torch.nn.functional.binary_cross_entropy_with_logits(
        stop_logits[where], stop_labels[where]
    )
    torch.testing.assert_close(bce, ref_bce, rtol=1e-5, atol=1e-8)
    empty_bce, empty_bce_count, _ = training._binary_cross_entropy(stop_logits, stop_labels, empty)
    assert empty_bce.item() == 0.0 and int(empty_bce_count.item()) == 0


def test_pinned_batch_pool_gathers_and_copies_without_reallocating():
    pool = training.PinnedBatchPool(slots=2, pin=False)
    group = {
        "x": np.arange(20, dtype=np.float32).reshape(10, 2),
        "y": np.arange(10, dtype=np.int16),
    }
    first = pool.gather(group, np.array([1, 3, 5, 7]), capacity=4)
    second = pool.gather(group, np.array([0, 2]), capacity=4)
    assert torch.equal(first["y"], torch.tensor([1, 3, 5, 7], dtype=torch.int16))
    assert torch.equal(second["y"], torch.tensor([0, 2], dtype=torch.int16))
    assert first["x"].data_ptr() != second["x"].data_ptr()
    # third call wraps around to slot 0 without reallocating
    first_ptr = first["x"].data_ptr()
    third = pool.gather(group, np.array([4, 6, 8, 9]), capacity=4)
    assert third["x"].data_ptr() == first_ptr
    assert torch.equal(third["y"], torch.tensor([4, 6, 8, 9], dtype=torch.int16))

    copy_pool = training.PinnedBatchPool(slots=2, pin=False)
    copied = copy_pool.copy({"u": np.array([1, 2, 3], dtype=np.uint16)}, capacity=4)
    assert copied["u"].dtype == torch.int32
    assert copied["u"].tolist() == [1, 2, 3]


def test_patience_stops_early_and_keeps_lowest_answer_loss_weights(directory, tmp_path):
    config = training.Config(
        name="early",
        epochs=10,
        batch=32,
        warmup_steps=1,
        learning_rate=0.0,  # constant loss so validation never improves after step 1
        patience=2,
        evaluations_per_epoch=2,
        use_entities=False,
    )
    path = training.train(directory, tmp_path / "models", config, log=lambda _: None)
    document = torch.load(path, weights_only=False)
    assert document["training"]["steps"] < int(4 * config.epochs)
    assert document["training"]["kept_step"] == document["training"]["history"][0]["step"]


def test_combine_losses_weights_sparse_heads():
    found = {
        "what": training.HeadLoss(torch.tensor(2.0), torch.tensor(100), torch.tensor(100.0)),
        "spot": training.HeadLoss(torch.tensor(4.0), torch.tensor(4), torch.tensor(4.0)),
        "facing": training.HeadLoss(torch.tensor(0.0), torch.tensor(0), torch.tensor(0.0)),
    }
    assert torch.isclose(training.combine_losses(found, "uniform"), torch.tensor(6.0))
    assert torch.isclose(
        training.combine_losses(found, "frequency"), torch.tensor(2.0 + 4.0 * 0.04)
    )
    assert torch.isclose(training.combine_losses(found, "sqrt"), torch.tensor(2.0 + 4.0 * 0.2))
    with pytest.raises(ValueError, match="unknown loss_weighting"):
        training.combine_losses(found, "bogus")


def test_the_facing_weight_scales_only_the_facing_loss():
    found = {
        "what": training.HeadLoss(torch.tensor(2.0), torch.tensor(100), torch.tensor(100.0)),
        "facing": training.HeadLoss(torch.tensor(4.0), torch.tensor(25), torch.tensor(25.0)),
    }
    assert torch.isclose(
        training.combine_losses(found, "uniform", facing_weight=0.25), torch.tensor(3.0)
    )
    assert torch.isclose(
        training.combine_losses(found, "sqrt", facing_weight=0.25),
        torch.tensor(2.0 + 4.0 * 0.5 * 0.25),
    )
    assert "facing_weight" not in training.Config(name="x").to_json()
    assert training.Config(name="x", facing_weight=0.25).to_json()["facing_weight"] == 0.25


def test_scaled_pointers_scales_policy_dot_products_without_breaking_legacy_shapes(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    unscaled = training.make_model(manifest, training.Config(scaled_pointers=False))
    scaled = training.make_model(manifest, training.Config(scaled_pointers=True))
    scaled.load_state_dict(unscaled.state_dict())
    names = training.array_names(True, True)
    batch = next(
        training.batches(
            sample_set.parts_of(directory, "train"), names, 8, np.random.default_rng(0), 1
        )
    )
    batch = training.with_strategy_kept(batch, 1.0, 1.0)
    with torch.no_grad():
        out_unscaled = unscaled(batch)
        out_scaled = scaled(batch)
    factor = scaled.shape.query**-0.5
    spot_valid = batch["spots_state"] >= 0
    torch.testing.assert_close(
        out_scaled["spot"][:, 0][spot_valid],
        out_unscaled["spot"][:, 0][spot_valid] * factor,
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        out_scaled["anchor"][:, 0, 0],
        out_unscaled["anchor"][:, 0, 0] * factor,
        rtol=1e-5,
        atol=1e-5,
    )
    # legacy shape json without scaled_pointers defaults to False
    legacy_json = unscaled.shape.to_json()
    legacy_json.pop("scaled_pointers")
    assert network.Shape.from_json(legacy_json).scaled_pointers is False


def test_runs_ledger_and_overwrite_guard(directory, tmp_path):
    config = training.Config(name="guarded", epochs=1, batch=32, warmup_steps=1, use_entities=False)
    out = tmp_path / "models"
    path = training.train(directory, out, config, log=lambda _: None)
    ledger = out / "runs.jsonl"
    assert ledger.is_file()
    entries = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert len(entries) == 1
    assert entries[0]["kind"] == "policy" and entries[0]["name"] == "guarded"
    assert entries[0]["path"] == str(path)

    with pytest.raises(FileExistsError, match="--overwrite"):
        training.train(directory, out, config, log=lambda _: None)

    training.train(directory, out, config, log=lambda _: None, overwrite=True)
    entries = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert len(entries) == 2


def test_sample_weight_trains_and_stays_v4_backward_compatible(directory, tmp_path):
    manifest = json.loads((directory / "manifest.json").read_text())
    model = training.make_model(manifest, training.Config(use_entities=False))
    masks = training.mask_table(manifest, torch.device("cpu"))
    names = training.array_names(False, True)
    train_parts = sample_set.parts_of(directory, "train")

    # v4 cache without sample_weight.npy works with no sample_weight in batch.
    for part in train_parts:
        sw_path = part / "sample_weight.npy"
        if sw_path.exists():
            sw_path.unlink()
    v4_batch = next(training.batches(train_parts, names, 16, np.random.default_rng(0), 1))
    assert "sample_weight" not in v4_batch
    v4_batch = training.with_strategy_kept(v4_batch, 1.0, 1.0)
    v4_loss = training.losses(model, v4_batch, masks)["what"][0]
    assert torch.isfinite(v4_loss)

    # v5 cache with sample_weight.npy loads weights and changes weighted loss vs uniform.
    for part in train_parts:
        count = np.load(part / "what.npy").shape[0]
        weights = np.ones(count, dtype=np.float32)
        weights[::4] = samples.IDLE_SAMPLE_WEIGHT
        np.save(part / "sample_weight.npy", weights)
    v5_batch = next(training.batches(train_parts, names, 16, np.random.default_rng(0), 1))
    assert "sample_weight" in v5_batch
    assert float(v5_batch["sample_weight"].max()) == samples.IDLE_SAMPLE_WEIGHT
    v5_batch = training.with_strategy_kept(v5_batch, 1.0, 1.0)
    v5_loss = training.losses(model, v5_batch, masks)["what"][0]
    assert torch.isfinite(v5_loss)
    assert not torch.isclose(v5_loss, v4_loss)

    # Also combines cleanly with per-order order_weights (outcome/action weights).
    v5_batch["order_weights"] = torch.full_like(v5_batch["orders_what"], 2.0, dtype=torch.float32)
    combined_loss = training.losses(model, v5_batch, masks)["what"][0]
    assert torch.isfinite(combined_loss)
    assert torch.isclose(combined_loss, v5_loss, atol=1e-5)


def test_the_validation_loss_does_not_depend_on_the_batch_size(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    torch.manual_seed(0)
    model = training.make_model(manifest, training.Config(use_entities=False))
    masks = training.mask_table(manifest, torch.device("cpu"))
    names = training.array_names(False, True)
    parts = sample_set.parts_of(directory, "validation")
    # the weights of the samples differ, so batches of unequal weight average unequally
    for part in parts:
        count = np.load(part / "what.npy").shape[0]
        np.save(part / "sample_weight.npy", np.linspace(0.1, 3.0, count).astype(np.float32))

    def validation(batch: int) -> dict[str, float]:
        return training.evaluate_losses(model, parts, names, masks, torch.device("cpu"), batch)

    whole = validation(4096)
    assert validation(7) == pytest.approx(whole, rel=1e-5)


def test_target_groups_separates_reclaim_unit_and_reclaim_feature():
    units = 4
    total = 10
    kinds = torch.tensor(
        [[samples.RECLAIM_UNIT, samples.RECLAIM_FEATURE, samples.RESURRECT, samples.REPAIR]],
        dtype=torch.int8,
    )
    groups = training.target_groups(kinds, units, total)
    assert groups[0, 0, :units].all() and not groups[0, 0, units:].any()
    assert not groups[0, 1, :units].any() and groups[0, 1, units:].all()
    assert not groups[0, 2, :units].any() and groups[0, 2, units:].all()
    assert groups[0, 3, :units].all() and not groups[0, 3, units:].any()


def test_export_validates_and_writes_v5_507_numeric_and_563_answers(tmp_path):
    from reason8.policy import export

    answers = [f"u{i}" for i in range(560)] + [
        samples.RECLAIM_UNIT_ANSWER,
        samples.STAY_IDLE,
        "<unknown>",
    ]
    numeric = [f"n{i}" for i in range(502)] + list(samples.V5_NUMERIC)
    categorical = {"faction": ["Armada", "Cortex"], "builder_kind": ["commander", "factory"]}
    v5_inputs = {
        "answers": answers,
        "numeric": numeric,
        "categorical": categorical,
        "roles": ["mex", "lab", "other"],
        "unit_types": ["armcom", "armlab", "armmex", "<radar>"],
        "extractors": ["armmex"],
    }
    shape = network.Shape(
        answers=563,
        unit_types=4,
        roles=3,
        numeric=507,
        categories=(3, 3),
        entity=8,
        entity_hidden=6,
        type_embedding=4,
        answer_embedding=5,
        vector=7,
        strategy=4,
        torso=12,
        query=4,
        cell_hidden=6,
        use_strategy=False,
    )
    model = network.Policy(shape).eval()
    export.validate_inputs(shape, v5_inputs)
    out_file = tmp_path / "v5.r8onnx"
    written = export.write_file(
        out_file, model, v5_inputs, {"name": "v5_mvp", "skill_quantiles": {}}
    )
    assert written > 0
    header = export.read_header(out_file)
    assert len(header["inputs"]["numeric"]) == 507
    assert header["inputs"]["numeric"][-5:] == list(samples.V5_NUMERIC)
    assert len(header["inputs"]["answers"]) == 563
    assert header["inputs"]["answers"][-3:] == [
        samples.RECLAIM_UNIT_ANSWER,
        samples.STAY_IDLE,
        "<unknown>",
    ]


@pytest.fixture
def v6_directory(tmp_path):
    answers = [*ANSWERS[:-1], samples.RECLAIM_UNIT_ANSWER, samples.STAY_IDLE, "<unknown>"]
    stay = answers.index(samples.STAY_IDLE)
    reclaim_unit = answers.index(samples.RECLAIM_UNIT_ANSWER)
    generator = np.random.default_rng(0)
    for split, games in (("train", 2), ("validation", 1)):
        for game in range(games):
            out = tmp_path / split / f"part-{split}-{game:06d}"
            out.mkdir(parents=True)
            arrays = synthetic_part(40, 100 + game, generator)
            arrays["orders_what"][:10, 0] = stay
            arrays["orders_kind"][:10, 0] = samples.MOBILE_STAY
            arrays["orders_what"][10:20, 2] = reclaim_unit
            arrays["remembered_type"][:, :5] = generator.integers(0, 3, (40, 5))
            arrays["remembered_age"][:, :5] = 120
            arrays["lost_type"][:, :2] = 1
            arrays["spots_level"][:, :10] = generator.integers(0, 3, (40, 10))
            arrays["orders_area"][:, 2] = generator.integers(0, 2, 40)
            arrays["orders_radius"][:, 2] = np.where(
                arrays["orders_area"][:, 2] == 1, generator.integers(0, samples.RADIUS_BINS, 40), -1
            )
            for name, array in arrays.items():
                np.save(out / f"{name}.npy", array)
    built = inputs()
    built.answers = answers
    built.masks = [list(range(len(answers))), list(range(1, len(answers)))]
    manifest = {
        "built_at": "now",
        "inputs": built.to_json(),
        "settings": {"v5_numeric": [], "idle_numeric": ["metal"], "wreck_numeric": []},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_arm_rows_leave_out_stays_and_answer_reclaim_unit_as_reclaim(v6_directory):
    manifest = json.loads((v6_directory / "manifest.json").read_text())
    answers = manifest["inputs"]["answers"]
    group = {
        "orders_what": np.array(
            [
                [answers.index(samples.STAY_IDLE), -1],
                [answers.index(samples.RECLAIM_UNIT_ANSWER), 0],
            ]
        ),
        "frame": np.array([1, 2]),
    }
    shipped = training.ArmRows(training.arm_settings(training.SHIPPED, manifest), manifest)
    kept = shipped({name: array.copy() for name, array in group.items()})
    np.testing.assert_array_equal(kept["frame"], [2])
    np.testing.assert_array_equal(kept["orders_what"], [[answers.index("reclaim"), 0]])
    new = training.ArmRows(training.arm_settings(training.NEW, manifest), manifest)
    np.testing.assert_array_equal(new(group.copy())["orders_what"], group["orders_what"])


def test_the_answers_arm_learns_every_new_answer_with_the_shipped_inputs():
    manifest = {
        "settings": {
            "v5_numeric": ["busy_factories"],
            "global_awareness_numeric": ["enemy_seen_mobile_light"],
            "idle_numeric": ["idle_constructors", *training.ASKED_IDLE],
            "wreck_numeric": ["wreck_metal"],
            "loss_numeric": ["lost_assault_1_min"],
        }
    }
    arm = training.arm_settings(training.ANSWERS, manifest)
    assert arm.numeric_dropped == (
        "busy_factories",
        "enemy_seen_mobile_light",
        "idle_constructors",
        "wreck_metal",
        "lost_assault_1_min",
    )
    assert arm.stay and arm.reclaim_unit and arm.area_heads
    assert not arm.memories and not arm.spot_levels
    assert "lost_assault_1_min" in training.arm_settings(training.SHIPPED, manifest).numeric_dropped
    assert "lost_assault_1_min" not in training.arm_settings(training.NEW, manifest).numeric_dropped


def test_a_training_of_the_newest_samples_decides_leave_it_apart_by_default():
    settings = {"v5_numeric": [], "idle_numeric": [*training.ASKED_IDLE], "wreck_numeric": []}
    newest = {"format": samples.FORMAT, "settings": settings}
    older = {"format": "reason8.policy-samples/4", "settings": settings}
    assert training.default_arm(newest) == training.LEAVE_APART
    assert training.arm_settings(None, newest) == training.arm_settings(
        training.LEAVE_APART, newest
    )
    assert training.default_arm(older) is None
    assert training.arm_settings(None, older) == training.ArmSettings()


def test_validation_reads_the_arm_s_samples_with_and_without_the_cache(v6_directory):
    manifest = json.loads((v6_directory / "manifest.json").read_text())
    config = training.Config(name="shipped", arm=training.SHIPPED, use_strategy=False)
    model = training.make_model(manifest, config)
    arm = training.arm_settings(training.SHIPPED, manifest)
    arm_rows = training.ArmRows(arm, manifest)
    masks = training.mask_table(manifest, torch.device("cpu"), arm)
    parts = sample_set.parts_of(v6_directory, "validation")
    names = training.array_names(True, False, arm)
    stay = manifest["inputs"]["answers"].index(samples.STAY_IDLE)
    assert any((np.load(part / "orders_what.npy")[:, 0] == stay).any() for part in parts)
    cached = list(
        training.batches(
            parts, names, 4096, np.random.default_rng(0), len(parts), False, arm_rows=arm_rows
        )
    )
    device = torch.device("cpu")
    read = training.evaluate_losses(model, parts, names, masks, device, arm_rows=arm_rows)
    from_cache = training.evaluate_losses(
        model, parts, names, masks, device, cached_batches=cached, arm_rows=arm_rows
    )
    assert read == pytest.approx(from_cache)
    # the arm leaves out the stay_idle checkpoints, which the plain samples score
    assert training.evaluate_losses(model, parts, names, masks, device) != pytest.approx(read)


def test_leaving_the_builder_teaches_only_the_yes_or_no(v6_directory):
    manifest = json.loads((v6_directory / "manifest.json").read_text())
    config = training.Config(name="apart", arm=training.LEAVE_APART, use_strategy=False)
    model = training.make_model(manifest, config)
    arm = training.arm_settings(training.LEAVE_APART, manifest)
    masks = training.mask_table(manifest, torch.device("cpu"), arm)
    stay = manifest["inputs"]["answers"].index(samples.STAY_IDLE)
    assert not masks[:, stay].any()
    names = [*training.array_names(True, False, arm), "sample_weight"]
    (batch,) = training.batches(
        sample_set.parts_of(v6_directory, "train")[:1],
        names,
        1 << 20,
        np.random.default_rng(0),
        1,
        shuffle=False,
    )
    batch = training.to_device(batch, torch.device("cpu"))
    left = batch["orders_what"][:, 0] == stay
    assert left.any() and (~left).any()

    found = training.losses(model, batch, masks)
    ordered = {name: array[~left] for name, array in batch.items()}
    alone = training.losses(model, ordered, masks)

    assert found["leave"][1] == left.numel()
    for head in ("what", "stop", "target"):
        torch.testing.assert_close(found[head], alone[head])
    one_answer = training.Config(name="d", arm=training.ANSWERS, use_strategy=False)
    one_answer_masks = training.mask_table(
        manifest, torch.device("cpu"), training.arm_settings(training.ANSWERS, manifest)
    )
    found = training.losses(training.make_model(manifest, one_answer), batch, one_answer_masks)
    assert "leave" not in found


def test_the_leave_loss_weighs_each_sample_by_its_sample_and_order_weights(v6_directory):
    manifest = json.loads((v6_directory / "manifest.json").read_text())
    config = training.Config(name="apart", arm=training.LEAVE_APART, use_strategy=False)
    torch.manual_seed(0)
    model = training.make_model(manifest, config).eval()
    arm = training.arm_settings(training.LEAVE_APART, manifest)
    masks = training.mask_table(manifest, torch.device("cpu"), arm)
    stay = manifest["inputs"]["answers"].index(samples.STAY_IDLE)
    names = [*training.array_names(True, False, arm), "sample_weight"]
    (batch,) = training.batches(
        sample_set.parts_of(v6_directory, "train")[:1],
        names,
        1 << 20,
        np.random.default_rng(0),
        1,
        shuffle=False,
    )
    batch = training.to_device(batch, torch.device("cpu"))
    count = batch["orders_what"].shape[0]
    batch["sample_weight"] = torch.linspace(0.5, 2.0, count)
    # outcome and action weights, of which only the first order's counts for the leave
    batch["order_weights"] = (
        torch.linspace(3.0, 0.25, count).unsqueeze(1).expand(-1, batch["orders_what"].shape[1])
        + torch.arange(batch["orders_what"].shape[1]).float()
    )

    scores = model(batch)["leave"].float()
    assert scores.std() > 0  # the samples are scored differently
    left = (batch["orders_what"][:, 0] == stay).float()
    weights = batch["sample_weight"] * batch["order_weights"][:, 0]
    probability = torch.sigmoid(scores)
    per_sample = -(left * torch.log(probability) + (1 - left) * torch.log(1 - probability))
    expected = (per_sample * weights).sum() / weights.sum()
    reversed_labels = (
        -((1 - left) * torch.log(probability) + left * torch.log(1 - probability)) * weights
    ).sum() / weights.sum()

    found, _ = training.losses(model, batch, masks)["leave"][:2]
    torch.testing.assert_close(found, expected, rtol=1e-5, atol=1e-6)
    assert not torch.isclose(found, reversed_labels)


@pytest.mark.parametrize("arm", training.ARMS)
def test_each_arm_trains_and_keeps_its_inputs(v6_directory, tmp_path, arm):
    config = training.Config(name=arm, epochs=1, batch=16, warmup_steps=2, arm=arm)
    path = training.train(v6_directory, tmp_path / "models", config, log=lambda _: None)
    document = torch.load(path, weights_only=False)
    shape = network.Shape.from_json(document["shape"])
    assert shape.memories == (arm == training.NEW)
    assert shape.area_heads == (arm != training.SHIPPED)
    assert shape.numeric_dropped == ((1,) if arm != training.NEW else ())
    assert (shape.leave_answer is not None) == (arm == training.LEAVE_APART)
    network.Policy(shape).load_state_dict(document["state"])


def test_scoring_reads_each_checkpoint_as_its_arm_on_the_steps_every_arm_reads(
    v6_directory, tmp_path
):
    paths = [
        training.train(
            v6_directory,
            tmp_path / "models",
            training.Config(name=arm, epochs=1, batch=16, warmup_steps=2, arm=arm),
            log=lambda _: None,
        )
        for arm in training.ARMS
    ]
    # the validation game has 40 steps, of which 10 are idle checkpoints the shipped arm
    # does not read
    text = scoring.score(v6_directory, paths, "validation", rounds=20)
    assert "1 games, 30 steps" in text
    assert "10 idle checkpoints are left out" in text
    for arm in training.ARMS:
        assert f"| {arm} " in text
    without_shipped = scoring.score(v6_directory, paths[1:], "validation", rounds=20)
    assert "1 games, 40 steps" in without_shipped


def test_leave_combines_with_the_orders_as_its_complement():
    orders = torch.tensor([[0.5, 0.0, 0.25, 0.25], [0.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    leave_logit = torch.tensor([0.0, np.log(3.0)])  # P(leave) 0.5 and 0.75

    combined = scoring.with_leave(orders, leave_logit, leave_answer=1)

    torch.testing.assert_close(
        combined,
        torch.tensor([[0.25, 0.5, 0.125, 0.125], [0.0, 0.75, 0.25, 0.0]], dtype=torch.float64),
    )
