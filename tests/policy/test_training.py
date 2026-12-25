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
    arrays["orders_repeat"][:, 2] = generator.integers(-1, 2, count)
    arrays["orders_replace"][:, 2] = generator.integers(-1, 2, count)
    arrays["queue_changed"] = generator.integers(-1, 2, count).astype(np.int8)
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


def test_a_wider_policy_trains_and_keeps_its_shape(directory, tmp_path):
    config = training.Config(name="wide", epochs=1, batch=16, warmup_steps=2, width=1.5)
    path = training.train(directory, tmp_path / "models", config, log=lambda _: None)
    document = torch.load(path, weights_only=False)
    shape = network.Shape.from_json(document["shape"])
    assert (shape.torso, shape.entity, shape.query) == (288, 96, 48)
    network.Policy(shape).load_state_dict(document["state"])


def with_repeat(directory):
    """`directory` with the settings of samples that tell what looks at factories left."""
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["settings"] = {
        "factory_repeat": {"look_frames": 60},
        "factory_replace": {"look_frames": 60},
        "factory_change": {"start_offset_frames": 450},
    }
    manifest["inputs"]["numeric"][-1] = "factory_repeat"
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_every_loss_is_finite(directory):
    manifest = with_repeat(directory)
    model = training.make_model(manifest, training.Config())
    names = training.array_names(True, True, True, True, True)
    batch = next(
        training.batches(
            training.parts_of(directory, "train"), names, 16, np.random.default_rng(0), 1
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


@pytest.mark.parametrize("answer", ["repeat", "replace"])
def test_a_policy_learns_what_players_do_to_a_queue(directory, tmp_path, answer):
    with_repeat(directory)
    for part in directory.glob("*/part-*"):
        arrays = np.load(part / f"orders_{answer}.npy")
        wanted = np.load(part / "numeric.npy")[:, 0] > 0.5
        arrays[:, 2] = wanted
        np.save(part / f"orders_{answer}.npy", arrays)
    config = training.Config(name=answer, epochs=60, batch=40, warmup_steps=2, use_entities=False)
    path = training.train(directory, tmp_path / "models", config, log=lambda _: None)
    history = torch.load(path, weights_only=False)["training"]["history"]
    assert history[-1]["validation"][answer] < 0.4 < history[0]["validation"][answer]
    text = scoring.score(directory, [path], "validation", rounds=20)
    assert "replaced the queue" in text
    assert "### Checks of running factories" in text


@pytest.mark.parametrize("answer", ["repeat", "replace"])
def test_what_a_look_left_counts_only_where_it_is_labelled(directory, answer):
    manifest = with_repeat(directory)
    model = training.make_model(manifest, training.Config(use_entities=False))
    masks = training.mask_table(manifest, torch.device("cpu"))
    names = training.array_names(False, True, factory_repeat=True, factory_replace=True)
    names += ["queue_changed"]
    parts = training.parts_of(directory, "train")[:1]
    batch = next(training.batches(parts, names, 40, np.random.default_rng(0), 1, shuffle=False))
    batch = training.with_strategy_kept(batch, 1.0, 1.0)
    found = training.losses(model, batch, masks)[answer]
    labelled = batch[f"orders_{answer}"] >= 0
    assert found.count == labelled.sum() < labelled.shape[0]
    logits = model(batch)[answer][labelled]
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, batch[f"orders_{answer}"][labelled].float()
    )
    torch.testing.assert_close(found.mean, expected)


def test_a_check_left_alone_weighs_its_sample_and_teaches_no_order(directory):
    manifest = with_repeat(directory)
    model = training.make_model(manifest, training.Config(use_entities=False))
    masks = training.mask_table(manifest, torch.device("cpu"))
    names = [*training.array_names(False, True, True, True, True), "sample_weight"]
    parts = training.parts_of(directory, "train")[:1]
    batch = next(training.batches(parts, names, 40, np.random.default_rng(0), 1, shuffle=False))
    batch = training.with_strategy_kept(batch, 1.0, 1.0)
    batch["sample_weight"][:] = 5.0
    left = batch["queue_changed"] == 0
    batch["orders_what"][left] = -1
    found = training.losses(model, batch, masks)
    checked = batch["queue_changed"] >= 0
    per_check = torch.nn.functional.binary_cross_entropy_with_logits(
        model(batch)["change"][checked], batch["queue_changed"][checked].float(), reduction="none"
    )
    weights = torch.where(left[checked], 5.0, 1.0)
    torch.testing.assert_close(found["change"].mean, (per_check * weights).sum() / weights.sum())
    assert found["what"].count == 3 * (~left).sum()


def test_the_scores_count_no_step_for_a_factory_left_alone(directory, tmp_path):
    with_repeat(directory)
    left = 0
    for part in training.parts_of(directory, "validation"):
        orders, changed = (
            np.load(part / f"{name}.npy") for name in ("orders_what", "queue_changed")
        )
        orders[changed == 0] = -1
        left += int((changed == 0).sum())
        np.save(part / "orders_what.npy", orders)
    config = training.Config(name="left", epochs=1, batch=16, warmup_steps=2)
    path = training.train(directory, tmp_path / "models", config, log=lambda _: None)
    text = scoring.score(directory, [path], "validation", rounds=5)
    assert 0 < left < 80
    assert f"2 games, {80 - left} steps" in text


def test_policies_without_the_repeat_stay_as_they_were(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    model = training.make_model(manifest, training.Config())
    assert not {"factory_repeat", "factory_replace", "factory_change"} & set(model.shape.to_json())
    assert not any(name.startswith(("repeat", "replace", "change")) for name in model.state_dict())
    assert not {"orders_repeat", "orders_replace", "queue_changed"} & set(
        training.array_names(True, True)
    )


@pytest.mark.parametrize("answer", ["factory_repeat", "factory_replace", "factory_change"])
def test_export_refuses_a_policy_the_library_cannot_play(directory, tmp_path, answer):
    from reason8.policy import export

    manifest = with_repeat(directory)
    manifest["settings"] = {answer: {"look_frames": 60}}
    model = training.make_model(manifest, training.Config(use_strategy=False))
    with pytest.raises(ValueError, match="cannot switch a factory's repeat"):
        export.write_file(tmp_path / "policy.r8onnx", model, manifest["inputs"], {})


def test_precision_recall_and_f1():
    wanted = np.array([True, True, True, False, False])
    given = np.array([True, False, False, True, False])
    precision, recall, f1 = scoring.precision_recall_f1(wanted, given)
    assert (precision, recall) == (1 / 2, 1 / 3)
    assert f1 == pytest.approx(0.4)
    nothing = np.zeros(5, bool)
    assert scoring.precision_recall_f1(nothing, nothing) == (0.0, 0.0, 0.0)


def look_arrays(looks):
    """The samples of looks at factories, given as (player, orders, first sample's order)."""
    rows = [(p, n, n - k) for p, n, start in looks for k in range(start, n)]
    held = np.array([left for _, _, left in rows])
    return {
        "match_id": np.ones(len(rows), np.int64),
        "player_slot": np.array([p for p, _, _ in rows]),
        "batch_size": np.array([n for _, n, _ in rows]),
        "orders_what": np.where(np.arange(samples.SEQUENCE) < held[:, None], 3, -1),
    }


def test_a_look_starts_once_however_many_orders_it_has():
    long = samples.SEQUENCE + 4
    arrays = look_arrays([(0, 3, 0), (0, 3, 0), (1, 3, 1), (1, long, 0), (1, 1, 0), (1, 1, 0)])
    started = np.flatnonzero(scoring.looks_started(arrays))
    assert started.tolist() == [0, 3, 6, 8, 8 + long, 9 + long]


def test_the_repeat_report_counts_looks_and_not_orders():
    arrays = look_arrays([(0, 3, 0), (0, 1, 0)])
    label = np.full((4, samples.SEQUENCE), -1)
    label[[0, 1, 2, 3], [2, 1, 0, 0]] = [1, 1, 1, 0]
    found = {"orders_repeat": label, "repeat_probability": np.full(label.shape, 0.9)}
    report = scoring.repeat_report(found, np.zeros(4, bool), scoring.looks_started(arrays))
    assert "2 looks at a factory: players leave it on repeat after 50.0%" in "\n".join(report)


def test_the_check_report_counts_what_each_sample_stands_for():
    checks = {
        "queue_changed": np.array([1, 0, -1, 1]),
        "sample_weight": np.array([0.5, 5.0, 1.0, 1.0]),
    }
    text = "\n".join(scoring.check_report(np.array([0.8, 0.2, 0.9, 0.4]), checks))
    assert "7 checks" in text
    assert "players change it at 28.6%, the policy at 31.4%" in text
    assert "Players make 54.5% of the policy's changes too, and it makes 60.0% of theirs" in text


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


def test_scaled_pointers_scales_policy_dot_products_without_breaking_legacy_shapes(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    unscaled = training.make_model(manifest, training.Config(scaled_pointers=False))
    scaled = training.make_model(manifest, training.Config(scaled_pointers=True))
    scaled.load_state_dict(unscaled.state_dict())
    names = training.array_names(True, True)
    batch = next(
        training.batches(
            training.parts_of(directory, "train"), names, 8, np.random.default_rng(0), 1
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
    train_parts = training.parts_of(directory, "train")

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
    parts = training.parts_of(directory, "validation")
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
