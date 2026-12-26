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


def test_every_loss_is_finite(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    model = training.make_model(manifest, training.Config())
    names = training.array_names(True, True)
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


def numeric_parts(directory, columns):
    """Training parts holding only `columns`, one array of rows by numbers for each part."""
    parts = []
    for index, numeric in enumerate(columns):
        part = directory / f"part-{index:06d}"
        part.mkdir(parents=True)
        np.save(part / "numeric.npy", np.asarray(numeric, np.float16))
        parts.append(part)
    return parts


def test_a_rare_building_is_not_scaled_below_the_floor(tmp_path):
    numeric = np.zeros((10_000, 3))
    numeric[0, 0] = np.log1p(1)  # one row of a building nobody else owns
    numeric[:, 1] = np.tile([-2.0, 2.0], 5_000)
    numeric[:, 2] = 3.0
    parts = numeric_parts(tmp_path, [numeric])

    _, unfloored = training.numeric_normalisation(parts, scale_floor=0.0)
    assert np.log1p(1) / unfloored[0] > 50
    mean, scale = training.numeric_normalisation(parts)
    np.testing.assert_allclose(scale, [0.20, 2.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(mean, [np.log1p(1) / 10_000, 0.0, 3.0], rtol=1e-3, atol=1e-7)
    assert mean.dtype == scale.dtype == np.float32


def test_the_normalisation_covers_parts_from_first_to_last(tmp_path):
    parts = numeric_parts(tmp_path, [np.full((4, 1), index) for index in range(31)])
    # every second part of 31, against the mean of 1.5 the first four would give
    mean, scale = training.numeric_normalisation(parts)
    assert mean[0] == 15.0
    assert scale[0] == pytest.approx(np.std(np.arange(0, 31, 2)))
    assert training.numeric_normalisation(parts, count=2)[0][0] == 15.0


def test_the_normalisation_uses_every_row_when_parts_are_few(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "NORMALISATION_ROWS", 7)
    generator = np.random.default_rng(0)
    rows = [generator.normal(5, 3, (count, 4)).astype(np.float16) for count in (20, 3, 14)]
    parts = numeric_parts(tmp_path, rows)
    mean, scale = training.numeric_normalisation(parts)
    whole = np.concatenate(rows).astype(np.float64)
    np.testing.assert_allclose(mean, whole.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(scale, whole.std(axis=0), rtol=1e-6)


def test_a_floor_above_one_holds_for_numbers_that_never_vary(tmp_path):
    numeric = np.tile([[3.0, -4.0], [3.0, 4.0]], (10, 1))
    parts = numeric_parts(tmp_path, [numeric])
    assert training.numeric_normalisation(parts, scale_floor=2.5)[1].tolist() == [2.5, 4.0]
    assert training.numeric_normalisation(parts, scale_floor=1.0)[1].tolist() == [1.0, 4.0]


@pytest.mark.parametrize(
    ("rows", "count"), [([], 16), ([2], 0), ([0, 0], 16)], ids=["no parts", "none chosen", "empty"]
)
def test_a_normalisation_without_rows_is_refused(tmp_path, rows, count):
    parts = numeric_parts(tmp_path, [np.zeros((length, 2)) for length in rows])
    with pytest.raises(ValueError, match="no rows to measure"):
        training.numeric_normalisation(parts, count=count)


def test_a_policy_trained_from_scratch_gets_the_scale_floor(directory, tmp_path):
    for part in training.parts_of(directory, "train"):
        numeric = np.load(part / "numeric.npy")
        numeric[:, 1] = 0
        numeric[0, 1] = 0.1
        np.save(part / "numeric.npy", numeric)
    settings = {"epochs": 1, "batch": 32, "warmup_steps": 1, "use_entities": False}

    def trained(name, **changes):
        config = training.Config(name=name, **settings, **changes)
        path = training.train(directory, tmp_path / "models", config, log=lambda _: None)
        return path, torch.load(path, weights_only=False)

    _, floored = trained("floored")
    assert floored["config"]["scale_floor"] == 0.20
    assert floored["state"]["numeric_scale"].min().item() == pytest.approx(0.20)
    unfloored_path, unfloored = trained("unfloored", scale_floor=0.0)
    assert "scale_floor" not in unfloored["config"]
    assert unfloored["state"]["numeric_scale"].min() < 0.05
    _, tuned = trained("tuned", init_from=str(unfloored_path))
    assert "scale_floor" not in tuned["config"]
    assert torch.equal(tuned["state"]["numeric_scale"], unfloored["state"]["numeric_scale"])


#: Trainings from before the scaling had settings: their configs record none of these.
LEGACY = {"scale_floor": 0.0, "numeric_clip": None}
QUICK = {"epochs": 1, "batch": 16, "warmup_steps": 1, "use_entities": False}


class Stopped(Exception):
    pass


def stop_training(directory, out, config):
    """A training of `config` that stops after its first checkpoint, which it returns."""

    def stop_at_the_second_evaluation(message):
        if message.startswith("step ") and (out / f"{config.name}.checkpoint.pt").is_file():
            raise Stopped

    with pytest.raises(Stopped):
        training.train(directory, out, config, log=stop_at_the_second_evaluation)
    return out / f"{config.name}.checkpoint.pt"


def test_a_stopped_training_goes_on_with_the_scaling_it_began_with(directory, tmp_path):
    out = tmp_path / "models"
    checkpoint = stop_training(directory, out, training.Config(**QUICK, **LEGACY))
    began = torch.load(checkpoint, weights_only=False)
    assert not set(training.NORMALISATION) & set(began["config"])

    said = []
    path = training.train(directory, out, training.Config(**QUICK), log=said.append)
    assert any("resumed from" in line for line in said)
    finished = torch.load(path, weights_only=False)
    assert finished["config"] == began["config"]
    assert torch.equal(finished["state"]["numeric_scale"], began["model"]["numeric_scale"])


@pytest.mark.parametrize("name", list(LEGACY))
def test_a_stopped_training_refuses_another_scaling_when_asked_for(directory, tmp_path, name):
    out = tmp_path / "models"
    stop_training(directory, out, training.Config(**QUICK, **LEGACY))
    with pytest.raises(RuntimeError, match="another config"):
        training.train(directory, out, training.Config(**QUICK), explicit=[name])
    same = training.Config(**QUICK, **LEGACY)
    assert training.train(directory, out, same, explicit=list(LEGACY)).is_file()


#: What a checkpoint recorded before the trainer lost its unused switches.
OLD_DEFAULTS = {"scaled_pointers": False, "patience": None, "compile": False}


def record_settings(checkpoint, settings):
    saved = torch.load(checkpoint, weights_only=False)
    saved["config"] |= settings
    torch.save(saved, checkpoint)


@pytest.mark.parametrize("scaling", [{}, LEGACY], ids=["scaled as now", "legacy scaling"])
def test_a_checkpoint_from_before_the_dropped_switches_resumes(directory, tmp_path, scaling):
    out = tmp_path / "models"
    checkpoint = stop_training(directory, out, training.Config(**QUICK, **scaling))
    record_settings(checkpoint, OLD_DEFAULTS)
    said = []
    path = training.train(directory, out, training.Config(**QUICK), log=said.append)
    assert any("resumed from" in line for line in said)
    trained_with = torch.load(path, weights_only=False)["config"]
    assert trained_with == training.Config(**QUICK, **scaling).to_json()


@pytest.mark.parametrize(
    "used",
    [{"scaled_pointers": True}, {"patience": 3}, {"compile": True}, {"batch": 17}],
    ids=str,
)
def test_a_checkpoint_trained_with_another_setting_is_not_resumed(directory, tmp_path, used):
    out = tmp_path / "models"
    checkpoint = stop_training(directory, out, training.Config(**QUICK))
    record_settings(checkpoint, OLD_DEFAULTS | used)
    with pytest.raises(RuntimeError, match="trained with another config"):
        training.train(directory, out, training.Config(**QUICK))


@pytest.mark.parametrize(
    "setting",
    [
        {"scale_floor": -1.0},
        {"scale_floor": float("nan")},
        {"numeric_clip": -6.0},
        {"numeric_clip": float("inf")},
    ],
)
def test_a_damaged_checkpoint_cannot_bring_in_an_unusable_scaling(directory, tmp_path, setting):
    out = tmp_path / "models"
    (name,) = setting
    config = training.Config(**QUICK)
    checkpoint = stop_training(directory, out, config)
    saved = torch.load(checkpoint, weights_only=False)
    saved["config"] |= setting
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError, match=rf"checkpoint\.pt: {name} must be"):
        training.train(directory, out, config)

    checkpoint.unlink()
    parent = training.train(directory, out, config, log=lambda _: None)
    document = torch.load(parent, weights_only=False)
    document["config"] |= setting
    torch.save(document, parent)
    tuned = training.Config(**QUICK, name="tuned", init_from=str(parent))
    with pytest.raises(ValueError, match=rf"{parent.name}: {name} must be"):
        training.train(directory, out, tuned)


def spiked(batch, model, sigma):
    """`batch` with every number of the vector `sigma` standard deviations off its mean,
    upwards and downwards by turns."""
    signs = torch.tensor([1.0, -1.0]).repeat(model.shape.numeric)[: model.shape.numeric]
    numeric = model.numeric_mean + signs * sigma * model.numeric_scale
    return batch | {"numeric": numeric.expand(batch["numeric"].shape).clone()}


def test_the_clip_only_changes_numbers_beyond_it(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    clipped = training.make_model(manifest, training.Config()).eval()
    free = training.make_model(manifest, training.Config(numeric_clip=None)).eval()
    free.load_state_dict(clipped.state_dict())
    for model in (clipped, free):
        model.set_normalisation(torch.tensor([0.5, 2.0]), torch.tensor([0.25, 4.0]))
    names = training.array_names(True, True)
    parts = training.parts_of(directory, "train")
    batch = next(training.batches(parts, names, 8, np.random.default_rng(0), 1))
    batch = training.with_strategy_kept(batch, 1.0, 1.0)

    def torso(model, sigma):
        with torch.no_grad():
            return model.encode(spiked(batch, model, sigma))[0]

    assert torch.equal(torso(clipped, 5.5), torso(free, 5.5))
    assert torch.equal(torso(clipped, 50.0), torso(clipped, 6.0))
    assert torch.equal(torso(clipped, 50.0), torso(free, 6.0))
    assert not torch.allclose(torso(free, 50.0), torso(free, 6.0))


def test_files_without_a_clip_stay_as_they_were():
    shape = network.Shape(answers=5, unit_types=3, roles=2, numeric=2, categories=(3,))
    assert "numeric_clip" not in shape.to_json()
    assert network.Shape.from_json(shape.to_json()).numeric_clip is None
    unlimited = training.Config(scale_floor=0.0, numeric_clip=None).to_json()
    assert not {"scale_floor", "numeric_clip"} & set(unlimited)
    clipped = network.Shape(**{**vars(shape), "numeric_clip": 6.0})
    assert network.Shape.from_json(json.loads(json.dumps(clipped.to_json()))) == clipped


def test_a_fine_tuned_policy_keeps_the_clip_it_starts_from(directory, tmp_path):
    settings = {"epochs": 1, "batch": 32, "warmup_steps": 1, "use_entities": False}

    def trained(name, **changes):
        config = training.Config(name=name, **settings, **changes)
        path = training.train(directory, tmp_path / "models", config, log=lambda _: None)
        model, document = training.load(path, torch.device("cpu"))
        assert model.shape.numeric_clip == document["config"].get("numeric_clip")
        return path, model.shape.numeric_clip

    new, clip = trained("new")
    assert clip == 6.0
    old, clip = trained("old", scale_floor=0.0, numeric_clip=None)
    assert clip is None
    assert trained("new_tuned", init_from=str(new), kl_weight=0.05)[1] == 6.0
    assert trained("old_tuned", init_from=str(old), kl_weight=0.05)[1] is None


@pytest.mark.parametrize("clip", [0.0, -6.0, float("inf"), float("nan")])
def test_a_clip_must_be_a_usable_number(directory, tmp_path, clip):
    with pytest.raises(ValueError, match="numeric_clip"):
        training.train(directory, tmp_path, training.Config(numeric_clip=clip))


@pytest.mark.parametrize("floor", [-0.1, float("inf"), float("nan")])
def test_a_scale_floor_must_be_a_usable_number(directory, tmp_path, floor):
    with pytest.raises(ValueError, match="scale_floor"):
        training.train(directory, tmp_path, training.Config(scale_floor=floor))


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


def test_combine_losses_weights_sparse_heads():
    found = {
        "what": training.HeadLoss(torch.tensor(2.0), torch.tensor(100), torch.tensor(100.0)),
        "spot": training.HeadLoss(torch.tensor(4.0), torch.tensor(4), torch.tensor(4.0)),
        "facing": training.HeadLoss(torch.tensor(0.0), torch.tensor(0), torch.tensor(0.0)),
    }
    assert torch.isclose(training.combine_losses(found, "uniform"), torch.tensor(6.0))
    assert torch.isclose(training.combine_losses(found, "sqrt"), torch.tensor(2.0 + 4.0 * 0.2))
    with pytest.raises(ValueError, match="unknown loss_weighting"):
        training.combine_losses(found, "bogus")


def test_saved_policy_shape_reads_back_and_refuses_scaled_pointers(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    shape = training.make_model(manifest, training.Config()).shape
    saved = {**shape.to_json(), "scaled_pointers": False}
    assert network.Shape.from_json(saved) == shape
    with pytest.raises(ValueError, match="scales its pointers"):
        network.Shape.from_json({**saved, "scaled_pointers": True})


def test_runs_ledger_and_overwrite_guard(directory, tmp_path):
    config = training.Config(name="guarded", epochs=2, batch=32, warmup_steps=1, use_entities=False)
    out = tmp_path / "models"
    path = training.train(directory, out, config, log=lambda _: None)
    ledger = out / "runs.jsonl"
    assert ledger.is_file()
    entries = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert len(entries) == 1
    assert entries[0]["kind"] == "policy" and entries[0]["name"] == "guarded"
    assert entries[0]["path"] == str(path)
    history = torch.load(path, weights_only=False)["training"]["history"]
    answer_loss = {record["step"]: record["validation"]["what"] for record in history}
    assert len(answer_loss) > 1
    assert entries[0]["best_validation_what"] == min(answer_loss.values())
    assert answer_loss[entries[0]["best_validation_step"]] == min(answer_loss.values())
    assert entries[0]["kept_step"] == entries[0]["steps"] == history[-1]["step"]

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
