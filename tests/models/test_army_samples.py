"""Tests for the samples and the network of the army model (`reason8.army.samples`,
`reason8.army.network`)."""

import numpy as np
import polars as pl
import pytest
import torch

from reason8.army import export, network, samples, training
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
    assert all(torch.isfinite(loss.mean) for loss in found.values())
    out = model(batch)
    given = (batch["army_given"] > 0) & batch["army_mask"]
    assert (out["units"][given] < -1e8).all()
    assert (out["threat"][~batch["threats_mask"]] < -1e8).all()


def test_saved_army_shape_reads_back_and_refuses_scaled_pointers():
    model, _ = export.synthetic_model(seed=1)
    saved = {**model.shape.to_json(), "scaled_pointers": False}
    assert network.Shape.from_json(saved) == model.shape
    with pytest.raises(ValueError, match="scales its pointers"):
        network.Shape.from_json({**saved, "scaled_pointers": True})


@pytest.fixture
def stopped_training(tmp_path, monkeypatch):
    """A training of the synthetic network that stopped after its first checkpoint: gives the
    checkpoint and a function that starts the same training again, returning its log."""
    model, inputs = export.synthetic_model()
    batch = export.synthetic_batch(inputs, 6)
    batch["true_units"] = batch["army_chosen"].sum(1).astype(np.int16)
    for name in ("command", "has_place", "place_dx", "place_dz"):
        batch[name] = np.zeros(6, np.int16)
    size = len(inputs["numeric"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(training, "make_model", lambda *_: model)
    monkeypatch.setattr(
        training, "numeric_normalisation", lambda _: (np.zeros(size, "f4"), np.ones(size, "f4"))
    )
    monkeypatch.setattr(
        training,
        "batches",
        lambda *_, **__: iter([training.to_tensors(batch, pin=False)]),
    )
    # the parts below hold only the array the training counts its samples by
    monkeypatch.setattr(samples, "complete", lambda _: True)
    directory = tmp_path / "samples"
    for split in ("train", "validation"):
        (directory / split / "part-0000").mkdir(parents=True)
        np.save(directory / split / "part-0000" / "answer.npy", batch["answer"])
    (directory / "manifest.json").write_text('{"built_at": "2026-12-01"}')
    config = training.Config(name="small", epochs=2, batch=6, evaluations_per_epoch=1)

    def start(stop_at: str | None = None) -> list[str]:
        logged = []

        def log(message):
            logged.append(message)
            if stop_at and message.startswith(stop_at):
                raise KeyboardInterrupt

        training.train(directory, tmp_path / "out", config, log)
        return logged

    with pytest.raises(KeyboardInterrupt):
        start(stop_at="step 2/2")
    return tmp_path / "out" / "small.checkpoint.pt", start


#: What a checkpoint recorded before the trainer lost its unused switches.
OLD_DEFAULTS = {
    "scaled_pointers": False,
    "loss_weighting": "uniform",
    "compile": False,
    "cache_validation": True,
}


def record_settings(checkpoint, settings):
    saved = torch.load(checkpoint, weights_only=False)
    saved["config"] |= settings
    torch.save(saved, checkpoint)


def test_a_checkpoint_from_before_the_dropped_switches_resumes(stopped_training):
    checkpoint, start = stopped_training
    record_settings(checkpoint, OLD_DEFAULTS)
    assert any("resumed from" in line and line.endswith("at step 1") for line in start())
    assert (checkpoint.parent / "small.pt").is_file()


@pytest.mark.parametrize(
    "used",
    [
        {"scaled_pointers": True},
        {"loss_weighting": "frequency"},
        {"compile": True},
        {"cache_validation": False},
        {"batch": 7},
    ],
    ids=str,
)
def test_a_checkpoint_trained_with_another_setting_is_not_resumed(stopped_training, used):
    checkpoint, start = stopped_training
    record_settings(checkpoint, OLD_DEFAULTS | used)
    with pytest.raises(RuntimeError, match="trained with another config"):
        start()


class _View:
    def __init__(self, unit_ids, classes):
        self.army = {"unit_id": np.array(unit_ids), "class": np.array(classes)}


def _steps(rows):
    return pl.DataFrame(
        rows,
        schema={
            "player_slot": pl.Int16,
            "frame": pl.Int32,
            "origin": pl.String,
            "unit_ids": pl.List(pl.Int32),
            "point_x": pl.Float64,
            "point_z": pl.Float64,
        },
        orient="row",
    )


def test_scouts_alone_and_sends_ordered_away_pass_by():
    other = samples.CLASS_INDEX["raider"]
    view = _View([11, 12, 13, 15], [samples.SCOUT_CLASS, samples.SCOUT_CLASS, other, other])
    later = samples.LaterOrders(
        _steps(
            [
                (0, 400, "clicked", [13, 14], 5000.0, 0.0),  # away from the threat, 100 frames on
                (0, 380, "widget", [15], 5000.0, 0.0),  # not by hand
                (0, 2000, "clicked", [16], 5000.0, 0.0),  # too late
                (0, 420, "clicked", [17], 300.0, 0.0),  # still at the threat
            ]
        )
    )
    threat = (0.0, 0.0)

    def passes(answer, units):
        row = {"answer": answer, "unit_ids": units, "step_frame": 300}
        return samples.passes_by(row, view, later, 0, threat)

    assert passes("send", [11, 12])  # scouts alone
    assert passes("in_place", [11])
    assert not passes("send", [11, 15])  # a scout with another unit, never ordered by hand again
    assert passes("send", [13])  # ordered away within the time
    assert not passes("pull_back", [13])  # only a send passes by
    assert not passes("send", [15]) and not passes("send", [16]) and not passes("send", [17])
    assert not passes("send", [13, 15, 16])  # the later order took less than half of them


def test_cleaned_and_uncleaned_samples_never_share_a_directory(tmp_path):
    clean, every = samples.TARGETS
    assert samples.name_of(clean) != samples.name_of(every)
    assert samples.targets_of(tmp_path) is None
    # samples written before the cleaning have no marker: they hold every gesture
    (tmp_path / "inputs.json").write_text("{}")
    assert samples.targets_of(tmp_path) == every
    with pytest.raises(SystemExit, match="holds samples of the targets 'all'"):
        samples.prepare(tmp_path, tmp_path, tmp_path, targets=clean)
    (tmp_path / samples.TARGETS_FILE).write_text(f"{clean}\n")
    assert samples.targets_of(tmp_path) == clean


def test_prepare_refuses_chunks_with_structures_off_their_place(tmp_path):
    out = tmp_path / "samples"
    texts = {"complete": "1\n", samples.REMEMBERED_IN_PLACE: "1\n"}
    samples.write_part(out / "train" / "part-0000", {}, texts)
    samples.write_part(out / "validation" / "part-0000", {}, {"complete": "1\n"})
    with pytest.raises(ValueError, match="validation/part-0000 predates.*fresh output directory"):
        samples.prepare(tmp_path / "army", tmp_path / "decisions", out)
    assert not (out / samples.TARGETS_FILE).exists()
    samples.write_part(out / "validation" / "part-0000", {}, texts)
    samples.check_remembered_places(out)


def test_the_gestures_seen_and_dropped_are_summed_over_the_chunks(tmp_path):
    for split, part, counts in (("train", 0, "10 2"), ("train", 1, "5 0"), ("test", 0, "7 3")):
        directory = tmp_path / split / f"part-{part:04d}"
        directory.mkdir(parents=True)
        (directory / "complete").write_text("1\n")
        (directory / samples.GESTURES_FILE).write_text(counts + "\n")
    # a chunk written before the counts were kept adds none
    older = tmp_path / "validation" / "part-0000"
    older.mkdir(parents=True)
    (older / "complete").write_text("1\n")
    assert samples.gesture_counts(tmp_path) == {"seen": 22, "dropped": 5}


def test_a_share_of_the_games_is_the_same_on_every_run(tmp_path):
    (tmp_path / "moments").mkdir()
    pl.DataFrame({"match_id": list(range(100, 140)) * 2}).write_parquet(
        tmp_path / "moments" / "train.parquet"
    )
    every = samples.chunks(tmp_path, "train", 25)
    assert [len(chunk) for chunk in every] == [25, 15]
    some = samples.chunks(tmp_path, "train", 25, share=0.25)
    assert some == samples.chunks(tmp_path, "train", 25, share=0.25)
    assert len(some) == 1 and len(some[0]) == 10 and set(some[0]) < set(range(100, 140))


def test_chunks_keep_only_the_kept_games(tmp_path):
    (tmp_path / "moments").mkdir()
    pl.DataFrame({"match_id": list(range(100, 140)) * 2}).write_parquet(
        tmp_path / "moments" / "train.parquet"
    )
    kept = set(range(100, 140, 2))
    found = samples.chunks(tmp_path, "train", 25, kept_games=kept)
    assert [match_id for chunk in found for match_id in chunk] == sorted(kept)
