"""A training reading looks at idle units beside every step of the same games."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from reason8.openings.dataset import split_of
from reason8.policy import network, sample_set, samples, training
from reason8.policy.looks import LOOK_GRID
from tests.policy.test_training import ANSWERS, inputs, synthetic_part

STEP_ANSWERS = [*ANSWERS[:-1], samples.RECLAIM_UNIT_ANSWER, samples.STAY_IDLE, "<unknown>"]
STAY = STEP_ANSWERS.index(samples.STAY_IDLE)
ROWS = 40


def games_of(split: str, count: int) -> list[int]:
    return [match_id for match_id in range(1, 1000) if split_of(match_id) == split][:count]


def write_folder(directory: Path, rows: str, generator: np.random.Generator) -> Path:
    for split, count in (("train", 2), ("validation", 1)):
        for index, match_id in enumerate(games_of(split, count)):
            out = directory / split / f"part-{split}-{index:06d}"
            out.mkdir(parents=True)
            arrays = synthetic_part(ROWS, match_id, generator)
            if rows == samples.LOOK_ROWS:
                arrays["orders_what"][:] = samples.NO_ANSWER
                arrays["orders_stop"][:] = -1
                arrays["what"] = np.full(ROWS, samples.NO_ANSWER, np.int16)
                arrays[samples.LOOK_LEFT] = (np.arange(ROWS) % 3 != 0).astype(np.int8)
                arrays["sample_weight"] = np.full(ROWS, 8.0, np.float32)
            else:
                arrays["orders_what"][:10, 0] = STAY  # the old checkpoints
                arrays["orders_kind"][:10, 0] = samples.MOBILE_STAY
            for name, array in arrays.items():
                np.save(out / f"{name}.npy", array)
    built = inputs()
    built.answers = STEP_ANSWERS
    built.masks = [list(range(len(STEP_ANSWERS))), list(range(1, len(STEP_ANSWERS)))]
    manifest = {
        "format": "test",
        "built_at": "now",
        "rows": rows,
        "inputs": built.to_json(),
        "settings": {"v5_numeric": [], "idle_numeric": ["metal"], "wreck_numeric": []},
    }
    if rows == samples.LOOK_ROWS:
        manifest["looks"] = {**LOOK_GRID.to_json(), "keep_one_in": 8}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


@pytest.fixture
def folders(tmp_path) -> tuple[Path, Path]:
    generator = np.random.default_rng(0)
    return (
        write_folder(tmp_path / "steps", samples.ALL_ROWS, generator),
        write_folder(tmp_path / "looks", samples.LOOK_ROWS, generator),
    )


def test_a_set_reads_the_looks_of_its_games_beside_their_steps(folders):
    steps, looks = folders
    found = sample_set.open_set([looks, steps])
    assert found.has_looks
    assert found.numbered_by == steps
    assert not sample_set.open_set(steps).has_looks
    with pytest.raises(ValueError, match="only looks"):
        sample_set.open_set(looks)


def test_a_game_twice_among_folders_of_the_same_rows_is_refused(folders, tmp_path):
    steps, _ = folders
    again = write_folder(tmp_path / "again", samples.ALL_ROWS, np.random.default_rng(1))
    with pytest.raises(ValueError, match="is in both"):
        sample_set.open_set([steps, again])


def test_beside_looks_the_old_checkpoints_are_left_out_and_only_leave_apart_reads_them(folders):
    steps, _ = folders
    manifest = json.loads((steps / "manifest.json").read_text())
    orders_what = np.full((3, 2), -1)
    orders_what[:, 0] = [STAY, 0, samples.NO_ANSWER]
    leave_apart = training.arm_settings(training.LEAVE_APART, manifest)
    kept = training.ArmRows(leave_apart, manifest, looks=True).kept(orders_what)
    np.testing.assert_array_equal(kept, [False, True, True])
    with pytest.raises(ValueError, match="leaves units apart"):
        training.ArmRows(training.arm_settings(training.ANSWERS, manifest), manifest, looks=True)


def test_beside_looks_the_leave_is_learned_from_the_looks_alone(folders):
    steps, looks = folders
    manifest = json.loads((steps / "manifest.json").read_text())
    config = training.Config(name="apart", arm=training.LEAVE_APART, use_strategy=False)
    torch.manual_seed(0)
    model = training.make_model(manifest, config).eval()
    arm = training.arm_settings(training.LEAVE_APART, manifest)
    masks = training.mask_table(manifest, torch.device("cpu"), arm)
    names = [*training.array_names(True, False, arm), "sample_weight", samples.LOOK_LEFT]
    parts = [sample_set.parts_of(steps, "train")[0], sample_set.parts_of(looks, "train")[0]]
    (batch,) = training.batches(parts, names, 1 << 20, np.random.default_rng(0), 2, shuffle=False)
    look_left = batch[samples.LOOK_LEFT]
    # the steps' part holds no look: its rows are filled as none
    assert (look_left[:ROWS] == samples.NOT_A_LOOK).all()
    assert (look_left[ROWS:] >= 0).all()

    found = training.losses(model, batch, masks)
    scores = model(batch)["leave"].float()
    where = look_left >= 0
    weights = batch["sample_weight"][where]
    labels = (look_left[where] == 1).float()
    per_sample = torch.nn.functional.binary_cross_entropy_with_logits(
        scores[where], labels, reduction="none"
    )
    expected = (per_sample * weights).sum() / weights.sum()
    torch.testing.assert_close(found["leave"][0], expected, rtol=1e-5, atol=1e-6)
    assert int(found["leave"][1]) == ROWS
    # the looks teach no other answer
    steps_only = {name: array[:ROWS] for name, array in batch.items()}
    del steps_only[samples.LOOK_LEFT]
    alone = training.losses(model, steps_only, masks)
    for head in ("what", "stop", "facing"):
        assert int(found[head][1]) == int(alone[head][1])


def test_a_training_reads_both_folders_and_validates_on_each(folders, tmp_path):
    logged = []
    config = training.Config(
        name="both", epochs=1, batch=16, warmup_steps=2, arm=training.LEAVE_APART
    )
    path = training.train(list(folders), tmp_path / "models", config, log=logged.append)
    document = torch.load(path, weights_only=False)
    assert document["samples"]["folder_paths"] == [str(folder.resolve()) for folder in folders]
    shape = network.Shape.from_json(document["shape"])
    assert shape.leave_answer == STAY
    # 2 training games of 40 steps less their 10 checkpoints, and 2 of 40 looks
    assert any("140 samples" in line for line in logged)
    # the training's losses beside the held-out ones, to read how far apart they are
    assert any("; training leave " in line and "validation leave " in line for line in logged)


@pytest.mark.parametrize("missing", [samples.LOOK_ROWS, samples.ALL_ROWS])
def test_every_game_needs_both_its_looks_and_steps(folders, missing):
    steps, looks = folders
    folder = looks if missing == samples.LOOK_ROWS else steps
    part = sample_set.parts_of(folder, "train")[0]
    game = np.load(part / "match_id.npy")[0]
    shutil.rmtree(part)
    with pytest.raises(ValueError, match=f"game {game}"):
        sample_set.open_set([looks, steps])


def test_a_game_can_have_no_kept_looks_when_the_chunk_records_it(folders):
    steps, looks = folders
    part = sample_set.parts_of(looks, "train")[0]
    game = int(np.load(part / "match_id.npy")[0])
    for path in part.glob("*.npy"):
        np.save(path, np.load(path)[:0])
    manifest = json.loads((looks / "manifest.json").read_text())
    (part / "looks.json").write_text(
        json.dumps({"looks": manifest["looks"], "games_without_looks": [game]})
    )
    assert sample_set.open_set([looks, steps]).has_looks


def test_a_relabelled_step_chunk_cannot_stand_in_for_looks(folders):
    steps, looks = folders
    part = sample_set.parts_of(looks, "train")[0]
    (part / "look_left.npy").unlink()
    with pytest.raises(ValueError, match="rows"):
        sample_set.open_set([steps, looks])


def test_only_compatible_grids_can_be_read_together(folders, tmp_path):
    steps, looks = folders
    later = tmp_path / "later"
    later.mkdir()
    (looks / "validation").rename(later / "validation")
    path = later / "manifest.json"
    manifest = json.loads((looks / "manifest.json").read_text())
    path.write_text(json.dumps(manifest))
    assert sample_set.open_set([steps, looks, later]).has_looks
    manifest["looks"]["every_frames"] += 1
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="look grid"):
        sample_set.open_set([steps, looks, later])


@pytest.mark.parametrize("bad", [None, {"every_frames": 0}, {"keep_one_in": -1}])
def test_look_folders_must_identify_their_grid_and_rate(folders, bad):
    steps, looks = folders
    path = looks / "manifest.json"
    manifest = json.loads(path.read_text())
    if bad is None:
        del manifest["looks"]
    else:
        manifest["looks"].update(bad)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="look"):
        sample_set.open_set([steps, looks])
