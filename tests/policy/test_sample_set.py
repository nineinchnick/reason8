"""Tests for reading several sample folders as one set."""

import argparse
import dataclasses
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
import torch

from reason8.context import policy as policy_table
from reason8.openings.dataset import split_of
from reason8.policy import command, export, sample_set, samples, scoring, training
from tests.policy.test_training import inputs, synthetic_part


def games_of(split: str, count: int, *, after: int = 1000) -> list[int]:
    found = (match_id for match_id in range(after, after + 1000) if split_of(match_id) == split)
    return [next(found) for _ in range(count)]


def write_folder(folder, games: dict[str, list[int]], *, seed: int = 0, **manifest_changes):
    generator = np.random.default_rng(seed)
    for split, match_ids in games.items():
        for match_id in match_ids:
            out = folder / split / f"part-{split}-{match_id:06d}"
            out.mkdir(parents=True)
            for name, array in synthetic_part(40, match_id, generator).items():
                np.save(out / f"{name}.npy", array)
    manifest = {
        # an older format, which the synthetic arrays have
        "format": "reason8.policy-samples/4",
        "built_at": "now",
        "inputs_and_answers": "inputs_and_answers_v2",
        "inputs": inputs().to_json(),
        "state": "state-v8",
        "settings": {"late_share": 1.0, "max_units": 128},
        **manifest_changes,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


@pytest.fixture
def earlier(tmp_path):
    games = {"train": games_of("train", 3), "validation": games_of("validation", 2)}
    return write_folder(tmp_path / "earlier", games)


@pytest.fixture
def later(tmp_path):
    games = {
        "train": games_of("train", 2, after=5000),
        "validation": games_of("validation", 1, after=5000),
    }
    return write_folder(tmp_path / "later", games, seed=1)


def test_a_folder_trains_as_a_set_of_that_one_folder(earlier, tmp_path):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2, seed=3)
    alone = training.train(earlier, tmp_path / "alone", config, log=lambda _: None)
    in_a_set = training.train([earlier], tmp_path / "set", config, log=lambda _: None)
    weights = torch.load(alone, weights_only=False)["state"]
    for name, tensor in torch.load(in_a_set, weights_only=False)["state"].items():
        torch.testing.assert_close(tensor, weights[name], rtol=0, atol=0)


def test_one_folder_reads_its_chunks_in_the_order_of_their_names(earlier):
    names = [part.name for part in sample_set.open_set(earlier).parts("train")]
    assert names == [f"part-train-{match_id:06d}" for match_id in games_of("train", 3)]


def test_several_folders_are_read_in_the_order_given(earlier, later):
    chunks = sample_set.open_set([earlier, later]).parts("train")
    expected = sample_set.parts_of(earlier, "train") + sample_set.parts_of(later, "train")
    assert chunks == expected


def test_a_folder_without_a_split_adds_nothing_to_it(earlier, tmp_path):
    only_training = write_folder(tmp_path / "few", {"train": games_of("train", 1, after=7000)})
    assert sample_set.open_set([earlier, only_training]).parts("validation") == (
        sample_set.parts_of(earlier, "validation")
    )


def test_training_and_scoring_read_every_folder(earlier, later, tmp_path):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2)
    path = training.train([earlier, later], tmp_path / "models", config, log=lambda _: None)
    document = torch.load(path, weights_only=False)
    assert len(document["samples"]["train_parts"]) == 5
    text = scoring.score([earlier, later], [path], "validation", rounds=20)
    assert "Samples `earlier, later`" in text
    assert "3 games" in text


def test_a_game_in_two_folders_is_refused(earlier, tmp_path):
    repeated = write_folder(tmp_path / "repeated", {"train": games_of("train", 1)})
    with pytest.raises(ValueError, match=r"game \d+ is in both .*earlier and .*repeated"):
        sample_set.open_set([earlier, repeated])


@pytest.mark.parametrize("held_out", ["validation", "test"])
def test_a_later_folder_cannot_train_on_a_held_out_game(earlier, tmp_path, held_out):
    leaked = write_folder(tmp_path / "leaked", {"train": games_of(held_out, 1, after=6000)})
    with pytest.raises(ValueError, match=f"belongs to the {held_out} split, not train"):
        sample_set.open_set([earlier, leaked])


def test_a_later_folder_cannot_hold_out_a_training_game(earlier, tmp_path):
    moved = write_folder(tmp_path / "moved", {"test": games_of("train", 1, after=6000)})
    with pytest.raises(ValueError, match="belongs to the train split, not test"):
        sample_set.open_set([earlier, moved])


@pytest.mark.parametrize(
    ("key", "value", "shown"),
    [
        ("format", "reason8.policy-samples/5", "('reason8.policy-samples/5' against '"),
        ("inputs_and_answers", "inputs_and_answers_v3", "('inputs_and_answers_v3' against"),
        ("state", "state-v9", "('state-v9' against 'state-v8')"),
        ("settings", {"late_share": 0.5, "max_units": 128}, "(changed: late_share)"),
    ],
)
def test_folders_of_other_samples_are_refused(earlier, tmp_path, key, value, shown):
    other = write_folder(
        tmp_path / "other", {"train": games_of("train", 1, after=8000)}, **{key: value}
    )
    with pytest.raises(ValueError, match=f"other: its {key} differs from .*earlier's") as raised:
        sample_set.open_set([earlier, other])
    assert shown in str(raised.value)


def test_a_folder_of_other_answers_is_refused(earlier, tmp_path):
    other_answers = {**inputs().to_json(), "answers": ["armck", "assist"]}
    other = write_folder(
        tmp_path / "other", {"train": games_of("train", 1, after=8000)}, inputs=other_answers
    )
    with pytest.raises(ValueError, match=r"other: cannot be read numbered as .*earlier: its answ"):
        sample_set.open_set([earlier, other])


def extended(base: samples.Inputs) -> samples.Inputs:
    """`base` as a later build numbers it: a new unit type, map and mask appended."""
    return dataclasses.replace(
        base,
        unit_types=[*base.unit_types, "corak"],
        maps=[*base.maps, "Other Map"],
        masks=[*base.masks, [0, len(base.answers) - 1]],
        mask_index={**base.mask_index, "game 2|corck": len(base.masks)},
    )


def decoded(numbering: Mapping, part) -> dict[str, list]:
    """What the samples of `part` name, read with `numbering`."""
    return {
        "unit_types": [
            [numbering["unit_types"][index] for index in row]
            for row in np.load(part / "units_type.npy")[:, :20]
        ],
        "masks": [numbering["masks"][index] for index in np.load(part / "mask.npy")],
        "maps": [numbering["maps"][index] for index in np.load(part / "map.npy")],
    }


@pytest.fixture
def numbered_later(tmp_path):
    """A later folder whose samples name what only its numbering has: the appended unit
    type, mask and map."""
    games = {
        "train": games_of("train", 1, after=5000),
        "validation": games_of("validation", 1, after=5000),
    }
    numbering = extended(inputs())
    folder = write_folder(tmp_path / "numbered", games, inputs=numbering.to_json())
    for part in [*sample_set.parts_of(folder, "train"), *sample_set.parts_of(folder, "validation")]:
        units_type = np.load(part / "units_type.npy")
        units_type[:, 0] = numbering.unit_types.index("corak")
        np.save(part / "units_type.npy", units_type)
        mask = np.load(part / "mask.npy")
        np.save(part / "mask.npy", np.full_like(mask, len(numbering.masks) - 1))
        maps = np.load(part / "map.npy")
        np.save(part / "map.npy", np.full_like(maps, numbering.maps.index("Other Map")))
    return folder


@pytest.mark.parametrize("later_first", [False, True])
def test_earlier_samples_name_the_same_after_a_later_folder_is_added(
    earlier, numbered_later, later_first
):
    folders = [numbered_later, earlier] if later_first else [earlier, numbered_later]
    alone = sample_set.open_set(earlier)
    together = sample_set.open_set(folders)
    assert together.numbered_by == numbered_later
    part = sample_set.parts_of(earlier, "train")[0]
    before = decoded(alone.manifest["inputs"], part)
    assert decoded(together.manifest["inputs"], part) == before
    assert {"armck", "armmex"} <= {name for row in before["unit_types"] for name in row}


def test_a_later_folder_numbered_otherwise_is_refused(earlier, tmp_path):
    base = inputs()
    moved = dataclasses.replace(base, unit_types=["corak", *base.unit_types])
    other = write_folder(
        tmp_path / "other", {"train": games_of("train", 1, after=8000)}, inputs=moved.to_json()
    )
    with pytest.raises(ValueError, match=r"unit_types are numbered otherwise \(entry 0: 'armck'"):
        sample_set.open_set([earlier, other])


def test_a_model_of_the_earlier_folder_alone_does_not_start_a_training_of_both(
    earlier, numbered_later, tmp_path
):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2)
    first = training.train(earlier, tmp_path / "first", config, log=lambda _: None)
    again = dataclasses.replace(config, init_from=str(first))
    with pytest.raises(ValueError, match="trained on samples numbered otherwise"):
        training.train([earlier, numbered_later], tmp_path / "both", again, log=lambda _: None)


def test_a_later_build_appends_what_is_new_and_keeps_every_earlier_index():
    earlier = inputs()
    found = dataclasses.replace(
        earlier,
        unit_types=[*earlier.unit_types, "corak"],
        maps=["Other Map", "Map"],
        extractors=["cormex", "armmex"],
        masks=[[0, 1, 2, 3, 4, 5], [0, 5], [1, 2, 3, 4, 5]],
        mask_index={"game 1|armck": 2, "game 2|corck": 1},
    )
    earlier = dataclasses.replace(earlier, mask_index={"game 1|armck": 1})
    numbered = samples.extend_numbering(earlier, found, "earlier")
    assert numbered.unit_types == ["armck", "armmex", "<radar>", "corak"]
    assert numbered.maps == ["Map", "Other Map"]
    assert numbered.extractors == ["armmex", "cormex"]
    assert numbered.masks == [*earlier.masks, [0, 5]]
    assert numbered.mask_index == {"game 1|armck": 1, "game 2|corck": 2}
    assert samples.numbering_difference(earlier, numbered) is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"answers": ["armck", "assist"]}, "its answers differ (entry 1: 'armmex' against"),
        ({"roles": ["mex"]}, "its roles differ (entry 1: 'solar' against None)"),
        (
            {"unit_types": ["armmex", "armck", "<radar>"]},
            "numbers unit types otherwise (entry 0: 'armck' against 'armmex')",
        ),
        (
            {"masks": [[0, 1, 2, 3, 4, 5], [0, 5]], "mask_index": {"game 1|armck": 1}},
            "builder game 1|armck has mask 1 there, [0, 5] here",
        ),
    ],
)
def test_a_later_build_refuses_a_numbering_it_cannot_extend(change, message):
    earlier = dataclasses.replace(inputs(), mask_index={"game 1|armck": 1})
    found = dataclasses.replace(earlier, **change)
    expected = f"cannot number these samples as earlier: .*{re.escape(message)}"
    with pytest.raises(ValueError, match=expected):
        samples.extend_numbering(earlier, found, "earlier")


def test_the_policy_table_numbers_earlier_names_first():
    assert policy_table.appended(["b", "a"], ["a", "c", "b", "d"]) == ["b", "a", "c", "d"]
    assert policy_table.appended([], ["a", "c"]) == ["a", "c"]


def test_samples_that_name_appended_entries_train_and_score_with_the_earlier_ones(
    earlier, numbered_later, tmp_path
):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2)
    out = tmp_path / "models"
    path = training.train([earlier, numbered_later], out, config, log=lambda _: None)
    document = torch.load(path, weights_only=False)
    assert document["samples"]["directory"] == "numbered"
    assert document["samples"]["path"] == str(numbered_later.resolve())
    ledger = json.loads((out / "runs.jsonl").read_text().splitlines()[-1])
    assert ledger["samples"]["folders"] == [str(earlier.resolve()), str(numbered_later.resolve())]
    text = scoring.score([earlier, numbered_later], [path], "validation", rounds=20)
    assert "3 games" in text


def test_a_model_of_fewer_unit_types_is_not_scored_on_more(earlier, numbered_later, tmp_path):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2)
    path = training.train(earlier, tmp_path / "models", config, log=lambda _: None)
    with pytest.raises(ValueError, match="trained on samples numbered otherwise than these"):
        scoring.score([earlier, numbered_later], [path], "validation", rounds=20)


def test_a_model_is_not_read_with_other_unit_types_of_the_same_count(earlier, tmp_path):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2)
    path = training.train(earlier, tmp_path / "models", config, log=lambda _: None)
    document = torch.load(path, weights_only=False)
    renamed = dataclasses.replace(inputs(), unit_types=["corck", "cormex", "<radar>"]).to_json()
    with pytest.raises(ValueError, match="numbered otherwise"):
        sample_set.check_model_numbering(path, document, renamed)
    # the same model, as a checkpoint from before trainings recorded their numbering
    del document["samples"]["numbering"]
    sample_set.check_model_numbering(path, document, renamed)
    longer = extended(inputs()).to_json()
    with pytest.raises(ValueError, match="reads 3 unit types where the samples number 4"):
        sample_set.check_model_numbering(path, document, longer)


def test_a_model_without_entities_is_scored_on_more_unit_types(earlier, numbered_later, tmp_path):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2, use_entities=False)
    path = training.train(earlier, tmp_path / "models", config, log=lambda _: None)
    text = scoring.score([earlier, numbered_later], [path], "validation", rounds=20)
    assert "3 games" in text


def test_a_folder_given_twice_is_refused(earlier, later, tmp_path):
    with pytest.raises(ValueError, match="given more than once: .*later"):
        sample_set.open_set([earlier, later, later])


def test_the_order_of_the_categorical_inputs_is_part_of_the_numbering():
    earlier = inputs()
    swapped = dataclasses.replace(
        earlier, categorical=dict(reversed(list(earlier.categorical.items())))
    )
    assert swapped.categorical == earlier.categorical  # what a dict comparison misses
    assert "its categorical differ (entry 0" in samples.numbering_difference(earlier, swapped)
    with pytest.raises(ValueError, match=r"its categorical differ \(entry 0"):
        samples.extend_numbering(earlier, swapped, "earlier")


def test_score_takes_its_models_after_a_sample_folder():
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    args = parser.parse_args(["score", "--samples", "a", "--samples", "b", "model.pt"])
    assert (args.samples, args.models) == ([Path("a"), Path("b")], [Path("model.pt")])


def test_a_training_does_not_resume_on_other_samples(earlier, later, tmp_path):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2)
    out = tmp_path / "models"
    manifest = json.loads((earlier / "manifest.json").read_text())
    model = training.make_model(manifest, config)
    optimiser = torch.optim.AdamW(model.parameters())
    out.mkdir()
    torch.save(
        {
            "config": config.to_json(),
            "model": model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "scheduler": torch.optim.lr_scheduler.LambdaLR(optimiser, lambda _: 1.0).state_dict(),
            "step": 3,
            "history": [],
            "best": None,
            "best_state": None,
            "minutes": 1.0,
            "samples": sample_set.open_set(earlier).identity(),
        },
        out / "tiny.checkpoint.pt",
    )
    with pytest.raises(RuntimeError, match="was trained on other samples"):
        training.train([earlier, later], out, config, log=lambda _: None)
    # a checkpoint from before trainings recorded their samples read one folder
    saved = torch.load(out / "tiny.checkpoint.pt", weights_only=False)
    del saved["samples"]
    torch.save(saved, out / "tiny.checkpoint.pt")
    with pytest.raises(RuntimeError, match="was trained on other samples"):
        training.train([earlier, later], out, config, log=lambda _: None)


def test_export_finds_the_folder_a_training_numbered_its_inputs_by(numbered_later):
    document = {"samples": {"directory": "policy_samples_v6", "path": str(numbered_later)}}
    assert export.resolve_samples_dir(document) == numbered_later


def test_a_later_build_refuses_more_maps_than_a_sample_can_number():
    earlier = dataclasses.replace(inputs(), maps=[f"Map {index}" for index in range(128)])
    found = dataclasses.replace(earlier, maps=["Map 0", "One More Map"])
    with pytest.raises(ValueError, match="129 maps, and a sample holds the index of at most 128"):
        samples.extend_numbering(earlier, found, "earlier")


def test_a_training_does_not_start_from_a_model_of_samples_numbered_otherwise(earlier, tmp_path):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2)
    first = training.train(earlier, tmp_path / "first", config, log=lambda _: None)
    renamed = dataclasses.replace(inputs(), unit_types=["corck", "cormex", "<radar>"])
    games = {"train": games_of("train", 3), "validation": games_of("validation", 2)}
    other = write_folder(tmp_path / "other", games, inputs=renamed.to_json())
    again = dataclasses.replace(config, init_from=str(first))
    with pytest.raises(ValueError, match="trained on samples numbered otherwise"):
        training.train(other, tmp_path / "again", again, log=lambda _: None)


def test_a_model_without_the_strategy_reads_samples_of_other_roles(earlier, tmp_path):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2, use_strategy=False)
    path = training.train(earlier, tmp_path / "models", config, log=lambda _: None)
    document = torch.load(path, weights_only=False)
    reordered = dataclasses.replace(inputs(), roles=["solar", "mex", "other"]).to_json()
    sample_set.check_model_numbering(path, document, reordered)
    with_strategy = training.train(
        earlier,
        tmp_path / "strategy",
        dataclasses.replace(config, use_strategy=True),
        log=lambda _: None,
    )
    with pytest.raises(ValueError, match="numbered otherwise"):
        sample_set.check_model_numbering(
            with_strategy, torch.load(with_strategy, weights_only=False), reordered
        )


def test_a_model_is_not_exported_with_other_extractors(earlier, tmp_path):
    config = training.Config(name="tiny", epochs=1, batch=16, warmup_steps=2)
    path = training.train(earlier, tmp_path / "models", config, log=lambda _: None)
    fewer = dataclasses.replace(inputs(), extractors=[]).to_json()
    with pytest.raises(ValueError, match="numbered otherwise"):
        sample_set.check_model_numbering(path, torch.load(path, weights_only=False), fewer)
