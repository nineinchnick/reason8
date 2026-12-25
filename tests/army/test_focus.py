"""The army general's focus: its network, its file and the fixture the library's tests play."""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from reason8.army import focus, general

FIXTURE = Path(__file__).resolve().parents[1] / "models" / "general_focus"
CHANNELS = {
    "cells": [*focus.ARMIES, "ally_extractors"],
    "static": ["enemy_starts_uncleared"],
    "global": ["minute"],
}
NAMES = [name for group in CHANNELS.values() for name in group]
SHAPE = focus.Shape(
    whole_map=("own_army", "minute", "ally_extractors"),
    curves=2,
    whole_layers=(4,),
    cell_width=4,
)
UNNORMALIZED = "unnormalized.onnx"
CUT = 0.92  # both pushes and none among the fixture's ticks


def network(seed: int = 7) -> focus.Exported:
    torch.manual_seed(seed)
    made = focus.Exported(focus.Focus(SHAPE, NAMES), focus.Placement(2))
    torch.nn.init.normal_(made.placement.classes.weight)
    with torch.no_grad():
        made.focus.norm.running_mean += 1.0
        # the last target's weight on its own cell and on staying: without them a random
        # network answers alike with any memory, and the fixture could not tell
        made.focus.whole[1].weight[:, -1] += 2.0
    return made.eval()


def game(seed: int, ticks: int = 6, *, rows: int, columns: int) -> focus.Game:
    rng = np.random.default_rng(seed)
    on_map = np.zeros((general.SIDE, general.SIDE), bool)
    on_map[:rows, :columns] = True
    inputs = np.zeros((ticks, len(NAMES), general.SIDE, general.SIDE), np.float32)
    inputs[:, :5] = rng.exponential(0.5, inputs[:, :5].shape) * (
        rng.random(inputs[:, :5].shape) < 0.1
    )
    inputs[:, 5, rows - 1, [1, columns - 2]] = 1
    inputs[:, 6] = rng.uniform(0, 3, ticks)[:, None, None]
    return focus.Game(inputs=(inputs * on_map).round(3), on_map=on_map.ravel())


def games() -> list[focus.Game]:
    return [game(1, rows=8, columns=10), game(2, rows=12, columns=6)]


def write_fixture(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(
        json.dumps({"classes": ["raider", "assault"], "channels": CHANNELS}) + "\n"
    )
    focus.add_to_bundle(folder, network(), games(), cut=CUT)
    write_unnormalized(folder)


class Unnormalized(nn.Module):
    """Even chances for every cell and no push, all moved by the first input: at any but
    zero they do not add up to one."""

    def forward(self, inputs: torch.Tensor, on_map: torch.Tensor, last_target: torch.Tensor):
        even = inputs[:, 0, 0, :1] - math.log(1 + general.CELLS)
        cells = torch.where(on_map, even, -torch.inf)
        return torch.cat([even, cells], 1), last_target[:, None] + 1


def write_unnormalized(folder: Path) -> None:
    """A second network for the library's tests, whose answers are no distribution."""
    played = game(1, ticks=1, rows=12, columns=12)
    played = focus.Game(inputs=played.inputs[:, :1], on_map=played.on_map)
    focus._write_graph(folder / UNNORMALIZED, Unnormalized().eval(), played)
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["unnormalized"] = {
        "file": UNNORMALIZED,
        "sha256": focus._sha256(folder / UNNORMALIZED),
        "inputs": list(focus.INPUTS),
        "outputs": list(focus.OUTPUTS),
        "cut": 0.5,
        "channels": 1,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


@pytest.fixture
def bundle(tmp_path) -> Path:
    return Path(shutil.copytree(FIXTURE, tmp_path / "bundle"))


def answer(made: focus.Exported, tick: np.ndarray, on_map: np.ndarray, last: int):
    with torch.no_grad():
        return made(
            torch.from_numpy(tick[None]),
            torch.from_numpy(on_map[None]),
            torch.from_numpy(focus.target_map([last])),
        )


def test_the_fixture_plays_as_written_and_tells_a_lost_memory():
    assert focus.check(FIXTURE) <= focus.TOLERANCE
    bundled = focus.Bundled(FIXTURE)
    targets, forgotten = [], []
    for played in json.loads((FIXTURE / focus.VECTORS_FILE).read_text())["games"]:
        inputs = np.array(played["inputs"], np.float32).reshape(played["shape"])
        for tick, expected in zip(inputs, played["ticks"], strict=True):
            targets.append(expected["target"])
            again = bundled.answer_channels(tick, np.array(played["on_map"], bool), focus.NO_PUSH)
            forgotten.append(abs(again.chance - expected["chance"]))
    assert focus.NO_PUSH in targets
    assert len(set(targets)) > 2
    assert max(forgotten) > 0.01


def test_chances_add_up_to_one_and_stay_on_the_map():
    played = games()[0]
    log_chances, shifts = answer(network(), played.inputs[0], played.on_map, focus.NO_PUSH)
    assert log_chances.exp().sum().item() == pytest.approx(1)
    assert torch.isneginf(log_chances[0, 1:][~torch.from_numpy(played.on_map)]).all()
    assert shifts.shape == (1, 2, general.CELLS)


def test_a_new_placement_moves_no_share():
    target = torch.from_numpy(focus.target_map([13]))
    assert not focus.Placement(9)(target).any()


def test_a_push_moves_shares_only_around_its_cell():
    placement = network().placement
    with torch.no_grad():
        shifts = placement(torch.from_numpy(focus.target_map([3 * general.SIDE + 4])))[0]
    moved = shifts.abs().sum(0).reshape(general.SIDE, general.SIDE) > 0
    assert moved[2:5, 3:6].all()
    assert moved.sum() == 9


def test_whole_map_sums_undo_the_logarithm():
    cells = torch.zeros(1, 3, general.CELLS)
    cells[0, 0, :2] = torch.log1p(torch.tensor([10.0, 30.0]))
    cells[0, 1, :3] = torch.log1p(torch.tensor(1.0))
    cells[0, 2] = 0.7
    names = ["own_army", "ally_extractors", "minute"]
    sums = focus.WholeMap(("minute", "own_army", "ally_extractors"), names)(cells)
    torch.testing.assert_close(sums, torch.tensor([[0.7, np.log(5.0), np.log(4.0)]]).float())


def test_whole_map_refuses_an_input_without_a_sum():
    with pytest.raises(ValueError, match="front"):
        focus.WholeMap(("front",), ["front"])


def test_the_bundle_keeps_the_rest_of_its_manifest(bundle):
    before = json.loads((bundle / "manifest.json").read_text())
    entry = focus.add_to_bundle(
        bundle, network(8), games(), cut=0.6, record={"source": {"name": "run"}}
    )
    after = json.loads((bundle / "manifest.json").read_text())
    assert (entry["cut"], entry["provenance"]) == (0.6, {"source": {"name": "run"}})
    assert after.pop("focus") == entry
    del before["focus"]
    assert after == before


@pytest.mark.parametrize("cut", [0, 1, -0.5])
def test_a_cut_outside_zero_and_one_is_refused(bundle, cut):
    with pytest.raises(ValueError, match="cut"):
        focus.add_to_bundle(bundle, network(), games(), cut=cut)


@pytest.mark.parametrize("name", [focus.FILE, focus.VECTORS_FILE])
def test_a_changed_file_is_refused(bundle, name):
    with (bundle / name).open("ab") as changed:
        changed.write(b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        focus.check(bundle)


def change_vectors(bundle: Path, change) -> None:
    """Change the first game's expected ticks, and have the manifest name the new file."""
    path = bundle / focus.VECTORS_FILE
    vectors = json.loads(path.read_text())
    change(vectors["games"][0]["ticks"])
    path.write_text(json.dumps(vectors))
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["focus"]["vectors"]["sha256"] = focus._sha256(path)
    (bundle / "manifest.json").write_text(json.dumps(manifest))


def test_vectors_of_another_network_are_refused(bundle):
    def nudge(ticks):
        ticks[0]["log_chances"][0] += 0.01

    change_vectors(bundle, nudge)
    with pytest.raises(ValueError, match="differs from PyTorch"):
        focus.check(bundle)


def test_a_record_replaces_no_field_the_library_reads(bundle):
    record = {"cut": 0.1, "sha256": "0" * 64, "inputs": []}
    entry = focus.add_to_bundle(bundle, network(), games(), cut=0.6, record=record)
    assert (entry["cut"], entry["file"]) == (0.6, focus.FILE)
    assert entry["sha256"] == focus._sha256(bundle / focus.FILE)
    assert entry["provenance"] == record


@pytest.mark.parametrize("nested", [False, True])
def test_a_record_that_looks_like_a_model_file_is_refused(bundle, nested):
    record = {"file": "head.pt", "sha256": "0" * 64}
    before = (bundle / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="would install it"):
        focus.add_to_bundle(
            bundle,
            network(),
            games(),
            cut=0.6,
            record={"checkpoint": record} if nested else record,
        )
    assert (bundle / "manifest.json").read_bytes() == before


def test_channels_go_by_group_whatever_the_order_of_the_manifests_keys(bundle):
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["channels"] = {key: CHANNELS[key] for key in ("global", "static", "cells")}
    path.write_text(json.dumps(manifest))
    assert focus.Bundled(bundle).channels == [general.CHANNELS.index(name) for name in NAMES]


def test_a_game_of_one_tick_is_enough_to_export(bundle):
    focus.add_to_bundle(bundle, network(), [game(1, ticks=1, rows=8, columns=10)], cut=CUT)
    assert (bundle / focus.FILE).read_bytes() == (FIXTURE / focus.FILE).read_bytes()


@pytest.mark.parametrize(
    ("inputs", "on_map", "problem"),
    [
        (np.zeros((0, 7, 12, 12)), np.ones(144, bool), "without a tick"),
        (np.zeros((7, 12, 12)), np.ones(144, bool), "inputs of shape"),
        (np.zeros((1, 7, 144, 1)), np.ones(144, bool), "inputs of shape"),
        (np.zeros((1, 7, 12, 12)), np.ones((12, 12), bool), "a map of shape"),
    ],
)
def test_a_game_of_another_shape_is_refused(inputs, on_map, problem):
    with pytest.raises(ValueError, match=problem):
        focus.Game(inputs=inputs, on_map=on_map)


def test_an_export_without_a_game_is_refused(bundle):
    with pytest.raises(ValueError, match="no game"):
        focus.add_to_bundle(bundle, network(), [], cut=CUT)


def test_shifts_at_a_cell_are_the_placements_there(bundle):
    bundled = focus.Bundled(bundle)
    for target in (0, 50, general.CELLS - 1):
        with torch.no_grad():
            expected = network().placement(torch.from_numpy(focus.target_map([target])))[0]
        np.testing.assert_allclose(bundled.shifts_at(target), expected, atol=1e-6)


@pytest.mark.parametrize("name", ["log_chances", "shifts"])
def test_a_vector_without_a_number_is_refused(bundle, name):
    def broken(ticks):
        # the first tick's difference is finite: a maximum would keep it and pass over NaN
        ticks[1][name][0] = float("nan")

    change_vectors(bundle, broken)
    with pytest.raises(ValueError, match="PyTorch"):
        focus.check(bundle)


def test_a_cell_on_the_map_without_a_chance_is_refused(bundle):
    on_map = int(games()[0].on_map.argmax())
    change_vectors(bundle, lambda ticks: ticks[0]["log_chances"].__setitem__(1 + on_map, None))
    with pytest.raises(ValueError, match="PyTorch gives a cell on the map"):
        focus.check(bundle)


@pytest.mark.parametrize("name", ["log_chances", "shifts"])
def test_an_answer_without_a_number_is_refused(monkeypatch, bundle, name):
    ask = focus.Bundled.answer_channels

    def broken(*arguments):
        answer = ask(*arguments)
        getattr(answer, name).flat[1 if name == "shifts" else 0] = np.nan
        return answer

    monkeypatch.setattr(focus.Bundled, "answer_channels", broken)
    with pytest.raises(ValueError, match="ONNX"):
        focus.check(bundle)
