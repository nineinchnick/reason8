"""What players did at the looks, as the policy file carries it for the library."""

import json
from pathlib import Path

import numpy as np
import pytest

from reason8.policy import export, looks, samples

GRID = looks.LookGrid(first_frames=(30, 60, 120), every_frames=300)
FACTORY = samples.BUILDER_KINDS.index("factory")
COMMANDER = samples.BUILDER_KINDS.index("commander")


def write_looks(
    directory: Path,
    rows: list[tuple[int, int, int, int]],
    *,
    ordered=True,
    game_seconds: list[float] | None = None,
) -> Path:
    """A folder of looks with one training part of `rows`: (kind, idle frames at the
    look, left, frames to the order), at `game_seconds` into the game (the first minute
    when not given)."""
    part = directory / "train" / "part-train-000000"
    part.mkdir(parents=True)
    kinds, idle_frames, left, ordered_after = (
        np.array(column) for column in zip(*rows, strict=True)
    )
    # the input reads the state a frame before the look, as log1p of the seconds
    seconds = (idle_frames - 1) / looks.GAME_SPEED
    times = np.asarray(game_seconds if game_seconds is not None else [30.0] * len(rows))
    numeric = np.stack([np.zeros(len(rows)), np.log1p(seconds), np.log1p(times)], axis=1)
    numeric = numeric.astype(np.float16)
    np.save(part / "numeric.npy", numeric)
    np.save(part / "builder_kind.npy", kinds.astype(np.int8))
    np.save(part / f"{samples.LOOK_LEFT}.npy", left.astype(np.int8))
    if ordered:
        np.save(part / f"{samples.LOOK_ORDERED_AFTER}.npy", ordered_after.astype(np.int16))
    manifest = {
        "rows": samples.LOOK_ROWS,
        "looks": {**GRID.to_json(), "keep_one_in": 8},
        "inputs": {"numeric": ["metal", "builder_idle_seconds", "time_s"]},
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def test_players_looks_hold_the_left_share_and_order_times_by_kind_and_look(tmp_path):
    rows = [
        (FACTORY, 30, 1, -1),
        (FACTORY, 30, 0, 4),
        (FACTORY, 30, 0, 20),
        (FACTORY, 60, 0, 50),
        # every look from the last of the first looks on shares the last entry
        (FACTORY, 120, 0, 100),
        (FACTORY, 420, 1, -1),
        (FACTORY, 3120, 0, 200),
        (COMMANDER, 60, 1, -1),
    ]
    players = export.players_looks([write_looks(tmp_path / "looks", rows)])
    assert players["first_frames"] == [30, 60, 120]
    assert players["every_frames"] == 300
    assert set(players["kinds"]) == set(export.LOOK_KINDS)
    first, second, later = players["kinds"]["factory"]
    assert (first["looks"], first["left"]) == (3, pytest.approx(1 / 3, abs=1e-4))
    assert len(first["ordered_after"]) == export.ORDER_TIME_QUANTILES
    assert (first["ordered_after"][0], first["ordered_after"][-1]) == (4, 20)
    assert (second["looks"], second["left"], second["ordered_after"][0]) == (1, 0, 50)
    assert (later["looks"], later["left"]) == (3, pytest.approx(1 / 3, abs=1e-4))
    assert (later["ordered_after"][0], later["ordered_after"][-1]) == (100, 200)
    commander = players["kinds"]["commander"]
    assert commander[1] == {"looks": 1, "left": 1.0, "ordered_after": []}
    assert commander[0] == {"looks": 0, "left": None, "ordered_after": []}


def test_the_share_left_at_first_looks_is_carried_by_game_minute(tmp_path):
    rows = [
        (FACTORY, 30, 1, -1),
        (FACTORY, 30, 0, 4),
        (FACTORY, 30, 1, -1),
        (FACTORY, 30, 0, 8),
        (FACTORY, 60, 1, -1),  # not a first look
        (COMMANDER, 30, 0, 5),
    ]
    game_seconds = [10.0, 50.0, 150.0, 4000.0, 20.0, 20.0]
    players = export.players_looks(
        [write_looks(tmp_path / "looks", rows, game_seconds=game_seconds)]
    )
    factory = players["first_looks_by_minute"]["factory"]
    assert len(factory) == export.LOOK_MINUTES
    assert factory[0] == {"looks": 2, "left": 0.5}
    assert factory[1] == {"looks": 0, "left": None}
    assert factory[2] == {"looks": 1, "left": 1.0}
    # the last minute also holds every later one
    assert factory[-1] == {"looks": 1, "left": 0.0}
    assert players["first_looks_by_minute"]["commander"][0] == {"looks": 1, "left": 0.0}


def test_looks_written_before_the_order_times_are_refused(tmp_path):
    folder = write_looks(tmp_path / "looks", [(FACTORY, 30, 1, -1)], ordered=False)
    with pytest.raises(ValueError, match="--looks"):
        export.players_looks([folder])


def test_the_look_folders_are_found_beside_the_folder_the_inputs_are_numbered_by(tmp_path):
    looks_folder = write_looks(tmp_path / "looks", [(FACTORY, 30, 1, -1)])
    steps = tmp_path / "steps"
    steps.mkdir()
    (steps / "manifest.json").write_text(json.dumps({"rows": samples.ALL_ROWS}))
    named = {"samples": {"path": str(steps), "folders": ["steps", "looks"]}}
    assert export.look_folders(named) == [looks_folder]
    placed = {"samples": {"folder_paths": [str(steps), str(looks_folder)]}}
    assert export.look_folders(placed) == [looks_folder]
    assert export.look_folders({"samples": {"folder_paths": [str(steps)]}}) == []
    given = tmp_path / "other"
    assert export.look_folders(placed, [given]) == [given]
    with pytest.raises(FileNotFoundError, match="--looks"):
        export.look_folders({"samples": {"folder_paths": [str(tmp_path / "gone")]}})


def test_a_file_with_looks_is_of_format_3_and_names_no_stay_schedule(tmp_path):
    model, inputs = export.synthetic_model(attention=True)
    players = export.players_looks([write_looks(tmp_path / "looks", [(FACTORY, 30, 0, 7)])])
    path = tmp_path / "policy.r8onnx"
    export.write_file(path, model, inputs, {"name": "test"}, players=players)
    header = export.read_header(path)
    assert header["format"] == export.FORMAT
    assert header["settings"]["looks"] == json.loads(json.dumps(players))
    assert "stay_idle" not in header["settings"]
