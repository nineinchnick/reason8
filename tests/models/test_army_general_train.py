import math
from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from reason8.army import general
from tools import army_general_train as train

HEADING = general.CHANNELS.index("own_heading")


class Inputs:
    """A split whose every moment's inputs are ones."""

    def inputs(self, moments, hidden, home):
        return torch.ones(len(moments), len(general.CHANNELS), general.SIDE, general.SIDE)

    def on_map(self, moments):
        return torch.ones(len(moments), general.CELLS, dtype=torch.bool)


class Seen:
    """A network that keeps the inputs it was given."""

    births = False
    pings = False

    def forward_all(self, inputs, on_map):
        self.inputs = inputs
        return inputs, None, None


def test_examples_without_heading_lose_only_that_channel(monkeypatch):
    monkeypatch.setattr(train, "_placement_loss", lambda data, moments, predicted, emd: 0.0)
    model = Seen()
    unheaded = torch.tensor([True, False, True])

    train._loss(model, Inputs(), torch.arange(3), hidden=None, unheaded=unheaded)

    torch.testing.assert_close(
        model.inputs[:, HEADING].sum((1, 2)), torch.tensor([0.0, 144.0, 0.0])
    )
    others = torch.cat([model.inputs[:, :HEADING], model.inputs[:, HEADING + 1 :]], dim=1)
    torch.testing.assert_close(others, torch.ones_like(others))


def fitting(**changed) -> Namespace:
    arguments = {
        "command": "fit",
        "packed": Path("packed"),
        "run": Path("run"),
        "width": 128,
        "blocks": 10,
        "checkpoint": Path("job/state.pt"),
    }
    return Namespace(**(arguments | changed))


def test_a_resumed_training_may_keep_its_checkpoint_elsewhere():
    moved = fitting(checkpoint=Path("other-job/state.pt"))
    assert train.training_arguments(moved) == train.training_arguments(fitting())


def test_a_training_with_other_arguments_is_told_apart():
    wider = fitting(width=256)
    assert train.training_arguments(wider) != train.training_arguments(fitting())
    assert train.training_arguments(fitting())["packed"] == "packed"


def test_general_ping_head_outputs_shape_and_preserves_placement():
    model = general.General(width=16, blocks=1, births=True, pings=True)
    inputs = torch.randn(3, len(general.CHANNELS), general.SIDE, general.SIDE)
    on_map = torch.ones(3, general.CELLS, dtype=torch.bool)
    placed, births, pings = model.forward_all(inputs, on_map)
    assert placed.shape == (3, len(general.CLASSES), len(general.HORIZONS) - 1, general.CELLS)
    assert births.shape == (3, len(general.CLASSES), general.CELLS + 1)
    assert pings.shape == (3, len(general.PING_KINDS), general.CELLS)
    placed_only, births_only = model.forward_births(inputs, on_map)
    torch.testing.assert_close(placed_only, placed)
    torch.testing.assert_close(births_only, births)


def bottleneck_general(**changed) -> general.General:
    settings = {"bottleneck": 6, "attention_layers": 2, "dropout": 0.1}
    return general.General(width=16, blocks=4, births=True, pings=True, **(settings | changed))


def test_bottleneck_general_answers_in_the_shapes_of_the_dense_one():
    inputs = torch.randn(3, len(general.CHANNELS), general.SIDE, general.SIDE)
    on_map = torch.ones(3, general.CELLS, dtype=torch.bool)
    on_map[:, 96:] = False
    dense = general.General(width=16, blocks=1, births=True, pings=True)
    expected = dense.forward_all(inputs, on_map)
    answers = bottleneck_general().forward_all(inputs, on_map)
    for answer, like in zip(answers, expected, strict=True):
        assert answer.shape == like.shape
        assert torch.equal(torch.isneginf(answer), torch.isneginf(like))


def test_attention_layers_are_spread_over_the_blocks_and_end_them():
    def kinds(blocks, layers):
        model = general.General(width=8, blocks=blocks, bottleneck=4, attention_layers=layers)
        return "".join("A" if isinstance(x, general.MapAttention) else "." for x in model.blocks)

    # the last dot is the norm before the heads
    assert kinds(8, 2) == "....A....A."
    assert kinds(4, 0) == "....."


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"width": 0}, "must be positive"),
        ({"blocks": 0}, "must be positive"),
        ({"bottleneck": -1}, "not between 0 and the width"),
        ({"bottleneck": 17}, "not between 0 and the width"),
        ({"attention_layers": -1}, "do not fit 4 blocks"),
        ({"attention_layers": 5}, "do not fit 4 blocks"),
        ({"attention_heads": 0}, "heads must be positive"),
        ({"attention_heads": -4}, "heads must be positive"),
        ({"attention_heads": 3}, "does not split into 3 heads"),
        ({"dropout": -0.1}, "at least 0 and below 1"),
        ({"dropout": 1.0}, "at least 0 and below 1"),
        ({"dropout": math.nan}, "at least 0 and below 1"),
        ({"bottleneck": 0, "attention_layers": 0}, "need bottleneck blocks"),
        ({"bottleneck": 0, "dropout": 0.0}, "need bottleneck blocks"),
    ],
)
def test_layers_that_cannot_be_built_are_refused_before_the_examples_load(
    tmp_path, changed, message
):
    settings = {"width": 16, "blocks": 4, "bottleneck": 6, "attention_layers": 2}
    settings |= {"attention_heads": 4, "dropout": 0.1} | changed
    with pytest.raises(ValueError, match=message):
        general.General(**settings)
    # there are no examples: a check after loading them would name the pack instead
    options = [f"--{name.replace('_', '-')}={value}" for name, value in settings.items()]
    with pytest.raises(ValueError, match=message):
        train.main(["fit", str(tmp_path), str(tmp_path / "run"), *options])


def test_attention_bias_reads_the_offset_from_the_asking_cell():
    layer = general.MapAttention(width=4, heads=1, dropout=0.0).eval()
    for parameter in layer.parameters():
        torch.nn.init.zeros_(parameter)
    torch.nn.init.eye_(layer.query_key_value.weight[8:])  # values are the normed cells
    torch.nn.init.eye_(layer.attended.weight)
    # every cell attends only to the cell two rows down and one column to its left
    offsets = 2 * general.SIDE - 1
    down_two_left_one = (general.SIDE - 1 - 2) * offsets + general.SIDE - 1 + 1
    layer.offset_bias.data[0, down_two_left_one] = 50.0
    torch.nn.init.ones_(layer.attention_norm.weight)
    cells = torch.randn(1, 4, general.SIDE, general.SIDE)

    added = layer(cells) - cells

    normed = layer.attention_norm(cells.permute(0, 2, 3, 1))[0]
    torch.testing.assert_close(added[0, :, 3, 5], normed[5, 4])
    torch.testing.assert_close(added[0, :, 0, 11], normed[2, 10])


def test_a_cells_norm_does_not_depend_on_other_cells_or_examples():
    norm = general.CellNorm(8)
    cells = torch.randn(2, 8, general.SIDE, general.SIDE)
    others = torch.randn_like(cells) * 100
    others[0, :, 3, 4] = cells[0, :, 3, 4]
    torch.testing.assert_close(norm(others)[0, :, 3, 4], norm(cells)[0, :, 3, 4])


def test_dropout_only_changes_answers_in_training():
    inputs = torch.randn(1, len(general.CHANNELS), general.SIDE, general.SIDE)
    on_map = torch.ones(1, general.CELLS, dtype=torch.bool)
    model = bottleneck_general(dropout=0.5)
    model.train()
    assert not torch.equal(model(inputs, on_map), model(inputs, on_map))
    model.eval()
    torch.testing.assert_close(model(inputs, on_map), model(inputs, on_map))


def test_ping_loss_ignores_hidden_and_home_moments(monkeypatch):
    monkeypatch.setattr(train, "_placement_loss", lambda data, moments, predicted, emd: 0.0)

    class PingInputs(Inputs):
        def ping_targets(self, moments):
            self.seen_moments = moments.tolist()
            return torch.zeros(len(moments), len(general.PING_KINDS), general.CELLS)

    class PingModel:
        def forward_all(self, inputs, on_map):
            logits = torch.zeros(len(inputs), len(general.PING_KINDS), general.CELLS)
            return inputs, None, logits

    data = PingInputs()
    hidden = torch.tensor([True, False, False, False])
    home = torch.tensor([False, True, False, False])
    loss = train._loss(PingModel(), data, torch.arange(4), hidden=hidden, home=home, pings=1.0)
    assert data.seen_moments == [2, 3]
    torch.testing.assert_close(loss, torch.tensor(3.0 * math.log(2.0)))


def test_pack_and_on_device_round_trip_ping_targets_with_flips(tmp_path):
    game_dir = tmp_path / "7"
    game_dir.mkdir()
    # Team 0 starts at (3500, 3500) on a 4096x4096 (4x4) map -> flip_x=True, flip_z=True.
    pl.DataFrame(
        [(0, 900, True, [], 1000.0, 2, True, 7, "All That Glitters v2.2.3", 4, 4, 3600)],
        schema={
            "team": pl.Int16,
            "frame": pl.Int32,
            "tick": pl.Boolean,
            "kinds": pl.List(pl.String),
            "metal": pl.Float32,
            "units": pl.Int32,
            "won": pl.Boolean,
            "match_id": pl.Int64,
            "map": pl.String,
            "columns": pl.Int16,
            "rows": pl.Int16,
            "game_end_frame": pl.Int32,
        },
        orient="row",
    ).write_parquet(game_dir / "moments.parquet")
    pl.DataFrame(
        [(0, 0, 3500.0, 3500.0), (1, 1, 500.0, 500.0)],
        schema={"team": pl.Int16, "ally_team": pl.Int16, "x": pl.Float32, "z": pl.Float32},
        orient="row",
    ).write_parquet(game_dir / "starts.parquet")
    pl.DataFrame(
        [(0, 0, 500.0, 500.0), (1, 1, 3500.0, 3500.0)],
        schema={"ally_team": pl.Int16, "spot": pl.Int16, "x": pl.Float32, "z": pl.Float32},
        orient="row",
    ).write_parquet(game_dir / "enemy_starts.parquet")
    pl.DataFrame(
        [(0, 900, 1, 0, "own_army", 1000.0)],
        schema={
            "team": pl.Int16,
            "frame": pl.Int32,
            "cx": pl.Int32,
            "cz": pl.Int32,
            "name": pl.String,
            "value": pl.Float32,
        },
        orient="row",
    ).write_parquet(game_dir / "cells.parquet")
    pl.DataFrame(
        [
            (0, 900, 0, "assault", False, 1, 0, 1000.0),
            (0, 900, 900, "assault", False, 1, 0, 1000.0),
            (0, 900, 1800, "assault", False, 1, 0, 1000.0),
            (0, 900, 3600, "assault", False, 1, 0, 1000.0),
        ],
        schema={
            "team": pl.Int16,
            "frame": pl.Int32,
            "horizon": pl.Int32,
            "class": pl.String,
            "is_scout": pl.Boolean,
            "cx": pl.Int32,
            "cz": pl.Int32,
            "metal": pl.Float32,
        },
        orient="row",
    ).write_parquet(game_dir / "targets.parquet")
    # Raw cell (1, 0) flipped on 4x4 -> cx=4-1-1=2, cz=4-1-0=3 -> canonical cell 3*12+2 = 38.
    pl.DataFrame(
        [("need_help", 0, 900, 1, 0), ("enemy_coming", 0, 900, 0, 3)],
        schema={
            "name": pl.String,
            "ally_team": pl.Int16,
            "frame": pl.Int32,
            "cx": pl.Int32,
            "cz": pl.Int32,
        },
        orient="row",
    ).write_parquet(game_dir / "ping_targets.parquet")

    spots = pl.DataFrame(
        schema={"map": pl.String, "x": pl.Float32, "z": pl.Float32},
    )
    monkeypatch_ground = np.zeros((4, 4, len(general.TERRAIN)), dtype=np.float32)
    old_terrain = general.terrain.cell_terrain
    general.terrain.cell_terrain = lambda *a, **k: monkeypatch_ground
    try:
        out_dir = tmp_path / "packed"
        general.pack_to(out_dir, tmp_path, [7], spots)
    finally:
        general.terrain.cell_terrain = old_terrain

    loaded = general.Packed.load(out_dir)
    dev = general.OnDevice(loaded, torch.device("cpu"))
    dev_cpu_sparse = general.OnDevice(
        loaded, torch.device("cpu"), sparse_device=torch.device("cpu")
    )
    torch.testing.assert_close(
        dev.inputs(torch.tensor([0])), dev_cpu_sparse.inputs(torch.tensor([0]))
    )
    pings = dev.ping_targets(torch.tensor([0]))
    assert pings.shape == (1, len(general.PING_KINDS), general.CELLS)
    assert pings[0, general.PING_KINDS.index("need_help"), 3 * general.SIDE + 2] == 1.0
    assert pings[0, general.PING_KINDS.index("enemy_coming"), 0 * general.SIDE + 3] == 1.0
    assert pings.sum().item() == 2.0


def test_fit_rejects_negative_or_non_finite_ping_weight(tmp_path):
    import pytest

    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="--pings must be finite and >= 0"):
            train.fit(fitting(packed=tmp_path, births=0.0, pings=bad))

    for flags in ({"hide": 1.0, "home": 0.0}, {"hide": 0.0, "home": 1.0}):
        with pytest.raises(ValueError, match="--pings > 0 requires --hide < 1 and --home < 1"):
            train.fit(fitting(packed=tmp_path, births=0.0, pings=1.0, **flags))


def test_on_device_sparse_transfer_handles_shuffled_repeated_and_empty(tmp_path):
    import math

    game_dir = tmp_path / "9"
    game_dir.mkdir()
    pl.DataFrame(
        [
            (0, 0, 900, True, [], 1000.0, 2, True, 9, "All That Glitters v2.2.3", 4, 4, 3600),
            (0, 0, 1800, True, [], 1000.0, 2, True, 9, "All That Glitters v2.2.3", 4, 4, 3600),
        ],
        schema={
            "team": pl.Int16,
            "ally_team": pl.Int16,
            "frame": pl.Int32,
            "tick": pl.Boolean,
            "kinds": pl.List(pl.String),
            "metal": pl.Float32,
            "units": pl.Int32,
            "won": pl.Boolean,
            "match_id": pl.Int64,
            "map": pl.String,
            "columns": pl.Int16,
            "rows": pl.Int16,
            "game_end_frame": pl.Int32,
        },
        orient="row",
    ).write_parquet(game_dir / "moments.parquet")
    pl.DataFrame(
        [(0, 0, 500.0, 500.0), (1, 1, 3500.0, 3500.0)],
        schema={"team": pl.Int16, "ally_team": pl.Int16, "x": pl.Float32, "z": pl.Float32},
        orient="row",
    ).write_parquet(game_dir / "starts.parquet")
    pl.DataFrame(
        [(0, 0, 3500.0, 3500.0), (1, 1, 500.0, 500.0)],
        schema={"ally_team": pl.Int16, "spot": pl.Int16, "x": pl.Float32, "z": pl.Float32},
        orient="row",
    ).write_parquet(game_dir / "enemy_starts.parquet")
    # Moment 0 has sparse cell entries; moment 1 has zero sparse entries (empty range).
    pl.DataFrame(
        [(0, 900, 1, 0, "own_army", 1000.0)],
        schema={
            "team": pl.Int16,
            "frame": pl.Int32,
            "cx": pl.Int32,
            "cz": pl.Int32,
            "name": pl.String,
            "value": pl.Float32,
        },
        orient="row",
    ).write_parquet(game_dir / "cells.parquet")
    pl.DataFrame(
        [
            (0, 900, 0, "assault", False, 1, 0, 1000.0),
            (0, 900, 900, "assault", False, 1, 0, 1000.0),
            (0, 900, 1800, "assault", False, 1, 0, 1000.0),
            (0, 900, 3600, "assault", False, 1, 0, 1000.0),
        ],
        schema={
            "team": pl.Int16,
            "frame": pl.Int32,
            "horizon": pl.Int32,
            "class": pl.String,
            "is_scout": pl.Boolean,
            "cx": pl.Int32,
            "cz": pl.Int32,
            "metal": pl.Float32,
        },
        orient="row",
    ).write_parquet(game_dir / "targets.parquet")
    spots = pl.DataFrame(schema={"map": pl.String, "x": pl.Float32, "z": pl.Float32})
    old_terrain = general.terrain.cell_terrain
    general.terrain.cell_terrain = lambda *a, **k: np.zeros(
        (4, 4, len(general.TERRAIN)), dtype=np.float32
    )
    try:
        out_dir = tmp_path / "packed"
        general.pack_to(out_dir, tmp_path, [9], spots)
    finally:
        general.terrain.cell_terrain = old_terrain

    loaded = general.Packed.load(out_dir)
    # When CUDA is available, `split` exercises the cross-device sparse transfer path;
    # on CPU both store sparse entries on CPU, so also verify the exact scattered values.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    same = general.OnDevice(loaded, device)
    split = general.OnDevice(loaded, device, sparse_device=torch.device("cpu"))
    others = {"slot.bin": b"another run's", "value.bin": b"unrelated"}
    folder = tmp_path / "inputs"
    folder.mkdir()
    for name, content in others.items():
        (folder / name).write_bytes(content)
    in_files, beside = (
        general.OnDevice(loaded, device, sparse_device=torch.device("cpu"), sparse_folder=folder)
        for _ in range(2)
    )
    beside.slot.zero_()
    beside.value.zero_()
    assert {file.name: file.read_bytes() for file in folder.iterdir()} == others
    batch = torch.tensor([1, 0, 1, 0], device=device)
    got = split.inputs(batch)
    torch.testing.assert_close(in_files.inputs(batch), got)
    torch.testing.assert_close(same.inputs(batch), got)

    expected_own_army = torch.zeros(4, general.SIDE, general.SIDE, device=device)
    expected_own_army[[1, 3], 0, 1] = float(np.float16(math.log1p(1000.0 / 100.0)))
    expected_own_share = torch.zeros(4, general.SIDE, general.SIDE, device=device)
    expected_own_share[[1, 3], 0, 1] = 1.0
    torch.testing.assert_close(got[:, general.CELL_CHANNELS.index("own_army")], expected_own_army)
    torch.testing.assert_close(got[:, general.CELL_CHANNELS.index("own_share")], expected_own_share)
    assert (
        split.inputs(torch.tensor([1], device=device))[:, general.CELL_CHANNELS.index("own_army")]
        .sum()
        .item()
        == 0.0
    )


def test_where_the_inputs_are_held_is_ignored_in_training_arguments():
    elsewhere = fitting(cpu_inputs=True, inputs_folder=Path("job/inputs"))
    assert train.training_arguments(elsewhere) == train.training_arguments(
        fitting(cpu_inputs=False, inputs_folder=None)
    )
