"""Preserve information boundaries and score one destination for a whole group."""

import numpy as np
import polars as pl
import torch

from tools.army_map_data import CHANNELS, GRID, add_starts
from tools.army_map_model import ArmyMap, geometric_median, losses
from tools.forecast_army_map import measure


def test_starts_follow_their_observation_frame():
    starts = pl.DataFrame(
        dict(
            player_slot=[1, 1, 1, 2],
            frame=[1, 0, 2, 0],
            x=[5, 4, 8, 7],
            z=[2, 2, 9, 4],
            kind=["own", "public", "ally", "own"],
        )
    )
    decisions = pl.DataFrame(dict(player_slot=[1, 1, 1], frame=[1, 2, 3]))
    grid = np.zeros((3, CHANNELS, GRID, GRID), dtype=np.uint8)
    home = add_starts(grid, decisions, starts, np.ones(2))
    assert home.tolist() == [[0, 0], [5, 2], [5, 2]]
    assert grid.sum((2, 3))[:, 8:].tolist() == [[0, 0, 1], [1, 0, 1], [1, 1, 1]]
    assert grid[1, 8, 2, 5] == 1


def test_masked_starts_and_padding_do_not_affect_predictions():
    grid = torch.zeros(1, CHANNELS, GRID, GRID, dtype=torch.uint8)
    group = torch.tensor([[192.0, 320.0, 200.0, 500.0, 300.0, 400.0, 90.0, 80.0, 25.0, 10.0]])
    features = torch.zeros(1, 3, 25)
    valid = torch.tensor([[True, True, False]])
    offset = torch.tensor([[[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]]])
    model = ArmyMap(starts=False, last_group=True)
    before = model(grid, group, features, offset, valid)
    group[:, 6:8] += 2000
    grid[:, 8:] = 1
    features[:, 2] = 100
    after = model(grid, group, features, offset, valid)
    torch.testing.assert_close(before[:2], after[:2])
    torch.testing.assert_close(before[2][valid], after[2][valid])
    torch.testing.assert_close(after[2][:, :2].sum(1), torch.zeros(1, 2))
    model.starts = True
    assert not torch.equal(model(grid, group, features, offset, valid)[0], before[0])
    target = torch.tensor([[[2.0, 2.0], [10.0, 10.0], [20.0, 20.0]]])
    batch = dict(group=group, target=target, destination=target[:, :2].mean(1))
    original = losses(after, batch, valid)
    target[:, 2] += 1000
    torch.testing.assert_close(original, losses(after, batch, valid))
    original.sum().backward()
    assert model.last_group.weight.grad.abs().sum() > 0


def test_alternative_centers_apply_to_whole_group():
    # Each recipient has a perfect candidate. There is no perfect shared center.
    model = ArmyMap(starts=True)
    logits = torch.full((1, GRID * GRID), -100.0)
    logits[0, :3] = torch.tensor([12.0, 1.0, 0.0])
    outputs = logits, torch.zeros(1, GRID * GRID, 2), torch.zeros(1, 2, 2)
    group = torch.tensor([[100.0, 100.0]])
    target = torch.tensor([[[50.0, 50.0], [150.0, 50.0]]])
    batch = dict(group=group, target=target, history=target, destination=target.mean(1))
    scores = measure(outputs, batch, torch.ones(1, 2, dtype=torch.bool))
    assert scores[0, :, 2].tolist() == [50.0, 50.0]
    torch.testing.assert_close(
        geometric_median(outputs, group, model.cells), target[:, 0], atol=0.01, rtol=0
    )
