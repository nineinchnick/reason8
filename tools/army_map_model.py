"""Predict a distribution of destinations and a centered formation for a supplied group."""

import torch
from torch import nn
from torch.nn import functional as functional

from tools.army_map_data import CHANNELS, GRID, SCALE


def average(values, valid):
    weights = valid.unsqueeze(-1)
    return (values * weights).sum(1) / weights.sum(1)


def layer(inputs, outputs, dilation=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
    )


class ArmyMap(nn.Module):
    def __init__(self, starts, last_group=False):
        super().__init__()
        self.starts = starts
        coordinates = torch.arange(GRID) + 0.5
        row, column = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("cells", torch.stack([column, row]))
        self.unit = nn.Sequential(nn.Linear(25, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.context = nn.Linear(32, 8)
        self.spatial = nn.Sequential(
            layer(CHANNELS + 8 + 8, 24),
            layer(24, 24, 2),
            layer(24, 24, 4),
            layer(24, 24),
        )
        self.cell = nn.Sequential(nn.Conv2d(24 + 8, 24, 1), nn.SiLU(), nn.Conv2d(24, 3, 1))
        self.formation = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 3))

        # Match the original fit exactly before the first gradient update.
        self.last_group = nn.Conv2d(3, 8, 1, bias=False) if last_group else None
        if last_group:
            nn.init.zeros_(self.last_group.weight)

    def forward(self, grid, group, features, offset, valid):
        # Distances to the group's previous orders, current position and start.
        scale, anchor, current, home, previous = group[:, :, None, None].chunk(5, 1)
        locations = self.cells * scale
        visible = grid.float().log1p()
        origin = (locations - home) / (GRID * scale)
        if not self.starts:
            visible[:, 8:] = 0
            origin = torch.zeros_like(origin)
        geometry = torch.cat(
            [
                torch.asinh((locations - anchor) / SCALE),
                torch.asinh((locations - current) / SCALE),
                origin,
                (scale / SCALE).expand_as(locations),
            ],
            1,
        )
        units = self.unit(features)
        pooled = average(units, valid)
        context = self.context(pooled)[:, :, None, None].expand(-1, -1, GRID, GRID)
        if self.last_group is not None:
            relative = (locations - previous) / scale
            occupied = (relative.abs() <= 0.5).all(1, keepdim=True)
            context = context + self.last_group(torch.cat([relative.asinh(), occupied], 1))
        spatial = self.spatial(torch.cat([visible, geometry, context], 1))
        cells = self.cell(torch.cat([spatial, geometry], 1)).flatten(2)
        logits = cells[:, 0]
        correction = cells[:, 1:].transpose(1, 2).tanh() * 0.5

        # Learn whether to retain earlier personal offsets and how to adjust them.
        merged = torch.cat([units, pooled[:, None].expand_as(units)], -1)
        residual = self.formation(merged)
        layout = residual[..., :2] + residual[..., 2:].sigmoid() * offset
        return logits, correction, layout - average(layout, valid)[:, None]


def losses(outputs, batch, valid):
    logits, correction, layout = outputs
    destination = batch["destination"]
    point = destination / batch["group"][:, :2]
    cell = point.floor().clamp(0, GRID - 1)
    index = (cell[:, 1] * GRID + cell[:, 0]).long()
    prediction = correction.gather(1, index[:, None, None].expand(-1, 1, 2)).squeeze(1)
    target_layout = (batch["target"] - destination[:, None]) / SCALE
    errors = functional.smooth_l1_loss(layout, target_layout, reduction="none", beta=0.25)
    return torch.stack(
        [
            functional.cross_entropy(logits, index),
            functional.smooth_l1_loss(prediction, point - cell - 0.5, beta=0.1),
            average(errors, valid).mean(),
        ]
    )


def destinations(outputs, group):
    logits, correction, layout = outputs
    choices = logits.topk(3).indices
    cells = torch.stack([choices % GRID, choices // GRID], dim=-1)
    points = cells + 0.5 + correction.gather(1, choices[..., None].expand(-1, -1, 2))
    return points * group[:, None, :2], layout * SCALE


def geometric_median(outputs, group, cells):
    """Approximate the point minimizing expected distance over all predicted centers."""
    logits, correction, _ = outputs
    points = (cells.flatten(1).T + correction) * group[:, None, :2]
    probability = logits.softmax(-1)
    estimate = (points * probability[:, :, None]).sum(1)
    # Bound the cost per order. A one-unit floor keeps near-coincident points stable.
    for _ in range(16):
        distance = torch.linalg.vector_norm(points - estimate[:, None], dim=-1)
        weights = probability / distance.clamp(min=1)
        estimate = (points * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True)
    return estimate
