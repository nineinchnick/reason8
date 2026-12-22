"""One player's follow-up to an assigned area, with a variable-size roster."""

from dataclasses import dataclass
from enum import IntEnum

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Timing(IntEnum):
    KEEP = 0
    STEP = 1
    REDIRECT = 2
    RESUME = 3
    YIELD = 4


COMMANDS = ("MOVE", "FIGHT", "STOP", "OTHER")
CELL = 1024
FEATURES = (
    "x",
    "z",
    "dx",
    "dz",
    "hp",
    "loss",
    "speed",
    "range",
    "order_x",
    "order_z",
    "has_order",
    "queue_age",
    "front_x",
    "front_z",
    "friendly",
    "hostile",
    "reach",
    "sight_age",
    "radar_age",
    "repair_x",
    "repair_z",
    "power",
    "connected",
    "ground",
    "route",
    "commander",
    "factory",
    "extractor",
    "task_age",
    "governor_delay",
    "delay_known",
)


@dataclass(frozen=True, kw_only=True)
class State:
    units: Tensor
    group: Tensor
    center: Tensor
    goal: Tensor
    precise: Tensor


@dataclass(frozen=True, kw_only=True)
class Targets:
    timing: Tensor
    command: Tensor
    shift: Tensor
    selected: Tensor
    available: Tensor
    point: Tensor
    correction: Tensor
    movement: Tensor
    damage: Tensor
    death: Tensor


@dataclass(frozen=True, kw_only=True)
class Prediction:
    timing: Tensor
    chosen: Tensor
    command: Tensor
    shift: Tensor
    selection: Tensor
    offset: Tensor
    log_scale: Tensor
    correction: Tensor
    movement: Tensor
    damage: Tensor
    death: Tensor


class Officer(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(len(FEATURES), width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.plan = nn.Sequential(
            nn.Linear(width + 4, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.timing = nn.Linear(width, len(Timing))
        self.gesture = nn.Linear(width, len(Timing) * (len(COMMANDS) + 5))
        self.member = nn.Sequential(
            nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, len(Timing) * 3 + 4)
        )

    def forward(self, state: State, *, timing=None, draw=None, movement_only=False) -> Prediction:
        if timing is not None and draw is not None:
            raise ValueError("Supply observed timing or a random draw")
        units = self.encode(state.units)
        pooled = units.new_zeros(len(state.goal), units.size(1)).index_add_(0, state.group, units)
        counts = units.new_zeros(len(state.goal), 1).index_add_(
            0, state.group, torch.ones_like(units[:, :1])
        )
        goal = torch.where(state.precise, state.goal, state.goal.floor() + 0.5)
        plan = self.plan(
            torch.cat((pooled / counts, goal - state.center, state.precise, counts.log()), dim=1)
        )
        logits = self.timing(plan)
        if timing is not None:
            chosen = timing.clamp_min(0)
        elif draw is not None:
            scores = logits[:, 1:4] if movement_only else logits
            cumulative = scores.softmax(1).cumsum(1)[:, :-1]
            chosen = (draw[:, None] >= cumulative).sum(1) + int(movement_only)
        else:
            chosen = logits.argmax(1)
        gesture = _condition(self.gesture(plan), chosen)
        command, shift, offset, scale = gesture.split((len(COMMANDS), 1, 2, 2), dim=1)
        members = self.member(torch.cat((units, plan[state.group]), dim=1))
        selection, correction = _condition(members[:, :-4], chosen[state.group]).split(
            (1, 2), dim=1
        )
        # Auxiliary forecasts must never receive the replay answer.
        movement, damage, death = members[:, -4:].split((2, 1, 1), dim=1)
        return Prediction(
            timing=logits,
            chosen=chosen.float(),
            command=command,
            shift=shift.squeeze(1),
            selection=selection.squeeze(1),
            offset=offset,
            log_scale=scale.clamp(-6, 4),
            correction=correction,
            movement=movement,
            damage=damage.squeeze(1),
            death=death.squeeze(1),
        )


def _condition(values, chosen):
    heads = values.reshape(-1, len(Timing), values.shape[1] // len(Timing))
    index = chosen[:, None, None].expand(-1, 1, heads.shape[2])
    return heads.gather(1, index).squeeze(1)


def losses(pred: Prediction, state: State, target: Targets) -> dict[str, Tensor]:
    issued = target.command >= 0
    point = torch.isfinite(target.point).all(1) & issued
    correction = torch.isfinite(target.correction).all(1) & issued[state.group] & target.selected
    # A Laplace distribution lets a single click have uncertain travel distance.
    position = (pred.offset - target.point.nan_to_num()).abs() * (
        -pred.log_scale
    ).exp() + pred.log_scale
    return {
        "timing": _mean(
            F.cross_entropy(pred.timing, target.timing, ignore_index=-1, reduction="none"),
            target.timing >= 0,
        ),
        "command": _mean(
            F.cross_entropy(pred.command, target.command, ignore_index=-1, reduction="none"), issued
        ),
        "shift": _binary(pred.shift, target.shift, issued),
        "selection": _binary(
            pred.selection, target.selected, issued[state.group] & target.available
        ),
        "point": _mean(position.mean(1), point),
        "formation": _mean(
            (pred.correction - target.correction.nan_to_num()).abs().mean(1), correction
        ),
        "movement": _mean(
            (pred.movement - target.movement.nan_to_num()).abs().mean(1),
            torch.isfinite(target.movement).all(1),
        ),
        "damage": _mean(
            (pred.damage - target.damage.nan_to_num()).abs(), torch.isfinite(target.damage)
        ),
        "death": _binary(pred.death, target.death, torch.isfinite(target.death)),
    }


def _binary(pred, target, mask):
    return _mean(
        F.binary_cross_entropy_with_logits(pred, target.float().nan_to_num(), reduction="none"),
        mask,
    )


def _mean(values, mask):
    return torch.where(mask, values, 0).sum() / mask.sum().clamp_min(1)
