"""One reviewed ground mission. Class placement retains all unassigned units."""

from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import nn
from torch.nn import functional as F

from reason8.army import general
from reason8.replays.codes import ENGINE_COMMANDS
from tools.raid_general.observations import Observation

ORDERS = ("MOVE", "PATROL", "FIGHT", "ATTACK")
GROUND = frozenset(general.PLACED_CLASSES) - {"air", "fighter", "naval"}


class Objective(StrEnum):
    RAID = "destroy eco"
    SCOUT = "reveal area"
    INTERCEPT = "intercept raiders"


@dataclass(frozen=True, kw_only=True)
class Assignment:
    objective: Objective
    area: tuple[float, float]
    members: frozenset[str]

    def __post_init__(self):
        if not self.members:
            raise ValueError("An assignment needs participants")


@dataclass(frozen=True, kw_only=True)
class Opportunity:
    view: Observation
    current: Assignment | None
    other_jobs: frozenset[str]

    def check(self, assignment):
        if assignment is None:
            return
        if not self.eligible:
            raise ValueError("Launch without a ready scout is outside this comparison")
        if not assignment.members <= self.view.units.keys():
            raise ValueError(f"Unavailable members: {assignment.members - self.view.units.keys()}")
        if any(self.view.units[k]["class"] not in GROUND for k in assignment.members):
            raise ValueError("Expected ground participants")
        x, z = assignment.area
        if not (
            0 <= x < self.view.columns * general.CELL and 0 <= z < self.view.rows * general.CELL
        ):
            raise ValueError(f"Outside map: {assignment.area}")

    def __post_init__(self):
        self.check(self.current)
        if self.current and self.current.members & self.other_jobs:
            raise ValueError("A unit has two assignments")
        if not self.other_jobs <= self.view.units.keys():
            raise ValueError("Other jobs include unavailable units")

    @property
    def eligible(self):
        return self.current is not None or any(
            unit["class"] == "scout" for unit in self.view.units.values()
        )

    def class_placement(self, choice):
        self.check(choice)
        free = self.view.units.keys() - self.other_jobs
        return free - choice.members if choice else free

    def change(self, choice):
        self.check(choice)
        if self.current is None:
            return "launch" if choice else "wait"
        if choice is None:
            return "release"
        if choice.objective != self.current.objective or self.view.cell(
            *choice.area
        ) != self.view.cell(*self.current.area):
            return "redirect"
        if choice.members - self.current.members:
            return "reinforce"
        return "continue"


@dataclass(frozen=True)
class Result:
    ending: str | None
    majority_lost: bool


def outcome(events) -> Result:
    """Only a review of the whole trade can establish an uncompensated loss."""
    committed, lost = set(), set()
    majority_lost = False
    for event in events:
        committed.update(event.get("joined", ()))
        lost.update(event.get("destroyed", ()))
        if not lost <= committed:
            raise ValueError("Loss before joining the mission")
        majority_lost |= 2 * len(lost) > len(committed)
        endings = []
        if event.get("completed"):
            endings.append("succeeded")
        if event.get("changed_objective"):
            endings.append("aborted")
        if event.get("uncompensated_loss"):
            endings.append("failed")
        if endings:
            return Result(endings[0] if len(endings) == 1 else None, majority_lost)
    return Result(None, majority_lost)


# Keep the standing assignment (wait when idle), release it, or select a
# fresh objective-area-roster combination, including reinforcements.
KEEP, RELEASE = 0, 1
OBJECTIVES = tuple(Objective)
ACTIONS = 2 + len(OBJECTIVES)


class RaidGeneral(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.map = nn.Sequential(
            nn.Conv2d(len(general.CHANNELS) + len(OBJECTIVES), width, 3, padding=1),
            general.Block(width),
            nn.ReLU(),
        )
        self.unit = nn.Sequential(
            nn.Linear(width * 2 + len(general.PLACED_CLASSES) + len(ORDERS) + 11, width), nn.ReLU()
        )
        self.choice = nn.Linear(2 * width, ACTIONS)
        self.area = nn.Conv2d(width, len(OBJECTIVES), 1)
        self.member = nn.Sequential(
            nn.Linear(2 * width + len(OBJECTIVES), width), nn.ReLU(), nn.Linear(width, 1)
        )

    def forward(self, state: Opportunity, *, answer: Assignment | None = None, supervised=False):
        view = state.view
        current = state.current
        keys = [k for k, u in view.units.items() if u["class"] in GROUND]
        if not state.eligible:
            if supervised:
                state.check(answer)
            return None, None
        standing = view.grid.new_zeros(len(OBJECTIVES), general.CELLS)
        if current:
            standing[OBJECTIVES.index(current.objective), view.cell(*current.area)] = 1
        grid = torch.cat((view.grid, standing.view(-1, general.SIDE, general.SIDE)))
        features = self.map(grid[None])
        cells = features[0].flatten(1).T
        units = self.unit(torch.stack([_unit(state, key, cells) for key in keys]))
        logits = self.choice(torch.cat((cells.mean(0), units.mean(0))))
        if not current:
            logits[RELEASE] = -torch.inf
        if supervised:
            state.check(answer)
            change = state.change(answer)
            if change == "wait" or (change == "continue" and answer.members == current.members):
                action = KEEP
            elif answer is None:
                action = RELEASE
            else:
                action = 2 + OBJECTIVES.index(answer.objective)
            loss = F.cross_entropy(logits, torch.tensor(action))
        else:
            action = int(logits.argmax())
            loss = None
        if action in (KEEP, RELEASE):
            return current if action == KEEP else None, loss

        goal = action - 2
        on_map = view.grid[general.CHANNELS.index("on_map")].flatten().bool()
        places = self.area(features)[0, goal].flatten().masked_fill(~on_map, -torch.inf)
        cell = view.cell(*answer.area) if supervised else int(places.argmax())
        context = torch.cat((cells[cell], F.one_hot(torch.tensor(goal), len(OBJECTIVES))))
        scores = self.member(torch.cat((units, context.expand(len(keys), -1)), dim=1)).flatten()
        if supervised:
            members = scores.new_tensor([key in answer.members for key in keys])
            loss = loss + F.cross_entropy(places, torch.tensor(cell))
            return answer, loss + F.binary_cross_entropy_with_logits(scores, members)
        selected = frozenset(k for k, s in zip(keys, scores, strict=True) if s >= 0)
        if not selected:
            selected = frozenset([keys[int(scores.argmax())]])
        return Assignment(
            objective=OBJECTIVES[goal], area=view.center(cell), members=selected
        ), None


def _unit(state, key, cells):
    view = state.view
    unit = view.units[key]
    position = cells[view.cell(unit["x"], unit["z"])]
    ordered = unit["end_x"] is not None
    target = (
        cells[view.cell(unit["end_x"], unit["end_z"])] if ordered else torch.zeros_like(position)
    )
    features = cells.new_tensor(
        [
            *(unit["class"] == name for name in general.PLACED_CLASSES),
            *_offset(view, unit["x"], unit["z"]),
            *_offset(view, unit["end_x"], unit["end_z"]),
            unit["depth"] is not None,
            unit["depth"] or 0,
            *(ENGINE_COMMANDS.get(unit["command"]) == order for order in ORDERS),
            unit["metal"] / 100,
            unit["health"] / 100,
            ordered,
            state.current is not None and key in state.current.members,
            key in state.other_jobs,
        ]
    )
    return torch.cat((features, position, target))


def _offset(view, x, z):
    if x is None:
        return 0, 0
    cx, cz = view.center(view.cell(x, z))
    return (
        (cx - x if view.flips & 1 else x - cx) / general.CELL,
        (cz - z if view.flips & 2 else z - cz) / general.CELL,
    )
