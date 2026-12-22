"""Follow one general's choices through saved observations, without replay answers."""

from dataclasses import dataclass, replace
from itertools import pairwise

import torch

from tools.raid_execution import data
from tools.raid_execution.model import Execution
from tools.raid_general.choices import Assignment, Objective, Opportunity, RaidGeneral
from tools.raid_general.observations import observations


@dataclass(frozen=True, kw_only=True)
class Decision:
    frame: int
    change: str
    assignment: Assignment | None
    other_jobs: frozenset[str]
    placement: frozenset[str]
    orders: tuple[data.Gesture, ...] | None


@torch.inference_mode()
def opening(
    general: RaidGeneral,
    execution: Execution,
    *,
    split: str,
    match: int,
    team: int,
    frames: list[int],
    other_jobs: frozenset[str] = frozenset(),
) -> list[Decision]:
    if not frames or frames[0] < 1 or any(a >= b for a, b in pairwise(frames)):
        raise ValueError("Expected increasing decision frames")
    rows = [dict(match=match, team=team, frame=f) for f in frames]
    views = dict(observations(split, rows))
    decisions = []
    assignments = []
    current = None
    for frame in frames:
        view = views[match, team, frame]
        if current:
            survivors = current.members.intersection(view.units)
            current = replace(current, members=survivors) if survivors else None
        if decisions:
            other_jobs = other_jobs.intersection(view.units)
        state = Opportunity(view=view, current=current, other_jobs=other_jobs)
        choice, _ = general(state)
        change = state.change(choice)
        if choice:
            # KEEP can carry a more precise point than a newly chosen map cell.
            choice = replace(choice, area=view.center(view.cell(*choice.area)))
            other_jobs = other_jobs - choice.members
            if choice.objective in (Objective.SCOUT, Objective.RAID):
                assignments.append(
                    data.Assignment(
                        match=match,
                        team=team,
                        frame=frame,
                        known_frame=frame - 1,
                        objective="scout and raid",
                        area=choice.area,
                        members=tuple(sorted(choice.members)),
                    )
                )
        decisions.append(
            Decision(
                frame=frame,
                change=change,
                assignment=choice,
                other_jobs=other_jobs,
                placement=frozenset(state.class_placement(choice)),
                orders=None if choice else (),
            )
        )
        current = choice

    if not assignments:
        return decisions
    orders = {}
    for scene in data.read_scenes(assignments):
        gestures = execution.predict(scene)
        if any(not gesture.destinations.keys() <= scene.members for gesture in gestures):
            raise ValueError(f"Order outside the assigned group at {scene.assignment}")
        orders[scene.assignment.frame] = gestures
    return [replace(d, orders=orders.get(d.frame, d.orders)) for d in decisions]
