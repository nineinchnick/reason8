"""The general's random shifts in a game (``general_explore=blocks``), made again from the
event file and compared with what the library did.

Every draw comes from the logged seed, the team and the block, and every shifted plan from
the general's own shares, the draw and the decision's logged inputs
(`reason8.army.general_explore`). A team that logs its inputs has to log them with every
decision in a block; without ``log_inputs`` only the draws are compared.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from reason8.army import general
from reason8.army import general_explore as reference
from reason8.bot.events import Event, explores
from reason8.bot.general_inputs import decode

#: The library and the reference agree on every number drawn and every share within this.
TOLERANCE = 1e-4


def compare_game(lines_by_team: Mapping[int, Sequence[Event]]) -> dict[int, dict[str, Any]]:
    """`compare_team` for every team that explored or asked the general to."""
    return {
        team: compare_team(lines, team)
        for team, lines in lines_by_team.items()
        if any(explores(line) for line in lines) or _requested_for_general(lines)
    }


def errors(reports: Mapping[int, dict[str, Any]]) -> list[str]:
    """What a game's check fails on, from its `compare_game`."""
    found = [
        f"general_explore of team {team}: {len(problems)} problems, the first: {problems[0]}"
        for team, report in reports.items()
        if (problems := report["problems"])
    ]
    seeds = {team: report["seed"] for team, report in reports.items() if report["seed"] is not None}
    if len(set(seeds.values())) > 1:
        found.append(f"general_explore: one game has one seed, its teams have {seeds}")
    strengths = {
        team: tuple(report["strengths"])
        for team, report in reports.items()
        if report["strengths"] is not None
    }
    if len(set(strengths.values())) > 1:
        found.append(
            f"general_explore: one game has one set of strengths, its teams have {strengths}"
        )
    return found


def compare_team(lines: Sequence[Event], team: int) -> dict[str, Any]:
    """An exploring team's decisions against the reference."""
    decisions = [line for line in lines if line.kind == "general_decision"]
    report = {
        "seed": None,
        "strengths": None,
        "decisions": len(decisions),
        "control": 0,
        "explored": 0,
        "plans_compared": 0,
        "plans_without_inputs": 0,
        "worst_draw": 0.0,
        "worst_share": 0.0,
        "problems": [],
    }
    starts = [line for line in lines if line.kind == "general_explore"]
    if len(starts) != 1:
        report["problems"].append(f"{len(starts)} general_explore lines, not one")
        return report
    started = starts[0]
    if problem := _start_problem(started):
        report["problems"].append(problem)
        return report
    report["seed"] = started.seed
    report["strengths"] = [float(value) for value in started.strengths]
    grids = {line.moment: line.grid for line in lines if line.kind == "general_inputs"}
    inputs_logged = bool(grids) or any(
        line.kind == "general_models" and line.log_inputs for line in lines
    )
    for decision in decisions:
        problem = _compare_decision(
            decision,
            started,
            team,
            grid=grids.get(decision.moment),
            inputs_logged=inputs_logged,
            report=report,
        )
        if problem:
            report["problems"].append(f"decision at frame {decision.moment}: {problem}")
    return report


def _requested_for_general(lines: Sequence[Event]) -> bool:
    started_blocks = any(
        line.kind == "start"
        and isinstance(line.options, Mapping)
        and line.options.get("general_explore") == "blocks"
        for line in lines
    )
    return started_blocks and any(line.kind == "general_models" for line in lines)


def _start_problem(started: Event) -> str | None:
    if started.mode != "blocks":
        return f"mode {started.mode!r} is unknown"
    if (
        isinstance(started.seed, bool)
        or not isinstance(started.seed, int)
        or not 0 <= started.seed < (1 << 32)
    ):
        return f"the seed is {started.seed}"
    strengths = _finite(started.strengths, (len(reference.SHIFTS),))
    if strengths is None:
        return f"the strengths are {started.strengths}, not five numbers"
    if bool((strengths < 0).any()) or not bool((strengths > 0).any()):
        return f"the strengths are {started.strengths}, not positive shifts"
    blocks = (started.block_frames, started.first_frame, started.end_frame)
    if blocks != (reference.BLOCK_FRAMES, reference.FIRST_FRAME, reference.END_FRAME):
        return f"blocks of {blocks} frames (length, first, end) are unknown"
    return None


def _compare_decision(
    decision: Event,
    started: Event,
    team: int,
    *,
    grid: str | None,
    inputs_logged: bool,
    report: dict[str, Any],
) -> str | None:
    """Counts one decision in `report`; what is wrong with it, None when nothing is."""
    expected = reference.block_at(started.seed, team, decision.moment)
    if expected is None:
        return "shifted outside the blocks" if explores(decision) else None
    if (decision.explore_block, decision.explore_control) != (expected.index, expected.control):
        return (
            f"block {decision.explore_block}, control {decision.explore_control}: the seed "
            f"gives block {expected.index}, control {expected.control}"
        )
    draw = _finite(decision.explore_draw, (len(reference.SHIFTS),))
    if draw is None:
        return f"the draw is {decision.explore_draw}, not five numbers"
    apart = float(np.abs(draw - expected.draw).max())
    report["worst_draw"] = max(report["worst_draw"], apart)
    if apart > TOLERANCE:
        return f"a draw {apart:.2g} from the one the seed gives"
    report["control" if expected.control else "explored"] += 1
    classes = [] if decision.classes is None else decision.classes
    if not isinstance(classes, list) or not all(
        isinstance(item, Mapping) and isinstance(item.get("class"), str) for item in classes
    ):
        return "the classes are not a list of objects that name one"
    planned = {item["class"] for item in classes if "planned" in item}
    shifted = {
        item["class"]
        for item in classes
        if not expected.control and item["class"] in reference.EXPLORED_CLASSES
    }
    if planned != shifted:
        return f"plans of {sorted(planned)} shifted, not of {sorted(shifted)}"
    if inputs_logged and grid is None:
        return "no inputs, though the team logs them"
    if not planned:
        return None
    if grid is None:
        report["plans_without_inputs"] += len(planned)
        return None
    return _compare_plans(
        [item for item in classes if item["class"] in planned],
        grid,
        expected.draw,
        started.strengths,
        report=report,
    )


def _compare_plans(
    plans: Sequence[Mapping[str, Any]],
    grid: str,
    draw: Sequence[float],
    strengths: Sequence[float],
    *,
    report: dict[str, Any],
) -> str | None:
    try:
        inputs = _finite(decode(grid), (len(general.CHANNELS) * general.CELLS,))
    except TypeError, ValueError:  # non-string grid, or cut within a number or its base64
        inputs = None
    if inputs is None:
        return "the inputs are not a whole grid of numbers"
    before, after = (
        _finite([item.get(name) for item in plans], (len(plans), general.CELLS))
        for name in ("planned", "acted")
    )
    if before is None or after is None:
        return "a plan is not a number per cell"
    maps = reference.shift_maps(inputs.reshape(len(general.CHANNELS), general.CELLS))
    again = reference.shifted_shares(before, maps, draw, strengths)
    apart = float(np.abs(again - after).max())
    report["plans_compared"] += len(plans)
    report["worst_share"] = max(report["worst_share"], apart)
    # a plan of zeros has no shares: the reference then gives NaN, which must fail too
    return None if apart <= TOLERANCE else f"a share {apart:.2g} from the reference's"


def _finite(values: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    """`values` as an array, None unless they are finite numbers of `shape`: the library
    writes a number that is not finite as null."""
    try:
        array = np.asarray(values, np.float64)
    except TypeError, ValueError:
        return None
    return array if array.shape == shape and np.isfinite(array).all() else None
