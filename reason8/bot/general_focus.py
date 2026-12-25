"""The pushes of an army general with a focus (`reason8.army.focus`), made again from the
event file and compared with what the library did.

The target the network is told at a tick has to be the one it chose at the tick before,
and none at the game's first. Decisions between two ticks keep the last tick's target.
With the general's folder, every push's shares come out again from the network's own file,
at the target the library chose. With logged inputs too, so do every tick's chance and
target. The logged inputs are in half precision and the library read them in single, so a
chance may differ a little.

One general plays for every team of a game's AI. When the folder has a focus, or one team
played one, a team without it is an error and not a team to leave out.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from reason8.army import focus, general
from reason8.bot.events import Event, class_items, has_moment
from reason8.bot.general_inputs import decode

#: Largest difference of a chance accepted between the logged inputs and the library's.
CHANCE_TOLERANCE = 0.01
#: Two cells whose log-chances differ by no more may change places for the same reason.
TIE_TOLERANCE = 0.02
#: The library and the network's file agree on every share within this.
SHARE_TOLERANCE = 1e-4
#: A class's 144 logged shares add up to one within this.
SUM_TOLERANCE = 1e-3


def compare_game(
    lines_by_team: Mapping[int, Sequence[Event]], bundle: Path | None = None
) -> dict[int, dict[str, Any]]:
    """`compare_team` for every team with a general, when the folder has a focus or any
    team of the game tells of one."""
    generals = {
        team: lines
        for team, lines in lines_by_team.items()
        if any(_has_a_general(line) for line in lines)
    }
    network = focus.Bundled(bundle) if bundle is not None and focus.in_bundle(bundle) else None
    if network is None and not any(_focuses(line) for lines in generals.values() for line in lines):
        return {}
    reports = {team: compare_team(lines, network) for team, lines in generals.items()}
    if bundle is not None and network is None:
        for report in reports.values():
            report["problems"].append("the library played a focus, the given folder has none")
    return reports


def errors(reports: Mapping[int, dict[str, Any]]) -> list[str]:
    """What a game's check fails on, from its `compare_game`."""
    found = [
        f"general focus of team {team}: {len(problems)} problems, the first: {problems[0]}"
        for team, report in reports.items()
        if (problems := report["problems"])
    ]
    for name in ("focus_sha256", "manifest_sha256", "focus_cut"):
        played = {
            team: report[name]
            for team, report in reports.items()
            if report["focus_sha256"] is not None
        }
        if len(set(played.values())) > 1:
            found.append(f"general focus: one game has one {name}, its teams have {played}")
    return found


def notes(reports: Mapping[int, dict[str, Any]]) -> list[str]:
    """What a game's check left out or let pass."""
    found = []
    if unchecked := [team for team, report in reports.items() if not report["ticks_compared"]]:
        found.append(
            f"general focus of teams {unchecked}: no chance was made again "
            "(that needs --general and log_inputs=on)"
        )
    if ties := {team: report["ties"] for team, report in reports.items() if report["ties"]}:
        found.append(
            f"general focus: {sum(ties.values())} ticks chose a cell as likely as the "
            f"file's own, by team {ties}; their shares were checked at the chosen cell"
        )
    return found


def compare_team(lines: Sequence[Event], network: focus.Bundled | None = None) -> dict[str, Any]:
    report = {
        "focus_sha256": None,
        "manifest_sha256": None,
        "focus_cut": None,
        "ticks": 0,
        "ticks_pushing": 0,
        "first_push": None,
        "failed_at": None,
        "decisions_unchecked": 0,
        "ticks_compared": 0,
        "ties": 0,
        "plans_compared": 0,
        "worst_chance": 0.0,
        "worst_share": 0.0,
        "problems": [],
    }
    problems = report["problems"]
    models = [line for line in lines if line.kind == "general_models"]
    if len(models) != 1:
        problems.append(f"{len(models)} general_models lines, not one")
        return report
    played = models[0]
    if played.focus_sha256 is None:
        problems.append("the general played without a focus")
        return report
    for name in ("focus_sha256", "manifest_sha256"):
        digest = getattr(played, name)
        if not isinstance(digest, str) or not digest:
            problems.append(f"{name} is {digest!r}, not a hash")
            return report
    if not _is_number(played.focus_cut) or not 0 < played.focus_cut < 1:
        problems.append(f"a cut of {played.focus_cut!r}, not one between 0 and 1")
        return report
    report["focus_sha256"] = played.focus_sha256
    report["manifest_sha256"] = played.manifest_sha256
    report["focus_cut"] = float(np.float32(played.focus_cut))
    if network is not None and (others := _other_models(played, network)):
        problems += others
        network = None
    before, after = _split_at_failure(lines)
    decisions = _readable(before, network, report)
    problems += _memory_problems(decisions, np.float32(played.focus_cut), report)
    if network is not None:
        problems += _share_problems(decisions, network, report)
        grids = {
            line.moment: line.grid
            for line in before
            if line.kind == "general_inputs" and has_moment(line)
        }
        if grids or played.log_inputs:
            problems += _answer_problems(decisions, grids, network, report)
    if after:
        problems += _failure_problems(after, report)
    return report


def _has_a_general(line: Event) -> bool:
    if line.kind == "start":
        return isinstance(line.options, Mapping) and line.options.get("army_control") == "general"
    return line.kind in ("general_models", "general_decision")


def _focuses(line: Event) -> bool:
    if line.kind == "general_models":
        return line.focus_sha256 is not None
    return line.kind == "general_decision" and _tells_of_focus(line)


def _tells_of_focus(decision: Event) -> bool:
    fields = (decision.focus_target, decision.focus_last, decision.focus_chance)
    return any(value is not None for value in fields) or any(
        "unpushed" in item for item in class_items(decision)
    )


def _other_models(played: Event, network: focus.Bundled) -> list[str]:
    found = []
    if played.focus_sha256 != network.sha256:
        found.append("the library played another focus than the given folder's")
    if played.manifest_sha256 != network.manifest_sha256:
        found.append("the library read another manifest than the given folder's")
    # the library holds the cut in single precision
    if np.float32(played.focus_cut) != np.float32(network.cut):
        found.append(f"the library pushed from a cut of {played.focus_cut}, not {network.cut}")
    return found


def _split_at_failure(lines: Sequence[Event]) -> tuple[Sequence[Event], Sequence[Event]]:
    """The lines before the focus failed, and those from the notice of it on: the library
    plays on with the general alone, and its decisions no longer tell of a focus."""
    for index, line in enumerate(lines):
        if line.kind == "notice" and line.code == "general_focus_failed":
            return lines[:index], lines[index:]
    return lines, []


def _failure_problems(lines: Sequence[Event], report: dict[str, Any]) -> list[str]:
    decisions = [line for line in lines if line.kind == "general_decision"]
    report["failed_at"] = lines[0].frame
    report["decisions_unchecked"] += len(decisions)
    problems = [
        f"the focus failed at frame {lines[0].frame}, {len(decisions)} decisions went without it"
    ]
    problems += [
        f"decision at frame {decision.moment}: tells of a focus that had failed"
        for decision in decisions
        if _tells_of_focus(decision)
    ]
    return problems


def _readable(
    lines: Sequence[Event], network: focus.Bundled | None, report: dict[str, Any]
) -> list[Event | None]:
    """The decisions in order, None in the place of one whose fields say nothing."""
    classes = general.PLACED_CLASSES if network is None else network.classes
    decisions = []
    for decision in lines:
        if decision.kind != "general_decision":
            continue
        problem = _malformed(decision, classes)
        if problem is None:
            decisions.append(decision)
            continue
        report["problems"].append(f"decision at frame {decision.moment}: {problem}")
        report["decisions_unchecked"] += 1
        decisions.append(None)
    return decisions


def _malformed(decision: Event, classes: Sequence[str]) -> str | None:
    if not has_moment(decision):
        return f"moment is {decision.moment!r}, not a frame"
    if not isinstance(decision.tick, bool):
        return f"tick is {decision.tick!r}"
    if not _is_target(decision.focus_target):
        return f"focus target {decision.focus_target!r} is no cell"
    if decision.tick and not _is_target(decision.focus_last):
        return f"last target {decision.focus_last!r} is no cell"
    chance = decision.focus_chance
    if decision.tick and not (_is_number(chance) and 0 <= chance <= 1):
        return f"chance {chance!r} is not between 0 and 1"
    if not isinstance(decision.classes, list):
        return "no classes"
    for item in decision.classes:
        if not isinstance(item, Mapping) or item.get("class") not in classes:
            return f"a class the general does not place: {str(item)[:40]}"
        for name in ("acted", "unpushed", "planned"):
            if (name == "acted" or name in item) and not _are_shares(item.get(name)):
                return f"{name} of {item['class']} are not a share for every cell"
    return None


def _is_target(value: Any) -> bool:
    return type(value) is int and (value == focus.NO_PUSH or 0 <= value < general.CELLS)


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _are_shares(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == general.CELLS
        and all(_is_number(share) and share >= 0 for share in value)
        and abs(sum(value) - 1) <= SUM_TOLERANCE
    )


def _memory_problems(
    decisions: Sequence[Event | None], cut: np.float32, report: dict[str, Any]
) -> list[str]:
    problems = []
    target: int | None = focus.NO_PUSH
    for decision in decisions:
        if decision is None:
            target = None  # it may have been a tick: the next one tells the target again
            continue
        at = f"decision at frame {decision.moment}: "
        pushing = decision.focus_target != focus.NO_PUSH
        if decision.tick:
            report["ticks"] += 1
            report["ticks_pushing"] += pushing
            if target is not None and decision.focus_last != target:
                problems.append(at + f"told {decision.focus_last}, not its last target {target}")
            if (np.float32(decision.focus_chance) >= cut) != pushing:
                problems.append(
                    at + f"target {decision.focus_target} at chance {decision.focus_chance}"
                )
            target = decision.focus_target
        elif target is not None and decision.focus_target != target:
            problems.append(at + f"target {decision.focus_target} between ticks, not {target}")
        if pushing and report["first_push"] is None:
            report["first_push"] = decision.moment
        if any(("unpushed" in item) != pushing for item in decision.classes):
            problems.append(at + "a class's shares before the push do not go with its target")
    return problems


def _share_problems(
    decisions: Sequence[Event | None], network: focus.Bundled, report: dict[str, Any]
) -> list[str]:
    """Every push's shares, made again at the target the library chose: a wrong target is
    told by `_answer_problems` and hides no wrong share."""
    problems = []
    shifts_at = cache(network.shifts_at)
    for decision in decisions:
        if decision is None or decision.focus_target == focus.NO_PUSH:
            continue
        shifts = shifts_at(decision.focus_target)
        for item in decision.classes:
            if "unpushed" not in item:
                continue
            before = np.array(item["unpushed"], np.float64)
            after = np.array(item.get("planned", item["acted"]), np.float64)
            moved = before * np.exp(shifts[network.classes.index(item["class"])])
            apart = float(np.abs(moved / moved.sum() - after).max())
            report["plans_compared"] += 1
            report["worst_share"] = max(report["worst_share"], apart)
            if not apart <= SHARE_TOLERANCE:
                problems.append(
                    f"decision at frame {decision.moment}: "
                    f"a share of {item['class']} {apart:.2g} from the focus's"
                )
    return problems


def _answer_problems(
    decisions: Sequence[Event | None],
    grids: Mapping[int, str],
    network: focus.Bundled,
    report: dict[str, Any],
) -> list[str]:
    problems = []
    for decision in decisions:
        if decision is None or not decision.tick:
            continue
        at = f"decision at frame {decision.moment}: "
        if decision.moment not in grids:
            problems.append(at + "no inputs, though the team logs them")
            continue
        try:
            grid = decode(grids[decision.moment]).reshape(len(general.CHANNELS), general.CELLS)
        except (TypeError, ValueError) as error:
            problems.append(at + f"unreadable inputs: {error}")
            continue
        answer = network.answer(grid, decision.focus_last)
        report["ticks_compared"] += 1
        apart = abs(answer.chance - decision.focus_chance)
        report["worst_chance"] = max(report["worst_chance"], apart)
        if not apart <= CHANCE_TOLERANCE:
            problems.append(at + f"a chance {apart:.2g} from the network's")
        target = decision.focus_target
        if target in (focus.NO_PUSH, answer.likeliest):
            continue
        behind = answer.log_chances[1:].max() - answer.log_chances[1 + target]
        if behind <= TIE_TOLERANCE:
            report["ties"] += 1
        else:
            problems.append(at + f"target {target}, not {answer.likeliest}")
    return problems
