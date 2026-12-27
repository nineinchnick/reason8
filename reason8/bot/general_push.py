"""The pushes of a general that decides them itself (``push`` in its manifest), checked from
the event file.

At every decision the network is told the start the player pushed at its last tick; the
decisions between two ticks neither set nor clear it. With the general's folder and the
decision's logged inputs, the network's own file is run again on them, and its chance, its
target and the shares of every class have to be those the library acted on. The same answer
holds the network's chances for a team ping per cell, from which the player pings at most
once per decision: the place and chance the library found best for each kind of ping, and
the kind it chose, have to follow from them too. What the ping limits then let through is
not checked here.

One general plays for every team of a game's AI, so its files and its cut have to be the
same in every team's log, and those of the general's folder. The records themselves are
checked too: a decision without its inputs in a game that logs them, or fewer decisions than
the library counted, would otherwise pass as nothing to compare.

The report also tells how the player pushed: at how many ticks, at which starts, and how
often teammates who pushed at the same tick pushed at the same start.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reason8.army import general, general_push
from reason8.bot.events import Event
from reason8.bot.general_decisions import (
    classes_problem,
    finite_array,
    grids_by_moment,
    is_frame,
    is_number,
    is_whole,
)
from reason8.bot.general_inputs import decode

#: The library and the network's file agree on the chance and on every share within this.
TOLERANCE = 1e-4
#: The horizon the library plays, among the network's: 60 s.
PLAYED = 1
SHA256 = re.compile("[0-9a-f]{64}")
GENERAL_RECORDS = ("general_models", "general_decision", "general_inputs", "general_times")


@dataclass(frozen=True, kw_only=True)
class Folder:
    """The general's folder a game is checked against. A plain general has no `cut`."""

    problem: str | None = None  # why it cannot be used
    cut: float | None = None
    network: Any = None
    general_sha256: str | None = None
    manifest_sha256: str | None = None
    ping_thresholds: tuple[float, ...] = ()  # by `general.PING_KINDS`


def compare_game(
    lines_by_team: Mapping[int, Sequence[Event]], bundle: Path | None = None
) -> dict[int, dict[str, Any]]:
    """`compare_team` for every team whose army a general commanded, when `bundle` is a
    pushing general, or not readable, or any team of the game played one."""
    folder = _load(bundle) if bundle else None
    named = folder is not None and (folder.problem is not None or folder.cut is not None)
    if not named and not any(_pushes(line) for lines in lines_by_team.values() for line in lines):
        return {}
    commanded = {team: lines for team, lines in lines_by_team.items() if _had_general(lines)}
    # a folder given for a game that no general played is no reason to pass every team
    return {
        team: compare_team(lines, folder) for team, lines in (commanded or lines_by_team).items()
    }


def errors(reports: Mapping[int, dict[str, Any]]) -> list[str]:
    """What a game's check fails on, from its `compare_game`."""
    found = [
        f"general_push of team {team}: {len(problems)} problems, the first: {problems[0]}"
        for team, report in reports.items()
        if (problems := report["problems"])
    ]
    for name in ("general_sha256", "manifest_sha256", "cut"):
        values = {
            team: report[name] for team, report in reports.items() if report[name] is not None
        }
        if len(set(values.values())) > 1:
            found.append(f"general_push: one general plays a game, its teams have {name} {values}")
    return found


def identity_errors(lines_by_team: Mapping[int, Sequence[Event]], bundle: Path) -> list[str]:
    """The teams that played another general than the one in `bundle`. `compare_team` finds
    them for a general that pushes. This is for a plain one, which has no such report."""
    try:
        digests = _digests(bundle)
    except (KeyError, OSError, TypeError, ValueError) as error:
        return [f"the general's folder cannot be used: {type(error).__name__}: {error}"]
    commanded = {team: lines for team, lines in lines_by_team.items() if _had_general(lines)}
    problems = []
    for team, lines in (commanded or lines_by_team).items():
        if controller := _controller_problem(lines):
            problems.append(f"general of team {team}: {controller}")
        models = [line for line in lines if line.kind == "general_models"]
        if len(models) != 1:
            problems.append(
                f"general of team {team}: {len(models)} general_models records, not one"
            )
            continue
        problems += [
            f"general of team {team}: played the {name} {played!r}, the folder's is {digest!r}"
            for name, digest in digests.items()
            if (played := getattr(models[0], name)) != digest
        ]
    return problems


def compare_team(lines: Sequence[Event], folder: Folder | None = None) -> dict[str, Any]:
    decisions = [line for line in lines if line.kind == "general_decision"]
    report = {
        "general_sha256": None,
        "manifest_sha256": None,
        "cut": None,
        "decisions": len(decisions),
        "ticks": sum(line.tick is True for line in decisions),
        "push_ticks": 0,
        "first_push_frame": None,
        "places": {},
        "between_ticks_unlike_the_tick": 0,
        "compared": 0,
        "without_inputs": 0,
        "worst_chance": 0.0,
        "worst_share": 0.0,
        "pings_compared": 0,
        "worst_ping": 0.0,
        "problems": [],
    }
    problems = report["problems"]
    if controller := _controller_problem(lines):
        problems.append(controller)
    models = [line for line in lines if line.kind == "general_models"]
    if len(models) != 1:
        problems.append(f"{len(models)} general_models records, not one")
        return report
    played = models[0]
    network = _identify(played, folder, report)
    if report["cut"] is None:
        return report
    grids = grids_by_moment(lines)
    problems.extend(_missing_records(lines, played, decisions, grids))

    evaluated = [line for line in lines if line.kind == "general_ping_eval"]
    problems.extend(_unpaired_pings(evaluated, decisions))
    pings = {line.moment: line for line in evaluated if is_frame(line.moment)}

    places = Counter()
    told = general_push.NO_TARGET
    for decision in decisions:
        problem = _decision_problem(decision, told, report["cut"])
        if problem is None and decision.moment not in grids:
            report["without_inputs"] += 1
        elif problem is None and network is not None:
            problem = _compare_answer(
                decision, pings.get(decision.moment), grids[decision.moment], folder, report
            )
        if problem:
            problems.append(f"decision at frame {decision.moment}: {problem}")
        if decision.tick is not True:
            report["between_ticks_unlike_the_tick"] += decision.push_target != told
            continue
        told = decision.push_target
        if place := _place(decision):
            places[place] += 1
            report["push_ticks"] += 1
            if report["first_push_frame"] is None:
                report["first_push_frame"] = decision.moment
    report["places"] = {f"{x:.0f},{z:.0f}": count for (x, z), count in places.most_common()}
    return report


def agreement(
    lines_by_team: Mapping[int, Sequence[Event]], ally_teams: Mapping[int, int]
) -> dict[str, int]:
    """How the teams of one side pushed together, at the 30 s ticks alone: a decision between
    two ticks is not counted.

    `at_the_same_start` counts, of the pushes at ticks where two or more teammates pushed
    (`pushes_where_two_pushed`), those at the start most of them chose. A teammate who held
    at such a tick is in neither; `decisions_where_two_pushed` counts every teammate who
    decided there, so that the agreement of the few who pushed does not read as one of all.
    A start is told apart by its place on the map, since each player's grid is turned to its
    own start.
    """
    ticks: dict[tuple[int, int], list] = {}
    for team, lines in lines_by_team.items():
        for line in lines:
            if (
                line.kind == "general_decision"
                and line.tick is True
                and is_frame(line.moment)
                and is_whole(line.push_target)
            ):
                ticks.setdefault((ally_teams[team], line.moment), []).append(_place(line))
    pushing = [[place for place in places if place] for places in ticks.values()]
    together = [places for places in pushing if len(places) > 1]
    return {
        "ticks": len(ticks),
        "decisions": sum(len(places) for places in ticks.values()),
        "pushes": sum(len(places) for places in pushing),
        "ticks_with_a_push": sum(bool(places) for places in pushing),
        "ticks_with_every_deciding_team_pushing": sum(
            None not in places for places in ticks.values()
        ),
        "decisions_where_two_pushed": sum(
            len(decided)
            for decided, pushed in zip(ticks.values(), pushing, strict=True)
            if len(pushed) > 1
        ),
        "pushes_where_two_pushed": sum(len(places) for places in together),
        "at_the_same_start": sum(Counter(places).most_common(1)[0][1] for places in together),
    }


def _load(bundle: Path) -> Folder:
    try:
        cut = general_push.check_bundle(bundle)
        if cut is None:
            return Folder()
        settings = json.loads((bundle / "manifest.json").read_bytes())
        network = general_push.load_network(bundle / settings["general"]["file"])
    except ValueError as error:
        return Folder(problem=str(error))
    return Folder(
        cut=cut,
        network=network,
        **_digests(bundle),
        ping_thresholds=tuple(settings["pings"]["thresholds"]),
    )


def _digests(bundle: Path) -> dict[str, str]:
    """The hashes a team that plays the general in `bundle` logs of it."""
    manifest = (bundle / "manifest.json").read_bytes()
    network = (bundle / json.loads(manifest)["general"]["file"]).read_bytes()
    return {
        "general_sha256": hashlib.sha256(network).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
    }


def _had_general(lines: Sequence[Event]) -> bool:
    return any(
        line.kind in GENERAL_RECORDS or (line.kind == "army_control" and line.mode == "general")
        for line in lines
    )


def _controller_problem(lines: Sequence[Event]) -> str | None:
    modes = [line.mode for line in lines if line.kind == "army_control"]
    if modes != ["general"]:
        return f"the army_control records are {modes}, not one of the general's"
    return None


def _pushes(line: Event) -> bool:
    fields = (line.push_cut,) if line.kind == "general_models" else ()
    if line.kind == "general_decision":
        fields = (line.push_chance, line.push_last, line.push_target, line.push_x, line.push_z)
    return any(value is not None for value in fields)


def _identify(played: Event, folder: Folder | None, report: dict[str, Any]) -> Any:
    """Puts what the team's general was in `report`, with what is wrong with it. The network
    of `folder` when it is the one the team played, to compare its answers."""
    problems = report["problems"]
    for name in ("general_sha256", "manifest_sha256"):
        digest = getattr(played, name)
        if isinstance(digest, str) and SHA256.fullmatch(digest):
            report[name] = digest
        else:
            problems.append(f"the general's {name} is {digest!r}")
    if is_number(played.push_cut) and 0 < played.push_cut < 1:
        report["cut"] = float(played.push_cut)
    else:
        problems.append(f"the general played with the push cut {played.push_cut!r}, not a chance")
    if folder is None:
        return None
    if folder.problem is not None:
        problems.append(f"the general's folder cannot be used: {folder.problem}")
        return None
    if folder.cut is None:
        problems.append("the general's folder has no push, the general played has one")
        return None
    if report["cut"] is not None and np.float32(report["cut"]) != np.float32(folder.cut):
        problems.append(f"played with the push cut {played.push_cut}, the folder has {folder.cut}")
    for name in ("general_sha256", "manifest_sha256"):
        if report[name] != getattr(folder, name):
            problems.append(
                f"played the {name} {report[name]}, the folder's is {getattr(folder, name)}"
            )
    return folder.network if report["general_sha256"] == folder.general_sha256 else None


def _missing_records(
    lines: Sequence[Event],
    played: Event,
    decisions: Sequence[Event],
    grids: Mapping[int, Any],
) -> list[str]:
    """`grids` are the inputs the decisions are compared on: what is not among them is
    missing, whatever its line holds."""
    problems = []
    counts = [line.decisions for line in lines if line.kind == "general_times"]
    # the library counts at the end of the game, and writes nothing when there is nothing
    if len(counts) != 1 and (decisions or counts):
        problems.append(f"{len(counts)} general_times records, not one")
    for count in counts:
        if not is_whole(count) or count != len(decisions):
            problems.append(f"{len(decisions)} decisions recorded, the library counted {count!r}")
    moments = [line.moment for line in decisions if is_frame(line.moment)]
    logged = [line.moment for line in lines if line.kind == "general_inputs"]
    if unusable := [moment for moment in logged if not is_frame(moment)]:
        problems.append(f"{len(unusable)} logged inputs at no frame, the first at {unusable[0]!r}")
    if not isinstance(played.log_inputs, bool):
        problems.append(f"log_inputs is {played.log_inputs!r}: the inputs may be missing")
    elif played.log_inputs:
        absent = [moment for moment in moments if moment not in grids]
        if absent:
            problems.append(
                f"{len(absent)} decisions without their inputs, though the team logs them, "
                f"the first at frame {absent[0]}"
            )
    unanswered = [moment for moment in grids if moment not in moments]
    if unanswered:
        problems.append(
            f"{len(unanswered)} logged inputs without their decision, "
            f"the first at frame {unanswered[0]}"
        )
    if len(set(moments)) < len(moments):
        problems.append("two decisions at one frame")
    if len(grids) < len(logged) - len(unusable):
        problems.append("two logged inputs at one frame")
    return problems


def _unpaired_pings(evaluated: Sequence[Event], decisions: Sequence[Event]) -> list[str]:
    """A pushing general always answers the chances of a ping, and the library evaluates them
    once at every decision, also where it sends none (``team_pings=off``)."""
    moments = Counter(line.moment for line in evaluated if is_frame(line.moment))
    decided = {line.moment for line in decisions if is_frame(line.moment)}
    counts = {
        "general_ping_eval records at no frame": len(evaluated) - moments.total(),
        "decisions with more than one general_ping_eval": sum(
            count > 1 for count in moments.values()
        ),
        "general_ping_eval records without their decision": len(moments.keys() - decided),
        "decisions without their general_ping_eval": len(decided - moments.keys()),
    }
    return [f"{count} {what}" for what, count in counts.items() if count]


def _decision_problem(decision: Event, told: int, cut: float) -> str | None:
    if not is_frame(decision.moment):
        return "the moment is no frame"
    if not isinstance(decision.tick, bool):
        return f"the tick is {decision.tick!r}"
    if problem := classes_problem(decision):
        return problem
    for item in decision.classes:
        if finite_array(_planned(item), (general.CELLS,)) is None:
            return f"the shares of {item['class']} are not a number per cell"
    chance, last, target = decision.push_chance, decision.push_last, decision.push_target
    if not is_number(chance) or not 0 <= chance <= 1:
        return f"the push chance is {chance}"
    if not all(is_whole(cell) and -1 <= cell < general.CELLS for cell in (last, target)):
        return f"the last target is {last} and the target {target}, not two cells"
    if last != told:
        return f"told the last target {last}, the last tick's was {told}"
    if target == general_push.NO_TARGET:
        return None if _place(decision) is None else "a place without a push"
    if chance < cut - TOLERANCE:
        return f"a push at the chance {chance}, below the cut {cut}"
    return "a push without a place" if _place(decision) is None else None


def _compare_answer(
    decision: Event, ping: Event | None, grid: Any, folder: Folder, report: dict[str, Any]
) -> str | None:
    try:
        inputs = decode(grid).reshape(len(general.CHANNELS), general.CELLS)
        on_map = inputs[general.CHANNELS.index("on_map")] > 0
        found = general_push.answer(
            folder.network, inputs, on_map, decision.push_last, cut=folder.cut
        )
    except (TypeError, ValueError) as error:
        return f"the network does not answer the logged inputs: {error}"
    report["compared"] += 1
    apart = abs(found.chance - decision.push_chance)
    report["worst_chance"] = max(report["worst_chance"], apart)
    if apart > TOLERANCE:
        return f"the push chance {decision.push_chance}, the network's file gives {found.chance}"
    if found.target != decision.push_target:
        return f"the target {decision.push_target}, the network's file gives {found.target}"
    for item in decision.classes:
        logged = finite_array(_planned(item), (general.CELLS,))
        shares = found.shares[general.PLACED_CLASSES.index(item["class"]), PLAYED]
        apart = float(np.abs(logged - shares).max())
        report["worst_share"] = max(report["worst_share"], apart)
        if apart > TOLERANCE:
            return f"a share of {item['class']} {apart:.2g} from the network's file"
    if ping is None:
        return None
    report["pings_compared"] += 1
    return _ping_problem(ping, found.ping_logits, on_map, folder.ping_thresholds, report)


def _ping_problem(
    ping: Event,
    logits: np.ndarray,
    on_map: np.ndarray,
    thresholds: Sequence[float],
    report: dict[str, Any],
) -> str | None:
    """What is wrong with the pings the library found at a decision (``Evaluate`` in
    ``ai/native/GeneralPings.h``). Within `TOLERANCE` either of two near chances may win."""
    kinds = len(general.PING_KINDS)
    logged = finite_array(ping.probs, (kinds,))
    cells = ping.cells
    if logged is None or not isinstance(cells, list) or len(cells) != kinds:
        return f"the ping chances {ping.probs!r} at the cells {cells!r}, not one per kind"
    chances = np.where(on_map, 1 / (1 + np.exp(-logits.astype(np.float64))), -1.0)
    best = chances.max(axis=1)
    apart = float(np.abs(logged - best).max())
    report["worst_ping"] = max(report["worst_ping"], apart)
    if apart > TOLERANCE:
        return f"the ping chances {ping.probs}, the network's file gives {best.round(6).tolist()}"
    for kind, cell in enumerate(cells):
        if not is_whole(cell) or not 0 <= cell < general.CELLS:
            return f"a ping at the cell {cell!r}"
        if chances[kind, cell] < best[kind] - TOLERANCE:
            return f"{general.PING_KINDS[kind]} at cell {cell}, not where its chance is highest"
    margins = best - thresholds
    if not ping.ping:
        kind = int(margins.argmax())
        return (
            f"no ping, though {general.PING_KINDS[kind]} passes its threshold"
            if margins[kind] > TOLERANCE
            else None
        )
    if ping.ping not in general.PING_KINDS:
        return f"an unknown ping {ping.ping!r}"
    chosen = general.PING_KINDS.index(ping.ping)
    if margins[chosen] < max(0.0, margins.max()) - TOLERANCE:
        return f"the ping {ping.ping}, which is not the furthest above its threshold"
    if not is_whole(ping.cell) or ping.cell != cells[chosen]:
        return f"the ping {ping.ping} at cell {ping.cell!r}, found best at {cells[chosen]}"
    return None


def _planned(item: Mapping[str, Any]) -> Any:
    """The network's own shares: a random shift of the plan (general_explore) comes after."""
    return item.get("planned", item.get("acted"))


def _place(decision: Event) -> tuple[float, float] | None:
    place = (decision.push_x, decision.push_z)
    return place if all(is_number(value) for value in place) else None
