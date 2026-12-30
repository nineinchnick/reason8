"""The learned retreat of the army general, checked from the event file: a unit that is hit
goes back when its risk of dying is at or above the cut.

The cut in force has to follow from the AI options and, with the general's folder, from its
manifest. A team that rated hit units has to say at the end how many, and with log_inputs on
to have logged each of them. With the folder, its trees are evaluated again on every logged
row, and the risk has to be the library's. Worker scores have their own models, cuts and
totals. Only the live task reports actual dispatches and returns to work.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reason8.army.general_export import verify_retreat_bundle
from reason8.army.retreat_trees import INPUTS, WORKER_MODELS, WORKER_ROLES, risks
from reason8.bot.events import Event, same_value
from reason8.bot.general_decisions import is_frame, is_number, is_whole

#: The library and the trees' file agree on a risk within this. They are the same sums in
#: single precision, so games differ by 1e-7.
TOLERANCE = 1e-4
#: The library compares the whole single-precision numbers and logs them rounded.
ROUNDING = 1e-6
NO_RETREAT = "it has no learned retreat, the general played has one"


@dataclass(frozen=True, kw_only=True)
class Folder:
    """The retreat of the general's folder a game is checked against."""

    problem: str | None = None  # why it cannot be used
    cut: float | None = None
    trees: Mapping[str, Any] | None = None
    worker_cuts: dict | None = None
    manifest_sha256: str | None = None


def compare_game(
    lines_by_team: Mapping[int, Sequence[Event]], bundle: Path | None = None
) -> dict[int, dict[str, Any]]:
    """`compare_team` for every team whose general knows the learned retreat."""
    folder = load_folder(bundle) if bundle else None
    return {
        team: compare_team(lines, folder)
        for team, lines in lines_by_team.items()
        if _knows_the_retreat(lines, folder)
    }


def errors(reports: Mapping[int, dict[str, Any]]) -> list[str]:
    """What a game's check fails on, from its `compare_game`."""
    return [
        f"general_retreat of team {team}: {len(problems)} problems, the first: {problems[0]}"
        for team, report in reports.items()
        if (problems := report["problems"])
    ]


def compare_team(lines: Sequence[Event], folder: Folder | None = None) -> dict[str, Any]:
    report, _ = compare_team_with_worker_rows(lines, folder)
    return report


def compare_team_with_worker_rows(
    lines: Sequence[Event], folder: Folder | None = None
) -> tuple[dict[str, Any], list[tuple[Event, Event]]]:
    models = [line for line in lines if line.kind == "general_models"]
    rated = [line for line in lines if line.kind == "general_retreat_inputs"]
    totals = [line for line in lines if line.kind == "general_retreats"]
    report = {
        "cut": None,
        "cut_source": None,
        "rated": len(rated),
        "at_or_above_the_cut": None,
        "evaluated": 0,
        "worst_risk": None,
        "problems": [],
    }
    problems = report["problems"]
    if len(models) != 1:
        problems.append(f"{len(models)} general_models records, not one: which cut was played?")
        return report, []
    played = models[0]
    report["cut"], report["cut_source"] = played.retreat_cut, played.retreat_cut_source
    if problem := _cut_in_force(lines, played, folder):
        problems.append(problem)
    try:
        workers = worker_rows(lines, played, folder)
        modes = [line.mode for line in lines if line.kind == "worker_retreat_mode"]
        if modes:
            report["worker_retreat_mode"] = modes[0]
            report["worker_retreat"] = dict(
                Counter(line.stage for line in lines if line.kind == "worker_retreat")
            )
    except ValueError as error:
        problems.append(str(error))
        workers = []
    if workers:
        report["workers"] = _compare_workers(workers, folder, problems)
    if played.retreat_cut_source == "off":
        if rated or totals:
            problems.append("units were rated for a retreat that is off")
        return report, workers
    if folder is not None and folder.problem is not None:
        problems.append(f"the general's folder cannot be used: {folder.problem}")
    if unusable := [problem for line in rated if (problem := _row_problem(line))]:
        problems.append(f"{len(unusable)} rated units cannot be read, the first: {unusable[0]}")
    elif len({(line.unit, line.moment) for line in rated}) < len(rated):
        problems.append("a unit was rated twice at one frame")
    elif is_cut(played.retreat_cut):
        report["at_or_above_the_cut"] = sum(
            line.risk >= played.retreat_cut - ROUNDING for line in rated
        )
    problems.extend(_total_problems(totals, played, report))
    if rated and not unusable and folder is not None and folder.trees is not None:
        problems.extend(_compare_risks(rated, folder.trees, report))
    return report, workers


def _knows_the_retreat(lines: Sequence[Event], folder: Folder | None) -> bool:
    """Whether anything tells that the team's general knows the learned retreat, so that a
    cut missing from its log is an error. One from before knows no such option, rates no
    unit and has no trees in its folder."""
    models = [line for line in lines if line.kind == "general_models"]
    rated = any(
        line.kind in ("general_retreat_inputs", "general_retreats")
        or line.kind.startswith("worker_retreat")
        for line in lines
    )
    options = [line.options for line in lines if line.kind == "start"]
    asked = any(isinstance(known, Mapping) and "general_retreat" in known for known in options)
    has_trees = folder is not None and folder.problem != NO_RETREAT
    return rated or (bool(models) and (asked or has_trees)) or any(map(_names_a_cut, models))


def _names_a_cut(played: Event) -> bool:
    return played.retreat_cut is not None or played.retreat_cut_source is not None


def load_folder(bundle: Path) -> Folder:
    try:
        manifest = (bundle / "manifest.json").read_bytes()
        entry = json.loads(manifest).get("retreat")
        if entry is None:
            return Folder(problem=NO_RETREAT)
        if entry["inputs"] != list(INPUTS):
            return Folder(problem="its trees read other inputs than the library builds")
        if not is_cut(entry["cut"]):
            return Folder(problem=f"its manifest gives the cut {entry['cut']!r}")
        content = (bundle / entry["trees"]["file"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != entry["trees"]["sha256"]:
            return Folder(problem="its trees are not the ones its manifest names")
        trees = json.loads(content)
        risks(trees, np.zeros((1, len(INPUTS))))
        if "workers" in entry or "workers" in trees or "units" in entry:
            verify_retreat_bundle(bundle)
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError) as error:
        return Folder(problem=f"{type(error).__name__}: {error}")
    return Folder(
        cut=entry["cut"],
        trees=trees,
        worker_cuts=entry.get("workers", {}).get("cuts"),
        manifest_sha256=hashlib.sha256(manifest).hexdigest(),
    )


def worker_cuts(mode: object, cuts: object, expected: dict | None) -> dict:
    if mode not in ("live", "shadow") or not valid_cuts(cuts):
        raise ValueError(f"invalid worker retreat mode {mode!r} or cuts {cuts!r}")
    if expected is not None and (
        not valid_cuts(expected)
        or cuts.keys() != expected.keys()
        or any(np.float32(value) != np.float32(expected[role]) for role, value in cuts.items())
    ):
        raise ValueError(f"worker retreat cuts {cuts!r} differ from manifest {expected!r}")
    return cuts


def valid_cuts(cuts: object) -> bool:
    return (
        isinstance(cuts, dict)
        and cuts.keys() <= WORKER_MODELS.keys()
        and all(is_cut(value) and np.float32(value) > 0 for value in cuts.values())
    )


def worker_rows(
    lines: Sequence[Event], played: Event, folder: Folder | None
) -> list[tuple[Event, Event]]:
    if any(line.kind == "notice" and line.code == "worker_retreat_invalid" for line in lines):
        raise ValueError("invalid worker retreat bundle")
    records = [line for line in lines if line.kind.startswith("worker_retreat")]
    if records or (folder and folder.worker_cuts is not None):
        options = next((line.options for line in lines if line.kind == "start"), None)
        if isinstance(options, Mapping) and "log_inputs" in options:
            if played.log_inputs is not (options["log_inputs"] == "on"):
                raise ValueError("worker retreat input logging differs from the start")
    no_policy = any(line.kind == "notice" and line.code == "no_model" for line in lines)
    active = played.retreat_cut_source != "off" and (played.log_inputs is True or not no_policy)
    expected = folder.worker_cuts if folder and active else None
    if not records and expected is None:
        return []
    if not active or (folder and expected is None):
        raise ValueError("unexpected worker retreat scores or settings")
    modes = [line for line in records if line.kind == "worker_retreat_mode"]
    if len(modes) != 1:
        raise ValueError(f"{len(modes)} worker_retreat_mode records, expected one")
    cuts = worker_cuts(modes[0].mode, modes[0].cuts, expected)
    live = modes[0].mode == "live"
    if (live and no_policy) or (not live and played.log_inputs is not True):
        raise ValueError("worker retreat mode disagrees with policy or input logging")
    if folder and played.manifest_sha256 != folder.manifest_sha256:
        raise ValueError("worker retreat manifest differs from the general played")
    totals = [line.rated for line in records if line.kind == "worker_retreat_totals"]
    inputs, scores = {}, {}
    for line in records:
        if line.kind not in ("worker_retreat_inputs", "worker_retreat_score"):
            continue
        if not (
            is_frame(line.moment)
            and line.moment % 15 == 0
            and line.frame == line.moment + 1
            and is_frame(line.life)
            and line.life <= line.moment
            and is_frame(line.unit)
            and isinstance(line.role, str)
            and line.role in cuts
        ):
            raise ValueError(f"invalid {line.kind} at frame {line.frame}")
        key = line.unit, line.moment
        target = inputs if line.kind == "worker_retreat_inputs" else scores
        if key in target:
            raise ValueError(f"duplicate {line.kind} for {key}")
        target[key] = line
    if (
        len(totals) != 1
        or not is_whole(totals[0])
        or totals[0] < 0
        or (totals[0] != len(scores) if played.log_inputs else bool(scores))
        or scores.keys() != inputs.keys()
    ):
        raise ValueError(
            f"worker retreat logged {len(inputs)} inputs, {len(scores)} scores, totals {totals}"
        )
    pairs = []
    for key, row in inputs.items():
        score = scores[key]
        if (row.life, row.role) != (score.life, score.role) or not (
            isinstance(row.inputs, list)
            and len(row.inputs) == len(INPUTS)
            and all(value is None or is_number(value) for value in row.inputs)
            and row.inputs[-1] == 7 + WORKER_ROLES.index(row.role)
            and is_number(score.risk)
            and 0 <= score.risk <= 1
            and is_cut(score.cut)
            and np.float32(score.cut) == np.float32(cuts[row.role])
            and score.would_retreat is bool(np.float32(score.risk) >= np.float32(score.cut))
        ):
            raise ValueError(f"inconsistent worker retreat inputs or score for {key}")
        pairs.append((row, score))
    _check_moves(records, cuts, live=live, scores=scores if played.log_inputs else None)
    return pairs


def _check_moves(records, cuts, *, live: bool, scores) -> None:
    active, sent, released = set(), set(), set()
    for line in records:
        if line.kind != "worker_retreat":
            continue
        if not (
            live
            and is_frame(line.frame)
            and is_frame(line.unit)
            and is_frame(line.life)
            and line.life <= line.frame
            and isinstance(line.role, str)
            and line.role in cuts
        ):
            raise ValueError(f"invalid worker retreat at frame {line.frame}")
        key = line.unit, line.life, line.role
        match line.stage:
            case "disarmed":
                continue
            case "trigger" if key not in active:
                if scores is not None:
                    score = scores.get((line.unit, line.frame - 1))
                    if not score or not score.would_retreat or (score.life, score.role) != key[1:]:
                        raise ValueError(f"worker retreat without warning for {key}")
                active.add(key)
                released.discard(key)
            case "sent" if key in active:
                sent.add(key)
            case "moved" | "arrival" | "retry" if key in sent:
                continue
            case "unreachable" if key in active and key not in sent:
                active.remove(key)
            case "clear" | "failed" if key in sent:
                active.remove(key)
                sent.remove(key)
                released.add(key)
            case "lost" | "hand_back" | "rejected" if key in active:
                active.remove(key)
                sent.discard(key)
                if line.stage == "lost":
                    released.discard(key)
                else:
                    released.add(key)
            case "work" if key in released and key not in active:
                released.remove(key)
            case _:
                raise ValueError(f"unexpected worker retreat stage {line.stage!r} for {key}")


def _compare_workers(pairs, folder: Folder | None, problems: list[str]) -> dict:
    report = {}
    for role, model in WORKER_MODELS.items():
        selected = [(row, score) for row, score in pairs if row.role == role]
        if not selected:
            continue
        report[role] = {"rated": len(selected), "evaluated": 0}
        if not folder or not folder.trees:
            continue
        rows, scores = zip(*selected, strict=True)
        evaluated = risks(
            folder.trees["workers"][model], np.array([row.inputs for row in rows], dtype=np.float32)
        )
        worst = float(np.max(np.abs(evaluated - [score.risk for score in scores])))
        report[role].update(evaluated=len(rows), worst_risk=worst)
        if not worst <= TOLERANCE:
            problems.append(f"{role} worker risk differs from {model} by {worst}")
        for score, risk in zip(scores, evaluated, strict=True):
            if score.would_retreat != (np.float32(risk) >= np.float32(score.cut)):
                problems.append(
                    f"{role} cut disagreement unit {score.unit} life {score.life} at {score.moment}"
                )
    return report


def _cut_in_force(lines: Sequence[Event], played: Event, folder: Folder | None) -> str | None:
    cut, source = played.retreat_cut, played.retreat_cut_source
    started = next((line for line in lines if line.kind == "start"), None)
    if started is not None and isinstance(started.options, Mapping):
        retreat = started.options.get("general_retreat") or "learned"
        asked = str(started.options.get("general_retreat_cut") or "")
    else:  # a log from before teams wrote their options: the cut follows from its source
        retreat = "off" if source == "off" else "learned"
        asked = str(cut) if source == "option" else ""
    manifest_cut = folder.cut if folder is not None and folder.cut is not None else cut
    return cut_problem(cut, source, retreat=retreat, asked=asked, manifest_cut=manifest_cut)


def _row_problem(line: Event) -> str | None:
    """A missing input is one the library knew nothing of. A missing risk is not a number,
    which no cut sends back."""
    if not is_frame(line.moment) or not is_whole(line.unit):
        return f"unit {line.unit!r} at {line.moment!r}"
    where = f"unit {line.unit} at frame {line.moment}"
    if not is_number(line.risk) or not 0 <= line.risk <= 1:
        return f"{where} has the risk {line.risk!r}"
    if not isinstance(line.inputs, list) or len(line.inputs) != len(INPUTS):
        return f"{where} has not {len(INPUTS)} inputs"
    if not all(value is None or is_number(value) for value in line.inputs):
        return f"{where} has an input that is no number"
    return None


def _total_problems(totals: Sequence[Event], played: Event, report: Mapping[str, Any]) -> list[str]:
    if len(totals) != 1:
        return [f"{len(totals)} general_retreats records, not one: did the AI end cleanly?"]
    total = totals[0]
    problems = []
    if not is_cut(total.cut) or not same_value(total.cut, played.retreat_cut):
        problems.append(f"ended with the cut {total.cut!r}, began with {played.retreat_cut!r}")
    counts = (total.started, total.rated)
    if not all(is_whole(count) for count in counts) or not 0 <= total.started <= total.rated:
        problems.append(f"the totals are {total.rated!r} rated and {total.started!r} sent back")
        return problems
    if not isinstance(played.log_inputs, bool):
        problems.append(f"log_inputs is {played.log_inputs!r}: the rated units may be missing")
    if played.log_inputs is False and not report["rated"]:
        return problems
    if total.rated != report["rated"]:
        problems.append(f"{report['rated']} rated units logged, the library counted {total.rated}")
    due = report["at_or_above_the_cut"]
    if due is not None and total.started > due:
        problems.append(f"{total.started} units sent back, {due} were at or above the cut")
    return problems


def _compare_risks(
    rated: Sequence[Event], trees: Mapping[str, Any], report: dict[str, Any]
) -> list[str]:
    rows = np.array([line.inputs for line in rated], dtype=np.float32)  # None becomes NaN
    evaluated = risks(trees, rows)
    apart = np.abs(evaluated - np.array([line.risk for line in rated], dtype=np.float64))
    report["evaluated"] = len(rated)
    report["worst_risk"] = float(apart.max())
    wrong = np.flatnonzero(~(apart <= TOLERANCE))
    if not len(wrong):
        return []
    first = rated[wrong[0]]
    return [
        f"{len(wrong)} risks are not the trees', the first of unit {first.unit} at frame "
        f"{first.moment}: {first.risk}, the trees' file gives {evaluated[wrong[0]]:.6f}"
    ]


def cut_problem(
    cut: object,
    source: object,
    *,
    retreat: str | None,
    asked: str,
    manifest_cut: float | None,
) -> str | None:
    """What is wrong with the `cut` a team logged and the `source` it names, None when they
    follow from what the game asked for: the AI options general_retreat (`retreat`) and
    general_retreat_cut (`asked`, empty for the cut of the general's manifest)."""
    if retreat == "off":
        effective = source == "off" and type(cut) in (int, float) and cut == 0
    elif asked:
        effective = source == "option" and is_cut(cut) and same_value(cut, asked)
    else:
        effective = source == "manifest" and is_cut(cut) and same_value(cut, manifest_cut)
    if effective:
        return None
    return (
        f"retreat cut {cut!r} from {source!r}, with general_retreat={retreat}, "
        f"general_retreat_cut={asked!r} and the manifest's {manifest_cut!r}"
    )


def is_cut(value: object) -> bool:
    """Whether the library takes `value` as a retreat cut (``ai/native/RetreatOrders.h``)."""
    return type(value) in (int, float) and 0 < value <= 1
