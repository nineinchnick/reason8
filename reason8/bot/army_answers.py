"""What the army model did in a game, from the lines our library logs.

With an army model in its folder (`reason8 bot build --army-model`) the library answers
threats to each team (``ai/native/ArmyAnswers.cpp``) and logs, with the prefix
``Reason8 army: team <id>: ``::

    model army_v2 (the army model) from reason8/army.r8army: ...
    frame 3600: threat 4 front begins at frame 3590 at 2350 4120; reaction 4.7 s
    frame 3600: moment of 2 threats (4/0,3/0): gesture 0 decided send (send 0.31
        pull_back 0.02 ...) for threat 4 in 0.4 ms
    frame 3600: moment: inputs at ...
    frame 3741: threat 4 front (with 3): sends 6 units (101,102,...) to 2400 4100 by move,
        decided at frame 3600, 151 frames after the threat began
    frame 3600: moment of 2 threats (4/0,3/0): gesture 1 decided none (...) in 0.3 ms
    frame 7200: threat 3 economy: hands over 6 units to threat 4 (the threat closed, ...)
    frame 7300: threat 4 front: hands back 6 units (the threat closed)
    frame 9000: threat 4 front over: 9 decisions, 2 answers
    totals: threats sighted=3 ...; moments 40 (12 sooner for an event; 9 answering
        groups' events); gestures send=12 ...; units from another answer 3, handed over 6;
        units taken 40, handed back 35, gone 5, taken back by BARb 0, held at the end 0;
        ...

At each moment the model decides gestures for all open threats together, threats whose
latest events lie close joined into one (``4/0,3/0``: threats 4 and 3 joined as the first);
a gesture answers the joined threat, its units held by the member with the latest event
(``with 3``: the others joined to it).

`count_line` adds one line to a team's counts and `summary` turns them into what
`reason8 bot check` reports: threats seen by kind, decisions and answers by kind, units
sent, the time from a threat's first event to its first answer, the share of threats
answered and of those pulled back, units handed back, and any unit never returned.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Mapping
from typing import Any

KINDS = ("sighted", "massing", "economy", "front", "away", "commander")
ANSWERS = ("send", "pull_back", "in_place", "other", "none")
SECOND = 30

BEGINS = re.compile(
    r"frame (\d+): threat (\d+) (\w+) begins at frame (\d+) at (\S+) (\S+); reaction (\S+) s"
)
DECIDED = re.compile(
    r"frame (\d+): moment of (\d+) threats \(([^)]*)\): gesture (\d+) decided (\w+) \((.*)\)"
    r"(?: for threat (\d+))? in (\S+) ms"
)
GIVEN = re.compile(
    r"frame (\d+): threat (\d+) (\w+)(?: \(with ([\d,]+)\))?: (sends|pulls back|moves in place) "
    r"(\d+) units \(([\d,]*)\) to (\S+) (\S+) by (move|attack-move), decided at frame (\d+), "
    r"(\d+) frames after"
)
HANDED_OVER = re.compile(r"frame (\d+): threat (\d+) (\w+): hands over (\d+) units")
PASSED = re.compile(r"units from another answer (\d+), handed over (\d+)")
BY_EVENT = re.compile(r"moments \d+ \((\d+) sooner for an event; (\d+) answering groups' events\)")
HANDED_BACK = re.compile(r"frame (\d+): threat (\d+) (\w+): hands back (\d+) units \(([^)]*)\)")
TOTALS = re.compile(
    r"totals: .*units taken (\d+), handed back (\d+), gone (\d+), taken back by BARb (\d+), "
    r"held at the end (\d+)"
)
LOADED = re.compile(r"model (\S+) \(the army model\)")
VERBS = {"sends": "send", "pulls back": "pull_back", "moves in place": "in_place"}


def new_counts() -> dict[str, Any]:
    return {
        "model": None,
        "off": None,
        "threats": {},  # by id: kind, first frame, reaction
        "decisions": [],
        "given": [],
        "handed_back": 0,
        "handed_over": 0,
        "moments": set(),
        "passed": None,
        "by_event": None,
        "group_events": None,
        "totals": None,
        "decision_ms": [],
    }


def count_line(teams: dict[int, dict], team: int, text: str) -> None:
    """Add one line of the army's log about `team` to its counts."""
    counts = teams.setdefault(team, new_counts())
    if match := LOADED.match(text):
        counts["model"] = match.group(1)
    elif text.startswith(("off ", "no army model", "cannot read")):
        counts["off"] = text
    elif match := BEGINS.match(text):
        counts["threats"][int(match.group(2))] = {
            "kind": match.group(3),
            "frame": int(match.group(4)),
            "reaction_s": float(match.group(7)),
        }
    elif match := DECIDED.match(text):
        counts["moments"].add(int(match.group(1)))
        counts["decisions"].append(
            {
                "frame": int(match.group(1)),
                "open": int(match.group(2)),
                "position": int(match.group(4)),
                "answer": match.group(5),
                "threat": int(match.group(7)) if match.group(7) else None,
            }
        )
        counts["decision_ms"].append(float(match.group(8)))
    elif match := GIVEN.match(text):
        lead = int(match.group(2))
        members = [lead] + [int(item) for item in (match.group(4) or "").split(",") if item]
        counts["given"].append(
            {
                "frame": int(match.group(1)),
                "threat": lead,
                "members": members,
                "kind": match.group(3),
                "answer": VERBS[match.group(5)],
                "units": int(match.group(6)),
                "command": match.group(10),
                "after_frames": int(match.group(12)),
            }
        )
    elif match := HANDED_BACK.match(text):
        counts["handed_back"] += int(match.group(4))
    elif match := HANDED_OVER.match(text):
        counts["handed_over"] += int(match.group(4))
    elif match := TOTALS.search(text):
        if passed := PASSED.search(text):
            counts["passed"] = int(passed.group(1))
        if by_event := BY_EVENT.search(text):
            counts["by_event"] = int(by_event.group(1))
            counts["group_events"] = int(by_event.group(2))
        taken, back, gone, by_barb, held = (int(match.group(index)) for index in range(1, 6))
        counts["totals"] = {
            "taken": taken,
            "handed_back": back,
            "gone": gone,
            "taken_back_by_barb": by_barb,
            "held_at_the_end": held,
        }


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def summary(counts: Mapping[str, Any]) -> dict[str, Any]:
    """What the army model did for one team (module docs)."""
    threats = counts["threats"]
    by_kind = {kind: 0 for kind in KINDS}
    for threat in threats.values():
        by_kind[threat["kind"]] = by_kind.get(threat["kind"], 0) + 1
    decided = {answer: 0 for answer in ANSWERS}
    for decision in counts["decisions"]:
        decided[decision["answer"]] += 1
    answers_by_kind: dict[str, dict[str, int]] = {}
    first_answer: dict[int, int] = {}
    first_send: dict[int, int] = {}
    pulled_back: set[int] = set()
    for given in counts["given"]:
        kind = answers_by_kind.setdefault(given["kind"], {"send": 0, "pull_back": 0, "in_place": 0})
        kind[given["answer"]] += 1
        # a gesture answers every threat joined into the one it answers
        for threat in given.get("members", [given["threat"]]):
            began = threats.get(threat, {}).get("frame")
            after = given["after_frames"] if began is None else given["frame"] - began
            first_answer.setdefault(threat, after)
            if given["answer"] == "send":
                first_send.setdefault(threat, after)
            elif given["answer"] == "pull_back" and threat in first_send:
                pulled_back.add(threat)
    sent_units = sum(given["units"] for given in counts["given"] if given["answer"] == "send")
    totals = counts["totals"]
    never_returned = None
    if totals is not None:
        never_returned = (
            totals["taken"] - totals["handed_back"] - totals["gone"] - totals["taken_back_by_barb"]
        )
    times = sorted(frames / SECOND for frames in first_answer.values())
    send_times = sorted(frames / SECOND for frames in first_send.values())
    return {
        "model": counts["model"],
        "off": counts["off"],
        "threats": len(threats),
        "threats_by_kind": by_kind,
        "decisions": len(counts["decisions"]),
        "decided": decided,
        "answers_by_kind": answers_by_kind,
        "units_sent": sent_units,
        "threats_answered": len(first_answer),
        "threats_with_a_send": len(first_send),
        "share_with_a_send": _share(len(first_send), len(threats)),
        "first_answer_median_s": round(statistics.median(times), 1) if times else None,
        "first_send_median_s": round(statistics.median(send_times), 1) if send_times else None,
        "pulled_back": len(pulled_back),
        "share_pulled_back": _share(len(pulled_back), len(first_send)),
        "units_handed_back": counts["handed_back"],
        "units_handed_over": counts["handed_over"],
        "moments": len(counts["moments"]),
        "gestures": sum(
            1 for decision in counts["decisions"] if decision["answer"] in VERBS.values()
        ),
        "units_from_another_answer": counts["passed"],
        "moments_sooner_for_an_event": counts["by_event"],
        "answering_group_events": counts["group_events"],
        "totals": totals,
        "never_returned": never_returned,
        "decision_ms_mean": round(statistics.fmean(counts["decision_ms"]), 3)
        if counts["decision_ms"]
        else None,
    }


def total(summaries: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """The teams' summaries summed: threats, decisions and units, and the shares over every
    team's threats."""
    found: dict[str, Any] = {
        "teams": len(summaries),
        "threats": 0,
        "threats_by_kind": {kind: 0 for kind in KINDS},
        "decided": {answer: 0 for answer in ANSWERS},
        "units_sent": 0,
        "threats_with_a_send": 0,
        "pulled_back": 0,
        "units_handed_back": 0,
        "units_handed_over": 0,
        "moments": 0,
        "gestures": 0,
        "units_from_another_answer": 0,
        "moments_sooner_for_an_event": 0,
        "answering_group_events": 0,
        "never_returned": 0,
    }
    for summary_of in summaries.values():
        found["threats"] += summary_of["threats"]
        for kind, count in summary_of["threats_by_kind"].items():
            found["threats_by_kind"][kind] = found["threats_by_kind"].get(kind, 0) + count
        for answer, count in summary_of["decided"].items():
            found["decided"][answer] += count
        for name in (
            "units_sent",
            "threats_with_a_send",
            "pulled_back",
            "units_handed_back",
            "units_handed_over",
            "moments",
            "gestures",
        ):
            found[name] += summary_of[name]
        found["units_from_another_answer"] += summary_of["units_from_another_answer"] or 0
        found["moments_sooner_for_an_event"] += summary_of["moments_sooner_for_an_event"] or 0
        found["answering_group_events"] += summary_of["answering_group_events"] or 0
        found["never_returned"] += summary_of["never_returned"] or 0
    found["share_with_a_send"] = _share(found["threats_with_a_send"], found["threats"])
    found["share_pulled_back"] = _share(found["pulled_back"], found["threats_with_a_send"])
    return found
