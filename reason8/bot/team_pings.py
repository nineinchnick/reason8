"""The bot's pings to its team in a game, from the lines our library logs.

The library marks big fights on the map for the bot's allies (``ai/native/TeamPings.h``,
``ArmyAnswers.cpp``) and logs, with the prefix ``Reason8 pings: team <id>: ``::

    on: the markers are the AI's host's, a spectator, and only spectators see them
    frame 9030: fight 20 of threat 12 front over after 41 s: enemy seen 2310 at most (own
        army 800 then), now 0 against 650; lost 1540 (2 structures), enemy lost 3900; big
    frame 9030: held "Bot: Held here" at 2350 4120 for fight 20 of threat 12 front, 71 s after
        it began: ...
    frame 9400: held back lost (same_fight) at 2400 4100 for fight 21 of threat 13 economy,
        ...
    frame 9600: held back need_help for fight 22 of threat 14 away (bot_gap)

A fight is the part of a threat in one place and one stretch of time.
    totals: pings need_help=1 held=1 lost=0; held back need_help=1 held=0 lost=1; fights
        over 31, big 4

`count_line` adds one line to a team's counts and `summary` turns them into what
`reason8 bot check` reports: whether the team pinged, its pings by kind, per game minute
and in its busiest minute, the pings the rule wanted and the limits held back, by kind and
by limit, and the fights that were over and big. A team that pinged with the option off is
an error.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from typing import Any

KINDS = ("need_help", "held", "lost")
SECOND = 30
MINUTE = 60 * SECOND

PINGED = re.compile(r'frame (\d+): (need_help|held|lost) "[^"]*" at (\S+) (\S+) for fight (\d+)')
HELD_BACK = re.compile(
    r"frame (\d+): held back (need_help|held|lost)"
    r"(?: \((\w+)\)| for fight \d+ of threat \d+ \w+ \((\w+)\))"
)
OVER = re.compile(r"frame (\d+): fight (\d+) of threat (\d+) (\w+) over after .*?(; big)?$")
TOTALS = re.compile(r"totals: pings (.*); held back (.*); fights over (\d+), big (\d+)")


def new_counts() -> dict[str, Any]:
    return {
        "state": None,
        "on": None,
        "pings": [],
        "held_back": [],
        "fights": 0,
        "big": 0,
        "last_frame": 0,
        "totals": None,
    }


def _pairs(text: str) -> dict[str, int]:
    return {name: int(value) for name, value in (item.split("=") for item in text.split())}


def count_line(teams: dict[int, dict], team: int, text: str) -> None:
    """Add one line of the pings' log about `team` to its counts."""
    counts = teams.setdefault(team, new_counts())
    if text.startswith(("on:", "off")):
        counts["state"] = text
        counts["on"] = text.startswith("on:")
    elif match := PINGED.match(text):
        frame = int(match.group(1))
        counts["pings"].append({"frame": frame, "kind": match.group(2)})
        counts["last_frame"] = max(counts["last_frame"], frame)
    elif match := HELD_BACK.match(text):
        frame = int(match.group(1))
        counts["held_back"].append(
            {"frame": frame, "kind": match.group(2), "limit": match.group(3) or match.group(4)}
        )
        counts["last_frame"] = max(counts["last_frame"], frame)
    elif match := OVER.match(text):
        counts["fights"] += 1
        counts["big"] += 1 if match.group(5) else 0
        counts["last_frame"] = max(counts["last_frame"], int(match.group(1)))
    elif match := TOTALS.match(text):
        counts["totals"] = {
            "pings": _pairs(match.group(1)),
            "held_back": _pairs(match.group(2)),
            "fights": int(match.group(3)),
            "big": int(match.group(4)),
        }


def summary(counts: Mapping[str, Any], game_minutes: float | None = None) -> dict[str, Any]:
    """What one team pinged (module docs). `game_minutes` is how long the game ran; without
    it, until the last line of the team's pings."""
    by_kind = Counter(ping["kind"] for ping in counts["pings"])
    held_kind = Counter(held["kind"] for held in counts["held_back"])
    held_limit = Counter(held["limit"] for held in counts["held_back"])
    per_minute = Counter(ping["frame"] // MINUTE for ping in counts["pings"])
    minutes = game_minutes if game_minutes else counts["last_frame"] / MINUTE
    total = len(counts["pings"])
    return {
        "on": counts["on"],
        "state": counts["state"],
        "pings": total,
        "pings_by_kind": {kind: by_kind.get(kind, 0) for kind in KINDS},
        "pings_per_minute": round(total / minutes, 3) if minutes else None,
        "busiest_minute": max(per_minute.items(), key=lambda item: (item[1], -item[0]))
        if per_minute
        else None,
        "held_back": len(counts["held_back"]),
        "held_back_by_kind": {kind: held_kind.get(kind, 0) for kind in KINDS},
        "held_back_by_limit": dict(sorted(held_limit.items())),
        "fights_over": counts["fights"],
        "big_fights": counts["big"],
        "totals": counts["totals"],
    }


def total(summaries: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """The teams' summaries summed."""
    found: dict[str, Any] = {
        "teams": len(summaries),
        "teams_on": sum(1 for summary_of in summaries.values() if summary_of["on"]),
        "pings": 0,
        "pings_by_kind": {kind: 0 for kind in KINDS},
        "held_back": 0,
        "held_back_by_kind": {kind: 0 for kind in KINDS},
        "fights_over": 0,
        "big_fights": 0,
    }
    for summary_of in summaries.values():
        for name in ("pings", "held_back", "fights_over", "big_fights"):
            found[name] += summary_of[name]
        for kind in KINDS:
            found["pings_by_kind"][kind] += summary_of["pings_by_kind"][kind]
            found["held_back_by_kind"][kind] += summary_of["held_back_by_kind"][kind]
    return found


def problems(team: int, summary_of: Mapping[str, Any]) -> list[str]:
    """What is wrong with a team's pings: pings with the option off, or totals that do not
    match the lines."""
    found = []
    if summary_of["on"] is False and summary_of["pings"]:
        found.append(f"pings of team {team}: {summary_of['pings']} pings while off")
    totals = summary_of["totals"]
    if totals is not None and sum(totals["pings"].values()) != summary_of["pings"]:
        found.append(
            f"pings of team {team}: the totals say {sum(totals['pings'].values())} pings, "
            f"the log has {summary_of['pings']}"
        )
    return found
