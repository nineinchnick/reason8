"""The bot's pings to its team in a game, from the records of our library (`reason8.bot.events`).

A ping-enabled general (`ai/native/GeneralPings.h`, `GeneralController.cpp`) evaluates
three learned heads (`need_help`, `enemy_weak`, `enemy_coming`) at each decision moment,
writes `general_ping_eval`, and emits `ping` or `ping_held_back` records under the bot and
team rate limiters. Older logs from the retired fight rule (`Reason8 pings: team <id>: `
text lines and `fight_over` records) are still parsed for backward compatibility.

`count_event` adds one record to a team's counts (`count_line` one line of the engine log)
and `summary` turns them into what `reason8 bot check` reports: whether the team pinged,
its pings by kind, per game minute and in its busiest minute, the pings held back by kind
and by limit, and (for legacy logs) the fights that were over and big. A team that pinged
with the option off is an error.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any

from reason8.bot import engine_log
from reason8.bot.events import Event

KINDS = ("need_help", "held", "lost")
SECOND = 30
MINUTE = 60 * SECOND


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


def count_line(teams: dict[int, dict], team: int, text: str) -> None:
    """Add one line of the pings' engine log about `team` to its counts, as the record
    `reason8.bot.engine_log` makes of it."""
    if (event := engine_log.pings(team, text)) is not None:
        count_event(teams, event)


def count_event(teams: dict[int, dict], event: Event) -> None:
    """Add one record of the pings to its team's counts."""
    counts = teams.setdefault(event.team, new_counts())
    if event.kind == "pings_state":
        counts["state"] = event.text
        counts["on"] = bool(event.on)
    elif event.kind == "ping":
        counts["pings"].append({"frame": event.frame, "kind": event.ping})
        counts["last_frame"] = max(counts["last_frame"], event.frame)
    elif event.kind == "ping_held_back":
        counts["held_back"].append({"frame": event.frame, "kind": event.ping, "limit": event.limit})
        counts["last_frame"] = max(counts["last_frame"], event.frame)
    elif event.kind == "general_ping_eval":
        counts["last_frame"] = max(counts["last_frame"], event.frame)
    elif event.kind == "fight_over":
        counts["fights"] += 1
        counts["big"] += 1 if event.big else 0
        counts["last_frame"] = max(counts["last_frame"], event.frame)
    elif event.kind == "ping_totals":
        counts["totals"] = {
            "pings": dict(event.pings),
            "held_back": dict(event.held_back),
            "fights": event.fights,
            "big": event.big,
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
    seen_kinds = tuple(dict.fromkeys((*KINDS, *sorted(by_kind.keys() | held_kind.keys()))))
    return {
        "on": counts["on"],
        "state": counts["state"],
        "pings": total,
        "pings_by_kind": {kind: by_kind.get(kind, 0) for kind in seen_kinds},
        "pings_per_minute": round(total / minutes, 3) if minutes else None,
        "busiest_minute": max(per_minute.items(), key=lambda item: (item[1], -item[0]))
        if per_minute
        else None,
        "held_back": len(counts["held_back"]),
        "held_back_by_kind": {kind: held_kind.get(kind, 0) for kind in seen_kinds},
        "held_back_by_limit": dict(sorted(held_limit.items())),
        "fights_over": counts["fights"],
        "big_fights": counts["big"],
        "totals": counts["totals"],
    }


def total(summaries: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """The teams' summaries summed."""
    all_kinds = tuple(
        dict.fromkeys(
            (
                *KINDS,
                *(
                    kind
                    for summary_of in summaries.values()
                    for kind in summary_of["pings_by_kind"]
                ),
            )
        )
    )
    found: dict[str, Any] = {
        "teams": len(summaries),
        "teams_on": sum(1 for summary_of in summaries.values() if summary_of["on"]),
        "pings": 0,
        "pings_by_kind": {kind: 0 for kind in all_kinds},
        "held_back": 0,
        "held_back_by_kind": {kind: 0 for kind in all_kinds},
        "fights_over": 0,
        "big_fights": 0,
    }
    for summary_of in summaries.values():
        for name in ("pings", "held_back", "fights_over", "big_fights"):
            found[name] += summary_of[name]
        for kind in all_kinds:
            found["pings_by_kind"][kind] += summary_of["pings_by_kind"].get(kind, 0)
            found["held_back_by_kind"][kind] += summary_of["held_back_by_kind"].get(kind, 0)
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
