"""The action budget of ADR 0004, and how a run kept to it.

The bot's actions are counted the way a player's are (`reason8.analysis.apm.ActionCounter`):
one for each kind of order in a frame, and a command counts only if one of its units got no
command in the 7 frames before. Upkeep that people leave to widgets
(`reason8.analysis.apm.is_upkeep`) and orders to a unit still being built are no actions. A
skill band allows at most so many actions in any 1, 10 and 60 seconds (fewer in the first two
minutes) and in any 5 minutes. `ai/native/Budget.h` keeps the same table for the 30-40 band,
the one Reason8 and BARbLimited play. A saved game is checked against the caps it was played
under, which the governor's log names by their revision (`BANDS_BY_REVISION`).

`replay_problems` compares the governor's count with the replay's, within what the replay's
later frames explain, and `mode_problems` its mode with the one a run was meant to play.

`windows_kept` checks a list of action frames against a band; `governor_log` reads what the
command governor of our BARb library logged in a game (``Reason8 governor: team N: ...``).
"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from reason8.bot import engine_log
from reason8.bot.events import GOVERNOR_COUNTERS, Event, is_whole

FRAMES_PER_SECOND = 30
FRAMES_PER_MINUTE = 60 * FRAMES_PER_SECOND
FIRST_MINUTES_FRAMES = 2 * FRAMES_PER_MINUTE
#: The band the bot plays (ADR 0004).
DEFAULT_BAND = "30-40"
#: The modes the governor logs; it plays an unknown ``command_budget`` as ``off``.
GOVERNOR_MODES = ("off", "count", "defer")
#: The caps and the counting the governor plays under (``BUDGET_REVISION`` of
#: `ai/native/Budget.h`). Logs that name no revision are of the first.
LEGACY_REVISION = 1
REVISION = 2
#: How far the actions counted from the replay may be from the governor's own count: the
#: larger of a share of them and a number. The replay records a command 12 to 30 frames after
#: the governor sent it, so an action can split in two or two can join. In 784 saved
#: team-games the replay had 3.6% fewer to 9.2% more, at most 52 actions apart.
REPLAY_SHARE = 0.15
REPLAY_ACTIONS = 20


@dataclass(frozen=True)
class Window:
    name: str
    frames: int
    cap: int
    until_frame: int | None = None  # the window applies while it ends before this frame


def band_windows(
    any_second: int, any_10_seconds: int, any_minute: int, first_minutes: int, any_5_minutes: int
) -> tuple[Window, ...]:
    return (
        Window("1 s", FRAMES_PER_SECOND, any_second),
        Window("10 s", 10 * FRAMES_PER_SECOND, any_10_seconds),
        Window("60 s, first 2 min", FRAMES_PER_MINUTE, first_minutes, FIRST_MINUTES_FRAMES),
        Window("60 s", FRAMES_PER_MINUTE, any_minute),
        Window("5 min", 5 * FRAMES_PER_MINUTE, any_5_minutes),
    )


#: ADR 0004's table: any 1 s, any 10 s, any 60 s, any 60 s in the first 2 minutes and any 5
#: minutes.
BANDS = {
    "below 10": band_windows(3, 12, 18, 8, 78),
    "10-20": band_windows(6, 28, 45, 19, 205),
    "20-30": band_windows(6, 32, 58, 22, 273),
    "30-40": band_windows(8, 33, 68, 27, 318),
    "40 and up": band_windows(9, 38, 79, 29, 371),
}
#: The first revision counted upkeep and orders to unfinished units as actions. The governor
#: only ever played the default band.
LEGACY_BANDS = {DEFAULT_BAND: band_windows(14, 60, 90, 40, 250)}
BANDS_BY_REVISION = {LEGACY_REVISION: LEGACY_BANDS, REVISION: BANDS}


def most_in_window(frames: Sequence[int], window: Window) -> tuple[int, int | None]:
    """(most actions in any window of its length, the frame that window ends at).

    `frames` are sorted. A window ending at frame f holds the actions in (f - length, f];
    one with `until_frame` counts only windows ending before it.
    """
    most, at = 0, None
    for index, frame in enumerate(frames):
        if window.until_frame is not None and frame >= window.until_frame:
            break
        count = index + 1 - bisect_right(frames, frame - window.frames)
        if count > most:
            most, at = count, frame
    return most, at


def windows_kept(frames: Iterable[int], band: str = DEFAULT_BAND, revision: int = REVISION) -> dict:
    """For each window of the band: its cap, the most actions in it, and whether it held."""
    ordered = sorted(frames)
    result = {}
    for window in BANDS_BY_REVISION[revision][band]:
        most, at = most_in_window(ordered, window)
        result[window.name] = {"cap": window.cap, "most": most, "at_frame": at}
    result["ok"] = all(row["most"] <= row["cap"] for row in result.values())
    return result


def new_team() -> dict:
    return {
        "mode": None,
        "band": None,
        "revision": LEGACY_REVISION,
        "engine_built_for": None,
        "engine_running": None,
        "minutes": [],
        "frame_lists": [],  # (minute, the frames of its actions)
        "unreadable": [],  # what of the records could not be taken
        "total": None,
        "total_frame": None,
    }


def read_tally(event: Event) -> dict[str, int]:
    tally = {
        name: getattr(event, name) for name in GOVERNOR_COUNTERS if getattr(event, name) is not None
    }
    tally.setdefault("withdrawn", 0)  # Older governors kept orders even after losing a unit.
    tally.setdefault("expired", 0)  # Older governors sent moves past their deadlines.
    return tally


def read_event(teams: dict[int, dict], event: Event) -> None:
    """Add one record of the governor or the library's start to its team."""
    if event.kind not in ("start", "governor_mode", "governor_minute", "governor_total"):
        return
    team = teams.setdefault(event.team, new_team())
    if event.kind == "start":
        team["engine_built_for"], team["engine_running"] = event.built_for, event.engine
    elif event.kind == "governor_mode":
        team["mode"], team["band"] = event.mode, event.band
        if event.revision is not None:
            team["revision"] = event.revision
        if not is_whole(team["revision"]):  # a JSON true or 2.0 would find the caps of 1 or 2
            team["unreadable"].append(f"a budget revision {event.revision!r}, no whole number")
    elif event.kind == "governor_minute":
        read_minute(team, event)
    elif event.kind == "governor_total":
        team["total_frame"] = event.frame
        team["total"] = read_tally(event)


def read_minute(team: dict, event: Event) -> None:
    """Add a minute's tally or action frames. Both are compared with frames, so anything
    but whole numbers is left out and noted: a JSON true would pass as 1."""
    if type(event.minute) is not int or event.minute < 1:
        team["unreadable"].append(f"a minute numbered {event.minute!r}, not from 1 on")
        return
    if event.seen is not None:
        team["minutes"].append({"minute": event.minute, **read_tally(event)})
    frames = event.action_frames
    if frames is None:
        return
    if type(frames) is not list or any(type(frame) is not int for frame in frames):
        team["unreadable"].append(f"minute {event.minute}: action frames not all whole numbers")
        return
    team["frame_lists"].append((event.minute, list(frames)))


def read_line(teams: dict[int, dict], message: str) -> None:
    """Add one log message of the governor or the library (after the AI's prefix)."""
    if (event := engine_log.line_event(message)) is not None:
        read_event(teams, event)


def check_team(team: dict) -> dict:
    """Whether one team's governor kept the budget and lost nothing, from its log lines.

    Every command the AI gave is sent (at once or later), replaced by a newer order to the
    same unit while held (``collapsed``), withdrawn on unit loss, expired, dropped, or still held
    when the game ended. Only a dropped command is lost. The actions it logged are checked
    against the band's windows here, independently of the governor's own count.
    """
    result: dict = {
        "mode": team["mode"],
        "revision": team["revision"],
        "engine_built_for": team["engine_built_for"],
        "engine_running": team["engine_running"],
    }
    problems = list(team["unreadable"])
    built_for, running = team["engine_built_for"], team["engine_running"]
    if built_for is not None and not (running or "").startswith(built_for):
        problems.append(f"library built for engine {built_for}, running in {running}")
    total, mode = team["total"], team["mode"]
    if mode not in GOVERNOR_MODES or mode == "off" or total is None:
        if mode is None:
            problems.append("no governor lines")
        elif mode not in GOVERNOR_MODES:
            problems.append(f"unknown governor mode {mode!r}")
        elif mode != "off" and total is None:
            problems.append("no total line: the AI did not end cleanly")
        result.update({"problems": problems, "ok": not problems})
        return result
    result["total"] = total
    outcomes = ("sent_at_once", "sent_later", "collapsed", "withdrawn", "expired", "dropped")
    sums = {
        name: sum(minute.get(name, 0) for minute in team["minutes"])
        for name in ("seen", *outcomes, "actions")
    }
    accounted = sum(total[name] for name in outcomes) + total["held"]
    if accounted != total["seen"]:
        problems.append(f"{total['seen']} commands seen, {accounted} accounted for")
    if any(sums[name] != total[name] for name in sums):
        problems.append(f"the minutes add up to {sums}, not to the total")
    if total["dropped"]:
        problems.append(f"{total['dropped']} commands dropped")
    action_frames = [frame for _, frames in team["frame_lists"] for frame in frames]
    if len(action_frames) != total["actions"]:
        problems.append(f"{len(action_frames)} action frames logged for {total['actions']} actions")
    problems += minute_problems(team["minutes"], team["frame_lists"])
    if team["mode"] == "defer":
        revision, band = team["revision"], team["band"] or DEFAULT_BAND
        if not is_whole(revision) or revision not in BANDS_BY_REVISION:
            problems.append(f"unknown budget revision {revision}: not checked")
        elif band not in list(BANDS_BY_REVISION[revision]):
            problems.append(f"unknown band {band!r} of budget revision {revision}: not checked")
        else:
            kept = windows_kept(action_frames, band, revision)
            result["windows"] = kept
            if not kept["ok"]:
                problems.append("over the budget")
    result.update({"problems": problems, "ok": not problems})
    return result


def mode_problems(governor: Mapping[int, dict], teams: Iterable[int], expected: str) -> list[str]:
    """The teams of `teams` whose governor did not play the mode `expected`."""
    modes = {team: governor.get(team, {}).get("mode") for team in sorted(teams)}
    return [
        f"governor of team {team}: played the mode {mode!r}, not {expected!r}"
        for team, mode in modes.items()
        if mode != expected
    ]


def replay_problems(governor: Mapping[int, dict], replayed: Mapping[int, int]) -> list[str]:
    """The teams whose actions counted from the replay (`replayed`) are far from those the
    governor says it sent. Commands that go around the governor, or that it counts and the
    engine never gets, show nowhere else. A governor of an earlier revision counted other
    commands as actions, and one switched off counts none."""
    problems = []
    for team, found in governor.items():
        if found["mode"] == "off" or found["revision"] != REVISION or "total" not in found:
            continue
        sent = found["total"]["actions"]
        seen = replayed.get(team, 0)
        if abs(seen - sent) > max(REPLAY_ACTIONS, REPLAY_SHARE * sent):
            problems.append(f"governor of team {team}: {sent} actions sent, the replay has {seen}")
    return problems


def minute_problems(minutes: list[dict], frame_lists: list[tuple[int, list[int]]]) -> list[str]:
    """What one team's minutes do not bear out: each has one tally and at most one list of
    its actions' frames, as many as the tally counts and all within the minute. The budget
    is checked over all frames together, which frames moved to another minute would
    pass."""
    tallies = Counter(minute["minute"] for minute in minutes)
    lists = Counter(minute for minute, _ in frame_lists)
    problems = [
        f"minute {minute}: {count} {what}, not one"
        for what, counts in (("tallies", tallies), ("lists of action frames", lists))
        for minute, count in counts.items()
        if count > 1
    ]
    actions = {minute["minute"]: minute.get("actions", 0) for minute in minutes}
    frames = dict(frame_lists)
    for minute in sorted(actions.keys() | frames.keys()):
        logged = frames.get(minute, [])
        if minute not in actions:
            problems.append(f"minute {minute}: action frames without a tally")
            continue
        if len(logged) != actions[minute]:
            problems.append(
                f"minute {minute}: {len(logged)} action frames logged for {actions[minute]} actions"
            )
        if not all(in_minute(frame, minute) for frame in logged):
            problems.append(f"minute {minute}: action frames outside it")
    return problems


def in_minute(frame: int, minute: int) -> bool:
    """The library closes minute `m`, counted from 1, at frame ``m * FRAMES_PER_MINUTE``.
    Commands given before the game starts, at frame -1, fall in the first."""
    first = -1 if minute == 1 else (minute - 1) * FRAMES_PER_MINUTE
    return first <= frame < minute * FRAMES_PER_MINUTE


def governor_log(messages: Iterable[str]) -> dict[int, dict]:
    """Per team, the governor's log and its check, from the AI's log messages."""
    teams: dict[int, dict] = {}
    for message in messages:
        read_line(teams, message)
    return {team: check_team(lines) for team, lines in sorted(teams.items())}


def governor_events(events: Iterable[Event]) -> dict[int, dict]:
    """Per team, the governor's records and their check."""
    teams: dict[int, dict] = {}
    for event in events:
        read_event(teams, event)
    return {team: check_team(lines) for team, lines in sorted(teams.items())}
