"""Governor diagnostics from the Reason8 events already read to verify each game."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reason8.bot import budget, events
from reason8.bot.budget import FRAMES_PER_MINUTE, FRAMES_PER_SECOND

RECIPIENTS = ("army", "builder", "factory", "scout", "commander", "other")
# The 180-game cap study, recounted without setup or upkeep. Pool complete
# player-minutes within phases. The whole-game reference gives each seat one vote.
HUMAN_APM = {
    "0-10m": 36.59,
    "10-20m": 40.01,
    "20-30m": (141890 + 92447) / (3668 + 2485),
    "30-45m": (53862 + 34420 + 18808) / (1437 + 846 + 516),
    "20-45m": 38.14,
    "Overall": 38.21,
}
# One action per second is close to the sustained 62.6/min refill. It is
# descriptive, never a violation of the 68-action rolling minute limit.
BUSY_APM = 60
# One second costs about one refill at sustained load. Three seconds
# indicates a backlog across several opportunities to send.
LONG_WAIT_FRAMES = 3 * FRAMES_PER_SECOND
LATE_FRAME = 20 * FRAMES_PER_MINUTE
type Record = dict[str, Any]


@dataclass(kw_only=True)
class GovernorHealth:
    phases: dict[str, _Phase] = field(default_factory=dict)
    seats: int = 0
    complete_openings: int = 0
    expected_rows: int = 0
    missing_games: int = 0
    checked: int = 0
    violations: int = 0
    late_seats: int = 0
    retreat_seats: int = 0
    starts: int = 0
    empty: int = 0
    seat_apm: list[float] = field(default_factory=list)

    def add_game(
        self, records: Mapping[int, Sequence[Record]], settings: Mapping[str, Any], end_frame: int
    ) -> None:
        self.seats += len(records)
        self.expected_rows += len(records) * math.ceil(end_frame / FRAMES_PER_MINUTE)
        if end_frame > LATE_FRAME:
            self.late_seats += len(records)
        if not settings:
            self.missing_games += 1
            return
        for lines in records.values():
            self._add_seat(lines, settings, end_frame)

    def summary(self) -> Record:
        return {
            "phases": {name: phase.summary() for name, phase in self.phases.items()},
            "human_apm": HUMAN_APM,
            "mean_seat_apm": statistics.fmean(self.seat_apm) if self.seat_apm else None,
            "missing_event_games": self.missing_games,
            "expected_rows": self.expected_rows,
            "seats": self.seats,
            "complete_openings": self.complete_openings,
            "checked_seats": self.checked,
            "violations": self.violations,
            "late_seats": self.late_seats,
            "retreat_seats": self.retreat_seats,
            "late_retreats": self.starts if self.retreat_seats else None,
            "empty_budget": self.empty if self.retreat_seats else None,
        }

    def _add_seat(self, lines: Sequence[Record], settings: Mapping[str, Any], end: int) -> None:
        minutes = [r for r in lines if r["kind"] == "governor_minute"]
        whole_actions = []
        opening_minutes = 0
        observed = set()
        for row in minutes:
            if not _valid_minute(row, end):
                continue
            minute = row["minute"]
            observed.add(minute)
            actions = row["actions"]
            frames = row.get("action_frames")
            if minute == 1 and frames:
                actions -= frames.count(-1)
            if not row["part"]:
                whole_actions.append(actions)
                opening_minutes += minute <= 10
            splits = _recipient_counts(row)
            for name in _phases(minute):
                self.phases.setdefault(name, _Phase()).add(row, actions, splits)
        self.complete_openings += opening_minutes == 10
        if whole_actions:
            self.seat_apm.append(statistics.fmean(whole_actions))
        for row in lines:
            if row["kind"] != "control_gesture" or not 0 <= row["frame"] < end:
                continue
            given = row.get("given")
            minute = row["frame"] // FRAMES_PER_MINUTE + 1
            if not events.is_whole(given) or given <= 0 or minute not in observed:
                continue
            for name in _phases(minute):
                phase = self.phases[name]
                phase.gestures += 1
                phase.single += given == 1

        if not minutes or settings["command_budget"] != "defer":
            return
        check = _check_budget(lines)
        if check is None:
            return
        self.checked += 1
        if not check["ok"]:
            self.violations += 1
            return
        if end <= LATE_FRAME:
            return
        starts = _retreat_starts(lines, settings.get("general_retreat_cut"))
        if starts is None:
            return
        self.retreat_seats += 1
        late = [frame for frame in starts if LATE_FRAME <= frame < end]
        self.starts += len(late)
        if late:
            charges = sorted(frame for row in minutes for frame in row.get("action_frames") or [])
            self.empty += _empty_budget_count(charges, late)


@dataclass(kw_only=True)
class _Phase:
    rows: int = 0
    minutes: int = 0
    actions: int = 0
    seen: int = 0
    deferred: int = 0
    busy: int = 0
    waited: int = 0
    stalled: int = 0
    worst: int = 0
    gestures: int = 0
    single: int = 0
    split_rows: int = 0
    recipients: dict[str, Counter] = field(default_factory=dict)

    def add(self, row: Record, actions: int, splits: dict[str, Counter] | None) -> None:
        self.rows += 1
        if not row["part"]:
            self.minutes += 1
            self.actions += actions
            self.busy += actions >= BUSY_APM
        self.seen += row["seen"]
        self.deferred += row["deferred"]
        delay = row["worst_delay"]
        self.waited += delay >= FRAMES_PER_SECOND
        self.stalled += delay >= LONG_WAIT_FRAMES
        self.worst = max(self.worst, delay)
        if splits is None:
            return
        self.split_rows += 1
        for name, counts in splits.items():
            self.recipients.setdefault(name, Counter()).update(counts)

    def summary(self) -> Record:
        return {
            "rows": self.rows,
            "whole_minutes": self.minutes,
            "apm": self.actions / self.minutes if self.minutes else None,
            "busy_pct": _percent(self.busy, self.minutes),
            "deferred_pct": _percent(self.deferred, self.seen),
            "wait_1s_pct": _percent(self.waited, self.rows),
            "wait_3s_pct": _percent(self.stalled, self.rows),
            "max_wait_s": self.worst / FRAMES_PER_SECOND,
            "single_gesture_pct": _percent(self.single, self.gestures),
            "recipient_rows": self.split_rows,
            "by_recipient": _recipient_summary(self.recipients),
        }


def _phases(minute: int) -> list[str]:
    names = ["Overall"]
    for end, name in ((10, "0-10m"), (20, "10-20m"), (30, "20-30m"), (45, "30-45m")):
        if minute <= end:
            names.append(name)
            break
    if minute > 20:
        names.append("20m+")
    return names


def _percent(count: int, total: int) -> float | None:
    return 100 * count / total if total else None


def _counts_valid(row: Record, names: Sequence[str]) -> bool:
    return all(events.is_whole(row.get(name)) and row[name] >= 0 for name in names)


def _valid_minute(row: Record, end: int) -> bool:
    if not _counts_valid(row, ("minute", "actions", "seen", "deferred", "worst_delay")):
        return False
    if row["minute"] < 1 or row["deferred"] > row["seen"]:
        return False
    # Shutdown exactly on a boundary can leave an extra zero-duration row.
    close = row["minute"] * FRAMES_PER_MINUTE
    if close - FRAMES_PER_MINUTE >= end or row.get("part") is not (close > end):
        return False
    frames = row.get("action_frames")
    return frames is None or (
        isinstance(frames, list)
        and len(frames) == row["actions"]
        and all(events.is_whole(frame) for frame in frames)
    )


def _recipient_counts(row: Record) -> dict[str, Counter] | None:
    raw = row.get("by_recipient")
    if not isinstance(raw, dict) or not _counts_valid(row, ("sent_later", "sent_at_once")):
        return None
    splits = {}
    for name, priorities in raw.items():
        if name not in RECIPIENTS or not isinstance(priorities, dict) or not priorities:
            return None
        split = Counter()
        for priority, counts in priorities.items():
            if priority not in ("normal", "high") or not isinstance(counts, dict):
                return None
            if not _counts_valid(counts, ("seen", "sent", "deferred", "delay_frames", "held")):
                return None
            if counts["deferred"] > counts["seen"]:
                return None
            split.update({k: counts[k] for k in ("seen", "sent", "deferred", "delay_frames")})
        # Delayed sends can cross minutes or disappear. Each waited 1..worst
        # frames, and at most seen - deferred submissions went out immediately.
        delay, worst = split["delay_frames"], row["worst_delay"]
        if delay > worst * split["sent"]:
            return None
        split["low"] = max(
            split["sent"] - split["seen"] + split["deferred"],
            (delay + worst - 1) // worst if worst else 0,
        )
        split["high"] = min(split["sent"], delay)
        if split["low"] > split["high"]:
            return None
        splits[name] = split
    total = sum(splits.values(), Counter())
    later = row["sent_later"]
    if (
        total["seen"] != row["seen"]
        or total["deferred"] != row["deferred"]
        or total["sent"] != later + row["sent_at_once"]
        or not total["low"] <= later <= total["high"]
    ):
        return None
    # The known total rules out counts the other classes cannot make up.
    for split in splits.values():
        low, high = split["low"], split["high"]
        split["low"] = max(low, later - (total["high"] - high))
        split["high"] = min(high, later - (total["low"] - low))
    total["low"] = total["high"] = later
    return {**splits, "All": total}


def _recipient_summary(counts: dict[str, Counter]) -> Record:
    if not counts or not (counts["All"]["seen"] or counts["All"]["sent"]):
        return {}
    result = {}
    for name in (*RECIPIENTS, "All"):
        split = counts.get(name, Counter())
        seconds = split["delay_frames"] / FRAMES_PER_SECOND
        result[name] = {
            "seen_pct": _percent(split["seen"], counts["All"]["seen"]),
            "deferred_pct": _percent(split["deferred"], split["seen"]),
            "mean_wait_min_s": seconds / split["high"] if split["high"] else None,
            "mean_wait_max_s": seconds / split["low"] if split["low"] else None,
        }
    return result


def _check_budget(lines: Sequence[Record]) -> Record | None:
    records = []
    for row in lines:
        if row["kind"] not in ("governor_minute", "governor_total", "governor_mode"):
            continue
        if row["kind"] != "governor_mode" and not _counts_valid(row, events.GOVERNOR_COUNTERS):
            return None
        records.append(events.make(**row))
    result = budget.governor_events(records)[records[0].team]
    return result if "windows" in result else None


def _retreat_starts(lines: Sequence[Record], cut: float | None) -> list[int] | None:
    if not events.is_number(cut) or not 0 < cut <= 1:
        return None
    starts = []
    expected = rated = None
    inputs_seen = 0
    for row in lines:
        if row["kind"] == "general_retreats":
            expected = row.get("started")
            rated = row.get("rated")
        if row["kind"] != "general_retreat_inputs":
            continue
        inputs_seen += 1
        risk, inputs = row.get("risk"), row.get("inputs")
        if not events.is_number(risk) or not 0 <= risk <= 1:
            return None
        if (
            not isinstance(inputs, list)
            or not inputs
            or not events.is_number(inputs[0])
            or not 0 <= inputs[0] <= 100
        ):
            return None
        # The controller checks unrounded health against 98%. The audit's
        # proxy uses logged percent, so require agreement with the seat total.
        if risk >= cut and inputs[0] < 98:
            starts.append(row["frame"])
    if not events.is_whole(rated) or rated != inputs_seen:
        return None
    return starts if events.is_whole(expected) and expected == len(starts) else None


def _empty_budget_count(charges: list[int], starts: list[int]) -> int:
    if not charges:
        return 0
    # Mirror Budget.h before the first charge on the decision frame. Between
    # charges the bucket refills linearly. Subtract the running minimum of
    # spend minus refill to discard refill credit lost at a full bucket.
    frames = np.asarray(charges)
    at = np.asarray(starts)
    prior = np.searchsorted(frames, at, side="left") - 1
    empty = np.zeros(len(starts), dtype=bool)
    for window in budget.BANDS[budget.DEFAULT_BAND]:
        if window.until_frame is not None and window.until_frame <= LATE_FRAME:
            continue
        size = min(5, max(1, window.cap / 4))
        rate = (window.cap - size) / window.frames
        spent = np.arange(len(frames)) - frames * rate
        tokens = size - 1 - (spent - np.minimum.accumulate(spent))[prior]
        empty |= (prior >= 0) & (tokens + (at - frames[prior]) * rate < 1 - 1e-9)
    return int(empty.sum())
