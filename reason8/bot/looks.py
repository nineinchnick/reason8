"""The looks at idle builders in a game against players' looks in the policy file.

A policy that learned "leave it" at looks on a grid (``settings.looks`` of the policy
file, `reason8.policy.export.players_looks`) is played by a library that looks on the same
grid, holds a unit whose batch ended until the first look, and draws the time of an order
from players' times after the look. Its look events (``look``) say, for every look, which
look it was, when the unit's idle stretch began, how many frames after the look was due
it was decided (``lag``), and whether the player left the unit (``then``: left, order or
later) and until when. A later order's ``until`` is only a schedule. The first
``order`` of the resulting batch records a choice. The target can disappear
before dispatch, and the governor can delay or withhold the command. A delayed
choice needs logged inputs that confirm the same idle stretch. Unresolved
looks count towards punctuality but have no known outcome.

`compare` reports, by kind of builder, against players':

- how many first looks were decided on the grid, within `ON_GRID_FRAMES` of their frame;
- the share left idle at the first look, against players' in the minutes the game
  covered (players leave factories more often early in a game);
- the lengths of the idle stretches that reached the first look, their median and 90th
  percentile, from the share left at each look and the times of the orders after it, the
  same way for the game and for players, so that stretches the game's end or a unit's
  death cut short count as players' do.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from reason8.bot.events import Event
from reason8.policy import export
from reason8.policy.looks import LookGrid

#: BARb's managers update idle units every 8 frames, so a look decided no later than
#: this after its frame was on time.
ON_GRID_FRAMES = 8
GAME_SPEED = 30
#: Looks followed for a stretch's length before what is left of it is dropped; past an
#: hour no stretch players keep is still idle.
LONGEST_LOOKS = 400


def compare(events: Iterable[Event], policy_file: Path, *, last_frame: int) -> dict[str, Any] | str:
    """The game's looks from all teams' `events` against the players'
    looks of `policy_file`, by kind of builder, the share left at the first look against
    players' up to the game's `last_frame`; why not, for a file without them."""
    settings = export.read_header(policy_file)["settings"]
    if "looks" not in settings:
        return "not checked: the policy file holds no players' looks (format 2 or older)"
    players = settings["looks"]
    grid = LookGrid.from_json(players)
    played = rows_of(events, grid)
    minutes = math.ceil(last_frame / (GAME_SPEED * 60))
    by_minute = players.get("first_looks_by_minute", {})
    found = {}
    for kind, rows in players["kinds"].items():
        game_rows = played.get(kind)
        if game_rows is None:
            continue
        first_looks = game_rows[0]
        found[kind] = {
            "first_looks": first_looks["looks"],
            "on_grid": first_looks["on_grid"],
            "left_at_first_look": first_looks["left"],
            "players_left_at_first_look": _left_until(by_minute.get(kind), minutes),
            "players_left_at_first_look_whole_games": rows[0]["left"],
            "order_choices": {
                "chosen": sum(row["chosen"] for row in game_rows),
                "after_schedule": sum(row["after_schedule"] for row in game_rows),
                "unresolved": sum(row["unresolved"] for row in game_rows),
            },
            "lengths_s": lengths(game_rows, grid.first_frames, grid.every_frames),
            "players_lengths_s": lengths(rows, grid.first_frames, grid.every_frames),
        }
    return found


def _left_until(by_minute: Sequence[Mapping[str, Any]] | None, minutes: int) -> float | None:
    """Players' share left at the first look in a game's first `minutes`; None for a file
    written before the shares were carried by minute."""
    if by_minute is None:
        return None
    covered = [row for row in by_minute[:minutes] if row["looks"]]
    looks = sum(row["looks"] for row in covered)
    if looks == 0:
        return None
    return round(sum(row["looks"] * row["left"] for row in covered) / looks, 4)


@dataclass(kw_only=True)
class _Row:
    looks: int = 0
    on_grid: int = 0
    left: int = 0
    after_schedule: int = 0
    unresolved: int = 0
    ordered_after: list[int] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        resolved = self.left + len(self.ordered_after)
        quantiles = np.linspace(0, 1, export.ORDER_TIME_QUANTILES)
        return {
            "looks": self.looks,
            "on_grid": round(self.on_grid / self.looks, 4) if self.looks else None,
            "left": round(self.left / resolved, 4) if resolved else None,
            "chosen": len(self.ordered_after),
            "after_schedule": self.after_schedule,
            "unresolved": self.unresolved,
            "ordered_after": np.quantile(self.ordered_after, quantiles).tolist()
            if self.ordered_after
            else [],
        }


def rows_of(events: Iterable[Event], grid: LookGrid) -> dict[str, list[dict[str, Any]]]:
    """The game's looks by kind and look as the policy file holds players': for each of
    the grid's first looks, the last also for every later one, how many there were, the
    share left and the frames from the look to the order; with the share of looks decided
    on the grid."""
    last = len(grid.first_frames) - 1
    gathered = defaultdict(lambda: [_Row() for _ in grid.first_frames])
    for event, chosen in _orders_at_looks(events):
        rows = gathered[event.builder_kind]
        index = event.look
        row = rows[min(index, last)]
        row.looks += 1
        # how late after its frame each look was decided; ``lag`` is only there for looks a
        # wait of the library held, while a builder that reached the player on its own near
        # the look counts the same way
        due = event.since + event.idle
        row.on_grid += event.frame - due <= ON_GRID_FRAMES
        if event.then == "left":
            row.left += 1
            # NextLook schedules from the decision frame, skipping any checks
            # that passed while the manager waited to return this builder.
            while event.since + grid.look(index + 1) <= event.frame:
                index += 1
                rows[min(index, last)].left += 1
            continue
        if chosen is None:
            row.unresolved += 1
            continue
        row.after_schedule += chosen > event.until
        # As in policy.looks.look_rows, an order exactly at the next look still
        # ends this interval. A later one leaves the unit idle through that look.
        while event.since + grid.look(index + 1) < chosen:
            row.left += 1
            index += 1
            row = rows[min(index, last)]
            due = event.since + grid.look(index)
        row.ordered_after.append(chosen - due)
    return {kind: [row.summary() for row in rows] for kind, rows in sorted(gathered.items())}


def _orders_at_looks(events: Iterable[Event]) -> Iterable[tuple[Event, int | None]]:
    by_unit = defaultdict(list)
    idle_start = {}
    for event in events:
        if event.kind == "inputs" and event.inputs.get("builder_idle") == 1:
            # The decision reads the state at the end of the preceding frame.
            seconds = event.inputs.get("builder_idle_seconds", 0)
            if seconds is not None:
                idle_start[event.team, event.ai, event.unit, event.frame] = (
                    event.frame - 1 - round(seconds * GAME_SPEED)
                )
        if event.kind == "decision" and event.again:
            continue  # another draw in the same decision
        if event.kind in ("look", "order_wait", "decision", "order", "barb_ordered", "order_ended"):
            by_unit[event.team, event.ai, event.unit].append(event)

    for records in by_unit.values():
        for index, look in enumerate(records):
            if look.kind != "look":
                continue
            chosen = _chosen_frame(look, records[index + 1 : index + 4])
            if look.then == "later" and chosen is not None:
                if idle_start.get((look.team, look.ai, look.unit, chosen)) != look.since:
                    chosen = None
            yield look, chosen


def _chosen_frame(look: Event, following: Sequence[Event]) -> int | None:
    # Give logs the first order in the decision frame. Never reach past a
    # replacement wait or a fresh look for an unrelated order of the same unit.
    match look.then, following:
        case "later", [Event(kind="order_wait") as wait, decision, order]:
            if wait.frame != look.frame or wait.frames != look.until - look.frame:
                return None
            if decision.frame < look.until:
                return None
        case "order", [decision, order, *_]:
            if decision.frame != look.frame:
                return None
        case _:
            return None
    if (
        decision.kind == "decision"
        and order.kind == "order"
        and order.position == 1
        and order.frame == decision.frame
        and order.unit_def == look.unit_def
        and order.builder_kind == look.builder_kind
    ):
        return order.frame
    return None


def lengths(rows: Sequence[Mapping[str, Any]], first: Sequence[int], every: int) -> dict:
    """The median and 90th percentile, in seconds from going idle, of the idle stretches
    that reach the first look: at each look a stretch goes on with the row's share left,
    and ends after the look by one of the row's order times, each as likely. What is left
    after a look no player was seen at, or after `LONGEST_LOOKS`, is dropped."""
    survival = 1.0
    ends: list[float] = []
    weights: list[float] = []
    for look in range(LONGEST_LOOKS):
        row = rows[min(look, len(rows) - 1)]
        if row["left"] is None or survival < 1e-6:
            break
        frame = first[look] if look < len(first) else first[-1] + (look - len(first) + 1) * every
        ordered = survival * (1 - row["left"])
        times = row["ordered_after"] or [0.0]
        ends += [frame + after for after in times]
        weights += [ordered / len(times)] * len(times)
        survival *= row["left"]
    if not ends or sum(weights) == 0:
        return {"median": None, "p90": None, "dropped": round(survival, 4)}
    order = np.argsort(ends, kind="stable")
    cumulative = np.cumsum(np.asarray(weights)[order]) / sum(weights)
    sorted_ends = np.asarray(ends)[order]

    def at(share: float) -> float:
        return round(float(sorted_ends[np.searchsorted(cumulative, share)]) / GAME_SPEED, 2)

    return {"median": at(0.5), "p90": at(0.9), "dropped": round(survival, 4)}
