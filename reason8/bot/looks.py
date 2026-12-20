"""The looks at idle builders in a game against players' looks in the policy file.

A policy that learned "leave it" at looks on a grid (``settings.looks`` of the policy
file, `reason8.policy.export.players_looks`) is played by a library that looks on the same
grid, holds a unit whose batch ended until the first look, and draws the time of an order
from players' times after the look. Its look events (``look``) say, for every look, which
look it was, when the unit's idle stretch began, how many frames after the look was due
it was decided (``lag``), and whether the player left the unit (``then``: left, order or
later) and until when.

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
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from reason8.policy import export

#: BARb's managers update idle units every 8 frames, so a look decided no later than
#: this after its frame was on time.
ON_GRID_FRAMES = 8
GAME_SPEED = 30
#: Looks followed for a stretch's length before what is left of it is dropped; past an
#: hour no stretch players keep is still idle.
LONGEST_LOOKS = 400


def compare(looks: Iterable[Any], policy_file: Path, *, last_frame: int) -> dict[str, Any] | str:
    """The game's `looks` (look events of all the teams checked) against the players'
    looks of `policy_file`, by kind of builder, the share left at the first look against
    players' up to the game's `last_frame`; why not, for a file without them."""
    settings = export.read_header(policy_file)["settings"]
    if "looks" not in settings:
        return "not checked: the policy file holds no players' looks (format 2 or older)"
    players = settings["looks"]
    first, every = list(players["first_frames"]), int(players["every_frames"])
    played = rows_of(looks, len(first))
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
            "lengths_s": lengths(game_rows, first, every),
            "players_lengths_s": lengths(rows, first, every),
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


def rows_of(looks: Iterable[Any], rows: int) -> dict[str, list[dict[str, Any]]]:
    """The game's looks by kind and look as the policy file holds players': for each of
    the grid's first looks, the last also for every later one, how many there were, the
    share left and the frames from the look to the order; with the share of looks decided
    on the grid."""
    gathered: dict[str, list[list[Any]]] = {}
    for event in looks:
        row = gathered.setdefault(event.builder_kind, [[] for _ in range(rows)])
        row[min(int(event.look), rows - 1)].append(event)
    return {kind: [_row(events) for events in found] for kind, found in sorted(gathered.items())}


def _row(looks: Sequence[Any]) -> dict[str, Any]:
    left = [event.then == "left" for event in looks]
    ordered_after = sorted(
        int(event.until) - (int(event.since) + int(event.idle))
        for event in looks
        if event.then != "left"
    )
    quantiles = np.linspace(0, 1, export.ORDER_TIME_QUANTILES)
    # how late after its frame each look was decided; ``lag`` is only there for looks a
    # wait of the library held, while a builder that reached the player on its own near
    # the look counts the same way
    late = [int(event.frame) - (int(event.since) + int(event.idle)) for event in looks]
    return {
        "looks": len(looks),
        "left": round(float(np.mean(left)), 4) if looks else None,
        "ordered_after": [float(value) for value in np.quantile(ordered_after, quantiles)]
        if ordered_after
        else [],
        "on_grid": round(sum(frames <= ON_GRID_FRAMES for frames in late) / len(looks), 4)
        if looks
        else None,
    }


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
