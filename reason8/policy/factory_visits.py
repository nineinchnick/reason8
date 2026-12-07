"""When players come back to a busy factory, and what they do there.

A factory a player has set to work does not ask for orders: it is busy until its queue
is empty, and on repeat it never is. Players come back to it anyway: to add units, to take
some off, to clear it or to switch repeat off. The policy learns when and what from the
same games as its orders, by asking about every busy factory at regular moments (polls)
"act now or not", as the bot does in the game. Each factory's queue is played back from
the replays (`timelines`), and the samples get, beside the orders:

inputs
    the factory's queue as the engine holds it without the unit under construction (it
    leaves the queue when the factory starts it), folded by unit type in the order each
    type first comes (at most `QUEUE_SLOTS` types) with each type's units; whether it is
    on repeat; and the seconds since a player last gave it an order. Every sample has
    them; a sample whose builder is not a factory an empty queue.
act
    for a moment at a busy factory: 1 when the player comes back there (a visit: touches
    of the factory less than `VISIT_FRAMES` apart), 0 at a poll without one. Polls are
    every `POLL_FRAMES` after a visit for as long as the factory is busy; a visit stands
    for the poll whose window it falls in, so the share of 1s is that of the windows in
    which players come back. One poll without a visit in `KEEP_ONE_IN` is kept, with the
    weight `KEEP_ONE_IN`: the act-now probability stays that of the players, at a tenth
    of the samples. Moments at an idle factory have none (-1): the bot decides for an idle
    factory anyway.
adds
    at a visit, whether the player queued a unit there (then the visit's first order is
    the sample's order, with its quantity and repeat of `reason8.policy.factory_queue`).
remove
    at a visit, for each slot of the queue, what the player took off of that type: 0
    none, 1 to ``len(factory_queue.BOUNDS)`` some (1 + the bucket of the units), and
    `REMOVE_ALL` every unit of it. Units queued and taken off within the visit cancel
    out first: they are a corrected click, not a removal.

A visit that adds is a step of the decision table, so its sample is that of the step. A
visit without an order and a poll are moments the table has no step for: their samples
take the vector of the player's last step at or before the moment, with the builder's
inputs of the factory's own last step and the moment's time, and the entities around the
factory at that step's state frame. So nothing of what came after the moment is in them;
their order history lacks that step's own order and their economy is that of the step.
(The player's next step would have the history exactly, but players give no order within
5 s after 59% of the polls: leaving those out would raise the share of polls that see a
visit, and taking a later step would show the moment what came after it.) A moment
before the player's first step or the factory's first order is left out.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.context.table import state_stem
from reason8.headless import tables as state_tables
from reason8.policy import factory_queue

#: Touches of one factory less than this apart are one visit. The players' median time
#: between visits to a busy factory is 57 s (repeat off) to 77 s (on), the quarter 29 to 35
#: s; touches within 10 s are a burst of clicks, not a return (validation games).
VISIT_FRAMES = 10 * 30
#: How often a busy factory is asked "act now": the bot's reaction to a factory then lags
#: players' by 5 s on average. Players come back in 4.2% (repeat on) to 5.5% (off) of the
#: 10 s windows of busy time; at 30 s the bot would lag 15 s.
POLL_FRAMES = 10 * 30
#: One poll without a visit in this many is kept, with this weight.
KEEP_ONE_IN = 10
#: The queue's unit types the policy sees: the queue of a busy factory holds a median of 4
#: (repeat on) to 8 units, of fewer types.
QUEUE_SLOTS = 8
REMOVE_KEEP = 0
REMOVE_ALL = len(factory_queue.BOUNDS) + 1
REMOVE_CLASSES = REMOVE_ALL + 1
NONE = -1
#: What a sample is: a step of the table, a visit without an order, a poll.
STEP, VISIT, POLL = 0, 1, 2


@dataclass
class Snapshot:
    """A factory's queue and repeat at a moment."""

    slots: list[tuple[str, int]]  # (unit type, units) in the queue's order
    repeat: bool
    since: float  # seconds since a player last gave the factory an order; -1 for never

    @property
    def busy(self) -> bool:
        """Whether the factory has a queue: one on repeat with none is idle."""
        return bool(self.slots)


@dataclass
class Visit:
    match_id: int
    factory: int
    player_slot: int
    start: int
    end: int
    before: Snapshot
    adds: bool
    first_add: tuple[int, int] | None  # (player_slot, decision_index) of its first order
    removed: dict[str, int] = field(default_factory=dict)  # units of each type taken off
    repeat_after: bool = False  # whether the factory was on repeat when the visit ended


@dataclass
class Poll:
    match_id: int
    factory: int
    player_slot: int
    frame: int
    before: Snapshot


def folded(queue: Iterable[str]) -> list[tuple[str, int]]:
    """A queue of single units folded by unit type, in the order each type first comes."""
    counts: dict[str, int] = {}
    for unit in queue:
        counts[unit] = counts.get(unit, 0) + 1
    return list(counts.items())


def remove_classes(before: Snapshot, removed: Mapping[str, int]) -> list[int]:
    """The `remove` target of each slot of `before`'s queue (module docstring), `NONE`
    past its last."""
    found = [NONE] * QUEUE_SLOTS
    for slot, (unit, count) in enumerate(before.slots[:QUEUE_SLOTS]):
        taken = removed.get(unit, 0)
        if taken <= 0:
            found[slot] = REMOVE_KEEP
        elif taken >= count:
            found[slot] = REMOVE_ALL
        else:
            found[slot] = 1 + int(factory_queue.quantity_bucket([taken])[0])
    return found


def play_back(
    match_id: int,
    factory: int,
    events: Sequence[tuple[int, int, str | None, int, int, int]],
    end: int,
) -> tuple[list[Visit], list[Poll], dict[tuple[int, int], Snapshot]]:
    """The visits to one factory, the polls of its busy time and its queue just before
    each order (by ``player_slot`` and ``decision_index``), from its `events` sorted
    by frame then kind: (frame, kind, unit, count, player_slot, decision_index) with kind 0
    a player's order to it (``count`` units of ``unit``, below 0 taken off), 1 a ``REPEAT``
    command (``count`` 1 on, 0 off), 2 a unit it started, 3 it was destroyed or given away;
    up to the frame `end`. The queue is played as the engine plays it: units at the back,
    taken off from the back, built from the front, and on repeat a unit built goes to the
    back again. Polls are every `POLL_FRAMES` after a player's last order to the factory,
    for as long as it is busy; a touch starts the count again."""
    queue: deque[str] = deque()
    repeat = False
    last_order: int | None = None
    next_poll: int | None = None
    owner = -1
    visits: list[Visit] = []
    polls: list[Poll] = []
    visit: Visit | None = None
    added: dict[str, int] = {}
    touched: dict[tuple[int, int], Snapshot] = {}

    def snapshot(frame: int) -> Snapshot:
        since = -1.0 if last_order is None else (frame - last_order) / 30
        return Snapshot(folded(queue), repeat, since)

    def close() -> None:
        nonlocal visit
        if visit is None:
            return
        for unit, taken in list(visit.removed.items()):
            net = taken - added.get(unit, 0)
            if net > 0:
                visit.removed[unit] = net
            else:
                del visit.removed[unit]
        visit.repeat_after = repeat
        visits.append(visit)
        visit = None

    def poll_before(frame: int) -> None:
        nonlocal next_poll
        while next_poll is not None and next_poll < frame:
            if not queue:
                next_poll = None  # idle: decided for as such, until a player's next order
                return
            polls.append(Poll(match_id, factory, owner, next_poll, snapshot(next_poll)))
            next_poll += POLL_FRAMES

    for frame, kind, unit, count, slot, decision in events:
        if frame > end:
            break
        poll_before(frame)
        if kind == 2:
            if unit in queue:
                queue.remove(unit)  # the front's type, unless the replay missed an order
                if repeat:
                    queue.append(unit)
            continue
        if kind == 3:
            close()
            queue.clear()
            repeat = False
            last_order = next_poll = None
            continue
        # a player's touch; a REPEAT command, sent to a selection, is the owner's
        slot = owner if slot < 0 else slot
        if visit is not None and frame - visit.end > VISIT_FRAMES:
            close()
        if visit is None:
            visit = Visit(match_id, factory, slot, frame, frame, snapshot(frame), False, None)
            added = {}
        visit.end = frame
        owner = slot
        if kind == 0:
            touched[(slot, decision)] = snapshot(frame)
        if kind == 1:
            repeat = bool(count)
        elif count > 0:
            queue.extend([unit] * count)
            added[unit] = added.get(unit, 0) + count
            if not visit.adds:
                visit.adds = True
                visit.first_add = (slot, decision)
        else:
            taken = 0
            for index in range(len(queue) - 1, -1, -1):
                if taken >= -count:
                    break
                if queue[index] == unit:
                    del queue[index]
                    taken += 1
            visit.removed[unit] = visit.removed.get(unit, 0) + taken
        last_order = frame
        next_poll = frame + POLL_FRAMES
    close()
    poll_before(end + 1)
    return visits, polls, touched


def kept_poll(match_id: int, factory: int, frame: int) -> bool:
    """Whether a poll without a visit is kept (one in `KEEP_ONE_IN`, the same each time)."""
    mask = (1 << 64) - 1
    key = ((match_id * 1_000_003 + factory) * 1_000_033 + frame) & mask
    # splitmix64: frames on a grid of polls must not fall into a few residues
    key = (key + 0x9E3779B97F4A7C15) & mask
    key = ((key ^ (key >> 30)) * 0xBF58476D1CE4E5B9) & mask
    key = ((key ^ (key >> 27)) * 0x94D049BB133111EB) & mask
    key ^= key >> 31
    return key % KEEP_ONE_IN == 0


def game_events(
    match_id: int,
    orders: pl.DataFrame,
    repeats: pl.DataFrame,
    states: Path,
    replay: str,
) -> tuple[dict[int, list[tuple]], int]:
    """Each factory's events of one game (`play_back`), and the game's last frame of the
    state tables. `orders` are the game's factory orders of the policy table, `repeats`
    its ``REPEAT`` commands (`factory_queue.repeat_commands`)."""
    factories = set(orders["builder_id"].drop_nulls().cast(pl.Int64).to_list())
    path = state_tables.table_path(state_stem(states, replay), "events")
    events = (
        pl.scan_parquet(path)
        .filter(
            pl.col("kind").cast(pl.String).is_in(["created", "destroyed", "given"]),
        )
        .select(
            "frame",
            pl.col("kind").cast(pl.String),
            "unit_id",
            pl.col("unit_def").cast(pl.String),
            "builder",
        )
        .collect()
    )
    end = int(events["frame"].max() or 0)
    found: dict[int, list[tuple]] = {factory: [] for factory in factories}
    for frame, unit, count, slot, decision, builder in orders.select(
        "frame", "unit", "count", "player_slot", "decision_index", "builder_id"
    ).iter_rows():
        found[int(builder)].append((frame, 0, unit, int(count), slot, decision))
    for frame, unit_id, on in repeats.select("frame", "unit_id", "on").iter_rows():
        if int(unit_id) in found:
            found[int(unit_id)].append((frame, 1, None, int(on), -1, -1))
    for frame, kind, unit_id, unit_def, builder in events.iter_rows():
        if kind == "created" and builder is not None and int(builder) in found:
            found[int(builder)].append((frame, 2, unit_def, 0, -1, -1))
        elif kind != "created" and int(unit_id) in found:
            found[int(unit_id)].append((frame, 3, None, 0, -1, -1))
    for rows in found.values():
        rows.sort(key=lambda row: (row[0], row[1]))
    return found, end


@dataclass
class GameMoments:
    """What `play_back` found in one game: its visits, its kept polls without a visit, and
    the queue before each factory order (by ``player_slot`` and ``decision_index``)."""

    visits: list[Visit]
    polls: list[Poll]
    touched: dict[tuple[int, int], Snapshot]


def game_moments(
    match_id: int,
    orders: pl.DataFrame,
    repeats: pl.DataFrame,
    states: Path,
    replay: str,
) -> GameMoments:
    """The visits, kept polls and queues of one game (`game_events`)."""
    events, end = game_events(match_id, orders, repeats, states, replay)
    found = GameMoments([], [], {})
    for factory, rows in events.items():
        visits, polls, touched = play_back(match_id, factory, rows, end)
        found.visits.extend(visits)
        found.polls.extend(poll for poll in polls if kept_poll(match_id, factory, poll.frame))
        found.touched.update(touched)
    return found


def on_grid(since: float) -> float:
    """The seconds since the last order at the poll whose window a visit falls in."""
    seconds = POLL_FRAMES / 30
    return float(np.ceil(since / seconds) * seconds) if since > 0 else since


def queue_arrays(
    snapshots: Sequence[Snapshot | None], answers: Sequence[str]
) -> dict[str, np.ndarray]:
    """The queue inputs of samples with these factory snapshots (None: not a factory)."""
    index = {answer: position for position, answer in enumerate(answers)}
    unknown = len(answers) - 1  # `UNKNOWN` is the last answer
    count = len(snapshots)
    what = np.full((count, QUEUE_SLOTS), NONE, np.int16)
    units = np.zeros((count, QUEUE_SLOTS), np.int16)
    repeat = np.zeros(count, np.uint8)
    since = np.full(count, -1.0, np.float32)
    for sample, snapshot in enumerate(snapshots):
        if snapshot is None:
            continue
        for slot, (unit, number) in enumerate(snapshot.slots[:QUEUE_SLOTS]):
            what[sample, slot] = index.get(unit, unknown)
            units[sample, slot] = min(number, np.iinfo(np.int16).max)
        repeat[sample] = snapshot.repeat
        since[sample] = snapshot.since
    return {
        "queue_what": what,
        "queue_units": units,
        "factory_repeat": repeat,
        "factory_since": since,
    }


def settings() -> dict[str, Any]:
    """What the visits and polls were made with, for the samples' manifest."""
    return {
        "visit_frames": VISIT_FRAMES,
        "poll_frames": POLL_FRAMES,
        "keep_one_in": KEEP_ONE_IN,
        "queue_slots": QUEUE_SLOTS,
        "remove_classes": REMOVE_CLASSES,
    }
