"""Factory queue playback, idle-factory checkpoints, and unfinished-build scalars.

Provides the Python side of the five compact v5 numeric scalars and the factory-only
``stay_idle`` checkpoints so that training samples (`reason8.policy.samples`) and live
input checks (`reason8.bot.policy_inputs`) match the C++ library with zero drift:

- ``unfinished_metal_remaining``: remaining metal cost of own unfinished structures,
  weighted by ``1 - build_pct / 100`` using snapshot-rounded integer ``build_pct`` and
  unit-definition metal cost.
- ``unfinished_heavy_count``: count of own unfinished structures with
  ``metal_cost >= 1000``.
- ``unfinished_metal_seconds``: ``unfinished_metal_remaining / max(metal_income, 1.0)``.
- ``busy_factories``: count of other own finished factories with an active build or
  non-empty queue (excludes the deciding builder itself so factory decisions see sibling
  factories without leaking their own idle state).
- ``idle_factories``: count of other own finished factories with an empty queue and no
  active build.

Factory queues are played back using the engine's finish-based rule: a queued unit stays
in the factory's queue while under construction and is removed when finished (not when
started). A factory on repeat puts it back at the end of its queue instead, so it stays
busy, except for units the player ordered with Alt, which the engine builds next and once.
A right click takes units out from the back of the queue, with Alt from its front.
``factory_repeat`` is that state of the deciding factory itself. Idle intervals of
finished factories emit ``stay_idle`` checkpoints every 30 s (900 frames) starting 15 s
(450 frames) after the factory goes idle, whenever no build order or destruction arrives
within the next 30 s, deterministically subsampled 1-in-5 with sample weight 5.0. A
factory that builds its queue over and over never goes idle, so it emits the same
checkpoints from the player's last visit on, as a ``running`` factory: whether to change its
queue is a question of its own. The bot asks it at those moments only, so a checkpoint is
``changed`` when the player adds units to the queue before the next one, whenever they do.
"""

from __future__ import annotations

import bisect
import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from reason8.context.entities import OWN
from reason8.context.policy import FACTORY_LOOK_FRAMES
from reason8.game.unitdefs import game_unit_defs
from reason8.game.versions import current_unit_name
from reason8.openings.extract import unit_role

STAY_IDLE = "stay_idle"
V5_NUMERIC = (
    "unfinished_metal_remaining",
    "unfinished_heavy_count",
    "unfinished_metal_seconds",
    "busy_factories",
    "idle_factories",
)
HEAVY_METAL_COST = 1000.0
IDLE_START_OFFSET = 15 * 30  # 450 frames (15 s)
IDLE_INTERVAL = 30 * 30  # 900 frames (30 s)
IDLE_SUBSAMPLE_MOD = 5
IDLE_SAMPLE_WEIGHT = 5.0

#: Whether the deciding factory is on repeat: 1 or 0, and 0 for every other builder.
FACTORY_REPEAT = "factory_repeat"

# The state codes read by reason8/policy/sql/sample_scalars.sql.
_NOT_COUNTED = 0
_BUSY = 1
_IDLE = 2

# Within-frame event ordering for factory playback.
_RANK_LIFE = 0
_RANK_ORDER = 1
_RANK_STARTED = 2
_RANK_BUILT = 3
_RANK_IDLE = 4
_RANK_DEATH = 5

#: The orders to a factory by where the engine puts the units. A plain click adds them at the
#: end. An Alt click adds them behind the unit under construction, built once, when the
#: factory is on repeat, and at the front when it is not. BAR's quota widget inserts its
#: units at the front, built once.
_ORDER = "order"
_ORDER_NEXT = "order_next"
_ORDER_INSERTED = "order_inserted"
_ORDER_KINDS = frozenset({_ORDER, _ORDER_NEXT, _ORDER_INSERTED})
_VISITS = _ORDER_KINDS | {"repeat"}
#: What ends a stretch in which a player left a factory on repeat alone.
_ENDS_REPEATING = _VISITS | {"given", "destroyed"}


@dataclass(frozen=True)
class IdleInterval:
    """A continuous stretch during which a player left a finished factory alone: with an empty
    queue, or on repeat with units in its queue."""

    team: int
    unit_id: int
    unit_def: str
    builder_unit: str
    x: float
    z: float
    start_frame: int
    end_frame: int
    changed: bool = False  # it ends with a visit that adds units to the queue on repeat


@dataclass(frozen=True)
class IdleCheckpoint:
    """One sampled moment at which the bot would ask what to do with a factory a player has
    left alone so far."""

    team: int
    unit_id: int
    unit_def: str
    builder_unit: str
    frame: int
    x: float
    z: float
    running: bool = False  # it builds its queue over and over
    changed: bool = False  # and the player changes that queue before the next check


@dataclass
class FactoryTimeline:
    """Played-back factory busyness counts and intervals without orders for one game."""

    team_frames: dict[int, list[int]]
    team_counts: dict[int, list[tuple[int, int]]]
    idle_intervals: list[IdleInterval]
    #: Stretches of factories on repeat with a queue, from one click or switch to the next.
    repeating_intervals: list[IdleInterval] = field(default_factory=list)
    factory_frames: dict[int, list[int]] = field(default_factory=dict)
    factory_states: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    #: Per factory, the frames its repeat changed and what it was from then on.
    repeat_frames: dict[int, list[int]] = field(default_factory=dict)
    repeat_states: dict[int, list[bool]] = field(default_factory=dict)
    #: Per factory, the frames at which the player had taken out all the units a visit found
    #: in its queue.
    emptied_frames: dict[int, list[int]] = field(default_factory=dict)

    def counts_at(
        self, team: int, state_frame: int, *, exclude_unit_id: int | None = None
    ) -> tuple[int, int]:
        """Return ``(busy_factories, idle_factories)`` for `team` at `state_frame`.

        When `exclude_unit_id` is given and that unit is a finished factory of `team` at
        `state_frame`, subtracts it from the corresponding count so a deciding factory
        sees only its sibling factories.
        """
        frames = self.team_frames.get(team)
        if not frames:
            return 0, 0
        position = bisect.bisect_right(frames, state_frame) - 1
        if position < 0:
            return 0, 0
        busy, idle = self.team_counts[team][position]
        if exclude_unit_id is None:
            return busy, idle
        unit_frames = self.factory_frames.get(exclude_unit_id)
        if not unit_frames:
            return busy, idle
        unit_position = bisect.bisect_right(unit_frames, state_frame) - 1
        if unit_position < 0:
            return busy, idle
        owner, state = self.factory_states[exclude_unit_id][unit_position]
        if owner != team:
            return busy, idle
        if state == _BUSY:
            return max(0, busy - 1), idle
        if state == _IDLE:
            return busy, max(0, idle - 1)
        return busy, idle

    def idle_checkpoints(
        self,
        replay: str,
        *,
        subsample: bool = True,
        start_offset: int = IDLE_START_OFFSET,
        interval: int = IDLE_INTERVAL,
    ) -> list[IdleCheckpoint]:
        """Emit checkpoints from all closed idle and repeating intervals.

        For each interval ``[t0, t1]``, emits checkpoints at
        ``t0 + start_offset, t0 + start_offset + interval, ...`` while
        ``t + interval <= t1``: until the next one the player leaves the factory alone.
        When `subsample` is true, keeps 1-in-5 deterministically by hashing
        ``(replay, unit_id, frame)``.

        The bot looks at a factory on repeat at these moments only, so a player's change of
        its queue is the answer of the last one before it, and all of those are kept. A
        change before the first one has none. An interval that ends otherwise (units only
        taken out, the repeat switched, a transfer, a loss, the end of the game) does not
        tell what the player wanted to build at its last check, which is left out.
        """
        checkpoints: list[IdleCheckpoint] = []
        stretches = [(stretch, False) for stretch in self.idle_intervals]
        stretches += [(stretch, True) for stretch in self.repeating_intervals]
        for stretch, running in stretches:
            frame = stretch.start_frame + start_offset
            while frame <= stretch.end_frame:
                changed = frame + interval > stretch.end_frame
                if changed and not stretch.changed:
                    break
                if changed or not subsample or keep_idle_checkpoint(replay, stretch.unit_id, frame):
                    checkpoints.append(
                        IdleCheckpoint(
                            team=stretch.team,
                            unit_id=stretch.unit_id,
                            unit_def=stretch.unit_def,
                            builder_unit=stretch.builder_unit,
                            frame=frame,
                            x=stretch.x,
                            z=stretch.z,
                            running=running,
                            changed=changed,
                        )
                    )
                frame += interval
        checkpoints.sort(key=lambda item: (item.team, item.frame, item.unit_id))
        return checkpoints


def keep_idle_checkpoint(replay: str, unit_id: int, frame: int) -> bool:
    """Deterministic 1-in-5 subsampling predicate for idle-factory checkpoints."""
    digest = hashlib.blake2b(f"{replay}|{unit_id}|{frame}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % IDLE_SUBSAMPLE_MOD == 0


def unfinished_structure_scalars(
    units: Mapping[str, np.ndarray],
    type_moves: np.ndarray,
    type_metal_costs: np.ndarray,
    metal_income: float,
) -> tuple[float, float, float]:
    """Compute ``(unfinished_metal_remaining, unfinished_heavy_count, unfinished_metal_seconds)``
    from a team's full entity view (`GameEntities.at` or `GameViews.at`).

    Uses snapshot-rounded integer ``build_pct`` in ``[0, 100]`` and per-unit-type metal
    costs so the values match C++ ``CCircuitDef::GetCostM()`` and ``SeenPlaces`` with
    zero drift.
    """
    unit_types = units["type"]
    if unit_types.size == 0:
        return 0.0, 0.0, 0.0
    safe_types = np.clip(unit_types, 0, type_moves.size - 1)
    moves = type_moves[safe_types]
    own_unfinished_structures = (units["side"] == OWN) & (~units["finished"]) & (~moves)
    if not own_unfinished_structures.any():
        return 0.0, 0.0, 0.0

    build_pct = np.round(np.clip(units["build"][own_unfinished_structures], 0.0, 1.0) * 100.0)
    still_building = build_pct < 100.0
    if not still_building.any():
        return 0.0, 0.0, 0.0

    selected_types = np.clip(
        unit_types[own_unfinished_structures][still_building], 0, type_metal_costs.size - 1
    )
    costs = type_metal_costs[selected_types].astype(np.float64)
    remaining = costs * (1.0 - build_pct[still_building].astype(np.float64) / 100.0)
    metal_remaining = float(remaining.sum())
    heavy_count = float(np.sum(costs >= HEAVY_METAL_COST))
    safe_income = max(float(metal_income) if np.isfinite(metal_income) else 0.0, 1.0)
    metal_seconds = metal_remaining / safe_income
    return metal_remaining, heavy_count, metal_seconds


def unit_metal_costs(content_dir: Path, game_version: str, unit_types: Sequence[str]) -> np.ndarray:
    """Per-unit-type metal cost array aligned to `unit_types` (today's names)."""
    lookup = _cached_metal_costs(str(content_dir), game_version)
    return np.array([lookup.get(name, 0.0) for name in unit_types], dtype=np.float32)


def play_back_factories(
    events: pl.DataFrame,
    factory_orders: pl.DataFrame,
    factory_defs: Iterable[str],
    ally_teams: Mapping[int, int],
    until_frame: int,
    repeats: pl.DataFrame | None = None,
) -> FactoryTimeline:
    """Play back factory queues and idle stretches for one game.

    `events` is the state-v8 ``events`` table of one game (``frame``, ``kind``,
    ``unit_id``, ``unit_def``, ``team``, ``builder``, ``x``, ``z``).
    `factory_orders` holds the factory build orders (``frame``, ``builder_id``, ``unit``,
    ``count``; negative ``count`` removes queued units; ``alt`` and ``inserted``, if given,
    tell where in the queue the units go or come from, `_ORDER_KINDS`).
    `factory_defs` names the factory unit definitions (raw or current names).
    `repeats`, if given, holds ``REPEAT`` commands (``frame``, ``factory``, ``on``).
    Orders and switches of one frame are played in the order of their ``seq``, the replay's
    stream; without it the orders come first.
    """
    factory_def_set = set(factory_defs) | {current_unit_name(name) for name in factory_defs}
    timeline_events = _collect_factory_events(events, factory_orders, factory_def_set, repeats)

    factories: dict[int, _FactoryState] = {}
    team_busy: Counter[int] = Counter()
    team_idle: Counter[int] = Counter()
    team_frames: dict[int, list[int]] = {}
    team_counts: dict[int, list[tuple[int, int]]] = {}
    factory_frames: dict[int, list[int]] = {}
    factory_states: dict[int, list[tuple[int, int]]] = {}
    idle_intervals: list[IdleInterval] = []
    repeating_intervals: list[IdleInterval] = []
    repeat_frames: dict[int, list[int]] = {}
    repeat_states: dict[int, list[bool]] = {}
    emptied_frames: dict[int, list[int]] = {}

    def record_team(team: int, frame: int) -> None:
        counts = (team_busy[team], team_idle[team])
        frames = team_frames.setdefault(team, [])
        values = team_counts.setdefault(team, [])
        if frames and frames[-1] == frame:
            values[-1] = counts
            return
        if values and values[-1] == counts:
            return
        frames.append(frame)
        values.append(counts)

    def record_factory(unit_id: int, frame: int, owner: int, state: int) -> None:
        entry = (owner, state)
        frames = factory_frames.setdefault(unit_id, [])
        values = factory_states.setdefault(unit_id, [])
        if frames and frames[-1] == frame:
            values[-1] = entry
            return
        if values and values[-1] == entry:
            return
        frames.append(frame)
        values.append(entry)

    def record_repeat(unit_id: int, frame: int, on: bool) -> None:
        frames = repeat_frames.setdefault(unit_id, [])
        states = repeat_states.setdefault(unit_id, [])
        if frames and frames[-1] == frame:
            states[-1] = on
            return
        if on == (states[-1] if states else False):
            return
        frames.append(frame)
        states.append(on)

    def close_idle(factory: _FactoryState, end_frame: int) -> None:
        if factory.idle_since is not None and end_frame > factory.idle_since:
            idle_intervals.append(_interval(factory, factory.idle_since, end_frame))
        factory.idle_since = None

    def close_repeating(factory: _FactoryState, end_frame: int) -> int | None:
        """The place of the closed stretch among `repeating_intervals`, if there is one."""
        since = factory.repeating_since
        factory.repeating_since = None
        if since is None or end_frame <= since:
            return None
        repeating_intervals.append(_interval(factory, since, end_frame))
        return len(repeating_intervals) - 1

    for (
        frame,
        _,
        kind,
        factory_id,
        team,
        unit_def,
        unit_type,
        count,
        child_id,
        x,
        z,
    ) in timeline_events:
        factory = factories.get(factory_id)
        if kind == "created":
            if factory is not None:
                _remove_counts(factory, team_busy, team_idle)
                close_idle(factory, frame)
                close_repeating(factory, frame)
                record_team(factory.team, frame)
                record_factory(factory_id, frame, owner=-1, state=_NOT_COUNTED)
                record_repeat(factory_id, frame, on=False)
            factories[factory_id] = _FactoryState(
                unit_id=factory_id,
                team=team,
                unit_def=unit_def,
                builder_unit=current_unit_name(unit_def),
                x=x,
                z=z,
            )
            continue

        if factory is None:
            continue

        old_team = factory.team
        was_finished = factory.finished
        was_busy = factory.is_busy()
        if kind in _ENDS_REPEATING:
            ended = close_repeating(factory, frame)
            if kind not in _VISITS:
                factory.ended_stretch = None
            elif factory.visit(frame):
                factory.ended_stretch = ended

        if kind == "finished":
            factory.finished = True
            if not factory.is_busy() and factory.idle_since is None:
                factory.idle_since = frame
        elif kind == "given":
            close_idle(factory, frame)
            if ally_teams.get(old_team) != ally_teams.get(team):
                factory.queue.clear()
                factory.active_builds.clear()
                factory.repeat = False
                record_repeat(factory_id, frame, on=False)
            factory.team = team
            if factory.finished and not factory.is_busy():
                factory.idle_since = frame
        elif kind == "destroyed":
            close_idle(factory, frame)
            _remove_counts(factory, team_busy, team_idle)
            del factories[factory_id]
            # ids are used again: what has this one next does not inherit the repeat
            record_repeat(factory_id, frame, on=False)
            record_team(old_team, frame)
            record_factory(factory_id, frame, owner=-1, state=_NOT_COUNTED)
            continue
        elif kind in _ORDER_KINDS:
            if count > 0:
                close_idle(factory, frame)
                factory.add_units(unit_type, count, kind)
                if factory.ended_stretch is not None:
                    stretch = repeating_intervals[factory.ended_stretch]
                    repeating_intervals[factory.ended_stretch] = replace(stretch, changed=True)
                    factory.ended_stretch = None
            elif count < 0:
                if factory.take_out(unit_type, -count, from_front=kind == _ORDER_NEXT):
                    emptied_frames.setdefault(factory_id, []).append(frame)
                if factory.finished and not factory.is_busy() and factory.idle_since is None:
                    factory.idle_since = frame
        elif kind == "repeat":
            factory.repeat = count > 0
            record_repeat(factory_id, frame, on=factory.repeat)
        elif kind == "started":
            close_idle(factory, frame)
            factory.active_builds.add(child_id)
        elif kind == "built":
            factory.active_builds.discard(child_id)
            factory.finish_unit(unit_type)
            if factory.finished and not factory.is_busy() and factory.idle_since is None:
                factory.idle_since = frame
        elif kind == "built_destroyed":
            factory.active_builds.discard(child_id)
            if factory.finished and not factory.is_busy() and factory.idle_since is None:
                factory.idle_since = frame
        elif kind == "idle":
            if not factory.active_builds:
                # the switch outlives the queue: what is ordered next repeats as well
                factory.queue.clear()
                if factory.finished and factory.idle_since is None:
                    factory.idle_since = frame

        if not factory.runs_on_repeat():
            close_repeating(factory, frame)
        elif factory.repeating_since is None:
            factory.repeating_since = frame

        now_finished = factory.finished
        now_busy = factory.is_busy()
        if old_team == factory.team and was_finished == now_finished and was_busy == now_busy:
            continue
        if was_finished:
            if was_busy:
                team_busy[old_team] -= 1
            else:
                team_idle[old_team] -= 1
        if not now_finished:
            state = _NOT_COUNTED
        elif now_busy:
            team_busy[factory.team] += 1
            state = _BUSY
        else:
            team_idle[factory.team] += 1
            state = _IDLE
        record_team(old_team, frame)
        if factory.team != old_team:
            record_team(factory.team, frame)
        record_factory(factory_id, frame, owner=factory.team if now_finished else -1, state=state)

    for factory in factories.values():
        close_idle(factory, until_frame)
        close_repeating(factory, until_frame)

    return FactoryTimeline(
        team_frames=team_frames,
        team_counts=team_counts,
        idle_intervals=idle_intervals,
        repeating_intervals=repeating_intervals,
        factory_frames=factory_frames,
        factory_states=factory_states,
        repeat_frames=repeat_frames,
        repeat_states=repeat_states,
        emptied_frames=emptied_frames,
    )


@dataclass(slots=True)
class _QueuedUnit:
    type: str
    once: bool = False  # repeat does not put it back
    found: bool = False  # the last visit found it in the queue


class _FactoryState:
    __slots__ = (
        "unit_id",
        "team",
        "unit_def",
        "builder_unit",
        "x",
        "z",
        "finished",
        "repeat",
        "queue",
        "visited",
        "active_builds",
        "idle_since",
        "repeating_since",
        "ended_stretch",
    )

    def __init__(
        self,
        unit_id: int,
        team: int,
        unit_def: str,
        builder_unit: str,
        x: float,
        z: float,
    ) -> None:
        self.unit_id = unit_id
        self.team = team
        self.unit_def = unit_def
        self.builder_unit = builder_unit
        self.x = x
        self.z = z
        self.finished = False
        self.repeat = False
        self.queue: list[_QueuedUnit] = []  # with the unit under construction, the first
        self.visited: int | None = None
        self.active_builds: set[int] = set()
        self.idle_since: int | None = None
        self.repeating_since: int | None = None
        self.ended_stretch: int | None = None  # the one the current visit ended

    def is_busy(self) -> bool:
        return bool(self.active_builds or self.queue)

    def add_units(self, unit_type: str, count: int, kind: str) -> None:
        """Queue `count` units where an order of `kind` puts them (`_ORDER_KINDS`). Whether
        an Alt click's are built once depends on the repeat at the click, not later."""
        if kind == _ORDER:
            self.queue.extend(_QueuedUnit(unit_type) for _ in range(count))
            return
        behind_current = kind == _ORDER_NEXT and self.repeat
        once = kind == _ORDER_INSERTED or self.repeat
        place = 1 if behind_current and self.queue else 0
        self.queue[place:place] = [_QueuedUnit(unit_type, once=once) for _ in range(count)]

    def take_out(self, unit_type: str, count: int, *, from_front: bool) -> bool:
        """Take up to `count` units of a type out of the queue. Whether the last of those the
        visit found there was among them."""
        places = [place for place, unit in enumerate(self.queue) if unit.type == unit_type]
        taken = places[:count] if from_front else places[-count:]
        took_found = any(self.queue[place].found for place in taken)
        for place in reversed(taken):
            del self.queue[place]
        return took_found and not any(unit.found for unit in self.queue)

    def finish_unit(self, unit_type: str) -> None:
        """Take the unit just built off the queue. Repeat puts it back at the end."""
        for place, unit in enumerate(self.queue):
            if unit.type != unit_type:
                continue
            del self.queue[place]
            if self.repeat and not unit.once:
                self.queue.append(unit)
            return

    def visit(self, frame: int) -> bool:
        """Note what the queue holds when a player comes back to the factory. Whether they do
        with this click, or are still at it."""
        comes_back = self.visited is None or frame - self.visited > FACTORY_LOOK_FRAMES
        if comes_back:
            for unit in self.queue:
                unit.found = True
        self.visited = frame
        return comes_back

    def runs_on_repeat(self) -> bool:
        return self.finished and self.repeat and bool(self.queue)


def _interval(factory: _FactoryState, start_frame: int, end_frame: int) -> IdleInterval:
    return IdleInterval(
        team=factory.team,
        unit_id=factory.unit_id,
        unit_def=factory.unit_def,
        builder_unit=factory.builder_unit,
        x=factory.x,
        z=factory.z,
        start_frame=start_frame,
        end_frame=end_frame,
    )


def _remove_counts(
    factory: _FactoryState, team_busy: Counter[int], team_idle: Counter[int]
) -> None:
    if not factory.finished:
        return
    if factory.is_busy():
        team_busy[factory.team] -= 1
    else:
        team_idle[factory.team] -= 1


def _type_of(unit: str) -> str:
    return unit_role(current_unit_name(unit))


@lru_cache(maxsize=256)
def _cached_metal_costs(content_dir: str, game_version: str) -> dict[str, float]:
    unit_defs = game_unit_defs(Path(content_dir), game_version)
    costs: dict[str, float] = {}
    for name, unit in unit_defs.items():
        cost = float(unit.number("metalcost"))
        costs[name] = cost
        costs[current_unit_name(name)] = cost
    return costs


#: ``(frame, rank, kind, factory_id, team, unit_def, unit_type, count, child_id, x, z)``
type _FactoryEvent = tuple[int, int, str, int, int, str, str, int, int, float, float]


def _collect_factory_events(
    events: pl.DataFrame,
    factory_orders: pl.DataFrame,
    factory_def_set: set[str],
    repeats: pl.DataFrame | None,
) -> list[_FactoryEvent]:
    """Merge factory life, orders, unit builds, idle lines, and repeats into sorted
    tuples."""
    collected: list[_FactoryEvent] = []
    live_factory_ids: set[int] = set()
    all_factory_ids: set[int] = set()

    if events.height > 0:
        has_builder = "builder" in events.columns
        has_x = "x" in events.columns
        has_z = "z" in events.columns
        select_columns = ["frame", "kind", "unit_id", "unit_def", "team"]
        if has_builder:
            select_columns.append("builder")
        if has_x:
            select_columns.append("x")
        if has_z:
            select_columns.append("z")

        # First pass: factory life + idle events, plus track child units built by factories.
        life_kinds = {"created", "finished", "given", "destroyed", "idle"}
        active_children: dict[int, tuple[int, str]] = {}  # child_id -> (factory_id, unit_type)

        for row in events.select(select_columns).iter_rows(named=True):
            kind = str(row["kind"])
            if kind not in life_kinds:
                continue
            frame = int(row["frame"])
            unit_id = int(row["unit_id"])
            unit_def = str(row["unit_def"]) if row["unit_def"] is not None else ""
            team = int(row["team"]) if row["team"] is not None else -1
            is_factory_def = (
                unit_def in factory_def_set or current_unit_name(unit_def) in factory_def_set
            )

            if kind == "created":
                if is_factory_def:
                    live_factory_ids.add(unit_id)
                    all_factory_ids.add(unit_id)
                    x = float(row["x"]) if has_x and row["x"] is not None else 0.0
                    z = float(row["z"]) if has_z and row["z"] is not None else 0.0
                    collected.append(
                        (frame, _RANK_LIFE, "created", unit_id, team, unit_def, "", 0, -1, x, z)
                    )
                else:
                    live_factory_ids.discard(unit_id)
                if has_builder and row["builder"] is not None:
                    builder_id = int(row["builder"])
                    if builder_id in live_factory_ids:
                        child_type = _type_of(unit_def)
                        active_children[unit_id] = (builder_id, child_type)
                        collected.append(
                            (
                                frame,
                                _RANK_STARTED,
                                "started",
                                builder_id,
                                -1,
                                "",
                                child_type,
                                1,
                                unit_id,
                                0.0,
                                0.0,
                            )
                        )
            elif kind == "finished":
                if unit_id in live_factory_ids:
                    collected.append(
                        (
                            frame,
                            _RANK_LIFE,
                            "finished",
                            unit_id,
                            team,
                            unit_def,
                            "",
                            0,
                            -1,
                            0.0,
                            0.0,
                        )
                    )
                child = active_children.pop(unit_id, None)
                if child is not None:
                    builder_id, child_type = child
                    collected.append(
                        (
                            frame,
                            _RANK_BUILT,
                            "built",
                            builder_id,
                            -1,
                            "",
                            child_type,
                            1,
                            unit_id,
                            0.0,
                            0.0,
                        )
                    )
            elif kind == "given":
                if unit_id in live_factory_ids:
                    collected.append(
                        (frame, _RANK_LIFE, "given", unit_id, team, unit_def, "", 0, -1, 0.0, 0.0)
                    )
            elif kind == "destroyed":
                if unit_id in live_factory_ids:
                    collected.append(
                        (
                            frame,
                            _RANK_DEATH,
                            "destroyed",
                            unit_id,
                            team,
                            unit_def,
                            "",
                            0,
                            -1,
                            0.0,
                            0.0,
                        )
                    )
                    live_factory_ids.discard(unit_id)
                child = active_children.pop(unit_id, None)
                if child is not None:
                    builder_id, child_type = child
                    collected.append(
                        (
                            frame,
                            _RANK_BUILT,
                            "built_destroyed",
                            builder_id,
                            -1,
                            "",
                            child_type,
                            1,
                            unit_id,
                            0.0,
                            0.0,
                        )
                    )
            elif kind == "idle":
                if unit_id in live_factory_ids:
                    collected.append(
                        (frame, _RANK_IDLE, "idle", unit_id, team, unit_def, "", 0, -1, 0.0, 0.0)
                    )

    #: The player's commands, each after its place in the replay's stream.
    commands: list[tuple[int, _FactoryEvent]] = []
    if factory_orders.height > 0 and all_factory_ids:
        for frame, builder_id, unit, count, sequence, alt, inserted in factory_orders.select(
            *("frame", "builder_id", "unit", "count"),
            _column_or(factory_orders, "seq", 0),
            _column_or(factory_orders, "alt", False),
            _column_or(factory_orders, "inserted", False),
        ).iter_rows():
            if builder_id is None or unit is None or count is None:
                continue
            fid = int(builder_id)
            if fid not in all_factory_ids:
                continue
            commands.append(
                (
                    sequence,
                    (
                        int(frame),
                        _RANK_ORDER,
                        _order_kind(alt, inserted),
                        fid,
                        -1,
                        "",
                        _type_of(str(unit)),
                        int(count),
                        -1,
                        0.0,
                        0.0,
                    ),
                )
            )

    if repeats is not None and repeats.height > 0 and all_factory_ids:
        for frame, factory_id, on, sequence in repeats.select(
            "frame", "factory", "on", _column_or(repeats, "seq", 0)
        ).iter_rows():
            if factory_id is None:
                continue
            fid = int(factory_id)
            if fid not in all_factory_ids:
                continue
            commands.append(
                (
                    sequence,
                    (
                        int(frame),
                        _RANK_ORDER,
                        "repeat",
                        fid,
                        -1,
                        "",
                        "",
                        1 if on else 0,
                        -1,
                        0.0,
                        0.0,
                    ),
                )
            )

    commands.sort(key=lambda item: item[0])
    collected.extend(event for _, event in commands)
    collected.sort(key=lambda item: (item[0], item[1]))
    return collected


def _order_kind(alt: bool, inserted: bool) -> str:
    if not alt:
        return _ORDER
    return _ORDER_INSERTED if inserted else _ORDER_NEXT


def _column_or(rows: pl.DataFrame, name: str, default: int | bool) -> pl.Expr:
    return pl.col(name) if name in rows.columns else pl.lit(default).alias(name)
