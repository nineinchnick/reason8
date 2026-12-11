"""Builder queue-cancellation checkpoints and scalars.

Extracts post-``drop`` decision checkpoints from state-v8 ``queues`` tables for human
mobile builders (commanders and T1/T2 construction units: non-static with non-empty
``build_options`` in ``state.game.parquet``; factories, static construction turrets, and
rezbots are excluded).

Follow the first remaining order through temporary inserts and engine rewrites. A
matching player STOP or replacement means cancel (1). A finished structure at the
ordered site or a drop advancing past a finite job means keep (0). Omit unresolved
outcomes, including unexplained empty queues and edits beyond the replay cutoff.

Negative (``cancel = 0``) checkpoints are deterministically subsampled 1-in-10 by
``blake2b`` hash of ``(replay, unit_id, frame)`` with ``sample_weight = 10.0``, while
all positive (``cancel = 1``) checkpoints are kept with ``sample_weight = 1.0``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import polars as pl

from reason8.game.versions import current_unit_name
from reason8.replays import tables as replay_tables

QUEUE_CANCEL_NUMERIC = (
    "remaining_queue_len",
    "next_is_same_as_finished",
    "next_is_open_ended",
    "next_is_job",
)

CANCEL_SUBSAMPLE_MOD = 10
CANCEL_NEGATIVE_WEIGHT = 10.0
CANCEL_POSITIVE_WEIGHT = 1.0

# Engine command ids (reason8/replays/codes.py).
CMD_STOP = 0
CMD_MOVE = 10
CMD_PATROL = 15
CMD_FIGHT = 16
CMD_GUARD = 25
CMD_REPAIR = 40
CMD_RECLAIM = 90
CMD_RESURRECT = 125

OPEN_ENDED_COMMANDS = frozenset({CMD_GUARD, CMD_PATROL})
JOB_COMMANDS = frozenset(
    {CMD_REPAIR, CMD_RECLAIM, CMD_GUARD, CMD_RESURRECT, CMD_MOVE, CMD_PATROL, CMD_FIGHT}
)


@dataclass(frozen=True)
class QueueCancelCheckpoint:
    """One labeled post-``drop`` queue-cancellation checkpoint for a mobile builder."""

    team: int
    unit_id: int
    unit_def: str
    builder_unit: str
    frame: int
    cancel: int
    sample_weight: float
    remaining_queue_len: int
    next_is_same_as_finished: bool
    next_is_open_ended: bool
    next_is_job: bool

    def scalars(self) -> tuple[float, float, float, float]:
        """The 4 raw ``QUEUE_CANCEL_NUMERIC`` scalar values."""
        return (
            float(self.remaining_queue_len),
            1.0 if self.next_is_same_as_finished else 0.0,
            1.0 if self.next_is_open_ended else 0.0,
            1.0 if self.next_is_job else 0.0,
        )


def keep_negative_checkpoint(replay: str, unit_id: int, frame: int) -> bool:
    """Deterministic 1-in-10 subsampling predicate for ``cancel = 0`` checkpoints."""
    digest = hashlib.blake2b(f"{replay}|{unit_id}|{frame}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % CANCEL_SUBSAMPLE_MOD == 0


def mobile_builder_defs(game: pl.DataFrame) -> set[str]:
    """Unit definition names that are mobile builders (not static, non-empty build_options)."""
    if game.height == 0 or "unit_defs" not in game.columns:
        return set()
    unit_defs = game["unit_defs"][0]
    if unit_defs is None or len(unit_defs) == 0:
        return set()
    return {
        str(entry["name"])
        for entry in unit_defs
        if not entry.get("static") and len(entry.get("build_options") or ()) > 0
    }


def human_teams(game: pl.DataFrame) -> set[int]:
    """Team ids of non-AI, non-Gaia human players from ``state.game.parquet``."""
    if game.height == 0 or "teams" not in game.columns:
        return set()
    teams = game["teams"][0]
    if teams is None or len(teams) == 0:
        return set()
    return {int(entry["team"]) for entry in teams if not entry.get("ai") and not entry.get("gaia")}


class _Order(NamedTuple):
    command: int
    target: tuple[int, ...]


def _order(command: int, params: Sequence[float]) -> _Order:
    """Compare replay targets at the precision written by the queue exporter."""
    if command < 0 and len(params) >= 3:
        # A site is x, z. Terrain height can change while a build is queued.
        params = (params[0], params[2])
    elif command in (CMD_RECLAIM, CMD_REPAIR, CMD_RESURRECT) and len(params) == 5:
        # An area job gains a temporary unit or feature id ahead of x, y, z, radius.
        params = params[1:]
    return _Order(command, tuple(round(value) for value in params))


def _normalize_queue(queue: Sequence[_Order]) -> list[_Order]:
    """Ignore the repair the engine puts in front of a guard."""
    return [
        order
        for index, order in enumerate(queue)
        if not (
            order.command == CMD_REPAIR
            and index + 1 < len(queue)
            and queue[index + 1].command == CMD_GUARD
        )
    ]


def _canonical_command(command: int) -> int:
    """The same-job input treats repairs and guards alike, even on different targets."""
    return CMD_GUARD if command == CMD_REPAIR else command


type _BuildKey = tuple[int, int, _Order]  # team, builder, build at a particular site
type _CommandKey = tuple[int, int, int]  # team, builder, frame


def _completed_builds(events: pl.DataFrame, game: pl.DataFrame) -> dict[_BuildKey, list[int]]:
    """Index finishes by the builder and site from the corresponding creation.

    Events are in frame order. A unit id may be reused, and a structure may have
    started before the queue checkpoint was written.
    """
    build_commands = {entry["name"]: -entry["unit_def_id"] for entry in game["unit_defs"][0]}
    started: dict[int, _BuildKey] = {}
    finished: dict[_BuildKey, list[int]] = {}
    for kind, frame, unit_id, name, team, builder, x, z in events.select(
        "kind", "frame", "unit_id", "unit_def", "team", "builder", "x", "z"
    ).iter_rows():
        if kind == "created":
            started.pop(unit_id, None)
            if builder is not None and name in build_commands and x is not None and z is not None:
                started[unit_id] = team, builder, _Order(build_commands[name], (x, z))
        elif kind == "finished":
            key = started.pop(unit_id, None)
            if (
                key is not None
                and key[0] == team
                and key[2].command == build_commands.get(name)
                and key[2].target == (x, z)
            ):
                finished.setdefault(key, []).append(frame)
        elif kind == "destroyed":
            started.pop(unit_id, None)
    return finished


def _player_orders(
    commands: pl.DataFrame | None, builders: set[int]
) -> dict[_CommandKey, set[_Order]]:
    """Direct orders reaching each builder in the frame of a queue edit.

    The widget flushes changes each frame. A nearby command, a shift-queued
    addition or an INSERT is insufficient evidence of a replacement.
    """
    if commands is None or commands.is_empty():
        return {}
    direct = (
        commands.filter(
            ~pl.col("inserted"),
            (pl.col("options") & (replay_tables.SHIFT | replay_tables.INTERNAL)) == 0,
            pl.col("frame").is_not_null(),
        )
        .select("team", "targets", "frame", "command_id", "params")
        .explode("targets")
        .filter(pl.col("targets").is_in(builders))
    )
    orders: dict[_CommandKey, set[_Order]] = {}
    for team, builder, frame, command, params in direct.iter_rows():
        if command is not None and None not in (params or ()):
            orders.setdefault((team, builder, frame), set()).add(_order(command, params or ()))
    return orders


@dataclass(frozen=True)
class _QueueChange:
    frame: int
    team: int
    change: str
    dropped: int
    queue: list[_Order]


def _queue_changes(group: pl.DataFrame) -> list[_QueueChange]:
    """Apply the same deltas as expand_queues, sharing unchanged orders across rows."""
    queue: list[_Order] = []
    changes = []
    for frame, team, change, dropped, orders in group.select(
        "frame", "team", "change", "dropped", "orders"
    ).iter_rows():
        added = [_order(order["command"], order["params"]) for order in orders]
        if change == "head":
            queue = added + queue[1:]
        elif change == "drop":
            queue = queue[dropped:] + added
        else:
            queue = added
        changes.append(_QueueChange(frame, team, change, dropped or 0, queue))
    return changes


def _label_checkpoint(
    start_index: int,
    changes: Sequence[_QueueChange],
    unit_id: int,
    original: _Order,
    finishes: dict[_BuildKey, list[int]],
    player_orders: dict[_CommandKey, set[_Order]],
) -> int | None:
    """Follow the original order until it finishes, is cancelled or becomes ambiguous."""
    start = changes[start_index]
    position = start.queue.index(original)
    completed = next(
        (
            frame
            for frame in finishes.get((start.team, unit_id, original), ())
            if frame >= start.frame
        ),
        None,
    )
    for index in range(start_index + 1, len(changes)):
        edit = changes[index]
        if edit.team != start.team:
            return None
        if completed is not None and completed <= edit.frame:
            return 0
        after = edit.queue
        if edit.change == "drop" and edit.dropped <= position:
            # The export counts raw orders, including any temporary repair.
            position -= edit.dropped
            continue
        if edit.change == "head" and position > 0:
            continue
        if edit.change == "set" and original in after:
            # A front insertion or tail edit kept the order. Repeated copies
            # make its new position ambiguous.
            if after.count(original) > 1:
                return None
            position = after.index(original)
            continue
        if edit.change == "head" and after[0] == original:
            continue

        issued = player_orders.get((start.team, unit_id, edit.frame), ())
        if issued and (
            _Order(CMD_STOP, ()) in issued or (after and _normalize_queue(after)[0] in issued)
        ):
            return 1
        if edit.change == "drop":
            # A build can be dropped because its site became blocked. Only
            # the matching finish above establishes its completion.
            return 0 if original.command in JOB_COMMANDS - OPEN_ENDED_COMMANDS else None
        if edit.change == "head" and original.command == after[0].command == CMD_MOVE:
            # The engine rewrites the next waypoint of a move.
            original = after[0]
            continue
        return None
    # A finish itself can be the last observation inside the trusted interval.
    return 0 if completed is not None else None


def extract_queue_cancel_checkpoints(
    queues: pl.DataFrame,
    events: pl.DataFrame,
    game: pl.DataFrame,
    replay: str,
    *,
    commands: pl.DataFrame | None = None,
    subsample: bool = True,
    until_frame: int | None = None,
    allowed_teams: set[int] | None = None,
) -> list[QueueCancelCheckpoint]:
    """Extract labeled post-``drop`` queue-cancellation checkpoints for one game.

    `queues` is the game's ``state.queues.parquet`` table, `events` is
    ``state.events.parquet``, and `game` is ``state.game.parquet``. The commands are the
    replay's builders.command_units result. Without them, only keeps can be proven.
    """
    if queues.height == 0 or events.height == 0 or game.height == 0:
        return []
    builder_defs = mobile_builder_defs(game)
    if not builder_defs:
        return []
    teams_filter = human_teams(game) if allowed_teams is None else allowed_teams
    if not teams_filter:
        return []

    if until_frame is not None:
        queues = queues.filter(pl.col("frame") <= until_frame)
        events = events.filter(pl.col("frame") <= until_frame)
        if commands is not None and not commands.is_empty():
            commands = commands.filter(pl.col("frame") <= until_frame)
    created = events.filter(pl.col("kind") == "created").select("unit_id", "unit_def")
    unit_defs: dict[int, str] = {
        int(unit_id): str(unit_def)
        for unit_id, unit_def in created.iter_rows()
        if unit_def is not None and str(unit_def) in builder_defs
    }
    if not unit_defs:
        return []

    filtered = queues.filter(pl.col("unit_id").is_in(list(unit_defs)))
    if filtered.height == 0:
        return []
    finishes = _completed_builds(events, game)
    player_orders = _player_orders(commands, set(unit_defs))

    checkpoints: list[QueueCancelCheckpoint] = []
    for (unit_id_key,), group in filtered.group_by("unit_id", maintain_order=True):
        unit_id = int(unit_id_key)
        unit_def = unit_defs[unit_id]
        builder_unit = current_unit_name(unit_def)
        changes = _queue_changes(group)
        for index, edit in enumerate(changes):
            frame, team = edit.frame, edit.team
            if team not in teams_filter or edit.change != "drop" or not edit.dropped or not index:
                continue
            before = changes[index - 1]
            if before.team != team or not before.queue or not edit.queue:
                continue
            after_norm = _normalize_queue(edit.queue)
            if _normalize_queue(before.queue) == after_norm:
                continue
            finished_cmd = before.queue[edit.dropped - 1].command
            next_cmd = after_norm[0].command
            label = _label_checkpoint(
                index, changes, unit_id, after_norm[0], finishes, player_orders
            )
            if label is None:
                continue
            if label == 0:
                if subsample and not keep_negative_checkpoint(replay, unit_id, frame):
                    continue
                weight = CANCEL_NEGATIVE_WEIGHT if subsample else 1.0
            else:
                weight = CANCEL_POSITIVE_WEIGHT

            checkpoints.append(
                QueueCancelCheckpoint(
                    team=team,
                    unit_id=unit_id,
                    unit_def=unit_def,
                    builder_unit=builder_unit,
                    frame=frame,
                    cancel=label,
                    sample_weight=weight,
                    remaining_queue_len=len(after_norm),
                    next_is_same_as_finished=(
                        _canonical_command(next_cmd) == _canonical_command(finished_cmd)
                    ),
                    next_is_open_ended=next_cmd in OPEN_ENDED_COMMANDS,
                    next_is_job=next_cmd in JOB_COMMANDS,
                )
            )

    checkpoints.sort(key=lambda item: (item.team, item.frame, item.unit_id))
    return checkpoints
