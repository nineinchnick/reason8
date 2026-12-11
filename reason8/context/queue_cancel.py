"""Builder queue-cancellation checkpoints and scalars.

Extracts post-``drop`` decision checkpoints from state-v8 ``queues`` tables for human
mobile builders (commanders and T1/T2 construction units: non-static with non-empty
``build_options`` in ``state.game.parquet``; factories, static construction turrets, and
rezbots are excluded).

At each post-``drop`` checkpoint (a builder just finished an order and still has at least
one order remaining in its queue):

- ``cancel = 1`` if followed before the next queued order finishes by a true
  different-order replacement or ``STOP`` (handling the four verified ``queues``
  encoding pitfalls: front-insertions preserving ``before`` or ``before[1:]`` at the
  tail, tail-shortening edits where ``after[0] == before[0]``, normal last-order
  completions ``len(before) == 1 -> len(after) == 0``, and 1-to-1 different-order
  replacements encoded as ``change == "head"``, normalizing ``[REPAIR, GUARD]`` as
  ``GUARD``).
- ``cancel = 0`` if the builder finishes the next queued order without a true
  cancellation.

Negative (``cancel = 0``) checkpoints are deterministically subsampled 1-in-10 by
``blake2b`` hash of ``(replay, unit_id, frame)`` with ``sample_weight = 10.0``, while
all positive (``cancel = 1``) checkpoints are kept with ``sample_weight = 1.0``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from reason8.game.versions import current_unit_name
from reason8.headless import tables as state_tables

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


def _normalize_queue(queue: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Collapse adjacent engine-inserted ``[REPAIR, GUARD]`` pairs into ``[GUARD]``."""
    normalized: list[dict[str, Any]] = []
    index = 0
    length = len(queue)
    while index < length:
        current = queue[index]
        if (
            index + 1 < length
            and int(current["command"]) == CMD_REPAIR
            and int(queue[index + 1]["command"]) == CMD_GUARD
        ):
            normalized.append(dict(queue[index + 1]))
            index += 2
            continue
        normalized.append(dict(current))
        index += 1
    return normalized


def _canonical_command(command: int) -> int:
    """Normalize ``REPAIR`` and ``GUARD`` to ``GUARD`` when comparing head replacements."""
    return CMD_GUARD if command == CMD_REPAIR else command


def _order_key(order: Mapping[str, Any]) -> tuple[int, tuple[int, ...]]:
    return int(order["command"]), tuple(int(param) for param in (order.get("params") or ()))


def _orders_match(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    first_cmd = int(first["command"])
    second_cmd = int(second["command"])
    if _canonical_command(first_cmd) == CMD_GUARD and _canonical_command(second_cmd) == CMD_GUARD:
        return True
    return _order_key(first) == _order_key(second)


def _queue_keys(queue: Sequence[Mapping[str, Any]]) -> list[tuple[int, tuple[int, ...]]]:
    return [_order_key(order) for order in queue]


def _is_front_insertion(
    before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]]
) -> bool:
    """Whether ``after`` keeps ``before`` or ``before[1:]`` intact at its tail."""
    before_keys = _queue_keys(before)
    after_keys = _queue_keys(after)
    if len(after_keys) > len(before_keys) and after_keys[-len(before_keys) :] == before_keys:
        return True
    if (
        len(before_keys) >= 2
        and len(after_keys) >= len(before_keys)
        and after_keys[-(len(before_keys) - 1) :] == before_keys[1:]
    ):
        return True
    return False


def _label_checkpoint(
    start_index: int,
    teams: Sequence[int],
    changes: Sequence[str],
    droppeds: Sequence[int],
    norm_queues: Sequence[list[dict[str, Any]]],
) -> int | None:
    """Label the post-``drop`` checkpoint at `start_index` as ``1`` (cancelled), ``0``
    (completed), or ``None`` (censored before outcome observed)."""
    checkpoint_team = teams[start_index]
    for index in range(start_index + 1, len(changes)):
        if teams[index] != checkpoint_team:
            return None
        before = norm_queues[index - 1]
        after = norm_queues[index]
        if _queue_keys(after) == _queue_keys(before):
            continue
        change = changes[index]
        dropped = droppeds[index]
        if change == "drop" and dropped >= 1:
            return 0
        if not after:
            return 0 if len(before) == 1 else 1
        if change == "drop":
            continue
        if change == "head":
            if _canonical_command(int(after[0]["command"])) != _canonical_command(
                int(before[0]["command"])
            ):
                return 1
            continue
        if _orders_match(after[0], before[0]):
            continue
        if _is_front_insertion(before, after):
            continue
        return 1
    return None


def extract_queue_cancel_checkpoints(
    queues: pl.DataFrame,
    events: pl.DataFrame,
    game: pl.DataFrame,
    replay: str,
    *,
    subsample: bool = True,
    until_frame: int | None = None,
    allowed_teams: set[int] | None = None,
) -> list[QueueCancelCheckpoint]:
    """Extract labeled post-``drop`` queue-cancellation checkpoints for one game.

    `queues` is the game's ``state.queues.parquet`` table, `events` is
    ``state.events.parquet``, and `game` is ``state.game.parquet``.
    """
    if queues.height == 0 or events.height == 0 or game.height == 0:
        return []
    builder_defs = mobile_builder_defs(game)
    if not builder_defs:
        return []
    teams_filter = human_teams(game) if allowed_teams is None else allowed_teams
    if not teams_filter:
        return []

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
    expanded = state_tables.expand_queues(filtered)

    checkpoints: list[QueueCancelCheckpoint] = []
    for (unit_id_key,), group in expanded.group_by("unit_id", maintain_order=True):
        unit_id = int(unit_id_key)
        unit_def = unit_defs[unit_id]
        builder_unit = current_unit_name(unit_def)
        frames = [int(frame) for frame in group["frame"].to_list()]
        teams = [int(team) for team in group["team"].to_list()]
        changes = [str(change) for change in group["change"].to_list()]
        droppeds = [
            int(dropped) if dropped is not None else 0 for dropped in group["dropped"].to_list()
        ]
        raw_queues = group["queue"].to_list()
        norm_queues = [_normalize_queue(queue) for queue in raw_queues]

        for index in range(len(frames)):
            frame = frames[index]
            if until_frame is not None and frame > until_frame:
                break
            team = teams[index]
            if team not in teams_filter:
                continue
            if changes[index] != "drop" or droppeds[index] < 1:
                continue
            if index == 0:
                continue
            before_raw = raw_queues[index - 1]
            before_norm = norm_queues[index - 1]
            after_norm = norm_queues[index]
            if not before_norm or not after_norm:
                continue
            if _queue_keys(before_norm) == _queue_keys(after_norm):
                continue
            finished_idx = min(droppeds[index] - 1, len(before_raw) - 1)
            finished_cmd = int(before_raw[finished_idx]["command"])
            next_cmd = int(after_norm[0]["command"])

            label = _label_checkpoint(index, teams, changes, droppeds, norm_queues)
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
