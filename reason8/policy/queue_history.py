"""Information available when a builder finishes an order with more to do."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

import polars as pl

from reason8.context import builders
from reason8.context.queue_cancel import QueueCancelCheckpoint
from reason8.context.table import OTHER
from reason8.models.ngram import START
from reason8.openings.dataset import STEP_FRAMES
from reason8.openings.extract import unit_role
from reason8.paths import file_date
from reason8.replays import tables as replay_tables


def player_commands(replay: str) -> pl.DataFrame:
    """Resolve selections once for both the outcome evidence and idle builders."""
    day = file_date(replay)
    source = replay_tables.open_source(
        since=day,
        until=day + timedelta(days=1) if day else None,
        replays=[replay],
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
    )
    return (
        builders.command_units(
            source.scan(replay_tables.COMMANDS).select(*builders.COMMAND_COLUMNS, "command_id"),
            source.scan(replay_tables.SELECTIONS),
        )
        .select(
            "replay",
            "frame",
            "seq",
            "team",
            "targets",
            "command",
            "command_id",
            "params",
            "options",
            "inserted",
        )
        .collect()
    )


def idle_power(
    replay: str, version: str, commands: pl.DataFrame, events: pl.DataFrame, types: pl.DataFrame
) -> pl.DataFrame:
    """Use the same idle transitions as the ordinary decision table."""
    games = pl.DataFrame({"replay": [replay], "game": [version]})
    lives = builders.unit_lives(events).collect()
    ids = builders.builder_unit_ids(lives, types, games)
    transitions = builders.transitions_of(commands, events, ids)
    power = builders.idle_build_power(transitions, lives, types, games)
    return power.with_columns(
        pl.sum_horizontal(builders.power_columns("idle_build_power")).alias("idle_build_power")
    )


def order_rows(policy: pl.LazyFrame) -> pl.DataFrame:
    """Keep every recipient and every click. The step projection loses both."""
    return (
        policy.filter(pl.col("answer").is_not_null())
        .select("match_id", "player_slot", "frame", "decision_index", "builder_id", "answer")
        .collect()
    )


@dataclass
class History:
    steps: int
    previous: str
    builder_previous: str
    ordered: Counter[str]


def histories(
    checkpoints: Sequence[QueueCancelCheckpoint],
    orders: pl.DataFrame,
    resets: pl.DataFrame,
    roles: set[str],
) -> dict[int, History]:
    """Replay OrderHistory.Record through the completion frame, before the next update.

    Each decision counts once for the player, even if it reached several builders.
    Unit IDs may be reused or change owners during a game.
    """
    result = {}
    for team in {checkpoint.team for checkpoint in checkpoints}:
        positions = sorted(
            (cp.frame, index, cp.unit_id) for index, cp in enumerate(checkpoints) if cp.team == team
        )
        rows = (
            orders.filter(pl.col("player_slot") == team)
            .sort("frame", "decision_index")
            .select("frame", "decision_index", "builder_id", "answer")
            .iter_rows()
        )
        changes = iter(resets.sort("frame").select("frame", "unit_id").iter_rows())
        reset = next(changes, None)
        order = next(rows, None)
        by_builder = {}
        ordered = Counter()
        previous = START
        steps = 0
        last_decision = None
        last_frame = 0
        for frame, index, unit_id in positions:
            while order is not None and order[0] <= frame:
                when, decision, builder, answer = order
                while reset is not None and reset[0] <= when:
                    by_builder.pop(reset[1], None)
                    reset = next(changes, None)
                if builder is not None:
                    by_builder[builder] = answer
                if decision != last_decision:
                    if answer != previous or when - last_frame > STEP_FRAMES:
                        steps += 1
                    previous = answer
                    last_frame = when
                    last_decision = decision
                    role = answer if answer in builders.JOBS else unit_role(answer)
                    ordered[role if role in roles or role in builders.JOBS else OTHER] += 1
                order = next(rows, None)
            while reset is not None and reset[0] <= frame:
                by_builder.pop(reset[1], None)
                reset = next(changes, None)
            result[index] = History(steps, previous, by_builder.get(unit_id, START), ordered.copy())
    return result
