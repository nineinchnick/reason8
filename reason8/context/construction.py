"""One player's direct commands in replay order, including moves before construction.

The v4 table has one row per order and builder. Here the selection stays together.
Commands to other units remain in the stream so an intervening action is observable.
Only earlier frames may supply inputs when predicting the next command frame.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import date, timedelta
from itertools import groupby
from pathlib import Path
from typing import Literal

import polars as pl

from reason8.context import views_sql
from reason8.context.builders import command_units
from reason8.context.table import state_dir, state_stem
from reason8.headless import tables as state_tables
from reason8.openings.dataset import STEP_FRAMES
from reason8.replays import tables as replay_tables


@dataclass(frozen=True, slots=True)
class Constructor:
    """Identify a completed unit across transfers and distinguish reused unit IDs."""

    unit_id: int
    finished: int
    name: str


@dataclass(frozen=True, slots=True)
class PlayerCommand:
    """An issued order. Its recipients and target are answers, not prior state."""

    seq: int
    command: str
    command_id: int
    selection: tuple[int, ...]
    constructors: tuple[Constructor, ...]
    shift: bool
    action: Literal["move", "place", "other"]
    target: tuple[float, float] | None


@dataclass(frozen=True, slots=True)
class CommandFrame:
    frame: int
    team: int
    player: int
    available: tuple[Constructor, ...]
    orders: tuple[PlayerCommand, ...]


def decision_frames(frames: Iterable[CommandFrame]) -> Iterator[CommandFrame]:
    """Make training answers from one replay, preserving the first frame's state.

    Consecutive unshifted updates to the same group replace the destination.
    Keep the first sequence number and time. Only the answer uses the final point.
    Buffer the replay so a later correction cannot mutate an already emitted frame.
    """
    decisions: list[tuple[CommandFrame, list[PlayerCommand]]] = []
    # Each player has at most one open move, even when teams' commands interleave.
    pending: dict[tuple[int, int], tuple[int, list[PlayerCommand]]] = {}
    for moment in frames:
        key = moment.team, moment.player
        orders: list[PlayerCommand] = []
        for order in moment.orders:
            previous = pending.pop(key, None)
            if order.action == "move" and not order.shift:
                if previous is not None:
                    last_frame, earlier = previous
                    if (
                        moment.frame - last_frame <= STEP_FRAMES
                        and earlier[-1].constructors == order.constructors
                    ):
                        earlier[-1] = replace(earlier[-1], target=order.target)
                        pending[key] = moment.frame, earlier
                        continue
                pending[key] = moment.frame, orders
            orders.append(order)
        if orders:
            decisions.append((moment, orders))
    for moment, orders in decisions:
        yield replace(moment, orders=tuple(orders))


def replay_frames(replay: str, *, end_frame: int) -> Iterator[CommandFrame]:
    """Pair a cached replay with its state events. Supply the trusted exclusive cutoff."""
    day = date.fromisoformat(replay[:10])
    source = replay_tables.open_source(
        replay_tables.tables_dir(),
        since=day,
        until=day + timedelta(days=1),
        replays=[replay],
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
        log=lambda _: None,
    )
    stem = state_stem(state_dir(), replay)
    yield from command_frames(
        source.scan(replay_tables.COMMANDS, [replay]),
        source.scan(replay_tables.SELECTIONS, [replay]),
        pl.scan_parquet(state_tables.table_path(stem, "events")),
        pl.read_parquet(state_tables.table_path(stem, "game"), columns=["teams", "unit_defs"]),
        end_frame=end_frame,
    )


def _available(
    packets: pl.DataFrame, changes: pl.DataFrame
) -> dict[tuple[int, int], dict[int, Constructor]]:
    """Each team's constructors before each command frame, in order of joining it."""
    changes = changes.with_row_index("event_order")
    finishes = changes.filter(pl.col("kind") == "finished").select(
        "event_order", "unit_id", "frame", "unit_def"
    )
    constructors = {
        index: Constructor(unit_id, frame, name)
        for index, unit_id, frame, name in finishes.iter_rows()
    }
    available = defaultdict(dict)
    with views_sql.temporary_database() as connection:
        views_sql.table_of(connection, "moments", packets.select("frame", "team").unique())
        views_sql.table_of(connection, "changes", changes.drop("unit_def"))
        query = Path(__file__).parent / "sql" / "construction" / "available.sql"
        for frame, team, finish in connection.execute(query.read_text()).fetchall():
            unit = constructors[finish]
            available[frame, team][unit.unit_id] = unit
    return available


def command_frames(
    commands: pl.LazyFrame,
    selections: pl.LazyFrame,
    events: pl.LazyFrame,
    game: pl.DataFrame,
    *,
    end_frame: int,
) -> Iterator[CommandFrame]:
    """Read one replay through the frame before `end_frame`.

    Pass replay commands and selections, state events and the single state game row.
    Leave out teams with multiple direct senders. A mixed army selection remains
    visible as context, but choosing just its constructors would change that order.
    Use ownership and completion as of the preceding frame. Keep a whole drag on
    one frame while preserving each placement and its Shift flag in stream order.
    """
    teams, definitions = game.select("teams", "unit_defs").row(0)
    human = {team["team"] for team in teams if not team["ai"] and not team["gaia"]}
    mobile = {
        unit["name"]
        for unit in definitions
        if unit["can_move"] and not unit["static"] and unit["build_options"]
    }
    structures = {-unit["unit_def_id"] for unit in definitions if unit["static"]}
    direct = commands.filter(
        pl.col("via") == "COMMAND",
        pl.col("team").is_in(sorted(human)),
        pl.col("player").is_not_null(),
        pl.col("frame") >= 0,
        pl.col("frame") < end_frame,
    )
    packets = (
        command_units(direct, selections)
        .select(
            "frame",
            "team",
            "player",
            "seq",
            "command",
            "command_id",
            "targets",
            "params",
            "options",
            "inserted",
        )
        .filter(pl.col("player").n_unique().over("team") == 1)
        .sort("frame", "team", "seq")
        .collect()
    )
    changes = (
        events.filter(
            pl.col("frame") < end_frame,
            pl.col("kind").is_in(["finished", "given", "destroyed"]),
            pl.col("unit_def").is_in(sorted(mobile)),
        )
        .select("frame", "kind", "team", "from_team", "unit_id", "unit_def")
        .sort("frame", maintain_order=True)
        .collect()
    )
    by_moment = _available(packets, changes)
    for (frame, team, player), group in groupby(packets.iter_rows(), key=lambda row: row[:3]):
        available = by_moment[frame, team]
        orders = []
        for _, _, _, seq, command, code, targets, params, options, inserted in group:
            selection = tuple(sorted(set(targets)))
            recipients = tuple(available[unit] for unit in selection if unit in available)
            action = "other"
            target = None
            if (
                recipients
                and len(recipients) == len(selection)
                and not inserted
                and not (options or 0) & replay_tables.INTERNAL
                and params
                and len(params) >= 3
                and params[0] is not None
                and params[2] is not None
                and math.isfinite(params[0])
                and math.isfinite(params[2])
            ):
                if command == "MOVE":
                    action = "move"
                elif command == "BUILD" and code in structures:
                    action = "place"
                if action != "other":
                    target = (params[0], params[2])
            orders.append(
                PlayerCommand(
                    seq,
                    command,
                    code,
                    selection,
                    recipients,
                    bool((options or 0) & replay_tables.SHIFT),
                    action,
                    target,
                )
            )
        yield CommandFrame(frame, team, player, tuple(available.values()), tuple(orders))
