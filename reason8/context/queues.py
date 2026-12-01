"""Compare the units the tables say an order went to with the units whose queue took it.

Usage::

    uv run reason8 context queues                      # policy_v2 and army_v3, validation
    uv run reason8 context queues --games 20 --split test

The policy table's rows (an order and a builder it went to) and the army table's steps (a
gesture and its units) take an order's units from the replay: the player's selection when
the command was given, less the units that could not carry it out. State format 8 writes
each builder's and army unit's queue whenever it changes (`reason8.headless.tables`,
``queues`` and ``army_queues``). For some games this counts:

- of the rows and the steps' units, how many saw their unit's queue take the order's
  command within `SLACK` frames of the order (of the step's last repeat), and how many
  saw the unit's queue change at all then;
- of those that did not, how many took the same command later (within `LATER` frames):
  the export did not write the queue when the order came;
- the units the command reached whose queue took it within `SLACK` frames but that the
  table does not have.

Factories write no queue lines and are left out; of the army steps the orders that queue
(`QUEUED_COMMANDS`).
"""

from __future__ import annotations

import argparse
import random
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from reason8 import markdown
from reason8.context import army, builders, policy
from reason8.context.table import state_dir, state_stem
from reason8.headless import tables as state_tables
from reason8.replays import tables as replay_tables

#: Frames after an order in which its unit's queue line is looked for: the engine runs a
#: command the frame it arrives and the export writes the queue at the end of that frame.
SLACK = 2
#: Frames after an order in which a later queue line with its command is looked for.
LATER = 300
QUEUED_COMMANDS = ("MOVE", "FIGHT", "PATROL", "ATTACK", "GUARD")


def queue_changes(queues: pl.DataFrame) -> pl.DataFrame:
    """Each change of a unit's queue: ``unit_id``, ``queue_frame`` and ``added``, the
    commands it added (all of a whole queue, those put at the end after orders were taken
    off its front, or the first order alone)."""
    return queues.select(
        pl.col("unit_id").cast(pl.Int32),
        pl.col("frame").cast(pl.Int32).alias("queue_frame"),
        pl.col("orders").list.eval(pl.element().struct.field("command")).alias("added"),
    ).sort("queue_frame")


def took(orders: pl.DataFrame, unit: str, until: str, changes: pl.DataFrame) -> pl.DataFrame:
    """`orders` (with ``frame``, `until`, ``command_id`` and the unit in column `unit`) with
    ``changed`` (the unit's queue changed from ``frame`` to `until` plus `SLACK`) and
    ``in_queue`` (that first change added the command)."""
    found = (
        orders.with_columns(pl.col(unit).cast(pl.Int32), pl.col("frame").cast(pl.Int32))
        .sort("frame")
        .join_asof(
            changes,
            left_on="frame",
            right_on="queue_frame",
            by_left=unit,
            by_right="unit_id",
            strategy="forward",
            check_sortedness=False,
        )
    )
    changed = pl.col("queue_frame").is_not_null() & (pl.col("queue_frame") <= pl.col(until) + SLACK)
    return found.with_columns(
        changed.fill_null(False).alias("changed"),
        (changed & pl.col("added").list.contains(pl.col("command_id")))
        .fill_null(False)
        .alias("in_queue"),
    ).drop("queue_frame", "added")


def took_later(orders: pl.DataFrame, unit: str, changes: pl.DataFrame) -> pl.Series:
    """Whether each order's unit took its command in a queue change within `LATER`
    frames after it."""
    each = changes.explode("added").drop_nulls("added")
    found = (
        orders.with_row_index("_row")
        .with_columns(pl.col(unit).cast(pl.Int32), pl.col("command_id").cast(pl.Int32))
        .sort("frame")
        .join_asof(
            each.select("unit_id", pl.col("added").cast(pl.Int32), "queue_frame"),
            left_on="frame",
            right_on="queue_frame",
            by_left=[unit, "command_id"],
            by_right=["unit_id", "added"],
            strategy="forward",
            check_sortedness=False,
        )
        .sort("_row")
    )
    return (found["queue_frame"] - found["frame"] <= LATER).fill_null(False)


def game_counts(rows: pl.DataFrame, steps: pl.DataFrame, stem: Path, tables: Path) -> dict:
    """The counts of one game: `rows` its policy table rows, `steps` its army steps."""
    replay = rows["replay"][0]
    day = date.fromisoformat(replay[:10])
    source = replay_tables.open_source(
        tables,
        since=day,
        until=day + timedelta(days=1),
        replays=[replay],
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
        log=lambda _: None,
    )
    commands = builders.command_units(
        source.scan(replay_tables.COMMANDS, [replay]).select(
            *builders.COMMAND_COLUMNS, "command_id"
        ),
        source.scan(replay_tables.SELECTIONS, [replay]),
    ).select("seq", "command_id", pl.col("targets").alias("reached"))
    commands = commands.collect()
    found: dict[str, pl.DataFrame] = {}
    for name, frame, unit, until, table, key in (
        ("builders", rows, "builder_id", "frame", "queues", ["player_slot", "decision_index"]),
        ("army", steps, "unit_ids", "last_frame", "army_queues", ["player_slot", "step_index"]),
    ):
        changes = queue_changes(pl.read_parquet(state_tables.table_path(stem, table)))
        if name == "army":
            frame = frame.explode("unit_ids").drop_nulls("unit_ids")
        frame = took(frame.join(commands, on="seq", how="left"), unit, until, changes)
        missed = frame.filter(~pl.col("in_queue"))
        later = took_later(missed, unit, changes).sum() if missed.height else 0
        # units the command reached that took it, but are not the table's
        reached = (
            frame.unique(key)
            .select(*key, "frame", pl.col(until).alias("_until"), "command_id", "reached")
            .explode("reached")
            .drop_nulls("reached")
        )
        reached = took(reached, "reached", "_until", changes).filter("in_queue")
        have = frame.select(*key, pl.col(unit).alias("reached"))
        found[name] = frame.select(
            *[
                column
                for column in ("kind", "job_command", "command", "origin")
                if column in frame.columns
            ],
            "in_queue",
            "changed",
        ).with_columns(
            pl.lit(int(later)).alias("_later"),
            pl.lit(reached.join(have, on=[*key, "reached"], how="anti").height).alias("_missing"),
        )
    return found


def compare(
    policy_dir: Path, army_dir: Path, states: Path, tables: Path, split: str, games: int, seed: int
) -> str:
    """The counts (module docs) of `games` games of a split, drawn with `seed`, as
    Markdown."""
    rows = pl.scan_parquet(policy_dir / f"{split}.parquet")
    match_ids = sorted(rows.select("match_id").unique().collect()["match_id"].to_list())
    chosen = sorted(random.Random(seed).sample(match_ids, min(games, len(match_ids))))
    parts: dict[str, list[pl.DataFrame]] = {"builders": [], "army": []}
    steps = pl.scan_parquet(army_dir / "steps" / f"{split}.parquet")
    for match_id in chosen:
        game_rows = (
            rows.filter(pl.col("match_id") == match_id, pl.col("builder_kind") != "factory")
            .select(
                "replay",
                "player_slot",
                "decision_index",
                "builder_index",
                "frame",
                "seq",
                "kind",
                "job_command",
                "builder_id",
            )
            .collect()
        )
        game_steps = (
            steps.filter(
                pl.col("match_id") == match_id,
                pl.col("command").is_in(QUEUED_COMMANDS),
                pl.col("origin").is_in(army.BY_HAND),
            )
            .select(
                "player_slot",
                "step_index",
                "frame",
                "last_frame",
                "seq",
                "command",
                "origin",
                "unit_ids",
            )
            .collect()
        )
        if game_rows.height == 0:
            continue
        stem = state_stem(states, game_rows["replay"][0])
        if not state_tables.table_path(stem, "queues").is_file():
            continue  # a game of a format before 8
        for name, frame in game_counts(game_rows, game_steps, stem, tables).items():
            parts[name].append(frame)
    lines = [f"Queue lines against the tables, {len(parts['builders'])} {split} games", ""]
    for name, by in (("builders", ["kind", "job_command"]), ("army", ["command", "origin"])):
        if not parts[name]:
            continue
        found = pl.concat(parts[name])
        later = sum(int(part["_later"][0]) for part in parts[name] if part.height)
        missing = sum(int(part["_missing"][0]) for part in parts[name] if part.height)
        counted = (
            found.group_by(by)
            .agg(
                pl.len().alias("rows"),
                (pl.col("in_queue").mean() * 100).round(1).alias("took it %"),
                (pl.col("changed").mean() * 100).round(1).alias("queue changed %"),
            )
            .sort("rows", descending=True)
        )
        lines += [
            f"{name}: {found.height} units of orders, {found['in_queue'].mean():.1%} took "
            f"the order within {SLACK} frames; of the {int((~found['in_queue']).sum())} "
            f"others {later} took the same command within {LATER} frames; {missing} units "
            "took it that the table lacks",
            "",
            *markdown.table(counted.columns, [list(row) for row in counted.iter_rows()]),
            "",
        ]
    return "\n".join(lines)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--policy-table", type=Path, default=policy.dataset_dir())
    parser.add_argument("--army-table", type=Path, default=army.dataset_dir())
    parser.add_argument("--state-dir", type=Path, default=state_dir())
    parser.add_argument("--tables", type=Path, default=None, help="the replay tables")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)


def run(args: argparse.Namespace) -> int:
    print(
        compare(
            args.policy_table,
            args.army_table,
            args.state_dir,
            args.tables or replay_tables.tables_dir(),
            args.split,
            args.games,
            args.seed,
        )
    )
    return 0
