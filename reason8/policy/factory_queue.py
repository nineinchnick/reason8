"""What a player's factory click queued: how many units, and whether repeat was on.

The policy learns which unit a factory is ordered to make from the players' clicks
(`reason8.policy.samples`). A click also says how many: one unit, 5 with shift, 20 with
ctrl, 100 with both, and quick clicks of the same unit add up; and players switch a
factory's repeat on, which makes it cycle its queue for as long as they leave it on. The
bot needs both to keep a factory busy from one decision as a player's click does, so the
samples carry them as two more targets of each factory order:

quantity
    the units the order queued, in one of the buckets of `BOUNDS` (`quantity_bucket`).
    An order's own count, and for the last order of a step's first batch, the units the
    same player's later clicks of the same unit to the same factory added within the step
    (the step folds quick clicks of one answer together, ADR 0016: they are not orders of
    any sample), less the units of that type the player took off that factory again
    within `REMOVAL_FRAMES` of the step's last click, before their next step. Each unit
    is then counted once over the orders of a sample's batch. An order left with no unit
    has no quantity target (-1).
repeat
    whether the factory was on repeat once the player was done with the click: its
    setting after the last ``REPEAT`` command (115, ``params [1]`` on, ``[0]`` off) it got
    up to `REPEAT_FRAMES` after the order, since the factory was created or given to the
    team; off without one. A ``REPEAT`` command goes to the player's selection, resolved
    as the decision table resolves every command (`reason8.context.builders.command_units`).

Every other order has neither target (-1). The numbers behind each choice are in
docs/reference/context-dataset.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.context import builders
from reason8.context.table import PLAYER
from reason8.openings.dataset import step_index
from reason8.replays import tables as replay_tables

#: The least units of each quantity bucket. One engine command queues 1, 5, 20 or 100
#: units; players reach the others with quick clicks (2, 3, 4) or several shift and ctrl
#: clicks (10, 15). Of the factory steps of the validation games, 62% queued 1 unit, 10%
#: 2, 7% 3 or 4, 12% 5 to 9 (mostly 5), 4% 10 to 14, 1% 15 to 19, 2% 20 to 49 and 1.5% 50
#: or more (mostly 100).
BOUNDS = (1, 2, 3, 5, 10, 15, 20, 50)
#: The units the bot queues for each bucket: the value players chose most in it.
UNITS = (1, 2, 3, 5, 10, 15, 20, 100)
#: A player's removal of the unit right after queueing it corrects the click: of the
#: 13,416 removals of a factory step's unit from its factory before the player's next step
#: in the validation games, 7,674 came within 2 s of the step's last click, where a step's
#: clicks span less than 1 s in 99% of the steps.
REMOVAL_FRAMES = 2 * 30
#: Players switch repeat on mostly right after the click: of the validation games' 9,157
#: ``REPEAT`` on commands to factories, 76% came within 5 s after a step of that factory,
#: 77% within 10 s, and 20% before it (within 5 s). The share of steps with repeat on grows
#: from 7.6% (minutes 0-5) to 31% (minutes 15-20) with 5 s, and by at most 0.6 points more
#: with 10 s.
REPEAT_FRAMES = 5 * 30
REPEAT_COMMAND = "REPEAT"
NONE = -1


def quantity_bucket(units: np.ndarray | Sequence[int]) -> np.ndarray:
    """The bucket of `BOUNDS` of each number of units; `NONE` for fewer than one."""
    values = np.asarray(units)
    bucket = np.searchsorted(np.asarray(BOUNDS), values, side="right") - 1
    return np.where(values >= 1, bucket, NONE).astype(np.int8)


def order_quantities(orders: pl.DataFrame, step_starts: pl.DataFrame) -> pl.DataFrame:
    """The units each factory order queued, as the samples label them (module docstring).

    `orders` are rows of the policy table of one or more games (``builder_index`` 0):
    ``match_id``, ``player_slot``, ``decision_index``, ``frame``, ``kind``, ``answer``,
    ``unit``, ``count``, ``builder_id`` and ``batch_index``. `step_starts` are the
    ``match_id``, ``player_slot`` and ``decision_index`` of the orders that start a step.
    Returns the keys of the factory orders with ``units`` (an integer, possibly below 1)."""
    player = ["match_id", "player_slot"]
    rows = (
        orders.select(
            *player,
            "decision_index",
            "frame",
            "kind",
            "answer",
            "unit",
            "count",
            "builder_id",
            "batch_index",
        )
        .join(
            step_starts.select(*player, "decision_index").with_columns(
                pl.lit(True).alias("starts")
            ),
            on=[*player, "decision_index"],
            how="left",
        )
        .with_columns(pl.col("starts").fill_null(False))
        .sort(*player, "decision_index")
        .with_columns(
            # the step each row belongs to: the last step start up to it
            pl.col("starts").cast(pl.Int32).cum_sum().over(player).alias("step")
        )
    )
    first = rows.filter("starts").select(
        *player,
        "step",
        pl.col("decision_index").alias("first_index"),
        pl.col("answer").alias("first_answer"),
        pl.col("builder_id").alias("first_builder"),
        pl.col("batch_index").alias("first_batch"),
        pl.col("kind").alias("first_kind"),
    )
    rows = rows.join(first, on=[*player, "step"], how="left")
    same = (
        (pl.col("unit") == pl.col("first_answer"))
        & (pl.col("builder_id") == pl.col("first_builder"))
        & (pl.col("first_kind") == "factory")
        & (pl.col("kind") == "factory")
    ).fill_null(False)
    added = same & (pl.col("count") > 0)
    in_first_batch = added & (pl.col("batch_index") == pl.col("first_batch"))
    later = added & ~in_first_batch
    # the step's last click, and the last order of its first batch, which takes the rest
    rows = rows.with_columns(
        pl.when(added).then(pl.col("frame")).max().over(*player, "step").alias("last_click"),
        pl.when(in_first_batch)
        .then(pl.col("decision_index"))
        .max()
        .over(*player, "step")
        .alias("takes_rest"),
    )
    soon = pl.col("frame") <= pl.col("last_click") + REMOVAL_FRAMES
    removed = same & (pl.col("count") < 0) & soon
    rest = rows.group_by(*player, "step").agg(
        (
            pl.when(later).then(pl.col("count")).otherwise(0).sum()
            + pl.when(removed).then(pl.col("count")).otherwise(0).sum()
        ).alias("rest")
    )
    return (
        rows.filter(in_first_batch)
        .join(rest, on=[*player, "step"], how="left")
        .select(
            *player,
            "decision_index",
            (
                pl.col("count")
                + pl.when(pl.col("decision_index") == pl.col("takes_rest"))
                .then(pl.col("rest"))
                .otherwise(0)
            )
            .cast(pl.Int32)
            .alias("units"),
        )
    )


def repeat_commands(source: replay_tables.Source, games: pl.DataFrame) -> pl.DataFrame:
    """Every ``REPEAT`` command of the `games` (``match_id``, ``replay``) with the unit it
    went to: ``match_id``, ``frame``, ``unit_id`` and ``on``."""
    replays = games["replay"].to_list()
    commands = (
        source.scan(replay_tables.COMMANDS, replays)
        .filter(pl.col("command") == REPEAT_COMMAND, pl.col("frame").is_not_null())
        .select(builders.COMMAND_COLUMNS)
    )
    found = builders.command_units(commands, source.scan(replay_tables.SELECTIONS, replays))
    return (
        found.collect()
        .join(games.select("replay", "match_id"), on="replay")
        .select(
            "match_id",
            pl.col("frame").cast(pl.Int32),
            pl.col("targets").alias("unit_id"),
            (pl.col("params").list.first().cast(pl.Float64) > 0).alias("on"),
        )
        .explode("unit_id")
        .filter(pl.col("unit_id").is_not_null())
        .with_columns(pl.col("unit_id").cast(pl.Int32))
    )


def order_repeats(orders: pl.DataFrame, repeats: pl.DataFrame, lives: pl.DataFrame) -> pl.DataFrame:
    """Whether each factory order's factory was on repeat after it (module docstring).

    `orders` as for `order_quantities`; `repeats` from `repeat_commands`; `lives` the
    policy table's units timelines of the games (``match_id``, ``unit_id``,
    ``from_frame``, ``until_frame``). Returns the keys of the factory orders with
    ``repeat``."""
    factory = (
        orders.filter(pl.col("kind") == "factory", pl.col("builder_id").is_not_null())
        .select(
            "match_id",
            "player_slot",
            "decision_index",
            "frame",
            pl.col("builder_id").cast(pl.Int32).alias("unit_id"),
        )
        .with_row_index("_row")
    )
    # the life of the factory the order went to: the last one started up to the order
    life = (
        factory.sort("frame")
        .join_asof(
            lives.select(
                "match_id", pl.col("unit_id").cast(pl.Int32), pl.col("from_frame").cast(pl.Int32)
            ).sort("from_frame"),
            left_on="frame",
            right_on="from_frame",
            by=["match_id", "unit_id"],
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns(
            pl.col("from_frame").fill_null(0),
            (pl.col("frame") + REPEAT_FRAMES).alias("until"),
        )
    )
    last = (
        life.sort("until")
        .join_asof(
            repeats.select("match_id", "unit_id", pl.col("frame").alias("repeat_frame"), "on").sort(
                "repeat_frame"
            ),
            left_on="until",
            right_on="repeat_frame",
            by=["match_id", "unit_id"],
            strategy="backward",
            check_sortedness=False,
        )
        .sort("_row")
    )
    return last.select(
        "match_id",
        "player_slot",
        "decision_index",
        (pl.col("on") & (pl.col("repeat_frame") >= pl.col("from_frame")))
        .fill_null(False)
        .alias("repeat"),
    )


def with_targets(
    orders: pl.DataFrame,
    step_starts: pl.DataFrame,
    repeats: pl.DataFrame,
    lives: pl.DataFrame,
) -> pl.DataFrame:
    """`orders` with ``quantity`` (the bucket of `order_quantities`) and ``repeat``
    (`order_repeats`, 0 or 1) of each factory order, `NONE` for every other order."""
    keys = ["match_id", "player_slot", "decision_index"]
    quantities = order_quantities(orders, step_starts)
    quantities = quantities.with_columns(
        pl.Series("quantity", quantity_bucket(quantities["units"].to_numpy()), pl.Int8)
    ).drop("units")
    repeat = order_repeats(orders, repeats, lives).with_columns(pl.col("repeat").cast(pl.Int8))
    return (
        orders.join(quantities, on=keys, how="left")
        .join(repeat, on=keys, how="left")
        .with_columns(
            pl.col("quantity").fill_null(NONE),
            # a removal or an order a step folded in has no quantity: no repeat either
            pl.when(pl.col("quantity") >= 0).then(pl.col("repeat")).otherwise(NONE).alias("repeat"),
        )
    )


def settings() -> dict[str, Any]:
    """What the targets were made with, for the samples' manifest."""
    return {
        "bounds": list(BOUNDS),
        "units": list(UNITS),
        "removal_frames": REMOVAL_FRAMES,
        "repeat_frames": REPEAT_FRAMES,
    }


def step_starts(orders: pl.DataFrame) -> pl.DataFrame:
    """The keys of the `orders` (policy-table rows of whole games, ``builder_index`` 0)
    that start a step, by the rule the decision table's steps are made with
    (`reason8.context.builder_measure`), with their ``step_idx``."""
    return (
        orders.select(*PLAYER, "decision_index", "answer", "frame")
        .sort(*PLAYER, "decision_index")
        .with_columns(
            step_index(PLAYER, answer="answer", decides=pl.col("answer").is_not_null()).alias(
                "step_idx"
            )
        )
        .filter(pl.col("step_idx").is_not_null())
        .select(*PLAYER, "decision_index", "step_idx")
    )


def replay_source(policy_dir: Path, replay_dir: Path | None = None) -> replay_tables.Source:
    """The replay tables of the games of the policy table `policy_dir`, for their
    ``REPEAT`` commands."""
    replays = pl.read_parquet(policy_dir / "games.parquet", columns=["replay"])["replay"]
    return replay_tables.open_source(
        replay_dir,
        replays=replays.to_list(),
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
    )


def chunk_targets(
    orders: pl.DataFrame,
    policy_dir: Path,
    split: str,
    source: replay_tables.Source | None = None,
    repeats: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """`with_targets` for the `orders` of some whole games of a split of the policy table
    `policy_dir`, with the ``REPEAT`` commands `repeats` (by default `chunk_repeats` of the
    replay tables `source`) and the units timelines of the table."""
    match_ids = orders["match_id"].unique().sort().to_list()
    if repeats is None:
        repeats = chunk_repeats(match_ids, policy_dir, source)
    lives = (
        pl.scan_parquet(policy_dir / "timelines" / "units" / f"{split}.parquet")
        .filter(pl.col("match_id").is_in(match_ids))
        .select("match_id", "unit_id", "from_frame")
        .collect()
    )
    return with_targets(orders, step_starts(orders), repeats, lives)


def chunk_repeats(
    match_ids: Sequence[int], policy_dir: Path, source: replay_tables.Source | None = None
) -> pl.DataFrame:
    """The ``REPEAT`` commands (`repeat_commands`) of the games `match_ids` of the policy
    table `policy_dir`, from the replay tables `source` (by default `replay_source`)."""
    source = source or replay_source(policy_dir)
    games = pl.read_parquet(policy_dir / "games.parquet", columns=["match_id", "replay"]).filter(
        pl.col("match_id").is_in(list(match_ids))
    )
    missing = sorted(set(games["replay"].to_list()) - set(source.stored))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} games of the policy table are not in the replay tables, "
            f"e.g. {missing[0]}: their repeat commands cannot be read"
        )
    return repeat_commands(source, games)
