"""A summary of the choices a player made in a game: the strategy a policy is told to play.

The policy of ADR 0006 is told which strategy it plays, so that the choices of one game
belong together and different games differ; in a game the bot draws one that players
used on its map and position. The summary is made from what the player's team built, as the
state tables have it, and from the player's orders:

``opening``
    the first `OPENING_ORDERS` units the player's build orders added, as types without the
    faction prefix (``mex``, ``wind``, ``lab``, ...);
``factories``
    the factory types the team started, in the order it started them;
``counts_<minute>``
    how many units of each type the team had finished at minute 5, 10, 15 and 20, in the
    order of the types of the summary's manifest (the decision table's unit types, the
    others counted as ``other``); null for a minute the game's state does not reach.

A summary of a game is known only when the game is over, so a model told it learns what a
player who made those choices does next; in the game the summary is drawn before the game,
from games of the same map and position.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from reason8.context.table import role_expression

OPENING_ORDERS = 10
MINUTES = (5, 10, 15, 20)
FRAMES_PER_MINUTE = 30 * 60


def strategy_rows(
    decisions: pl.DataFrame,
    units: pl.DataFrame,
    factory_types: Sequence[str],
    roles: Sequence[str],
    until: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """One summary per player of `decisions` (rows of the policy or decision table with
    ``match_id``, ``player_slot``, ``decision_index``, ``kind``, ``count`` and ``answer``),
    from the ``units`` timeline of their games (`reason8.context.entities`).
    `factory_types` are the unit types (today's names) of factories, `roles` the unit types
    the counts are kept for (the last one, ``other``, takes the rest). `until` has the last
    frame of each game's state (``match_id``, ``until_frame``): the counts of a minute after
    it are null."""
    player = ["match_id", "player_slot"]
    orders = decisions.filter(
        pl.col("builder_index") == 0, pl.col("kind") != "job", pl.col("count") > 0
    ).sort(*player, "decision_index")
    opening = orders.group_by(player, maintain_order=True).agg(
        role_expression("answer", roles).head(OPENING_ORDERS).alias("opening")
    )
    own = units.join(
        decisions.select("match_id", pl.col("player_slot").cast(pl.Int16).alias("team")).unique(),
        on=["match_id", "team"],
    ).rename({"team": "player_slot"})
    # a unit's first row is its creation; a row of a given unit starts later
    factories = (
        own.filter(pl.col("unit_def").is_in(list(factory_types)))
        .sort("from_frame", "unit_id")
        .group_by("match_id", "player_slot", maintain_order=True)
        .agg(role_expression("unit_def", roles).alias("factories"))
    )
    summary = opening.join(factories, on=player, how="left").with_columns(
        pl.col("factories").fill_null([])
    )
    role_index = {role: index for index, role in enumerate(roles)}
    for minute in MINUTES:
        frame = minute * FRAMES_PER_MINUTE
        standing = own.filter(
            pl.col("finished_frame") <= frame,
            pl.col("until_frame").is_null() | (pl.col("until_frame") > frame),
        ).with_columns(
            role_expression("unit_def", roles)
            .replace_strict(role_index, return_dtype=pl.Int32)
            .alias("_role")
        )
        counts = (
            standing.group_by(*player, "_role")
            .len()
            .group_by(player)
            .agg(
                pl.struct("_role", "len").alias("_counts"),
            )
        )
        vectors = [
            (match_id, slot, _vector(found, len(roles)))
            for match_id, slot, found in counts.iter_rows()
        ]
        summary = summary.join(
            pl.DataFrame(
                vectors,
                schema={
                    "match_id": pl.Int64,
                    "player_slot": summary.schema["player_slot"],
                    f"counts_{minute}": pl.List(pl.Int32),
                },
                orient="row",
            ),
            on=player,
            how="left",
        )
    if until is not None:
        summary = summary.join(until.select("match_id", "until_frame"), on="match_id", how="left")
        summary = summary.with_columns(
            pl.when(pl.col("until_frame") >= minute * FRAMES_PER_MINUTE).then(
                pl.col(f"counts_{minute}")
            )
            for minute in MINUTES
        ).drop("until_frame")
    return summary.sort(player)


def _vector(found: list[dict], size: int) -> list[int]:
    vector = [0] * size
    for item in found:
        vector[item["_role"]] = item["len"]
    return vector
