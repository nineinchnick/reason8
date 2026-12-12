"""One candidate per owned army unit before a player's MOVE, for offline scoring."""

import json
from pathlib import Path

import polars as pl
from polars import col

from reason8 import paths
from reason8.analysis.unit_classes import ARMY
from reason8.army.orders import FORMAT, resolve_recipients
from reason8.context import views_sql
from reason8.context.army import FORMATION
from reason8.openings.dataset import split_of
from reason8.replays.replay import GAME_SPEED

END = 20 * 60 * GAME_SPEED
STEP = ["player_slot", "step_index"]
SQL = Path(__file__).parent / "sql" / "army_selection"
KEY = ["match_id", *STEP]
HISTORY = [
    "frame",
    "gap",
    "previous_size",
    "shift",
    "formation",
    "roster",
    "moves",
    "group_size",
    "age",
    "moves_since",
    "orders",
    "repeat",
    "radius",
    "group_distance",
]
STATE = [
    "finished_age",
    "health",
    "speed",
    "range",
    "metal",
    "x",
    "z",
    "distance",
    "to_point",
    "offset_x",
    "offset_z",
    "same_type",
    "fresh_type",
    "unmoved",
    "motion",
    "damage",
    *ARMY,
]


def _gestures(packets):
    # A formation can include several packets for one unit. Use its last point
    # once. For six parameters the first point is an order-history cue only.
    moves = (
        packets.filter((col("command") == "MOVE") & col("frame").is_between(1, END - 1))
        .sort("seq")
        .explode("unit_ids", empty_as_null=False)
        .rename({"unit_ids": "unit_id"})
        .unique(["gesture_seq", "unit_id"], keep="last", maintain_order=True)
        .with_columns(
            col("params").list.get(0).alias("point_x"), col("params").list.get(2).alias("point_z")
        )
    )
    gestures = (
        moves.group_by("gesture_seq")
        .agg(
            *[col(name).first() for name in [*STEP, "frame", "origin", "shift"]],
            col("unit_id").sort().alias("truth"),
            col("point_x").mean().alias("center_x"),
            col("point_z").mean().alias("center_z"),
        )
        .sort("gesture_seq")
        .with_columns(col("gesture_seq").cum_count().over("player_slot").alias("moves"))
    )
    return moves.select("gesture_seq", "unit_id", "point_x", "point_z"), gestures.with_columns(
        (col("origin") == FORMATION).alias("formation")
    )


def examples(connection, packets, *, finished_only=False):
    """Use one game's units and positions. Retain steps with no eligible recipients."""
    points, gestures = _gestures(packets)
    views_sql.table_of(connection, "move_points", points)
    views_sql.table_of(connection, "gestures", gestures)
    resolve_recipients(
        connection,
        gestures.select(
            col("gesture_seq").alias("seq"),
            col("player_slot").alias("team"),
            "frame",
            col("truth").alias("targets"),
        ),
    )
    connection.execute("set variable finished_only = ?", [finished_only])
    connection.execute("set variable second = ?", [GAME_SPEED])
    connection.execute((SQL / "history.sql").read_text())
    steps = pl.from_arrow(
        connection.sql(
            "select player_slot, step_index, frame, truth, previous, gap, changed, disjoint "
            "from decisions order by player_slot, step_index"
        ).to_arrow_table()
    )
    rows = pl.from_arrow(connection.sql((SQL / "candidates.sql").read_text()).to_arrow_table())
    if rows.select(pl.struct(*STEP, "unit_id").is_duplicated().any()).item():
        raise ValueError("Overlapping unit lives")
    # Keep the model's column order, class vocabulary and numeric format here.
    inputs = rows.with_columns(*[(col("class") == kind).alias(kind) for kind in ARMY])
    return steps, inputs.select(*STEP, "unit_id", "selected", col(HISTORY + STATE).cast(pl.Float32))


def load(directory: Path, *, finished_only=False):
    """Restrict the small CPU comparison to the two development splits."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["format"] != FORMAT:
        raise ValueError("Expected player army orders")
    datasets = paths.data_dir() / "datasets"
    policy = datasets / manifest["policy_table"]["name"]
    if (
        json.loads((policy / "manifest.json").read_text())["built_at"]
        != manifest["policy_table"]["built_at"]
    ):
        raise ValueError("The order table and unit timelines use different builds")
    types = (
        pl.read_parquet(datasets / manifest["army_table"] / "unit_classes.parquet")
        .filter(col("class").is_in(ARMY))
        .select("unit_def", "class", "metal", "range", "speed")
    )
    games = pl.read_parquet(directory / "games.parquet")
    if games["match_id"].n_unique() != len(games) or set(games["split"]) != {"train", "validation"}:
        raise ValueError("Use unique training and validation matches only")

    if types["unit_def"].n_unique() != len(types):
        raise ValueError("Duplicate army unit definitions")
    with views_sql.temporary_database(threads=4) as connection:
        views_sql.table_of(connection, "types", types)
        return {
            split: _split(
                connection,
                directory,
                policy,
                games.filter(col("split") == split),
                split,
                finished_only,
            )
            for split in ("train", "validation")
        }


def _split(connection, directory, policy, games, split, finished_only):
    labels, units = [], []
    connection.execute("set variable end_frame = ?", [END])
    for kind in ("units", "positions"):
        timeline = policy / "timelines" / kind / f"{split}.parquet"
        connection.execute(f"set variable {kind}_file = ?", [str(timeline)])
    for game in games.sort("match_id").iter_rows(named=True):
        match = game["match_id"]
        if split_of(match) != split:
            raise ValueError(f"Incorrect split for {match}")
        packets = pl.read_parquet(directory / split / f"{match}.parquet")
        if (
            packets.is_empty()
            or not (packets["match_id"] == match).all()
            or not (packets["split"] == split).all()
        ):
            raise ValueError(f"Incorrect order file for {match}")
        connection.execute("set variable game = ?", [match])
        connection.execute((SQL / "timelines.sql").read_text())
        steps, rows = examples(connection, packets, finished_only=finished_only)
        match_id = pl.lit(match, dtype=pl.Int64).alias("match_id")
        labels.append(steps.with_columns(match_id, pl.lit(game["map"]).alias("map")))
        units.append(rows.with_columns(match_id))
    return pl.concat(labels), pl.concat(units)
