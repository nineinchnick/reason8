"""Numeric inputs of normal orders and idle factories from a game's full team views."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from reason8.context.entities import ALLY, ENEMY, OWN
from reason8.context.factory_state import HEAVY_METAL_COST, FactoryTimeline
from reason8.context.global_awareness import (
    MOBILE_HEAVY_METAL_COST,
    MOBILE_T3_METAL_COST,
    NO_STRIKE_AIR_DISTANCE,
    STRIKE_AIR_FAR,
    STRIKE_AIR_NEAR,
)
from reason8.context.policy import FACTORY_LOOK_FRAMES
from reason8.context.table import RESOURCES
from reason8.context.views_sql import table_of

SQL_DIRECTORY = Path(__file__).parent / "sql"
#: What a sample says of its builder besides its team, frame and income.
BUILDER_SCHEMA = {
    "builder_id": pl.Int32,
    "builder_x": pl.Float32,  # null where its place is not known
    "builder_z": pl.Float32,
    "batch_index": pl.Int32,  # null for an idle factory, which has no order
}
FACTORY_ORDER_SCHEMA = {
    "builder_id": pl.Int32,
    "player_slot": pl.Int32,
    "batch_index": pl.Int32,
    "frame": pl.Int32,
}
#: The repeat a look at a factory left, 0 or 1: what the policy learns to choose. -1 for
#: samples without such a look.
REPEAT_AFTER = "factory_repeat_after"


def unit_traits(
    moves: np.ndarray,
    metal_costs: np.ndarray,
    can_fly: np.ndarray,
    armed: np.ndarray,
    strike_air: np.ndarray,
    enemy_types: np.ndarray,
) -> pl.DataFrame:
    """Traits by type as seen by friends and opponents, who see disguises instead."""
    types = np.arange(moves.size, dtype=np.int32)
    return pl.concat(
        pl.DataFrame(
            {
                "type": types,
                "enemy": enemy,
                "moves": moves[visible],
                "metal_cost": metal_costs[visible].astype(np.float64),
                "can_fly": can_fly[visible],
                "armed": armed[visible],
                "strike_air": strike_air[visible],
            }
        )
        for enemy, visible in ((False, types), (True, enemy_types))
    )


def factory_tables(connection: duckdb.DuckDBPyConnection, timeline: FactoryTimeline) -> None:
    """Changes recorded by queue playback, once per team or factory and frame."""
    counts = pl.DataFrame(
        (
            (team, frame, busy, idle)
            for team, frames in timeline.team_frames.items()
            for frame, (busy, idle) in zip(frames, timeline.team_counts[team], strict=True)
        ),
        schema={"team": pl.Int32, "frame": pl.Int32, "busy": pl.Int32, "idle": pl.Int32},
        orient="row",
    )
    states = pl.DataFrame(
        (
            (unit_id, frame, owner, state)
            for unit_id, frames in timeline.factory_frames.items()
            for frame, (owner, state) in zip(frames, timeline.factory_states[unit_id], strict=True)
        ),
        schema={"unit_id": pl.Int32, "frame": pl.Int32, "owner": pl.Int32, "state": pl.Int8},
        orient="row",
    )
    repeats = pl.DataFrame(
        (
            (unit_id, frame, on)
            for unit_id, frames in timeline.repeat_frames.items()
            for frame, on in zip(frames, timeline.repeat_states[unit_id], strict=True)
        ),
        schema={"unit_id": pl.Int32, "frame": pl.Int32, "repeating": pl.Boolean},
        orient="row",
    )
    table_of(connection, "factory_counts", counts)
    table_of(connection, "factory_states", states)
    table_of(connection, "factory_repeats", repeats)


def game_scalars(
    connection: duckdb.DuckDBPyConnection,
    match_id: int,
    samples: pl.DataFrame,
    traits: pl.DataFrame,
    timeline: FactoryTimeline,
    resources: pl.DataFrame | None,
    factory_orders: pl.DataFrame,
) -> pl.DataFrame:
    """One row per sample, in input order. Normal steps supply their own metal income.
    Idle checkpoints take their economy from the last reading up to the state frame.
    The team's full view is shared by all builders at that moment. `factory_orders`
    (`FACTORY_ORDER_SCHEMA`) are all the game's, also those that start no sample.
    """
    for name, value in {
        "own": OWN,
        "ally": ALLY,
        "enemy": ENEMY,
        "heavy_structure": HEAVY_METAL_COST,
        "heavy_mobile": MOBILE_HEAVY_METAL_COST,
        "t3_mobile": MOBILE_T3_METAL_COST,
        "strike_air_near": STRIKE_AIR_NEAR,
        "strike_air_far": STRIKE_AIR_FAR,
        "no_strike_air": NO_STRIKE_AIR_DISTANCE,
        "look_frames": FACTORY_LOOK_FRAMES,
    }.items():
        connection.execute(f"set variable {name} = ?", [value])
    table_of(connection, "sample_rows", samples.with_row_index("sample_index"))
    table_of(connection, "unit_traits", traits)
    factory_tables(connection, timeline)
    if resources is None:
        resources = pl.DataFrame(
            schema={"team": pl.Int16, "frame": pl.Int32, **dict.fromkeys(RESOURCES, pl.Float32)}
        )
    table_of(connection, "resource_readings", resources)
    table_of(connection, "factory_orders", factory_orders.select(list(FACTORY_ORDER_SCHEMA)))
    connection.execute((SQL_DIRECTORY / "view_totals.sql").read_text(), [match_id])
    connection.execute((SQL_DIRECTORY / "strike_air.sql").read_text(), {"match_id": match_id})
    connection.execute((SQL_DIRECTORY / "factory_looks.sql").read_text())
    result = connection.sql((SQL_DIRECTORY / "sample_scalars.sql").read_text())
    return result.pl().fill_null(0)
