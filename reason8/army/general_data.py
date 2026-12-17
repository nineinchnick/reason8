"""Queries shared by general training and live input checks."""

import hashlib
import json
from pathlib import Path

import polars as pl

from reason8.analysis import unit_classes as classes
from reason8.context import views_sql
from reason8.context.army_views_sql import SQL_DIRECTORY as ARMY_VIEWS
from reason8.replays.replay import GAME_SPEED

SQL = Path(__file__).parent / "sql" / "general"
SECOND = GAME_SPEED
#: Map units per cell: divides all three maps of the games (6144, 8192, 10240, 12288),
#: about one fight's area (threats within 800 units are one threat).
CELL = 1024
HORIZONS = (0, 30 * SECOND, 60 * SECOND, 120 * SECOND)
TICK = 30 * SECOND
LAST_MOMENT = 18 * 60 * SECOND
END = LAST_MOMENT + HORIZONS[-1]
MOMENT_KINDS = ("ping", "help", "threat", "big", "loss", "sighting", "arrival")
SETTINGS = {
    "cell": CELL,
    "tick_frames": TICK,
    "last_frame": LAST_MOMENT,
    "end_frame": END,
    "horizon_frames": HORIZONS[-1],
    "debounce_frames": 5 * SECOND,
    "snapshot_frames": 5 * SECOND,
    "arrival_frames": 15 * SECOND,
    "arrival_share": 0.15,
    "arrival_metal": 300,
    "big_metal": 2000,
    "loss_frames": 60 * SECOND,
    "damage_frames": 30 * SECOND,
    "event_frames": 90 * SECOND,
    "event_half_life_frames": 30 * SECOND,
}
FILES = (
    "01_timelines.sql",
    views_sql.SHARED_SQL / "lives.sql",
    "02_army.sql",
    "03_snapshots.sql",
    "04_events.sql",
    "05_moments.sql",
    views_sql.SHARED_SQL / "lives.sql",
    views_sql.SHARED_SQL / "enemy_sightings.sql",
    ARMY_VIEWS / "radar_error.sql",
    "06_cells.sql",
    "07_targets.sql",
)


#: A unit's class in the general: an aircraft that only fights aircraft is a fighter.
FIGHTER = "fighter"


def general_classes(unit_classes: pl.DataFrame) -> pl.DataFrame:
    """What the general counts each unit type as (`unit_classes`: the army table's unit
    classes): its class, with fighters (`FIGHTER`) apart from other aircraft, since
    players use them apart from the rest of the air, its metal and whether it is an
    extractor."""
    return unit_classes.select(
        "unit_def",
        pl.when((pl.col("class") == classes.AIR) & (pl.col("detail") == FIGHTER))
        .then(pl.lit(FIGHTER))
        .otherwise(pl.col("class"))
        .alias("class"),
        "metal",
        "extractor",
    )


def unit_classes_json(kinds: pl.DataFrame) -> str:
    classes = {
        row["unit_def"]: {
            "class": row["class"],
            "metal": float(row["metal"] or 0.0),
            "extractor": bool(row["extractor"]),
        }
        for row in kinds.sort("unit_def").iter_rows(named=True)
    }
    return json.dumps(classes, indent=1) + "\n"


def unit_classes_sha256(kinds: pl.DataFrame) -> str:
    return hashlib.sha256(unit_classes_json(kinds).encode()).hexdigest()
