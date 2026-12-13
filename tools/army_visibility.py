"""Save the battlefield visible just before each player's MOVE decision.

Run with `uv run python -m tools.army_visibility ORDERS OUT`. Each game's
archive maps (player_slot, command frame) to a grid indexed by channel, z, x.
Own, allied and enemy units each have a mobile then a static channel.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from polars import col

from reason8 import paths
from reason8.army.orders import FORMAT
from reason8.context import team_views_sql, views_sql
from reason8.openings.dataset import split_of
from tools.army_selection import END

SQL = Path(__file__).parent / "sql" / "army_visibility"
SIZE = 32


def moments(packets: pl.DataFrame) -> pl.DataFrame:
    """Held updates share the first frame. Even an ambiguous destination needs a view."""
    return (
        packets.filter((col("command") == "MOVE") & col("step_frame").is_between(1, END - 1))
        .select(
            "match_id",
            col("player_slot").alias("team"),
            (col("step_frame") - 1).alias("state_frame"),
        )
        .unique()
        .sort("team", "state_frame")
    )


def battlefield(connection, decisions: pl.DataFrame, teams: pl.DataFrame) -> np.ndarray:
    """Count all units, including those under construction, for one game's decisions."""
    if teams["team"].n_unique() != len(teams) or not set(decisions["team"]) <= set(teams["team"]):
        raise ValueError("Missing or duplicate teams")
    ((width, depth),) = teams.select("map_x", "map_z").unique().rows()
    views_sql.table_of(connection, "teams", teams)
    views_sql.table_of(connection, "game_moments", decisions)
    for name in ("lives.sql", "enemy_sightings.sql"):
        connection.execute((views_sql.SHARED_SQL / name).read_text())
    cells = connection.execute(
        (SQL / "cells.sql").read_text(), {"size": SIZE, "width": width, "depth": depth}
    ).fetchnumpy()
    grid = np.zeros((len(decisions), 6, SIZE, SIZE), dtype=np.uint8)
    grid[cells["moment"], cells["channel"], cells["z"], cells["x"]] = cells["units"]
    return grid


def build(orders: Path, out: Path) -> None:
    manifest = json.loads((orders / "manifest.json").read_text())
    if manifest["format"] != FORMAT:
        raise ValueError("Expected player army orders")
    policy = paths.data_dir() / "datasets" / manifest["policy_table"]["name"]
    if (
        json.loads((policy / "manifest.json").read_text())["built_at"]
        != manifest["policy_table"]["built_at"]
    ):
        raise ValueError("The order table and unit timelines use different builds")
    games = pl.read_parquet(orders / "games.parquet")
    teams = pl.read_parquet(orders / "teams.parquet")
    if games["match_id"].n_unique() != len(games) or not set(games["split"]) <= {
        "train",
        "validation",
    }:
        raise ValueError("Use unique training and validation matches only")

    out.mkdir(parents=True, exist_ok=True)
    with (
        views_sql.temporary_database(threads=4) as connection,
        TemporaryDirectory(dir=out) as staging,
    ):
        team_views_sql.set_numbering(connection, [], [])
        connection.execute("set variable end_frame = ?", [END])
        for number, (match, split) in enumerate(games.select("match_id", "split").iter_rows(), 1):
            if split != split_of(match):
                raise ValueError(f"Incorrect split for {match}")
            packets = pl.read_parquet(
                orders / split / f"{match}.parquet",
                columns=["match_id", "player_slot", "command", "step_frame"],
            )
            if packets.is_empty() or not (packets["match_id"] == match).all():
                raise ValueError(f"Incorrect order file for {match}")
            decisions = moments(packets)
            for name in ("units", "positions", "sight"):
                timeline = policy / "timelines" / name / f"{split}.parquet"
                connection.execute(f"set variable {name}_file = ?", [str(timeline)])
            connection.execute("set variable game = ?", [match])
            connection.execute((SQL / "timelines.sql").read_text())
            grid = battlefield(connection, decisions, teams.filter(col("match_id") == match))
            archive = Path(staging) / f"{match}.npz"
            np.savez_compressed(
                archive,
                player_slot=decisions["team"].to_numpy(),
                frame=decisions["state_frame"].to_numpy() + 1,
                grid=grid,
            )
            archive.replace(out / archive.name)
            print(f"{number}/{len(games)} {match} {len(decisions)} views", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.orders, args.out)


if __name__ == "__main__":
    main()
