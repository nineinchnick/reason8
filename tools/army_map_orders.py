"""Supply the selection and time of a MOVE, then reconstruct earlier destinations."""

import argparse
import json
from pathlib import Path

import polars as pl
from polars import col

from reason8 import paths
from reason8.army.orders import move_targets
from reason8.context import views_sql
from tools.army_selection import END, GAME_SPEED, KEY, SQL, STEP, load


def points(connection, candidates, packets):
    targets = move_targets(packets).filter(col("frame").is_between(1, END - 1))
    views_sql.table_of(connection, "candidates", candidates)
    views_sql.table_of(connection, "targets", targets)
    result = connection.sql((SQL / "map_orders.sql").read_text()).pl()
    if len(result) != targets["first_in_step"].sum():
        raise ValueError("Missing or repeated MOVE recipient")
    return result


def inputs(directory, split, examples, output):
    steps, candidates = examples
    selected = candidates.filter(col("selected")).select(
        *KEY,
        "unit_id",
        col("frame").cast(pl.Int32),
        "gap",
        "previous_size",
        "shift",
        "formation",
        "orders",
        "repeat",
        "finished_age",
        "health",
        "speed",
        "range",
        "metal",
        "x",
        "z",
    )
    if len(selected) != steps["truth"].list.len().sum():
        raise ValueError("Selected units are missing from the roster")
    policy = json.loads((directory / "manifest.json").read_text())["policy_table"]["name"]
    root = paths.data_dir() / "datasets" / policy / "timelines"
    output.mkdir(parents=True, exist_ok=True)
    with views_sql.temporary_database(threads=4) as connection:
        connection.execute("set variable end_frame = ?", [END])
        connection.execute("set variable second = ?", [GAME_SPEED])
        for kind in ("units", "positions"):
            connection.execute(
                f"set variable {kind}_file = ?", [str(root / kind / f"{split}.parquet")]
            )
        for (match,), units in selected.group_by("match_id", maintain_order=True):
            packets = pl.read_parquet(directory / split / f"{match}.parquet")
            connection.execute("set variable game = ?", [match])
            connection.execute((SQL / "timelines.sql").read_text())
            result = points(connection, units, packets)
            assessment = steps.filter(col("match_id") == match).select(
                *STEP, "changed", "disjoint", col("previous").is_null().alias("first")
            )
            result = result.join(assessment, on=STEP, validate="m:1", maintain_order="left")
            result.write_parquet(output / f"{match}.parquet")
            print(split, match, len(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new directory")
    for split, examples in load(args.orders).items():
        inputs(args.orders, split, examples, args.out)


if __name__ == "__main__":
    main()
