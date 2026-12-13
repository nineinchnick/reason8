"""Add the player's visible army counts to complete, regular command histories."""

import argparse
import json
from pathlib import Path

import polars as pl
from polars import col

from reason8 import paths
from reason8.analysis.unit_classes import ARMY
from reason8.context import views_sql
from tools.army_clock import END, SQL, WIDTH


def attach(connection, rows):
    views_sql.table_of(connection, "clock", rows)
    connection.execute("set variable width = ?", [WIDTH])
    result = connection.sql(SQL.with_name("roster.sql").read_text()).pl()
    if result.filter((col("finished") < 0) | (col("unfinished") < 0)).height:
        raise ValueError("Invalid unit ownership intervals")
    return result


def build(orders, windows, out):
    manifest = json.loads((orders / "manifest.json").read_text())
    root = paths.data_dir() / "datasets"
    policy = root / manifest["policy_table"]["name"]
    if (
        json.loads((policy / "manifest.json").read_text())["built_at"]
        != manifest["policy_table"]["built_at"]
    ):
        raise ValueError("Mismatched policy timelines")
    classes = (
        pl.read_parquet(root / manifest["army_table"] / "unit_classes.parquet")
        .filter(col("class").is_in(ARMY))
        .select("unit_def")
    )
    if classes["unit_def"].n_unique() != len(classes):
        raise ValueError("Duplicate army units")
    games = pl.read_parquet(orders / "games.parquet")
    out.mkdir(parents=True)
    with views_sql.temporary_database(threads=4) as connection:
        views_sql.table_of(connection, "army", classes)
        for split in ("train", "validation"):
            (out / split).mkdir()
            path = policy / "timelines" / "units" / f"{split}.parquet"
            matches = games.filter(col("split") == split)["match_id"].to_list()
            for source in sorted((windows / split).glob("*.parquet")):
                match = int(source.stem)
                rows = pl.read_parquet(source)
                if match not in matches or rows["match_id"].unique().to_list() != [match]:
                    raise ValueError(f"Unknown match {match}")
                connection.execute(
                    """
                    create or replace temp table lives as
                    select team, from_frame, finished_frame, until_frame
                    from read_parquet(?) join army using (unit_def)
                    where moves and match_id = ? and from_frame < ?
                """,
                    [str(path), match, END],
                )
                joined = attach(connection, rows)
                joined.write_parquet(out / split / source.name)
                print(split, match, len(joined), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("windows", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.orders, args.windows, args.out)


if __name__ == "__main__":
    main()
