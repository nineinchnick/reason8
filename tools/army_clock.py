"""Sample the first new army command in each fixed interval of a replay."""

import argparse
import json
from pathlib import Path

import polars as pl
from polars import col

from reason8.army.orders import FORMAT
from reason8.context import views_sql
from reason8.context.army import REPEAT_FRAMES
from reason8.openings.dataset import split_of
from tools.army_selection import END

SQL = Path(__file__).parent / "sql" / "army_clock" / "windows.sql"
WIDTH = REPEAT_FRAMES


def windows(connection, packets, slots, end=END):
    views_sql.table_of(connection, "packets", packets)
    views_sql.table_of(connection, "slots", slots.select("team"))
    connection.execute("set variable width = ?", [WIDTH])
    connection.execute("set variable end_frame = ?", [end])
    result = connection.sql(SQL.read_text()).pl()
    if len(result) != len(slots) * (end // WIDTH) or slots["team"].n_unique() != len(slots):
        raise ValueError("Expected one row per team per interval")
    return result


def build(orders, output, pilot):
    manifest = json.loads((orders / "manifest.json").read_text())
    if manifest["format"] != FORMAT or manifest["repeat_frames"] != WIDTH:
        raise ValueError("Incompatible army order format")
    games = pl.read_parquet(orders / "games.parquet").sort("match_id")
    teams = pl.read_parquet(orders / "teams.parquet")
    if games["match_id"].n_unique() != len(games) or set(games["split"]) != {"train", "validation"}:
        raise ValueError("Use distinct training and validation games")
    output.mkdir(parents=True)
    with views_sql.temporary_database(threads=4) as connection:
        for split in ("train", "validation"):
            (output / split).mkdir()
            subset = games.filter(col("split") == split)
            if pilot:
                subset = subset.head(1)
            for game in subset.iter_rows(named=True):
                match = game["match_id"]
                if split_of(match) != split or game["until_frame"] < END - 1:
                    raise ValueError(f"Short or misplaced game {match}")
                packets = pl.read_parquet(orders / split / f"{match}.parquet")
                slots = teams.filter(col("match_id") == match)
                if (
                    packets.is_empty()
                    or not (packets["match_id"] == match).all()
                    or not (packets["split"] == split).all()
                    or not set(packets["player_slot"]) <= set(slots["team"])
                ):
                    raise ValueError(f"Incorrect army orders for {match}")
                rows = windows(connection, packets, slots).with_columns(
                    pl.lit(match, dtype=pl.Int64).alias("match_id"),
                    pl.lit(game["map"]).alias("map"),
                )
                rows.write_parquet(output / split / f"{match}.parquet")
                print(split, match, len(rows), rows["step_index"].count(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    build(args.orders, args.out, args.pilot)


if __name__ == "__main__":
    main()
