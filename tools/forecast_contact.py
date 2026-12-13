"""Test whether visible enemy positions help predict a switch between groups.

Run after tools.forecast_army with the same orders and its saved predictions.
"""

import argparse
import json
from pathlib import Path

import polars as pl
from polars import col

from reason8 import paths
from reason8.context import team_views_sql, views_sql
from tools import forecast_army
from tools.army_selection import END, GAME_SPEED, KEY, SQL, STEP, load


def contact(connection, units):
    views_sql.table_of(connection, "candidates", units)
    connection.execute((SQL / "sight.sql").read_text())
    for name in ("lives.sql", "enemy_sightings.sql"):
        connection.execute((views_sql.SHARED_SQL / name).read_text())
    features = connection.sql((SQL / "contact.sql").read_text()).pl()
    duplicates = connection.sql(
        "select player_slot, frame, unit_id from contact group by all having count(*) > 1 limit 1"
    )
    if duplicates.fetchall():
        raise ValueError("Overlapping sightings for one enemy")
    return features


def inputs(directory, split, examples):
    groups, _, fields = forecast_army._groups(*examples)
    policy = json.loads((directory / "manifest.json").read_text())["policy_table"]["name"]
    timelines = paths.data_dir() / "datasets" / policy / "timelines"
    rows = examples[1].select(*KEY, "frame", "repeat", "x", "z")
    tables = []
    with views_sql.temporary_database(threads=4) as connection:
        team_views_sql.set_numbering(connection, [], [])
        views_sql.table_of(connection, "teams", pl.read_parquet(directory / "teams.parquet"))
        for kind in ("units", "sight", "positions"):
            connection.execute(
                f"set variable {kind}_file = ?", [str(timelines / kind / f"{split}.parquet")]
            )
        connection.execute("set variable end_frame = ?", [END])
        connection.execute("set variable second = ?", [GAME_SPEED])
        connection.execute("set variable radius = 800")
        for (match,), units in rows.group_by("match_id", maintain_order=True):
            connection.execute("set variable game = ?", [match])
            features = contact(connection, units)
            if not features.select(STEP).equals(
                groups.filter(col("match_id") == match).select(STEP)
            ):
                raise ValueError(f"Sighting and decision keys differ in {match}")
            tables.append(features.drop(STEP))
    extra = pl.concat(tables)
    return groups.hstack(extra), fields + extra.columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    examples = load(args.orders)
    reference = pl.read_parquet(args.baseline)
    steps = examples["validation"][0]
    if not reference.select(steps.columns).equals(steps):
        parser.error("Baseline must cover the same validation moves in order")
    training, fields = inputs(args.orders, "train", examples["train"])
    validation, _ = inputs(args.orders, "validation", examples["validation"])
    probability = forecast_army._fit("contact", training, validation, fields)
    predictions = validation.select(KEY).with_columns(pl.Series("contact_p", probability))
    scores = reference.join(predictions, on=KEY, how="left", validate="1:1", maintain_order="left")
    with args.out.open("xb") as file:
        scores.write_parquet(file)


if __name__ == "__main__":
    main()
