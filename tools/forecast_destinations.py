"""Predict per-unit MOVE points, given the time and actual selected units."""

import argparse
import json
from pathlib import Path

import polars as pl
import xgboost as xgb
from polars import col

from reason8 import paths
from reason8.context import views_sql
from tools.army_selection import END, GAME_SPEED, KEY, SQL, load

UNIT = (
    "frame gap previous_size shift formation age orders repeat "
    "finished_age health speed range metal x z"
).split()
INPUTS = (
    UNIT
    + """
elapsed movement_x movement_z selected_count mean_x mean_z mean_movement_x mean_movement_z
remaining_x remaining_z spread_x spread_z previous_spread_x previous_spread_z
group_remaining_x group_remaining_z to_center_x to_center_z
""".split()
)


def points(connection, candidates, packets):
    views_sql.table_of(connection, "candidates", candidates)
    views_sql.table_of(connection, "packets", packets)
    return connection.sql((SQL / "destinations.sql").read_text()).pl()


def inputs(directory, split, examples):
    steps, candidates = examples
    selected = candidates.filter(col("selected")).select(*KEY, "unit_id", *UNIT)
    if len(selected) != steps["truth"].list.len().sum():
        raise ValueError("Selected units are missing from the roster")
    policy = json.loads((directory / "manifest.json").read_text())["policy_table"]["name"]
    root = paths.data_dir() / "datasets" / policy / "timelines"
    games = []
    with views_sql.temporary_database(threads=4) as connection:
        connection.execute("set variable end_frame = ?", [END])
        connection.execute("set variable second = ?", [GAME_SPEED])
        for kind in ("units", "positions"):
            connection.execute(
                f"set variable {kind}_file = ?", [str(root / kind / f"{split}.parquet")]
            )
        for (match,), units in selected.group_by("match_id", maintain_order=True):
            packets = pl.read_parquet(
                directory / split / f"{match}.parquet",
                columns=[
                    "player_slot",
                    "step_index",
                    "frame",
                    "gesture_seq",
                    "command",
                    "unit_ids",
                    "params",
                ],
            )
            connection.execute("set variable game = ?", [match])
            connection.execute((SQL / "timelines.sql").read_text())
            games.append(points(connection, units, packets))
    return pl.concat(games)


def fit(training, validation, axis):
    def matrix(rows, reference=None):
        target = rows["target_" + axis] - rows["start_" + axis]
        return xgb.QuantileDMatrix(
            rows.select(INPUTS).to_numpy(),
            label=target.to_numpy(),
            ref=reference,
            nthread=4,
            max_bin=128,
        )

    train = matrix(training)
    held_out = matrix(validation, train)
    losses = {}
    model = xgb.train(
        dict(
            objective="reg:absoluteerror",
            eval_metric="mae",
            tree_method="hist",
            max_leaves=15,
            grow_policy="lossguide",
            max_bin=128,
            learning_rate=0.15,
            nthread=4,
            seed=352,
        ),
        train,
        60,
        evals=[(train, "training"), (held_out, "validation")],
        evals_result=losses,
        verbose_eval=False,
    )
    print(
        axis,
        "learned values",
        sum(tree.count('"leaf"') for tree in model.get_dump(dump_format="json")),
    )
    for iteration in (20, 40, 60):
        print(
            iteration,
            losses["training"]["mae"][iteration - 1],
            losses["validation"]["mae"][iteration - 1],
            flush=True,
        )
    return model.predict(held_out)


def score(training, validation):
    corrections = {axis: fit(training, validation, axis) for axis in ("x", "z")}

    def distance(prefix):
        x = col("target_x") - col(prefix + "x")
        z = col("target_z") - col(prefix + "z")
        return (x * x + z * z).sqrt()

    return validation.with_columns(
        *[
            (col("start_" + axis) + pl.Series(predicted)).alias("predicted_" + axis)
            for axis, predicted in corrections.items()
        ]
    ).select(
        *KEY,
        "unit_id",
        "elapsed",
        "frame",
        "gap",
        "target_x",
        "target_z",
        "predicted_x",
        "predicted_z",
        distance("history_").alias("history"),
        distance("").alias("position"),
        distance("start_").alias("fallback"),
        distance("predicted_").alias("learned"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new file")
    examples = load(args.orders)
    train, validation = (
        inputs(args.orders, split, examples[split]) for split in ("train", "validation")
    )
    print("Training and validation recipients", len(train), len(validation), flush=True)
    result = score(train, validation)
    with args.out.open("xb") as file:
        result.write_parquet(file)


if __name__ == "__main__":
    main()
