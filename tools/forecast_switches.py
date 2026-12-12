"""Does short command history predict rapid switches between army groups?

Run 'uv run python -m tools.forecast_switches ORDERS' on the same small
development split as tools.forecast_army. The unit pickers stay fixed.
"""

import argparse
from pathlib import Path

import polars as pl
from polars import col

from reason8.context import views_sql
from reason8.replays.replay import GAME_SPEED
from tools import forecast_army
from tools.army_selection import KEY, SQL, STEP, load


def recent(connection, steps, packets):
    """Use only the times of the moves to score, never their targets."""
    views_sql.table_of(connection, "decisions", steps.select(*STEP, "frame"))
    views_sql.table_of(connection, "packets", packets)
    raw = pl.from_arrow(connection.sql((SQL / "recent.sql").read_text()).to_arrow_table())
    # Six gestures give five adjacent pairs. The newest gesture always
    # shares units with itself, so skip that constant comparison.
    pairs = {"same", "shared", "spacing", "point_distance"}
    return raw.select(
        *STEP,
        *[
            col(name).list.get(index).cast(pl.Float32).alias(f"{name}_{index}")
            for name in raw.columns[2:]
            for index in range(int(name == "with_latest"), 5 if name in pairs else 6)
        ],
    )


def inputs(directory, split, examples):
    groups, _, fields = forecast_army._groups(*examples)
    history = []
    with views_sql.temporary_database(threads=4) as connection:
        for (match,), steps in groups.group_by("match_id", maintain_order=True):
            packets = pl.read_parquet(
                directory / split / f"{match}.parquet",
                columns=[
                    "player_slot",
                    "frame",
                    "gesture_seq",
                    "command",
                    "origin",
                    "shift",
                    "unit_ids",
                    "params",
                ],
            )
            previous = recent(connection, steps, packets)
            if not previous.select(STEP).equals(steps.select(STEP)):
                raise ValueError(f"History and decisions differ in {match}")
            history.append(previous.drop(STEP))
    extra = pl.concat(history)
    return groups.hstack(extra), fields + extra.columns


def compare(scores, switches):
    """Score the same two possible selections under both switch predictions."""
    data = scores.join(switches, on=KEY, how="left", validate="1:1", maintain_order="left")
    # Match the number of proposals offline only. A live player cannot rank
    # probabilities against those of a whole set of future games.
    matched = col("probability").rank("ordinal", descending=True) <= data["switch"].sum()
    data = data.with_columns(
        (col("probability") >= 0.5).fill_null(False).alias("recent"),
        matched.fill_null(False).alias("matched"),
    )
    return data.with_columns(
        pl.when(col(method))
        .then(col("replacement_" + measure))
        .otherwise(col("state_" + measure))
        .alias(method + "_" + measure)
        for method in ("recent", "matched")
        for measure in ("overlap", "exact")
    )


def report(data):
    separate = col("disjoint") & (col("repeat").list.len() > 0)
    rapid = separate & (col("gap") <= GAME_SPEED)
    slices = [
        ("all", pl.lit(True)),
        ("same", col("previous").is_not_null() & ~col("changed")),
        ("partial", col("changed") & ~col("disjoint")),
        ("rapid", rapid),
        ("slower", separate & (col("gap") > GAME_SPEED)),
        ("rapid before 10m", rapid & (col("frame") < 600 * GAME_SPEED)),
        ("rapid from 10m", rapid & (col("frame") >= 600 * GAME_SPEED)),
    ]
    for title in sorted(set(data["map"])):
        slices.append((title, rapid & (col("map") == title)))
    print("Subset, count, then overlap %, exact %, switches detected, false alarms")
    print("Methods in order: original, recent gestures, matched proposal count (diagnostic)")
    for title, condition in slices:
        part = data.filter(condition)
        if part.is_empty():
            continue
        values = []
        for method, indicator in (
            ("combined", "switch"),
            ("recent", "recent"),
            ("matched", "matched"),
        ):
            values.append(
                f"{100 * part[method + '_overlap'].mean():.3f} "
                f"{100 * part[method + '_exact'].mean():.3f} "
                f"{(part[indicator] & part['disjoint']).sum()} "
                f"{(part[indicator] & ~part['disjoint']).sum()}"
            )
        print(title, len(part), *values, sep=" | ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("--out", type=Path, help="Save per-move validation scores")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Choose a new output file")
    examples = load(args.orders)
    predictions = forecast_army.predict(examples["train"], examples["validation"])
    scores = forecast_army.score(examples["validation"][0], predictions)
    training, fields = inputs(args.orders, "train", examples["train"])
    validation, _ = inputs(args.orders, "validation", examples["validation"])
    probability = forecast_army._fit("recent", training, validation, fields)
    switches = validation.select(KEY).with_columns(pl.Series("probability", probability))
    data = compare(scores, switches)
    report(data)
    if args.out:
        with args.out.open("xb") as file:
            data.write_parquet(file)


if __name__ == "__main__":
    main()
