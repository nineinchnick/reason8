"""Which army units does the player select when giving a MOVE?

Run 'uv run python -m tools.forecast_army ORDERS' on a small training and
validation slice from 'reason8 army orders'. The forecast gets the command
type and time, never its recipients, group size or point. No live orders.
"""

import argparse
from pathlib import Path

import polars as pl
import xgboost as xgb
from polars import col

from reason8.context import views_sql
from reason8.replays.replay import GAME_SPEED
from tools.army_selection import HISTORY, KEY, SQL, STATE, load

METHODS = ["repeat", "history", "state", "combined"]


def _fit(name, train, validation, fields, *, predict=None):
    model, held_out, _ = train_selection(name, train, validation, fields)
    # Only the loss of the replacement model is conditional on a true switch.
    # It must make a prediction on every candidate, including false alarms.
    if predict is not None:
        return model.inplace_predict(predict.select(fields).to_numpy())
    return model.predict(held_out)


def train_selection(name, train, validation, fields, *, rounds=60, leaves=15):
    """Limit CPU cost with shallow trees. Give each MOVE the same total weight."""

    def matrix(rows, reference=None):
        return xgb.QuantileDMatrix(
            rows.select(fields).to_numpy(),
            label=rows["selected"].cast(pl.Float32).to_numpy(),
            weight=(1 / rows["roster"]).to_numpy(),
            nthread=4,
            max_bin=128,
            ref=reference,
        )

    if train.is_empty() or validation.is_empty() or train["selected"].n_unique() != 2:
        raise ValueError(f"Need more examples for {name}")
    training = matrix(train)
    held_out = matrix(validation, training)
    losses = {}
    model = xgb.train(
        dict(
            objective="binary:logistic",
            nthread=4,
            tree_method="hist",
            max_leaves=leaves,
            grow_policy="lossguide",
            learning_rate=0.15,
            max_bin=128,
            eval_metric="logloss",
            seed=348,
        ),
        training,
        rounds,
        evals=[(training, "train"), (held_out, "validation")],
        verbose_eval=False,
        evals_result=losses,
    )
    leaves = sum(tree.count('"leaf"') for tree in model.get_dump(dump_format="json"))
    print(f"{name} · {len(train):,} training rows · {leaves} leaves")
    for step in (rounds // 3, 2 * rounds // 3, rounds):
        train_loss = losses["train"]["logloss"][step - 1]
        validation_loss = losses["validation"]["logloss"][step - 1]
        print(f"  {step}  {train_loss:.5f} / {validation_loss:.5f}")
    return model, held_out, losses


def _groups(steps, rows):
    """Summarize previous recipients and the rest of the army separately."""
    common = "frame gap previous_size shift formation moves unmoved".split()
    attributes = (
        "age moves_since orders distance to_point same_type speed motion "
        "health damage finished_age metal"
    ).split()
    with views_sql.temporary_database(threads=4) as connection:
        connection.register("candidates", rows.to_arrow())
        connection.execute("set variable attributes = ?", [attributes])
        groups = pl.from_arrow(connection.sql((SQL / "groups.sql").read_text()).to_arrow_table())
    # Preserve the input layout used by the switch model.
    fields = [
        *common,
        "army_size",
        "remaining",
        *(
            f"{name}_{previous}_{kind}"
            for previous in (0, 1)
            for name in attributes
            for kind in ("mean", "max", "min")
        ),
    ]
    groups = groups.select(*KEY, *fields)
    labels = steps.select(*KEY, col("disjoint").alias("selected"))
    groups = groups.join(labels, on=KEY, validate="1:1", maintain_order="left").with_columns(
        pl.lit(1.0).alias("roster")
    )
    switches = rows.join(
        steps.filter(col("disjoint")).select(KEY), on=KEY, how="semi", maintain_order="left"
    )
    return groups, switches, fields


def predict(train, validation):
    training, changes, fields = _groups(*train)
    held_out, switches, _ = _groups(*validation)
    rows = validation[1]
    print("Probability error on training / validation at rounds 20, 40 and 60")
    change = _fit("switch", training, held_out, fields)
    replacement = _fit("replacement", changes, switches, HISTORY + STATE, predict=rows)
    history = _fit("history", train[1], rows, HISTORY)
    state = _fit("state", train[1], rows, HISTORY + STATE)
    decisions = held_out.select(KEY).with_columns(pl.Series("switch", change >= 0.5))
    return (
        rows.select(*KEY, "unit_id", "finished_age")
        .with_columns(
            pl.Series("history", history),
            pl.Series("state", state),
            pl.Series("replacement", replacement),
        )
        .join(decisions, on=KEY, maintain_order="left")
        .with_columns(
            pl.when(col("switch"))
            .then(col("replacement"))
            .otherwise(col("state"))
            .alias("combined")
        )
    )


def score(steps, predictions):
    """Keep the original group as the target even when some units are ineligible."""
    with views_sql.temporary_database(threads=4) as connection:
        connection.register("steps", steps.to_arrow())
        connection.register("predictions", predictions.to_arrow())
        return pl.from_arrow(connection.sql((SQL / "score.sql").read_text()).to_arrow_table())


def report(data):
    changed = col("changed")
    separate = col("disjoint") & (col("repeat").list.len() > 0)
    print(
        "Switches predicted / correct / actual",
        data["switch"].sum(),
        data.filter(col("switch") & col("disjoint")).height,
        data["disjoint"].sum(),
    )
    print("Combined selections with unfinished units", data["unfinished"].sum())
    print("Overlap % then exact % in order", *METHODS)
    slices = [
        ("all", pl.lit(True)),
        ("first", col("previous").is_null()),
        ("same", col("previous").is_not_null() & ~changed),
        ("changed", changed),
        ("partial", changed & ~col("disjoint")),
        ("disjoint", col("disjoint")),
        ("separate, previous available", separate),
        ("pause over 30s", col("gap") > 30 * GAME_SPEED),
        ("changed before 10m", changed & (col("frame") < 600 * GAME_SPEED)),
        ("changed from 10m", changed & (col("frame") >= 600 * GAME_SPEED)),
    ]
    for title in sorted(set(data["map"])):
        for name, subset in [("changed", changed), ("separate", separate)]:
            slices.append((f"{title} {name}", subset & (col("map") == title)))
    for title, condition in slices:
        part = data.filter(condition)
        if part.height:
            print(
                title,
                len(part),
                *[
                    f"{100 * part[name + '_' + metric].mean():.2f}"
                    for metric in ("overlap", "exact")
                    for name in METHODS
                ],
            )
    known = data.filter(separate)
    if known.height:
        print(
            "Given a true switch with previous units available (diagnostic only)",
            f"{100 * known['replacement_overlap'].mean():.2f}",
            f"{100 * known['replacement_exact'].mean():.2f}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument(
        "--finished-only",
        action="store_true",
        help="Restrict both fits and predictions to finished units. Keep all labels for scoring.",
    )
    parser.add_argument("--out", type=Path, help="Save validation selections to a new Parquet file")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Choose a new output file")
    splits = load(args.orders, finished_only=args.finished_only)
    for name, (steps, rows) in splits.items():
        print(
            name,
            len(steps),
            "moves,",
            len(rows),
            "candidates,",
            rows["selected"].sum(),
            "reachable recipients of",
            steps["truth"].list.len().sum(),
            flush=True,
        )
    predictions = predict(splits["train"], splits["validation"])
    data = score(splits["validation"][0], predictions)
    report(data)
    if args.out:
        with args.out.open("xb") as file:
            data.write_parquet(file)


if __name__ == "__main__":
    main()
