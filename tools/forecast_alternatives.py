"""Compare the last army group with the proposed alternative on saved MOVE steps."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from polars import col

from reason8.context import views_sql
from tools.army_selection import HISTORY, KEY, SQL, STATE
from tools.forecast_army import _fit

OBSERVATIONS = "to_point motion age orders moves_since distance damage health speed".split()
ATTRIBUTES = ["travel", "pace", "remaining_motion", *OBSERVATIONS]


def alternatives(rows, probabilities):
    inputs = rows.select(*KEY, "unit_id", "repeat", *OBSERVATIONS).with_columns(
        pl.Series("probability", probabilities)
    )
    with views_sql.temporary_database(threads=4) as connection:
        connection.register("proposed", inputs.to_arrow())
        connection.execute("set variable comparison = ?", [ATTRIBUTES])
        return connection.sql((SQL / "alternatives.sql").read_text()).pl()


def folds(steps):
    # Interleave games within each map, keeping teammates in the same fold.
    games = steps.select("map", "match_id").unique().sort("map", "match_id")
    for start in range(3):
        yield games["match_id"][start::3].to_list()


def train_alternatives(steps, rows, changes):
    parts = []
    for matches in folds(steps):
        training = changes.filter(~col("match_id").is_in(matches))
        held = rows.filter(col("match_id").is_in(matches))
        check = changes.filter(col("match_id").is_in(matches))
        predictions = _fit("held training matches", training, check, HISTORY + STATE, predict=held)
        parts.append(alternatives(held, predictions))
    return pl.concat(parts)


def fit(cache, output):
    def read(split, table):
        return pl.read_parquet(cache / f"False-{split}-{table}.parquet")

    train = read("train", "groups")
    validation = read("validation", "groups")
    examples = read("train", "rows")
    steps = read("train", "steps")
    changes = examples.join(
        steps.filter(col("disjoint")).select(KEY), on=KEY, how="semi", maintain_order="left"
    )
    prior = pl.read_parquet(cache / "False-results.parquet")
    candidates = read("validation", "rows")
    switches = candidates.join(
        prior.filter(col("disjoint")).select(KEY), on=KEY, how="semi", maintain_order="left"
    )
    probability = _fit(
        "validation replacement", changes, switches, HISTORY + STATE, predict=candidates
    )
    validation_extra = alternatives(candidates, probability)
    assert (
        prior.join(validation_extra, on=KEY, validate="1:1")
        .select((col("replacement") == col("proposal")).all())
        .item()
    )
    training_extra = train_alternatives(steps, examples, changes)
    fields = [key for key in train.columns if key not in [*KEY, "selected", "roster"]]
    baseline = _fit("switch control", train, validation, fields)
    train = train.join(training_extra, on=KEY, validate="1:1", maintain_order="left")
    validation = validation.join(validation_extra, on=KEY, validate="1:1", maintain_order="left")
    fields.extend(key for key in training_extra.columns if key not in [*KEY, "proposal"])
    probability = _fit("compare groups", train, validation, fields)
    scores = validation.select(KEY).with_columns(
        pl.Series("probability", probability), pl.Series("control", baseline)
    )
    scored = prior.join(scores, on=KEY, validate="1:1", maintain_order="left")
    assert len(scored) == len(prior) and np.array_equal(
        scored["control"].to_numpy() >= 0.5, scored["switch"].to_numpy()
    )
    scored = scored.with_columns((col("probability") >= 0.5).alias("change"))
    scored = scored.with_columns(
        pl.when(col("change"))
        .then(col("replacement_" + metric))
        .otherwise(col("state_" + metric))
        .alias("new_" + metric)
        for metric in ("overlap", "exact")
    )
    scored.write_parquet(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fit(args.cache, args.output)
