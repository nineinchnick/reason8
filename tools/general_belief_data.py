"""Pack current enemy commander labels independently of team observations."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch

from reason8.army import general
from reason8.army.general_data import SQL
from reason8.context import views_sql
from tools.army_general_data import Sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for split, name in (("validation", "heldout"), ("train", "train")):
        sources = Sources(split)
        moments = pl.read_parquet(args.packed / name / "moments.parquet")
        games = moments.partition_by("match_id", as_dict=True)
        with views_sql.temporary_database(threads=2, memory_limit="3GB") as connection:
            views_sql.table_of(connection, "kinds", sources.kinds)
            for (match,), game in games.items():
                target = args.out / f"{match}.npz"
                if target.exists():
                    continue
                for table in ("units", "positions", "teams"):
                    source = (
                        sources.policy / "teams.parquet"
                        if table == "teams"
                        else sources.policy / "timelines" / table / f"{split}.parquet"
                    )
                    connection.execute(
                        f"create or replace temp table {table} as "
                        "select * from read_parquet(?) where match_id = ?",
                        [str(source), match],
                    )
                labels = targets(connection, game)
                temporary = target.with_suffix(".tmp.npz")
                np.savez_compressed(
                    temporary, labels=labels, keys=game.select("team", "frame").to_numpy()
                )
                temporary.replace(target)
                print(split, match, len(game), flush=True)


def targets(connection, game):
    decisions = game.select("team", "frame", "flips", "columns", "rows").with_row_index("moment")
    connection.register("decisions", decisions.to_arrow())
    connection.execute((SQL / "commander_targets.sql").read_text())
    rows = connection.sql("select * from enemy_commander_targets").fetchnumpy()
    connection.unregister("decisions")
    result = np.zeros((len(game), general.CELLS), np.float32)
    cells = rows["row_index"] * general.SIDE + rows["column_index"]
    result[rows["moment"], cells] = rows["share"]
    totals = result.sum(axis=1)
    np.testing.assert_allclose(totals[totals > 0], 1, atol=1e-6)
    return result


def load_labels(directory, moments):
    result = np.empty((len(moments), general.CELLS), np.float32)
    for (match,), game in moments.with_row_index().partition_by("match_id", as_dict=True).items():
        with np.load(directory / f"{match}.npz") as saved:
            np.testing.assert_array_equal(saved["keys"], game.select("team", "frame").to_numpy())
            result[game["index"].to_numpy()] = saved["labels"]
    return torch.from_numpy(result)


if __name__ == "__main__":
    main()
