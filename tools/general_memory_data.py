"""Extract both optional input families at the packed full-game decisions.

Use the same PACKED and baseline scores as tools.full_game_general. Give each
family (coverage, contacts, both) its own RUN, BUNDLE and output scores.

    uv run python -m tools.general_memory_data PACKED MEMORY
    uv run python -m tools.army_general_train fit PACKED RUN --memory MEMORY \
        --family coverage --width 64 --blocks 6 --steps 12016 --checks 8 --emd 0.9 --home 0.3
    uv run python -m tools.export_full_game_general RUN PACKED BASELINE BUNDLE --memory MEMORY
    uv run python -m tools.score_full_game_general PACKED/heldout SCORES.parquet \
        BUNDLE TRIAL.parquet --memory MEMORY

The game uses clamp_game_time=off and general_retreat_cut=0.80.
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from reason8 import paths
from reason8.army import general_memory
from reason8.context import views_sql
from tools.army_general_data import Sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--heldout-only", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    marker = args.out / "visible_enemy_types"
    if not marker.exists() and any(args.out.glob("*.npz")):
        raise ValueError("Use a fresh output directory to avoid mixing in undisguised contacts")
    marker.touch()
    for split, name in (("validation", "heldout"), ("train", "train")):
        if args.heldout_only and split != "validation":
            continue
        sources = Sources(split)
        moments = pl.read_parquet(args.packed / name / "moments.parquet")
        games = moments.partition_by("match_id", as_dict=True)
        for (match,) in sorted(games)[args.shard :: args.shards]:
            target = args.out / f"{match}.npz"
            if target.exists():
                continue
            game = games[match,]
            replay = sources.games.filter(pl.col("match_id") == match)["replay"].item()
            planes = extract(sources, game, replay)
            temporary = target.with_suffix(".tmp.npz")
            np.savez_compressed(
                temporary, planes=planes, keys=game.select("team", "frame").to_numpy()
            )
            temporary.replace(target)
            print(split, match, len(game), flush=True)


def extract(sources, game, replay):
    match = int(game["match_id"][0])
    state = paths.data_dir() / "state-v8" / paths.partition(replay)
    with views_sql.temporary_database(threads=2, memory_limit="3GB") as connection:
        version = sources.games.filter(pl.col("match_id") == match)["game"].item()
        kinds = general_memory.visible_kinds(sources.kinds, paths.data_dir() / "bar", version)
        views_sql.table_of(connection, "kinds", kinds)
        for name in ("units", "positions", "sight", "coverage", "teams"):
            source = (
                sources.policy / "teams.parquet"
                if name == "teams"
                else sources.policy / "timelines" / name / f"{sources.split}.parquet"
            )
            connection.execute(
                f"create temp table {name} as select * from read_parquet(?) where match_id = ?",
                [str(source), match],
            )
        connection.execute(
            "create temp table entries as select distinct unit_id, ally_team, frame, x, z "
            "from read_parquet(?) where entered and sense='los'",
            [str(state / f"{replay}.visibility.parquet")],
        )
        return general_memory.build(connection, game)


if __name__ == "__main__":
    main()
