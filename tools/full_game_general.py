"""Rebuild the general's examples through 45 minutes on shared clean games.

Use a fresh directory for this experiment. Keep the 18-minute model's size and step
budget. The game must set clamp_game_time=off and general_retreat_cut=0.80.

    uv run python -m tools.full_game_general GAMES
    uv run python -m tools.army_general_train pack GAMES PACKED
    uv run python -m tools.army_general_train fit PACKED RUN --width 64 --blocks 6 \
        --steps 12016 --checks 8 --emd 0.9 --home 0.3
    uv run python -m tools.export_full_game_general RUN PACKED BASELINE BUNDLE
    uv run python -m tools.score_full_game_general PACKED/heldout BASELINE BUNDLE SCORES.parquet
"""

import argparse
import json
from pathlib import Path

import polars as pl

from reason8.army.general_data import HORIZONS, SECOND
from reason8.openings.clean import clean_match_ids
from tools.army_general_data import Sources, build_game

LAST_FRAME = 45 * 60 * SECOND


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for split in ("validation", "train"):
        sources = Sources(split)
        games = clean_games(sources)
        for game in games.sort("until_frame", descending=True).iter_rows(named=True):
            target = args.out / split / str(game["match_id"])
            done = target / "done.json"
            if done.exists():
                continue
            tables = build_game(sources, game, last_frame=LAST_FRAME)
            moments = tables["moments"]
            if len(moments):
                assert moments["frame"].max() <= min(LAST_FRAME, game["until_frame"] - HORIZONS[-1])
            target.mkdir(parents=True, exist_ok=True)
            for name, table in tables.items():
                table.write_parquet(target / f"{name}.parquet")
            summary = {"map": game["map"], "moments": len(moments)}
            done.write_text(json.dumps(summary) + "\n")
            print(split, game["match_id"], summary, flush=True)


def clean_games(sources):
    army = pl.read_parquet(sources.army / "games.parquet")
    shared = sources.games.join(
        army, on=["match_id", "split", "replay", "map", "until_frame"], how="semi"
    )
    clean = clean_match_ids(shared["match_id"], resimulated=True)
    return shared.filter(pl.col("match_id").is_in(clean))


if __name__ == "__main__":
    main()
