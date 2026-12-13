"""The army as the live army controller left it, for held-out moments of the general.

    uv run python -m tools.army_general_live PACKED/heldout GAMES/validation ARMY STARTS OUT

``ARMY`` and ``STARTS`` are the per-minute army and the starts of live games and replays
(columns ``source``, ``game``, ``map``, ``team``, ``minute``, ``x``, ``z``, ``metal``,
``finished``; starts with ``ally_team`` and ``controlled``). For each held-out moment
in the minutes the live games cover, the player's team is matched to the controlled team
of a live game on the same map that started at the same place, and its army and its allies' army
at that minute are written per cell in the player's frame (``own``, ``allies``), with
``chosen`` saying which moments have one.
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from polars import col

from reason8.army import general

#: A live team played the replay player's start when its start is this close (map units).
SAME_START = 400


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("packed", "games", "army", "starts", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--source", default="v2")
    arguments = parser.parse_args(argv)
    moments = pl.read_parquet(arguments.packed / "moments.parquet").with_row_index("moment")
    army = pl.read_parquet(arguments.army).filter(
        col("source") == arguments.source, col("finished")
    )
    starts = pl.read_parquet(arguments.starts).filter(col("source") == arguments.source)
    size = len(moments)
    own = np.zeros((size, general.CELLS), np.float32)
    allies = np.zeros((size, general.CELLS), np.float32)
    chosen = np.zeros(size, bool)
    last_minute = army["minute"].max()
    for (match_id,), rows in moments.group_by(["match_id"]):
        replay_starts = pl.read_parquet(arguments.games / str(match_id) / "starts.parquet")
        map_name = rows["map"][0]
        columns, map_rows = int(rows["columns"][0]), int(rows["rows"][0])
        for row in rows.iter_rows(named=True):
            minute = round(row["frame"] / (60 * general.SECOND))
            if minute < 1 or minute > last_minute:
                continue
            start = replay_starts.filter(col("team") == row["team"])
            if start.is_empty():
                continue
            # live games where the controller played this start, the same one throughout
            near = (
                starts.filter(col("map") == map_name, col("controlled"))
                .with_columns(
                    distance=(
                        (col("x") - start["x"][0]) ** 2 + (col("z") - start["z"][0]) ** 2
                    ).sqrt()
                )
                .filter(col("distance") < SAME_START)
                .sort("game")
            )
            if near.is_empty():
                continue
            matched = near.row((match_id + row["team"]) % len(near), named=True)
            live = matched["game"]
            candidates = starts.filter(col("game") == live)
            at_minute = army.filter(col("game") == live, col("minute") == minute)
            teams = candidates.filter(col("ally_team") == matched["ally_team"])["team"]
            mine = at_minute.filter(col("team") == matched["team"])
            theirs = at_minute.filter(
                col("team").is_in(teams.implode()), col("team") != matched["team"]
            )
            flips = int(row["flips"])
            index = row["moment"]
            for target, units in ((own, mine), (allies, theirs)):
                cx = np.clip(units["x"].to_numpy() // general.CELL, 0, columns - 1)
                cz = np.clip(units["z"].to_numpy() // general.CELL, 0, map_rows - 1)
                cx = columns - 1 - cx if flips & 1 else cx
                cz = map_rows - 1 - cz if flips & 2 else cz
                np.add.at(target[index], cz * general.SIDE + cx, units["metal"].to_numpy())
            chosen[index] = own[index].sum() > 0
    np.savez(arguments.out, chosen=chosen, own=own, allies=allies)
    print(f"{chosen.sum()} of {size} moments with a live layout")


if __name__ == "__main__":
    main()
