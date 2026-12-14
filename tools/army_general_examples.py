"""Held-out moments of the army's general in game terms: what was at stake, where the
player's army stood, where it stood 60 s later and where the network wanted it.

    uv run python -m tools.army_general_examples PACKED RUN --count 4

Picks moments where the army moved, from different games, one in each quarter of how
much better than "stay" the network was. Places are map coordinates of cell centres with
how far towards the enemy they are (0 at the player's side, 1 at the enemy's).
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from polars import col

from reason8.army import general


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("packed", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    arguments = parser.parse_args(argv)
    packed = general.Packed.load(arguments.packed / arguments.split)
    predicted = np.load(arguments.run / f"{arguments.split}_predicted.npy").astype(np.float32)
    scores = pl.read_parquet(arguments.run / f"{arguments.split}_scores.parquet")
    moments = packed.moments.with_row_index("moment")
    table = (
        scores.select("moment", "moved_60s", "emd_visible_60s", "emd_stay_60s")
        .join(moments.select("moment", "match_id", "team", "map", "frame"), on="moment")
        .filter(col("moved_60s"), col("frame") >= 3 * 60 * general.SECOND)
        .with_columns(gain=1 - col("emd_visible_60s") / col("emd_stay_60s"))
        .sort("gain")
    )
    rng = np.random.default_rng(arguments.seed)
    quarters = np.array_split(np.arange(len(table)), arguments.count)
    used = set()
    for quarter in quarters[::-1]:
        for index in rng.permutation(quarter):
            row = table.row(int(index), named=True)
            if row["match_id"] in used:
                continue
            used.add(row["match_id"])
            print(describe(packed, predicted, row))
            break


def describe(packed, predicted, row) -> str:
    moment = row["moment"]
    info = packed.moments.row(moment, named=True)
    columns, rows, flips = int(info["columns"]), int(info["rows"]), int(info["flips"])
    static = packed.static[packed.player[moment]].astype(np.float32)
    front = static[general.STATIC.index("front")]
    begin, end = packed.offsets[moment], packed.offsets[moment + 1]
    cells = {}
    for channel, cell, value in zip(
        packed.channel[begin:end], packed.cell[begin:end], packed.value[begin:end], strict=True
    ):
        cells.setdefault(general.CELL_CHANNELS[channel], {})[int(cell)] = float(value)

    def place(cell: int) -> str:
        cx, cz = cell % general.SIDE, cell // general.SIDE
        cx = columns - 1 - cx if flips & 1 else cx
        cz = rows - 1 - cz if flips & 2 else cz
        x, z = (cx + 0.5) * general.CELL, (cz + 0.5) * general.CELL
        return f"({x:.0f}, {z:.0f}) at {front[cell]:.2f}"

    def top(shares: np.ndarray, count: int = 3) -> str:
        order = np.argsort(shares)[::-1][:count]
        return ", ".join(f"{shares[c]:.0%} {place(int(c))}" for c in order if shares[c] >= 0.05)

    def enemy(shares: np.ndarray) -> str:
        return f"{shares[front > general.ENEMY_HALF].sum():.0%}"

    def counted(name: str) -> str:
        values = cells.get(name, {})
        found = sorted(values, key=lambda cell: -values[cell])[:3]
        scale = 100 if name in general.LOG_METAL_CHANNELS else 1
        return ", ".join(f"{np.expm1(values[c]) * scale:.0f} {place(c)}" for c in found) or "none"

    army = packed.army_targets(np.array([moment]))[0]
    now, later = army[0], army[2]
    class_metal = packed.class_metal[moment]
    wanted = (predicted[moment, :, 1] * (class_metal / class_metal.sum())[:, None]).sum(0)
    events = [name for name in general.EVENT_CHANNELS if cells.get(name)]
    minute, second = divmod(info["frame"] // general.SECOND, 60)
    kind = "30 s tick" if info["tick"] else "event: " + ", ".join(info["kinds"])
    return "\n".join(
        [
            f"### {info['map']}, match {info['match_id']}, player {info['team']}, "
            f"{minute}:{second:02d} ({kind})",
            f"- army: {info['metal']:.0f} metal in {info['units']} units",
            f"- own extractors: {counted('own_extractors')}; builders: {counted('own_builders')}",
            f"- enemy army seen (metal): {counted('enemy_army')}",
            f"- recent events nearby: {', '.join(events) or 'none'}",
            f"- army now: {top(now)} (enemy half {enemy(now)})",
            f"- army 60 s later: {top(later)} (enemy half {enemy(later)})",
            f"- network wanted: {top(wanted)} (enemy half {enemy(wanted)})",
            f"- distance to where it stood: network {row['emd_visible_60s']:.0f}, "
            f"stay {row['emd_stay_60s']:.0f}",
            "",
        ]
    )


if __name__ == "__main__":
    main()
