"""Estimate uncertainty from repeated passes and from leaving out each fight."""

import json
import math
import sys
from pathlib import Path
from statistics import stdev

from reason8.evaluation.fights import t_quantile
from tools.tactical.search import metrics


def main(folder):
    rows = read(folder / "search.jsonl")
    arms = {"baseline": read(folder / "baseline.jsonl"), "local": [], "full": []}
    for row in rows:
        if "generation" in row:
            print(row)
        elif row["seed"] >= 11:
            mode = row["options"]["tactical_officer"].split(".")[0]
            arms[mode].append(row)
    expected = {
        (path.stem, seed)
        for path in Path(__file__).with_name("held").glob("*.toml")
        for seed in range(11, 17)
    }
    for arm, games in arms.items():
        if len(games) != 36 or {(row["fight"], row["seed"]) for row in games} != expected:
            raise ValueError(f"{arm} needs exactly six passes of the six held-out fights")
        print(arm, summary(games))
    for before, after in (("baseline", "local"), ("baseline", "full"), ("local", "full")):
        print(before, "to", after)
        for group in ("seed", "fight"):
            print(group, interval(arms[before], arms[after], group))


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summary(games):
    fields = (
        "destroyed",
        "lost",
        "died",
        "started",
        "active",
        "ticks",
        "local",
        "move",
        "advance",
        "focus",
    )
    return {
        **{key: sum(game.get(key, 0) for game in games) for key in fields},
        "metrics": metrics(games),
        "max_ms": max(game["max_ms"] for game in games),
        "officer_ms": max(game.get("officer_ms", 0) for game in games),
        "governor_failures": sum(bool(game["governor"]) for game in games),
    }


def interval(first, second, group):
    # Jackknife the pooled ratios. Individual fights can have zero retreats.
    keys = sorted({row[group] for row in first})
    count = len(keys)

    def change(exclude):
        a, b = [metrics([row for row in arm if row[group] != exclude]) for arm in (first, second)]
        return b[0] - a[0], 100 * (a[1] - b[1])

    estimates = change(None)
    omitted = [change(key) for key in keys]
    intervals = []
    for index, estimate in enumerate(estimates):
        error = (count - 1) * stdev(pair[index] for pair in omitted) / math.sqrt(count)
        half = t_quantile(count - 1) * error
        intervals.append((estimate, estimate - half, estimate + half))
    return intervals


if __name__ == "__main__":
    main(Path(sys.argv[1]))
