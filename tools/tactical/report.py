"""Report paired changes, separating seed noise from sensitivity to fight mix."""

import json
import math
import sys
from pathlib import Path
from statistics import stdev

from reason8.evaluation.fights import t_quantile
from tools.tactical.screen import ROOT
from tools.tactical.search import HELD, metrics, ratio

COUNTS = (
    "destroyed",
    "lost",
    "died",
    "started",
    "active",
    "followed",
    "survived",
    "late",
    "exposed",
    "standing",
    "ticks",
    "local",
    "move",
    "advance",
    "focus",
)
MEASURES = (
    "trade",
    "death_reduction_pp",
    "survival_gain_pp",
    "cohort_gain_pp",
    "destroyed_per_game",
    "lost_per_game",
)


def main(folder):
    settings = json.loads((folder / "winner.json").read_text())
    arms = {}
    expected = {(path.stem, seed) for path in (ROOT / "held").glob("*.toml") for seed in HELD}
    for arm in ("baseline", "timing", "destination", "full"):
        games = read(folder / f"{arm}-held.jsonl")
        if len(games) != len(expected) or {(r["fight"], r["seed"]) for r in games} != expected:
            raise ValueError(f"{arm} needs exactly six passes of the six held-out fights")
        if any(row["options"] != settings[arm] for row in games):
            raise ValueError(f"Unexpected {arm} settings")
        arms[arm] = games
    report = {}
    for split, mid in (("all", None), ("mid", True), ("early_pressure", False)):
        groups = {
            arm: [row for row in games if mid is None or row["fight"].endswith("-mid") == mid]
            for arm, games in arms.items()
        }
        report[split] = {
            arm: {
                **summary(rows),
                **{
                    group: dict(
                        zip(MEASURES, interval(groups["baseline"], rows, group), strict=True)
                    )
                    for group in ("seed", "fight")
                },
            }
            for arm, rows in groups.items()
        }
    print(json.dumps(report, indent=2, allow_nan=False))


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summary(games):
    return {
        **{key: sum(game[key] for game in games) for key in COUNTS},
        "trade": metrics(games)[0],
        "death": metrics(games)[1],
        "survival": ratio(games, "survived", "followed"),
        "cohort": ratio(games, "standing", "exposed"),
        "max_ms": max(game["max_ms"] for game in games),
        "officer_ms": max(game["officer_ms"] for game in games),
        "live_peak": max(game["live_peak"] for game in games),
        "governor_failures": sum(bool(game["governor"]) for game in games),
    }


def interval(first, second, group):
    # Jackknife the pooled ratios. Individual fights can have zero retreats.
    keys = sorted({row[group] for row in first})
    count = len(keys)

    def measures(arm, exclude):
        rows = [row for row in arm if row[group] != exclude]
        return (
            *metrics(rows),
            ratio(rows, "survived", "followed"),
            ratio(rows, "standing", "exposed"),
            sum(r["destroyed"] for r in rows) / len(rows),
            sum(r["lost"] for r in rows) / len(rows),
        )

    def change(exclude):
        return [
            scale * (after - before) if before is not None and after is not None else None
            for before, after, scale in zip(
                measures(first, exclude),
                measures(second, exclude),
                (1, -100, 100, 100, 1, 1),
                strict=True,
            )
        ]

    estimates = change(None)
    omitted = [change(key) for key in keys]
    intervals = []
    for index, estimate in enumerate(estimates):
        values = [row[index] for row in omitted]
        if estimate is None or None in values:
            intervals.append((estimate, None, None))
            continue
        error = (count - 1) * stdev(values) / math.sqrt(count)
        half = t_quantile(count - 1) * error
        intervals.append((estimate, estimate - half, estimate + half))
    return intervals


if __name__ == "__main__":
    main(Path(sys.argv[1]))
