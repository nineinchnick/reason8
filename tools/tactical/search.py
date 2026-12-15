"""Search on train only, then freeze one setting for both held-out arms."""

import json
import random
from pathlib import Path
from statistics import mean, pstdev

from tools.tactical.screen import batch

BOUNDS = [(100, 600), (30, 95), (50, 110), (0, 100)]


def main():
    generator = random.Random(3781)
    centre = [(low + high) / 2 for low, high in BOUNDS]
    spread = [(high - low) / 3 for low, high in BOUNDS]
    results = []
    for generation in range(2):
        population = []
        for _ in range(4):
            candidate = tuple(
                max(low, min(high, round(generator.gauss(location, scale))))
                for (low, high), location, scale in zip(BOUNDS, centre, spread, strict=True)
            )
            rows = batch(Path("candidate"), "train", [1, 2], options("full", candidate))
            trade, death = metrics(rows)
            score = trade / 0.25 - death / 0.15
            if any(row["governor"] or row["max_ms"] > 50 or row["officer_ms"] >= 2 for row in rows):
                score = float("-inf")
            print(
                json.dumps(
                    dict(
                        generation=generation,
                        candidate=candidate,
                        trade=trade,
                        death=death,
                        score=score if score != float("-inf") else None,
                    )
                ),
                flush=True,
            )
            population.append((score, candidate))
        results.extend(population)
        elite = [
            candidate
            for score, candidate in sorted(population, reverse=True)[:2]
            if score != float("-inf")
        ]
        if len(elite) < 2:
            raise RuntimeError("Fewer than two valid candidates")
        centre = list(map(mean, zip(*elite, strict=True)))
        spread = [
            max(previous / 2, pstdev(values))
            for previous, values in zip(spread, zip(*elite, strict=True), strict=True)
        ]
    _, best = max(results)
    Path("winner.json").write_text(json.dumps(best) + "\n")
    for mode in ("local", "full"):
        batch(Path("candidate"), "held", range(11, 17), options(mode, best))


def options(mode, candidate):
    return {"tactical_officer": ".".join([mode, *map(str, candidate)])}


def metrics(rows):
    return (
        sum(row["destroyed"] for row in rows) / sum(row["lost"] for row in rows),
        sum(row["died"] for row in rows) / sum(row["started"] for row in rows),
    )


if __name__ == "__main__":
    main()
