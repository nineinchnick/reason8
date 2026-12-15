"""Choose withdrawal on train, tune engagement, then freeze all four arms."""

import json
import random
from pathlib import Path
from statistics import mean, pstdev

from tools.tactical.screen import ROOT, batch

BOUNDS = [(65, 100), (-100, 100), (-100, 100), (-100, 100)]
TRAIN = (1, 2)
HELD = range(11, 17)


def main():
    baseline = options(80, 0)
    choices = [(80, 0), (65, 0), (50, 0), (80, 240), (80, 420)]
    results = []
    for cut, distance in choices:
        setting = options(cut, distance)
        results.append((evaluate(setting, "withdrawal"), cut, distance))
    timing = max(row for row in results if row[1] < 80)
    destination = max(row for row in results if row[2])
    if min(timing[0], destination[0]) == float("-inf"):
        raise RuntimeError("No valid withdrawal setting")
    _, cut, distance = max(results)
    winner = tune(cut, distance)
    arms = {
        "baseline": baseline,
        "timing": options(*timing[1:]),
        "destination": options(*destination[1:]),
        "full": winner,
    }
    Path("winner.json").write_text(json.dumps(arms, indent=2) + "\n")
    for name, setting in arms.items():
        games(Path(f"{name}-held.jsonl"), "held", HELD, setting)


def tune(cut, distance):
    generator = random.Random(3781)
    centre = [(low + high) / 2 for low, high in BOUNDS]
    spread = [(high - low) / 3 for low, high in BOUNDS]
    results = []
    for generation in range(2):
        population = []
        print(json.dumps(dict(generation=generation, centre=centre, spread=spread)), flush=True)
        for _ in range(3):
            candidate = tuple(
                max(low, min(high, round(generator.gauss(location, scale))))
                for (low, high), location, scale in zip(BOUNDS, centre, spread, strict=True)
            )
            score = evaluate(options(cut, distance, candidate), generation)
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
    return options(cut, distance, max(results)[1])


def evaluate(setting, generation):
    name = f"{setting['general_retreat_cut']}-{setting['tactical_officer']}"
    rows = games(Path(f"train-{name}.jsonl"), "train", TRAIN, setting)
    trade, death = metrics(rows)
    survival = ratio(rows, "survived", "followed")
    valid = not any(row["governor"] or row["max_ms"] > 50 or row["officer_ms"] >= 2 for row in rows)
    score = trade / 0.25 + (survival - death) / 0.15 if valid else None
    print(
        json.dumps(
            dict(
                generation=generation,
                setting=setting,
                trade=trade,
                death=death,
                survival=survival,
                score=score,
            )
        ),
        flush=True,
    )
    return score if valid else float("-inf")


def games(path, split, seeds, setting):
    expected = {(fight.stem, seed) for fight in (ROOT / split).glob("*.toml") for seed in seeds}
    if not path.exists():
        rows = batch(Path("candidate"), split, seeds, setting)
        temporary = path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(row) + "\n" for row in rows))
        temporary.replace(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(expected) or {(r["fight"], r["seed"]) for r in rows} != expected:
        raise ValueError(f"Incomplete or duplicated games in {path}")
    if any((options(80, 0) | r["options"]) != setting for r in rows):
        raise ValueError(f"Different settings in {path}")
    return rows


def options(cut, distance, candidate=None):
    if candidate is not None:
        mode = ".".join(map(str, ("full", distance, *candidate)))
    else:
        mode = f"local.{distance}.90.0.0.0" if distance else "off"
    return {"general_retreat_cut": f"{cut / 100:.2f}", "tactical_officer": mode}


def metrics(rows):
    return ratio(rows, "destroyed", "lost"), ratio(rows, "died", "started")


def ratio(rows, numerator, denominator):
    total = sum(row[denominator] for row in rows)
    return sum(row[numerator] for row in rows) / total if total else None


if __name__ == "__main__":
    main()
