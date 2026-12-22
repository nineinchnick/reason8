"""Measure sampled STEP and RESUME destinations on the fixed replay screen."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from reason8.army.officer import CELL, COMMANDS, FEATURES, Officer, Timing
from reason8.army.officer_samples import read_replay


@torch.no_grad()
def evaluate(bundle: Path, checkpoint: Path):
    games = json.loads((bundle / "games.json").read_text())
    matches = [key for key, game in games.items() if game["split"] == "validation"][::16]
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Officer(width=weights["encode.0.weight"].shape[0]).eval()
    model.load_state_dict(weights)
    rng = np.random.default_rng(164)
    results = defaultdict(list)
    for match in matches:
        path = bundle / "validation" / f"{match}.parquet"
        with np.load(bundle / f"{games[match]['map']}.npz") as terrain:
            replay = read_replay(path, terrain)
        keys = pq.read_table(path, columns=["frame", "task"], use_threads=False)
        frame, task = (column.to_numpy()[replay.starts[:-1]] for column in keys.columns)
        indices = opportunities(frame, task, replay.labels["timing"])
        draws = np.full(len(frame), np.nan, dtype=np.float32)
        draws[indices] = rng.random(len(indices))
        start = 0
        for state, target in replay.batches("cpu"):
            end = start + len(state.goal)
            for name, rows in measure(model, state, target, torch.from_numpy(draws[start:end])):
                results[name].append(rows)
            start = end
    scores = {name: summarize(torch.cat(rows)) for name, rows in results.items()}
    return dict(games=len(matches), scores=scores)


def opportunities(frame, task, timing):
    # Reproduce the baseline's tie break for multiple gestures. The replay
    # class picks a reference row only, never the sampled timing or recipient.
    first = np.flatnonzero(np.r_[True, (np.diff(frame) != 0) | (np.diff(task) != 0)])
    priority = np.full(len(frame), 5, dtype=np.int64)
    for rank, kind in enumerate(
        (Timing.STEP, Timing.REDIRECT, Timing.YIELD, Timing.RESUME, Timing.KEEP)
    ):
        priority[timing == kind] = rank
    ordered = priority * len(frame) + np.arange(len(frame))
    return np.minimum.reduceat(ordered, first) % len(frame)


def measure(model, state, target, draws):
    group = state.group
    valid = draws.isfinite()[group]
    sampled = model(state, draw=draws.nan_to_num())
    observed = model(state, timing=target.timing)
    move = sampled.command.argmax(1) <= COMMANDS.index("FIGHT")
    selected = valid & move[group] & (sampled.selection > 0)
    human = valid & target.selected & (target.timing[group] == Timing.STEP)
    human_point = target.point[group] + target.correction
    human &= human_point.isfinite().all(1)
    point = sampled.offset[group] + sampled.correction
    cases = (
        ("human_step", human, human_point),
        ("same_recipients", human, observed.offset[group] + observed.correction),
        ("sampled_step", selected & (sampled.chosen[group] == Timing.STEP), point),
        ("sampled_resume", selected & (sampled.chosen[group] == Timing.RESUME), point),
    )
    position = state.units[:, :2]
    goal = (state.goal - state.center)[group]
    distance = torch.linalg.vector_norm(goal - position, dim=1)
    for name, recipients, destination in cases:
        displacement = destination - position
        away = torch.linalg.vector_norm(goal - destination, dim=1) > distance
        reverse = (displacement * state.units[:, 2:4]).sum(1) < 0
        lengths = torch.linalg.vector_norm(displacement, dim=1) * CELL
        metrics = torch.stack((lengths, away, reverse), dim=1)
        yield f"{name}_hurt", metrics[recipients & (state.units[:, FEATURES.index("hp")] < 1)]
        yield f"{name}_fire", metrics[recipients & (state.units[:, FEATURES.index("loss")] > 0)]


def summarize(rows):
    if not len(rows):
        return dict(count=0)
    return dict(
        count=len(rows),
        away=rows[:, 1].mean().item(),
        reverse=rows[:, 2].mean().item(),
        distance_elmos=torch.quantile(rows[:, 0], torch.tensor([0.1, 0.5, 0.9])).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    result = evaluate(args.bundle, args.checkpoint)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["scores"]["sampled_step_fire"].get("away", 0) < 0.55:
        raise SystemExit("Fewer than 55% of sampled STEP recipients under fire moved away")
