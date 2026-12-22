"""Run the officer replay screen. Validation uses only general-style areas."""

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from time import monotonic

import duckdb
import numpy as np
import torch

from reason8.army.officer import CELL, Officer, losses
from reason8.army.officer_data import SQL
from reason8.army.officer_samples import read_replay


def run(bundle: Path, mode: str, device="cpu", seed=0, *, width=64, epochs=3, save_each=False):
    start = monotonic()
    torch.manual_seed(seed)
    randomizer = random.Random(seed)
    games = json.loads((bundle / "games.json").read_text())
    files = {
        split: [
            bundle / split / f"{match}.parquet"
            for match, game in games.items()
            if game["split"] == split
        ]
        for split in ("train", "validation")
    }
    if mode == "check":
        return check(files, games)
    maps = {game["map"] for game in games.values()}
    terrain = {name: dict(np.load(bundle / f"{name}.npz")) for name in maps}
    model = Officer(width).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(
        json.dumps(
            dict(
                parameters=params,
                seed=seed,
                width=width,
                epochs=epochs,
            )
        ),
        flush=True,
    )
    checkpoint = bundle / "officer.pt"
    if mode == "evaluate":
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    previous = {}
    for epoch in range(1, epochs + 1 if mode == "train" else 2):
        metrics = {}
        progress = defaultdict(Counter)
        for split, paths in files.items():
            training = split == "train"
            if training and mode == "evaluate":
                continue
            model.train(training)
            if training:
                randomizer.shuffle(paths)
            else:
                # Replay the same control permutation across checkpoints.
                torch.manual_seed(seed)
            totals = Counter()
            examples = 0
            for path in paths:
                name = games[path.stem]["map"]
                replay = read_replay(path, terrain[name], training=training)
                for state, target in replay.batches(device):
                    with torch.set_grad_enabled(training):
                        pred = model(state, timing=target.timing)
                        parts = losses(pred, state, target)
                        loss = sum(parts.values())
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Nonfinite loss in {path}")
                        if training:
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            norm = torch.nn.utils.clip_grad_norm_(
                                model.parameters(), 1, error_if_nonfinite=True
                            )
                            if mode == "dry":
                                if any(p.grad is None for p in model.parameters()):
                                    raise ValueError("Missing officer gradient")
                                print(
                                    json.dumps(
                                        dict(
                                            decisions=len(state.goal),
                                            loss=loss.item(),
                                            gradient_norm=norm.item(),
                                        )
                                    )
                                )
                                return True
                            optimizer.step()
                        else:
                            progress[name].update(compare_goals(model, state, target))
                    size = len(state.goal)
                    examples += size
                    totals.update(
                        {
                            k: v * size
                            for k, v in zip(
                                parts,
                                torch.stack(list(parts.values())).detach().tolist(),
                                strict=True,
                            )
                        }
                    )
                    if device.startswith("cuda") and monotonic() - start >= 3540:
                        raise TimeoutError(
                            "Officer fit reached the one-hour budget including shutdown margin"
                        )
            metrics[split] = dict(
                examples=examples,
                examples_per_parameter=examples / params,
                loss=sum(totals.values()) / examples,
                components={k: v / examples for k, v in totals.items()},
            )
            current = metrics[split]["loss"]
            if split in previous:
                metrics[split]["improvement"] = previous[split] - current
            previous[split] = current
        if mode == "train":
            metrics["validation_gap"] = metrics["validation"]["loss"] - metrics["train"]["loss"]
        result = gate(progress, maps)
        print(
            json.dumps(
                dict(
                    epoch=epoch,
                    elapsed=monotonic() - start,
                    **metrics,
                    progress={
                        name: dict(
                            counts,
                            true_mae=counts["true_error"] / max(1, counts["observed"]),
                            shuffled_mae=counts["shuffled_error"] / max(1, counts["observed"]),
                        )
                        for name, counts in progress.items()
                    },
                    passed=result,
                )
            ),
            flush=True,
        )
        if mode == "train":
            torch.save(model.state_dict(), checkpoint)
            if save_each:
                torch.save(model.state_dict(), bundle / f"officer-{width}-{epoch}.pt")
    return result


def compare_goals(model, state, target):
    # Keep the reference goal fixed when scoring both predictions. Use
    # cell-only goals even for assignments with a known replay point.
    order = torch.randperm(len(state.goal), device=state.goal.device)
    # Score destinations conditional on issuing a movement order. Neither
    # arm sees the human timing. Couple the draws to isolate the goal.
    draw = torch.rand(len(state.goal), device=state.goal.device)
    pred = model(state, draw=draw, movement_only=True)
    shuffled = model(replace(state, goal=state.goal[order]), draw=draw, movement_only=True)
    goal = state.goal.floor() + 0.5
    relative = (goal - state.center)[state.group]
    observed = target.point[state.group] + target.correction
    valid = torch.isfinite(observed).all(1) & target.selected
    # Change in distance to the assigned area has the same starting
    # distance for both predictions, so it cancels in the error.
    remaining = torch.linalg.vector_norm(relative - observed, dim=1)

    def error(output):
        predicted = output.offset[state.group] + output.correction
        distance = torch.linalg.vector_norm(relative - predicted, dim=1)
        return (distance - remaining).abs()[valid].sum().item() * CELL

    return dict(
        observed=valid.sum().item(),
        total=len(valid),
        true_error=error(pred),
        shuffled_error=error(shuffled),
    )


def gate(progress, maps):
    return bool(maps) and all(
        name in progress
        and progress[name]["observed"] > 0
        and progress[name]["true_error"] < progress[name]["shuffled_error"]
        for name in maps
    )


def check(files, games):
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        seen = set()
        for split, paths in files.items():
            totals = Counter()
            for path in paths:
                if path.stem in seen:
                    raise ValueError(f"Repeated match {path}")
                seen.add(path.stem)
                db.execute("set variable sample=?", [str(path)])
                db.execute(
                    "set variable ownership=?", [str(path.parent.parent / "ownership" / path.name)]
                )
                result = db.sql((SQL / "check.sql").read_text())
                counts = dict(zip(result.columns, result.fetchall()[0], strict=True))
                if counts["invalid"] or counts["duplicates"] or not counts["decisions"]:
                    raise ValueError(f"Invalid samples in {path}: {counts}")
                replay = games[path.stem]["replay"]
                db.execute("set variable replay=?", [replay])
                db.execute(
                    "set variable packets=?", [str(path.parent.parent / f"{replay[:10]}.packets")]
                )
                mismatches = db.sql((SQL / "alignment.sql").read_text()).fetchall()[0][0]
                if mismatches:
                    raise ValueError(f"{mismatches} misaligned packet recipients in {path}")
                totals.update(counts)
            print(json.dumps(dict(split=split, games=len(paths), **totals)), flush=True)
    return len(files["train"]) == 600 and len(files["validation"]) == 406


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("mode", choices=("check", "dry", "train", "evaluate"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--save-each", action="store_true")
    args = parser.parse_args()
    if args.width < 1 or args.epochs < 1:
        parser.error("Width and epochs must be positive")
    if args.mode == "dry" and args.device != "cpu":
        parser.error("The dry run is CPU only")
    if not run(**vars(args)):
        raise SystemExit("Officer screen failed")
