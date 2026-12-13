"""Fit the same offline MOVE prediction model with starts masked and supplied."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

from tools.army_map_data import SCALE, dataset
from tools.army_map_model import ArmyMap, destinations, geometric_median, losses

BATCH = 256
EPOCHS = 4
SEED = 355
FIELDS = ["baseline", "miss", "best_three", "center", "formation", "x", "z"]


def measure(outputs, batch, valid):
    centers, formation = destinations(outputs, batch["group"])
    target = batch["target"]
    guesses = centers[:, :, None] + formation[:, None]
    error = torch.linalg.vector_norm(guesses - target[:, None], dim=-1)
    center_error = torch.linalg.vector_norm(centers[:, 0] - batch["destination"], dim=-1)
    return torch.stack(
        [
            torch.linalg.vector_norm(batch["history"] - target, dim=-1),
            error[:, 0],
            ((error * valid[:, None]).sum(2).amin(1) / valid.sum(1))[:, None].expand_as(valid),
            center_error[:, None].expand_as(error[:, 0]),
            torch.linalg.vector_norm(formation + batch["destination"][:, None] - target, dim=-1),
            *guesses[:, 0].unbind(-1),
        ],
        dim=-1,
    )


def run(model, data, optimizer=None, rng=None, save=None):
    training = optimizer is not None
    model.train(training)
    device = data.arrays["grid"].device
    totals = torch.zeros(5, device=device)
    if save:
        rows = torch.zeros((len(data.keys), len(FIELDS) + 1), device=device)
    for batch, valid, indices in data.batches(BATCH, rng):
        with torch.set_grad_enabled(training):
            outputs = model(
                batch["grid"], batch["group"], batch["features"], batch["offset"], valid
            )
            parts = losses(outputs, batch, valid)
            if training:
                optimizer.zero_grad(set_to_none=True)
                parts.sum().backward()
                optimizer.step()
        with torch.no_grad():
            scores = measure(outputs, batch, valid)
            totals[:3] += parts * len(valid)
            totals[3:] += (scores[..., :2] * valid[..., None]).sum((0, 1))
            if save:
                point = geometric_median(outputs, batch["group"], model.cells)
                median_error = torch.linalg.vector_norm(
                    point[:, None] + outputs[2] * SCALE - batch["target"], dim=-1
                )
                rows[indices[valid]] = torch.cat([scores, median_error[..., None]], -1)[valid]
    totals[:3] /= len(data.counts)
    totals[3:] /= len(data.keys)
    if not torch.isfinite(totals).all():
        raise ValueError("Non-finite training or validation result")
    if save:
        data.keys.hstack(
            pl.DataFrame(rows.cpu().numpy(), schema=FIELDS + ["median"], orient="row")
        ).write_parquet(save)
    return dict(
        zip(["cell", "refinement", "formation", "baseline", "miss"], totals.tolist(), strict=True)
    )


def fit(train, validation, name, output, device, epochs):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = ArmyMap(starts=name != "masked", last_group=name == "previous").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    print(name, sum(p.numel() for p in model.parameters()), "parameters")
    history = []
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        learning = run(model, train, optimizer, rng)
        save = output / f"{name}.parquet" if epoch == epochs else None
        held = run(model, validation, save=save)
        entry = dict(
            epoch=epoch, learning=learning, validation=held, seconds=perf_counter() - start
        )
        history.append(entry)
        print(name, json.dumps(entry), flush=True)
    # Use the same frozen weights on both splits for the final gap.
    final = run(model, train)
    print(name, "frozen train", final)
    (output / f"{name}.json").write_text(json.dumps(dict(history=history, train=final), indent=2))
    torch.save(model.state_dict(), output / f"{name}.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", action="store_true", help="First match per split only")
    parser.add_argument(
        "--previous",
        action="store_true",
        help="Compare mapping the previous group point with equal training time and starts enabled",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = True
    splits = []
    for name in ("train", "validation"):
        split = dataset(args.orders, args.inputs, name, device, args.pilot)
        print(device, name, len(split.counts), "groups", len(split.keys), "recipients")
        splits.append(split)
    variants = ("starts", "previous") if args.previous else ("masked", "starts")
    for name in variants:
        fit(*splits, name, args.output, device, EPOCHS * (2 if args.previous else 1))
    if device == "cuda":
        print("Peak allocated bytes", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
