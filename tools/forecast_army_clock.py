"""Predict the next army action from earlier commands at regular intervals."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch
from polars import col
from torch import nn
from torch.nn import functional as functional

from reason8.openings.dataset import split_of
from reason8.replays.replay import GAME_SPEED
from tools.army_clock import END, WIDTH

HIDDEN = 32
PASSES = 8
CHUNK = 250
BATCH = 32
SEED = 17
KEYS = ["match_id", "player_slot", "start"]


ROSTER = [
    "finished",
    "unfinished",
    "arrivals",
    "departures",
    "completions",
    "since_arrival",
    "since_completion",
]


def features(rows, roster=False):
    # No step index, future action or recipient from the interval being scored.
    inputs = (
        rows.select(
            col("start") / END,
            *[
                col(name)
                for name in ("moved", "fought", "attacked", "formation", "queued", "same", "shared")
            ],
            *[
                col(name).cast(pl.Float32).log1p()
                for name in ("updates", "orders", "size", "spacing", "last_size")
            ],
            *[
                (col("start") - col(name)).log1p().alias(name)
                for name in ("last_frame", "last_move_frame")
            ],
            *[(col(name) / 256).arcsinh() for name in ("dx", "dz")],
            col("last_frame").is_null().alias("no_command"),
            col("last_move_frame").is_null().alias("no_move"),
            *([col(ROSTER).log1p()] if roster else []),
        )
        .cast(pl.Float32)
        .fill_null(0)
    )
    return inputs.to_numpy(order="c")


def load(directory, split, device, roster=False):
    rows = pl.read_parquet(directory / split / "*.parquet").sort(KEYS)
    if any(split_of(match) != split for match in rows["match_id"].unique()):
        raise ValueError(f"Unexpected game in {split}")
    ticks = END // WIDTH
    groups = rows.group_by(KEYS[:2]).len()
    if (
        not len(groups)
        or (groups["len"] != ticks).any()
        or not np.array_equal(
            rows["start"].to_numpy().reshape(-1, ticks),
            np.broadcast_to(np.arange(0, END, WIDTH), (len(groups), ticks)),
        )
    ):
        raise ValueError("Missing or repeated player intervals")
    inputs = torch.tensor(features(rows, roster=roster), device=device).reshape(
        len(groups), ticks, -1
    )
    if not torch.isfinite(inputs).all():
        raise ValueError("Non-finite player history")
    target = torch.tensor(rows["label"].to_numpy(), dtype=torch.long, device=device)
    return (
        rows.select(
            *KEYS,
            "map",
            "action_frame",
            "step_index",
            "label",
            "repeated",
            "last_move_frame",
            *(["finished", "unfinished"] if roster else []),
        ),
        inputs,
        target.reshape(len(groups), ticks),
    )


class Clock(nn.Module):
    def __init__(self, width, memory):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(width, HIDDEN), nn.SiLU())
        self.memory = nn.GRU(HIDDEN, HIDDEN, batch_first=True) if memory else None
        self.decode = nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.SiLU(), nn.Linear(HIDDEN, 4))

    def forward(self, history, state=None):
        values = self.encode(history)
        if self.memory is not None:
            values, state = self.memory(values, state)
        return self.decode(values), state


class RosterClock(nn.Module):
    """Adjust both MOVE scores equally so the conditional group choice stays fixed."""

    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.adjust = nn.Sequential(nn.Linear(len(ROSTER) + 4, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, history, state=None):
        commands, roster = history[..., : -len(ROSTER)], history[..., -len(ROSTER) :]
        logits, state = self.base(commands, state)
        change = self.adjust(torch.cat([roster, logits], dim=-1))
        return torch.cat([logits[..., :2], logits[..., 2:] + change], dim=-1), state


def run(model, data, optimizer=None, rng=None):
    rows, inputs, targets = data
    learning = optimizer is not None
    model.train(learning)
    sequence = np.arange(len(inputs))
    if learning:
        rng.shuffle(sequence)
    total = inputs.new_zeros(())
    scores = []
    for start in range(0, len(sequence), BATCH):
        indices = torch.as_tensor(sequence[start : start + BATCH], device=inputs.device)
        observations = inputs[indices]
        labels = targets[indices]
        # Reset only when changing players. Detach after each chunk so the
        # gradient does not need to span twenty minutes of commands.
        state = None
        parts = []
        for tick in range(0, inputs.shape[1], CHUNK):
            current = slice(tick, tick + CHUNK)
            with torch.set_grad_enabled(learning):
                logits, state = model(observations[:, current], state)
                if state is not None:
                    state = state.detach()
                loss = functional.cross_entropy(logits.flatten(0, 1), labels[:, current].flatten())
                if learning:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                else:
                    parts.append(logits.softmax(-1))
                total += loss.detach() * logits.shape[0] * logits.shape[1]
        if not learning:
            scores.append(torch.cat(parts, dim=1))
    value = total.item() / len(rows)
    if not np.isfinite(value):
        raise ValueError("Non-finite timing loss")
    return value, None if learning else torch.cat(scores).reshape(-1, 4).cpu().numpy()


def top(values, count):
    if not 0 <= count <= len(values):
        raise ValueError("Invalid proposal count")
    return np.argsort(-values, kind="stable")[:count]


def proposal(scores, move_count, switch_count):
    move = scores[:, 2] + scores[:, 3]
    change = scores[:, 3] / np.maximum(move, 1e-12)
    chosen = top(move, move_count)
    switched = chosen[top(change[chosen], switch_count)]
    actions = np.zeros(len(scores), dtype=np.int8)
    actions[chosen] = 2
    actions[switched] = 3
    return actions, (
        float(move[chosen[-1]]) if move_count else 2.0,
        float(change[switched[-1]]) if switch_count else 2.0,
    )


def evaluate(train, train_scores, validation, scores):
    def counts(rows):
        return int((rows["label"] >= 2).sum()), int((rows["label"] == 3).sum())

    _, (threshold, switch) = proposal(train_scores, *counts(train))
    ranked, _ = proposal(scores, *counts(validation))
    move = scores[:, 2] + scores[:, 3]
    cuts = np.where(move >= threshold, np.where(scores[:, 3] >= switch * move, 3, 2), 0)
    return validation.with_columns(
        pl.Series("ranked", ranked),
        pl.Series("calibrated", cuts),
        pl.Series("move_probability", move),
        pl.Series("switch_probability", scores[:, 3]),
        pl.Series("other_probability", scores[:, 1]),
    ), dict(move=threshold, switch=switch)


def print_counts(result, mode):
    move = col("label") >= 2
    switch = col("label") == 3
    proposal = col(mode) >= 2
    changed = col(mode) == 3
    print(mode, "map / human MOVEs / proposed / correct / switches found / false switches")
    for (name,), group in result.group_by("map", maintain_order=True):
        print(
            name,
            *group.select(
                move.sum().alias("moves"),
                proposal.sum().alias("calls"),
                (move & proposal).sum().alias("hits"),
                (switch & changed).sum().alias("switches"),
                (~switch & changed).sum().alias("false"),
            ).row(0),
        )


def timing_report(result, available):
    """Measure MOVE probability even when no prediction clears the call threshold."""
    reports = {}
    first = col("last_move_frame").is_null()
    paused = col("start") - col("last_move_frame") >= 10 * GAME_SPEED
    probability = col("move_probability").cast(pl.Float64).clip(1e-12, 1 - 1e-12)
    moved = col("label") >= 2
    error = -pl.when(moved).then(probability).otherwise(1 - probability).log()
    for name, condition in (
        ("all", pl.lit(True)),
        ("first", first),
        ("restart", paused),
        ("first_available", first & available),
        ("first_empty", first & ~available),
        ("restart_available", paused & available),
    ):
        subset = result.filter(condition)
        reports[name] = subset.select(
            pl.len().alias("intervals"),
            moved.sum().alias("moves"),
            error.mean().alias("move_loss"),
            probability.sum().alias("expected_moves"),
            ((col("calibrated") >= 2) & moved).sum().alias("hits"),
        ).row(0, named=True)
    return reports


def fit(train, validation, memory, out, baseline=None):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    width = train[1].shape[-1]
    if baseline:
        base = Clock(width - len(ROSTER), memory=memory)
        base.load_state_dict(torch.load(baseline, map_location="cpu", weights_only=True))
        model = RosterClock(base)
    else:
        model = Clock(width, memory=memory)
    model = model.to(train[1].device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    name = "memory" if memory else "latest"
    report = dict(
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), passes=[]
    )
    print(name, report["parameters"], "parameters")
    for epoch in range(PASSES):
        start = perf_counter()
        learning, _ = run(model, train, optimizer, rng)
        held, scores = run(model, validation)
        entry = dict(
            epoch=epoch + 1, training=learning, validation=held, seconds=perf_counter() - start
        )
        print(name, entry, flush=True)
        report["passes"].append(entry)
    loss, training_scores = run(model, train)
    report["final_train"] = loss
    result, report["cutoffs"] = evaluate(train[0], training_scores, validation[0], scores)
    print(name, "frozen training", loss, report["cutoffs"])
    if baseline:
        available = (result["finished"] + result["unfinished"]) > 0
        _, original = run(
            model.base, (validation[0], validation[1][..., : -len(ROSTER)], validation[2])
        )
        _, original_train = run(model.base, (train[0], train[1][..., : -len(ROSTER)], train[2]))
        reference, _ = evaluate(train[0], original_train, validation[0], original)
        report["before"] = timing_report(reference, available)
        report["after"] = timing_report(result, available)
    for mode in ("ranked", "calibrated"):
        print_counts(result, mode)
    result.write_parquet(out / f"{name}.parquet")
    (out / f"{name}.json").write_text(json.dumps(report, indent=2))
    torch.save(model.state_dict(), out / f"{name}.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--adjust",
        type=Path,
        help="Freeze the supplied command-only memory.pt and learn from army counts",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, validation = (
        load(args.windows, split, device, roster=args.adjust is not None)
        for split in ("train", "validation")
    )
    if set(train[0]["match_id"]) & set(validation[0]["match_id"]):
        raise ValueError("Shared training and validation games")
    print(device, len(train[0]), len(validation[0]))
    if not args.adjust:
        fit(train, validation, memory=False, out=args.out)
    fit(train, validation, memory=True, out=args.out, baseline=args.adjust)
    if device == "cuda":
        print("peak GPU bytes", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    main()
