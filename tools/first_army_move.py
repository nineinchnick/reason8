"""Estimate when the player starts moving army units using only the replay roster."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from reason8.replays.replay import GAME_SPEED
from tools.army_clock import END, WIDTH
from tools.forecast_army_clock import ROSTER, Clock, RosterClock, load

TICKS = END // WIDTH


def outcomes(labels):
    """Stop observing each player after their first MOVE. Keep every wait before it."""
    moved = labels >= 2
    started = moved.cumsum(1) > 0
    exposed = torch.ones_like(started)
    exposed[:, 1:] = ~started[:, :-1]
    return moved & exposed, exposed, started


def design(inputs):
    # Reuse the log-scaled roster counts and elapsed frames. Squared elapsed
    # times allow a peak in the fitted rate without choosing when it occurs.
    roster = inputs[..., -len(ROSTER) :]
    elapsed = roster[..., -2:]
    time = torch.log1p(inputs[..., :1] * END)
    available = roster[..., :2].sum(-1) > 0
    values = torch.cat([time, roster, elapsed.square(), (elapsed > 0).float()], dim=-1)
    return values, available


def fit(values, labels, available):
    first, exposed, _ = outcomes(labels)
    mask = available & exposed
    examples = values[mask].double()
    answers = first[mask].double()
    if not answers.any() or answers.all():
        raise ValueError("Need both first moves and waits with recipients")
    mean = examples.mean(0)
    scale = examples.std(0).clamp(min=1e-6)
    features = (examples - mean) / scale
    features = torch.cat([torch.ones_like(answers[:, None]), features], dim=1)
    weights = torch.zeros(features.size(1), dtype=torch.double, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=100, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        # Weak unit penalty on standardized coefficients to stabilize sparse
        # opening events. Leave the overall rate free.
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(
                features @ weights, answers, reduction="sum"
            )
            + 0.5 * weights[1:].square().sum()
        )
        loss.backward()
        return loss

    optimizer.step(objective)
    return mean, scale, weights.detach()


def predict(model, values, available):
    mean, scale, weights = model
    logits = ((values.double() - mean) / scale) @ weights[1:] + weights[0]
    return logits.sigmoid() * available


def elapsed_only(labels, available, validation):
    """Empirical first-order rate by number of intervals with any eligible unit."""
    first, exposed, _ = outcomes(labels)
    observed = available & exposed
    age = available.long().cumsum(1)
    events = torch.bincount(age[observed & first], minlength=labels.size(1) + 1)
    counts = torch.bincount(age[observed], minlength=labels.size(1) + 1)
    rate = events.double() / counts.clamp(min=1)
    return rate[validation.long().cumsum(1)] * validation


def reference(checkpoint, inputs, available):
    # No commands are disclosed even after the human's first MOVE.
    memory = Clock(inputs.size(-1) - len(ROSTER), memory=True)
    model = RosterClock(memory)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    odds = []
    with torch.no_grad():
        for batch in inputs.split(32):
            empty = batch.clone()
            empty[..., 1 : -len(ROSTER)] = 0
            # The last two command-history inputs indicate no prior action.
            empty[..., -len(ROSTER) - 2 : -len(ROSTER)] = 1
            scores = model(empty)[0].softmax(-1)
            odds.append(scores[..., 2:].sum(-1))
    return torch.cat(odds).double() * available


def distribution(rate):
    waiting = torch.cumprod(1 - rate, dim=1)
    by_time = 1 - waiting
    mass = torch.diff(by_time, dim=1, prepend=torch.zeros_like(by_time[:, :1]))
    return by_time, mass


def scores(rate, labels, available):
    first, exposed, started = outcomes(labels)
    by_time, mass = distribution(rate)
    yes = first.any(1)
    ticks = torch.arange(labels.size(1))
    distance = (ticks - first.int().argmax(1)[:, None]).abs() * WIDTH
    close = {
        f"within_{seconds}": (mass * (distance <= seconds * GAME_SPEED)).sum(1)[yes].mean().item()
        if yes.any()
        else None
        for seconds in (5, 10, 30, 60)
    }
    mask = available & exposed
    loss = torch.nn.functional.binary_cross_entropy(rate[mask], first[mask].double())
    minutes = [1, 2, 3, 5, 10, 20]
    checkpoints = [minute * GAME_SPEED * 60 // WIDTH - 1 for minute in minutes]
    return dict(
        players=len(labels),
        observed=int(yes.sum()),
        unavailable=int((first & ~available).sum()),
        eligible_intervals=int(mask.sum()),
        interval_loss=loss.item() if mask.any() else None,
        timeline_error=(by_time - started.double()).square().mean().item(),
        minutes=minutes,
        actual=started[:, checkpoints].sum(0).tolist(),
        expected=by_time[:, checkpoints].sum(0).tolist(),
        missing_players_predicted_to_start=by_time[~yes, -1].sum().item(),
        **close,
    )


def compare(directory, checkpoint):
    training, validation = (
        load(directory, split, "cpu", roster=True) for split in ("train", "validation")
    )
    _, train_inputs, train_labels = training
    rows, inputs, labels = validation
    train, available = design(train_inputs)
    model = fit(train, train_labels, available)
    training_rate = predict(model, train, available)
    result = dict(
        mean=model[0].tolist(),
        scale=model[1].tolist(),
        weights=model[2].tolist(),
        train=scores(training_rate, train_labels, available),
    )
    current, eligible = design(inputs)
    maps = rows["map"].to_numpy()[::TICKS]
    rates = {
        "history": reference(checkpoint, inputs, eligible),
        "elapsed": elapsed_only(train_labels, available, eligible),
        "first": predict(model, current, eligible),
    }
    for name, rate in rates.items():
        result[name] = scores(rate, labels, eligible)
        for group in np.unique(maps):
            idx = np.flatnonzero(maps == group)
            result[name][str(group)] = scores(rate[idx], labels[idx], eligible[idx])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("adjusted", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = compare(args.windows, args.adjusted)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    for name in ("train", "history", "elapsed", "first"):
        row = result[name]
        print(name, row["interval_loss"], row["timeline_error"], row["within_10"])


if __name__ == "__main__":
    main()
