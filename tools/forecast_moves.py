"""Measure whether a player's next command moves a different construction group.

Run with `uv run python -m tools.forecast_moves` from the repository root.
This offline ranking check supplies the prior human commands, never the move time,
selection or destination. It leaves the shipped policy and replay caches alone.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict, deque
from collections.abc import Iterable, Iterator

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from reason8.context import construction, policy

# Keep ten seconds to observe the next command and ten more to see a placement.
SECOND = 30
END = 600 * SECOND
GAP = 10 * SECOND
HISTORY = 5
SEED = 314


def examples(
    frames: Iterable[construction.CommandFrame],
) -> Iterator[tuple[list[int], bool, bool]]:
    """One feature vector per decision, followed by two scoring labels."""
    streams = defaultdict(list)
    for moment in construction.decision_frames(frames):
        streams[moment.team].append(moment)
    for stream in streams.values():
        previous_group = ()
        history = deque(maxlen=HISTORY)
        last_build = last_move = -END
        for index, moment in enumerate(stream):
            now = moment.frame
            if now >= END - 2 * GAP:
                break
            for order in moment.orders:
                if order.action == "place":
                    last_build = now
                if order.action == "move":
                    last_move = now
                if order.constructors:
                    previous_group = order.constructors
            recent = moment.orders[-1]
            history.appendleft(
                (
                    now,
                    recent.command_id,
                    len(recent.selection),
                    len(recent.constructors),
                    int(recent.shift),
                )
            )
            # The first three entries also define the simple rate comparison.
            category = {"move": 1, "place": 2}.get(recent.action, 0)
            inputs = [
                now // (60 * SECOND),
                category,
                int(bool(recent.constructors)),
                len(moment.available),
                now - last_build,
                now - last_move,
                len(previous_group),
            ]
            for frame, code, size, builders, shift in history:
                inputs.extend([now - frame, code, size, builders, shift])
            inputs.extend([-1] * ((HISTORY - len(history)) * 5))
            switched, followed = outcomes(stream, index, previous_group)
            yield inputs, switched, followed


def outcomes(
    stream: list[construction.CommandFrame],
    index: int,
    previous_group: tuple[construction.Constructor, ...],
) -> tuple[bool, bool]:
    """Future orders are used for scoring only. No intervening player actions."""
    if not previous_group or index + 1 >= len(stream):
        return False, False
    following = stream[index + 1]
    if following.frame - stream[index].frame > GAP:
        return False, False
    move = next((order for order in following.orders if order.action == "move"), None)
    if move is None or move.constructors == previous_group:
        return False, False
    if index + 2 >= len(stream):
        return True, False
    later = stream[index + 2]
    return True, later.frame - following.frame <= GAP and any(
        order.action == "place" and order.constructors == move.constructors
        for order in later.orders
    )


def dataset(games: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    groups = []
    for game in games:
        frames = construction.replay_frames(game["replay"], end_frame=END)
        rows = [[*inputs, switched, followed] for inputs, switched, followed in examples(frames)]
        if rows:
            groups.append((game["map"], np.asarray(rows, dtype=np.int32)))
    if not groups:
        raise ValueError("No direct commands in this replay split")
    data = np.concatenate([rows for _, rows in groups])
    boards = np.concatenate([np.full(len(rows), board, dtype=object) for board, rows in groups])
    return data[:, :-2], data[:, -2], data[:, -1], boards


def rate_index(data: np.ndarray) -> np.ndarray:
    return (data[:, 0] * 3 + data[:, 1]) * 2 + data[:, 2]


def report(
    name: str, truth: np.ndarray, followed: np.ndarray, scores: np.ndarray, tie: np.ndarray
) -> None:
    guesses = int(truth.sum())
    selected = np.lexsort((tie, -scores))[:guesses]
    print(
        f"{name} found {truth[selected].sum():,}/{guesses:,} switches, "
        f"including {followed[selected].sum():,}/{followed.sum():,} followed by a placement"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="use six games per split")
    args = parser.parse_args()
    games = pl.read_parquet(policy.dataset_dir() / "games.parquet").filter(
        pl.col("until_frame") >= END
    )

    def cohort(split: str, count: int) -> list[dict]:
        group = games.filter(pl.col("split") == split).sort("match_id").to_dicts()
        random.Random(SEED).shuffle(group)
        return group[: 6 if args.pilot else count]

    training = cohort("train", 480)
    validation = cohort("validation", 298)
    if {g["match_id"] for g in training}.intersection(g["match_id"] for g in validation):
        raise ValueError("Training and validation games overlap")
    print(f"Reading {len(training)} training and {len(validation)} validation games", flush=True)
    inputs, answers, _, _ = dataset(training)
    test, truth, followed, boards = dataset(validation)
    bins = rate_index(inputs)
    # Give sparse cells the weight of 50 examples at the overall training rate.
    rates = (np.bincount(bins, weights=answers, minlength=60) + 50 * answers.mean()) / (
        np.bincount(bins, minlength=60) + 50
    )
    control = rates[rate_index(test)]
    # Retain all switches and a quarter of the rest, correcting their training weight.
    keep = (answers == 1) | (np.random.default_rng(SEED).random(len(answers)) < 0.25)
    print(f"Training on {keep.sum():,} rows including {answers.sum():,} switches", flush=True)
    if np.unique(answers[keep]).size != 2:
        raise ValueError("Training needs both switches and other actions")
    model = HistGradientBoostingClassifier(
        max_leaf_nodes=15,
        max_iter=80,
        max_bins=64,
        min_samples_leaf=100,
        early_stopping=False,
        random_state=SEED,
    )
    model.fit(inputs[keep], answers[keep], sample_weight=np.where(answers[keep], 1, 4))
    for label, features, targets in (
        ("training", inputs[::5], answers[::5]),
        ("validation", test, truth),
    ):
        for step, probability in enumerate(model.staged_predict_proba(features), 1):
            if step in (40, 80):
                loss = log_loss(targets, probability, labels=[0, 1])
                print(f"{label} log loss at {step} rounds {loss:.5f}")
    predicted = model.predict_proba(test)[:, 1]
    tie = np.random.default_rng(SEED).random(len(test))
    for board in [None, *sorted(set(boards))]:
        mask = boards == board if board else np.ones(len(test), dtype=bool)
        print(board or "All maps")
        for label, scores in (("Simple rate", control), ("Learned", predicted)):
            report(label, truth[mask], followed[mask], scores[mask], tie[mask])


if __name__ == "__main__":
    main()
