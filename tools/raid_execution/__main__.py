"""Offline screen of reviewed ground raid assignments. See README before comparing."""

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import batched, pairwise
from pathlib import Path

import torch

from reason8.army.network import weights
from reason8.openings.dataset import split_of
from tools.raid_execution.data import Assignment, read_game
from tools.raid_execution.model import MAX_GESTURES, Execution
from tools.raid_execution.score import Evaluation, count, missing_evidence, passes

FRAME_BUDGET = 20_000
EPOCHS = 3
OBJECTIVE = "scout and raid"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument(
        "--recognition-verified",
        action="store_true",
        help="Fit and compare only after fresh blind review confirms the execution examples",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.snapshots.open() as lines:
        groups = read_spans(lines, comparison=args.recognition_verified)
    if not groups:
        parser.error("No assignments")
    if args.recognition_verified:
        assignments = {match: list(expand(spans)) for match, spans in groups.items()}
        print(json.dumps(compare(assignments), indent=2, allow_nan=False))
        return
    torch.manual_seed(0)
    with torch.no_grad():
        models = [Execution(assigned=a) for a in (False, True)]
        for spans in groups.values():
            for batch in batched(expand(spans), FRAME_BUDGET, strict=False):
                check_inputs(models, list(batch))


def check_inputs(models, assignments):
    for e in read_game(assignments):
        a = e.scene.assignment
        for model in models:
            scores = model(e.scene, MAX_GESTURES + 1)
            if not all(torch.isfinite(t).all() for t in vars(scores).values()):
                raise ValueError(f"Nonfinite scores at {a}")
        print(
            json.dumps(
                dict(
                    match=a.match,
                    frame=a.frame,
                    members=sorted(e.scene.members),
                    contacts=Counter(c.sense for c in e.scene.contacts),
                    orders=[vars(g) for g in e.gestures],
                    excluded=e.excluded,
                )
            )
        )


def read_spans(lines, *, comparison):
    groups = defaultdict(list)
    frames = 0
    for number, line in enumerate(lines, 1):
        row = json.loads(line)
        first = row["frame"]
        last = row.pop("through_frame", first)
        if type(first) is not int or type(last) is not int or not 1 <= first <= last:
            raise ValueError(f"Invalid frame range on line {number}: {first} through {last}")
        assignment = Assignment(**row)
        spans = groups[assignment.match]
        if spans and assignment.team != spans[-1][0].team:
            raise ValueError(f"Expected one player for match {assignment.match} on line {number}")
        if spans and first <= spans[-1][1]:
            raise ValueError(f"Overlapping or out-of-order frames on line {number}")
        frames += last - first + 1
        if comparison and frames > FRAME_BUDGET:
            raise ValueError(f"Comparison exceeds the {FRAME_BUDGET:,} frame budget")
        spans.append((assignment, last))
    return groups


def expand(spans):
    for assignment, last in spans:
        for frame in range(assignment.frame, last + 1):
            yield replace(assignment, frame=frame)


def compare(groups):
    for group in groups.values():
        if any(a.objective != OBJECTIVE or a.known_frame is None for a in group):
            raise ValueError(f"Comparison requires reviewed '{OBJECTIVE}' and known_frame")
        if any(b.frame != a.frame + 1 for a, b in pairwise(group)):
            raise ValueError("Include every decision frame, including waits")
    if {split_of(m) for m in groups} != {"train", "validation"}:
        raise ValueError("Expected separate training and validation games")
    if sum(split_of(m) == "validation" for m in groups) < 2:
        raise ValueError("Expected at least two validation games to check for repeated gains")
    _check_validation(groups)
    models = {}
    optimizers = {}
    for name in ("without", "assigned"):
        torch.manual_seed(0)
        model = Execution(assigned=name == "assigned")
        models[name] = model
        optimizers[name] = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    skipped = Counter()
    for epoch in range(EPOCHS):
        rng = random.Random(epoch)
        losses = defaultdict(Counter)
        sizes = Counter()
        totals = defaultdict(Evaluation)
        per_game = defaultdict(dict)
        for split in ("train", "validation"):
            matches = sorted(m for m in groups if split_of(m) == split)
            rng.shuffle(matches)
            for match in matches:
                rows = read_game(groups[match])
                if epoch == 0:
                    skipped.update(f"{split}: {e.excluded}" for e in rows if e.excluded)
                rows = [e for e in rows if not e.excluded]
                if not rows:
                    raise ValueError(f"No supported frames in {match}")
                sizes[split] += len(rows)
                if split == "train":
                    rng.shuffle(rows)
                for name, model in models.items():
                    if split == "train":
                        losses[name][split] += _fit(model, optimizers[name], rows)
                        continue
                    with torch.no_grad():
                        losses[name][split] += sum(model.loss(e).item() for e in rows)
                        if epoch == EPOCHS - 1:
                            game = Evaluation()
                            for e in rows:
                                game.add_frame(model, e)
                            totals[name].add_game(game)
                            per_game[name][match] = game.report()
        history.append({name: {s: losses[name][s] / sizes[s] for s in sizes} for name in models})
    results = {name: total.report() for name, total in totals.items()}
    return dict(
        passed=passes(results["assigned"], results["without"], games=per_game),
        parameters=weights(models["assigned"]),
        frames=sizes,
        excluded=skipped,
        loss=history,
        scores=results,
        games=per_game,
    )


def _check_validation(groups):
    # Check one game at a time to keep dense openings within the memory budget.
    totals = Counter()
    active = 0
    games = 0
    for match, group in groups.items():
        if split_of(match) != "validation":
            continue
        games += 1
        game = Counter()
        for example in read_game(group):
            if not example.excluded:
                game.update(count(example, ()))
        if not game["frames"]:
            raise ValueError(f"No supported frames in {match}")
        active += int(game["actions"] > 0)
        totals.update(game)
    missing = missing_evidence(totals)
    if 2 * active <= games:
        missing.append(f"orders in a majority of games ({active}/{games})")
    if missing:
        raise ValueError(f"Training skipped. Validation lacks {', '.join(missing)}")


def _fit(model, optimizer, rows):
    total = 0.0
    for batch in batched(rows, 32, strict=False):
        optimizer.zero_grad()
        for e in batch:
            loss = model.loss(e)
            total += loss.item()
            (loss / len(batch)).backward()
        optimizer.step()
    return total


if __name__ == "__main__":
    main()
