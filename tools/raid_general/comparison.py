"""Score assignments before evaluating the orders used to carry them out."""

from collections import Counter
from dataclasses import dataclass

import torch

from tools.raid_general.choices import Assignment, Objective, Opportunity, RaidGeneral, outcome
from tools.raid_general.observations import observations


@dataclass(frozen=True, kw_only=True)
class Review:
    state: Opportunity
    answer: Assignment | None
    ending: str | None
    majority_lost: bool = False

    def __post_init__(self):
        self.state.check(self.answer)


def compare(training, held_out, *, epochs, seed):
    if epochs < 1:
        raise ValueError("Expected at least one training epoch")
    if {r["match"] for r in training} & {r["match"] for r in held_out}:
        raise ValueError("Training and evaluation share a replay")
    train = list(reviews("train", training))
    validation = list(reviews("validation", held_out))
    if not any(row.state.eligible for row in validation):
        raise ValueError("No validation opportunities")
    torch.manual_seed(seed)
    model = RaidGeneral()
    optimizer = torch.optim.AdamW(model.parameters())
    history = []
    for _ in range(epochs):
        model.train()
        for index in torch.randperm(len(train)).tolist():
            row = train[index]
            _, loss = model(row.state, answer=row.answer, supervised=True)
            if loss is None:
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        history.append({"training": _loss(model, train), "held_out": _loss(model, validation)})
    with torch.no_grad():
        choices = [model(row.state)[0] for row in validation]
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "training_decisions": sum(row.state.eligible for row in train),
        "loss": history,
        "keep": score(validation, [row.state.current for row in validation]),
        "general": score(validation, choices),
    }


def reviews(split, rows):
    indexed = {(r["match"], r["team"], r["frame"]): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate opportunity")
    for key, view in observations(split, rows):
        row = indexed.pop(key)
        state = Opportunity(
            view=view, current=_assignment(row["current"]), other_jobs=frozenset(row["other_jobs"])
        )
        result = outcome(row["events"]) if "events" in row else None
        yield Review(
            state=state,
            answer=_assignment(row["answer"]),
            ending=(result.ending or "unscored") if result else None,
            majority_lost=result.majority_lost if result else False,
        )
    if indexed:
        raise ValueError(f"Missing decisions: {list(indexed)}")


def score(reviews, choices):
    counts = Counter()
    for review, choice in zip(reviews, choices, strict=True):
        state, answer = review.state, review.answer
        state.check(choice)
        if review.ending is not None:
            counts[f"ending_{review.ending}"] += 1
            counts["majority_lost"] += int(review.majority_lost)
        if not state.eligible:
            counts["no_ready_scout"] += 1
            continue
        expected = state.change(answer)
        actual = state.change(choice)
        counts[f"{expected}_as_{actual}"] += 1
        if choice:
            counts["diverted_units"] += len(choice.members & state.other_jobs)
            expected_members = answer.members if answer else frozenset()
            counts["unnecessary_diversions"] += len(
                (choice.members & state.other_jobs) - expected_members
            )
        counts["decisions"] += 1
        counts["unnecessary_launches"] += int(actual == "launch" and expected == "wait")
        counts["missed_launches"] += int(actual == "wait" and expected == "launch")
        if answer and choice:
            same_area = state.view.cell(*choice.area) == state.view.cell(*answer.area)
            same_goal = choice.objective == answer.objective
            same_roster = choice.members == answer.members
            counts["wrong_area"] += int(not same_area)
            counts["wrong_objective"] += int(not same_goal)
            counts["wrong_roster"] += int(not same_roster)
            correct = same_area and same_goal and same_roster
        else:
            correct = choice == answer
        counts["correct"] += int(correct)
    return dict(counts)


@torch.no_grad()
def _loss(model, rows):
    losses = []
    for row in rows:
        _, loss = model(row.state, answer=row.answer, supervised=True)
        if loss is not None:
            losses.append(loss)
    if not losses:
        raise ValueError("No decisions with available units")
    return torch.stack(losses).mean().item()


def _assignment(record):
    if record is None:
        return None
    return Assignment(
        objective=Objective(record["objective"]),
        area=tuple(record["area"]),
        members=frozenset(record["members"]),
    )
