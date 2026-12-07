"""How the rule the library draws an answer by changes what the policy would do in the opening.

The library draws a builder's or factory's next order among the answers the mask leaves, in
proportion to their probabilities (``ai/native/Choice.h``). `run` sets rules for which
answers it draws among beside each other on the held-out steps of the first minutes: every
answer of at least 10% (the rule past the opening), those also at least a share of the most
likely one, those of a top-p cut, and the most likely alone. For each rule it gives

- ``agree``: the chance that the answer drawn is the player's;
- ``covered``: how often the player's answer is among those drawn from at all;
- ``outlier``: the chance of drawing an answer below half the most likely one;
- ``answers``: how many answers are drawn from, on average;
- and, for the commander's first decisions of each game, the kinds of answer drawn (an
  extractor, a factory, an energy structure, a job or another unit) beside the players'.

`opening_times` gives when players have ordered their first extractor, energy structure and
factory, and a factory with a given number of extractors, from every order of their batches.
Only the first order of each step is drawn here, as the library does with one order a
decision; the steps are those of the samples (`reason8.policy.samples`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from reason8.openings.extract import FACTORY_NAMES, unit_role
from reason8.policy import factory_visits, network, samples, training

#: The library's choice threshold (``Choice.h``).
THRESHOLD = 0.10
#: Shares of the most likely answer and top-p cuts compared, besides the threshold alone.
SHARES = (0.25, 1 / 3, 0.5, 0.75)
TOP_P = (0.8, 0.9)
#: Below this share of the most likely answer a drawn answer counts as an outlier.
OUTLIER_SHARE = 0.5
KINDS = ("extractor", "factory", "energy", "job", "other")
ENERGY_ROLES = ("win", "solar", "tide", "geo", "fus")
COMMANDER = samples.BUILDER_KINDS.index("commander")
#: The commander's first decisions of a game reported one by one.
FIRST_DECISIONS = 6
FRAMES_PER_MINUTE = 30 * 60
META = ("what", "frame", "builder_kind", "match_id", "player_slot", "step_idx")


def answer_kinds(answers: Sequence[str], extractors: Sequence[str]) -> np.ndarray:
    """The kind of every answer (`KINDS`)."""
    extractors = set(extractors)

    def kind(name: str) -> str:
        if name in extractors:
            return "extractor"
        role = unit_role(name)
        if role in FACTORY_NAMES:
            return "factory"
        if any(part in role for part in ENERGY_ROLES):
            return "energy"
        if name in ("assist", "reclaim", "repair", "resurrect"):
            return "job"
        return "other"

    return np.array([kind(name) for name in answers])


def rules(probabilities: np.ndarray) -> dict[str, np.ndarray]:
    """For each rule, which answers of each row (masked probabilities, rows summing to one)
    are drawn among."""
    top = probabilities.max(1, keepdims=True)
    reach = probabilities >= THRESHOLD
    found = {"10%": reach}
    for share in SHARES:
        found[f"10% and {share:.2f} of the top"] = reach & (probabilities >= share * top)
    order = np.argsort(-probabilities, 1, kind="stable")
    ranked = np.take_along_axis(probabilities, order, 1)
    for cut in TOP_P:
        kept = np.zeros_like(reach)
        np.put_along_axis(kept, order, (np.cumsum(ranked, 1) - ranked) < cut, 1)
        found[f"10% and top-p {cut}"] = reach & kept
    found["the most likely"] = probabilities >= top
    return found


def drawn(probabilities: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """The probability of drawing each answer when `kept` are drawn among; the most likely
    when a row keeps none, as the library falls back."""
    kept = kept.copy()
    none = ~kept.any(1)
    kept[none] = probabilities[none] >= probabilities[none].max(1, keepdims=True)
    weights = np.where(kept, probabilities, 0.0)
    return weights / weights.sum(1, keepdims=True)


def measures(probabilities: np.ndarray, kept: np.ndarray, truth: np.ndarray) -> dict:
    """`agree`, `covered`, `outlier` and `answers` (module docs) of one rule on some steps."""
    if truth.size == 0:
        return {"steps": 0}
    chances = drawn(probabilities, kept)
    rows = np.arange(truth.size)
    low = probabilities < OUTLIER_SHARE * probabilities.max(1, keepdims=True)
    return {
        "steps": int(truth.size),
        "agree": round(float(chances[rows, truth].mean()), 4),
        "covered": round(float((chances[rows, truth] > 0).mean()), 4),
        "outlier": round(float((chances * low).sum(1).mean()), 4),
        "answers": round(float((chances > 0).sum(1).mean()), 3),
    }


def kind_shares(chances: np.ndarray, kinds: np.ndarray) -> dict[str, float]:
    return {kind: round(float(chances[:, kinds == kind].sum(1).mean()), 4) for kind in KINDS}


def player_keys(meta: Mapping[str, np.ndarray]) -> np.ndarray:
    return meta["match_id"].astype(np.int64) * 1000 + meta["player_slot"].astype(np.int64)


def decision_index(meta: Mapping[str, np.ndarray], selected: np.ndarray) -> np.ndarray:
    """For the `selected` steps (indices), the rank of each among its player's selected
    steps: 0 for the first."""
    keys = player_keys(meta)[selected]
    order = np.lexsort((meta["step_idx"][selected], keys))
    ranks = np.empty(selected.size, np.int64)
    sorted_keys = keys[order]
    starts = np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]
    group_start = np.maximum.accumulate(np.where(starts, np.arange(selected.size), 0))
    ranks[order] = np.arange(selected.size) - group_start
    return ranks


def in_opening(
    meta: Mapping[str, np.ndarray],
    orders_what: np.ndarray,
    kinds: np.ndarray,
    extractors: int,
) -> np.ndarray:
    """Whether each step comes before its player has ordered a factory and `extractors`
    extractors, counting every order of the earlier steps' batches."""
    keys = player_keys(meta)
    order = np.lexsort((meta["step_idx"], keys))
    found = np.zeros(keys.size, bool)
    current, factories, mines = None, 0, 0
    for index in order:
        if keys[index] != current:
            current, factories, mines = keys[index], 0, 0
        found[index] = not (factories >= 1 and mines >= extractors)
        for answer in orders_what[index]:
            if answer < 0:
                break
            factories += kinds[answer] == "factory"
            mines += kinds[answer] == "extractor"
    return found


def opening_times(
    meta: Mapping[str, np.ndarray],
    orders_what: np.ndarray,
    kinds: np.ndarray,
    extractors: Sequence[int] = (2, 3, 4),
) -> dict:
    """When players ordered their first extractor, energy structure and factory, and a factory
    with each count of `extractors`: the minute's quantiles over players, and how many never
    did within the steps given."""
    keys = player_keys(meta)
    order = np.lexsort((meta["step_idx"], keys))
    names = ["extractor", "energy", "factory", *(f"factory and {n} extractors" for n in extractors)]
    times: dict[str, dict[int, int]] = {name: {} for name in names}
    counts: dict[int, list[int]] = {}
    for index in order:
        key, frame = int(keys[index]), int(meta["frame"][index])
        factories_mines = counts.setdefault(key, [0, 0])
        for answer in orders_what[index]:
            if answer < 0:
                break
            kind = kinds[answer]
            if kind in ("extractor", "energy", "factory"):
                times[kind].setdefault(key, frame)
            factories_mines[0] += kind == "factory"
            factories_mines[1] += kind == "extractor"
            for count in extractors:
                if factories_mines[0] >= 1 and factories_mines[1] >= count:
                    times[f"factory and {count} extractors"].setdefault(key, frame)
    players = len(counts)
    result = {"players": players}
    for name, found in times.items():
        minutes = np.array(list(found.values()), float) / FRAMES_PER_MINUTE
        result[name] = {
            **{
                f"p{q}": round(float(np.percentile(minutes, q)), 2) if minutes.size else None
                for q in (50, 75, 90, 95)
            },
            "never": round(1 - len(found) / players, 4) if players else None,
        }
    return result


def compare(
    probabilities: np.ndarray,
    meta: Mapping[str, np.ndarray],
    orders_what: np.ndarray,
    kinds: np.ndarray,
    opening_extractors: int = 3,
) -> dict:
    """The rules side by side (module docs): in the opening and after it, by minute, and at
    each of the commander's first decisions."""
    truth = meta["what"].astype(np.int64)
    found_rules = rules(probabilities)
    opening = in_opening(meta, orders_what, kinds, opening_extractors)

    def by_rule(selected: np.ndarray) -> dict:
        return {
            name: measures(probabilities[selected], kept[selected], truth[selected])
            for name, kept in found_rules.items()
        }

    minutes = meta["frame"] // FRAMES_PER_MINUTE
    commander = np.nonzero(meta["builder_kind"] == COMMANDER)[0]
    ranks = decision_index(meta, commander)
    first = {}
    for rank in range(FIRST_DECISIONS):
        selected = commander[ranks == rank]
        if selected.size == 0:
            break
        first[rank + 1] = {
            "minute": round(float(np.median(meta["frame"][selected])) / FRAMES_PER_MINUTE, 2),
            "players": {
                kind: round(float((kinds[truth[selected]] == kind).mean()), 4) for kind in KINDS
            },
            "rules": {
                name: {
                    **measures(probabilities[selected], kept[selected], truth[selected]),
                    "kinds": kind_shares(drawn(probabilities[selected], kept[selected]), kinds),
                }
                for name, kept in found_rules.items()
            },
        }
    return {
        "steps": int(truth.size),
        f"opening (before a factory and {opening_extractors} extractors)": by_rule(opening),
        "after the opening": by_rule(~opening),
        "by_minute": {
            int(minute): by_rule(minutes == minute) for minute in np.unique(minutes).tolist()
        },
        "commander_decisions": first,
        "opening_times": opening_times(meta, orders_what, kinds),
    }


def first_order_probabilities(
    model: network.Policy,
    parts: Sequence[Path],
    inputs: Mapping,
    minutes: float,
    batch: int = 4096,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """The policy's probabilities of the first order of every step of `parts` within the
    first `minutes`, masked as the library masks them (the builder's answers, without the
    unknown answer), with the steps' `META` and every order of their batches."""
    answers = list(inputs["answers"])
    masks = torch.zeros(len(inputs["masks"]), len(answers), dtype=torch.bool)
    for row, allowed in enumerate(inputs["masks"]):
        masks[row, allowed] = True
    masks[:, answers.index(samples.UNKNOWN)] = False
    names = list(
        dict.fromkeys(
            [
                *training.array_names(
                    model.shape.use_entities,
                    model.shape.use_strategy,
                    model.shape.quantities > 0,
                    model.shape.queue_slots > 0,
                ),
                *META,
            ]
        )
    )
    found: list[np.ndarray] = []
    meta: dict[str, list[np.ndarray]] = {name: [] for name in META}
    orders: list[np.ndarray] = []
    with torch.no_grad():
        for part in parts:
            frames = np.load(part / "frame.npy")
            early = frames < minutes * FRAMES_PER_MINUTE
            if (part / "moment.npy").is_file():
                # the steps, not the factory moments without one (`factory_visits`)
                early &= np.load(part / "moment.npy") == factory_visits.STEP
            rows = np.nonzero(early)[0]
            if rows.size == 0:
                continue
            arrays = {name: np.load(part / f"{name}.npy")[rows] for name in names}
            for first in range(0, rows.size, batch):
                tensors = {
                    name: torch.from_numpy(np.ascontiguousarray(array[first : first + batch]))
                    for name, array in arrays.items()
                }
                tensors = training.with_strategy_kept(tensors, 1.0, 1.0)
                logits = model(tensors)["what"][:, 0].float()
                logits = logits.masked_fill(~masks[tensors["mask"].long()], network.NEGATIVE)
                found.append(torch.softmax(logits, -1).numpy())
            for name in META:
                meta[name].append(arrays[name])
            orders.append(arrays["orders_what"])
    return (
        np.concatenate(found),
        {name: np.concatenate(values) for name, values in meta.items()},
        np.concatenate(orders),
    )


def run(model_path: Path, samples_dir: Path, split: str, minutes: float) -> dict:
    manifest = json.loads((samples_dir / "manifest.json").read_text())
    inputs = manifest["inputs"]
    model, _ = training.load(model_path, torch.device("cpu"))
    probabilities, meta, orders_what = first_order_probabilities(
        model, training.parts_of(samples_dir, split), inputs, minutes
    )
    kinds = answer_kinds(inputs["answers"], inputs["extractors"])
    return {
        "model": model_path.stem,
        "split": split,
        "minutes": minutes,
        **compare(probabilities, meta, orders_what, kinds),
    }
