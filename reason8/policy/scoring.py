"""Score policy files on held-out games (ADR 0016) against each other and the baselines.

Every sample of the split is scored, in the order view, with the strategy of the player's
own game (and, for the answer, without it):

the answer
    of the step's first order, with the builder's mask (ADR 0007), as top-1, top-3 and
    log-loss, each policy against the first one given on the same steps, paired;
targets and spots
    for every order of the sampled batches, given the player's answer: whether the
    pointer picks the player's unit, feature or metal spot, against the nearest-candidate
    rule of the same kind (docs/research/policy-table.md) on the same orders. A target
    outside the entities the policy is shown counts as missed;
places
    of the other structures: the anchor and then the cell the policy finds most likely,
    how far the cell's centre is from the place and whether the place is in it, against
    building at the builder's place;
facing and the stop answer
    against the most common facing and the stop rate of each kind of order;
a factory's repeat
    for policies that answer it: how often players and the policy leave a factory on repeat
    after a look at it, and how well the policy finds the looks in which they switch it,
    against leaving it as it was. For those that answer it, which looks replace the queue;
a check of a running factory
    for policies that answer it: how often players and the policy change the queue of a
    factory on repeat, and how well the policy finds when.

Intervals are 95% from resampling whole games (`reason8.models.evaluate`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reason8 import markdown
from reason8.context.factory_state import FACTORY_REPEAT
from reason8.models.evaluate import (
    MINUTE_BUCKETS,
    Scores,
    minute_buckets,
    paired_difference,
    summarize,
)
from reason8.policy import network, samples, training

META = [
    "match_id",
    "step_idx",
    "frame",
    "what",
    "builder_kind",
    "map",
    "in_opening",
    "clicked",
    "orders_baseline",
]
#: What `looks_started` reads.
LOOK_ARRAYS = ("match_id", "player_slot", "batch_size", "orders_what")
#: What `check_report` reads.
CHECK_ARRAYS = ("queue_changed", "sample_weight")
TARGET_KINDS = (
    samples.ASSIST_BUILD,
    samples.GUARD,
    samples.REPAIR,
    samples.RECLAIM_FEATURE,
    samples.RECLAIM_UNIT,
    samples.RESURRECT,
)
FLOOR = np.finfo(np.float64).tiny


def _scores(match_ids: np.ndarray, top1, top3=None, log_loss=None) -> Scores:
    top1 = np.asarray(top1, dtype=bool)
    return Scores(
        match_ids,
        np.zeros(len(top1), np.int32),
        top1,
        np.asarray(top3 if top3 is not None else top1, dtype=bool),
        np.asarray(log_loss if log_loss is not None else np.zeros(len(top1)), dtype=np.float64),
        {},
    )


def predict(
    model: network.Policy,
    parts: Sequence[Path],
    masks: torch.Tensor,
    device: torch.device,
    keep_strategy: float = 1.0,
    batch: int = 4096,
    strategies: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """What `model` gives on every sample of `parts`, in their order; with `strategies`
    (arrays of the strategy for every sample, `drawn_strategies`) in place of the
    samples' own."""
    names = training.array_names(
        model.shape.use_entities,
        model.shape.use_strategy,
        model.shape.factory_repeat,
        model.shape.factory_replace,
        model.shape.factory_change,
    )
    names = list(dict.fromkeys([*names, "what"]))
    found: dict[str, list[np.ndarray]] = {}

    def keep(name: str, tensor: torch.Tensor) -> None:
        found.setdefault(name, []).append(tensor.detach().float().cpu().numpy())

    generator = np.random.default_rng(0)
    first = 0
    with torch.no_grad(), training.autocast(device):
        for cpu in training.batches(parts, names, batch, generator, 1, shuffle=False):
            count = cpu["what"].shape[0]
            if strategies is not None:
                for name, array in strategies.items():
                    cpu[name] = torch.from_numpy(array[first : first + count])
            first += count
            data = training.with_strategy_kept(
                training.to_device(cpu, device), keep_strategy, keep_strategy
            )
            out = model(data)
            # the step's answer, with the builder's mask (ADR 0007)
            logits = training.masked_what(out["what"][:, 0].float().unsqueeze(1), data, masks)
            probabilities = torch.softmax(logits.squeeze(1), dim=-1).double()
            truth = data["what"].long()
            true_probability = probabilities.gather(1, truth.unsqueeze(1)).clamp(min=FLOOR)
            better = (probabilities > true_probability).sum(1)
            ties = (probabilities == true_probability).sum(1) - 1
            rank = better + ties.clamp(min=0)
            keep("what_rank", rank)
            keep("what_log_loss", -torch.log(true_probability.squeeze(1)))
            keep("what_top", probabilities.argmax(1))
            # every order of the batch, given the player's answers
            what = data["orders_what"].long()
            all_logits = training.masked_what(out["what"].float(), data, masks)
            keep("orders_what_top", all_logits.argmax(-1))
            keep("stop_probability", torch.sigmoid(out["stop"].float()))
            if model.shape.factory_repeat:
                keep("repeat_probability", torch.sigmoid(out["repeat"].float()))
                keep("orders_repeat", data["orders_repeat"])
            if model.shape.factory_change:
                keep("change_probability", torch.sigmoid(out["change"].float()))
            if model.shape.factory_replace:
                keep("replace_probability", torch.sigmoid(out["replace"].float()))
                keep("orders_replace", data["orders_replace"])
            keep("facing_top", out["facing"].float().argmax(-1))
            keep("orders_what_true", what)
            for name in ("orders_kind", "orders_stop", "orders_facing", "orders_dx", "orders_dz"):
                keep(name, data[name])
            keep("orders_has_place", data["orders_has_place"])
            for name in ("orders_target", "orders_spot", "orders_anchor", "orders_cell"):
                keep(name, data[name])
            if not model.shape.use_entities:
                continue
            kind = data["orders_kind"].long()
            groups = training.target_groups(kind, samples.MAX_UNITS, out["target"].shape[-1])
            target = out["target"].float().masked_fill(~groups, network.NEGATIVE)
            keep("target_top", target.argmax(-1))
            keep("target_top3", target.topk(3, dim=-1).indices)
            keep("spot_top", out["spot"].float().argmax(-1))
            anchor = out["anchor"].float().argmax(-1)
            cell = model.cell_logits(out["given"], out["anchor_entities"], anchor).float()
            cell = cell.argmax(-1)
            # where the chosen anchor is, relative to the builder
            previous = torch.stack([data["orders_dx"], data["orders_dz"]], dim=-1).float()
            previous = torch.cat([torch.zeros_like(previous[:, :1]), previous[:, :-1]], dim=1)
            places = torch.cat(
                [
                    torch.zeros_like(previous[:, :2]),  # the builder; the previous order below
                    torch.stack([data["units_dx"], data["units_dz"]], dim=-1).float(),
                    torch.stack([data["spots_dx"], data["spots_dz"]], dim=-1).float(),
                ],
                dim=1,
            )
            places = places.unsqueeze(1).expand(-1, what.shape[1], -1, -1).clone()
            places[:, :, samples.ANCHOR_PREVIOUS] = previous
            chosen = torch.gather(
                places, 2, anchor.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 2)
            ).squeeze(2)
            column, row = torch.div(cell, samples.GRID, rounding_mode="floor"), cell % samples.GRID
            offset = torch.stack(
                [
                    (column.float() + 0.5) * samples.CELL - samples.HALF_GRID,
                    (row.float() + 0.5) * samples.CELL - samples.HALF_GRID,
                ],
                dim=-1,
            )
            point = chosen + offset
            keep("place_x", point[..., 0])
            keep("place_z", point[..., 1])
            keep("anchor_top", anchor)
    return {name: np.concatenate(values) for name, values in found.items()}


def held_out_meta(parts: Sequence[Path]) -> dict[str, np.ndarray]:
    return training.load_parts(parts, META)


def drawn_strategies(
    parts: Sequence[Path], position_column: int, seed: int = 0
) -> dict[str, np.ndarray]:
    """For every sample, the strategy of a player of another game of the split on the same
    map and start position, drawn once per player: what the bot is told in a game. A
    player with no such other player keeps their own."""
    arrays = training.load_parts(
        parts, [*training.STRATEGY, "match_id", "player_slot", "map", "categorical"]
    )
    players, first, inverse = np.unique(
        np.stack([arrays["match_id"], arrays["player_slot"].astype(np.int64)], axis=1),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    inverse = inverse.ravel()
    place = arrays["map"][first].astype(np.int64) * 1000 + arrays["categorical"][
        first, position_column
    ].astype(np.int64)
    generator = np.random.default_rng(seed)
    donor = np.arange(len(players))
    for value in np.unique(place):
        members = np.nonzero(place == value)[0]
        for member in members:
            others = members[players[members, 0] != players[member, 0]]
            if others.size:
                donor[member] = generator.choice(others)
    chosen = first[donor][inverse]
    return {name: arrays[name][chosen] for name in training.STRATEGY}


def _percent(value: float, interval: tuple[float, float] | None = None) -> str:
    if interval is None:
        return f"{100 * value:.1f}%"
    return f"{100 * value:.1f}% ({100 * interval[0]:.1f}–{100 * interval[1]:.1f})"


def _loss(value: float, interval: tuple[float, float]) -> str:
    return f"{value:.3f} ({interval[0]:.3f}–{interval[1]:.3f})"


def _difference(first: Scores, second: Scores, mask: np.ndarray, rounds: int, metric: str):
    if not mask.any():
        return "-"
    value = float(getattr(first, metric)[mask].mean() - getattr(second, metric)[mask].mean())
    low, high = paired_difference(first, second, mask, rounds, metric=metric)
    if metric == "log_loss":
        return f"{value:+.3f} ({low:+.3f} to {high:+.3f})"
    return f"{100 * value:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})"


def _accuracy(scores: Scores, mask: np.ndarray, rounds: int) -> str:
    if not mask.any():
        return "-"
    summary = summarize(scores, mask, rounds)
    return _percent(summary.top1, summary.top1_interval)


def what_scores(meta: Mapping[str, np.ndarray], found: Mapping[str, np.ndarray]) -> Scores:
    rank = found["what_rank"]
    return _scores(meta["match_id"], rank < 1, rank < 3, found["what_log_loss"])


def score(directory: Path, paths: Sequence[Path], split: str, rounds: int) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((directory / "manifest.json").read_text())
    unknown = manifest["inputs"]["answers"].index("<unknown>")
    masks = training.mask_table(manifest, device)
    parts = training.parts_of(directory, split)
    meta = held_out_meta(parts)
    match_ids = meta["match_id"]
    known = meta["what"] != unknown
    # a check of a running factory that leaves it alone is no order
    every = (
        training.load_parts(parts, ["orders_what"])["orders_what"][:, 0] >= 0
        if "factory_change" in manifest.get("settings", {})
        else np.ones(len(match_ids), bool)
    )
    clicked = meta["clicked"].astype(bool) & every
    opening = meta["in_opening"].astype(bool) & every
    buckets = np.where(every, minute_buckets(meta["frame"]), -1)
    kinds = np.where(every, meta["builder_kind"], -1)

    models: dict[str, dict[str, Any]] = {}
    drawn: dict[str, np.ndarray] | None = None
    what: dict[str, Scores] = {}
    for path in paths:
        model, document = training.load(path, device)
        found = predict(model, parts, masks, device)
        found["what_rank"] = np.where(known, found["what_rank"], 10**6)
        what[path.stem] = what_scores(meta, found)
        if model.shape.use_strategy:
            dropped = predict(model, parts, masks, device, keep_strategy=0.0)
            dropped["what_rank"] = np.where(known, dropped["what_rank"], 10**6)
            what[f"{path.stem}, strategy not shown"] = what_scores(meta, dropped)
            if drawn is None:
                position = list(manifest["inputs"]["categorical"]).index("position")
                drawn = drawn_strategies(parts, position)
            other = predict(model, parts, masks, device, strategies=drawn)
            other["what_rank"] = np.where(known, other["what_rank"], 10**6)
            what[f"{path.stem}, strategy of another player"] = what_scores(meta, other)
        models[path.stem] = {"document": document, "found": found, "model": model.shape}
        del model
        torch.cuda.empty_cache()

    lines = [
        f"Samples `{directory.name}` built {manifest['built_at']}; scored on the {split} "
        f"split: {len(np.unique(match_ids[every]))} games, {int(every.sum())} steps "
        "(order view). "
        f"Intervals are 95%, from {rounds} draws of whole games; differences are paired. "
        "The answer is masked to what the builder can give (ADR 0007).",
        "",
        "## The answer of the step",
        "",
    ]
    reference = paths[0].stem  # the others are compared with it
    first = what[reference]
    rows = []
    for name, scores in what.items():
        for label, mask in (("all", every), ("clicked", clicked), ("openings", opening)):
            summary = summarize(scores, mask, rounds)
            rows.append(
                [
                    name,
                    label,
                    int(mask.sum()),
                    _percent(summary.top1, summary.top1_interval),
                    _percent(summary.top3, summary.top3_interval),
                    _loss(summary.log_loss, summary.log_loss_interval),
                    "" if name == reference else _difference(scores, first, mask, rounds, "top1"),
                    ""
                    if name == reference
                    else _difference(scores, first, mask, rounds, "log_loss"),
                ]
            )
    lines += markdown.table(
        [
            "model",
            "steps",
            "count",
            "top-1",
            "top-3",
            "log-loss",
            f"top-1 vs {reference}",
            f"log-loss vs {reference}",
        ],
        rows,
    )
    lines += ["", "### By game minute: top-1", ""]
    rows = []
    for name, scores in what.items():
        rows.append(
            [
                name,
                *[
                    _accuracy(scores, buckets == index, rounds)
                    for index in range(len(MINUTE_BUCKETS))
                ],
            ]
        )
    lines += markdown.table(
        [
            "model",
            *[
                f"{low}-{high} ({int((buckets == index).sum())})"
                for index, (low, high) in enumerate(MINUTE_BUCKETS)
            ],
        ],
        rows,
    )
    lines += ["", "### By kind of builder: top-1", ""]
    kind_names = [
        (index, name) for index, name in enumerate(samples.BUILDER_KINDS) if (kinds == index).any()
    ]
    rows = [
        [name, *[_accuracy(scores, kinds == index, rounds) for index, _ in kind_names]]
        for name, scores in what.items()
    ]
    lines += markdown.table(
        ["model", *[f"{name} ({int((kinds == index).sum())})" for index, name in kind_names]],
        rows,
    )
    for name, entry in models.items():
        lines += order_report(name, entry, meta, rounds)
        if entry["model"].factory_repeat:
            column = manifest["inputs"]["numeric"].index(FACTORY_REPEAT)
            before = np.concatenate(
                [np.load(part / "numeric.npy", mmap_mode="r")[:, column] > 0 for part in parts]
            )
            order_ids = training.load_parts(parts, LOOK_ARRAYS)
            lines += repeat_report(entry["found"], before, looks_started(order_ids))
        if entry["model"].factory_change:
            checks = training.load_parts(parts, CHECK_ARRAYS)
            lines += check_report(entry["found"]["change_probability"], checks)
    lines += ["", "## The files", ""]
    rows = []
    for name, entry in models.items():
        training_record = entry["document"]["training"]
        rows.append(
            [
                name,
                training_record["weights"],
                training_record["multiply_adds"],
                entry["document"]["samples"]["train_samples"],
                entry["document"]["config"]["epochs"],
                f"{training_record['minutes']:.0f} min",
                "yes" if entry["model"].use_entities else "no",
                "yes" if entry["model"].use_strategy else "no",
            ]
        )
    lines += markdown.table(
        [
            "model",
            "weights",
            "multiply-adds",
            "training samples",
            "epochs",
            "training",
            "entities",
            "strategy",
        ],
        rows,
    )
    return "\n".join(lines)


def looks_started(arrays: Mapping[str, np.ndarray]) -> np.ndarray:
    """Which samples (`LOOK_ARRAYS`) are the first of their batch. Every order of a batch has
    a sample, of the orders from it on, so those that follow it hold fewer; in a batch longer
    than `samples.SEQUENCE` they may hold as many."""
    size = arrays["batch_size"]
    held = (arrays["orders_what"] >= 0).sum(axis=1)
    cut = (held == samples.SEQUENCE) & (size > samples.SEQUENCE)
    same = np.ones(max(len(size) - 1, 0), dtype=bool)
    for name in ("match_id", "player_slot", "batch_size"):
        same &= arrays[name][1:] == arrays[name][:-1]
    follows = same & ((held[1:] < held[:-1]) | (cut[1:] & cut[:-1]))
    return np.concatenate([np.ones(min(len(size), 1), dtype=bool), ~follows])


def repeat_report(
    found: Mapping[str, np.ndarray], before: np.ndarray, started: np.ndarray
) -> list[str]:
    """How often factories are left on repeat, and precision, recall and F1 of the policy's
    likelier answer: for leaving a factory on, for the looks that switch it on or off and, if
    the policy answers it, for those that replace the queue they found.
    `before` says which samples' factories were on repeat already, and `started` which are
    the first of their look: each look counts once, however many orders it has."""
    looks, orders = np.nonzero((found["orders_repeat"] >= 0) & started[:, None])
    truth = found["orders_repeat"][looks, orders] > 0
    chosen = found["repeat_probability"][looks, orders] > 0.5
    before = before[looks]
    answers = [
        ("left on repeat", truth, chosen),
        ("switched on", truth & ~before, chosen & ~before),
        ("switched off", ~truth & before, ~chosen & before),
    ]
    if "replace_probability" in found:
        # labelled only where the look found a queue
        queued = found["orders_replace"][looks, orders] >= 0
        replaced = found["orders_replace"][looks, orders] > 0
        replaces = found["replace_probability"][looks, orders] > 0.5
        answers.append(("replaced the queue", replaced, replaces & queued))
    rows = []
    for label, wanted, given in answers:
        precision, recall, f1 = precision_recall_f1(wanted, given)
        rows.append(
            [label, int(wanted.sum()), int(given.sum()), *map(_percent, (precision, recall, f1))]
        )
    lines = [
        "",
        "### Factories on repeat",
        "",
        f"{looks.size} looks at a factory: players leave it on repeat after "
        f"{_percent(truth.mean() if looks.size else 0.0)}, the policy after "
        f"{_percent(chosen.mean() if looks.size else 0.0)}. Right: policy "
        f"{_percent((chosen == truth).mean() if looks.size else 0.0)}, leaving it as it was "
        f"{_percent((before == truth).mean() if looks.size else 0.0)}.",
        "",
    ]
    return lines + markdown.table(["looks", "players", "policy", "precision", "recall", "F1"], rows)


def check_report(chance: np.ndarray, checks: Mapping[str, np.ndarray]) -> list[str]:
    """How often players and the policy, which changes a queue with probability `chance`,
    change the queue of a factory on repeat when they check it (`CHECK_ARRAYS`), and the
    precision and recall of the changes the policy would draw. A check that leaves the queue
    alone counts as often as it weighs."""
    checked = checks["queue_changed"] >= 0
    changed = checks["queue_changed"][checked] > 0
    weights = np.where(changed, 1.0, checks["sample_weight"][checked])
    drawn = chance[checked] * weights
    total = max(float(weights.sum()), 1.0)
    right = float(drawn[changed].sum())
    precision = right / max(float(drawn.sum()), FLOOR)
    recall = right / max(float(changed.sum()), 1.0)
    return [
        "",
        "### Checks of running factories",
        "",
        f"{total:.0f} checks of a factory on repeat with a queue: players change it at "
        f"{_percent(changed.sum() / total)}, the policy at {_percent(drawn.sum() / total)}. "
        f"Players make {_percent(precision)} of the policy's changes too, and it makes "
        f"{_percent(recall)} of theirs.",
    ]


def precision_recall_f1(wanted: np.ndarray, given: np.ndarray) -> tuple[float, float, float]:
    """Of the answers `given`, the share that was `wanted`; of those wanted, the share that
    was given; and their harmonic mean. Zero where there is nothing to divide by."""
    hits = float((wanted & given).sum())
    precision = hits / max(float(given.sum()), 1.0)
    recall = hits / max(float(wanted.sum()), 1.0)
    return precision, recall, 2 * precision * recall / max(precision + recall, FLOOR)


def order_report(
    name: str, entry: Mapping[str, Any], meta: Mapping[str, np.ndarray], rounds: int
) -> list[str]:
    """The targets, spots, places, facing and stop answers of one model, for every order
    of the sampled batches."""
    found = entry["found"]
    what = found["orders_what_true"].astype(np.int64)
    valid = what >= 0
    length = what.shape[1]
    match_ids = np.repeat(meta["match_id"][:, None], length, axis=1)
    kind = found["orders_kind"].astype(np.int64)
    first = np.zeros_like(valid)
    first[:, 0] = True
    buckets = np.repeat(minute_buckets(meta["frame"])[:, None], length, axis=1)
    baseline = meta["orders_baseline"]
    lines = ["", f"## Targets, places and the stop answer: `{name}`", ""]
    flat = valid.ravel()
    ids = match_ids.ravel()[flat]

    def flat_scores(values: np.ndarray) -> Scores:
        return _scores(ids, values.ravel()[flat])

    if entry["model"].use_entities:
        target = found["orders_target"].astype(np.int64)
        hit = (found["target_top"] == target) & (target >= 0)
        hit3 = (found["target_top3"] == target[..., None]).any(-1) & (target >= 0)
        spot = found["orders_spot"].astype(np.int64)
        spot_hit = (found["spot_top"] == spot) & (spot >= 0)
        policy = flat_scores(np.where(kind == samples.EXTRACTOR, spot_hit, hit))
        policy3 = flat_scores(hit3)
        rule = flat_scores(baseline == 1)
        rows = []
        for order_kind in (samples.EXTRACTOR, *TARGET_KINDS):
            for label, part in (("all", valid), ("first of step", valid & first)):
                mask = (part & (kind == order_kind)).ravel()[flat]
                shown = (target >= 0) if order_kind != samples.EXTRACTOR else (spot >= 0)
                shown_share = float(shown[part & (kind == order_kind)].mean()) if mask.any() else 0
                rows.append(
                    [
                        samples.ORDER_KINDS[order_kind],
                        label,
                        int(mask.sum()),
                        _percent(shown_share),
                        _accuracy(policy, mask, rounds),
                        "-"
                        if order_kind == samples.EXTRACTOR
                        else _accuracy(policy3, mask, rounds),
                        _accuracy(rule, mask, rounds),
                        _difference(policy, rule, mask, rounds, "top1"),
                    ]
                )
        lines += [
            "Targets of jobs and spots of extractors, given the player's answer. "
            '"Shown" is the share whose target is among the entities the policy sees.',
            "",
        ]
        lines += markdown.table(
            [
                "order",
                "orders",
                "count",
                "shown",
                "policy top-1",
                "policy top-3",
                "nearest",
                "policy vs nearest",
            ],
            rows,
        )
        lines += ["", "### Targets by game minute: policy top-1 against the nearest rule", ""]
        rows = []
        targeted = valid & np.isin(kind, [samples.EXTRACTOR, *TARGET_KINDS])
        for index, (low, high) in enumerate(MINUTE_BUCKETS):
            mask = (targeted & (buckets == index)).ravel()[flat]
            rows.append(
                [
                    f"{low}-{high}",
                    int(mask.sum()),
                    _accuracy(policy, mask, rounds),
                    _accuracy(rule, mask, rounds),
                ]
            )
        lines += markdown.table(["minutes", "orders", "policy", "nearest"], rows)

        # places of the other structures
        structure = valid & (kind == samples.STRUCTURE) & (found["orders_has_place"] > 0)
        true_x, true_z = found["orders_dx"], found["orders_dz"]
        error_x = found["place_x"] - true_x
        error_z = found["place_z"] - true_z
        error = np.sqrt(error_x**2 + error_z**2)
        in_cell = (np.abs(error_x) <= samples.CELL / 2) & (np.abs(error_z) <= samples.CELL / 2)
        at_builder = np.sqrt(true_x.astype(np.float64) ** 2 + true_z.astype(np.float64) ** 2)
        builder_cell = (np.abs(true_x) <= samples.CELL / 2) & (np.abs(true_z) <= samples.CELL / 2)
        cell_scores = flat_scores(in_cell)
        builder_scores = flat_scores(builder_cell)
        reachable = found["orders_anchor"] >= 0
        rows = []
        for label, part in (
            ("all", structure),
            ("first of step", structure & first),
            ("later in the batch", structure & ~first),
        ):
            mask = part.ravel()[flat]
            rows.append(
                [
                    label,
                    int(part.sum()),
                    _percent(float(reachable[part].mean())) if part.any() else "-",
                    f"{np.median(error[part]):.0f}" if part.any() else "-",
                    f"{np.percentile(error[part], 90):.0f}" if part.any() else "-",
                    _accuracy(cell_scores, mask, rounds),
                    f"{np.median(at_builder[part]):.0f}" if part.any() else "-",
                    _accuracy(builder_scores, mask, rounds),
                ]
            )
        lines += [
            "",
            "### Places of structures other than extractors",
            "",
            f'Distances in map units; "in the cell": the place is in the {samples.CELL}-unit '
            'cell the policy picks (at most 16 from its centre on both axes). "Reachable": an '
            "anchor's grid holds the place.",
            "",
        ]
        lines += markdown.table(
            [
                "orders",
                "count",
                "reachable",
                "policy: median distance",
                "90%",
                "in the cell",
                "at the builder: median distance",
                "in the cell",
            ],
            rows,
        )

    # facing and the stop answer
    facing = found["orders_facing"].astype(np.int64)
    faced = valid & (facing >= 0)
    common = np.bincount(facing[faced], minlength=4).argmax() if faced.any() else 0
    facing_scores = flat_scores(found["facing_top"] == facing)
    common_scores = flat_scores(facing == common)
    stop = found["orders_stop"].astype(np.int64)
    probability = np.clip(found["stop_probability"].astype(np.float64), 1e-7, 1 - 1e-7)
    stop_loss = -(stop * np.log(probability) + (1 - stop) * np.log(1 - probability))
    stop_scores = _scores(
        ids, ((probability > 0.5) == (stop == 1)).ravel()[flat], None, stop_loss.ravel()[flat]
    )
    rates = {value: float(stop[valid & (kind == value)].mean()) for value in np.unique(kind[valid])}
    rate = np.vectorize(lambda value: rates.get(value, 0.5))(kind)
    rate = np.clip(rate, 1e-7, 1 - 1e-7)
    rate_loss = -(stop * np.log(rate) + (1 - stop) * np.log(1 - rate))
    rate_scores = _scores(
        ids, ((rate > 0.5) == (stop == 1)).ravel()[flat], None, rate_loss.ravel()[flat]
    )
    lines += ["", "### Facing and the stop answer", ""]
    mask = faced.ravel()[flat]
    lines += [
        f"Facing, structures: policy {_accuracy(facing_scores, mask, rounds)}, the most common "
        f"facing {_accuracy(common_scores, mask, rounds)} ({int(mask.sum())} orders).",
        "",
        "The stop answer (whether the order is the last of its batch), against the rate of "
        "the same kind of order on this split:",
        "",
    ]
    rows = []
    groups = [("all", valid), ("first of step", valid & first)]
    groups += [
        (samples.ORDER_KINDS[value], valid & (kind == value))
        for value in (
            samples.EXTRACTOR,
            samples.STRUCTURE,
            samples.FACTORY,
            samples.RECLAIM_FEATURE,
        )
    ]
    for label, part in groups:
        mask = part.ravel()[flat]
        if not mask.any():
            continue
        policy_summary = summarize(stop_scores, mask, rounds)
        rate_summary = summarize(rate_scores, mask, rounds)
        rows.append(
            [
                label,
                int(mask.sum()),
                _percent(float(stop[part].mean())),
                _percent(policy_summary.top1, policy_summary.top1_interval),
                _loss(policy_summary.log_loss, policy_summary.log_loss_interval),
                _percent(rate_summary.top1, rate_summary.top1_interval),
                _loss(rate_summary.log_loss, rate_summary.log_loss_interval),
            ]
        )
    lines += markdown.table(
        [
            "orders",
            "count",
            "last of batch",
            "policy: right",
            "log-loss",
            "rate: right",
            "log-loss",
        ],
        rows,
    )
    # the answers of later orders of a batch
    later = valid & ~first
    if later.any():
        mask = later.ravel()[flat]
        later_scores = flat_scores(found["orders_what_top"] == what)
        repeat = np.zeros_like(valid)
        repeat[:, 1:] = what[:, 1:] == what[:, :-1]
        repeat_scores = flat_scores(repeat)
        lines += [
            "",
            f"The answers of the later orders of a batch ({int(mask.sum())}): policy "
            f"{_accuracy(later_scores, mask, rounds)}, the answer of the order before "
            f"{_accuracy(repeat_scores, mask, rounds)}.",
        ]
    return lines
