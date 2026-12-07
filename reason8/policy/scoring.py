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
a factory's queue
    for a network with its heads, how many units each factory order queued and whether
    repeat was on, given the player's answer, by five minutes of the game: the units the
    policy expects against the players', and its bucket and repeat answers against the
    split's rates.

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
from reason8.models.evaluate import (
    MINUTE_BUCKETS,
    Scores,
    minute_buckets,
    paired_difference,
    summarize,
)
from reason8.policy import factory_visits, network, samples, training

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
    units: Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """What `model` gives on every sample of `parts`, in their order; with `strategies`
    (arrays of the strategy for every sample, `drawn_strategies`) in place of the
    samples' own. `units` are those of each quantity bucket of the factory queue, for the
    units the policy expects an order to queue."""
    names = training.array_names(
        model.shape.use_entities,
        model.shape.use_strategy,
        model.shape.quantities > 0,
        model.shape.queue_slots > 0,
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
            truth = data["what"].long().clamp(min=0)  # a moment without a step: none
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
            keep("facing_top", out["facing"].float().argmax(-1))
            keep("orders_what_true", what)
            for name in ("orders_kind", "orders_stop", "orders_facing", "orders_dx", "orders_dz"):
                keep(name, data[name])
            keep("orders_has_place", data["orders_has_place"])
            if model.shape.quantities > 0:
                quantity = data["orders_quantity"].long()
                probabilities = torch.softmax(out["quantity"].float(), dim=-1)
                true = probabilities.gather(-1, quantity.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                keep("orders_quantity", quantity)
                keep("quantity_top", probabilities.argmax(-1))
                keep("quantity_log_loss", -torch.log(true.clamp(min=1e-12)))
                if units is not None:
                    table = torch.tensor(units, dtype=torch.float32, device=device)
                    keep("quantity_expected", probabilities @ table)
                keep("orders_repeat", data["orders_repeat"])
                keep("repeat_probability", torch.sigmoid(out["repeat"].float()))
            if model.shape.queue_slots > 0:
                keep("act_probability", torch.sigmoid(out["act"].float()))
                keep("adds_probability", torch.sigmoid(out["adds"].float()))
                keep("visit_repeat_probability", torch.sigmoid(out["visit_repeat"].float()))
                keep("factory_repeat", data["factory_repeat"])
                remove = data["remove"].long()
                probabilities = torch.softmax(out["remove"].float(), dim=-1)
                true = probabilities.gather(-1, remove.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                keep("remove_top", probabilities.argmax(-1))
                keep("remove_log_loss", -torch.log(true.clamp(min=1e-12)))
                for name in ("act", "act_weight", "adds", "remove", "visit_repeat"):
                    keep(name, data[name])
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
    """The `META` of every sample of `parts`, with ``moment`` (`factory_visits.STEP` for
    every sample of samples without the factory visits)."""
    if parts and (parts[0] / "moment.npy").is_file():
        return training.load_parts(parts, [*META, "moment"])
    meta = training.load_parts(parts, META)
    meta["moment"] = np.full(len(meta["match_id"]), factory_visits.STEP, np.uint8)
    return meta


def subset(arrays: Mapping[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    """The rows `rows` (a mask over the samples) of each array."""
    return {name: array[rows] for name, array in arrays.items()}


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
    every_meta = held_out_meta(parts)
    # the answers and orders are scored on the steps; the factory moments without one have
    # only the factory visits' targets
    steps = every_meta["moment"] == factory_visits.STEP
    meta = subset(every_meta, steps)
    match_ids = meta["match_id"]
    known = meta["what"] != unknown
    every = np.ones(len(match_ids), bool)
    clicked = meta["clicked"].astype(bool)
    opening = meta["in_opening"].astype(bool)
    buckets = minute_buckets(meta["frame"])
    kinds = meta["builder_kind"]

    models: dict[str, dict[str, Any]] = {}
    drawn: dict[str, np.ndarray] | None = None
    what: dict[str, Scores] = {}
    for path in paths:
        model, document = training.load(path, device)
        every_found = predict(model, parts, masks, device, units=training.queue_units(manifest))
        found = subset(every_found, steps)
        found["what_rank"] = np.where(known, found["what_rank"], 10**6)
        what[path.stem] = what_scores(meta, found)
        if model.shape.use_strategy:
            dropped = subset(predict(model, parts, masks, device, keep_strategy=0.0), steps)
            dropped["what_rank"] = np.where(known, dropped["what_rank"], 10**6)
            what[f"{path.stem}, strategy not shown"] = what_scores(meta, dropped)
            if drawn is None:
                position = list(manifest["inputs"]["categorical"]).index("position")
                drawn = drawn_strategies(parts, position)
            other = subset(predict(model, parts, masks, device, strategies=drawn), steps)
            other["what_rank"] = np.where(known, other["what_rank"], 10**6)
            what[f"{path.stem}, strategy of another player"] = what_scores(meta, other)
        models[path.stem] = {
            "document": document,
            "found": found,
            "every": every_found,
            "model": model.shape,
        }
        del model
        torch.cuda.empty_cache()

    lines = [
        f"Samples `{directory.name}` built {manifest['built_at']}; scored on the {split} "
        f"split: {len(np.unique(match_ids))} games, {len(match_ids)} steps (order view). "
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
        if entry["model"].quantities > 0:
            lines += queue_report(name, entry, meta, training.queue_units(manifest), rounds)
        if entry["model"].queue_slots > 0:
            lines += visits_report(name, entry["every"], every_meta, rounds)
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


def queue_report(
    name: str,
    entry: Mapping[str, Any],
    meta: Mapping[str, np.ndarray],
    units: Sequence[int],
    rounds: int,
) -> list[str]:
    """How many units a factory order queued and repeat, of one model with the factory
    queue's heads, by five minutes of the game, given the player's answers."""
    found = entry["found"]
    quantity = found["orders_quantity"].astype(np.int64)
    repeat = found["orders_repeat"].astype(np.int64)
    labelled = quantity >= 0
    length = quantity.shape[1]
    match_ids = np.repeat(meta["match_id"][:, None], length, axis=1)
    buckets = np.repeat(minute_buckets(meta["frame"])[:, None], length, axis=1)
    table = np.asarray(units, np.float64)
    played = np.where(labelled, table[quantity.clip(min=0)], 0.0)
    shares = np.bincount(quantity[labelled], minlength=len(units)) / max(int(labelled.sum()), 1)
    rate_loss = -np.log(np.clip(shares[quantity.clip(min=0)], 1e-12, None))
    common = int(shares.argmax())
    on_rate = float(repeat[repeat >= 0].mean()) if (repeat >= 0).any() else 0.5
    probability = np.clip(found["repeat_probability"].astype(np.float64), 1e-7, 1 - 1e-7)
    repeat_loss = -(repeat * np.log(probability) + (1 - repeat) * np.log(1 - probability))
    rate = np.clip(on_rate, 1e-7, 1 - 1e-7)
    repeat_rate_loss = -(repeat * np.log(rate) + (1 - repeat) * np.log(1 - rate))

    def scores(where: np.ndarray, right: np.ndarray, loss: np.ndarray) -> Scores:
        return _scores(match_ids[where], right[where], None, loss[where])

    lines = [
        "",
        f"## A factory's queue: `{name}`",
        "",
        f"The {int(labelled.sum())} factory orders with the units they queued, given the "
        "player's answer. Units: the players' mean (each bucket as the units the library "
        "queues for it) and the mean the policy expects. The quantity's bucket and repeat "
        "against the split's rates (the most common bucket, the share on repeat).",
        "",
    ]
    rows = []
    groups = [("all", labelled)] + [
        (f"{low}-{high}", labelled & (buckets == index))
        for index, (low, high) in enumerate(MINUTE_BUCKETS)
    ]
    for label, part in groups:
        if not part.any():
            continue
        on = part & (repeat >= 0)
        policy_quantity = summarize(
            scores(part, found["quantity_top"] == quantity, found["quantity_log_loss"]),
            None,
            rounds,
        )
        rate_quantity = summarize(scores(part, quantity == common, rate_loss), None, rounds)
        policy_repeat = summarize(
            scores(on, (probability > 0.5) == (repeat == 1), repeat_loss),
            None,
            rounds,
        )
        rate_repeat = summarize(
            scores(on, (rate > 0.5) == (repeat == 1), repeat_rate_loss),
            None,
            rounds,
        )
        rows.append(
            [
                label,
                int(part.sum()),
                f"{played[part].mean():.2f}",
                f"{found['quantity_expected'][part].mean():.2f}",
                _percent(policy_quantity.top1, policy_quantity.top1_interval),
                _loss(policy_quantity.log_loss, policy_quantity.log_loss_interval),
                _loss(rate_quantity.log_loss, rate_quantity.log_loss_interval),
                _percent(float(repeat[on].mean())),
                _percent(float(probability[on].mean())),
                _loss(policy_repeat.log_loss, policy_repeat.log_loss_interval),
                _loss(rate_repeat.log_loss, rate_repeat.log_loss_interval),
            ]
        )
    lines += markdown.table(
        [
            "minutes",
            "orders",
            "units: players",
            "policy",
            "bucket: right",
            "log-loss",
            "rate's",
            "repeat: players",
            "policy",
            "log-loss",
            "rate's",
        ],
        rows,
    )
    return lines


#: The bins of the act-now probability the calibration is shown in.
ACT_BINS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def weighted_auc(probability: np.ndarray, truth: np.ndarray, weight: np.ndarray) -> float:
    """The probability that a moment the player came back at ranks above one they did not,
    each moment counted with its weight (ties half)."""
    order = np.argsort(probability, kind="stable")
    probability, truth, weight = probability[order], truth[order], weight[order]
    negatives_below = 0.0
    total = 0.0
    start = 0
    while start < len(probability):
        stop = start
        while stop < len(probability) and probability[stop] == probability[start]:
            stop += 1
        positive = float(weight[start:stop][truth[start:stop] == 1].sum())
        negative = float(weight[start:stop][truth[start:stop] == 0].sum())
        total += positive * (negatives_below + negative / 2)
        negatives_below += negative
        start = stop
    positives = float(weight[truth == 1].sum())
    negatives = float(weight[truth == 0].sum())
    return total / (positives * negatives) if positives and negatives else float("nan")


def visits_report(
    name: str, found: Mapping[str, np.ndarray], meta: Mapping[str, np.ndarray], rounds: int
) -> list[str]:
    """When players come back to a busy factory and what they do there, of one model with
    the factory visits' heads (`reason8.policy.factory_visits`): the act-now probability
    against the players' rate, its calibration and how well it ranks the moments players
    came back at above the others; then whether a visit adds a unit and what it takes off."""
    act = found["act"].astype(np.int64)
    has = act >= 0
    truth = act[has]
    weight = found["act_weight"][has].astype(np.float64)
    probability = np.clip(found["act_probability"][has].astype(np.float64), 1e-7, 1 - 1e-7)
    buckets = minute_buckets(meta["frame"][has])
    rate = float((weight * truth).sum() / weight.sum()) if has.any() else 0.0
    rate_clipped = min(max(rate, 1e-7), 1 - 1e-7)
    loss = -(truth * np.log(probability) + (1 - truth) * np.log(1 - probability))
    rate_loss = -(truth * np.log(rate_clipped) + (1 - truth) * np.log(1 - rate_clipped))
    lines = [
        "",
        f"## Coming back to a busy factory: `{name}`",
        "",
        f"{int(truth.sum())} visits to a busy factory and {int((truth == 0).sum())} kept polls "
        f"without one, standing for {int(weight[truth == 0].sum())} polls: every "
        f"{factory_visits.POLL_FRAMES // 30} s of a factory's busy time. Act now: the share of "
        "polls players came back at, and the policy's mean probability; log-loss per poll "
        "(weighted) against always saying the players' rate; how often a moment players came "
        "back at ranks above one they did not (0.5: no better than chance).",
        "",
    ]
    rows = []
    for label, part in [("all", np.ones(len(truth), bool))] + [
        (f"{low}-{high}", buckets == index) for index, (low, high) in enumerate(MINUTE_BUCKETS)
    ]:
        if not part.any() or weight[part].sum() == 0:
            continue
        w = weight[part]
        rows.append(
            [
                label,
                int(truth[part].sum()),
                int(w[truth[part] == 0].sum()),
                _percent(float((w * truth[part]).sum() / w.sum())),
                _percent(float((w * probability[part]).sum() / w.sum())),
                f"{float((w * loss[part]).sum() / w.sum()):.4f}",
                f"{float((w * rate_loss[part]).sum() / w.sum()):.4f}",
                f"{weighted_auc(probability[part], truth[part], w):.3f}",
            ]
        )
    lines += markdown.table(
        [
            "minutes",
            "visits",
            "polls",
            "act: players",
            "policy",
            "log-loss",
            "rate's",
            "ranking",
        ],
        rows,
    )
    lines += [
        "",
        "### Calibration: polls by the policy's act-now probability",
        "",
    ]
    rows = []
    for low, high in zip(ACT_BINS[:-1], ACT_BINS[1:], strict=True):
        part = (probability >= low) & (probability < high if high < 1 else probability <= high)
        if not part.any():
            continue
        w = weight[part]
        rows.append(
            [
                f"{100 * low:g}-{100 * high:g}%",
                int(w.sum()),
                _percent(float((w * probability[part]).sum() / w.sum())),
                _percent(float((w * truth[part]).sum() / w.sum())),
            ]
        )
    lines += markdown.table(["probability", "polls", "policy", "players"], rows)
    visit = found["adds"].astype(np.int64)
    has_adds = visit >= 0
    if has_adds.any():
        adds = visit[has_adds]
        adds_probability = found["adds_probability"][has_adds].astype(np.float64)
        adds_rate = float(adds.mean())
        right = (adds_probability > 0.5) == (adds == 1)
        summary = summarize(_scores(meta["match_id"][has_adds], right), None, rounds)
        lines += [
            "",
            f"Of {int(has_adds.sum())} visits, players queued a unit at "
            f"{_percent(adds_rate)}; the policy's mean probability "
            f"{_percent(float(adds_probability.mean()))}, right at "
            f"{_percent(summary.top1, summary.top1_interval)} (always adding: "
            f"{_percent(max(adds_rate, 1 - adds_rate))}).",
        ]
    repeat = found["visit_repeat"].astype(np.int64)
    was_on = (found["factory_repeat"] > 0) & (repeat >= 0)
    if was_on.any():
        kept = repeat[was_on]
        kept_probability = found["visit_repeat_probability"][was_on].astype(np.float64)
        right = (kept_probability > 0.5) == (kept == 1)
        summary = summarize(_scores(meta["match_id"][was_on], right), None, rounds)
        kept_rate = float(kept.mean())
        lines += [
            "",
            f"Of {int(was_on.sum())} visits to a factory on repeat, players left it on at "
            f"{_percent(kept_rate)}; the policy's mean probability "
            f"{_percent(float(kept_probability.mean()))}, right at "
            f"{_percent(summary.top1, summary.top1_interval)} (always the more common: "
            f"{_percent(max(kept_rate, 1 - kept_rate))}).",
        ]
    remove = found["remove"].astype(np.int64)
    has_remove = remove >= 0
    if has_remove.any():
        classes = remove[has_remove]
        top = found["remove_top"][has_remove]
        slot_games = np.repeat(meta["match_id"][:, None], remove.shape[1], axis=1)[has_remove]
        policy = summarize(
            _scores(slot_games, top == classes, None, found["remove_log_loss"][has_remove]),
            None,
            rounds,
        )
        shares = np.bincount(classes, minlength=factory_visits.REMOVE_CLASSES) / classes.size
        taken = classes != factory_visits.REMOVE_KEEP
        every_unit = float(shares[factory_visits.REMOVE_ALL])
        kept = float(shares[factory_visits.REMOVE_KEEP])
        takes = float((top[taken] != factory_visits.REMOVE_KEEP).mean()) if taken.any() else 0.0
        lines += [
            "",
            f"Of {int(classes.size)} slots of the queue at those visits, players took units "
            f"off {_percent(float(taken.mean()))} ({_percent(every_unit)} every unit of the "
            f"slot). The policy's class is right at "
            f"{_percent(policy.top1, policy.top1_interval)} (always keeping: "
            f"{_percent(kept)}), log-loss {_loss(policy.log_loss, policy.log_loss_interval)}; "
            f"of the slots players took from, it takes from {_percent(takes)}.",
        ]
    return lines
