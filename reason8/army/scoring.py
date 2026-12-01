"""Score army models on held-out games (ADR 0016), against simple rules fitted on the
training split.

Every sample is one gesture of a moment, or the "nothing more" after the last
(`reason8.army.samples`). The measures, each with a 95% interval from resampling whole
games:

whether to answer
    the first gesture of every moment: the model's probability that the player answers at
    all (sends, pulls back or moves in place) and of each answer, against the training
    rates by the kinds of the open threats and how many there are (log-loss, AUC);
whether to go on
    the samples after a gesture: the probability of nothing more, against the training
    rate by how many gestures came before;
which threat
    the gestures at moments with more than one open threat, given the answer: the most
    likely threat against the most recent and the one nearest the base;
which units
    every gesture with units, given the answer and the threat: the units above a half
    against every unit no earlier gesture took (Jaccard, precision, recall);
where
    every gesture with a place: the centre of the most likely cell around the most likely
    anchor, given the answer, the threat and the model's own units, against the threat's
    latest event (within 200 and 400 map units).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch

from reason8.army import network, samples, training
from reason8.context import army_baselines
from reason8.markdown import table

META = ("match_id", "player_slot", "decision_index", "position", "every_jaccard", "army_total")
EPSILON = army_baselines.EPSILON
NONE = samples.NONE
MOVING = list(samples.MOVING)


# --- intervals over games


def _draws(match_ids: np.ndarray, rounds: int, seed: int = 0):
    games, game_of_row = np.unique(match_ids, return_inverse=True)
    draws = np.random.default_rng(seed).multinomial(
        len(games), np.full(len(games), 1 / len(games)), size=rounds
    )
    return games, game_of_row, draws


def interval(match_ids: np.ndarray, values: np.ndarray, rounds: int) -> tuple[float, float]:
    """95% interval of the mean of `values` from resampling whole games."""
    if values.size == 0:
        return math.nan, math.nan
    games, game_of_row, draws = _draws(match_ids, rounds)
    sums = np.bincount(game_of_row, weights=values.astype(np.float64), minlength=len(games))
    counts = np.bincount(game_of_row, minlength=len(games)).astype(np.float64)
    means = np.sort((draws @ sums) / np.maximum(draws @ counts, 1))
    return float(means[int(0.025 * rounds)]), float(means[int(0.975 * rounds) - 1])


def weighted_auc(truth: np.ndarray, score_rank: np.ndarray, weight: np.ndarray, ranks: int):
    """The AUC with every row weighted, ties counted half; `score_rank` the index of each
    row's score among the `ranks` distinct scores, in increasing order."""
    positive = np.bincount(score_rank, weights=weight * truth, minlength=ranks)
    negative = np.bincount(score_rank, weights=weight * ~truth, minlength=ranks)
    below = np.cumsum(negative) - negative
    total = positive.sum() * negative.sum()
    return float((positive * (below + 0.5 * negative)).sum() / total) if total else math.nan


def auc_interval(match_ids, truth, score, rounds: int) -> tuple[float, float, float]:
    _, score_rank = np.unique(score, return_inverse=True)
    ranks = int(score_rank.max()) + 1
    games, game_of_row, draws = _draws(match_ids, rounds)
    found = [
        weighted_auc(truth, score_rank, draw[game_of_row].astype(np.float64), ranks)
        for draw in draws
    ]
    found.sort()
    value = weighted_auc(truth, score_rank, np.ones(truth.size), ranks)
    return value, found[int(0.025 * rounds)], found[int(0.975 * rounds) - 1]


def pct(value: float, digits: int = 1) -> str:
    return army_baselines.pct(value, digits)


def difference(match_ids, first, second, rounds, percent=True, digits=1) -> str:
    values = np.asarray(first, np.float64) - np.asarray(second, np.float64)
    low, high = interval(match_ids, values, rounds)
    scale = 100 if percent else 1
    mean, low, high = scale * values.mean(), scale * low, scale * high
    return f"{mean:+.{digits}f} ({low:+.{digits}f} to {high:+.{digits}f})"


def binary_log_loss(truth: np.ndarray, probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, EPSILON, 1 - EPSILON)
    return -np.where(truth, np.log(p), np.log(1 - p))


def show(lines: list[str], title: str, header: list[str], rows: list[list]) -> None:
    lines += ["", f"### {title}", ""]
    lines += table(header, [[str(cell) for cell in row] for row in rows])


# --- the report


def sample_rows(parts: Sequence[Path]) -> pl.DataFrame:
    """One row per sample of `parts`: its game, moment and position, the answer and the
    threat it answers, how many threats were open and the kinds among them, and the
    places of the threats against the base."""
    frames = []
    for part in parts:
        offset = np.load(part / "threats_offset.npy").astype(np.int64)
        kinds = np.load(part / "threats_kinds.npy")
        dx = np.load(part / "threats_dx.npy").astype(np.float64)
        dz = np.load(part / "threats_dz.npy").astype(np.float64)
        base_dx = np.load(part / "base_dx.npy").astype(np.float64)
        base_dz = np.load(part / "base_dz.npy").astype(np.float64)
        count = np.diff(offset)
        has = count > 0
        union = np.zeros(count.size, np.int64)
        nearest_base = np.zeros(count.size, np.int64)
        if has.any():
            union[has] = np.bitwise_or.reduceat(kinds.astype(np.int64), offset[:-1][has])
            sample = np.repeat(np.arange(count.size), count)
            distance = np.hypot(dx - base_dx[sample], dz - base_dz[sample])
            # each sample's nearest threat: the first of its smallest distances
            order = np.lexsort((np.arange(distance.size), distance, sample))
            first = np.r_[True, sample[order][1:] != sample[order][:-1]]
            chosen = sample[order][first]
            nearest_base[chosen] = order[first] - offset[chosen]
        frames.append(
            pl.DataFrame(
                {
                    **{
                        name: np.load(part / f"{name}.npy")
                        for name in ("match_id", "decision_index", "position", "answer")
                    },
                    "player_slot": np.load(part / "player_slot.npy").astype(np.int16),
                    "threat_label": np.load(part / "threat_label.npy").astype(np.int16),
                    "threats": count.astype(np.int16),
                    "kinds": union,
                    "nearest_base": nearest_base,
                }
            )
        )
    return pl.concat(frames).with_columns(
        pl.col("threats").clip(upper_bound=3).alias("threats_bin"),
        pl.col("answer").is_in(MOVING).alias("answers"),
    )


def predict(model: network.ArmyModel, parts: Sequence[Path], device: torch.device) -> pl.DataFrame:
    """What `model` gives at every sample of `parts`: the answer's probabilities; given the
    player's answer, the threat's; given that threat too, the units and the place."""
    found: dict[str, list[np.ndarray]] = {}

    def keep(name: str, values) -> None:
        if isinstance(values, torch.Tensor):
            values = values.detach().float().cpu().numpy()
        found.setdefault(name, []).append(np.asarray(values))

    generator = np.random.default_rng(0)
    with torch.no_grad(), training.autocast(device):
        for cpu in training.batches(parts, 4096, generator, 1, shuffle=False, extra=META):
            for name in (*META, "answer", "threat_label", "has_place", "true_units"):
                keep(name, cpu[name].numpy())
            data = training.to_device(cpu, device)
            torso, entities = model.encode(data)
            probabilities = torch.softmax(model.what(torso).float(), dim=-1)
            for index, answer in enumerate(samples.ANSWERS):
                keep(f"p_{answer}", probabilities[:, index])
            given = model.given_answer(torso, data["answer"])
            threat_logits = model.threats(given, entities, data).float()
            keep("threat_top", threat_logits.argmax(-1))
            keep(
                "p_threat",
                torch.gather(
                    torch.softmax(threat_logits, -1),
                    1,
                    data["threat_label"].long().clamp(min=0)[:, None],
                ).squeeze(1),
            )
            label = data["threat_label"]
            threat_place = model.threat_place(data, label)
            given = model.given_threat_state(given, entities, label)
            present = data["army_mask"] & (data["army_given"] == 0)
            chosen = (model.units(given, entities, data, threat_place).float() > 0) & present
            truth = data["army_chosen"].bool() & present
            shared = (chosen & truth).sum(1).float()
            picked = chosen.sum(1).float()
            true_units = data["true_units"].float()
            union = picked + true_units - shared
            keep("jaccard", torch.where(union > 0, shared / union.clamp(min=1), 1.0))
            keep("precision", torch.where(picked > 0, shared / picked.clamp(min=1), 0.0))
            keep("recall", torch.where(true_units > 0, shared / true_units.clamp(min=1), 0.0))
            place = torch.stack([data["place_dx"], data["place_dz"]], dim=-1).float()
            where = model.where(given, data, entities, chosen.float(), threat_place)
            anchor = where["anchor"].float().argmax(-1)
            cell = model.cell_logits(where["placed"], where["anchor_encodings"], anchor)
            at = torch.gather(
                where["anchor_places"], 1, anchor.view(-1, 1, 1).expand(-1, 1, 2)
            ).squeeze(1)
            point = at + network.cell_offset(cell.float().argmax(-1))
            keep("where_model", torch.linalg.vector_norm(point - place, dim=-1))
            keep("where_threat", torch.linalg.vector_norm(place - threat_place, dim=-1))
    return pl.DataFrame({name: np.concatenate(values) for name, values in found.items()})


def score(
    samples_dir: Path,
    models: Sequence[Path],
    split: str,
    rounds: int = 1000,
    log=print,
) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = sample_rows(samples.parts_of(samples_dir, "train"))
    parts = samples.parts_of(samples_dir, split)
    rows = sample_rows(parts)
    first = train.filter(pl.col("position") == 0)
    lines = [f"# Army models answering all open threats together, {split} split", ""]
    lines.append(
        f"{rows['match_id'].n_unique()} games, {rows.filter(pl.col('position') == 0).height} "
        f"moments, {rows.height} samples; rules fitted on {first.height} training moments."
    )
    keys = ["kinds", "threats_bin"]
    answer_rates = first.group_by(keys).agg(
        *[
            (pl.col("answer") == index).mean().alias(f"rate_{name}")
            for index, name in enumerate(samples.ANSWERS)
        ]
    )
    overall = {
        name: float((first["answer"] == index).mean()) for index, name in enumerate(samples.ANSWERS)
    }
    stop_rates = (
        train.filter(pl.col("position") > 0)
        .group_by("position")
        .agg((pl.col("answer") == NONE).mean().alias("rate_stop"))
    )
    for model_path in models:
        model, _ = training.load(model_path, device)
        found = predict(model, parts, device).with_columns(
            pl.col("player_slot").cast(pl.Int16), pl.col("position").cast(pl.Int8)
        )
        joined = pl.concat(
            [found, rows.select("threats", "threats_bin", "kinds", "nearest_base")],
            how="horizontal",
        )
        joined = joined.join(answer_rates, on=keys, how="left").with_columns(
            *[pl.col(f"rate_{name}").fill_null(overall[name]) for name in samples.ANSWERS]
        )
        joined = joined.join(stop_rates, on="position", how="left")
        model_lines = [f"## {model_path.stem}", ""]
        # whether to answer, at the first gesture
        at_first = joined.filter(pl.col("position") == 0)
        ids = at_first["match_id"].to_numpy()
        truth = at_first["answer"].is_in(MOVING).to_numpy()
        p_model = (
            1 - at_first[f"p_{samples.ANSWERS[NONE]}"].to_numpy() - at_first["p_other"].to_numpy()
        )
        p_rule = (
            1
            - at_first[f"rate_{samples.ANSWERS[NONE]}"].to_numpy()
            - at_first["rate_other"].to_numpy()
        )
        answer = at_first["answer"].to_numpy()
        five_model = np.stack([at_first[f"p_{name}"].to_numpy() for name in samples.ANSWERS], 1)
        five_rule = np.stack([at_first[f"rate_{name}"].to_numpy() for name in samples.ANSWERS], 1)
        loss_model = -np.log(np.clip(five_model[np.arange(answer.size), answer], 1e-7, 1))
        loss_rule = -np.log(np.clip(five_rule[np.arange(answer.size), answer], 1e-7, 1))
        binary_model, binary_rule = binary_log_loss(truth, p_model), binary_log_loss(truth, p_rule)
        rows_out = []
        for name, binary, five, probability in (
            ("model", binary_model, loss_model, p_model),
            ("rates by the kinds open and their number", binary_rule, loss_rule, p_rule),
        ):
            auc = auc_interval(ids, truth, probability, min(rounds, 200))
            rows_out.append(
                [
                    name,
                    _value(ids, binary, rounds),
                    f"{auc[0]:.3f} ({auc[1]:.3f}–{auc[2]:.3f})",
                    _value(ids, five, rounds),
                ]
            )
        show(
            model_lines,
            f"Whether to answer: the first gesture of {at_first.height} moments, "
            f"{pct(truth.mean())} answered",
            ["model or rule", "answers: log-loss", "answers: AUC", "which answer: log-loss (nats)"],
            rows_out,
        )
        model_lines += [
            "",
            "Model less rule, answers: "
            + difference(ids, binary_model, binary_rule, rounds, percent=False, digits=4)
            + "; which answer: "
            + difference(ids, loss_model, loss_rule, rounds, percent=False, digits=4),
        ]
        top = five_model[:, [*MOVING, NONE]].argmax(1)
        top_answer = np.array([*MOVING, NONE])[top]
        model_lines += [
            "",
            f"Its most likely answer is the player's at {pct((top_answer == answer).mean())} of "
            f"the moments, an answer at {pct((top_answer != NONE).mean())} (players: "
            f"{pct(truth.mean())}).",
        ]
        # whether to go on after a gesture
        after = joined.filter(pl.col("position") > 0)
        if after.height:
            ids = after["match_id"].to_numpy()
            stop = (after["answer"] == NONE).to_numpy()
            model_loss = binary_log_loss(stop, after[f"p_{samples.ANSWERS[NONE]}"].to_numpy())
            rule_loss = binary_log_loss(stop, after["rate_stop"].fill_null(0.8).to_numpy())
            show(
                model_lines,
                f"Whether to go on: {after.height} samples after a gesture, "
                f"{pct(stop.mean())} nothing more",
                ["model or rule", "log-loss"],
                [
                    ["model", _value(ids, model_loss, rounds)],
                    ["rate by gestures before", _value(ids, rule_loss, rounds)],
                ],
            )
        # which threat
        gestures = joined.filter(pl.col("answer").is_in(MOVING) & (pl.col("threat_label") >= 0))
        several = gestures.filter(pl.col("threats") > 1)
        if several.height:
            ids = several["match_id"].to_numpy()
            label = several["threat_label"].to_numpy()
            show(
                model_lines,
                f"Which threat: {several.height} gestures at moments with more than one "
                "open threat",
                ["model or rule", "right", "log-loss"],
                [
                    [
                        "model",
                        _share(ids, several["threat_top"].to_numpy() == label, rounds),
                        _value(
                            ids, -np.log(np.clip(several["p_threat"].to_numpy(), 1e-7, 1)), rounds
                        ),
                    ],
                    ["the most recent", _share(ids, label == 0, rounds), ""],
                    [
                        "the nearest the base",
                        _share(ids, several["nearest_base"].to_numpy() == label, rounds),
                        "",
                    ],
                ],
            )
        # which units and where
        with_units = gestures.filter(pl.col("true_units") > 0)
        ids = with_units["match_id"].to_numpy()
        show(
            model_lines,
            f"Which units: {with_units.height} gestures, given the answer and the threat",
            ["model or rule", "Jaccard", "precision", "recall"],
            [
                [
                    "model",
                    _share(ids, with_units["jaccard"].to_numpy(), rounds),
                    pct(with_units["precision"].mean()),
                    pct(with_units["recall"].mean()),
                ],
                [
                    "every unit no earlier gesture took",
                    _share(
                        ids, with_units["every_jaccard"].fill_nan(0).fill_null(0).to_numpy(), rounds
                    ),
                    "",
                    "",
                ],
            ],
        )
        placed = gestures.filter(pl.col("has_place") > 0)
        ids = placed["match_id"].to_numpy()
        model_where = placed["where_model"].to_numpy()
        rule_where = placed["where_threat"].to_numpy()
        show(
            model_lines,
            f"Where: {placed.height} gestures with a place",
            ["model or rule", "within 200", "within 400", "median distance"],
            [
                [
                    "model, its own units",
                    _share(ids, model_where <= 200, rounds),
                    _share(ids, model_where <= 400, rounds),
                    f"{np.median(model_where):.0f}",
                ],
                [
                    "the threat's latest event",
                    _share(ids, rule_where <= 200, rounds),
                    _share(ids, rule_where <= 400, rounds),
                    f"{np.median(rule_where):.0f}",
                ],
            ],
        )
        lines += ["", *model_lines]
        log(f"{model_path.stem} scored")
    return "\n".join(lines)


def _value(ids: np.ndarray, values: np.ndarray, rounds: int) -> str:
    low, high = interval(ids, values, rounds)
    return f"{values.mean():.4f} ({low:.4f}–{high:.4f})"


def _share(ids: np.ndarray, values: np.ndarray, rounds: int) -> str:
    values = np.asarray(values, np.float64)
    low, high = interval(ids, values, rounds)
    return f"{pct(values.mean())} ({100 * low:.1f}–{100 * high:.1f})"
