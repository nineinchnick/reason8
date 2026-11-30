"""Score army models on held-out games (ADR 0016) against the rules of the army table.

The rows and the measures are those of docs/research/army-baselines.md
(`reason8.context.army_baselines`), so that a model and the rules are scored side by side:

whether to send
    every decision point; the model's probability of the answer "send" against the
    training rates by kind, enemy seen and time (log-loss, AUC), and as decisions
    (precision and recall) at the most likely answer, at a half, at the threshold that
    sends as often as players do and at the one with the best F1 on the split;
which units
    the points whose answer is a send, given that answer: the units the model gives a
    probability above a half, among the own army units it is shown, against every unit
    of the army (mean Jaccard, precision, recall, exact);
where
    the same points with a place: the centre of the most likely cell around the most
    likely anchor, given the answer and the model's own units (and, as a reference, the
    player's units), against the threat's latest event (within 200 and 400 map units);
when to pull back
    the threats with a send in their first minute: the first decision point after the
    send at which the model's answer is "pull back" (the most likely answer, or its
    probability above a threshold), against the training median by kind (within 10 and
    30 s).

Results are broken down by threat kind, the role of the start position, game minute and
skill band; intervals are 95% from resampling whole games, 1,000 times (200 for AUC).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch

from reason8.army import network, samples, training
from reason8.context import army, army_baselines
from reason8.markdown import table

META = (
    "match_id",
    "player_slot",
    "decision_index",
    "threat_index",
    "moment",
    "army_total",
    "every_jaccard",
)
EPSILON = army_baselines.EPSILON
SECOND = army.SECOND
#: The rule a model of whether to send has to beat, and a weaker one.
BASELINE_RULES = {
    "by kind, enemy seen and time": ["moment", "kind", "enemy_bin", "since_bin"],
    "by kind and enemy seen": ["moment", "kind", "enemy_bin"],
}


def predict(
    model: network.ArmyModel, parts: Sequence[Path], device: torch.device, batch: int = 4096
) -> pl.DataFrame:
    """What `model` gives at every sample of `parts`, in their order, one row each."""
    found: dict[str, list[np.ndarray]] = {}

    def keep(name: str, values) -> None:
        if isinstance(values, torch.Tensor):
            values = values.detach().float().cpu().numpy()
        found.setdefault(name, []).append(np.asarray(values))

    generator = np.random.default_rng(0)
    with torch.no_grad(), training.autocast(device):
        for cpu in training.batches(parts, batch, generator, 1, shuffle=False, extra=META):
            for name in (*META, "answer", "command", "has_place", "true_units", "frame"):
                keep(name, cpu[name].numpy())
            data = training.to_device(cpu, device)
            torso, entities = model.encode(data)
            probabilities = torch.softmax(model.what(torso).float(), dim=-1)
            for index, answer in enumerate(samples.ANSWERS):
                keep(f"p_{answer}", probabilities[:, index])
            given = model.given_answer(torso, data["answer"])
            present = data["army_mask"]
            units = model.units(given, entities, data).float()
            chosen = (units > 0) & present
            truth = data["army_chosen"].bool() & present
            shared = (chosen & truth).sum(1).float()
            picked = chosen.sum(1).float()
            true_units = data["true_units"].float()
            union = picked + true_units - shared
            keep("jaccard", torch.where(union > 0, shared / union.clamp(min=1), 1.0))
            keep("precision", torch.where(picked > 0, shared / picked.clamp(min=1), 0.0))
            keep("recall", torch.where(true_units > 0, shared / true_units.clamp(min=1), 0.0))
            keep("picked", picked)
            place = torch.stack([data["place_dx"], data["place_dz"]], dim=-1).float()
            for label, units_given in (("own", chosen.float()), ("player", truth.float())):
                where = model.where(given, data, entities, units_given)
                anchor = where["anchor"].float().argmax(-1)
                cell = model.cell_logits(where["placed"], where["anchor_encodings"], anchor)
                cell = cell.float().argmax(-1)
                at = torch.gather(
                    where["anchor_places"], 1, anchor.view(-1, 1, 1).expand(-1, 1, 2)
                ).squeeze(1)
                point = at + network.cell_offset(cell)
                keep(f"where_{label}", torch.linalg.vector_norm(point - place, dim=-1))
                if label == "own":
                    keep("anchor", anchor)
                    command = model.command(where["placed"]).float().argmax(-1)
            truth_anchor, _ = network.place_labels(
                where["anchor_places"], where["anchor_valid"], place
            )
            keep("anchor_reached", truth_anchor >= 0)
            keep("command_top", command)
            keep("where_threat", torch.linalg.vector_norm(place, dim=-1))
    return pl.DataFrame({name: np.concatenate(values) for name, values in found.items()})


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


def with_interval(match_ids, values, rounds, percent=True, digits=1) -> str:
    values = np.asarray(values, np.float64)
    low, high = interval(match_ids, values, rounds)
    if percent:
        return f"{pct(values.mean(), digits)} ({100 * low:.{digits}f}–{100 * high:.{digits}f})"
    return f"{values.mean():.{digits}f} ({low:.{digits}f}–{high:.{digits}f})"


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


# --- the parts of the report


def decisions_with_rules(table_dir: Path, split: str, found: pl.DataFrame) -> pl.DataFrame:
    """`found` (one row per sample) with the decision table's columns, the baseline rules'
    probabilities of a send and the breakdowns."""
    train = army_baselines.decision_frame(table_dir, "train")
    rows = army_baselines.decision_frame(table_dir, split).with_columns(
        pl.col("player_slot").cast(pl.Int16)
    )
    joined = found.with_columns(pl.col("player_slot").cast(pl.Int16)).join(
        rows.select(
            "match_id",
            "player_slot",
            "decision_index",
            "kind",
            "enemy_bin",
            "since_bin",
            "sent",
            pl.col("moment").alias("moment_name"),
            "since_threat_s",
        ),
        on=["match_id", "player_slot", "decision_index"],
        how="left",
        maintain_order="left",
    )
    if joined["sent"].null_count():
        raise RuntimeError("samples without a decision point in the table")
    joined = joined.with_columns(pl.col("moment_name").alias("moment_rule"))
    for name, keys in BASELINE_RULES.items():
        keys = ["moment_rule" if key == "moment" else key for key in keys]
        fit = train.rename({"moment": "moment_rule"})
        joined = joined.with_columns(
            pl.Series(f"rule|{name}", army_baselines.fitted(fit, joined, keys))
        )
    players = pl.read_parquet(table_dir / "players.parquet")
    return army_baselines.with_breakdowns(joined, players)


def whether(
    rows: pl.DataFrame, rounds: int, lines: list[str], chosen_threshold: float | None = None
) -> dict:
    match_ids = rows["match_id"].to_numpy()
    truth = rows["sent"].to_numpy()
    model = rows["p_send"].to_numpy().astype(np.float64)
    rule_name = next(iter(BASELINE_RULES))
    found = []
    for name, probability in (
        ("model", model),
        *[(f"rule: {rule}", rows[f"rule|{rule}"].to_numpy()) for rule in BASELINE_RULES],
    ):
        loss = binary_log_loss(truth, probability)
        value, low, high = auc_interval(match_ids, truth, probability, max(rounds // 5, 20))
        found.append(
            [
                name,
                with_interval(match_ids, loss, rounds, percent=False, digits=4),
                f"{value:.3f} ({low:.3f}–{high:.3f})",
            ]
        )
    rule = rows[f"rule|{rule_name}"].to_numpy()
    found.append(
        [
            f"model − {rule_name}",
            difference(
                match_ids,
                binary_log_loss(truth, model),
                binary_log_loss(truth, rule),
                rounds,
                percent=False,
                digits=4,
            ),
            "",
        ]
    )
    show(
        lines,
        f"Whether to send: {rows.height:,} decision points, {pct(truth.mean())} sends",
        ["", "log-loss", "AUC"],
        found,
    )
    # as decisions
    answer_probabilities = rows.select([f"p_{answer}" for answer in samples.ANSWERS]).to_numpy()
    top = answer_probabilities.argmax(1) == samples.SEND
    rate_threshold = float(np.quantile(model, 1 - truth.mean()))
    candidates = np.linspace(0.05, 0.95, 91)
    f1 = []
    for threshold in candidates:
        decided = model > threshold
        hit = (decided & truth).sum()
        precision = hit / max(decided.sum(), 1)
        recall = hit / max(truth.sum(), 1)
        f1.append(2 * precision * recall / max(precision + recall, 1e-12))
    best = float(candidates[int(np.argmax(f1))])
    decisions = []
    for name, decided in (
        ("the most likely answer is a send", top),
        ("p > 0.5", model > 0.5),
        (f"p > {rate_threshold:.3f} (sends as often as players)", model > rate_threshold),
        (f"p > {best:.2f} (best F1 on this split)", model > best),
        *(
            [(f"p > {chosen_threshold:.2f} (best F1 on validation)", model > chosen_threshold)]
            if chosen_threshold is not None
            else []
        ),
        ("never (every rule)", np.zeros(truth.size, bool)),
    ):
        hit = decided & truth
        decisions.append(
            [
                name,
                pct(decided.mean()),
                pct((decided == truth).mean()),
                pct(hit.sum() / decided.sum()) if decided.any() else "",
                pct(hit.sum() / max(truth.sum(), 1)),
            ]
        )
    show(
        lines,
        "Whether to send, as decisions",
        ["the model sends when", "sends", "accuracy", "precision", "recall"],
        decisions,
    )
    # every answer
    answers = rows["answer"].to_numpy().astype(np.int64)
    chosen = answer_probabilities[np.arange(answers.size), answers]
    shares = [pct((answers == index).mean()) for index in range(len(samples.ANSWERS))]
    predicted = [pct((answer_probabilities.argmax(1) == i).mean()) for i in range(5)]
    show(
        lines,
        "Every answer: what players did and what the model finds most likely",
        ["", *samples.ANSWERS, "top-1", "log-loss"],
        [
            ["players", *shares, "", ""],
            [
                "model",
                *predicted,
                with_interval(match_ids, answer_probabilities.argmax(1) == answers, rounds),
                f"{-np.log(np.clip(chosen, EPSILON, 1)).mean():.4f}",
            ],
        ],
    )
    return {"rate_threshold": rate_threshold, "best_f1_threshold": best}


def units_and_places(rows: pl.DataFrame, rounds: int, lines: list[str]) -> pl.DataFrame:
    sends = rows.filter((pl.col("answer") == samples.SEND) & (pl.col("true_units") > 0))
    match_ids = sends["match_id"].to_numpy()
    model, every = sends["jaccard"].to_numpy(), sends["every_jaccard"].to_numpy()
    show(
        lines,
        f"Which units: {sends.height:,} sends; a median of "
        f"{sends['true_units'].median():.0f} units sent of {sends['army_total'].median():.0f}, "
        f"the model picks a median of {sends['picked'].median():.0f}",
        ["", "Jaccard", "precision", "recall", "exact"],
        [
            [
                "model",
                with_interval(match_ids, model, rounds),
                pct(sends["precision"].mean()),
                pct(sends["recall"].mean()),
                pct((model >= 0.999).mean()),
            ],
            ["every unit (rule)", with_interval(match_ids, every, rounds), "", "", ""],
            ["model − every unit", difference(match_ids, model, every, rounds), "", "", ""],
        ],
    )
    placed = sends.filter(pl.col("has_place") > 0)
    match_ids = placed["match_id"].to_numpy()
    found = []
    for name, column in (
        ("model, its own units", "where_own"),
        ("model, the player's units", "where_player"),
        ("the threat's latest event (rule)", "where_threat"),
    ):
        distance = placed[column].to_numpy()
        found.append(
            [
                name,
                with_interval(match_ids, distance <= army.AT / 2, rounds),
                with_interval(match_ids, distance <= army.AT, rounds),
                f"{np.median(distance):.0f}",
            ]
        )
    own = placed["where_own"].to_numpy()
    rule = placed["where_threat"].to_numpy()
    found.append(
        [
            "model, its own units − rule",
            difference(match_ids, own <= army.AT / 2, rule <= army.AT / 2, rounds),
            difference(match_ids, own <= army.AT, rule <= army.AT, rounds),
            "",
        ]
    )
    show(
        lines,
        f"Where: {placed.height:,} sends with a place; "
        f"{pct(placed['anchor_reached'].mean())} within a grid of an anchor",
        ["", f"within {army.AT // 2}", f"within {army.AT}", "median distance"],
        found,
    )
    moved = rows.filter(pl.col("answer").is_in(list(samples.MOVING)) & (pl.col("command") >= 0))
    by_answer = []
    for index in samples.MOVING:
        part = moved.filter(pl.col("answer") == index)
        attack = (part["command"] == 1).mean()
        by_answer.append(
            [
                samples.ANSWERS[index],
                f"{part.height:,}",
                pct(attack),
                pct((part["command_top"] == part["command"]).mean()),
                pct(max(attack, 1 - attack)),
            ]
        )
    show(
        lines,
        "The command, given the answer",
        ["answer", "steps", "attack-moves", "model right", "the more common one"],
        by_answer,
    )
    return sends


def pull_back_threats(table_dir: Path, split: str, rows: pl.DataFrame) -> pl.DataFrame:
    """The threats of `army_baselines.pull_back` of the games of `rows`, with the rules'
    guesses (the medians fitted on the training split)."""
    _, medians = army_baselines.pull_back(table_dir, "train")
    threats, _ = army_baselines.pull_back(table_dir, split, medians)
    return threats.filter(pl.col("match_id").is_in(rows["match_id"].unique().implode()))


def threshold_name(threshold: float, chosen_here: bool) -> str:
    return f"model: p > {threshold:.2f}" + (" (best on this split)" if chosen_here else "")


def pull_back(
    threats: pl.DataFrame, rows: pl.DataFrame, threshold: float | None, chosen_here: bool = False
) -> pl.DataFrame:
    """`threats` (`pull_back_threats`) with the model's guesses: the time from the first
    send to the first later decision point whose answer is a pull back. ``reachable``
    marks the threats whose pull back, if any, comes before the end of the 5 s after the
    threat's last decision point: the model is consulted only while a threat is open, so
    it cannot pull back later than that, while the truth and the rules can."""
    limit = army.PULL_BACK_WITHIN / SECOND
    points = rows.filter(pl.col("moment") == 1).select(
        "match_id",
        pl.col("player_slot").cast(pl.Int16),
        "threat_index",
        "frame",
        "p_pull_back",
        (
            pl.concat_list([f"p_{a}" for a in samples.ANSWERS]).list.arg_max() == samples.PULL_BACK
        ).alias("top_pull_back"),
    )
    keyed = threats.with_columns(
        pl.col("player_slot").cast(pl.Int16),
        (pl.col("frame") + pl.col("first_send_s") * SECOND).cast(pl.Int64).alias("send_frame"),
    ).with_row_index("_threat")
    joined = keyed.select("_threat", "match_id", "player_slot", "threat_index", "send_frame").join(
        points, on=["match_id", "player_slot", "threat_index"]
    )
    last = joined.group_by("_threat").agg(pl.col("frame").max().alias("last_point"))
    keyed = keyed.join(last, on="_threat", how="left").sort("_threat")
    keyed = keyed.with_columns(
        (
            (pl.col("truth") >= limit)
            | (
                pl.col("send_frame") + pl.col("truth") * SECOND
                <= pl.col("last_point") + army.DECISION_STEP
            ).fill_null(False)
        ).alias("reachable")
    )
    # a point sees the send when its state (the frame before it) does
    joined = joined.filter(pl.col("frame") - 1 >= pl.col("send_frame"))
    guesses = {}
    rules = {"model: most likely answer": pl.col("top_pull_back")}
    if threshold is not None:
        rules[threshold_name(threshold, chosen_here)] = pl.col("p_pull_back") > threshold
    for name, rule in rules.items():
        first = (
            joined.filter(rule)
            .group_by("_threat")
            .agg(((pl.col("frame") - pl.col("send_frame")).min() / SECOND + 2.5).alias("guess"))
        )
        guesses[name] = (
            keyed.select("_threat")
            .join(first, on="_threat", how="left")
            .sort("_threat")["guess"]
            .fill_null(limit)
            .clip(upper_bound=limit)
        )
    return keyed.with_columns(
        *[pl.Series(f"guess|{name}", values) for name, values in guesses.items()]
    ).drop("_threat")


def best_pull_back_threshold(threats: pl.DataFrame, rows: pl.DataFrame) -> float:
    """The threshold on the probability of a pull back with the most guesses within 10 s."""
    best, best_share = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.6, 12):
        found = pull_back(threats, rows, float(threshold))
        column = f"guess|{threshold_name(float(threshold), False)}"
        share = float(((found[column] - found["truth"]).abs() <= 10).mean())
        if share > best_share:
            best, best_share = float(threshold), share
    return best


def show_pull_back(
    threats: pl.DataFrame, rounds: int, lines: list[str], title: str | None = None
) -> None:
    limit = army.PULL_BACK_WITHIN / SECOND
    match_ids = threats["match_id"].to_numpy()
    truth = threats["truth"].to_numpy()
    found = []
    columns = [c for c in threats.columns if c.startswith("guess|")]
    for column in columns:
        guess = threats[column].to_numpy()
        error = np.abs(guess - truth)
        found.append(
            [
                column.split("|")[1],
                with_interval(match_ids, error <= 10, rounds),
                with_interval(match_ids, error <= 30, rounds),
                f"{np.median(error):.1f}",
                pct(((guess < limit) == (truth < limit)).mean()),
            ]
        )
    show(
        lines,
        title or f"When to pull back: {threats.height:,} threats with a send in their first minute",
        ["rule", "within 10 s", "within 30 s", "median error (s)", "pulled back or not"],
        found,
    )


def breakdowns(
    rows: pl.DataFrame, sends: pl.DataFrame, threats: pl.DataFrame, lines: list[str]
) -> None:
    def per(frame: pl.DataFrame, values: list[tuple[str, pl.Expr]], title: str) -> None:
        found = []
        for column, name in (
            ("kind", "threat kind"),
            ("role", "role"),
            ("minute", "minute"),
            ("skill_band", "skill band"),
        ):
            part = (
                frame.group_by(column)
                .agg(pl.len().alias("n"), *[expr.alias(label) for label, expr in values])
                .drop_nulls(column)
                .sort(column)
            )
            for row in part.iter_rows():
                found.append([name, row[0], f"{row[1]:,}", *[f"{v:.3f}" for v in row[2:]]])
        show(lines, title, ["by", "value", "rows", *[label for label, _ in values]], found)

    truth = pl.col("sent")

    def loss(column: str) -> pl.Expr:
        p = pl.col(column).clip(EPSILON, 1 - EPSILON)
        return -(pl.when(truth).then(p.log()).otherwise((1 - p).log())).mean()

    rule = f"rule|{next(iter(BASELINE_RULES))}"
    per(
        rows,
        [("sends", truth.mean()), ("log-loss: model", loss("p_send")), ("rule", loss(rule))],
        "Whether to send, by kind, role, minute and skill: log-loss",
    )
    placed = sends.filter(pl.col("has_place") > 0)
    per(
        sends,
        [
            ("Jaccard: model", pl.col("jaccard").mean()),
            ("every unit", pl.col("every_jaccard").mean()),
        ],
        "Which units: mean Jaccard",
    )
    per(
        placed,
        [
            ("within 400: model", (pl.col("where_own") <= army.AT).mean()),
            ("latest event", (pl.col("where_threat") <= army.AT).mean()),
        ],
        "Where: within 400",
    )
    columns = [c for c in threats.columns if c.startswith("guess|model")]
    per(
        threats,
        [
            *[
                (c.split("|")[1], ((pl.col(c) - pl.col("truth")).abs() <= 10).mean())
                for c in columns
            ],
            (
                "training median",
                ((pl.col("guess|training median by kind") - pl.col("truth")).abs() <= 10).mean(),
            ),
        ],
        "When to pull back: within 10 s",
    )


def score(
    samples_dir: Path,
    table_dir: Path,
    models: Sequence[Path],
    split: str,
    rounds: int = 1000,
    send_threshold: float | None = None,
    pull_back_threshold: float | None = None,
) -> str:
    """The report of every model in `models` on `split`; with more than one, the paired
    differences of each from the first (`against_first`)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = samples.parts_of(samples_dir, split)
    players = pl.read_parquet(table_dir / "players.parquet")
    lines: list[str] = [f"{split} split of {samples_dir.name}."]
    scored: list[tuple[str, pl.DataFrame, pl.DataFrame, pl.DataFrame]] = []
    for path in models:
        model, document = training.load(path, device)
        found = predict(model, parts, device)
        rows = decisions_with_rules(table_dir, split, found)
        training_info = document["training"]
        lines += [
            "",
            f"## {path.stem}",
            "",
            f"{training_info['weights']:,} weights, {training_info['multiply_adds']:,} "
            f"multiply-adds a decision, trained {training_info['minutes']:.0f} min.",
        ]
        thresholds = whether(rows, rounds, lines, send_threshold)
        sends = units_and_places(rows, rounds, lines)
        threshold = pull_back_threshold
        pulled = pull_back_threats(table_dir, split, rows)
        if threshold is None:
            threshold = best_pull_back_threshold(pulled, rows)
        threats = pull_back(pulled, rows, threshold, chosen_here=pull_back_threshold is None)
        threats = army_baselines.with_breakdowns(threats, players)
        show_pull_back(threats, rounds, lines)
        reachable = threats.filter("reachable")
        show_pull_back(
            reachable,
            rounds,
            lines,
            f"When to pull back, the {reachable.height:,} threats "
            f"({pct(reachable.height / max(threats.height, 1))}) whose pull back the model "
            "can reach: none, or before the 5 s after the threat's last decision point",
        )
        breakdowns(rows, sends, threats, lines)
        scored.append((path.stem, rows, sends, threats))
        lines += [
            "",
            f"Thresholds: send {thresholds['rate_threshold']:.3f} (the players' rate), "
            f"{thresholds['best_f1_threshold']:.2f} (best F1); pull back {threshold:.2f}.",
        ]
    if len(scored) > 1:
        against_first(scored, rounds, lines)
    return "\n".join(lines) + "\n"


def against_first(
    scored: Sequence[tuple[str, pl.DataFrame, pl.DataFrame, pl.DataFrame]],
    rounds: int,
    lines: list[str],
) -> None:
    """Each model's scores less the first model's, on the same rows, with intervals from
    resampling whole games: the log-loss of a send, the Jaccard of the units, sends placed
    within 400, and pull backs within 10 s at the model's threshold."""
    first_name, first_rows, first_sends, first_threats = scored[0]

    def pulled_within(threats: pl.DataFrame) -> np.ndarray:
        column = next(c for c in threats.columns if c.startswith("guess|model: p >"))
        return ((threats[column] - threats["truth"]).abs() <= 10).to_numpy()

    truth = first_rows["sent"].to_numpy()
    reference = {
        "log-loss": binary_log_loss(truth, first_rows["p_send"].to_numpy()),
        "Jaccard": first_sends["jaccard"].to_numpy(),
        "within 400": first_sends.filter(pl.col("has_place") > 0)["where_own"].to_numpy()
        <= army.AT,
        "pull back within 10 s": pulled_within(first_threats),
    }
    match_ids = {
        "log-loss": first_rows["match_id"].to_numpy(),
        "Jaccard": first_sends["match_id"].to_numpy(),
        "within 400": first_sends.filter(pl.col("has_place") > 0)["match_id"].to_numpy(),
        "pull back within 10 s": first_threats["match_id"].to_numpy(),
    }
    found = []
    for name, rows, sends, threats in scored[1:]:
        values = {
            "log-loss": binary_log_loss(rows["sent"].to_numpy(), rows["p_send"].to_numpy()),
            "Jaccard": sends["jaccard"].to_numpy(),
            "within 400": sends.filter(pl.col("has_place") > 0)["where_own"].to_numpy() <= army.AT,
            "pull back within 10 s": pulled_within(threats),
        }
        row = [name]
        for measure, value in values.items():
            percent = measure != "log-loss"
            row.append(
                difference(
                    match_ids[measure],
                    value,
                    reference[measure],
                    rounds,
                    percent=percent,
                    digits=1 if percent else 4,
                )
            )
        found.append(row)
    show(
        lines,
        f"Against {first_name}: each model less it, on the same rows",
        ["model", *reference],
        found,
    )
