"""How much of the outcome of a fight (`reason8.army.outcomes`) can be told at a moment,
and how much of it goes with the answer the player gave.

Every moment of the army model's samples (`reason8.army.samples`, the first sample of each
moment) becomes one row of numbers:

the state
    what the model is shown, summed up for trees (`state_features`): the moment, the open
    threats (the most recent, and the largest of each number among them), the team's
    economy, build power and skill, and each group of entities as counts, metal, distances
    and health, the own army and the enemy also by class.
the answer
    what the player did at the moment (`answer_features`): the kind of the first gesture,
    how many gestures of each kind, how many units and how much metal they took, and where
    the first pointed.

Gradient-boosted trees are fitted on training games to the outcome from the state alone
and from the state with the answer, and scored on test games: the variance they explain of
the exchange and of the net metal, and the AUC of telling a fight won, or lost, from the
rest. The gap between the two says how much the answer tells of the outcome beyond the
state. `comparison` then sets the moments a player answered beside those left alone in
states alike (by the outcome the state predicts, by how likely the state makes an answer,
and by the threat's kind and the armies near it). It is what players did, not a trial: see
docs/research/army-outcomes.md for what confounds it.
"""

from __future__ import annotations

import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.analysis import unit_classes as classes
from reason8.army import outcomes, samples
from reason8.context.army_loader import THREAT_KINDS
from reason8.markdown import table

KEY = ("match_id", "player_slot", "decision_index")
#: Entities within this distance of the most recent threat are near it.
NEAR = outcomes.AROUND
MINUTE = 60 * samples.SECOND
#: The outcomes scored: whose losses count, and until when (`reason8.army.outcomes`).
VIEWS = {
    "side, until the threats close": ("lost_side", ""),
    "player, until the threats close": ("lost", ""),
    "side, 60 s after": ("lost_side", outcomes.AFTER),
    "player, 60 s after": ("lost", outcomes.AFTER),
}
MAIN_VIEW = next(iter(VIEWS))
ANSWER_NAMES = ("send", "pull back", "in place", "other order", "none")
#: Strata of the comparison of answered moments with those left alone.
STRATA = 20
ROUNDS = 500
#: The trees: few enough rounds to fit dozens of models, stopped early on validation games.
TREES = {
    "n_estimators": 300,
    "learning_rate": 0.15,
    "max_depth": 6,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "max_bin": 64,
    "tree_method": "hist",
    "early_stopping_rounds": 15,
}


# --- features


def _owner(offset: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(offset.size - 1), np.diff(offset))


class _Group:
    """One group of entities of a chunk of samples, for sums per sample."""

    def __init__(self, part: Path, group: str) -> None:
        self.part, self.group = part, group
        self.offset = np.load(part / f"{group}_offset.npy").astype(np.int64)
        self.count = self.offset.size - 1
        self.owner = _owner(self.offset)

    def field(self, name: str) -> np.ndarray:
        return np.load(self.part / f"{self.group}_{name}.npy")

    def distance(self) -> np.ndarray:
        return np.hypot(self.field("dx").astype(np.float32), self.field("dz").astype(np.float32))

    def total(self, values: np.ndarray | None = None, where: np.ndarray | None = None):
        owner = self.owner if where is None else self.owner[where]
        if values is not None and where is not None:
            values = values[where]
        return np.bincount(owner, values, self.count).astype(np.float32)

    def mean(self, values: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
        count = self.total(where=where)
        return np.where(count > 0, self.total(values, where) / np.maximum(count, 1), np.nan)

    def least(self, values: np.ndarray) -> np.ndarray:
        found = np.full(self.count, np.inf, np.float32)
        np.minimum.at(found, self.owner, values)
        return np.where(np.isfinite(found), found, np.nan)

    def most(self, values: np.ndarray) -> np.ndarray:
        found = np.full(self.count, -np.inf, np.float32)
        np.maximum.at(found, self.owner, values)
        return np.where(np.isfinite(found), found, np.nan)


def type_metal(inputs: dict[str, Any], army_dir: Path) -> np.ndarray:
    """The metal cost of each unit type of the samples; 0 for a type without one (a radar
    blip) and, at the end, for a type beyond them."""
    cost = dict(
        pl.read_parquet(army_dir / "unit_classes.parquet").select("unit_def", "metal").iter_rows()
    )
    found = [float(cost.get(name) or 0.0) for name in inputs["unit_types"]]
    return np.nan_to_num(np.array([*found, 0.0, 0.0], np.float32))


def _metal(types: np.ndarray, metal: np.ndarray) -> np.ndarray:
    return metal[np.clip(types, 0, metal.size - 1)]


def _health(values: np.ndarray) -> np.ndarray:
    return np.where(values == samples.HEALTH_UNKNOWN, np.nan, values).astype(np.float32)


def state_features(
    part: Path, inputs: dict[str, Any], metal: np.ndarray
) -> tuple[list[str], np.ndarray]:
    """The state of every sample of the chunk `part` as numbers for trees (module docs):
    their names, and one row per sample."""
    names: list[str] = []
    columns: list[np.ndarray] = []

    def add(name: str, values: np.ndarray) -> None:
        names.append(name)
        columns.append(np.asarray(values, np.float32))

    def fixed(name: str) -> np.ndarray:
        return np.load(part / f"{name}.npy")

    moment = fixed("threat").astype(np.float32)
    for index, name in enumerate(samples.MOMENT_FEATURES[1:], start=1):
        add(name, moment[:, index])
    add("minute", fixed("frame") / MINUTE)
    add("base_distance", np.hypot(fixed("base_dx").astype(np.float32), fixed("base_dz")))
    add("army_total", fixed("army_total"))
    add("vector_age", fixed("vector_age"))

    # the team's vector: economy, build power, skill, and how much it has and builds
    numeric = fixed("vectors_numeric").astype(np.float32)
    categorical = fixed("vectors_categorical")
    index = fixed("vector_index")
    has = index >= 0
    row = np.where(has, index, 0)
    for name in (*samples.ECONOMY, *samples.BUILD_POWER, "skill"):
        add(name, np.where(has, numeric[row, inputs["numeric"].index(name)], np.nan))
    for prefix in ("own_done_", "own_building_"):
        chosen = [k for k, name in enumerate(inputs["numeric"]) if name.startswith(prefix)]
        total = np.log1p(np.expm1(numeric[:, chosen]).sum(axis=1))
        add(prefix + "units", np.where(has, total[row], np.nan))
    for column, name in enumerate(inputs["categorical"]):
        add(name, np.where(has, categorical[row, column], -1))

    # the open threats: the most recent, and the largest of each number among them
    threats = _Group(part, "threats")
    first = np.minimum(threats.offset[:-1], max(threats.owner.size - 1, 0))
    present = np.diff(threats.offset) > 0
    kinds = threats.field("kinds")
    for bit, kind in enumerate(THREAT_KINDS):
        mask = ((kinds >> bit) & 1).astype(np.float32)
        add(f"threat_{kind}", np.where(present, mask[first], 0))
        add(f"any_threat_{kind}", threats.total(mask) > 0)
    for name in samples.THREAT_NUMBERS:
        values = threats.field(name).astype(np.float32)
        add(f"threat_{name}", np.where(present, values[first], np.nan))
        add(f"most_{name}", threats.most(values))
    add("threats_far", threats.most(threats.distance()))

    type_class = np.array([*inputs["type_class"], -1, -1], np.int16)
    for group_name in ("army", "enemies", "allies", "remembered"):
        group = _Group(part, group_name)
        types = np.clip(group.field("type"), 0, type_class.size - 1)
        cost = _metal(types, metal)
        distance = group.distance()
        near = distance <= NEAR
        add(f"{group_name}_units", group.total())
        add(f"{group_name}_metal", group.total(cost))
        add(f"{group_name}_near", group.total(where=near))
        add(f"{group_name}_metal_near", group.total(cost, near))
        add(f"{group_name}_distance", group.mean(distance))
        add(f"{group_name}_nearest", group.least(distance))
        if group_name == "remembered":
            add("remembered_age", group.least(group.field("age").astype(np.float32)))
            continue
        health = _health(group.field("health"))
        add(f"{group_name}_health", group.mean(np.nan_to_num(health), ~np.isnan(health)))
        if group_name == "allies":
            continue
        for number, name in enumerate(classes.CLASSES):
            add(f"{group_name}_{name}", group.total(where=type_class[types] == number))
        if group_name == "army":
            order = group.field("order")
            add("army_ordered", group.total(where=order >= 0))
            add("army_order_age", group.mean(group.field("order_age").astype(np.float32)))
            add("army_groups", group.most(group.field("group").astype(np.float32)) + 1)
        else:
            flags = group.field("flags")
            add("enemies_in_sight", group.total(where=(flags & samples.IN_SIGHT) > 0))
            add("enemies_moving", group.total(where=(flags & samples.MOVES) > 0))
    hurt = _Group(part, "hurt")
    flags = hurt.field("flags")
    add("hurt_units", hurt.total())
    add("hurt_lost", hurt.total(where=(flags & samples.LOST) > 0))
    add("hurt_moving", hurt.total(where=(flags & samples.MOVES) > 0))
    add("hurt_age", hurt.least(hurt.field("age").astype(np.float32)))
    add("hurt_nearest", hurt.least(hurt.distance()))
    return names, np.column_stack(columns)


ANSWER_FEATURES = (
    *[f"first_{name.replace(' ', '_')}" for name in ANSWER_NAMES],
    "gestures",
    "sends",
    "pull_backs",
    "in_places",
    "units",
    "metal",
    "share_of_army",
    "sent_metal",
    "pulled_metal",
    "first_has_place",
    "first_place_distance",
    "first_attack_move",
    "first_threat",
    "first_units_distance",
)


def answer_features(part: Path, metal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The player's answer at every moment of the chunk `part` (`ANSWER_FEATURES`, one row
    per moment), and the index of each moment's first sample."""
    position = np.load(part / "position.npy")
    answer = np.load(part / "answer.npy").astype(np.int64)
    firsts = np.nonzero(position == 0)[0]
    moment = np.cumsum(position == 0) - 1
    moments = firsts.size
    army = _Group(part, "army")
    chosen = army.field("chosen") > 0
    cost = _metal(army.field("type"), metal)
    units = army.total(where=chosen)
    taken = army.total(cost, chosen)
    distance = army.mean(army.distance(), chosen)

    def per_moment(values: np.ndarray, where: np.ndarray | None = None) -> np.ndarray:
        rows = slice(None) if where is None else where
        return np.bincount(moment[rows], np.asarray(values, np.float64)[rows], moments)

    moving = np.isin(answer, samples.MOVING)
    kept = np.diff(army.offset)[firsts]
    place = np.hypot(
        np.load(part / "place_dx.npy").astype(np.float32), np.load(part / "place_dz.npy")
    )
    has_place = np.load(part / "has_place.npy") > 0
    columns = [
        *[answer[firsts] == kind for kind in range(len(ANSWER_NAMES))],
        per_moment(moving),
        per_moment(answer == samples.SEND),
        per_moment(answer == samples.PULL_BACK),
        per_moment(answer == samples.IN_PLACE),
        per_moment(units),
        per_moment(taken),
        per_moment(units) / np.maximum(kept, 1),
        per_moment(taken, answer == samples.SEND),
        per_moment(taken, answer == samples.PULL_BACK),
        has_place[firsts],
        np.where(has_place[firsts], place[firsts], np.nan),
        np.load(part / "command.npy")[firsts],
        np.load(part / "threat_label.npy")[firsts],
        distance[firsts],
    ]
    return np.column_stack([np.asarray(column, np.float32) for column in columns]), firsts


@dataclass
class Rows:
    """The moments of some games: their keys and outcomes, and their features, the state's
    first and the answer's after them (one array, so that neither is held twice)."""

    keys: pl.DataFrame
    features: np.ndarray
    state_names: list[str]

    @property
    def state(self) -> np.ndarray:
        return self.features[:, : len(self.state_names)]

    @property
    def answer(self) -> np.ndarray:
        return self.features[:, len(self.state_names) :]

    @property
    def match_ids(self) -> np.ndarray:
        return self.keys["match_id"].to_numpy()

    def outcome(self, view: str) -> tuple[np.ndarray, np.ndarray]:
        """What was destroyed and lost in `view` (`VIEWS`)."""
        lost, suffix = VIEWS[view]
        return (
            self.keys["killed" + suffix].to_numpy().astype(np.float64),
            self.keys[lost + suffix].to_numpy().astype(np.float64),
        )


def load(
    samples_dir: Path,
    outcomes_dir: Path,
    army_dir: Path,
    split: str,
    parts: int | None = None,
    log=lambda message: print(message, file=sys.stderr, flush=True),
) -> Rows:
    """The moments of `split` with their features and outcomes; with `parts`, of that many
    of the samples' chunks, spread evenly over the split."""
    import json

    inputs = json.loads((samples_dir / "inputs.json").read_text())
    metal = type_metal(inputs, army_dir)
    every = samples.parts_of(samples_dir, split)
    if parts is not None and parts < len(every):
        every = [
            every[index] for index in np.linspace(0, len(every) - 1, parts).round().astype(int)
        ]
    features, keys = [], []
    names: list[str] = []
    for part in every:
        names, state = state_features(part, inputs, metal)
        answer, firsts = answer_features(part, metal)
        features.append(np.concatenate([state[firsts], answer], axis=1))
        keys.append(
            pl.DataFrame(
                {name: np.load(part / f"{name}.npy")[firsts] for name in KEY},
                schema_overrides={"player_slot": pl.Int16, "decision_index": pl.Int32},
            )
        )
        log(f"{split} {part.name}: {firsts.size} moments")
    found = pl.concat(keys)
    joined = found.join(
        outcomes.read(outcomes_dir, split, found["match_id"].unique().to_list()).rename(
            {"moment_index": "decision_index"}
        ),
        on=list(KEY),
        how="left",
        maintain_order="left",
    )
    missing = joined["killed"].null_count()
    if missing:
        raise SystemExit(f"{missing} moments of {split} have no outcome in {outcomes_dir}")
    # one array filled a chunk at a time, so that the chunks are not held beside it
    whole = np.empty((joined.height, features[0].shape[1]), np.float32)
    start = 0
    for index, rows in enumerate(features):
        whole[start : start + rows.shape[0]] = rows
        start += rows.shape[0]
        features[index] = None
    return Rows(joined, whole, names)


# --- scores


def _draws(match_ids: np.ndarray, rounds: int) -> tuple[np.ndarray, np.ndarray]:
    """Each row's game, numbered, and `rounds` resamplings of the games as counts."""
    games, game = np.unique(match_ids, return_inverse=True)
    draws = np.random.default_rng(0).multinomial(
        games.size, np.full(games.size, 1 / games.size), size=rounds
    )
    return game, draws.astype(np.float64)


def _interval(values: np.ndarray) -> tuple[float, float]:
    values = np.sort(values)
    return float(values[int(0.025 * values.size)]), float(values[int(0.975 * values.size) - 1])


def explained(truth: np.ndarray, predicted: np.ndarray) -> float:
    """The share of the variance of `truth` that `predicted` explains."""
    return float(1 - ((truth - predicted) ** 2).sum() / ((truth - truth.mean()) ** 2).sum())


def explained_gain(
    match_ids: np.ndarray, truth: np.ndarray, first: np.ndarray, second: np.ndarray, rounds: int
) -> tuple[float, float, float]:
    """How much more of the variance of `truth` `second` explains than `first`, with a 95%
    interval from resampling whole games."""
    game, draws = _draws(match_ids, rounds)
    games = draws.shape[1]
    gain = np.bincount(game, (truth - first) ** 2 - (truth - second) ** 2, games)
    spread = np.bincount(game, (truth - truth.mean()) ** 2, games)
    low, high = _interval((draws @ gain) / (draws @ spread))
    return float(gain.sum() / spread.sum()), low, high


def auc(truth: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None) -> float:
    """The AUC of `score` for `truth`, ties counted half, the rows weighted by `weight`."""
    _, rank = np.unique(score, return_inverse=True)
    weight = np.ones(truth.size) if weight is None else weight
    ranks = int(rank.max()) + 1
    positive = np.bincount(rank, weight * truth, ranks)
    negative = np.bincount(rank, weight * ~truth, ranks)
    total = positive.sum() * negative.sum()
    below = np.cumsum(negative) - negative
    return float((positive * (below + 0.5 * negative)).sum() / total) if total else math.nan


def auc_gain(
    match_ids: np.ndarray, truth: np.ndarray, first: np.ndarray, second: np.ndarray, rounds: int
) -> tuple[float, float, float]:
    """How much higher the AUC of `second` is than that of `first`, with a 95% interval
    from resampling whole games."""
    game, draws = _draws(match_ids, rounds)
    found = [auc(truth, second, draw[game]) - auc(truth, first, draw[game]) for draw in draws]
    low, high = _interval(np.array(found))
    return auc(truth, second) - auc(truth, first), low, high


def fit(
    train: tuple[np.ndarray, np.ndarray],
    validation: tuple[np.ndarray, np.ndarray],
    test: np.ndarray,
    classify: bool,
    threads: int,
) -> np.ndarray:
    """Trees fitted to `train` (rows, target), stopped early on `validation`: what they
    predict for `test` (the probability when `classify`)."""
    import xgboost

    model = (xgboost.XGBClassifier if classify else xgboost.XGBRegressor)(**TREES, n_jobs=threads)
    model.fit(*train, eval_set=[validation], verbose=False)
    return model.predict_proba(test)[:, 1] if classify else model.predict(test)


def signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def targets(killed: np.ndarray, lost: np.ndarray) -> dict[str, tuple[np.ndarray, bool]]:
    """The targets of an outcome, each with whether it is a class."""
    net = outcomes.net(killed, lost)
    return {
        "exchange": (outcomes.exchange(killed, lost), False),
        "net metal, log": (signed_log(net), False),
        "net metal": (net, False),
        "won": (net > 0, True),
        "lost": (net < 0, True),
    }


#: The targets scored for every view, and for the main one only.
EVERY_VIEW = ("exchange", "won")


# --- the report


def pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def _show(lines: list[str], title: str, header: Sequence[str], rows: Sequence[Sequence]) -> None:
    lines += ["", f"### {title}", "", *table(header, rows)]


def distribution(rows: Rows, view: str) -> list[list[str]]:
    """The outcome of the moments of `rows` in `view`, by the kinds of the open threats and
    by the player's first answer."""
    killed, lost = rows.outcome(view)
    net = outcomes.net(killed, lost)
    exchange = outcomes.exchange(killed, lost)
    groups: list[tuple[str, np.ndarray]] = [("every moment", np.ones(net.size, bool))]
    for kind in THREAT_KINDS:
        column = rows.state_names.index(f"any_threat_{kind}")
        groups.append((f"threat: {kind}", rows.state[:, column] > 0))
    for number, name in enumerate(ANSWER_NAMES):
        groups.append((f"answer: {name}", rows.answer[:, number] > 0))
    found = []
    for name, where in groups:
        if not where.any():
            continue
        fought = where & (killed + lost > 0)
        found.append(
            [
                name,
                f"{int(where.sum()):,}",
                pct((killed + lost == 0)[where].mean()),
                pct((net > 0)[where].mean()),
                pct((net < 0)[where].mean()),
                f"{exchange[where].mean():+.3f}",
                f"{killed[where].mean():,.0f}",
                f"{lost[where].mean():,.0f}",
                f"{np.median(net[fought]):+,.0f}" if fought.any() else "",
            ]
        )
    return found


def strata_of(values: np.ndarray, count: int = STRATA) -> np.ndarray:
    """The stratum of each value: `count` strata of about as many rows each."""
    edges = np.quantile(values, np.linspace(0, 1, count + 1)[1:-1])
    return np.searchsorted(edges, values, side="right")


def matched(
    match_ids: np.ndarray,
    stratum: np.ndarray,
    treated: np.ndarray,
    control: np.ndarray,
    value: np.ndarray,
    rounds: int = ROUNDS,
) -> tuple[float, float, float, float]:
    """The mean of `value` over the `treated` rows less that over the `control` rows of
    the same stratum, the strata weighted by their treated rows, with a 95% interval from
    resampling whole games; and the share of treated rows in a stratum with both."""
    game, draws = _draws(match_ids, rounds)
    games = draws.shape[1]
    strata = int(stratum.max()) + 1
    cell = game * strata + stratum

    def per_cell(where: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
        weights = None if values is None else values[where]
        return np.bincount(cell[where], weights, games * strata).reshape(games, strata)

    treated_count, control_count = per_cell(treated), per_cell(control)
    treated_sum, control_sum = per_cell(treated, value), per_cell(control, value)

    def difference(weights: np.ndarray) -> np.ndarray:
        counts = weights @ treated_count, weights @ control_count
        both = (counts[0] > 0) & (counts[1] > 0)
        gap = (weights @ treated_sum) / np.maximum(counts[0], 1) - (
            weights @ control_sum
        ) / np.maximum(counts[1], 1)
        weight = np.where(both, counts[0], 0)
        return (gap * weight).sum(axis=-1) / np.maximum(weight.sum(axis=-1), 1)

    whole = np.ones(games)
    both = (treated_count.sum(0) > 0) & (control_count.sum(0) > 0)
    low, high = _interval(difference(draws))
    covered = treated_count.sum(0)[both].sum() / max(treated_count.sum(), 1)
    return float(difference(whole)), low, high, float(covered)


def _gap(found: tuple[float, float, float], digits: int = 3) -> str:
    return f"{found[0]:+.{digits}f} ({found[1]:+.{digits}f} to {found[2]:+.{digits}f})"


def measure(
    samples_dir: Path,
    outcomes_dir: Path,
    army_dir: Path,
    training_parts: int | None = None,
    validation_parts: int | None = 4,
    test_parts: int | None = None,
    threads: int = 4,
    rounds: int = ROUNDS,
    kept: Path | None = None,
    log=lambda message: print(message, file=sys.stderr, flush=True),
) -> str:
    """The report (module docs) as Markdown: the outcomes of the test games' moments, how
    well trees fitted on the training games tell them from the state and from the state
    with the answer, and answered moments beside those left alone. With `kept`, what each
    fit predicts is kept in that directory, and a run stopped and started again with the
    same games and settings goes on after the last fit."""

    def fitted(name: str, *arguments) -> np.ndarray:
        path = None if kept is None else kept / (re.sub(r"[^a-z0-9]+", "-", name) + ".npy")
        if path is not None and path.is_file():
            return np.load(path)
        found = fit(*arguments, threads)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, found)
        log(f"{name}: fitted")
        return found

    train = load(samples_dir, outcomes_dir, army_dir, "train", training_parts, log)
    validation = load(samples_dir, outcomes_dir, army_dir, "validation", validation_parts, log)
    test = load(samples_dir, outcomes_dir, army_dir, "test", test_parts, log)
    lines = [
        f"Trees fitted on {train.keys['match_id'].n_unique():,} training games "
        f"({train.state.shape[0]:,} moments), stopped early on "
        f"{validation.keys['match_id'].n_unique():,} validation games, scored on "
        f"{test.keys['match_id'].n_unique():,} test games ({test.state.shape[0]:,} moments); "
        f"{train.state.shape[1]} numbers of the state, {train.answer.shape[1]} of the answer. "
        f"Intervals are 95%, from resampling whole games {rounds} times."
    ]
    header = [
        "",
        "moments",
        "nothing destroyed",
        "won",
        "lost",
        "exchange",
        "destroyed",
        "lost metal",
        "median net of fights",
    ]
    for view in (MAIN_VIEW, list(VIEWS)[2]):
        _show(lines, f"Outcomes on test games: {view}", header, distribution(test, view))

    inputs = {
        "state": (train.state, validation.state, test.state),
        "state and answer": (train.features, validation.features, test.features),
    }
    match_ids = test.match_ids
    scores = []
    predicted: dict[tuple[str, str], np.ndarray] = {}
    for view in VIEWS:
        wanted = targets(*test.outcome(view)) if view == MAIN_VIEW else EVERY_VIEW
        for name in wanted:
            truth, classify = targets(*test.outcome(view))[name]
            found = {}
            for which, (train_rows, validation_rows, test_rows) in inputs.items():
                found[which] = fitted(
                    f"{view}, {name}, {which}",
                    (train_rows, targets(*train.outcome(view))[name][0]),
                    (validation_rows, targets(*validation.outcome(view))[name][0]),
                    test_rows,
                    classify,
                )
                if view == MAIN_VIEW:
                    predicted[(name, which)] = found[which]
            first, second = found["state"], found["state and answer"]
            if classify:
                values = auc(truth, first), auc(truth, second)
                gain = auc_gain(match_ids, truth, first, second, min(rounds, 200))
                measure_name = "AUC"
            else:
                values = explained(truth, first), explained(truth, second)
                gain = explained_gain(match_ids, truth, first, second, rounds)
                measure_name = "variance explained"
            scores.append(
                [view, name, measure_name, f"{values[0]:.3f}", f"{values[1]:.3f}", _gap(gain)]
            )
    _show(
        lines,
        "How well the outcome is told on test games",
        ["outcome", "target", "measure", "state", "state and answer", "gain of the answer"],
        scores,
    )

    # answered moments beside those left alone, in states alike
    killed, lost = test.outcome(MAIN_VIEW)
    exchange = outcomes.exchange(killed, lost)
    net = outcomes.net(killed, lost)
    first_answer = test.answer[:, : len(ANSWER_NAMES)].argmax(axis=1)
    alone = first_answer == samples.NONE
    answered = np.isin(first_answer, samples.MOVING)
    likely = fitted(
        "an answer, state",
        (train.state, np.isin(train.answer[:, : len(ANSWER_NAMES)].argmax(axis=1), samples.MOVING)),
        (
            validation.state,
            np.isin(validation.answer[:, : len(ANSWER_NAMES)].argmax(axis=1), samples.MOVING),
        ),
        test.state,
        True,
    )

    def column(name: str) -> np.ndarray:
        return np.nan_to_num(test.state[:, test.state_names.index(name)])

    kinds = sum(
        (column(f"any_threat_{kind}") > 0).astype(np.int64) << bit
        for bit, kind in enumerate(THREAT_KINDS)
    )
    plain = (
        np.unique(kinds, return_inverse=True)[1] * 16
        + strata_of(column("army_metal_near"), 4) * 4
        + strata_of(column("enemies_metal"), 4)
    )
    ways = {
        "none (every moment)": np.zeros(exchange.size, np.int64),
        "the exchange the state predicts": strata_of(predicted[("exchange", "state")]),
        "how likely the state makes an answer": strata_of(likely),
        "threat kinds, own army near, enemy seen": np.unique(plain, return_inverse=True)[1],
    }
    arms = {"any answer": answered} | {
        ANSWER_NAMES[kind]: first_answer == kind for kind in samples.MOVING
    }
    compared = []
    for arm, treated in arms.items():
        for way, stratum in ways.items():
            found = [
                matched(match_ids, stratum, treated, alone, values, rounds)
                for values in (exchange, (net > 0).astype(np.float64), signed_log(net))
            ]
            compared.append(
                [
                    arm,
                    way,
                    f"{int(treated.sum()):,}",
                    _gap(found[0][:3]),
                    _gap(tuple(100 * value for value in found[1][:3]), 1),
                    _gap(found[2][:3], 2),
                    pct(found[0][3]),
                ]
            )
    _show(
        lines,
        f"Answered moments less moments left alone ({MAIN_VIEW})",
        [
            "answer",
            "moments alike by",
            "answered moments",
            "exchange",
            "won, points",
            "net metal, log",
            "answered moments compared",
        ],
        compared,
    )
    lines += [
        "",
        f"The AUC of telling an answered moment from one left alone, from the state: "
        f"{auc(answered[answered | alone], likely[answered | alone]):.3f}. The exchange has "
        f"a standard deviation of {exchange.std():.3f} over the moments of the test games.",
    ]
    return "\n".join(lines)
