"""What the situation at a mission's start alone predicts of the mission's outcome.

A drawn target is credited with its mission's outcome less this prediction (its
advantage), so that a mission in a hopeless or an easy situation does not count for or
against the target drawn. Gradient-boosted trees, as `reason8.army.outcome_scores` fits
them (`outcome_scores.TREES`), learn the trade (`outcomes`) from the mission's state
(``08_mission_state.sql``) on some games and predict it for others: the games are split in
`FOLDS`, each predicted by trees fitted on the others and stopped early on one of them, so
that no game is both fitted and scored.

Two sets of inputs (`FEATURE_SETS`):

the situation (`BASELINE`)
    what does not depend on the target: the minute, the economy and the armies of the
    team, its allies and the enemy. This is the baseline the advantage is measured
    against.
the situation and the target (`PLACE_DIAGNOSTIC`)
    also how far the target lies, what stands near it and what the player sent there
    first. It is a diagnostic of how much of the outcome the place explains, never a
    baseline: given the target drawn, it can absorb part of the effect of the draw that
    Screen 1 measures, and leave the target less of the credit than it caused.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from reason8.army import outcome_scores

TARGET = "trade"
FOLDS = 4
THREADS = 4
#: Resamplings of whole games for the interval of the share explained.
BOOTSTRAP_ROUNDS = 500
SITUATION = "situation_"
PLACE = "target_"
BASELINE = (SITUATION,)
PLACE_DIAGNOSTIC = (SITUATION, PLACE)
FEATURE_SETS = {
    "the situation (the baseline)": BASELINE,
    "the situation and the target (a diagnostic, not a baseline)": PLACE_DIAGNOSTIC,
}


@dataclass(frozen=True, kw_only=True)
class FoldHealth:
    """How the trees of one fold trained: rounds kept of those allowed, and the error on the
    games fitted, the games that stopped them and the games scored."""

    rows_fitted: int
    rounds_kept: int
    rounds_allowed: int
    fit_error: float
    stop_error: float
    test_error: float

    @property
    def still_improving(self) -> bool:
        """Whether the error on the stopping games still fell in the last rounds allowed."""
        return self.rounds_kept >= self.rounds_allowed - 1


@dataclass(frozen=True, kw_only=True)
class Fitted:
    predicted: np.ndarray
    explained: tuple[float, float, float]  # share of the variance, 95% interval
    folds: list[FoldHealth]
    leaves: int  # leaves of the trees of one fold, the median


def fit(rows: pl.DataFrame, prefixes: Sequence[str], threads: int = THREADS) -> Fitted:
    """Out-of-fold predictions of `TARGET` for `rows` (one per mission, with ``game``) from
    the columns starting with `prefixes`, and the health of the trees."""
    import xgboost

    columns = [name for name in rows.columns if name.startswith(tuple(prefixes))]
    inputs = rows.select(columns).cast(pl.Float32).to_numpy()
    truth = rows[TARGET].to_numpy().astype(np.float64)
    fold = game_folds(rows["game"])
    predicted = np.zeros(truth.size)
    mean = np.zeros(truth.size)
    health, leaves = [], []
    for test in range(FOLDS):
        stop = (test + 1) % FOLDS
        fitted = (fold != test) & (fold != stop)
        model = xgboost.XGBRegressor(**outcome_scores.TREES, n_jobs=threads)
        model.fit(
            inputs[fitted],
            truth[fitted],
            eval_set=[(inputs[fitted], truth[fitted]), (inputs[fold == stop], truth[fold == stop])],
            verbose=False,
        )
        scored = fold == test
        predicted[scored] = model.predict(inputs[scored])
        mean[scored] = truth[fitted].mean()
        curves = model.evals_result()
        best = model.best_iteration
        health.append(
            FoldHealth(
                rows_fitted=int(fitted.sum()),
                rounds_kept=best + 1,
                rounds_allowed=outcome_scores.TREES["n_estimators"],
                fit_error=curves["validation_0"]["rmse"][best],
                stop_error=curves["validation_1"]["rmse"][best],
                test_error=float(np.sqrt(((truth[scored] - predicted[scored]) ** 2).mean())),
            )
        )
        trees = model.get_booster().get_dump()[: best + 1]
        leaves.append(sum(tree.count("leaf=") for tree in trees))
    explained = outcome_scores.explained_gain(
        rows["game"].to_numpy(), truth, mean, predicted, BOOTSTRAP_ROUNDS
    )
    return Fitted(
        predicted=predicted, explained=explained, folds=health, leaves=int(np.median(leaves))
    )


def game_folds(games: pl.Series) -> np.ndarray:
    """Each row's fold: whole games, dealt to `FOLDS` folds in the order of a fixed shuffle."""
    names = np.array(sorted(set(games.to_list())))
    order = np.random.default_rng(0).permutation(names.size)
    fold_of = {str(names[index]): position % FOLDS for position, index in enumerate(order)}
    return np.array([fold_of[str(name)] for name in games.to_list()])


def report(rows: pl.DataFrame, threads: int = THREADS) -> list[str]:
    """The share of the trade's variance each feature set explains, and its health."""
    lines = [
        f"## What the state at a mission's start predicts of its trade ({rows.height} "
        f"missions, {rows['game'].n_unique()} games, {FOLDS} folds of whole games)",
        "",
    ]
    for title, prefixes in FEATURE_SETS.items():
        found = fit(rows, prefixes, threads)
        share, low, high = found.explained
        lines.append(f"### From {title}")
        lines.append("")
        lines.append(
            f"- explains {share:.1%} of the variance of games it was not fitted on "
            f"(95% interval {low:.1%} to {high:.1%})"
        )
        improving = sum(fold.still_improving for fold in found.folds)
        lines.append(
            f"- rounds kept per fold: {[fold.rounds_kept for fold in found.folds]} of "
            f"{found.folds[0].rounds_allowed}; still improving when stopped in {improving} "
            f"of {FOLDS} folds"
        )
        lines.append(
            "- error (root mean square) on games fitted / stopping games / scored games: "
            + ", ".join(
                f"{fold.fit_error:.3f} / {fold.stop_error:.3f} / {fold.test_error:.3f}"
                for fold in found.folds
            )
        )
        rows_fitted = int(np.median([fold.rows_fitted for fold in found.folds]))
        lines.append(
            f"- size: {found.leaves} leaves for {rows_fitted} missions fitted, "
            f"{rows_fitted / max(found.leaves, 1):.0f} missions per leaf"
        )
        lines.append("")
    return lines
