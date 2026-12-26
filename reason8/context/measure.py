"""Measure what the game state adds to predicting the next order, on the decision table.

Usage::

    uv run reason8 context measure                  # validation
    uv run reason8 context measure --split test     # the numbers of docs/research/context.md
    uv run reason8 context measure --table TABLE

`reason8.context.builder_measure` says what is measured and how. This module holds the
command and the model: gradient-boosted trees (XGBoost) trained on every step of the
training games. The validation split stops the boosting (`EARLY_STOPPING_ROUNDS`).

The trees predict one class per unit seen at least `MIN_CLASS_STEPS` times in training;
the other units share one class, split between them by their training counts (plus one, so
that units never seen get a share too), so that every unit has a probability and log-loss
is defined.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import xgboost

from reason8.context.table import OPENING_TABLE, dataset_dir
from reason8.models.evaluate import BOOTSTRAP_ROUNDS
from reason8.models.ngram import UNKNOWN

MIN_CLASS_STEPS = 20
MAX_ROUNDS = 400
EARLY_STOPPING_ROUNDS = 20
PARAMETERS = {
    "objective": "multi:softprob",
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "max_depth": 6,
    "eta": 0.15,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bynode": 0.8,
    "max_bin": 64,
    "max_cat_to_onehot": 1,
    "seed": 0,
}
CATEGORICAL = ("faction", "map", "position", "role", *[f"previous_{k}" for k in range(1, 4)])


def default_device() -> str:
    """``cuda`` when XGBoost can train on a GPU here, otherwise ``cpu``."""
    if not xgboost.build_info().get("USE_CUDA"):
        return "cpu"
    probe = {"device": "cuda", "tree_method": "hist", "verbosity": 0}
    try:
        data = xgboost.DMatrix(np.zeros((2, 1), dtype=np.float32), label=[0, 1])
        trained = xgboost.train(probe, data, num_boost_round=1)
    except xgboost.core.XGBoostError:
        return "cpu"
    # without a visible GPU, XGBoost trains on the CPU and only warns about it
    used = json.loads(trained.save_config())["learner"]["generic_param"]["device"]
    return "cpu" if used == "cpu" else "cuda"


class TreeModel:
    """Gradient-boosted trees over the order history and the chosen context groups."""

    def __init__(
        self,
        name: str,
        features: Sequence[str],
        threads: int,
        device: str = "cpu",
        categorical: Sequence[str] = CATEGORICAL,
        parameters: Mapping[str, Any] | None = None,
        min_class_steps: int = MIN_CLASS_STEPS,
        max_rounds: int = MAX_ROUNDS,
        early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
    ) -> None:
        self.name = name
        self.features = list(features)
        self.threads = threads
        self.device = device
        self.categorical = tuple(categorical)
        self.parameters = PARAMETERS | dict(parameters or {})
        self.min_class_steps = min_class_steps
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.categories: dict[str, dict[str, int]] = {}
        self.classes: list[str] = []
        self.vocabulary: list[str] = []
        self.spread = np.zeros((0, 0))
        self.booster: xgboost.Booster | None = None
        self.rounds = 0
        self.seconds = 0.0

    def matrix(self, frame: pl.DataFrame) -> np.ndarray:
        columns = []
        for name in self.features:
            if name in self.categories:
                codes = self.categories[name]
                values = (
                    frame[name]
                    .cast(pl.String)
                    .replace_strict(codes, default=None, return_dtype=pl.Float32)
                )
                columns.append(values.fill_null(np.nan).to_numpy())
            else:
                columns.append(frame[name].cast(pl.Float32).fill_null(np.nan).to_numpy())
        return np.column_stack(columns).astype(np.float32)

    def dmatrix(
        self,
        frame: pl.DataFrame,
        labels: np.ndarray | None = None,
        reference: xgboost.QuantileDMatrix | None = None,
    ) -> xgboost.QuantileDMatrix:
        """The steps as XGBoost data, binned (`reference`: the training data's bins)."""
        return xgboost.QuantileDMatrix(
            self.matrix(frame),
            ref=reference,
            max_bin=self.parameters["max_bin"],
            label=labels,
            feature_names=self.features,
            feature_types=["c" if name in self.categories else "q" for name in self.features],
            enable_categorical=True,
            nthread=self.threads,
        )

    def fit(self, train: pl.DataFrame, validation: pl.DataFrame) -> TreeModel:
        started = time.monotonic()
        for name in self.features:
            if name in self.categorical:
                values = sorted(set(train[name].cast(pl.String).drop_nulls().to_list()))
                self.categories[name] = {value: code for code, value in enumerate(values)}
        counts = Counter(train["unit"].to_list())
        self.classes = sorted(
            unit for unit, count in counts.items() if count >= self.min_class_steps
        )
        self.vocabulary = sorted(counts) + [UNKNOWN]
        index = {unit: position for position, unit in enumerate(self.vocabulary)}
        other = len(self.classes)
        self.spread = np.zeros((other + 1, len(self.vocabulary)), dtype=np.float64)
        for position, unit in enumerate(self.classes):
            self.spread[position, index[unit]] = 1.0
        rare = [unit for unit in self.vocabulary if unit not in set(self.classes)]
        weights = np.array([counts.get(unit, 0) + 1 for unit in rare], dtype=np.float64)
        self.spread[other, [index[unit] for unit in rare]] = weights / weights.sum()

        def labels(frame: pl.DataFrame) -> np.ndarray:
            class_index = {unit: position for position, unit in enumerate(self.classes)}
            return np.array([class_index.get(unit, other) for unit in frame["unit"].to_list()])

        parameters = self.parameters | {
            "num_class": other + 1,
            "nthread": self.threads,
            "device": self.device,
        }
        training = self.dmatrix(train, labels(train))
        stopping = self.dmatrix(validation, labels(validation), reference=training)
        # the rows are binned now: let a caller that passed them on free them while boosting
        del train, validation
        self.booster = xgboost.train(
            parameters,
            training,
            num_boost_round=self.max_rounds,
            evals=[(stopping, "validation")],
            early_stopping_rounds=self.early_stopping_rounds,
            verbose_eval=False,
        )
        self.rounds = self.booster.best_iteration + 1
        self.booster.set_param({"device": "cpu"})  # predict on the frames in memory
        self.seconds = time.monotonic() - started
        return self

    def probabilities(self, frame: pl.DataFrame) -> np.ndarray:
        """One row per step of `frame`: the probability of every unit of `vocabulary`."""
        assert self.booster is not None
        data = self.matrix(frame)
        classes = self.booster.inplace_predict(data, iteration_range=(0, self.rounds))
        return classes.astype(np.float64) @ self.spread

    def gain_by_feature(self) -> dict[str, float]:
        assert self.booster is not None
        return {
            name: float(value)
            for name, value in self.booster.get_score(importance_type="total_gain").items()
        }


def _percent(value: float, interval: tuple[float, float] | None = None) -> str:
    text = f"{100 * value:.1f}%"
    if interval is not None:
        text += f" ({100 * interval[0]:.1f}–{100 * interval[1]:.1f})"
    return text


def _loss(value: float, interval: tuple[float, float] | None = None) -> str:
    text = f"{value:.3f}"
    if interval is not None:
        text += f" ({interval[0]:.3f}–{interval[1]:.3f})"
    return text


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--table", type=Path, default=dataset_dir(OPENING_TABLE), help="the decision table"
    )
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--device", default=None, help="cpu or cuda (default: cuda when XGBoost can use a GPU)"
    )
    parser.add_argument("--rounds", type=int, default=BOOTSTRAP_ROUNDS)
    parser.add_argument("--out", type=Path, default=None, help="also write the report here")


def run(args: argparse.Namespace) -> int:
    from reason8.context.builder_measure import measure_builders  # it uses the trees above

    device = args.device or default_device()
    text = measure_builders(args.table, args.split, args.threads, args.rounds, device)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0
