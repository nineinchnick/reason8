"""Per-sample outcome weights and per-order action leverage weights for policy fine-tuning.

Computes training weights on the fly from the existing policy sample arrays
(``match_id``, ``player_slot``, ``clicked``, ``builder_kind``, ``orders_what``) and the
player-objectives tables (``players.parquet``, ``minutes.parquet``, ``unit_types.parquet``)
without rebuilding the sample cache.

Outcome weights compare each player against other players in the same ``(map, position)``
at minutes 10 and 15 using median and interquartile range (IQR), combined with the match
outcome (``won``). Comparing within ``(map, position)`` judges backline economy players and
frontline fighters against their own role rather than against each other.

Action leverage weights downweight unclicked/widget orders and static construction turrets
(where pure imitation overbuilds heavily), while keeping mobile constructors at baseline
and upweighting high-leverage decisions: factory production, metal extractors, defence
structures, T2 structures and factories, and combat units.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.paths import data_dir
from reason8.policy import samples
from reason8.policy.samples import LOOK_LEFT, NOT_A_LOOK

#: Game minutes sampled from ``minutes.parquet`` for player performance scoring.
OUTCOME_MINUTES = (10, 15)
#: Columns read at each minute to score economy and military strength.
OUTCOME_METRICS = ("eco_value", "mil_value")
#: Clip bound for per-metric robust z-scores so outliers cannot dominate a player's score.
OUTCOME_Z_CLIP = 2.0
#: Minimum IQR required before a metric contributes a z-score (avoids dividing by zero when
#: a backline position has zero military value at minute 10).
MIN_IQR = 1e-6
#: Exponential coefficients for win signal (+1/-1) and clipped robust performance z-score.
OUTCOME_WIN_COEFFICIENT = 0.45
OUTCOME_PERFORMANCE_COEFFICIENT = 0.45
#: Safe clamp bounds before mean-1 normalisation.
OUTCOME_WEIGHT_BOUNDS = (0.2, 3.0)
ACTION_WEIGHT_BOUNDS = (0.2, 3.8)
COMBINED_WEIGHT_BOUNDS = (0.15, 4.5)

#: Step-level multipliers from click status and builder kind.
UNCLICKED_MULTIPLIER = 0.35
FACTORY_BUILDER_MULTIPLIER = 1.5

#: Order-level multipliers by BAR unit category and tech tier (``T2`` covers all
#: ``tech >= 2``, including Tech 3 gantries and units). Values are anchored to
#: ``eval breakdown`` gaps against stock BARb (under-built fighters/defences/extractors
#: and ~5x over-built static construction turrets) while keeping mobile constructors at
#: ``1.0`` so factories and shipyards do not starve; adjust via Tier 0 validation
#: probability-mass slices followed by Tier 2 game checks.
EXTRACTOR_MULTIPLIER = 1.6
DEFENSE_MULTIPLIER = 2.0
DEFENSE_T2_MULTIPLIER = 2.2
FACTORY_T1_MULTIPLIER = 1.8
FACTORY_T2_MULTIPLIER = 2.2
T2_STRUCTURE_MULTIPLIER = 1.6
COMBAT_UNIT_MULTIPLIER = 2.3
COMBAT_T2_UNIT_MULTIPLIER = 2.6
CONSTRUCTION_TURRET_MULTIPLIER = 0.55
DEFAULT_ANSWER_MULTIPLIER = 1.0

#: The answers of jobs on a target, not of a unit or structure to build.
ROUTINE_JOBS = frozenset(samples.TARGET_ANSWERS)
#: Unit buckets considered combat / fighting units.
COMBAT_BUCKETS = frozenset({"army", "air", "sea", "strategic"})
#: Fallback classifications for valid unit answers absent from ``unit_types.parquet``.
FALLBACK_UNIT_CLASSES: dict[str, tuple[str, int, bool]] = {
    "legavp": ("factories", 2, True),
    "legvp": ("factories", 1, True),
    "legeconv": ("economy", 1, True),
}

_BUILDER_KIND_NONE = samples.BUILDER_KINDS.index("none")
_BUILDER_KIND_FACTORY = samples.BUILDER_KINDS.index("factory")
_SLOT_BITS = 8
_SLOT_MASK = (1 << _SLOT_BITS) - 1


def objectives_dir() -> Path:
    """Default location of ``players.parquet``, ``minutes.parquet`` and ``unit_types.parquet``."""
    return data_dir() / "player-objectives"


@dataclass(frozen=True)
class AnswerClassification:
    """Category, tech tier and static flag for one policy answer."""

    bucket: str
    tech: int
    static: bool


def load_unit_types(path: Path) -> dict[str, AnswerClassification]:
    """Load deduplicated unit metadata from ``unit_types.parquet``."""
    table = (
        pl.read_parquet(path, columns=["unit_def", "bucket", "tech", "static"])
        .group_by("unit_def")
        .agg(
            pl.col("bucket").mode().first(),
            pl.col("tech").max(),
            pl.col("static").mode().first(),
        )
    )
    return {
        row["unit_def"]: AnswerClassification(
            bucket=str(row["bucket"]),
            tech=int(row["tech"]),
            static=bool(row["static"]),
        )
        for row in table.iter_rows(named=True)
    }


def classify_answers(
    answers: Sequence[str],
    unit_types: Mapping[str, AnswerClassification] | None = None,
) -> list[AnswerClassification]:
    """Classify every answer in ``manifest['inputs']['answers']``."""
    lookup = unit_types or {}
    classified: list[AnswerClassification] = []
    for answer in answers:
        if answer in lookup:
            classified.append(lookup[answer])
        elif answer in ROUTINE_JOBS:
            classified.append(AnswerClassification(bucket="job", tech=0, static=False))
        elif answer in FALLBACK_UNIT_CLASSES:
            bucket, tech, static = FALLBACK_UNIT_CLASSES[answer]
            classified.append(AnswerClassification(bucket=bucket, tech=tech, static=static))
        else:
            classified.append(AnswerClassification(bucket="unknown", tech=0, static=False))
    return classified


def answer_leverage_weights(
    answers: Sequence[str],
    unit_types: Mapping[str, AnswerClassification] | None = None,
    extractors: Sequence[str] | None = None,
) -> np.ndarray:
    """Per-answer leverage multiplier (float32, shape ``(len(answers),)``)."""
    classified = classify_answers(answers, unit_types)
    extractor_names = frozenset(extractors or ())
    weights = np.full(len(classified), DEFAULT_ANSWER_MULTIPLIER, dtype=np.float32)
    for index, (answer, info) in enumerate(zip(answers, classified, strict=True)):
        if info.bucket == "defense":
            weights[index] = DEFENSE_T2_MULTIPLIER if info.tech >= 2 else DEFENSE_MULTIPLIER
        elif info.bucket == "factories":
            weights[index] = FACTORY_T2_MULTIPLIER if info.tech >= 2 else FACTORY_T1_MULTIPLIER
        elif answer in extractor_names:
            weights[index] = T2_STRUCTURE_MULTIPLIER if info.tech >= 2 else EXTRACTOR_MULTIPLIER
        elif info.static and info.tech >= 2:
            weights[index] = T2_STRUCTURE_MULTIPLIER
        elif info.bucket in COMBAT_BUCKETS:
            weights[index] = COMBAT_T2_UNIT_MULTIPLIER if info.tech >= 2 else COMBAT_UNIT_MULTIPLIER
        elif info.bucket == "builders" and info.static:
            weights[index] = CONSTRUCTION_TURRET_MULTIPLIER
    return weights


def _pack_keys(match_ids: np.ndarray, player_slots: np.ndarray) -> np.ndarray:
    return (match_ids.astype(np.int64) << _SLOT_BITS) | (player_slots.astype(np.int64) & _SLOT_MASK)


@dataclass(frozen=True)
class OutcomeTable:
    """Sorted vectorised lookup from ``(match_id, player_slot)`` to outcome weight."""

    keys: np.ndarray
    weights: np.ndarray
    default: float = 1.0

    def lookup(self, match_ids: np.ndarray, player_slots: np.ndarray) -> np.ndarray:
        """Return per-sample outcome weights (float32), defaulting to ``1.0`` when absent."""
        result = np.full(len(match_ids), self.default, dtype=np.float32)
        if len(self.keys) == 0 or len(match_ids) == 0:
            return result
        query = _pack_keys(match_ids, player_slots)
        positions = np.searchsorted(self.keys, query)
        in_bounds = positions < len(self.keys)
        safe_positions = np.where(in_bounds, positions, 0)
        matched = in_bounds & (self.keys[safe_positions] == query)
        result[matched] = self.weights[safe_positions[matched]]
        return result


def load_outcome_table(
    directory: Path,
    *,
    win_coefficient: float = OUTCOME_WIN_COEFFICIENT,
    performance_coefficient: float = OUTCOME_PERFORMANCE_COEFFICIENT,
    bounds: tuple[float, float] = OUTCOME_WEIGHT_BOUNDS,
) -> OutcomeTable:
    """Compute position-normalised outcome weights per ``(match_id, team)``.

    Joins ``players.parquet`` and ``minutes.parquet`` on ``(replay, team)`` at minutes
    10 and 15, compares ``eco_value`` and ``mil_value`` against the median and IQR of
    training-split players in the same ``(map, position)``, combines with ``won``, clamps
    to ``bounds``, and normalises the reference split to mean 1.0. Runs once at training
    startup in Polars (~80 ms) so weights stay independent of the cached sample files.
    """
    players = pl.read_parquet(directory / "players.parquet")
    required_player_columns = {"match_id", "replay", "map", "position", "team", "won"}
    missing_columns = required_player_columns - set(players.columns)
    if missing_columns:
        raise ValueError(f"players.parquet missing columns: {sorted(missing_columns)}")

    has_split = "split" in players.columns
    player_columns = ["match_id", "replay", "map", "position", "team", "won"]
    if has_split:
        player_columns.append("split")
    joined = players.select(player_columns)

    minutes = pl.read_parquet(
        directory / "minutes.parquet",
        columns=["replay", "team", "minute", *OUTCOME_METRICS],
    )
    metric_columns: list[str] = []
    for minute in OUTCOME_MINUTES:
        renamed = {metric: f"{metric}_{minute}" for metric in OUTCOME_METRICS}
        metric_columns.extend(renamed.values())
        slice_table = (
            minutes.filter(pl.col("minute") == minute)
            .select(["replay", "team", *OUTCOME_METRICS])
            .rename(renamed)
        )
        joined = joined.join(slice_table, on=["replay", "team"], how="left")

    # Fit per-(map, position) medians and IQRs on the training split when present so
    # held-out splits never leak into normalisation statistics.
    if has_split and joined.filter(pl.col("split") == "train").height > 0:
        reference_mask = (joined["split"] == "train").to_numpy()
        reference = joined.filter(pl.col("split") == "train")
    else:
        reference_mask = np.ones(joined.height, dtype=bool)
        reference = joined

    agg_expressions = []
    for column in metric_columns:
        agg_expressions.append(pl.col(column).median().alias(f"{column}__median"))
        agg_expressions.append(
            (pl.col(column).quantile(0.75) - pl.col(column).quantile(0.25)).alias(f"{column}__iqr")
        )
    group_stats = reference.group_by(["map", "position"]).agg(agg_expressions)
    scored = joined.join(group_stats, on=["map", "position"], how="left")

    row_count = scored.height
    z_sum = np.zeros(row_count, dtype=np.float64)
    z_count = np.zeros(row_count, dtype=np.float64)
    for column in metric_columns:
        values = scored[column].cast(pl.Float64).to_numpy()
        medians = scored[f"{column}__median"].cast(pl.Float64).to_numpy()
        iqrs = scored[f"{column}__iqr"].cast(pl.Float64).to_numpy()
        usable = np.isfinite(values) & np.isfinite(medians) & np.isfinite(iqrs) & (iqrs > MIN_IQR)
        safe_iqrs = np.where(usable, iqrs, 1.0)
        z_scores = np.where(
            usable,
            np.clip((values - medians) / safe_iqrs, -OUTCOME_Z_CLIP, OUTCOME_Z_CLIP),
            0.0,
        )
        z_sum += z_scores
        z_count += usable.astype(np.float64)

    performance = np.where(z_count > 0.0, z_sum / np.maximum(z_count, 1.0), 0.0)
    won = scored["won"].fill_null(False).to_numpy().astype(bool)
    win_signal = np.where(won, 1.0, -1.0)
    raw = np.exp(win_coefficient * win_signal + performance_coefficient * performance)
    clamped = np.clip(raw, bounds[0], bounds[1])
    reference_mean = float(clamped[reference_mask].mean()) if reference_mask.any() else 1.0
    normalised = (clamped / max(reference_mean, 1e-8)).astype(np.float32)

    keys = _pack_keys(
        scored["match_id"].to_numpy(),
        scored["team"].to_numpy(),
    )
    order = np.argsort(keys)
    return OutcomeTable(keys=keys[order], weights=normalised[order], default=1.0)


def raw_action_weights(
    clicked: np.ndarray,
    builder_kind: np.ndarray,
    orders_what: np.ndarray,
    answer_weights: np.ndarray,
    *,
    bounds: tuple[float, float] = ACTION_WEIGHT_BOUNDS,
) -> np.ndarray:
    """Compute clamped, unnormalised per-order action weights (float32, shape ``(N, S)``).

    Padded orders (``orders_what < 0``) receive weight ``0.0``.
    """
    step_weights = np.ones(len(clicked), dtype=np.float32)
    unclicked_or_none = (clicked == 0) | (builder_kind == _BUILDER_KIND_NONE)
    step_weights = np.where(unclicked_or_none, step_weights * UNCLICKED_MULTIPLIER, step_weights)
    is_factory = builder_kind == _BUILDER_KIND_FACTORY

    valid = orders_what >= 0
    safe_what = np.clip(orders_what, 0, len(answer_weights) - 1)
    order_multipliers = answer_weights[safe_what]
    # Apply the factory boost only to non-downweighted orders.
    factory_boost = np.where(
        is_factory[:, None] & (order_multipliers >= DEFAULT_ANSWER_MULTIPLIER),
        np.float32(FACTORY_BUILDER_MULTIPLIER),
        np.float32(1.0),
    )
    combined = np.clip(
        step_weights[:, None] * order_multipliers * factory_boost, bounds[0], bounds[1]
    )
    return np.where(valid, combined, np.float32(0.0)).astype(np.float32)


class SampleWeighter:
    """Compute normalised per-order training weights for each loaded chunk group.

    When calibrated on ``train_parts``, every batch uses the exact same dataset-wide
    normalisation constant so weights do not drift across chunk groups.
    """

    def __init__(
        self,
        manifest: Mapping[str, Any],
        *,
        use_outcome_weights: bool = False,
        use_action_weights: bool = False,
        objectives_path: Path | None = None,
        train_parts: Sequence[Path] | None = None,
        leave_from_looks: bool = False,
    ) -> None:
        self.use_outcome_weights = use_outcome_weights
        self.use_action_weights = use_action_weights
        self.leave_from_looks = leave_from_looks
        self.objectives_path = objectives_path or objectives_dir()
        self.outcome_table: OutcomeTable | None = None
        self.answer_weights: np.ndarray | None = None
        self.action_scale: float = 1.0
        self.combined_scale: float = 1.0
        self.leave_scale: float = 1.0

        if use_outcome_weights:
            self.outcome_table = load_outcome_table(self.objectives_path)
        if use_action_weights:
            unit_types_path = self.objectives_path / "unit_types.parquet"
            unit_types = load_unit_types(unit_types_path) if unit_types_path.is_file() else None
            self.answer_weights = answer_leverage_weights(
                manifest["inputs"]["answers"],
                unit_types,
                extractors=manifest["inputs"].get("extractors"),
            )
        if train_parts and (use_outcome_weights or use_action_weights):
            self._calibrate(train_parts)

    @property
    def enabled(self) -> bool:
        return self.use_outcome_weights or self.use_action_weights

    def required_arrays(self) -> list[str]:
        """Sample arrays needed in addition to the model inputs."""
        needed: list[str] = []
        if self.use_outcome_weights:
            needed.extend(["match_id", "player_slot"])
        if self.use_action_weights:
            needed.extend(["clicked", "builder_kind"])
        return needed

    def _leave_taught(self, group: Mapping[str, np.ndarray]) -> np.ndarray:
        """The samples whose "leave it" yes or no the training learns: the looks at idle
        units when it reads them (`reason8.policy.looks`), else every first order."""
        if self.leave_from_looks:
            return group[LOOK_LEFT] >= 0
        return group["orders_what"][:, 0] >= 0

    def _raw_leave_weights(self, group: Mapping[str, np.ndarray]) -> np.ndarray:
        valid = self._leave_taught(group)
        weights = np.ones(len(valid), dtype=np.float32)
        if self.use_outcome_weights and self.outcome_table is not None:
            weights = self.outcome_table.lookup(group["match_id"], group["player_slot"])
        return np.where(valid, weights, np.float32(0.0)).astype(np.float32)

    def _raw_weights(self, group: Mapping[str, np.ndarray]) -> np.ndarray:
        orders_what = group["orders_what"]
        valid = orders_what >= 0
        weights = np.ones(orders_what.shape, dtype=np.float32)
        if self.use_outcome_weights and self.outcome_table is not None:
            per_step = self.outcome_table.lookup(group["match_id"], group["player_slot"])
            weights = weights * per_step[:, None]
        if self.use_action_weights and self.answer_weights is not None:
            per_order = raw_action_weights(
                group["clicked"],
                group["builder_kind"],
                orders_what,
                self.answer_weights,
            )
            weights = weights * (per_order / self.action_scale)
        if self.use_outcome_weights and self.use_action_weights:
            weights = np.clip(weights, COMBINED_WEIGHT_BOUNDS[0], COMBINED_WEIGHT_BOUNDS[1])
        return np.where(valid, weights, np.float32(0.0)).astype(np.float32)

    def _calibrate(self, parts: Sequence[Path]) -> None:
        if self.use_action_weights and self.answer_weights is not None:
            action_sum = 0.0
            order_count = 0
            for part in parts:
                orders_what = np.load(part / "orders_what.npy")
                raw = raw_action_weights(
                    np.load(part / "clicked.npy"),
                    np.load(part / "builder_kind.npy"),
                    orders_what,
                    self.answer_weights,
                )
                action_sum += float(raw.sum(dtype=np.float64))
                order_count += int((orders_what >= 0).sum())
            self.action_scale = action_sum / max(order_count, 1) if order_count > 0 else 1.0

        total_sum = 0.0
        total_count = 0
        leave_sum = 0.0
        leave_count = 0
        arrays_needed = ["orders_what", *self.required_arrays()]
        for part in parts:
            group = {name: np.load(part / f"{name}.npy") for name in arrays_needed}
            if self.leave_from_looks:
                looks_path = part / f"{LOOK_LEFT}.npy"
                group[LOOK_LEFT] = (
                    np.load(looks_path)
                    if looks_path.is_file()
                    else np.full(len(group["orders_what"]), NOT_A_LOOK, np.int8)
                )
            raw = self._raw_weights(group)
            total_sum += float(raw.sum(dtype=np.float64))
            total_count += int((group["orders_what"] >= 0).sum())
            leave_sum += float(self._raw_leave_weights(group).sum(dtype=np.float64))
            leave_count += int(self._leave_taught(group).sum())
        self.combined_scale = total_sum / max(total_count, 1) if total_count > 0 else 1.0
        self.leave_scale = leave_sum / leave_count if leave_sum > 0.0 else 1.0

    def __call__(self, group: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return normalised per-order weights (float32, shape ``(N, SEQUENCE)``)."""
        raw = self._raw_weights(group)
        if self.combined_scale > 0.0:
            return (raw / np.float32(self.combined_scale)).astype(np.float32)
        return raw

    def leave_weights(self, group: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return normalised per-sample weights of the "leave it" yes or no (float32, shape
        ``(N,)``): the outcome weight alone, since the action weights rank what is ordered,
        not whether to order now."""
        return (self._raw_leave_weights(group) / np.float32(self.leave_scale)).astype(np.float32)
