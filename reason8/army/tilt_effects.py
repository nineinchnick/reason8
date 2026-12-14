"""What the general's forward tilt gained in the bot's own games, and how many games it
takes to tell.

The rows are `tools.army_lane_outcomes`' player-blocks: per player and 3-minute block,
the change of its side's extractor lead in its lane (``extractors_change``), and the
other outcomes. In explore games each player of the bot's side draws a tilt β for each
block with a known chance (``tilts``: game, team, block, beta, probability), which its
``general_decision`` events record (`drawn_tilts`).

`effects` fits one regression over all the bot's player-blocks,

    lane outcome = team-block constant + effect(β) + spillover x neighbours' mean β,

with one effect per β level the rows hold against β = 0, each block weighted by one over the chance
of its draw. The constant takes out what the whole side gained in the block, so that
teammates are each other's controls. `resampled` gives 95% intervals by drawing whole
games again, since the blocks of a game share its course.

`noise` measures, on games without a tilt, how far one block's outcome spreads after
the team-block constant (σ) and how much the blocks of one player go together (those
of one game add up to zero after the constant), then draws tilts at random over those
games (a placebo) to find how far the effect of β = 3 against β = 0 spreads by chance;
`games_needed` turns that into the games a given effect needs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from polars import col

from reason8.bot import events as bot_events

#: The β levels of the placebo draws of `noise`: those of the design.
LEVELS = (0, 1, 2, 3)
#: The effect the design's stop rule calls too small to matter: extractors per
#: player-block. An experiment states its own band (`verdict`).
NEGLIGIBLE = 0.1
Z_95 = 1.96
Z_POWER = 1.96 + 0.84  # 95% two-sided, 80% power
GROUP = ("game", "ally_team", "block")
SECOND = 30
MECHANICS_FROM = 270 * SECOND
MECHANICS_UNTIL = 480 * SECOND
#: The mechanics checks of the stop rule.
FORWARD_AT_3 = 0.05
METAL_RATIO = 1.10


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


def drawn_tilts(run_directory: Path) -> pl.DataFrame:
    """The β each team drew for each block, and its chance, from the ``general_decision``
    lines of the library's event files in a game's run folder; empty when it drew none.
    The lines are read as JSON, not through `reason8.bot.events`, so that the kind
    needs no record class here."""
    rows = {}
    for path in bot_events.find(run_directory):
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if '"general_decision"' not in line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a last line cut off by a crash
                if record.get("kind") != "general_decision" or record.get("block", -1) < 0:
                    continue
                rows.setdefault(
                    (record["team"], record["block"]), (record["beta"], record["beta_p"])
                )
    return pl.DataFrame(
        [
            {"team": team, "block": block, "beta": beta, "probability": probability}
            for (team, block), (beta, probability) in sorted(rows.items())
        ],
        schema={
            "team": pl.Int16,
            "block": pl.Int64,
            "beta": pl.Float64,
            "probability": pl.Float64,
        },
    )


def bot_blocks(blocks: pl.DataFrame, ai: str = "Reason8") -> pl.DataFrame:
    """The player-blocks of the bot's side."""
    return blocks.filter(col("ai") == ai)


def with_tilts(blocks: pl.DataFrame, tilts: pl.DataFrame, games: pl.DataFrame) -> pl.DataFrame:
    """The bot's player-blocks with their drawn β and its chance, and the mean β its
    neighbours (teammates whose home lanes touch) drew in the block."""
    tilts = tilts.select(
        "game",
        col("team").cast(pl.Int16),
        col("block").cast(pl.Int64),
        col("beta").round().cast(pl.Int64),
        col("probability").cast(pl.Float64),
    )
    neighbours = (
        games.select("game", "team", "neighbours")
        .explode("neighbours")
        .drop_nulls("neighbours")
        .join(
            tilts.rename({"team": "neighbours", "beta": "neighbour_beta"}).drop("probability"),
            on=["game", "neighbours"],
        )
        .group_by("game", "team", "block")
        .agg(col("neighbour_beta").mean())
    )
    return (
        blocks.join(tilts, on=["game", "team", "block"])
        .join(neighbours, on=["game", "team", "block"], how="left")
        .with_columns(col("neighbour_beta").fill_null(0.0))
    )


def levels_of(rows: pl.DataFrame) -> tuple[int, ...]:
    """The β levels drawn in `rows`, lowest first."""
    return tuple(rows["beta"].unique().sort().to_list())


def effects(
    rows: pl.DataFrame,
    outcome: str = "extractors_change",
    covariates: tuple[str, ...] = (),
    levels: tuple[int, ...] | None = None,
) -> dict[str, float]:
    """The regression's effects (module docs): ``effect_<level>`` for each of `levels`
    (by default those of `rows`) above the first, against it, and ``spillover`` per unit
    of the neighbours' mean β. `covariates`, columns known before the draw, take out what
    the state predicts: since β is drawn at random they narrow the intervals without
    moving the effects."""
    levels = levels or levels_of(rows)
    groups = rows.select(pl.struct(GROUP).rank("dense").alias("group"))["group"].to_numpy()
    weights = 1 / rows["probability"].to_numpy()
    beta = rows["beta"].to_numpy()
    columns = [(beta == level).astype(float) for level in levels[1:]]
    columns.append(rows["neighbour_beta"].to_numpy().astype(float))
    columns += [rows[name].cast(pl.Float64).to_numpy() for name in covariates]
    design = np.column_stack(columns)
    response = rows[outcome].cast(pl.Float64).to_numpy()
    design = _within(design, groups, weights)
    response = _within(response[:, None], groups, weights)[:, 0]
    root = np.sqrt(weights)
    solution, *_ = np.linalg.lstsq(design * root[:, None], response * root, rcond=None)
    names = [f"effect_{level}" for level in levels[1:]] + ["spillover"]
    return dict(zip(names, solution[: len(names)].tolist(), strict=True))


def resampled(
    rows: pl.DataFrame,
    outcome: str = "extractors_change",
    covariates: tuple[str, ...] = (),
    draws: int = 1000,
    seed: int = 0,
) -> dict[str, Interval]:
    """`effects` with 95% intervals from drawing whole games again (percentiles), at the
    levels of all of `rows` also when a draw misses one."""
    levels = levels_of(rows)
    estimate = effects(rows, outcome, covariates, levels)
    games = rows["game"].unique().sort().to_list()
    by_game = rows.partition_by("game", as_dict=True)
    generator = np.random.default_rng(seed)
    found = {name: [] for name in estimate}
    for _ in range(draws):
        chosen = generator.choice(len(games), len(games))
        sample = pl.concat(
            by_game[(games[index],)].with_columns(game=pl.lit(f"{draw}"))
            for draw, index in enumerate(chosen)
        )
        for name, value in effects(sample, outcome, covariates, levels).items():
            found[name].append(value)
    return {
        name: Interval(value, *np.percentile(found[name], [2.5, 97.5]).tolist())
        for name, value in estimate.items()
    }


def built_metal_slope(
    games: pl.DataFrame, tilts: pl.DataFrame, draws: int = 1000, seed: int = 0
) -> Interval:
    """How a player's built metal at 20:00 (its logarithm) goes with the mean β it drew
    in the blocks before then, against its teammates': the game-level check that lane
    gains add up to the economy. 95% interval from drawing whole games again."""
    mean_beta = tilts.group_by("game", col("team").cast(pl.Int16)).agg(col("beta").mean())
    rows = games.join(mean_beta, on=["game", "team"]).filter(col("built_metal_20") > 0)
    rows = rows.with_columns(log_metal=col("built_metal_20").log())

    def slope(frame: pl.DataFrame) -> float:
        centred = frame.with_columns(
            (col(name) - col(name).mean().over("game", "ally_team")).alias(name)
            for name in ("beta", "log_metal")
        )
        spread = (centred["beta"] ** 2).sum()
        return float((centred["beta"] * centred["log_metal"]).sum() / spread) if spread else 0.0

    estimate = slope(rows)
    names = rows["game"].unique().sort().to_list()
    by_game = rows.partition_by("game", as_dict=True)
    generator = np.random.default_rng(seed)
    found = []
    for _ in range(draws):
        chosen = generator.choice(len(names), len(names))
        found.append(
            slope(
                pl.concat(
                    by_game[(names[index],)].with_columns(game=pl.lit(f"{draw}"))
                    for draw, index in enumerate(chosen)
                )
            )
        )
    return Interval(estimate, *np.percentile(found, [2.5, 97.5]).tolist())


def forward_share(rows: pl.DataFrame, beta: int = 3) -> float:
    """The share of the bot's army metal on the enemy half in the blocks overlapping
    minutes 6-10 (from 4:30 and 7:30) drawn at `beta`: the stop rule's first mechanics
    check asks 5% at β = 3."""
    chosen = rows.filter(
        col("beta") == beta,
        col("from_frame") >= MECHANICS_FROM,
        col("from_frame") < MECHANICS_UNTIL,
    ).drop_nulls("forward_share")
    total = chosen["army_metal"].sum()
    return float((chosen["forward_share"] * chosen["army_metal"]).sum() / total) if total else 0.0


def built_metal_ratio(zero_arm: pl.DataFrame, barb_arm: pl.DataFrame, ai: str = "Reason8") -> float:
    """The bot side's mean built metal at 10:00 in the β = 0 arm over the arm with BARb's
    army (`tools.army_lane_outcomes`' player-games): the stop rule's other mechanics
    check asks it within ×1.10."""

    def side_metal(games: pl.DataFrame) -> float:
        return float(
            games.filter(col("ai") == ai).unique(["game", "ally_team"])["side_metal_10"].mean()
        )

    return side_metal(zero_arm) / side_metal(barb_arm)


def verdict(
    effect: Interval,
    metal: Interval,
    mechanics: bool | None = None,
    negligible: float = NEGLIGIBLE,
) -> str:
    """The stop rule's verdict on the effect of the highest β against β = 0 (extractors
    per player-block) and the built-metal check: ``pass`` when the interval leaves out 0,
    the built metal's slope has the same sign and the mechanics held; ``fail`` when the
    interval lies within ±`negligible`; else ``in between``. Mechanics unknown (None)
    hold back a pass, not a fail."""
    if -negligible <= effect.low and effect.high <= negligible:
        return "fail"
    excludes_zero = effect.low > 0 or effect.high < 0
    same_sign = np.sign(effect.estimate) == np.sign(metal.estimate)
    if excludes_zero and same_sign and mechanics:
        return "pass"
    return "in between"


@dataclass(frozen=True)
class Noise:
    games: int
    blocks: int
    raw_sigma: float
    sigma: float
    player_correlation: float
    placebo_se: float
    resampled_se: float
    naive_se: float

    @property
    def design_effect(self) -> float:
        """How many times the variance of the effect is that of independent blocks."""
        return (self.placebo_se / self.naive_se) ** 2


def noise(
    blocks: pl.DataFrame,
    games: pl.DataFrame,
    outcome: str = "extractors_change",
    covariates: tuple[str, ...] = (),
    placebos: int = 200,
    seed: int = 0,
    levels: tuple[int, ...] = LEVELS,
) -> Noise:
    """The spread of one player-block's outcome and its clustering (module docs), on the
    bot's player-blocks of games played without a tilt, with placebo tilts drawn from
    `levels`; the placebo effect is that of the highest level."""
    top = f"effect_{levels[-1]}"
    rows = blocks.drop_nulls([outcome, *covariates])
    groups = rows.select(pl.struct(GROUP).rank("dense").alias("group"))["group"].to_numpy()
    values = rows[outcome].cast(pl.Float64).to_numpy()
    ones = np.ones(len(values))
    residual = _within(values[:, None], groups, ones)[:, 0]
    if covariates:
        state = _within(
            np.column_stack([rows[name].cast(pl.Float64).to_numpy() for name in covariates]),
            groups,
            ones,
        )
        residual -= state @ np.linalg.lstsq(state, residual, rcond=None)[0]
    freedom = len(values) - groups.max() - len(covariates)
    sigma = float(np.sqrt((residual**2).sum() / freedom))
    residuals = rows.select(*GROUP, "team").with_columns(residual=pl.Series(residual))
    generator = np.random.default_rng(seed)
    placebo, resampled_se = [], float("nan")
    for draw in range(placebos):
        tilts = rows.select(
            "game",
            "team",
            "block",
            beta=pl.Series(np.asarray(levels)[generator.integers(0, len(levels), len(rows))]),
            probability=pl.lit(1 / len(levels)),
        )
        drawn = with_tilts(rows, tilts, games)
        placebo.append(effects(drawn, outcome, covariates, levels)[top])
        if draw == 0:
            interval = resampled(drawn, outcome, covariates, draws=200, seed=seed)[top]
            resampled_se = (interval.high - interval.low) / (2 * Z_95)
    per_level = len(rows) / len(levels)
    return Noise(
        games=rows["game"].n_unique(),
        blocks=len(rows),
        raw_sigma=float(values.std(ddof=1)),
        sigma=sigma,
        player_correlation=_pair_correlation(residuals, ["game", "team"]),
        placebo_se=float(np.std(placebo, ddof=1)),
        resampled_se=resampled_se,
        naive_se=sigma * np.sqrt(2 / per_level),
    )


def games_needed(measured: Noise, effect: float = NEGLIGIBLE, z: float = Z_POWER) -> float:
    """Explore games for an effect of β = 3 against β = 0 of `effect` to be `z` standard
    errors (80% power at 95% by default; `Z_95` for an interval of half-width `effect`),
    as many player-blocks per game as the measured games had."""
    return measured.games * (z * measured.placebo_se / effect) ** 2


def smallest_effect(measured: Noise, games: int = 100, z: float = Z_POWER) -> float:
    """The effect of β = 3 against β = 0 that `games` explore games find with 80% power at
    95%, in the outcome's units."""
    return z * measured.placebo_se * np.sqrt(measured.games / games)


def _within(values: np.ndarray, groups: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """`values` less their weighted mean within each group."""
    totals = np.zeros((groups.max() + 1, values.shape[1]))
    np.add.at(totals, groups, values * weights[:, None])
    weight_totals = np.bincount(groups, weights=weights)
    return values - totals[groups] / weight_totals[groups, None]


def _pair_correlation(residuals: pl.DataFrame, keys: list[str]) -> float:
    """The correlation of the residuals of two player-blocks sharing `keys`: their mean
    product over the mean square."""
    sums = residuals.group_by(keys).agg(
        col("residual").sum().alias("total"),
        (col("residual") ** 2).sum().alias("squares"),
        pl.len().alias("count"),
    )
    products = ((sums["total"] ** 2 - sums["squares"]) / 2).sum()
    pairs = (sums["count"] * (sums["count"] - 1) / 2).sum()
    mean_square = (residuals["residual"] ** 2).mean()
    return float(products / pairs / mean_square) if pairs else 0.0
