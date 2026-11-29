"""The tables of docs/research/player-objectives.md, from what `player_objectives` wrote.

Which per-player measures tell the team's result beyond the team's economy at the same
minute: for every minute of `MINUTES` and every role, a logistic model of the win on the
team's economy (`BASELINE`), and the same model with one measure more, both fitted on the
games of the training split and scored on the held-out games (validation and test, record
0016's split; no model is chosen on them). A player's measure enters as the difference to the
player at the same position of the other side (the two sides list the same roles in the same
order, ADR 0014), so that the position itself drops out; the team's economy as the log ratio
of the two teams'. Only games still running at the minute are used, and only what the state
held up to that minute.

The front's hold (`front_holds`) tests one claim directly: among front positions that fell,
does holding longer go with the team winning, at equal team economy before the fall?
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from reason8.analysis.player_objectives import BUILT_MILESTONES
from reason8.markdown import table
from reason8.replays.replay import GAME_SPEED

MINUTES = (5, 8, 10, 12, 15)
ROLES = ("front", "tech", "air", "sea")
#: The team's economy at a minute: what the model of the win starts from.
BASELINE = ("value_ratio", "metal_income_ratio", "energy_income_ratio")
HELD_OUT = ("validation", "test")
#: A measure is compared only where it differs between the two players in this share of rows.
MIN_NONZERO = 0.05
BOOTSTRAP = 1000
SEED = 0
FRAMES_PER_MINUTE = 60 * GAME_SPEED
#: The milestones whose reaching by the minute is a measure of its own.
MILESTONE_MEASURES = ("tech2", "moho", "fusion", "converter", "nano", "radar", "air", "geo")


def _markdown(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    return "\n".join(table(header, rows))


def role_group(role: pl.Expr) -> pl.Expr:
    """The four roles of the map metadata; a position listed as front and tech counts as
    front."""
    return pl.when(role == "front/tech").then(pl.lit("front")).otherwise(role)


def load(out_dir: Path) -> dict[str, pl.DataFrame]:
    return {
        name: pl.read_parquet(out_dir / f"{name}.parquet")
        for name in ("players", "minutes", "milestones", "teams")
    }


def player_measures(data: dict[str, pl.DataFrame], minutes: Sequence[int]) -> pl.DataFrame:
    """One row per player and minute of `minutes` (the game still running at it): position,
    result and every measure as of that minute, nothing from after it."""
    players = data["players"].with_columns(role_group(pl.col("role")).alias("role"))
    rows = data["minutes"].filter(pl.col("minute").is_in(list(minutes)))
    frame = pl.col("minute") * FRAMES_PER_MINUTE
    teams = data["teams"].select("replay", "team", "fell_frame", "breach_frame")
    marks = data["milestones"]
    reached = (
        rows.select("replay", "team", "minute")
        .join(
            marks.select("replay", "team", "key", pl.col("frame").alias("_m"), "end_frame"),
            on=["replay", "team"],
        )
        .filter(
            (pl.col("_m") <= pl.col("minute") * FRAMES_PER_MINUTE)
            # a strike counts once it is over: whether it is one depends on all its losses
            & (
                pl.col("end_frame").is_null()
                | (pl.col("end_frame") <= pl.col("minute") * FRAMES_PER_MINUTE)
            )
        )
        .group_by("replay", "team", "minute", "key")
        .agg(pl.len().alias("count"), pl.col("_m").min().alias("first"))
    )
    counts = reached.pivot(on="key", index=["replay", "team", "minute"], values="count")
    firsts = reached.filter(pl.col("key") == "tech2").select(
        "replay", "team", "minute", (pl.col("first") / FRAMES_PER_MINUTE).alias("tech2_minute")
    )
    measured = (
        rows.join(players, on=["replay", "team"])
        .filter(pl.col("last_frame") > frame)
        .join(teams, on=["replay", "team"], how="left")
        .join(counts, on=["replay", "team", "minute"], how="left")
        .join(firsts, on=["replay", "team", "minute"], how="left")
    )
    keys = [
        key
        for key in (
            *BUILT_MILESTONES,
            "eco_strike",
            "army_loss",
            "raid",
            "commander_lost",
            "first_kill",
        )
    ]
    for key in keys:
        if key not in measured.columns:
            measured = measured.with_columns(pl.lit(None, dtype=pl.UInt32).alias(key))
    team_value = pl.col("unit_value").sum().over("replay", "ally_team", "minute")
    measured = measured.with_columns(pl.col(keys).fill_null(0))
    return measured.with_columns(
        (pl.col("fell_frame").is_null() | (pl.col("fell_frame") > frame))
        .cast(pl.Float64)
        .alias("held"),
        (pl.col("breach_frame").is_null() | (pl.col("breach_frame") > frame))
        .cast(pl.Float64)
        .alias("unbreached"),
        (pl.min_horizontal(pl.col("fell_frame").fill_null(frame), frame) / FRAMES_PER_MINUTE).alias(
            "held_minutes"
        ),
        ((pl.col("killed_value") - pl.col("lost_enemy")) / 1000).alias("trade"),
        (pl.col("killed_value") / 1000).alias("killed"),
        (pl.col("lost_enemy") / 1000).alias("lost"),
        (pl.col("structures_killed") / 1000).alias("structures_lost"),
        (pl.col("enemy_near_mean").fill_null(0) / 1000).alias("enemy_tied"),
        (pl.col("enemy_near_mean").fill_null(0) / pl.col("enemy_army_mean"))
        .fill_nan(0)
        .fill_null(0)
        .alias("enemy_tied_share"),
        (pl.col("damage_dealt") / 1e4).alias("damage_dealt_10k"),
        (pl.col("damage_taken") / 1e4).alias("damage_taken_10k"),
        (pl.col("unit_value") / team_value).alias("value_share"),
        ((pl.col("metal_sent") + pl.col("energy_sent") / 60) / 1000).alias("sent"),
        pl.col("tech2_minute")
        .fill_null(pl.col("minute").cast(pl.Float64) + 1)
        .alias("tech2_minute"),
        *((pl.col(key) > 0).cast(pl.Float64).alias(f"has_{key}") for key in MILESTONE_MEASURES),
        pl.col("eco_strike").cast(pl.Float64).alias("eco_strikes"),
        pl.col("army_loss").cast(pl.Float64).alias("army_losses"),
        pl.col("raid").cast(pl.Float64).alias("raids"),
    )


#: Each measure, whether more of it is better for the player (for reading the sign), and what
#: it is.
MEASURES = {
    "held": "position not fallen yet (1/0)",
    "unbreached": "no enemy army of 1,000 or more has stood in the area yet (1/0)",
    "held_minutes": "minutes until it fell, up to the minute",
    "trade": "enemy value destroyed less own value lost to enemies, thousands",
    "killed": "enemy value destroyed, thousands",
    "lost": "own value lost to enemies, thousands",
    "structures_lost": "own structures lost to enemies, thousands",
    "enemy_tied": "mean enemy army value in its area so far, thousands",
    "enemy_tied_share": "the same as a share of the enemy's army",
    "damage_dealt_10k": "damage dealt to enemies, 10,000s",
    "damage_taken_10k": "damage taken from enemies, 10,000s",
    "value_share": "share of the team's unit value",
    "sent": "metal and energy / 60 given to allies by hand, thousands",
    "tech2_minute": "minute of the first tech 2 unit (minute + 1 if none yet)",
    **{f"has_{key}": f"has finished a {key} milestone (1/0)" for key in MILESTONE_MEASURES},
    "eco_strikes": "strikes on its economy so far",
    "army_losses": "strikes on its army so far",
    "raids": "strikes it dealt so far",
}


def team_economy(measures: pl.DataFrame) -> pl.DataFrame:
    """Per game and minute, the log ratios of side 0's team to side 1's: finished unit value,
    metal and energy income; and whether side 0 won."""
    teams = measures.group_by("replay", "minute", "position_side").agg(
        pl.col("unit_value").sum(),
        pl.col("metal_income").sum(),
        pl.col("energy_income").sum(),
        pl.col("won").first(),
        pl.col("split").first(),
    )
    first = teams.filter(pl.col("position_side") == 0)
    second = teams.filter(pl.col("position_side") == 1)
    joined = first.join(second, on=["replay", "minute"], suffix="_other")

    def ratio(name: str) -> pl.Expr:
        return ((pl.col(name) + 1).log() - (pl.col(f"{name}_other") + 1).log()).alias(
            f"{name}_ratio"
        )

    return joined.select(
        "replay",
        "minute",
        "split",
        ratio("unit_value").alias("value_ratio"),
        ratio("metal_income"),
        ratio("energy_income"),
        pl.col("won").cast(pl.Float64),
    ).drop_nulls("won")


def mirrored(measures: pl.DataFrame, names: Sequence[str]) -> pl.DataFrame:
    """Per game, minute and position of side 0, each of `names` less that of the player at
    the same place of side 1's list, with the role."""
    keep = ["replay", "minute", "position_index", "role", *names]
    first = measures.filter(pl.col("position_side") == 0).select(keep)
    second = measures.filter(pl.col("position_side") == 1).select(keep)
    joined = first.join(second, on=["replay", "minute", "position_index"], suffix="_other")
    return joined.filter(pl.col("role") == pl.col("role_other")).select(
        "replay",
        "minute",
        "role",
        *((pl.col(name) - pl.col(f"{name}_other")).alias(name) for name in names),
    )


# --- logistic regression with cluster-robust errors


def fit_logistic(features: np.ndarray, outcome: np.ndarray, iterations: int = 50) -> np.ndarray:
    """Maximum-likelihood coefficients (intercept first) by Newton's method, with a tiny ridge
    so that a constant column cannot make it diverge."""
    design = np.column_stack([np.ones(len(features)), features])
    beta = np.zeros(design.shape[1])
    ridge = 1e-6 * np.eye(design.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(design @ beta, -30, 30)))
        gradient = design.T @ (outcome - p)
        hessian = (design * (p * (1 - p))[:, None]).T @ design + ridge
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return beta


def predict(beta: np.ndarray, features: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones(len(features)), features])
    return 1 / (1 + np.exp(-np.clip(design @ beta, -30, 30)))


def robust_errors(
    beta: np.ndarray, features: np.ndarray, outcome: np.ndarray, clusters: np.ndarray
) -> np.ndarray:
    """Standard errors of `beta`, robust to rows of the same cluster (game) being related."""
    design = np.column_stack([np.ones(len(features)), features])
    p = predict(beta, features)
    bread = np.linalg.inv(
        (design * (p * (1 - p))[:, None]).T @ design + 1e-9 * np.eye(design.shape[1])
    )
    scores = design * (outcome - p)[:, None]
    _, inverse = np.unique(clusters, return_inverse=True)
    summed = np.zeros((inverse.max() + 1, design.shape[1]))
    np.add.at(summed, inverse, scores)
    meat = summed.T @ summed
    return np.sqrt(np.diag(bread @ meat @ bread))


def log_loss(p: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(outcome * np.log(p) + (1 - outcome) * np.log(1 - p))


def auc(score: np.ndarray, outcome: np.ndarray) -> float:
    from scipy.stats import rankdata

    positives = outcome == 1
    n_pos, n_neg = positives.sum(), (~positives).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def compare(rows: pl.DataFrame, measure: str | None, baseline: Sequence[str] = BASELINE) -> dict:
    """Fit the win on `baseline` and on `baseline` plus `measure` on the training games, score
    both on the held-out ones: the gain in log-loss per row (milli-nats, more is better) with
    a 95% interval from resampling held-out games, the measure's odds ratio per standard
    deviation of the training rows with a cluster-robust 95% interval, and the held-out AUC
    of the measure alone and of both models."""
    train = rows.filter(pl.col("split") == "train").drop_nulls(
        [*baseline, *([measure] if measure else [])]
    )
    test = rows.filter(pl.col("split").is_in(HELD_OUT)).drop_nulls(
        [*baseline, *([measure] if measure else [])]
    )
    if train.is_empty() or test.is_empty():
        return {"train_games": 0, "held_out_games": 0, "rows": 0}
    base_train, base_test = train.select(baseline).to_numpy(), test.select(baseline).to_numpy()
    y_train, y_test = train["won"].to_numpy(), test["won"].to_numpy()
    beta0 = fit_logistic(base_train, y_train)
    p0 = predict(beta0, base_test)
    result = {
        "train_games": train["replay"].n_unique(),
        "held_out_games": test["replay"].n_unique(),
        "rows": test.height,
        "auc_baseline": auc(p0, y_test),
        "loss_baseline": float(log_loss(p0, y_test).mean()),
    }
    if measure is None:
        return result
    scale = float(train[measure].std() or 0)
    # a measure that differs between the two players in few rows cannot be fitted reliably
    if not scale or not np.isfinite(scale) or (train[measure] != 0).mean() < MIN_NONZERO:
        return result | {"scale": 0.0}
    x_train = np.column_stack([base_train, train[measure].to_numpy() / scale])
    x_test = np.column_stack([base_test, test[measure].to_numpy() / scale])
    beta1 = fit_logistic(x_train, y_train)
    errors = robust_errors(beta1, x_train, y_train, train["replay"].to_numpy())
    p1 = predict(beta1, x_test)
    gain = log_loss(p0, y_test) - log_loss(p1, y_test)
    games = test["replay"].to_numpy()
    _, inverse = np.unique(games, return_inverse=True)
    per_game = np.bincount(inverse, gain)
    rows_per_game = np.bincount(inverse)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(per_game), (BOOTSTRAP, len(per_game)))
    resampled = per_game[draws].sum(axis=1) / rows_per_game[draws].sum(axis=1)
    coefficient, error = beta1[-1], errors[-1]
    return result | {
        "scale": scale,
        "gain": float(gain.mean() * 1000),
        "gain_low": float(np.percentile(resampled, 2.5) * 1000),
        "gain_high": float(np.percentile(resampled, 97.5) * 1000),
        "odds": float(np.exp(coefficient)),
        "odds_low": float(np.exp(coefficient - 1.96 * error)),
        "odds_high": float(np.exp(coefficient + 1.96 * error)),
        "auc_alone": auc(test[measure].to_numpy(), y_test),
        "auc_with": auc(p1, y_test),
    }


def player_rows(measures: pl.DataFrame, economy: pl.DataFrame) -> pl.DataFrame:
    """The mirrored player measures joined with their game's team economy and result."""
    return mirrored(measures, list(MEASURES)).join(economy, on=["replay", "minute"])


# --- the tables


def _interval(value: float, low: float, high: float, digits: int = 1) -> str:
    return f"{value:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"


def sample_table(data: dict[str, pl.DataFrame]) -> str:
    games = data["players"].unique("replay")
    ended = games.filter(pl.col("last_frame") < 20 * FRAMES_PER_MINUTE)
    rows = [["games", games.height], ["ended before 20:00 in the state", ended.height]]
    for minute in (*MINUTES, 20):
        rows.append(
            [
                f"still running at {minute}:00",
                games.filter(pl.col("last_frame") > minute * FRAMES_PER_MINUTE).height,
            ]
        )
    by_split = games.group_by("split").len().sort("split")
    rows += [[f"split {row['split']}", row["len"]] for row in by_split.iter_rows(named=True)]
    return _markdown(["", "games"], rows)


def milestone_table(data: dict[str, pl.DataFrame]) -> str:
    """Per milestone: the share of player-games that reached it in the first 20 minutes (or
    the game's end), its median time, and per role the share."""
    players = data["players"].with_columns(role_group(pl.col("role")).alias("role"))
    marks = data["milestones"].join(players.select("replay", "team", "role"), on=["replay", "team"])
    total = players.height
    per_role = players.group_by("role").len()
    rows = []
    keys = (
        *BUILT_MILESTONES,
        "first_kill",
        "first_loss",
        "first_enemy_loss",
        "commander_kill",
        "commander_lost",
        "eco_strike",
        "army_loss",
        "raid",
        "team_died",
        "resign",
    )
    for key in keys:
        some = marks.filter(pl.col("key") == key)
        first = some.group_by("replay", "team", "role").agg(pl.col("frame").min(), pl.len())
        shares = []
        for role in ROLES:
            n = per_role.filter(pl.col("role") == role)["len"].sum()
            shares.append(f"{first.filter(pl.col('role') == role).height / n:.0%}" if n else "")
        median = first["frame"].median()
        rows.append(
            [
                f"`{key}`",
                f"{first.height / total:.0%}",
                f"{some.height / total:.2f}",
                _clock(median) if median is not None else "",
                *shares,
            ]
        )
    return _markdown(["milestone", "players", "per player", "median first", *ROLES], rows)


def _clock(frame: float) -> str:
    seconds = int(round(frame / GAME_SPEED))
    return f"{seconds // 60}:{seconds % 60:02d}"


def strike_table(data: dict[str, pl.DataFrame]) -> str:
    marks = data["milestones"].filter(pl.col("key").is_in(["eco_strike", "army_loss", "raid"]))
    games = data["players"]["replay"].n_unique()
    rows = []
    for key in ("eco_strike", "army_loss"):
        some = marks.filter(pl.col("key") == key)
        shown = some.filter(pl.col("share") >= 0.25)
        causes = some.group_by("cause").len().sort("len", descending=True)
        rows.append(
            [
                f"`{key}`",
                f"{some.height / games:.1f}",
                f"{shown.height / games:.1f}",
                f"{some['value'].median():.0f}",
                f"{some['share'].median():.2f}",
                ", ".join(
                    f"{row['cause']} {row['len'] / some.height:.0%}"
                    for row in causes.iter_rows(named=True)
                ),
            ]
        )
    return _markdown(
        ["strike", "per game", "shown (share ≥ 0.25)", "median value", "median share", "cause"],
        rows,
    )


def baseline_table(economy: pl.DataFrame) -> str:
    rows = []
    for minute in MINUTES:
        at = economy.filter(pl.col("minute") == minute)
        result = compare(at, None)
        alone = {}
        for name in BASELINE:
            held = at.filter(pl.col("split").is_in(HELD_OUT))
            alone[name] = auc(held[name].to_numpy(), held["won"].to_numpy())
        rows.append(
            [
                f"{minute}:00",
                result["held_out_games"],
                f"{alone['value_ratio']:.3f}",
                f"{alone['metal_income_ratio']:.3f}",
                f"{alone['energy_income_ratio']:.3f}",
                f"{result['auc_baseline']:.3f}",
                f"{result['loss_baseline']:.3f}",
            ]
        )
    return _markdown(
        [
            "minute",
            "held-out games",
            "AUC value",
            "AUC metal income",
            "AUC energy income",
            "AUC model",
            "log-loss",
        ],
        rows,
    )


def measure_results(rows: pl.DataFrame) -> pl.DataFrame:
    """`compare` for every measure, role and minute."""
    results = []
    for minute in MINUTES:
        for role in ROLES:
            at = rows.filter((pl.col("minute") == minute) & (pl.col("role") == role))
            if at.is_empty():
                continue
            for measure in MEASURES:
                result = compare(at, measure)
                if "gain" in result:
                    results.append({"minute": minute, "role": role, "measure": measure, **result})
    return pl.DataFrame(results)


def measure_table(results: pl.DataFrame, minute: int) -> str:
    """For one minute: per measure and role, the held-out gain in log-loss over the economy
    alone, with its interval, and the odds ratio per standard deviation."""
    rows = []
    for measure in MEASURES:
        cells = [f"`{measure}`"]
        for role in ROLES:
            found = results.filter(
                (pl.col("minute") == minute)
                & (pl.col("role") == role)
                & (pl.col("measure") == measure)
            )
            if found.is_empty():
                cells.append("")
                continue
            row = found.row(0, named=True)
            mark = "**" if row["gain_low"] > 0 else ""
            gain = f"{row['gain']:+.1f} ({row['gain_low']:+.1f} to {row['gain_high']:+.1f})"
            cells.append(f"{mark}{gain}{mark}; OR {row['odds']:.2f}")
        rows.append(cells)
    return _markdown(["measure", *ROLES], rows)


def alone_table(results: pl.DataFrame, minute: int) -> str:
    """For one minute: the held-out AUC of each measure alone and with the economy, per role."""
    rows = []
    for measure in MEASURES:
        cells = [f"`{measure}`"]
        for role in ROLES:
            found = results.filter(
                (pl.col("minute") == minute)
                & (pl.col("role") == role)
                & (pl.col("measure") == measure)
            )
            if found.is_empty():
                cells.append("")
                continue
            row = found.row(0, named=True)
            cells.append(
                f"{row['auc_alone']:.2f} / {row['auc_with']:.3f} ({row['auc_baseline']:.3f})"
            )
        rows.append(cells)
    return _markdown(["measure", *ROLES], rows)


def front_holds(
    measures_all: pl.DataFrame, economy: pl.DataFrame, data: dict[str, pl.DataFrame]
) -> str:
    """Front positions that fell after `CONTROL_MINUTE` and before 19:00, in games that ran on
    for at least two minutes after the fall: the win against the minutes held, at equal team
    economy at `CONTROL_MINUTE` (before every fall of the sample) and at the minute of the
    fall."""
    control = 5
    players = data["players"].with_columns(role_group(pl.col("role")).alias("role"))
    teams = data["teams"].select("replay", "team", "fell_frame", "fell_by")
    fronts = (
        players.filter(pl.col("role") == "front")
        .join(teams, on=["replay", "team"])
        .with_columns((pl.col("fell_frame") / FRAMES_PER_MINUTE).alias("fell_minute"))
    )
    side0 = economy.filter(pl.col("minute") == control).select(
        "replay", *BASELINE, pl.col("won").alias("side0_won")
    )
    # the economy from the player's own side: side 1's ratios are side 0's negated
    oriented = fronts.join(side0, on="replay").with_columns(
        *(
            pl.when(pl.col("position_side") == 0)
            .then(pl.col(name))
            .otherwise(-pl.col(name))
            .alias(name)
            for name in BASELINE
        ),
        pl.col("won").cast(pl.Float64),
    )
    fell = oriented.filter(
        (pl.col("fell_minute") > control)
        & (pl.col("fell_minute") <= 19)
        & (pl.col("last_frame") >= pl.col("fell_frame") + 2 * FRAMES_PER_MINUTE)
    )
    never = oriented.filter(
        pl.col("fell_frame").is_null() & (pl.col("last_frame") >= 20 * FRAMES_PER_MINUTE)
    )
    lines = []
    base = fit_logistic(oriented.select(BASELINE).to_numpy(), oriented["won"].to_numpy())

    def excess(group: pl.DataFrame) -> tuple[float, float, float]:
        expected = predict(base, group.select(BASELINE).to_numpy())
        observed = group["won"].to_numpy()
        difference = observed - expected
        rng = np.random.default_rng(SEED)
        games = group["replay"].to_numpy()
        _, inverse = np.unique(games, return_inverse=True)
        per_game = np.bincount(inverse, difference)
        counts = np.bincount(inverse)
        draws = rng.integers(0, len(per_game), (BOOTSTRAP, len(per_game)))
        sampled = per_game[draws].sum(axis=1) / counts[draws].sum(axis=1)
        return (
            float(difference.mean()),
            float(np.percentile(sampled, 2.5)),
            float(np.percentile(sampled, 97.5)),
        )

    bins = [(5, 8), (8, 11), (11, 14), (14, 19)]
    rows = []
    for low, high in bins:
        group = fell.filter((pl.col("fell_minute") > low) & (pl.col("fell_minute") <= high))
        if group.is_empty():
            continue
        value, lower, upper = excess(group)
        rows.append(
            [
                f"fell {low}:00 to {high}:00",
                group.height,
                f"{group['won'].mean():.1%}",
                f"{predict(base, group.select(BASELINE).to_numpy()).mean():.1%}",
                _interval(value * 100, lower * 100, upper * 100),
            ]
        )
    value, lower, upper = excess(never)
    rows.append(
        [
            "never fell in 20 minutes",
            never.height,
            f"{never['won'].mean():.1%}",
            f"{predict(base, never.select(BASELINE).to_numpy()).mean():.1%}",
            _interval(value * 100, lower * 100, upper * 100),
        ]
    )
    lines.append(
        _markdown(
            [
                "front positions",
                "players",
                "team won",
                f"expected from the economy at {control}:00",
                "excess, points",
            ],
            rows,
        )
    )

    # the minutes held, among those that fell, with the economy before and at the fall
    def odds_per_minute(group: pl.DataFrame, names: Sequence[str]) -> str:
        x = group.select(*names, "fell_minute").to_numpy()
        y = group["won"].to_numpy()
        beta = fit_logistic(x, y)
        error = robust_errors(beta, x, y, group["replay"].to_numpy())[-1]
        low, high = np.exp(beta[-1] - 1.96 * error), np.exp(beta[-1] + 1.96 * error)
        return _interval(np.exp(beta[-1]), low, high, 3)

    at_fall = economy.select(
        "replay",
        pl.col("minute").alias("_fall_minute"),
        *(pl.col(name).alias(f"{name}_fall") for name in BASELINE),
    )
    with_fall = (
        fell.with_columns(pl.col("fell_minute").floor().cast(pl.Int32).alias("_fall_minute"))
        .join(at_fall, on=["replay", "_fall_minute"])
        .with_columns(
            pl.when(pl.col("position_side") == 0)
            .then(pl.col(f"{name}_fall"))
            .otherwise(-pl.col(f"{name}_fall"))
            .alias(f"{name}_fall")
            for name in BASELINE
        )
    )
    fall_names = [f"{name}_fall" for name in BASELINE]
    model_rows = []
    for label, group in (
        ("all that fell", with_fall),
        ("commander killed", with_fall.filter(pl.col("fell_by") == "commander")),
        ("structures destroyed", with_fall.filter(pl.col("fell_by") == "structures")),
    ):
        model_rows.append(
            [
                label,
                group.height,
                odds_per_minute(group, BASELINE),
                odds_per_minute(group, fall_names),
            ]
        )
    # does holding longer go with the team's economy growing against the enemy's?
    growth = with_fall.with_columns(
        (pl.col("value_ratio_fall") - pl.col("value_ratio")).alias("growth")
    )
    slope = np.polyfit(growth["fell_minute"].to_numpy(), growth["growth"].to_numpy(), 1)[0]
    lines.append(
        _markdown(
            [
                "fronts that fell",
                "players",
                f"odds ratio per minute held, economy at {control}:00",
                "the same, economy at the minute of the fall",
            ],
            model_rows,
        )
    )
    lines.append(
        f"Team value ratio from {control}:00 to the fall, change per minute held: {slope:+.4f} "
        f"(log ratio; {fell.height} fronts)."
    )
    by = fell.group_by("fell_by").len().sort("fell_by")
    lines.append(
        "Fell by: "
        + ", ".join(f"{row['fell_by']} {row['len']}" for row in by.iter_rows(named=True))
        + f"; front players in all: {fronts.height}, that fell in 20 minutes: "
        f"{fronts.filter(pl.col('fell_frame').is_not_null()).height}."
    )
    return "\n\n".join(lines)


def report(out_dir: Path) -> str:
    data = load(out_dir)
    measures = player_measures(data, tuple(range(1, 21)))
    economy = team_economy(measures)
    rows = player_rows(measures.filter(pl.col("minute").is_in(list(MINUTES))), economy)
    results = measure_results(rows)
    results.write_parquet(out_dir / "results.parquet")
    parts = [
        "## Sample\n\n" + sample_table(data),
        "## Milestones\n\n" + milestone_table(data),
        "## Strikes\n\n" + strike_table(data),
        "## The team's economy alone\n\n" + baseline_table(economy),
    ]
    for minute in MINUTES:
        parts.append(
            f"## Gain over the economy at {minute}:00 (milli-nats per row; OR per SD)\n\n"
            + measure_table(results, minute)
        )
    for minute in (5, 10, 15):
        parts.append(
            f"## AUC alone / with the economy (economy alone) at {minute}:00\n\n"
            + alone_table(results, minute)
        )
    parts.append("## The front's hold\n\n" + front_holds(measures, economy, data))
    return "\n\n".join(parts)
