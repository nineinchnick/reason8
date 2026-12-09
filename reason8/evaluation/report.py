"""Compare the evaluated AI with its opponent, team by team, from `reason8 eval games`.

Usage::

    uv run reason8 eval report data/eval/reason8-vs-barb                    # at 10:00 and 20:00
    uv run reason8 eval report data/eval/reason8-vs-barb --at-seconds 300   # at 5:00
    uv run reason8 eval report data/eval/barb-vs-barb    # the A/A test

In the two games of a seed each AI plays every position once with the same faction
(`reason8.evaluation.games`), so every position, faction and seed gives a pair: the
evaluated AI's team and the opponent's team on the same spot. The evaluated AI is told
apart by its ally team, not by its name, so the A/A test (stock BARb on both sides) pairs
the same way.

For each measure the report gives the evaluated AI's geometric-mean share of the
opponent's (100% is equal), with a 95% Student's *t* interval on the per-game log shares:
games are independent (seeds are not pairs), and Student's *t* keeps the false-positive rate
close to 5%. The bot's economy should be at least BARb's at 10:00 and at 20:00: the interval
of the share should not lie below 100%. Every team is measured at the same game time from the
state files the games keep; the economy at each team's own first contact follows, for
information.

The A/A test sets how many seeds that takes. From the spread of the per-seed shares,
``seeds for 10%`` is the number of seeds at which a true 10% difference would be found
95% of the time with 80% power (a two-sided normal approximation).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl

from reason8.evaluation.fights import t_quantile
from reason8.evaluation.games import TEAMS_NAME, measure_again_many, result_paths
from reason8.game.positions import position_order
from reason8.game.unitdefs import game_unit_defs
from reason8.markdown import table

MEASURES = ("metal_income", "energy_income", "built_metal", "built_energy", "units")
AT_SECONDS = (600, 1200)  # the two minutes a comparison is judged at: 10:00 and 20:00
PAIR_KEY = ("seed", "faction", "position")


def _has_map(frame: pl.DataFrame) -> bool:
    return "map" in frame.columns and bool(frame["map"].is_not_null().any())


def _pair_key(frame: pl.DataFrame) -> tuple[str, ...]:
    return ("map", *PAIR_KEY) if _has_map(frame) else PAIR_KEY


def pairs(teams: pl.DataFrame) -> pl.DataFrame:
    """One row per (map when present,) seed, faction and position: the evaluated AI's measures
    and the opponent's (suffix ``_opponent``). The evaluated AI is the first ally team in
    game ``a`` and the second in game ``b``."""
    evaluated = (pl.col("game") == "a") == (pl.col("ally_team") == 0)
    key = _pair_key(teams)
    columns = [*key, "contact_frame", *MEASURES]
    ours = teams.filter(evaluated).select(*columns, "ai")
    theirs = teams.filter(~evaluated).select(*columns, pl.col("ai").alias("opponent"))
    return ours.join(theirs, on=key, suffix="_opponent")


def _log_shares(frame: pl.DataFrame, measure: str) -> np.ndarray:
    """Log share of the evaluated AI over the opponent, per game for team rows or per seed for
    paired rows."""
    map_cols = ("map",) if _has_map(frame) else ()
    if "game" in frame.columns and "ally_team" in frame.columns:
        evaluated = (pl.col("game") == "a") == (pl.col("ally_team") == 0)
        grouped = frame.group_by(*map_cols, "seed", "game").agg(
            pl.col(measure).filter(evaluated).sum().alias("ours"),
            pl.col(measure).filter(~evaluated).sum().alias("theirs"),
        )
    else:
        grouped = frame.group_by(*map_cols, "seed").agg(
            pl.col(measure).sum().alias("ours"),
            pl.col(f"{measure}_opponent").sum().alias("theirs"),
        )
    grouped = grouped.filter(pl.col("ours") > 0, pl.col("theirs") > 0)
    if grouped.is_empty():
        return np.array([], dtype=np.float64)
    return np.log(grouped["ours"].to_numpy() / grouped["theirs"].to_numpy())


def share_interval(frame: pl.DataFrame, measure: str) -> tuple[float, float, float]:
    """The geometric-mean share of the evaluated AI over its opponent and a 95% Student's *t*
    interval on the log shares (per game when given team rows, per seed when given pairs)."""
    log_shares = _log_shares(frame, measure)
    if log_shares.size == 0:
        return math.nan, math.nan, math.nan
    mean = float(log_shares.mean())
    if log_shares.size < 2:
        return math.exp(mean), math.nan, math.nan
    half = (
        t_quantile(log_shares.size - 1) * float(log_shares.std(ddof=1)) / math.sqrt(log_shares.size)
    )
    return math.exp(mean), math.exp(mean - half), math.exp(mean + half)


def seeds_for(frame: pl.DataFrame, measure: str, effect: float = 0.10) -> int | None:
    """Seeds needed to find a true `effect` (relative) difference, from the spread of the
    per-seed log share."""
    log_shares = _log_shares(frame, measure)
    if log_shares.size < 3:
        return None
    spread = float(np.std(log_shares, ddof=1))
    return math.ceil(((1.96 + 0.84) * spread / math.log(1 + effect)) ** 2)


def wilson_interval(wins: int, total: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score confidence interval (95% by default) for a binomial win rate."""
    if total <= 0:
        return math.nan, math.nan
    proportion = wins / total
    z_squared = z * z
    denominator = 1.0 + z_squared / total
    center = (proportion + z_squared / (2.0 * total)) / denominator
    margin = (z / denominator) * math.sqrt(
        (proportion * (1.0 - proportion) + z_squared / (4.0 * total)) / total
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _percent(value: float) -> str:
    return "-" if math.isnan(value) else f"{100 * value:.1f}%"


def _format_duration(seconds: float) -> str:
    total_seconds = round(seconds)
    minutes, remainder = divmod(total_seconds, 60)
    return f"{minutes}:{remainder:02d}"


def report(teams: pl.DataFrame, when: str = "at first contact") -> str:
    paired = pairs(teams)
    if paired.is_empty():
        return "No pairs: play both games of a seed first."
    ai = paired["ai"][0]
    opponent = paired["opponent"][0]
    seeds = paired["seed"].n_unique()
    maps = sorted(paired["map"].drop_nulls().unique().to_list()) if _has_map(paired) else []
    scope = f"{len(maps)} maps, {seeds} seeds" if len(maps) > 1 else f"{seeds} seeds"
    lines = [
        f"{ai} (evaluated) against {opponent}: {scope}, {paired.height} pairs of teams "
        "on the same position with the same faction.",
        "",
        f"## Economy {when}",
        "",
    ]
    rows = []
    for measure in MEASURES:
        share, low, high = share_interval(teams, measure)
        needed = seeds_for(paired, measure)
        rows.append(
            [
                measure,
                f"{paired[measure].mean():.1f}",
                f"{paired[f'{measure}_opponent'].mean():.1f}",
                f"{_percent(share)} ({_percent(low)}–{_percent(high)})",
                str(needed) if needed is not None else "",
            ]
        )
    lines += table(["measure", ai, opponent, f"{ai} / {opponent}", "seeds for 10%"], rows)
    contact = paired.select(
        pl.col("contact_frame").is_not_null().mean().alias("ours"),
        pl.col("contact_frame_opponent").is_not_null().mean().alias("theirs"),
        (pl.col("contact_frame").median() / 30).alias("ours_seconds"),
        (pl.col("contact_frame_opponent").median() / 30).alias("theirs_seconds"),
    ).row(0, named=True)
    lines += [
        "",
        f"Contact before the end of the game: {_percent(contact['ours'])} of {ai}'s teams, "
        f"{_percent(contact['theirs'])} of {opponent}'s; median contact at "
        f"{contact['ours_seconds'] or 0:.0f} s and {contact['theirs_seconds'] or 0:.0f} s.",
    ]
    if len(maps) > 1:
        map_rows = []
        for map_name in maps:
            map_teams = teams.filter(pl.col("map") == map_name)
            map_paired = paired.filter(pl.col("map") == map_name)
            metal_share, metal_low, metal_high = share_interval(map_teams, "metal_income")
            energy_share, energy_low, energy_high = share_interval(map_teams, "energy_income")
            built_share, built_low, built_high = share_interval(map_teams, "built_metal")
            map_rows.append(
                [
                    map_name,
                    str(map_paired.height),
                    f"{_percent(metal_share)} ({_percent(metal_low)}–{_percent(metal_high)})",
                    f"{_percent(energy_share)} ({_percent(energy_low)}–{_percent(energy_high)})",
                    f"{_percent(built_share)} ({_percent(built_low)}–{_percent(built_high)})",
                ]
            )
        lines += [
            "",
            "## By map",
            "",
            *table(["map", "pairs", "metal_income", "energy_income", "built_metal"], map_rows),
        ]
    lines += [
        "",
        "## By position (built metal)",
        "",
    ]
    rows = []
    unit_cols = ("map", "seed") if _has_map(paired) else ("seed",)
    for (faction, position), group in sorted(
        paired.group_by("faction", "position"),
        key=lambda item: (item[0][0], position_order(item[0][1])),
    ):
        if group.select(*unit_cols).n_unique() < 2:
            continue
        share, low, high = share_interval(group, "built_metal")
        rows.append(
            [
                faction,
                position,
                str(group.height),
                f"{group['built_metal'].mean():.0f}",
                f"{group['built_metal_opponent'].mean():.0f}",
                f"{_percent(share)} ({_percent(low)}–{_percent(high)})",
            ]
        )
    lines += table(["faction", "position", "pairs", ai, opponent, f"{ai} / {opponent}"], rows)
    return "\n".join(lines)


def _evaluated_ally_team(result: Mapping) -> int | None:
    teams = result.get("teams") or []
    if teams and "game" in teams[0]:
        return 0 if teams[0]["game"] == "a" else 1
    game_name = str(result.get("game", ""))
    if game_name.endswith("-a"):
        return 0
    if game_name.endswith("-b"):
        return 1
    return None


def load_outcomes(games_dir: Path) -> list[dict]:
    """Load recorded game outcomes from every successful ``result.json`` under `games_dir`."""
    records: list[dict] = []
    for result_path in result_paths(games_dir):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not result.get("ok") or not isinstance(result.get("outcome"), Mapping):
            continue
        records.append(
            {
                "map": result.get("map"),
                "full_game": bool(result.get("full_game")),
                "evaluated_ally_team": _evaluated_ally_team(result),
                "outcome": result["outcome"],
            }
        )
    return records


def _win_rate_row(label: str, records: Sequence[dict]) -> list[str]:
    wins = losses = draws = 0
    durations: list[float] = []
    for record in records:
        outcome = record["outcome"]
        end_frame = outcome.get("end_frame")
        if end_frame is not None:
            durations.append(float(end_frame) / 30.0)
        winners = outcome.get("winning_ally_teams") or []
        evaluated = record.get("evaluated_ally_team")
        if outcome.get("end_reason") == "gameover" and len(winners) == 1 and evaluated is not None:
            if winners[0] == evaluated:
                wins += 1
            else:
                losses += 1
        else:
            draws += 1
    total = wins + losses + draws
    decisive = wins + losses
    if decisive > 0:
        decisive_low, decisive_high = wilson_interval(wins, decisive)
        decisive_text = (
            f"{_percent(wins / decisive)} ({_percent(decisive_low)}–{_percent(decisive_high)})"
        )
    else:
        decisive_text = "-"
    overall_low, overall_high = wilson_interval(wins, total)
    overall_text = (
        f"{_percent(wins / total)} ({_percent(overall_low)}–{_percent(overall_high)})"
        if total > 0
        else "-"
    )
    median_duration = _format_duration(float(np.median(durations))) if durations else "-"
    return [
        label,
        str(total),
        str(wins),
        str(losses),
        str(draws),
        decisive_text,
        overall_text,
        median_duration,
    ]


def win_rate_report(records: Sequence[dict]) -> list[str]:
    """Render the ``## Win rate`` markdown section when any game ended by ``gameover`` or was
    played in ``--full-game`` mode."""
    if not records:
        return []
    has_relevant_outcome = any(
        record["outcome"].get("end_reason") == "gameover" or record.get("full_game")
        for record in records
    )
    if not has_relevant_outcome:
        return []
    rows = [_win_rate_row("overall", records)]
    maps = sorted({record["map"] for record in records if record.get("map")})
    if len(maps) > 1:
        for map_name in maps:
            map_records = [record for record in records if record.get("map") == map_name]
            rows.append(_win_rate_row(map_name, map_records))
    return [
        "## Win rate",
        "",
        *table(
            [
                "scope",
                "games",
                "wins",
                "losses",
                "draws/caps",
                "win rate (decisive)",
                "win rate (overall)",
                "median duration",
            ],
            rows,
        ),
    ]


def win_rate_lines(games_dir: Path) -> list[str]:
    """The ``## Win rate`` section for `games_dir`, or empty when not applicable."""
    return win_rate_report(load_outcomes(games_dir))


def contact_lines(teams: pl.DataFrame) -> list[str]:
    """The economy table at each team's own first contact."""
    paired = pairs(teams)
    if paired.is_empty():
        return []
    ai, opponent = paired["ai"][0], paired["opponent"][0]
    rows = []
    for measure in MEASURES:
        share, low, high = share_interval(teams, measure)
        rows.append([measure, f"{_percent(share)} ({_percent(low)}–{_percent(high)})"])
    return [
        "## For information: at each team's first contact",
        "",
        *table(["measure", f"{ai} / {opponent}"], rows),
    ]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("games", type=Path, help="folder of `reason8 eval games`")
    parser.add_argument(
        "--at-seconds",
        type=int,
        action="append",
        help="a game time every team is measured at; repeat for a report each "
        "(default 600 and 1200)",
    )
    parser.add_argument("--data-dir", default="data/bar", help="content dir with the game")
    parser.add_argument(
        "--game",
        default="Beyond All Reason test-32018-ad135b9",
        help="the game version the games were played with (for unit costs)",
    )


def run(args: argparse.Namespace) -> int:
    unit_defs = game_unit_defs(Path(args.data_dir).resolve(), args.game)
    timestamps = args.at_seconds or AT_SECONDS
    measured = measure_again_many(
        args.games, unit_defs, [at_seconds * 30 for at_seconds in timestamps]
    )
    lines = []
    for at_seconds in timestamps:
        teams = measured[at_seconds * 30]
        minutes, seconds = divmod(at_seconds, 60)
        lines += [report(teams, when=f"at {minutes}:{seconds:02d}"), ""]
    lines += contact_lines(pl.read_parquet(args.games / TEAMS_NAME))
    win_rate = win_rate_lines(args.games)
    if win_rate:
        lines += ["", *win_rate]
    print("\n".join(lines))
    return 0
