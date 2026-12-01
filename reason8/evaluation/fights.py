"""Measure every threat's fight and every game's economy, and tell two runs apart.

Usage::

    # one run: each measure per game with a 95% interval
    uv run reason8 eval fights data/eval/army-on-policy-cap1-no-limits-20
    # two runs: the difference of every measure, and whether the runs differ
    uv run reason8 eval fights data/eval/army-off-... data/eval/army-on-...
    # the null test: a run against its repeat (the same build and setup) should not differ
    uv run reason8 eval fights data/eval/barb-off data/eval/barb-off-repeat

A game's numbers spread widely between repeats of the same seed: neither BARb nor the bot
plays a seed the same way twice, and the difference grows with game time
(`docs/research/measuring-fights.md`). This pass measures what the army does where it
happens, at every threat, and earlier and narrower outcomes of the game, so that a
comparison needs fewer games.

**Threats** are those of the army table (`reason8.analysis.army.threat_events`, sightings
in sight only as the bot has them): a run of events of one kind to one team with no gap
longer than a minute. For each threat to a team, from the game's state tables:

``lost_value``, ``structures_lost``, ``extractors_lost``
    the value (metal plus a sixtieth of energy) of the team's finished units the enemy
    destroyed, and how many structures and extractors, from the threat's first event to
    `AFTER_SECONDS` after its last, within `AROUND` map units of any of its events;
``killed_value``
    the value of the enemy's units the team's side destroyed in the same span and place;
``enemy_value``, ``enemy_died_value``, ``enemy_left_value``
    the enemy army in the team's sight within `AROUND` of the threat's last event at that
    event, and of it what was destroyed, or had left that circle, `AFTER_SECONDS` later;
``army_before``, ``army_after``
    the value of the team's own fighters within `AROUND` of the threat's first event at
    that event and `ARRIVE_SECONDS` later: how much army came;
``answered``, ``first_send_s``
    with the army model, whether it sent units to the threat and how long after the
    threat's first event (the library's threat of the same team and kind beginning within
    `MATCH_SECONDS` of it, from the library's event file, or its engine log).

**Measures** are taken per game, of the evaluated AI's teams (`reason8.evaluation.games`):
the fight measures over all their threats (`FIGHT_MEASURES`), and the economy measures
(`ECONOMY_MEASURES`), the shares against the opponent's teams of the same game on a log
scale. Games are the unit: a game's threats share its course and are not independent.

**Comparing two runs**, every measure's difference (the second run's minus the first's; for
shares their ratio) gets a 95% interval (Welch's, the games of each run independent), and
the runs differ in a measure when the interval leaves out no difference. Seeds and sides
are not paired: games of the same seed are no more alike than any two
(`docs/research/measuring-fights.md`). Each measure also gets the smallest true difference
10, 20 and 40 games per run would find 95% of the time with 80% power, from the spread of
its per-game values in both runs. A run against its repeat is the null test: about one
measure in 20 differs by chance.

Threats the army model sent to are the larger ones, so the fights of answered and
unanswered threats are not compared with each other; runs are compared over all threats.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from reason8.analysis import army as analysis
from reason8.analysis.player_objectives import _lives
from reason8.bot import army_answers, events
from reason8.context import army as context_army
from reason8.context import entities
from reason8.evaluation import breakdown
from reason8.evaluation.games import RESULT_NAME
from reason8.game.unitdefs import game_unit_defs
from reason8.headless import tables
from reason8.markdown import table
from reason8.paths import data_dir
from reason8.replays.replay import GAME_SPEED

AROUND = analysis.AROUND_THREAT
AFTER_SECONDS = 30
ARRIVE_SECONDS = 30
MATCH_SECONDS = 5
SPAN = analysis.SPAN_FRAMES
ECONOMY_MINUTES = (4, 10, 15, 20)
EARLY_MINUTE = 10
POWER_GAMES = (10, 20, 40)
Z_POWER = 1.96 + 0.84  # 95% two-sided, 80% power


@dataclass(frozen=True)
class Measure:
    name: str
    text: str
    share: bool = False  # a log share against the opponent: compared as a ratio


FIGHT_MEASURES = (
    Measure("threats_per_team", "threats per team"),
    Measure("lost_per_threat", "value lost per threat"),
    Measure("killed_per_threat", "enemy value killed per threat"),
    Measure("exchange", "share of the value destroyed at threats that was the enemy's"),
    Measure("extractors_lost_per_threat", "extractors lost per threat"),
    Measure("structures_lost_per_threat", "structures lost per threat"),
    Measure("enemy_gone", "share of the enemy army at a threat gone 30 s later"),
    Measure("enemy_died", "share of the enemy army at a threat destroyed 30 s later"),
    Measure("army_came_per_threat", "own fighters' value that came within 30 s"),
    Measure("sent", "share of threats the army model sent to"),
    Measure("first_send_s", "seconds to the army model's first send, median"),
    Measure("units_taken_per_team", "units the army model took from BARb, per team"),
)
ECONOMY_MEASURES = (
    *(
        Measure(f"built_metal_{minute}", f"built metal at {minute}:00, share", share=True)
        for minute in ECONOMY_MINUTES
    ),
    Measure(f"fighters_{EARLY_MINUTE}", f"fighters' value at {EARLY_MINUTE}:00, share", True),
    Measure(f"lost_at_home_{EARLY_MINUTE}", f"value lost at home by {EARLY_MINUTE}:00, per team"),
    Measure(f"extractors_{EARLY_MINUTE}", f"extractors standing at {EARLY_MINUTE}:00, per team"),
    Measure("extractors_mean", "extractors standing, mean of the minutes, per team"),
    Measure("enemy_side", "land army's time on the enemy's side"),
)
MEASURES = (*FIGHT_MEASURES, *ECONOMY_MEASURES)


# --- the game as the army table has it


class Settings:
    """What every game's threats need: unit classes, the policy table's vocabulary, the
    metal spots, and unit values by kind."""

    def __init__(self, data: Path, kinds: pl.DataFrame, metal: Mapping[str, float]):
        from reason8.bot.army_inputs import _unit_classes

        policy = data / "datasets" / analysis.POLICY_TABLE
        types = pl.read_parquet(policy / "unit_types.parquet").sort("type")
        self.vocabulary = types["unit_def"].to_list()
        self.extractors = types.filter("extractor")["unit_def"].to_list()
        self.spots = pl.read_parquet(policy / "metal_spots.parquet")
        self.unit_class, _ = _unit_classes(data)
        self.kinds = kinds
        self.metal = metal


def load_game(stem: Path, settings: Settings) -> tuple[analysis.Game, dict[str, pl.DataFrame]]:
    """The game's state tables and the army table's view of it."""
    found = tables.read_game(stem)
    rows = found["game"]
    name = rows["replay"][0]
    moving = (
        rows.select("replay", "unit_defs")
        .explode("unit_defs")
        .unnest("unit_defs")
        .select("replay", pl.col("name").alias("unit_def"), (~pl.col("static")).alias("moves"))
    )
    timelines = entities.timelines(
        found["events"],
        found["units"],
        found["features"],
        found["reclaim"],
        found["visibility"],
        found["work"],
        moving,
        pl.DataFrame({"replay": [name], "match_id": [0]}),
    )
    teams = {int(row["team"]): int(row["ally_team"]) for row in rows["teams"][0] if not row["gaia"]}
    spots = settings.spots.filter(pl.col("map") == rows["map"][0]).select("spot", "x", "z", "metal")
    game = analysis.Game(
        timelines, teams, settings.unit_class, settings.vocabulary, settings.extractors, spots
    )
    return game, found


def threat_rows(
    game: analysis.Game, events: pl.DataFrame, deaths: pl.DataFrame, last_frame: int
) -> pl.DataFrame:
    """One row per threat of `events` (`threat_events`) with what happened at it (module
    docs). `deaths` are the game's units destroyed by the enemy (`breakdown`): frame, team,
    kind, static, lost_value, x, z and killer (team)."""
    ally = game.teams
    death_frame = deaths["frame"].to_numpy().astype(np.int64)
    death_team = deaths["team"].to_numpy().astype(np.int64)
    death_ally = np.array([ally.get(int(team), -1) for team in death_team])
    killer_ally = np.array(
        [ally.get(int(team), -2) if team is not None else -2 for team in deaths["killer"]]
    )
    death_x = deaths["x"].to_numpy().astype(np.float64)
    death_z = deaths["z"].to_numpy().astype(np.float64)
    death_value = deaths["lost_value"].to_numpy().astype(np.float64)
    death_static = deaths["static"].fill_null(False).to_numpy()
    death_extractor = (deaths["kind"] == "extractor").fill_null(False).to_numpy()
    fighters = game.is_army & (game.life_class != analysis.classes.SCOUT)
    after = AFTER_SECONDS * GAME_SPEED
    rows = []
    for (team, kind, _), group in events.group_by("team", "kind", "run", maintain_order=True):
        team = int(team)
        own_ally = ally[team]
        frames = group["frame"].to_numpy()
        xs, zs = group["x"].to_numpy(), group["z"].to_numpy()
        first, last = int(frames[0]), int(frames[-1])
        until = min(last + after, last_frame)
        inside = (death_frame >= first) & (death_frame <= until)
        index = np.nonzero(inside)[0]
        near = np.zeros(index.size, bool)
        if index.size:
            distance = np.sqrt(
                (death_x[index, None] - xs[None, :]) ** 2
                + (death_z[index, None] - zs[None, :]) ** 2
            ).min(axis=1)
            near = distance <= AROUND
        index = index[near]
        own = death_team[index] == team
        enemy = (death_ally[index] != own_ally) & (killer_ally[index] == own_ally)
        lost = index[own]

        # the enemy army in sight at the last event, and where it was AFTER_SECONDS later
        lives, ex, ez, los = game.visible_enemies(own_ally, last)
        armed = los & fighters[lives] if lives.size else np.zeros(0, bool)
        close = armed & (np.hypot(ex - xs[-1], ez - zs[-1]) <= AROUND)
        seen = lives[close]
        died = game.life_until[seen] <= until
        later_x, later_z = game.places(seen, until) if seen.size else (np.zeros(0), np.zeros(0))
        left = ~died & (np.hypot(later_x - xs[-1], later_z - zs[-1]) > AROUND)
        seen_value = game.life_metal[seen]

        rows.append(
            {
                "team": team,
                "kind": kind,
                "first": first,
                "last": last,
                "events": int(frames.size),
                "x": float(xs[0]),
                "z": float(zs[0]),
                "lost_value": float(death_value[lost].sum()),
                "structures_lost": int(death_static[lost].sum()),
                "extractors_lost": int(death_extractor[lost].sum()),
                "killed_value": float(death_value[index[enemy]].sum()),
                "enemy_value": float(seen_value.sum()),
                "enemy_died_value": float(seen_value[died].sum()),
                "enemy_left_value": float(seen_value[left].sum()),
                "army_before": army_near(game, fighters, team, xs[0], zs[0], first),
                "army_after": army_near(
                    game,
                    fighters,
                    team,
                    xs[0],
                    zs[0],
                    min(first + ARRIVE_SECONDS * GAME_SPEED, last_frame),
                ),
            }
        )
    return pl.DataFrame(rows, schema=THREAT_SCHEMA)


def army_near(
    game: analysis.Game, fighters: np.ndarray, team: int, x: float, z: float, frame: int
) -> float:
    """The value of `team`'s finished fighters within `AROUND` of (x, z) at `frame`."""
    mine = fighters & (game.life_team == team) & game.alive(frame) & (game.life_finished <= frame)
    wanted = np.nonzero(mine)[0]
    if wanted.size == 0:
        return 0.0
    unit_x, unit_z = game.places(wanted, frame)
    close = np.hypot(unit_x - x, unit_z - z) <= AROUND
    return float(game.life_metal[wanted][close].sum())


THREAT_SCHEMA = {
    "team": pl.Int32,
    "kind": pl.String,
    "first": pl.Int64,
    "last": pl.Int64,
    "events": pl.Int32,
    "x": pl.Float64,
    "z": pl.Float64,
    "lost_value": pl.Float64,
    "structures_lost": pl.Int32,
    "extractors_lost": pl.Int32,
    "killed_value": pl.Float64,
    "enemy_value": pl.Float64,
    "enemy_died_value": pl.Float64,
    "enemy_left_value": pl.Float64,
    "army_before": pl.Float64,
    "army_after": pl.Float64,
}


def model_answers(infolog: Path) -> tuple[dict[int, dict], dict[int, dict]]:
    """Per team, the army model's threats and answers (`army_answers.count_event`) from the
    game's event files next to `infolog`, or from the engine log when it has none, and its
    totals of units taken and returned."""
    counts: dict[int, dict] = {}
    if not infolog.is_file() and not events.event_files(infolog.parent):
        return {}, {}
    for event in events.load(infolog).events:
        if event.team >= 0 and (event.kind in events.ARMY_KINDS or event.kind == "model"):
            if event.kind == "model" and event.role != "army":
                continue
            army_answers.count_event(counts, event)
    totals = {team: found["totals"] for team, found in counts.items() if found["totals"]}
    return counts, totals


def with_answers(threats: pl.DataFrame, counts: Mapping[int, dict]) -> pl.DataFrame:
    """`threats` with ``answered`` and ``first_send_s``: whether the army model sent units to
    the library's threat of the same team and kind that began within `MATCH_SECONDS`, and
    how long after the threat's first event."""
    answered, first_send = [], []
    window = MATCH_SECONDS * GAME_SPEED
    for team, kind, first in threats.select("team", "kind", "first").iter_rows():
        found = counts.get(team)
        if found is None or found["model"] is None:
            answered.append(None)
            first_send.append(None)
            continue
        candidates = [
            (abs(threat["frame"] - first), threat_id)
            for threat_id, threat in found["threats"].items()
            if threat["kind"] == kind and abs(threat["frame"] - first) <= window
        ]
        if not candidates:
            answered.append(False)
            first_send.append(None)
            continue
        threat_id = min(candidates)[1]
        sends = [
            given["frame"]
            for given in found["given"]
            if given["answer"] == "send" and threat_id in given["members"]
        ]
        answered.append(bool(sends))
        first_send.append((min(sends) - first) / GAME_SPEED if sends else None)
    return threats.with_columns(
        pl.Series("answered", answered, pl.Boolean),
        pl.Series("first_send_s", first_send, pl.Float64),
    )


def built_metal(events: pl.DataFrame, metal: Mapping[str, float], minutes) -> pl.DataFrame:
    """Per team and minute, the metal cost of its finished units standing (`built_metal` of
    `reason8.evaluation.games`, from the life events instead of the snapshots)."""
    lives = _lives(events)
    finished_before = pl.col("finished_before")
    changes = pl.concat(
        [
            lives.filter(pl.col("kind") == "finished").select(
                "frame", "team", "unit_def", pl.lit(1).alias("sign")
            ),
            lives.filter(pl.col("kind") == "destroyed", finished_before).select(
                "frame", "team", "unit_def", pl.lit(-1).alias("sign")
            ),
            lives.filter(pl.col("kind") == "given", finished_before).select(
                "frame", "team", "unit_def", pl.lit(1).alias("sign")
            ),
            lives.filter(pl.col("kind") == "given", finished_before).select(
                "frame", pl.col("from_team").alias("team"), "unit_def", pl.lit(-1).alias("sign")
            ),
        ],
        how="vertical_relaxed",
    )
    costs = pl.DataFrame(
        {"unit_def": list(metal), "metal": list(metal.values())},
        schema={"unit_def": pl.String, "metal": pl.Float64},
    )
    changes = changes.join(costs, on="unit_def", how="left").with_columns(
        (pl.col("sign") * pl.col("metal").fill_null(0)).alias("change"),
        pl.col("team").cast(pl.Int32),
    )
    grid = pl.DataFrame({"minute": list(minutes)}, schema={"minute": pl.Int32})
    return (
        grid.join(changes, how="cross")
        .filter(pl.col("frame") <= pl.col("minute") * 60 * GAME_SPEED)
        .group_by("team", "minute")
        .agg(pl.col("change").sum().alias("built_metal"))
    )


def game_tables(game_dir: Path, settings: Settings) -> dict[str, pl.DataFrame]:
    """The threats of one evaluation game and its teams' economy measures."""
    result = json.loads((game_dir / RESULT_NAME).read_text(encoding="utf-8"))
    stem = game_dir / "state"
    game, found = load_game(stem, settings)
    last_frame = int(found["game"]["last_frame"][0])
    parts = breakdown.game_breakdown(stem, settings.kinds)
    hurt = analysis.hurt_events(game, found["hits"], found["events"], found["damage"], SPAN)
    events = analysis.threat_events(
        game,
        hurt,
        found["visibility"],
        sorted(game.teams),
        SPAN,
        sighted_senses=context_army.SIGHTED_SENSES,
    )
    deaths = parts["deaths"].with_columns(pl.col("killer").cast(pl.Int64))
    threats = threat_rows(game, events, deaths, last_frame)
    counts, totals = model_answers(game_dir / "run" / "infolog.txt")
    threats = with_answers(threats, counts)

    side = result["game"].rsplit("-", 1)[-1]
    team_rows = pl.DataFrame(
        [
            {
                "team": row["team"],
                "ally_team": row["ally_team"],
                "ai": row["ai"],
                "position": row["position"],
                "evaluated": (side == "a") == (row["ally_team"] == 0),
                "units_taken": (totals.get(row["team"]) or {}).get("taken"),
                "units_handed_back": (totals.get(row["team"]) or {}).get("handed_back"),
            }
            for row in result["teams"]
        ],
        schema_overrides={"team": pl.Int32, "units_taken": pl.Int64, "units_handed_back": pl.Int64},
    )
    minutes = parts["minutes"].with_columns(pl.col("team").cast(pl.Int32))
    metal = built_metal(found["events"], settings.metal, ECONOMY_MINUTES).pivot(
        "minute", index="team", values="built_metal"
    )
    metal = metal.rename({str(minute): f"built_metal_{minute}" for minute in ECONOMY_MINUTES})
    early = minutes.filter(pl.col("minute") == EARLY_MINUTE).select(
        "team",
        pl.col("standing_fighter_value").alias(f"fighters_{EARLY_MINUTE}"),
        pl.col("standing_extractor_count").alias(f"extractors_{EARLY_MINUTE}"),
    )
    home = pl.col("place").is_in(["base", "own"])
    lost_home = (
        parts["deaths"]
        .filter(home, pl.col("frame") <= EARLY_MINUTE * 60 * GAME_SPEED)
        .group_by("team")
        .agg(pl.col("lost_value").sum().alias(f"lost_at_home_{EARLY_MINUTE}"))
        .with_columns(pl.col("team").cast(pl.Int32))
    )
    over_minutes = minutes.group_by("team").agg(
        pl.col("standing_extractor_count").mean().alias("extractors_mean"),
        pl.col("army_enemy_value").sum().alias("_army_enemy"),
        pl.col("army_value").sum().alias("_army"),
    )
    team_rows = (
        team_rows.join(metal, on="team", how="left")
        .join(early, on="team", how="left")
        .join(lost_home, on="team", how="left")
        .join(over_minutes, on="team", how="left")
        .with_columns(pl.col(f"lost_at_home_{EARLY_MINUTE}").fill_null(0.0))
    )
    key = [
        pl.lit(result["seed"]).cast(pl.Int32).alias("seed"),
        pl.lit(side).alias("side"),
    ]
    return {
        "threats": threats.join(team_rows.select("team", "evaluated"), on="team").with_columns(
            *key
        ),
        "teams": team_rows.with_columns(*key),
    }


def run_tables(run_dir: Path, settings: Settings, log=print) -> dict[str, pl.DataFrame]:
    """`game_tables` of every game of a run, with the run's name."""
    parts: dict[str, list[pl.DataFrame]] = {"threats": [], "teams": []}
    for result_path in sorted(run_dir.glob(f"*/{RESULT_NAME}")):
        game_dir = result_path.parent
        if not tables.table_path(game_dir / "state", "events").is_file():
            continue
        try:
            found = game_tables(game_dir, settings)
        except Exception as error:  # a broken game is reported and left out
            log(f"{game_dir.name}: {error}")
            continue
        for name, frame in found.items():
            parts[name].append(frame.with_columns(pl.lit(run_dir.name).alias("run")))
    return {name: pl.concat(frames, how="diagonal_relaxed") for name, frames in parts.items()}


# --- measures per game


def game_measures(threats: pl.DataFrame, teams: pl.DataFrame) -> pl.DataFrame:
    """One row per game (run, seed, side): every measure of `MEASURES` for the evaluated
    AI's teams."""
    key = ["run", "seed", "side"]
    ours = threats.filter("evaluated")
    gone = pl.col("enemy_died_value") + pl.col("enemy_left_value")
    fights = ours.group_by(key).agg(
        pl.col("lost_value").mean().alias("lost_per_threat"),
        pl.col("killed_value").mean().alias("killed_per_threat"),
        (
            pl.col("killed_value").sum()
            / (pl.col("killed_value").sum() + pl.col("lost_value").sum())
        ).alias("exchange"),
        pl.col("extractors_lost").mean().alias("extractors_lost_per_threat"),
        pl.col("structures_lost").mean().alias("structures_lost_per_threat"),
        (gone.sum() / pl.col("enemy_value").sum()).alias("enemy_gone"),
        (pl.col("enemy_died_value").sum() / pl.col("enemy_value").sum()).alias("enemy_died"),
        (pl.col("army_after") - pl.col("army_before")).mean().alias("army_came_per_threat"),
        pl.col("answered").cast(pl.Float64).mean().alias("sent"),
        pl.col("first_send_s").median().alias("first_send_s"),
        pl.len().alias("_threats"),
    )

    def ours_sum(name: str) -> pl.Expr:
        return pl.col(name).filter("evaluated").sum()

    shares = [f"built_metal_{minute}" for minute in ECONOMY_MINUTES] + [f"fighters_{EARLY_MINUTE}"]
    per_team = [f"lost_at_home_{EARLY_MINUTE}", f"extractors_{EARLY_MINUTE}", "extractors_mean"]
    economy = teams.group_by(key).agg(
        *(
            (
                pl.col(name).filter("evaluated").sum()
                / pl.col(name).filter(~pl.col("evaluated")).sum()
            )
            .log()
            .alias(name)
            for name in shares
        ),
        *(pl.col(name).filter("evaluated").mean().alias(name) for name in per_team),
        (
            pl.col("_army_enemy").filter("evaluated").sum()
            / pl.col("_army").filter("evaluated").sum()
        ).alias("enemy_side"),
        pl.col("units_taken").filter("evaluated").mean().alias("units_taken_per_team"),
        pl.col("team").filter("evaluated").len().alias("_teams"),
    )
    return (
        economy.join(fights, on=key, how="left")
        .with_columns((pl.col("_threats") / pl.col("_teams")).alias("threats_per_team"))
        .drop("_threats", "_teams")
        .sort(key)
    )


# --- comparing runs


def _values(games: pl.DataFrame, name: str) -> np.ndarray:
    found = games.select(name).drop_nulls().filter(pl.col(name).is_finite())
    return found[name].to_numpy().astype(np.float64)


# the 97.5% quantile of Student's t by degrees of freedom (beyond the last: the normal's)
T_QUANTILE = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31}
T_QUANTILE |= {9: 2.26, 10: 2.23, 12: 2.18, 14: 2.14, 16: 2.12, 18: 2.10, 20: 2.09}
T_QUANTILE |= {25: 2.06, 30: 2.04, 40: 2.02, 60: 2.00, 120: 1.98}


def t_quantile(degrees: float) -> float:
    """The 97.5% quantile of Student's t, at the tabled degrees of freedom at or below."""
    below = [known for known in T_QUANTILE if known <= degrees]
    if not below:
        return math.nan
    if degrees > max(T_QUANTILE):
        return 1.96
    return T_QUANTILE[max(below)]


def interval(games: pl.DataFrame, name: str) -> tuple[float, float, float]:
    """The mean of a measure over a run's games and its 95% interval."""
    values = _values(games, name)
    if values.size < 2:
        return math.nan, math.nan, math.nan
    mean = float(values.mean())
    half = t_quantile(values.size - 1) * float(values.std(ddof=1)) / math.sqrt(values.size)
    return mean, mean - half, mean + half


def difference(first: pl.DataFrame, second: pl.DataFrame, name: str) -> tuple[float, float, float]:
    """The second run's mean of a measure minus the first's, with a 95% interval (Welch's,
    the runs' games independent)."""
    values_a, values_b = _values(first, name), _values(second, name)
    if values_a.size < 2 or values_b.size < 2:
        return math.nan, math.nan, math.nan
    part_a = values_a.var(ddof=1) / values_a.size
    part_b = values_b.var(ddof=1) / values_b.size
    error = math.sqrt(part_a + part_b)
    change = float(values_b.mean() - values_a.mean())
    if error == 0:
        return change, change, change
    degrees = (part_a + part_b) ** 2 / (
        part_a**2 / (values_a.size - 1) + part_b**2 / (values_b.size - 1)
    )
    half = t_quantile(degrees) * error
    return change, change - half, change + half


def spread(runs: Sequence[pl.DataFrame], name: str) -> float:
    """The spread (standard deviation) of a measure between games of one run, pooled over
    `runs`."""
    squares, degrees = 0.0, 0
    for games in runs:
        values = _values(games, name)
        if values.size > 1:
            squares += float(((values - values.mean()) ** 2).sum())
            degrees += values.size - 1
    return math.sqrt(squares / degrees) if degrees else math.nan


def detectable(spread_of: float, games: int) -> float:
    """The smallest true difference between two runs of `games` games each that is found
    95% of the time with 80% power."""
    return Z_POWER * spread_of * math.sqrt(2 / games)


def _number(measure: Measure, value: float) -> str:
    if math.isnan(value):
        return ""
    if measure.share:
        return f"{100 * math.exp(value):.0f}%"
    if abs(value) >= 100:
        return f"{value:,.0f}"
    if abs(value) >= 1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _change(measure: Measure, value: float) -> str:
    """A difference: a ratio for shares (on the log scale), else as the measure is."""
    if math.isnan(value):
        return ""
    if measure.share:
        return f"×{math.exp(value):.2f}"
    return _number(measure, value) if value < 0 else "+" + _number(measure, value)


def describe(games: pl.DataFrame) -> list[str]:
    """Each measure of one run, with its 95% interval and the spread between games."""
    rows = []
    for measure in MEASURES:
        mean, low, high = interval(games, measure.name)
        rows.append(
            [
                measure.text,
                f"{_number(measure, mean)} ({_number(measure, low)}–{_number(measure, high)})",
                f"{spread([games], measure.name):.3f}",
            ]
        )
    count = games.height
    return [
        f"{count} games; per game, of the evaluated AI's teams (shares against the opponent's "
        "teams of the same game):",
        "",
        *table(["measure", "mean (95% interval)", "spread between games"], rows),
    ]


def compare(first: pl.DataFrame, second: pl.DataFrame, names: tuple[str, str]) -> list[str]:
    """Every measure of two runs, their difference with a 95% interval, whether the runs
    differ in it, and the smallest difference 10, 20 and 40 games per run would find."""
    rows = []
    differ = []
    for measure in MEASURES:
        mean_a = _values(first, measure.name)
        mean_b = _values(second, measure.name)
        change, low, high = difference(first, second, measure.name)
        found = not math.isnan(low) and (low > 0 or high < 0)
        if found:
            differ.append(measure.text)
        size = spread([first, second], measure.name)
        changed = (
            f"{_change(measure, change)} ({_change(measure, low)} to {_change(measure, high)})"
            if not math.isnan(change)
            else ""
        )
        rows.append(
            [
                measure.text,
                _number(measure, float(mean_a.mean()) if mean_a.size else math.nan),
                _number(measure, float(mean_b.mean()) if mean_b.size else math.nan),
                changed,
                "differ" if found else "",
                ""
                if math.isnan(size)
                else " / ".join(
                    _change(measure, detectable(size, games)).lstrip("+") for games in POWER_GAMES
                ),
            ]
        )
    verdict = (
        "The runs differ in: " + "; ".join(differ) + "."
        if differ
        else "The runs do not differ in any measure."
    )
    return [
        f"{names[0]}: {first.height} games; {names[1]}: {second.height} games. Per game, of the "
        "evaluated AI's teams (shares against the opponent's teams of the same game); the "
        "difference is the second run's minus the first's (a ratio for shares) with a 95% "
        "interval.",
        "",
        *table(
            [
                "measure",
                names[0],
                names[1],
                "difference (95% interval)",
                "verdict",
                "smallest found with 10 / 20 / 40 games",
            ],
            rows,
        ),
        "",
        verdict,
        "With many measures one may differ by chance (1 in 20 each); a difference that "
        "matters should show in the measures that belong together.",
    ]


# --- the command


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "runs", nargs="+", type=Path, help="one or two evaluation runs (`reason8 eval games`)"
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/bar"), help="the installed game content"
    )
    parser.add_argument(
        "--game",
        default="Beyond All Reason test-32018-ad135b9",
        help="the game version whose unit files give the values",
    )
    parser.add_argument("--out", type=Path, help="also write each run's threats and games here")


def run(args: argparse.Namespace) -> int:
    if len(args.runs) > 2:
        print("give one run, or two to compare", file=sys.stderr)
        return 2
    unit_defs = game_unit_defs(args.data_dir.resolve(), args.game)
    metal = {name: unit.number("metalcost") for name, unit in unit_defs.items()}
    settings = Settings(data_dir(), breakdown.kinds_table(unit_defs), metal)
    measured = []
    for run_dir in args.runs:
        found = run_tables(run_dir, settings, log=lambda message: print(message, file=sys.stderr))
        games = game_measures(found["threats"], found["teams"])
        if args.out:
            folder = args.out / run_dir.name
            folder.mkdir(parents=True, exist_ok=True)
            found["threats"].write_parquet(folder / "threats.parquet")
            found["teams"].write_parquet(folder / "teams.parquet")
            games.write_parquet(folder / "games.parquet")
        measured.append(games)
    if len(measured) == 1:
        lines = describe(measured[0])
    else:
        names = (args.runs[0].name, args.runs[1].name)
        if names[0] == names[1]:
            names = (str(args.runs[0]), str(args.runs[1]))
        lines = compare(measured[0], measured[1], names)
    print("\n".join(lines))
    return 0
