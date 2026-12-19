"""Screen 0 of learning army targets from our own games: score the missions of games
already played and check the scoring before any new game.

Usage::

    uv run python tools/own_games_screen0.py OUT GAMES_GLOB [GAMES_GLOB ...]
    uv run python tools/own_games_screen0.py --report OUT

`GAMES_GLOB` names the ``result.json`` of evaluation games, relative to the data folder
(for example ``'jobs/results/*general-stock-*/stock/*/result.json'``). For each game it
writes, under `OUT`, a file per game and output, so that a stopped run goes on where it
stopped:

``steps/``
    the isolated steps in income when an extractor is finished or destroyed, beside the
    income the scoring gives it;
``missions/``
    every mission of the Reason8 teams, approximated from where the present general
    sends most of a decision's units (`reason8.army.own_games.missions`), with its fight;
``deaths/``
    every death each mission counts;
``state/``
    the situation at each mission's start, for the baseline;
``reference/``
    the deaths each mission counts by `reference_rows`, plain loops written apart from the
    queries, beside the queries' rows;
``death_rules/``
    the deaths of the scoring (``01_death_chains.sql``) beside those of `reason8 eval
    fights` (`breakdown.enemy_deaths`), by why they differ, and the deaths the scoring
    counts for nobody, by why;
``chains/``
    every death by how its chain began and whom it counts for;
``threats/``
    the threats of `reason8 eval fights` with its value lost and killed, beside the same
    summed with the scoring's deaths and with each class of the deaths above.

``weapons/`` holds the weapon table of the game version the scoring follows chains with
(`reason8.army.own_games.chains.read_weapons`), and beside it the weapon numbers as
guessed from the games (`chains.weapon_roles`) with where the guess and the table part.
``manifest.json`` names the games and the settings and code of the scoring the files were
made with, and that table; a run with others starts afresh, and the report reads only the
games of the manifest. `report` writes
``screen0.md``; ``--report`` writes it again from the files.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import polars as pl

from reason8.analysis import army as analysis
from reason8.analysis import player_objectives, threat_outcomes
from reason8.analysis.player_objectives import AIRCRAFT_CRASHED, _lives
from reason8.army import outcomes as army_outcomes
from reason8.army.outcomes import HIT_BEFORE
from reason8.army.own_games import baseline, chains, missions, outcomes
from reason8.context import army as context_army
from reason8.context import entities
from reason8.evaluation import breakdown, fights
from reason8.game.unitdefs import game_unit_defs
from reason8.headless import tables as state_tables
from reason8.paths import data_dir
from reason8.replays.replay import GAME_SPEED

GAME_VERSION = "Beyond All Reason test-32018-ad135b9"
AI = "Reason8"
#: The plan's measure: missions starting before 20:00 whose first decision sends at least 3
#: units. Units sent later are not known when the mission starts.
LAST_START = 20 * 60 * GAME_SPEED
LEAST_UNITS = 3
#: The plan's assumption the mission count rests on, and its hold limit.
MOST_SPREAD = 0.55
HOLD_LIMIT_SECONDS = 150
#: The plan's power target: a difference of 0.05 in the trade between two candidates.
SMALLEST_DIFFERENCE = 0.05
DISTANCE_BINS = (1000, 2000, 3000, 4000)
MANIFEST = "manifest.json"
WEAPONS = "weapons"
AGREEMENT = "agreement"
#: Where the sums at a threat come from, a closed set: eval fights' own
#: (`threat_outcomes.threat_rows`); eval fights' deaths summed by the queries, which checks
#: the queries' sums; the scoring's deaths; `Deaths.of`'s, the rule before the chains; the
#: deaths of each class of `DEATH_CLASSES` but those in both, summed alone, which split the
#: difference between the scoring and eval fights; the deaths of each class of
#: `UNCOUNTED_CLASSES`, `NEW_CLASSES` and `AMBIGUOUS_CLASSES`, summed alone.
EVAL_FIGHTS = "eval fights"
SAME_DEATHS = "eval fights' deaths, summed by the queries"
SCORING = "the scoring: the other side's unit or action in the chain"
DEATHS_OF = "Deaths.of: an enemy hurt it within 30 s"
#: Why a death is in the scoring's and eval fights' deaths or in one only, a closed set:
#: for the scoring's, by the other side's nearest unit or action in its chain, the two
#: explosion chains split by whether `Deaths.of` counted the death too.
IN_BOTH = "in both"
NAMED_CHAIN = "only the scoring: explosion chain credited to a named destroyer"
UNIT_CHAIN = "only the scoring: explosion chain holding a unit of the other side"
DEATHS_OF_TOO = ", Deaths.of too"
NOT_DEATHS_OF = ", not Deaths.of"
ONLY_NAMED_CHAIN = NAMED_CHAIN + NOT_DEATHS_OF
ONLY_NAMED_CHAIN_HURT = NAMED_CHAIN + DEATHS_OF_TOO
ONLY_UNIT_CHAIN = UNIT_CHAIN + NOT_DEATHS_OF
ONLY_UNIT_CHAIN_HURT = UNIT_CHAIN + DEATHS_OF_TOO
ONLY_SHOT = "only the scoring: a shot landed after its shooter died, or its chain"
ONLY_FACTORY = "only the scoring: unfinished, its factory's death the other side's"
ONLY_CRASH = "only the scoring: an aircraft the other side hit or owned crashed"
ONLY_ENEMY_ORDER = "only the scoring: the other side's bomb or self-destruct"
ONLY_SPENT = "only the scoring: a crawling bomb spent, its side's loss"
ONLY_RECLAIMED = "only eval fights: reclaimed by an enemy builder"
ONLY_CRASHED_LATE = "only eval fights: aircraft crashed over 30 s after an enemy hit"
ONLY_CRASHED = "only eval fights: aircraft crashed, no hit in the 30 s of this life"
ONLY_UNTRACED = "only eval fights: no destroyer named, no attributable root"
ONLY_OWN_CHAIN = "only eval fights: no destroyer named, only its own side behind it"
ONLY_OTHER = "only eval fights: other"
SCORING_CLASSES = (
    ONLY_NAMED_CHAIN,
    ONLY_NAMED_CHAIN_HURT,
    ONLY_UNIT_CHAIN,
    ONLY_UNIT_CHAIN_HURT,
    ONLY_SHOT,
    ONLY_FACTORY,
    ONLY_CRASH,
    ONLY_ENEMY_ORDER,
    ONLY_SPENT,
)
FIGHTS_CLASSES = (
    ONLY_RECLAIMED,
    ONLY_CRASHED_LATE,
    ONLY_CRASHED,
    ONLY_UNTRACED,
    ONLY_OWN_CHAIN,
    ONLY_OTHER,
)
DEATH_CLASSES = (IN_BOTH, *SCORING_CLASSES, *FIGHTS_CLASSES)
#: Why the scoring counts a death without a named destroyer for nobody, a closed set.
UNCOUNTED_UNTRACED = "no attributable root"
UNCOUNTED_NO_WEAPON = "a weapon number the weapon table has no unit type for"
UNCOUNTED_OWN_CHAIN = "only its own side's units and actions behind it"
UNCOUNTED_CRASH = "crashed without a hit of the other side in the 30 s before"
UNCOUNTED_OWN_ORDER = "self-destructed or detonated by its own side"
UNCOUNTED_DECAY = "decayed unfinished (damage type 19)"
UNCOUNTED_LUA = "removed by a gadget (21), mostly an extractor upgraded"
UNCOUNTED_RECLAIMED = "reclaimed"
UNCOUNTED_OTHER = "other"
UNCOUNTED_CLASSES = (
    UNCOUNTED_UNTRACED,
    UNCOUNTED_NO_WEAPON,
    UNCOUNTED_OWN_CHAIN,
    UNCOUNTED_CRASH,
    UNCOUNTED_OWN_ORDER,
    UNCOUNTED_DECAY,
    UNCOUNTED_LUA,
    UNCOUNTED_RECLAIMED,
    UNCOUNTED_OTHER,
)
#: The deaths the rule by the root of the chain (the round before) left to nobody that the
#: fight counts, by the other side's unit it holds, a closed set: every other credit is an
#: action, which is a root.
NEW_CRASH = "the other side's aircraft crashed in the chain"
NEW_KILLED_UNIT = "a unit of the other side this side destroyed exploded in it"
NEW_OTHER_UNIT = "another unit of the other side exploded in it"
NEW_CLASSES = (NEW_CRASH, NEW_KILLED_UNIT, NEW_OTHER_UNIT)
#: The chains that would count otherwise with the second fitting death (or shooter) taken
#: at one step: at any one step, and at the first such step only, the measure before.
AMBIGUOUS_GAINED = "would count with the second fitting death at some step"
AMBIGUOUS_LOST = "would not count with the second fitting death at some step"
AMBIGUOUS_FIRST_GAINED = "would count with it at the first such step"
AMBIGUOUS_FIRST_LOST = "would not count with it at the first such step"
AMBIGUOUS_CLASSES = (
    AMBIGUOUS_GAINED,
    AMBIGUOUS_LOST,
    AMBIGUOUS_FIRST_GAINED,
    AMBIGUOUS_FIRST_LOST,
)
#: The wider sensitivity's share of the scoring's lost or killed metal at the threats above
#: which the chain step is not settled (the orchestrating agent's stop rule).
MOST_AMBIGUOUS = 0.02
#: The two tables of ``death_rules/``.
GAP = "gap"
UNCOUNTED = "uncounted"
THREAT_SOURCES = (
    EVAL_FIGHTS,
    SAME_DEATHS,
    SCORING,
    DEATHS_OF,
    *DEATH_CLASSES[1:],
    *UNCOUNTED_CLASSES,
    *NEW_CLASSES,
    *AMBIGUOUS_CLASSES,
)
#: The queries' sums of eval fights' own deaths and eval fights' agree to this, in value.
SUM_TOLERANCE = 1e-6
#: The code the files of a run are made with, besides the queries: this tool, the scoring,
#: and what decides the deaths, the threats and eval fights' sums: the senses a sighting
#: counts by (`context_army.SIGHTED_SENSES`), the timelines threats are found in and how
#: the state tables are read. A change to any of it starts the run afresh; `--report`
#: writes the report again without it.
CODE = (
    sys.modules[__name__],
    outcomes,
    chains,
    missions,
    baseline,
    army_outcomes,
    analysis,
    player_objectives,
    threat_outcomes,
    context_army,
    entities,
    state_tables,
    breakdown,
    fights,
)
#: Scored metal of a reference row and a query row agree to this.
METAL_TOLERANCE = 1e-6


def main(out: Path, patterns: list[str]) -> None:
    data = data_dir()
    results = sorted(
        {Path(path) for pattern in patterns for path in glob.glob(str(data / pattern))}
    )
    games = [result.parent for result in results]
    unit_defs = game_unit_defs(data / "bar", GAME_VERSION)
    kinds = outcomes.unit_kinds(unit_defs)
    metal = {name: unit.number("metalcost") for name, unit in unit_defs.items()}
    army = fights.Settings(data, kinds, metal)
    scratch = out / "duckdb"
    scratch.mkdir(parents=True, exist_ok=True)
    weapons, agreement = _weapons(games, unit_defs, data / "bar", scratch)
    _start(out, games, weapons, agreement)
    for game_dir in games:
        _write_game(out, game_dir, kinds, army, weapons, scratch)
    (out / "screen0.md").write_text(report(out))


def report(out: Path) -> str:
    """Screen 0's measures, in the order of the plan's pass rule, over the games of the
    manifest."""
    names = json.loads((out / MANIFEST).read_text())["games"]
    found = _read_all(out / "missions", names)
    scored = found.filter("scored").with_columns(
        ((pl.col("end_frame") - pl.col("start_frame")) / GAME_SPEED).alias("seconds"),
        ((pl.col("contact_frame") - pl.col("start_frame")) / GAME_SPEED).alias("to_contact"),
        ((pl.col("first_hit_frame") - pl.col("start_frame")) / GAME_SPEED).alias("to_first_hit"),
        _plain_trade().alias("plain_trade"),
    )
    early = scored.filter(pl.col("start_frame") < LAST_START)
    chosen = early.filter(pl.col("units_sent_at_start") >= LEAST_UNITS)
    lines = [f"# Screen 0 on {len(names)} games", ""]
    lines += _selection(found, early, chosen)
    lines += _reference(_read_all(out / "reference", names))
    lines += _distinct(_read_all(out / "deaths", names), chosen)
    lines += _agreement(pl.read_parquet(out / WEAPONS / f"{AGREEMENT}.parquet"))
    lines += _death_rules(_read_all(out / "death_rules", names))
    lines += _chains(_read_all(out / "chains", names))
    lines += _threat_sums(_read_all(out / "threats", names))
    lines += _spread(chosen)
    lines += _tails(found, chosen)
    lines += _lengths(chosen)
    lines += _without_contact(chosen)
    lines += _extractors(_read_all(out / "steps", names))
    state = _read_all(out / "state", names)
    lines += baseline.report(
        chosen.select("game", "team", "mission", "trade").join(
            state, on=["game", "team", "mission"]
        )
    )
    return "\n".join(lines) + "\n"


# --- the report's sections


def _selection(found: pl.DataFrame, early: pl.DataFrame, chosen: pl.DataFrame) -> list[str]:
    by_all_sends = early.filter(pl.col("units_sent") >= LEAST_UNITS)
    rows = [
        ("missions of the Reason8 teams", found),
        ("scored, starting before 20:00", early),
        (f"with at least {LEAST_UNITS} units sent during the mission", by_all_sends),
        (f"with at least {LEAST_UNITS} units sent by its first decision (used)", chosen),
    ]
    lines = [
        "## Which missions are measured",
        "",
        "| Missions                                                 | Count |    Trade spread |",
        "| -------------------------------------------------------- | ----: | --------------: |",
    ]
    for title, frame in rows:
        spread = frame["trade"].std() if frame.height > 1 else None
        lines.append(f"| {title:<56} | {frame.height:>5} | {_number(spread, '.3f'):>15} |")
    lines += [
        "",
        "Units sent later in a mission are not known when it starts, so the rest of the report "
        "uses the missions whose first decision sent enough units.",
        "",
    ]
    return lines


def _reference(compared: pl.DataFrame) -> list[str]:
    counts = (
        "query_rows",
        "reference_rows",
        "only_query",
        "only_reference",
        "metal_differs",
        "query_duplicates",
        "reference_duplicates",
    )
    row = compared.select(pl.col(counts)).sum().row(0, named=True)
    return [
        "## The deaths counted, against plain loops written apart from the queries",
        "",
        f"- rows (mission, death, killed or lost): queries {row['query_rows']:,}, reference "
        f"{row['reference_rows']:,}; only in the queries {row['only_query']:,}, only in the "
        f"reference {row['only_reference']:,}; scored metal different in "
        f"{row['metal_differs']:,}; the same death in a mission more than once: queries "
        f"{row['query_duplicates']:,}, reference {row['reference_duplicates']:,}",
        "- both read the same deaths: this checks which deaths a mission counts (the side, the "
        "window, the place, the units sent and their owners, the extractors' income), not "
        "who destroyed them",
        "",
    ]


def _distinct(deaths: pl.DataFrame, chosen: pl.DataFrame) -> list[str]:
    deaths = deaths.join(chosen.select("game", "team", "mission"), on=["game", "team", "mission"])
    per_team = deaths.select("game", "team", "frame", "unit_id").unique()
    distinct = deaths.unique(["game", "frame", "unit_id", "killed"])
    lines = ["## The same death in several missions", ""]
    lines.append(
        f"- rows counted: {deaths.height:,}; distinct deaths of a team's missions "
        f"{per_team.height:,} (a death counts in at most one mission of a team); distinct "
        f"deaths {distinct.height:,}, the rest shared by teammates' missions"
    )
    for name in ("killed", "lost"):
        summed = deaths.filter(name)["scored_metal"].sum()
        once = distinct.filter(name)["scored_metal"].sum()
        lines.append(
            f"- metal {name}: summed over missions {summed:,.0f}, over distinct deaths {once:,.0f}"
        )
    lines.append(
        "- the teammates' missions are separate examples; their totals are never added up as "
        "the side's"
    )
    return [*lines, ""]


def _agreement(agreement: pl.DataFrame) -> list[str]:
    """Where the weapon numbers guessed from the games part from the game's own table."""
    deaths = agreement["deaths"].sum()
    rows = [
        ("weapon numbers guessed", agreement),
        ("with the role of the table", agreement.filter("same_role")),
        ("and its unit types", agreement.filter(pl.col("same_role") & pl.col("same_family"))),
        ("with another role, or none in the table", agreement.filter(~pl.col("same_role"))),
        (
            "with the role, other unit types",
            agreement.filter(pl.col("same_role") & ~pl.col("same_family")),
        ),
    ]
    lines = [
        "## The weapon numbers guessed from the games, against the game's table",
        "",
        "The scoring reads the weapon table the game writes; the guess from the games scored, "
        "which the round before used, is kept to show what it got wrong. Deaths are those by "
        "a weapon number in the games, of both sides.",
        "",
        f"| {'Weapon numbers':<40} | {'Count':>5} | {'Deaths':>7} | {'Share':>7} |",
        f"| {'-' * 40} | {'-' * 4}: | {'-' * 6}: | {'-' * 6}: |",
    ]
    for title, frame in rows:
        lines.append(
            f"| {title:<40} | {frame.height:>5} | {frame['deaths'].sum():>7,} | "
            f"{_share(frame['deaths'].sum(), deaths):>7} |"
        )
    worst = agreement.filter(~(pl.col("same_role") & pl.col("same_family"))).sort(
        "deaths", descending=True
    )
    if not worst.is_empty():
        lines += ["", "The numbers that part with the most deaths:", ""]
        for row in worst.head(8).iter_rows(named=True):
            guessed, exact = set(row["guessed_family"] or []), set(row["exact_family"] or [])
            added = ", ".join(sorted(guessed - exact)) or "none"
            missed = ", ".join(sorted(exact - guessed)) or "none"
            lines.append(
                f"- {row['weapon_def']}: {row['deaths']:,} deaths; guessed {row['guessed_role']}, "
                f"the table {row['exact_role'] or 'nothing'}; the guess adds {added} and misses "
                f"{missed}"
            )
    return [*lines, ""]


def _death_rules(classes: pl.DataFrame) -> list[str]:
    lines = []
    for table, title, order in (
        (
            GAP,
            "## The scoring's deaths beside eval fights' (`breakdown.enemy_deaths`)",
            DEATH_CLASSES,
        ),
        (
            UNCOUNTED,
            "## The deaths without a named destroyer the scoring counts for nobody",
            UNCOUNTED_CLASSES,
        ),
    ):
        summed = {
            row["class"]: row
            for row in classes.filter(pl.col("table") == table)
            .group_by("class")
            .agg(pl.col("deaths", "metal", "value").sum())
            .iter_rows(named=True)
        }
        lines += [
            title,
            "",
            "Every death of the games, of both sides. Metal of the part built; value adds a "
            "sixtieth of its energy, as eval fights counts.",
            "",
            f"| {'Deaths':<66} | {'Count':>7} | {'Metal':>10} | {'Value':>10} |",
            f"| {'-' * 66} | {'-' * 6}: | {'-' * 9}: | {'-' * 9}: |",
        ]
        for name in order:
            row = summed.get(name, {"deaths": 0, "metal": 0.0, "value": 0.0})
            lines.append(
                f"| {name:<66} | {row['deaths']:>7,} | {row['metal']:>10,.0f} "
                f"| {row['value']:>10,.0f} |"
            )
        lines.append("")
    return lines


def _chains(found: pl.DataFrame) -> list[str]:
    """How the chains of the deaths without a named destroyer began and whom they count
    for, what the fight counts that the rule by the root did not, the bombs and the
    sensitivity to the second fitting death."""
    unnamed = found.filter(pl.col("cause") != "named")
    by_start = (
        unnamed.with_columns(pl.col("credit_kind", "credit_cause").fill_null("-"))
        .group_by(
            "evaluated", "cause", "start_cause", "credit_kind", "credit_cause", "counted", "spent"
        )
        .agg(pl.col("deaths", "metal").sum())
        .sort("evaluated", "deaths", descending=[True, True])
    )
    lines = [
        "## How the deaths without a named destroyer began and whom they count for",
        "",
        "The death's own cause, the cause of the death its chain began with, the other "
        "side's nearest unit or action in the chain and its cause, and whether the death "
        "counts for the other side (or is a spent bomb, its side's loss). Metal of the part "
        "built.",
        "",
        f"| {'Side':<8} | {'Cause':<11} | {'Chain began with':<16} | {'Credited to':<11} | "
        f"{'Its cause':<11} | {'Counts':<6} | {'Deaths':>7} | {'Metal':>10} |",
        f"| {'-' * 8} | {'-' * 11} | {'-' * 16} | {'-' * 11} | {'-' * 11} | {'-' * 6} | "
        f"{'-' * 6}: | {'-' * 9}: |",
    ]
    for row in by_start.iter_rows(named=True):
        side = "Reason8" if row["evaluated"] else "opponent"
        counts = "spent" if row["spent"] else ("yes" if row["counted"] else "no")
        credited = {"unit": "its unit", "action": "its action"}.get(row["credit_kind"], "-")
        lines.append(
            f"| {side:<8} | {row['cause']:<11} | {row['start_cause'] or '-':<16} | "
            f"{credited:<11} | {row['credit_cause']:<11} | {counts:<6} | "
            f"{row['deaths']:>7,} | {row['metal']:>10,.0f} |"
        )
    lines += [
        "",
        "What the fight counts that the rule by the chain's root (the round before) left to "
        "nobody, by the other side's unit the chain holds; the root rule counts nothing the "
        "fight does not.",
        "",
        f"| {'Side lost it':<12} | {'Credited because':<60} | {'Deaths':>7} | {'Metal':>10} |",
        f"| {'-' * 12} | {'-' * 60} | {'-' * 6}: | {'-' * 9}: |",
    ]
    newly = {
        (row["evaluated"], row["newly"]): row
        for row in unnamed.filter(pl.col("newly").is_not_null())
        .group_by("evaluated", "newly")
        .agg(pl.col("deaths", "metal").sum())
        .iter_rows(named=True)
    }
    for evaluated in (True, False):
        for name in NEW_CLASSES:
            row = newly.get((evaluated, name), {"deaths": 0, "metal": 0.0})
            side = "Reason8" if evaluated else "opponent"
            lines.append(
                f"| {side:<12} | {name:<60} | {row['deaths']:>7,} | {row['metal']:>10,.0f} |"
            )
    dropped = unnamed.filter(pl.col("counted_by_root") & ~pl.col("counted"))["deaths"].sum()
    bombs = found.filter("spent").group_by("evaluated").agg(pl.col("deaths").sum())
    spent = {row["evaluated"]: row["deaths"] for row in bombs.iter_rows(named=True)}
    ambiguous = unnamed.filter("ambiguous")
    lines += [
        "",
        f"- counted by the root rule and not by the fight: {dropped:,} (none expected)",
        f"- crawling bombs detonated: {spent.get(True, 0):,} of the Reason8 teams, "
        f"{spent.get(False, 0):,} of their opponents",
        f"- chains with a second fitting death or shooter at a step: "
        f"{ambiguous['deaths'].sum():,} of {unnamed['deaths'].sum():,}",
    ]
    for flips, title in (
        ("flips", "at some one step, each step tried in turn"),
        ("flips_first", "at the first such step only (the measure before)"),
    ):
        flipped = ambiguous.filter(flips)
        lines.append(
            f"- with it taken {title}: {flipped['deaths'].sum():,} would change whether they "
            f"count ({flipped['metal'].sum():,.0f} metal)"
        )
    return [*lines, ""]


def _threat_sums(threats: pl.DataFrame) -> list[str]:
    """The plan's check against eval fights at its threats, and what parts the two rules."""
    ours = threats.filter("evaluated")
    names = ("lost_value", "killed_value", "lost_metal", "killed_metal")
    totals = {
        row["source"]: row
        for row in ours.group_by("source").agg(pl.col(names).sum()).iter_rows(named=True)
    }
    paired = ours.filter(pl.col("source").is_in([EVAL_FIGHTS, SAME_DEATHS])).pivot(
        on="source", index=["game", "team", "threat"], values=["lost_value", "killed_value"]
    )
    worst = max(
        (paired[f"{name}_{SAME_DEATHS}"] - paired[f"{name}_{EVAL_FIGHTS}"]).abs().max() or 0.0
        for name in ("lost_value", "killed_value")
    )
    theirs, same = totals[EVAL_FIGHTS], totals[SAME_DEATHS]
    threats_count = ours.select("game", "team", "threat").unique().height
    if worst > SUM_TOLERANCE:
        verdict = "**fails**: the queries do not give eval fights' sums of the same deaths"
    elif not (same["lost_metal"] or same["killed_metal"]):
        verdict = "cannot be judged without deaths at the threats"
    else:
        verdict = "**passes**: given the same deaths, both add up the same"
    lines = [
        "## The plan's check against eval fights, at eval fights' threats",
        "",
        f"At the {threats_count:,} threats of the Reason8 teams; a death counts once at each "
        "threat it is near. Value is metal plus a sixtieth of energy, as eval fights counts.",
        "",
        f"- the queries given eval fights' own deaths: lost value {same['lost_value']:,.0f} "
        f"and killed {same['killed_value']:,.0f}, against eval fights' "
        f"{theirs['lost_value']:,.0f} and {theirs['killed_value']:,.0f}; at most "
        f"{worst:.1g} apart at a threat. The check {verdict}",
    ]
    for source in (SCORING, DEATHS_OF):
        found = totals[source]
        for measure in ("lost", "killed"):
            changes = [
                _change(found[f"{measure}_{unit}"], same[f"{measure}_{unit}"])
                for unit in ("metal", "value")
            ]
            metal, value = (_number(change, "+.2%") for change in changes)
            lines.append(
                f"- {source}, {measure}: metal {found[f'{measure}_metal']:,.0f} against eval "
                f"fights' {same[f'{measure}_metal']:,.0f} ({metal}), value {value}"
            )
    lines += [
        "- the scoring's own deaths differ from eval fights' by rule, which "
        "``01_death_chains.sql`` says, not by a fault; a fault shows in the check above",
        "",
        "What parts the scoring and eval fights: each class of deaths only one counts, summed "
        "alone, as a share of eval fights' metal (the scoring's add, eval fights' take away).",
        "",
        *_class_table(totals, same, DEATH_CLASSES[1:], signed=True),
        "",
        "The deaths the scoring counts for nobody, summed alone as if the other side had "
        "destroyed them, as a share of the scoring's metal.",
        "",
        *_class_table(totals, totals[SCORING], UNCOUNTED_CLASSES),
        "",
        "What the fight counts that the rule by the chain's root left to nobody, by the "
        "other side's unit in the chain, summed alone, as a share of the scoring's metal.",
        "",
        *_class_table(totals, totals[SCORING], NEW_CLASSES),
        "",
        "The chains that would count otherwise with the second fitting death or shooter "
        "taken at one step: those it would add, summed alone as if the other side had "
        "destroyed them, and those it would take away, as a share of the scoring's metal.",
        "",
        *_class_table(totals, totals[SCORING], AMBIGUOUS_CLASSES),
        "",
        *_ambiguity_verdict(totals),
        "",
    ]
    return lines


def _ambiguity_verdict(totals: dict) -> list[str]:
    """Whether the deaths whose count one other fitting death would change stay within
    `MOST_AMBIGUOUS` of the scoring's lost and killed metal at the threats."""
    base = totals[SCORING]
    empty = {"lost_metal": 0.0, "killed_metal": 0.0}
    shares = {
        measure: (
            totals.get(AMBIGUOUS_GAINED, empty)[f"{measure}_metal"]
            + totals.get(AMBIGUOUS_LOST, empty)[f"{measure}_metal"]
        )
        / base[f"{measure}_metal"]
        if base[f"{measure}_metal"]
        else None
        for measure in ("lost", "killed")
    }
    widest = max((share for share in shares.values() if share is not None), default=None)
    if widest is None:
        verdict = "cannot be judged without deaths at the threats"
    elif widest > MOST_AMBIGUOUS:
        verdict = f"**above {MOST_AMBIGUOUS:.0%}**: the chain step is not settled"
    else:
        verdict = f"within {MOST_AMBIGUOUS:.0%}"
    return [
        f"- deaths one other fitting death at some step would change, both ways: "
        f"{_number(shares['lost'], '.2%')} of the lost metal and "
        f"{_number(shares['killed'], '.2%')} of the killed, {verdict}"
    ]


def _class_table(
    totals: dict, base: dict, classes: Sequence[str], *, signed: bool = False
) -> list[str]:
    lines = [
        f"| {'Deaths':<66} | {'Lost metal':>10} | {'Share':>7} | {'Killed metal':>12} | "
        f"{'Share':>7} |",
        f"| {'-' * 66} | {'-' * 9}: | {'-' * 6}: | {'-' * 11}: | {'-' * 6}: |",
    ]
    for name in classes:
        found = totals.get(name)
        sign = -1 if signed and name in FIGHTS_CLASSES else 1
        # adding 0.0 turns the -0.0 of an empty class into 0.0
        lost = sign * (found["lost_metal"] if found else 0.0) + 0.0
        killed = sign * (found["killed_metal"] if found else 0.0) + 0.0
        lines.append(
            f"| {name:<66} | {lost:>+10,.0f} | {_ratio(lost, base['lost_metal']):>7} | "
            f"{killed:>+12,.0f} | {_ratio(killed, base['killed_metal']):>7} |"
        )
    return lines


def _ratio(part: float, whole: float) -> str:
    return _number(_change(whole + part, whole), "+.2%")


def _change(found: float, base: float) -> float | None:
    return (found - base) / base if base else None


def _spread(chosen: pl.DataFrame) -> list[str]:
    lines = ["## Spread of the trade per mission", ""]
    some = chosen.filter((pl.col("killed_metal") + pl.col("lost_metal")) > 0)
    for title, frame in (("all missions", chosen), ("missions with positive scored metal", some)):
        if frame.height < 2:
            lines.append(f"- {title}: {frame.height} missions, too few for a spread")
            continue
        lines.append(
            f"- {title} ({frame.height}): standard deviation {frame['trade'].std():.4f} "
            f"(extractors at their cost only: {frame['plain_trade'].std():.4f}), "
            f"mean {frame['trade'].mean():+.4f}"
        )
    lines.append(f"- the plan assumes at most {MOST_SPREAD}")
    if chosen.height > 1:
        spread = chosen["trade"].std()
        lines += [
            f"- missions per candidate for a difference of {SMALLEST_DIFFERENCE} (95%, 80% "
            f"power), sized with the spread of all missions, since the draw can change which "
            f"are quiet: {_missions_needed(spread, SMALLEST_DIFFERENCE):,} under independence at "
            f"this spread, {_missions_needed(MOST_SPREAD, SMALLEST_DIFFERENCE):,} under "
            "independence at the plan's",
            "- the count assumes independent missions, which they are not: teammates' missions "
            "share deaths and a team's successive missions share its game. How many missions a "
            "game gives is not known until the rebuilt general plays",
        ]
    per_game = chosen.group_by("game").agg(pl.col("trade").mean())
    if per_game.height > 1:
        lines.append(
            f"- spread of the games' mean trade: {per_game['trade'].std():.4f} "
            f"over {per_game.height} games"
        )
    return [*lines, ""]


def _tails(found: pl.DataFrame, chosen: pl.DataFrame) -> list[str]:
    """How many scoring windows the team's next mission cuts at the mission's end: the
    present general's missions follow each other without a gap, so their fights have no
    tail."""
    tail = missions.TAIL_SECONDS * GAME_SPEED

    # The next start comes from every mission of the team, measured or not, so that a
    # measured mission is cut by the mission that really follows it.
    marked = found.sort("game", "team", "start_frame").with_columns(
        (pl.col("start_frame").shift(-1).over("game", "team") < pl.col("end_frame") + tail)
        .fill_null(False)
        .alias("cut")
    )

    def cut(frame: pl.DataFrame) -> tuple[int, int]:
        return frame["cut"].sum(), frame.height

    every, every_count = cut(marked)
    measured = cut(
        marked.join(chosen.select("game", "team", "mission"), on=["game", "team", "mission"])
    )
    return [
        "## The tail after a mission",
        "",
        f"- of the {every_count:,} missions, {every:,} have their window cut by the team's "
        f"next mission before {missions.TAIL_SECONDS} s; the others end with the game. Of the "
        f"{measured[1]:,} measured, {measured[0]:,}",
        "- so a fight that goes on after the target changes counts for the next mission only "
        "by its own rules, and the spread above cannot show what the drawn missions' tail "
        "adds: Screen 0 cannot show that the real protocol keeps the spread under the plan's",
        "",
    ]


def _lengths(chosen: pl.DataFrame) -> list[str]:
    contact = chosen.filter(pl.col("to_contact").is_not_null())
    long_enough = chosen.filter(pl.col("seconds") >= HOLD_LIMIT_SECONDS)
    reached = long_enough.filter(pl.col("to_contact") <= HOLD_LIMIT_SECONDS).height
    rows = [
        ("mission kept, from change to change", chosen["seconds"]),
        ("to first contact at the target, when any", contact["to_contact"]),
        ("to first contact anywhere, when any", chosen["to_first_hit"].drop_nulls()),
        ("distance of the units sent to the target", chosen["distance_at_send"].drop_nulls()),
    ]
    lines = [
        "## How long missions last and how soon they meet the enemy",
        "",
        "| Seconds (distance in map units)            | Count | Median |   25% |   75% |   90% |",
        "| ------------------------------------------- | ----: | -----: | ----: | ----: | ----: |",
    ]
    for title, values in rows:
        if values.is_empty():
            lines.append(f"| {title:<43} | {0:>5} |      - |     - |     - |     - |")
            continue
        quantiles = [values.quantile(q) for q in (0.5, 0.25, 0.75, 0.9)]
        lines.append(
            f"| {title:<43} | {values.len():>5} | "
            + " | ".join(f"{q:>5.0f}" for q in quantiles)
            + " |"
        )
    lines += [
        "",
        f"- missions with contact at the target: {contact.height} of {chosen.height} "
        f"({_share(contact.height, chosen.height)}); the {chosen.height - contact.height} "
        "without are left out of the times to contact above",
        f"- of the {long_enough.height} missions kept at least {HOLD_LIMIT_SECONDS} s, "
        f"{reached} ({_share(reached, long_enough.height)}) met the enemy at the target "
        f"within {HOLD_LIMIT_SECONDS} s",
        f"- these missions are kept as long as the present general happened to keep its "
        f"target, so they cannot show that a drawn target is met within "
        f"{HOLD_LIMIT_SECONDS} s; only the held missions of the rebuilt general can",
    ]
    return [*lines, ""]


def _without_contact(chosen: pl.DataFrame) -> list[str]:
    binned = chosen.with_columns(_distance_bin(pl.col("distance_at_send")).alias("distance"))
    by_distance = (
        binned.group_by("distance")
        .agg(
            pl.len().alias("missions"),
            pl.col("to_contact").is_null().sum().alias("without_contact"),
            pl.col("seconds").median().alias("seconds"),
            pl.col("trade").mean().alias("trade"),
        )
        .sort("distance")
    )
    lines = [
        "## Missions without contact at the target, by distance of the units sent",
        "",
        "| Distance        | Missions | Without contact | Median seconds |    Mean trade |",
        "| --------------- | -------: | --------------: | -------------: | ------------: |",
    ]
    for row in by_distance.iter_rows(named=True):
        without = f"{row['without_contact']} ({_share(row['without_contact'], row['missions'])})"
        lines.append(
            f"| {row['distance']:<15} | {row['missions']:>8} | {without:>15} | "
            f"{row['seconds']:>14.0f} | {row['trade']:>+13.3f} |"
        )
    return [*lines, ""]


def _extractors(steps: pl.DataFrame) -> list[str]:
    by_type = (
        steps.group_by("unit_def")
        .agg(
            pl.len().alias("steps"),
            pl.col("metal_per_second").median().alias("measured"),
            pl.col("given_metal_per_second").median().alias("given"),
            (pl.col("measured_as") == "spot").mean().alias("on_spot"),
        )
        .sort("steps", descending=True)
    )
    lines = [
        f"## What an extractor makes in {outcomes.EXTRACTOR_SECONDS} s",
        "",
        "Each extractor is given its spot's metal times its type's rate, from the map and the "
        "unit definitions alone; the steps in income when one is finished or destroyed alone "
        "check it.",
        "",
        "| Extractor | Steps | On a spot | Measured a second | Given a second | Given in 120 s |",
        "| --------- | ----: | --------: | ----------------: | -------------: | -------------: |",
    ]
    for row in by_type.iter_rows(named=True):
        given = row["given"] if row["given"] is not None else math.nan
        lines.append(
            f"| {row['unit_def']:<9} | {row['steps']:>5} | {row['on_spot']:>9.1%} | "
            f"{row['measured']:>17.2f} | {given:>14.2f} | "
            f"{given * outcomes.EXTRACTOR_SECONDS:>14.0f} |"
        )
    return [*lines, ""]


def _missions_needed(spread: float, difference: float) -> int:
    """Missions per candidate for a two-sided 5% test of `difference` with 80% power."""
    return math.ceil(2 * ((1.959964 + 0.841621) * spread / difference) ** 2)


def _share(part: int, whole: int) -> str:
    return f"{part / whole:.2%}" if whole else "n/a"


def _number(value: float | None, spec: str) -> str:
    return "-" if value is None or math.isnan(value) else format(value, spec)


def _distance_bin(distance: pl.Expr) -> pl.Expr:
    """`DISTANCE_BINS` as labels that sort in order of distance."""
    labels = pl.when(distance.is_null()).then(pl.lit("unknown"))
    low = 0
    for high in DISTANCE_BINS:
        labels = labels.when(distance < high).then(pl.lit(f"{low:>5}-{high}"))
        low = high
    return labels.otherwise(pl.lit(f"{low:>5}+"))


def _plain_trade() -> pl.Expr:
    killed, lost = pl.col("killed_plain_metal"), pl.col("lost_plain_metal")
    return pl.when(killed + lost > 0).then((killed - lost) / (killed + lost)).otherwise(0.0)


# --- the check by plain loops


def reference_rows(
    game: outcomes.Game, deaths: pl.DataFrame, found: missions.Missions, kinds: pl.DataFrame
) -> pl.DataFrame:
    """The deaths each scored mission counts, by the rules of ``04_mission_deaths.sql``
    written again as plain loops over the same deaths (`outcomes.counted_deaths`), missions,
    units sent and life events:
    team, mission, frame, unit_id, killed and scored_metal."""
    ally_of = dict(game.teams.iter_rows())
    kind_of = {row["unit_def"]: row for row in kinds.iter_rows(named=True)}
    owners, extractor_income = _owners_and_income(game, kind_of)
    sends: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for team, mission, unit_id, sent_frame in found.units.iter_rows():
        for owner, start, until, life in owners.get(unit_id, ()):
            if owner == team and start <= sent_frame <= until:
                sends.setdefault((team, mission), []).append((unit_id, sent_frame, until, life))
    tail = missions.TAIL_SECONDS * GAME_SPEED
    rows = []
    for team, team_missions in found.missions.sort("start_frame", "mission").group_by(
        "team", maintain_order=True
    ):
        listed = list(team_missions.iter_rows(named=True))
        for index, mission in enumerate(listed):
            if mission["status"] not in missions.SCORED:
                continue
            window_end = mission["end_frame"] + tail
            if index + 1 < len(listed):
                window_end = min(window_end, listed[index + 1]["start_frame"])
            sent = _sent_lives(sends.get((team[0], mission["mission"]), []))
            rows += _mission_rows(mission, window_end, deaths, ally_of, sent, extractor_income)
    return pl.DataFrame(
        rows,
        schema={
            "team": pl.Int32,
            "mission": pl.Int64,
            "frame": pl.Int64,
            "unit_id": pl.Int64,
            "killed": pl.Boolean,
            "scored_metal": pl.Float64,
        },
    )


def _owners_and_income(game: outcomes.Game, kind_of: dict) -> tuple[dict, dict]:
    """Each unit's owners in turn, (team, from, until, life), and each finished extractor
    life's income a second, keyed by unit and its created frame."""
    owners: dict[int, list[list]] = {}
    lives: dict[int, int] = {}
    income: dict[int, list[tuple[int, int, float]]] = {}
    spots = list(game.spots.iter_rows())
    median_spot = float(np.median([metal for _, _, metal in spots]))
    for event in game.events.sort("event_order").iter_rows(named=True):
        unit_id, frame = event["unit_id"], event["frame"]
        if event["kind"] != "created" and unit_id not in owners:
            continue  # a unit whose creation was not recorded has no life, as in the queries
        match event["kind"]:
            case "created":
                lives[unit_id] = lives.get(unit_id, 0) + 1
                owners.setdefault(unit_id, []).append(
                    [event["team"], frame, game.last_frame + 1, lives[unit_id]]
                )
                kind = kind_of.get(event["unit_def"])
                if kind is not None and kind["kind"] == "extractor":
                    nearest = min(
                        spots,
                        key=lambda spot: (spot[0] - event["x"]) ** 2 + (spot[1] - event["z"]) ** 2,
                    )
                    distance = math.dist(nearest[:2], (event["x"], event["z"]))
                    metal = nearest[2] if distance <= outcomes.SPOT_REACH else median_spot
                    rate = kind["extracts_metal"] * outcomes.METAL_MAP_SCALE * metal
                    income.setdefault(unit_id, []).append((frame, rate))
            case "given":
                # the frame of a gift or capture is the new owner's alone
                current = owners[unit_id][-1]
                current[2] = frame - 1
                owners[unit_id].append([event["team"], frame, game.last_frame + 1, current[3]])
            case "destroyed":
                owners[unit_id][-1][2] = frame
            case _:
                continue
    return {unit: [tuple(owner) for owner in found] for unit, found in owners.items()}, income


def _sent_lives(sends: Sequence[tuple[int, int, int, int]]) -> dict[int, list[tuple[int, int]]]:
    """Per unit sent, the first frame it was sent in each life and owner and the end of
    that ownership."""
    first: dict[tuple[int, int, int], int] = {}
    for unit_id, sent_frame, until, life in sends:
        key = (unit_id, life, until)
        first[key] = min(sent_frame, first.get(key, sent_frame))
    found: dict[int, list[tuple[int, int]]] = {}
    for (unit_id, _, until), sent_frame in first.items():
        found.setdefault(unit_id, []).append((sent_frame, until))
    return found


def _mission_rows(mission, window_end, deaths, ally_of, sent, extractor_income) -> list[dict]:
    side = ally_of[mission["team"]]
    reach = outcomes.AROUND**2
    seconds = outcomes.EXTRACTOR_SECONDS
    rows = []
    for death in deaths.iter_rows(named=True):
        frame = death["frame"]
        if not mission["start_frame"] < frame <= window_end:
            continue
        near = (death["x"] - mission["target_x"]) ** 2 + (
            death["z"] - mission["target_z"]
        ) ** 2 <= reach

        def was_sent(unit_id: int | None, frame: int = frame) -> bool:
            return any(start <= frame <= until for start, until in sent.get(unit_id, ()))

        if death["ally"] == side:
            counted = near or was_sent(death["unit_id"])
            counted = counted or (death["team"] == mission["team"] and death["static"])
            killed = False
        else:
            by_sent = was_sent(death["attacker"], death["action_frame"])
            counted = death["killer_ally"] == side and (near or by_sent)
            killed = True
        if not counted:
            continue
        scored = death["metal"]
        if death["extractor"] and death["finished"]:
            lives = [
                rate
                for created, rate in extractor_income.get(death["unit_id"], ())
                if created <= frame
            ]
            scored += (lives[-1] if lives else 0.0) * seconds
        rows.append(
            {
                "team": mission["team"],
                "mission": mission["mission"],
                "frame": frame,
                "unit_id": death["unit_id"],
                "killed": killed,
                "scored_metal": scored,
            }
        )
    return rows


def compare_rows(queried: pl.DataFrame, reference: pl.DataFrame) -> dict[str, int]:
    """How the queries' death rows and the reference's differ. A key is a death in a
    mission; one that comes more than once on a side is counted there, since a join would
    pair the copies and hide them."""
    key = ["team", "mission", "frame", "unit_id", "killed"]
    queried = queried.select(*key, pl.col("scored_metal").alias("query_metal"))
    reference = reference.cast({"team": pl.Int32})
    duplicates = {
        f"{side}_duplicates": frame.height - frame.select(key).unique().height
        for side, frame in (("query", queried), ("reference", reference))
    }
    joined = queried.join(reference, on=key, how="full", coalesce=True)
    both = joined.filter(pl.col("query_metal").is_not_null() & pl.col("scored_metal").is_not_null())
    return {
        "query_rows": queried.height,
        "reference_rows": reference.height,
        "only_query": joined.filter(pl.col("scored_metal").is_null()).height,
        "only_reference": joined.filter(pl.col("query_metal").is_null()).height,
        "metal_differs": both.filter(
            (pl.col("query_metal") - pl.col("scored_metal")).abs() > METAL_TOLERANCE
        ).height,
        **duplicates,
    }


# --- one game


@dataclass(frozen=True, kw_only=True)
class GameResults:
    steps: pl.DataFrame
    missions: pl.DataFrame
    deaths: pl.DataFrame
    state: pl.DataFrame
    reference: pl.DataFrame
    death_rules: pl.DataFrame
    chains: pl.DataFrame
    threats: pl.DataFrame


RESULT_FOLDERS = tuple(field.name for field in fields(GameResults))


def _write_game(
    out: Path,
    game_dir: Path,
    kinds: pl.DataFrame,
    army: fights.Settings,
    weapons: chains.Weapons,
    scratch: Path,
) -> None:
    name = _game_name(game_dir)
    paths = {folder: out / folder / f"{name}.parquet" for folder in RESULT_FOLDERS}
    if all(path.is_file() for path in paths.values()):
        return
    results = _score_game(game_dir, kinds, army, weapons, scratch)
    for folder, path in paths.items():
        frame = getattr(results, folder)
        _write(path, frame.with_columns(pl.lit(name).alias("game")))
    print(f"scored {name}", file=sys.stderr, flush=True)


def _score_game(
    game_dir: Path,
    kinds: pl.DataFrame,
    army: fights.Settings,
    weapons: chains.Weapons,
    scratch: Path,
) -> GameResults:
    game = outcomes.read_game(game_dir, kinds, army)
    result = json.loads((game_dir / "result.json").read_text())
    ours = sorted({row["team"] for row in result["teams"] if row["ai"] == AI})
    starts = {team: (x, z) for team, x, z in game.starts.iter_rows()}
    found = missions.approximate_missions(
        missions.game_lines(game_dir), game.map_x, game.map_z, starts, game.last_frame
    )
    with outcomes.connect(scratch) as connection:
        outcomes.load(connection, game, kinds, weapons)
        counted = outcomes.counted_deaths(connection)
        pool = _death_pool(game, outcomes.death_causes(connection))
        fight_deaths, classes = _death_classes(game, counted, pool, kinds)
        steps = outcomes.extractor_steps(connection)
        scored = outcomes.score_missions(connection, found)
        deaths = outcomes.mission_deaths(connection)
        state = outcomes.mission_state(connection)
        threats = _threats(game, army, fight_deaths, counted, pool, classes, ours, connection)
    reference = reference_rows(game, counted, found, kinds)
    comparison = pl.DataFrame([compare_rows(deaths, reference)])
    death_rules = pl.concat(
        [
            frame.group_by("class")
            .agg(
                pl.len().cast(pl.Int64).alias("deaths"),
                pl.col("metal").sum(),
                pl.col("value").sum(),
            )
            .with_columns(pl.lit(table).alias("table"))
            for table, frame in (
                (GAP, classes),
                (
                    UNCOUNTED,
                    pool.filter(pl.col("uncounted").is_not_null()).rename({"uncounted": "class"}),
                ),
            )
        ],
        how="diagonal_relaxed",
    )
    chain_counts = (
        pool.with_columns(pl.col("team").is_in(ours).alias("evaluated"))
        .group_by(
            "evaluated",
            "cause",
            "start_cause",
            "credit_kind",
            "credit_cause",
            "counted",
            "counted_by_root",
            "newly",
            "spent",
            "ambiguous",
            "flips",
            "flips_first",
        )
        .agg(pl.len().cast(pl.Int64).alias("deaths"), pl.col("metal").sum())
    )
    return GameResults(
        steps=steps,
        missions=scored,
        deaths=deaths,
        state=state,
        reference=comparison,
        death_rules=death_rules,
        chains=chain_counts,
        threats=threats,
    )


def _threats(
    game: outcomes.Game,
    army: fights.Settings,
    fight_deaths: pl.DataFrame,
    counted: pl.DataFrame,
    pool: pl.DataFrame,
    classes: pl.DataFrame,
    ours: Sequence[int],
    connection,
) -> pl.DataFrame:
    """`eval fights`'s threats of the game (`fights.game_tables`), with eval fights' sums
    (`threat_outcomes.threat_rows`) and those of `outcomes.deaths_at_threats` for each
    source of `THREAT_SOURCES` but eval fights: one row per threat and source."""
    army_game, found = fights.load_game(game.stem, army)
    hurt = analysis.hurt_events(
        army_game, found["hits"], found["events"], found["damage"], game.last_frame
    )
    events = analysis.threat_events(
        army_game,
        hurt,
        found["visibility"],
        sorted(army_game.teams),
        game.last_frame,
        sighted_senses=context_army.SIGHTED_SENSES,
    )
    format_8 = int(found["game"]["version"][0]) >= state_tables.ARMY_FORMAT
    rows = threat_outcomes.threat_rows(
        army_game,
        events,
        fight_deaths.with_columns(pl.col("killer").cast(pl.Int64)),
        game.last_frame,
        found["unit_damage"] if format_8 else None,
    )
    numbered = events.with_columns(
        pl.struct("kind", "run").rank("dense").over("team").cast(pl.Int64).alias("threat")
    )
    keys = numbered.group_by("team", "kind", "run", maintain_order=True).agg(
        pl.col("threat").first()
    )
    threat_events = numbered.select(
        pl.col("team").cast(pl.Int32),
        "threat",
        pl.col("frame").cast(pl.Int64),
        pl.col("x").cast(pl.Float64),
        pl.col("z").cast(pl.Float64),
    )
    theirs = _as_scored_deaths(fight_deaths, game, army.kinds)
    of_class = classes.select("frame", "unit_id", "class")
    deaths_of = {
        SAME_DEATHS: theirs,
        SCORING: counted,
        DEATHS_OF: game.deaths_of.select(list(outcomes.DEATH_SCHEMA)),
        **{
            name: (counted if name in SCORING_CLASSES else theirs).join(
                of_class.filter(pl.col("class") == name).drop("class"), on=["frame", "unit_id"]
            )
            for name in DEATH_CLASSES
            if name != IN_BOTH
        },
        **{
            name: _destroyed_by_the_other(pool.filter(pl.col("uncounted") == name), game)
            for name in UNCOUNTED_CLASSES
        },
        **{
            name: counted.join(
                pool.filter(pl.col("newly") == name).select("frame", "unit_id"),
                on=["frame", "unit_id"],
            )
            for name in NEW_CLASSES
        },
    }
    for flips, gained, lost in (
        ("flips", AMBIGUOUS_GAINED, AMBIGUOUS_LOST),
        ("flips_first", AMBIGUOUS_FIRST_GAINED, AMBIGUOUS_FIRST_LOST),
    ):
        deaths_of[gained] = _destroyed_by_the_other(
            pool.filter(pl.col(flips) & ~pl.col("counted")), game
        )
        deaths_of[lost] = counted.join(
            pool.filter(pl.col(flips) & pl.col("counted")).select("frame", "unit_id"),
            on=["frame", "unit_id"],
        )
    summed = [
        rows.with_row_index("_order")
        .join(keys.with_row_index("_order").select("_order", "threat"), on="_order")
        .select(
            pl.col("team").cast(pl.Int32),
            "threat",
            pl.lit(EVAL_FIGHTS).alias("source"),
            "lost_value",
            "killed_value",
            pl.lit(None, pl.Float64).alias("lost_metal"),
            pl.lit(None, pl.Float64).alias("killed_metal"),
        )
    ]
    for source, deaths in deaths_of.items():
        checked = outcomes.deaths_at_threats(connection, threat_events, _threat_deaths(deaths))
        summed.append(
            checked.select(
                pl.col("team").cast(pl.Int32),
                "threat",
                pl.lit(source).alias("source"),
                "lost_value",
                "killed_value",
                "lost_metal",
                "killed_metal",
            )
        )
    return pl.concat(summed).with_columns(pl.col("team").is_in(list(ours)).alias("evaluated"))


def _threat_deaths(deaths: pl.DataFrame) -> pl.DataFrame:
    """The columns of `deaths` `outcomes.deaths_at_threats` reads, in the scoring's types."""
    names = ("unit_id", "frame", "team", "ally", "killer_ally", "metal", "value", "x", "z")
    return deaths.select(pl.col(name).cast(outcomes.DEATH_SCHEMA[name]) for name in names)


def _destroyed_by_the_other(deaths: pl.DataFrame, game: outcomes.Game) -> pl.DataFrame:
    """`deaths` as if the other side had destroyed them, to size what they would add."""
    sides = sorted(set(game.teams["ally_team"]))
    if len(sides) != 2:
        raise ValueError(f"{game.stem}: {len(sides)} sides; sizing assumes two")
    return deaths.with_columns(
        pl.col("ally")
        .replace_strict({sides[0]: sides[1], sides[1]: sides[0]}, return_dtype=pl.Int32)
        .alias("killer_ally")
    )


def _death_pool(game: outcomes.Game, causes: pl.DataFrame) -> pl.DataFrame:
    """Every death of `causes` (`outcomes.death_causes`) with its place and cost built, why
    it is ``uncounted`` (`UNCOUNTED_CLASSES`, null when it counts, is spent or the game
    named its destroyer), and why the fight counts it when the root rule did not
    (``newly``, `NEW_CLASSES`)."""
    cause = pl.col("cause")
    uncounted = (
        pl.when((cause == "named") | pl.col("counted") | pl.col("spent"))
        .then(pl.lit(None, pl.String))
        .when(cause == "reclaimed")
        .then(pl.lit(UNCOUNTED_RECLAIMED))
        .when(cause == "decay")
        .then(pl.lit(UNCOUNTED_DECAY))
        .when(cause == "lua")
        .then(pl.lit(UNCOUNTED_LUA))
        .when(cause == "other")
        .then(pl.lit(UNCOUNTED_OTHER))
        .when(cause == "crash")
        .then(pl.lit(UNCOUNTED_CRASH))
        .when(cause == "own order")
        .then(pl.lit(UNCOUNTED_OWN_ORDER))
        .when(cause == "untraceable")
        .then(pl.lit(UNCOUNTED_NO_WEAPON))
        .when(pl.col("root_ally").is_null())
        .then(pl.lit(UNCOUNTED_UNTRACED))
        .otherwise(pl.lit(UNCOUNTED_OWN_CHAIN))
    )
    credit = pl.col("credit_cause")
    newly = (
        pl.when(~pl.col("counted") | pl.col("counted_by_root"))
        .then(pl.lit(None, pl.String))
        .when(credit == "crash")
        .then(pl.lit(NEW_CRASH))
        .when(credit == "named")
        .then(pl.lit(NEW_KILLED_UNIT))
        .otherwise(pl.lit(NEW_OTHER_UNIT))
    )
    return (
        causes.join(game.destroyed.select("event_order", "x", "z"), on="event_order")
        .join(
            game.death_costs.select("frame", "unit_id", "metal", "value"),
            on=["frame", "unit_id"],
            how="left",
        )
        .with_columns(
            pl.col("metal", "value").fill_null(0.0),
            uncounted.alias("uncounted"),
            newly.alias("newly"),
        )
        .unique(["frame", "unit_id"], keep="first", maintain_order=True)
    )


def _death_classes(
    game: outcomes.Game, counted: pl.DataFrame, pool: pl.DataFrame, kinds: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The game's deaths by eval fights (`breakdown.enemy_deaths`, as
    `breakdown.game_breakdown` gives them to `threat_outcomes.threat_rows`), and every
    death of it or of the scoring (`counted`) with its metal and value built and why it is
    in one and not the other (`DEATH_CLASSES`), from how its chain began (`pool`,
    `_death_pool`)."""
    tables = {
        name: pl.read_parquet(state_tables.table_path(game.stem, name))
        for name in ("events", "units", "hits")
    }
    ally_of = dict(game.teams.iter_rows())
    events = tables["events"].with_columns(
        pl.col("team").cast(pl.Int16), pl.col("from_team").cast(pl.Int16)
    )
    lives = _lives(events)
    last_hits = (
        tables["hits"]
        .select(pl.col("unit_id").cast(pl.Int64), pl.col("frame").cast(pl.Int64).alias("last_hit"))
        .sort("last_hit")
    )
    every = (
        lives.filter(pl.col("kind") == "destroyed")
        .select(
            pl.col("frame").cast(pl.Int64),
            pl.col("unit_id").cast(pl.Int64),
            "weapon_def",
            pl.col("reclaimed").fill_null(False),
        )
        .unique(["frame", "unit_id"], keep="first")
        .sort("frame")
        .join_asof(
            last_hits, left_on="frame", right_on="last_hit", by="unit_id", check_sortedness=False
        )
        .join(
            outcomes.lost_cost(
                outcomes.death_progress(lives, tables["units"], tables["hits"], kinds, ally_of),
                kinds,
            ).select("frame", "unit_id", "unit_def", "metal", "value"),
            on=["frame", "unit_id"],
            how="left",
        )
        .join(
            pool.select(
                "frame",
                "unit_id",
                "ally",
                "cause",
                "root_ally",
                "credit_kind",
                "credit_cause",
                "spent",
            ),
            on=["frame", "unit_id"],
            how="left",
        )
    )
    fight_deaths = breakdown.enemy_deaths(lives, tables["units"], tables["hits"], kinds, ally_of)
    theirs = fight_deaths.select(
        pl.col("frame").cast(pl.Int64),
        pl.col("unit_id").cast(pl.Int64),
        pl.lit(True).alias("theirs"),
    )
    mine = counted.select("frame", "unit_id", pl.lit(True).alias("mine"))
    decided = game.deaths_of.select("frame", "unit_id", pl.lit(True).alias("decided"))
    joined = (
        mine.join(theirs, on=["frame", "unit_id"], how="full", coalesce=True)
        .join(every, on=["frame", "unit_id"], how="left")
        .join(decided, on=["frame", "unit_id"], how="left")
        .with_columns(pl.col("mine", "theirs", "decided").fill_null(False))
    )
    return fight_deaths, joined.with_columns(_death_class().alias("class"))


def _death_class() -> pl.Expr:
    """Why a death is in the scoring's deaths (``mine``) and eval fights' (``theirs``) or
    in one only, `DEATH_CLASSES`, from its own cause, the other side's nearest unit or
    action in its chain (``credit_kind``, ``credit_cause``), whether `Deaths.of` counted it
    (``decided``), and for eval fights' alone, the chain's root and the last hit."""
    crashed = pl.col("weapon_def") == AIRCRAFT_CRASHED
    late = (pl.col("frame") - pl.col("last_hit")) > HIT_BEFORE
    mine_only = pl.col("mine") & ~pl.col("theirs")
    credit, by_unit = pl.col("credit_cause"), pl.col("credit_kind") == "unit"
    chained = pl.col("cause").is_in(["explosion", "shot", "factory"])
    return (
        pl.when(pl.col("mine") & pl.col("theirs"))
        .then(pl.lit(IN_BOTH))
        .when(mine_only & pl.col("spent").fill_null(False))
        .then(pl.lit(ONLY_SPENT))
        .when(mine_only & (pl.col("cause") == "factory"))
        .then(pl.lit(ONLY_FACTORY))
        .when(mine_only & (credit == "crash"))
        .then(pl.lit(ONLY_CRASH))
        .when(mine_only & credit.is_in(["bomb", "own order"]))
        .then(pl.lit(ONLY_ENEMY_ORDER))
        .when(mine_only & ~by_unit & (credit == "shot"))
        .then(pl.lit(ONLY_SHOT))
        .when(mine_only & by_unit & pl.col("decided"))
        .then(pl.lit(ONLY_UNIT_CHAIN_HURT))
        .when(mine_only & by_unit)
        .then(pl.lit(ONLY_UNIT_CHAIN))
        .when(mine_only & pl.col("decided"))
        .then(pl.lit(ONLY_NAMED_CHAIN_HURT))
        .when(mine_only)
        .then(pl.lit(ONLY_NAMED_CHAIN))
        .when(pl.col("reclaimed"))
        .then(pl.lit(ONLY_RECLAIMED))
        .when(crashed & late)
        .then(pl.lit(ONLY_CRASHED_LATE))
        .when(crashed)
        .then(pl.lit(ONLY_CRASHED))
        .when(chained & pl.col("root_ally").is_null())
        .then(pl.lit(ONLY_UNTRACED))
        .when(chained)
        .then(pl.lit(ONLY_OWN_CHAIN))
        .otherwise(pl.lit(ONLY_OTHER))
    )


def _as_scored_deaths(
    fight_deaths: pl.DataFrame, game: outcomes.Game, kinds: pl.DataFrame
) -> pl.DataFrame:
    """Eval fights' deaths with the columns of the scoring's (`outcomes.DEATH_SCHEMA`) that
    the threat sums read, the metal built from their value as the scoring takes it."""
    ally_of = dict(game.teams.iter_rows())
    costs = outcomes.lost_cost(
        fight_deaths.select(
            "frame", "unit_id", "unit_def", pl.lit(True).alias("finished"), "lost_value"
        ),
        kinds,
    )
    return fight_deaths.join(
        costs.select("frame", "unit_id", "metal", "value"),
        on=[pl.col("frame").cast(pl.Int64), pl.col("unit_id").cast(pl.Int64)],
        how="left",
    ).select(
        pl.col("frame").cast(pl.Int64),
        pl.col("unit_id").cast(pl.Int64),
        pl.col("team").cast(pl.Int32),
        pl.col("team").replace_strict(ally_of, return_dtype=pl.Int32).alias("ally"),
        pl.col("killer")
        .replace_strict(ally_of, default=None, return_dtype=pl.Int32)
        .alias("killer_ally"),
        "metal",
        "value",
        pl.col("x").cast(pl.Float64),
        pl.col("z").cast(pl.Float64),
    )


# --- files


def _weapons(games: Sequence[Path], unit_defs: dict, bar_dir: Path, scratch: Path) -> tuple:
    """The weapon table of the game version (`chains.read_weapons`), and where the weapon
    numbers guessed from `games` (`chains.weapon_roles`, from all their life events) part
    from it, with the deaths of each number in the games."""
    weapons = chains.read_weapons(bar_dir, GAME_VERSION, unit_defs)
    frames = []
    for game_dir in games:
        events = pl.read_parquet(state_tables.table_path(game_dir / "state", "events"))
        frames.append(
            events.with_row_index("event_order")
            .filter(pl.col("kind").is_in(["created", "destroyed"]))
            .with_columns(pl.lit(_game_name(game_dir)).alias("game"))
            .select(list(chains.RUN_EVENT_SCHEMA))
            .cast(chains.RUN_EVENT_SCHEMA)
        )
    run_events = pl.concat(frames)
    with outcomes.connect(scratch) as connection:
        guessed = chains.weapon_roles(connection, run_events, weapons)
    deaths = (
        run_events.filter((pl.col("kind") == "destroyed") & (pl.col("weapon_def") >= 0))
        .group_by("weapon_def")
        .agg(pl.len().cast(pl.Int64).alias("deaths"))
    )
    agreement = (
        chains.role_agreement(guessed, weapons)
        .join(deaths, on="weapon_def", how="left")
        .with_columns(pl.col("deaths").fill_null(0))
    )
    return weapons, agreement


def _start(
    out: Path, games: Sequence[Path], weapons: chains.Weapons, agreement: pl.DataFrame
) -> None:
    """Write the manifest of this run, its weapon table and the guess's agreement with it;
    remove what was made with other settings."""
    folder = out / WEAPONS
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("owners", "bombs"):
        getattr(weapons, name).write_parquet(folder / f"{name}.parquet")
    agreement.write_parquet(folder / f"{AGREEMENT}.parquet")
    settings = {
        "queries": outcomes.settings(),
        "least_units": LEAST_UNITS,
        "code": _digest(
            [*sorted(outcomes.SQL.glob("*.sql")), *(Path(module.__file__) for module in CODE)]
        ),
        "weapons": hashlib.sha256(
            json.dumps(
                {name: getattr(weapons, name).to_dicts() for name in ("owners", "bombs")},
                sort_keys=True,
            ).encode()
        ).hexdigest(),
    }
    path = out / MANIFEST
    if path.is_file() and json.loads(path.read_text()).get("settings") != settings:
        for folder in RESULT_FOLDERS:
            shutil.rmtree(out / folder, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"games": [_game_name(game_dir) for game_dir in games], "settings": settings}
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def _digest(paths: Sequence[Path]) -> str:
    found = hashlib.sha256()
    for path in paths:
        found.update(path.name.encode())
        found.update(path.read_bytes())
    return found.hexdigest()


def _game_name(game_dir: Path) -> str:
    return f"{game_dir.parent.parent.name}-{game_dir.name}"


def _write(path: Path, frame: pl.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    frame.write_parquet(partial)
    partial.rename(path)


def _read_all(folder: Path, names: Sequence[str]) -> pl.DataFrame:
    frames = [pl.read_parquet(folder / f"{name}.parquet") for name in names]
    return pl.concat(frames, how="diagonal_relaxed")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    np.seterr(all="ignore")
    if sys.argv[1] == "--report":
        folder = Path(sys.argv[2])
        (folder / "screen0.md").write_text(report(folder))
    else:
        main(Path(sys.argv[1]), sys.argv[2:])
