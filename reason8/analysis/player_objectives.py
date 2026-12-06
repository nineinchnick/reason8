"""Objectives per player: the game's own milestones and strikes, and measures by role.

Usage::

    uv run reason8 analysis player-objectives           # data/state-v8 -> player-objectives/
    uv run reason8 analysis player-objectives --report  # docs/research/player-objectives.md

A team's result says little about one of its eight players. This pass computes, per player
(a team in BAR's terms) of every re-simulated game (``data/state-v8``, its first 20
minutes), what the game's end-of-game statistics mark on their charts, the
``MILESTONES`` and strikes of BAR's team stats gadget (``luarules/gadgets/api_teamstats.lua``),
taken as close to the gadget's rules as the state tables allow, and a few measures of its own
by role: how long a position held, what it destroyed and lost, how much of the enemy's army
stood in its area, and what it sent to its allies. `report` measures which of them tell the
team's result beyond the team's economy at the same minute, on held-out games.

What differs from the gadget, and why:

- A unit's value is its metal cost plus a sixtieth of its energy cost, as the gadget counts it,
  from the unit files of the game version (`reason8.game.unitdefs`), not as the game loaded
  them; types whose file builds its table with code (commander levels, drones) have no cost.
- A unit destroyed before it was finished is worth its cost times its build progress at the
  last snapshot before (every 5 s); one made and lost between two snapshots is worth nothing.
- An aircraft that crashed after being shot down goes to the enemy team that last hit it
  first (the ``hits`` table keeps only each enemy team's first hit of a unit).
- What a loss was lost to comes from the engine's damage type (the negated ``weapon_def``):
  self-destruction that the game itself carries out and upgrades built over an extractor are
  both "removed by the game" (``lost_other``); the gadget tells them apart from the unit.
- A strike is marked when its final losses pass the gadget's bar, at its start, as the gadget
  marks it; the team credited with the raid is the one that dealt the most over the whole
  strike, where the gadget keeps the one that led when the bar was passed.
- Nukes launched are not in the state (no stockpile events); a unit killed by a nuke silo's
  weapon cannot be told from one killed by any other weapon of the silo. Within 20 minutes
  both are rare; neither is computed.
- ``team_died`` comes from the replay's own team messages (``team_died``), and a player's
  ``resign`` from the same stream.
- The ranking that ``GG.AllyTeamRanking`` gives (``luarules/gadgets/game_allyteam_ranking.lua``)
  only exists in free-for-all games: in an 8v8 the gadget samples 0. Its score, the finished
  units' metal plus energy over 65, the stored resources and the progress of what is being
  built, is close to ``unit_value`` here.

The output, in ``<data dir>/player-objectives/`` (player data: it stays in the data dir):
``unit_types.parquet`` (cost, bucket and milestone flags per game version and type),
``milestones.parquet`` (one row per milestone reached: replay, team, key, frame and, for a
strike, its value, share, cause, side and victim), ``minutes.parquet`` (one row per replay,
team and minute of `MINUTES`: value, economy and the running measures), ``teams.parquet``
(one row per replay and team: start, area, when it fell, was breached, resigned, died) and
``players.parquet`` (the teams with their position, role, side, result and split from the
opening dataset).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

from reason8.context.table import game_states, state_dir, state_stem
from reason8.game.unitdefs import UnitDef, game_unit_defs
from reason8.headless import tables as state_tables
from reason8.openings import dataset as openings
from reason8.paths import data_dir
from reason8.replays import tables as replay_tables
from reason8.replays.replay import GAME_SPEED

# --- the gadget's constants (api_teamstats.lua)

ENERGY_PER_METAL = 60
STRIKE_GAP = 20 * GAME_SPEED
STRIKE_VALUE = 300
STRIKE_SHARE = 0.1
STRIKE_BIG = 4000
#: Strikes the player card shows: those that cost at least a quarter of what they hit.
SHOWN_SHARE = 0.25
FUSION_ENERGY = 500
ADVANCED_FUSION_ENERGY = 2500
ARMED_GROUPS = frozenset({"weapon", "aa", "sub", "emp", "explo", "weaponaa", "weaponsub"})
SIDE_OF = {
    "economy": "eco",
    "factories": "eco",
    "builders": "eco",
    "utility": "eco",
    "army": "mil",
    "air": "mil",
    "sea": "mil",
    "defense": "mil",
    "strategic": "mil",
}
#: The buckets whose kills the gadget counts as army and as economy killed.
KILLED_ARMY = ("army", "air", "sea", "defense", "strategic")
KILLED_ECO = ("economy",)

#: The milestones a finished unit reaches (the gadget's ``built`` tests), in its order.
BUILT_MILESTONES = (
    "tech2",
    "tech3",
    "nuke",
    "antinuke",
    "lrpc",
    "moho",
    "converter",
    "adv_converter",
    "fusion",
    "afus",
    "geo",
    "radar",
    "nano",
    "air",
    "naval",
)
#: Every milestone this pass computes.
MILESTONES = (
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

# The engine's damage types (Recoil, rts/Sim/Objects/SolidObject.h): a unit destroyed by
# one of them has the type negated as its weapon.
WATER = -5
SELF_DESTRUCT = (-10, -18)
RECLAIMED = (-12, -16, -19, -20)
AIRCRAFT_CRASHED = -8

# --- our own measures

#: The minutes at which the running measures are taken: every minute of the 20.
MINUTES = tuple(range(1, 21))
#: Seconds over which income is averaged before a minute.
INCOME_SECONDS = 30
#: A position falls when the enemy has destroyed at least this much of its structures and as
#: much as it still has standing, or kills its commander.
FALL_VALUE = 1000
#: A position's area is breached when enemy land and sea army worth this much stands in it.
BREACH_VALUE = 1000
GAMES_PER_CHUNK = 25
WORKERS = 6


# --- unit types


def unit_facts(unit: UnitDef) -> dict:
    """What the gadget reads of a unit type, from its unit file: value, bucket, tech level,
    side and the milestones it reaches when finished."""
    custom = unit.custom
    group = str(custom.get("unitgroup") or "")
    tech = custom.get("techlevel")
    tech = int(float(tech)) if isinstance(tech, int | float | str) and str(tech).strip() else 1
    static = unit.is_static
    builder = bool(unit.fields.get("builder")) or unit.number("workertime") > 0
    factory = builder and static and bool(unit.build_options)
    flies = bool(unit.fields.get("canfly"))
    movement = str(unit.fields.get("movementclass") or "").lower()
    ship = "boat" in movement or "ship" in movement
    armed = unit.has_weapons or group in ARMED_GROUPS
    commander = custom.get("iscommander") is not None
    if factory:
        bucket = "factories"
    elif builder:
        bucket = "builders"
    elif group in ("nuke", "antinuke") or custom.get("islrpc") is not None:
        bucket = "strategic"
    elif group in ("energy", "metal"):
        bucket = "economy"
    elif group == "util":
        bucket = "utility"
    elif static:
        bucket = "defense" if armed else "utility"
    elif flies:
        bucket = "air"
    elif ship:
        bucket = "sea"
    else:
        bucket = "army" if armed else "utility"
    plant = (
        unit.number("energymake")
        if static and not custom.get("geothermal") and not commander and tech >= 2
        else 0.0
    )
    converter = custom.get("energyconv_capacity") is not None
    built = {
        "tech2": tech == 2,
        "tech3": tech >= 3,
        "nuke": group == "nuke",
        "antinuke": group == "antinuke",
        "lrpc": custom.get("islrpc") is not None,
        "moho": unit.number("extractsmetal") > 0 and tech >= 2,
        "converter": converter,
        "adv_converter": converter and tech >= 2,
        "fusion": plant >= FUSION_ENERGY,
        "afus": plant >= ADVANCED_FUSION_ENERGY,
        "geo": custom.get("geothermal") is not None,
        "radar": unit.number("radardistance") > 0 and static and group == "util",
        "nano": builder and not factory and static,
        "air": bucket == "air",
        "naval": bucket == "sea",
    }
    return {
        "unit_def": unit.name,
        "value": unit.number("metalcost") + unit.number("energycost") / ENERGY_PER_METAL,
        "bucket": bucket,
        "side": SIDE_OF.get(bucket),
        "tech": tech,
        "static": static,
        "commander": commander,
        "strike_class": "air" if flies else ("artillery" if custom.get("islrpc") else "ground"),
        "nuke_silo": group == "nuke",
        **{f"m_{key}": value for key, value in built.items()},
    }


def unit_types(games: Iterable[str], content_dir: Path) -> pl.DataFrame:
    """`unit_facts` of every unit type of each game version installed in `content_dir`."""
    rows = []
    for game in sorted(set(games)):
        for unit in game_unit_defs(content_dir, game).values():
            rows.append({"game": game, **unit_facts(unit)})
    return pl.DataFrame(rows)


# --- one game


def _lives(events: pl.DataFrame) -> pl.DataFrame:
    """The life events (created, finished, given, destroyed) in order, with the life of the
    unit id they belong to (``life``), its ``created_frame`` and whether it was finished
    before the event (``finished_before``)."""
    kind = pl.col("kind").cast(pl.String)
    return (
        events.with_row_index("order")
        .with_columns(kind.alias("kind"), pl.col("unit_def").cast(pl.String))
        .filter(pl.col("kind").is_in(["created", "finished", "given", "destroyed"]))
        .with_columns(
            (pl.col("kind") == "created").cast(pl.Int32).cum_sum().over("unit_id").alias("life")
        )
        .filter(pl.col("life") > 0)
        .with_columns(
            pl.col("frame").first().over("unit_id", "life").alias("created_frame"),
            ((pl.col("kind") == "finished").cast(pl.Int32).cum_sum().over("unit_id", "life") > 0)
            .shift(1)
            .over("unit_id", "life")
            .fill_null(False)
            .alias("finished_before"),
        )
    )


def _value_changes(lives: pl.DataFrame, types: pl.DataFrame) -> pl.DataFrame:
    """Per team and frame, the change of the value of its finished units: in all, on the
    economy side without commanders (``eco_value``), on the military side (``mil_value``) and
    of its structures without commanders (``structure_value``)."""
    typed = lives.join(types, on="unit_def", how="left").with_columns(pl.col("value").fill_null(0))
    finished = typed.filter(pl.col("kind") == "finished").select(
        "frame", "team", "unit_def", pl.lit(1).alias("sign")
    )
    given = typed.filter((pl.col("kind") == "given") & pl.col("finished_before"))
    given_in = given.select("frame", "team", "unit_def", pl.lit(1).alias("sign"))
    given_out = given.select(
        "frame", pl.col("from_team").alias("team"), "unit_def", pl.lit(-1).alias("sign")
    )
    lost = typed.filter((pl.col("kind") == "destroyed") & pl.col("finished_before")).select(
        "frame", "team", "unit_def", pl.lit(-1).alias("sign")
    )
    changes = pl.concat([finished, given_in, given_out, lost]).join(
        types, on="unit_def", how="left"
    )
    value = pl.col("sign") * pl.col("value").fill_null(0)
    not_commander = ~pl.col("commander").fill_null(False)
    return (
        changes.group_by("team", "frame")
        .agg(
            value.sum().alias("unit_value"),
            (value * ((pl.col("side") == "eco") & not_commander)).sum().alias("eco_value"),
            (value * (pl.col("side") == "mil")).sum().alias("mil_value"),
            (value * (pl.col("static").fill_null(False) & not_commander))
            .sum()
            .alias("structure_value"),
        )
        .sort("team", "frame")
        .with_columns(
            pl.col(name).cum_sum().over("team")
            for name in ("unit_value", "eco_value", "mil_value", "structure_value")
        )
    )


def _at(series: pl.DataFrame, wanted: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """`wanted` (team, frame) with the values of `series` (team, frame, `columns`, running
    totals) as of the frame before (0 before the first change)."""
    return (
        wanted.sort("frame")
        .with_columns((pl.col("frame") - 1).alias("_asof"))
        .join_asof(
            series.select("team", pl.col("frame").alias("_asof"), *columns).sort("_asof"),
            on="_asof",
            by="team",
            check_sortedness=False,
            strategy="backward",
        )
        .drop("_asof")
        .with_columns(pl.col(name).fill_null(0) for name in columns)
    )


def _deaths(
    lives: pl.DataFrame,
    units: pl.DataFrame,
    hits: pl.DataFrame,
    types: pl.DataFrame,
    ally_of: Mapping[int, int],
) -> pl.DataFrame:
    """Every unit destroyed, with its value, the team behind it (``killer``, null for none),
    the cause (`LOSS_CAUSES`) and the attacker's strike class."""
    destroyed = lives.filter(pl.col("kind") == "destroyed").join(types, on="unit_def", how="left")
    # progress of a unit lost unfinished: the last snapshot of it in this life
    building = units.filter(pl.col("build_pct") < 100).select(
        "unit_id", pl.col("frame").alias("_snap"), "build_pct"
    )
    destroyed = (
        destroyed.sort("frame")
        .join_asof(
            building.sort("_snap"),
            left_on="frame",
            right_on="_snap",
            by="unit_id",
            check_sortedness=False,
        )
        .with_columns(
            pl.when(pl.col("finished_before") | pl.col("built").fill_null(False))
            .then(pl.col("value").fill_null(0))
            .when(pl.col("_snap") >= pl.col("created_frame"))
            .then(pl.col("value").fill_null(0) * pl.col("build_pct") / 100)
            .otherwise(0.0)
            .alias("lost_value")
        )
    )
    # the attacking unit's type, from its own life events
    attacker_types = lives.select(
        pl.col("unit_id").alias("attacker"),
        pl.col("frame").alias("_at"),
        pl.col("unit_def").alias("attacker_def"),
    ).sort("_at")
    destroyed = destroyed.join_asof(
        attacker_types, left_on="frame", right_on="_at", by="attacker", check_sortedness=False
    )
    # a crashed aircraft goes to the enemy team that hit it
    enemy_hits = hits.select(
        "unit_id",
        pl.col("frame").alias("_hit"),
        pl.col("by_team").alias("hit_team"),
        pl.col("by_def").cast(pl.String),
    ).sort("_hit")
    destroyed = destroyed.join_asof(
        enemy_hits, left_on="frame", right_on="_hit", by="unit_id", check_sortedness=False
    )
    allies = pl.DataFrame(
        {"team": list(ally_of), "ally": list(ally_of.values())},
        schema={"team": pl.Int16, "ally": pl.Int16},
    )
    destroyed = (
        destroyed.with_columns(pl.col("by_team").cast(pl.Int16))
        .join(allies, on="team", how="left")
        .join(allies.rename({"team": "by_team", "ally": "by_ally"}), on="by_team", how="left")
    )
    enemy = pl.col("by_ally").is_not_null() & (pl.col("by_ally") != pl.col("ally"))
    crashed = (
        (pl.col("weapon_def") == AIRCRAFT_CRASHED)
        & ~enemy
        & pl.col("hit_team").is_not_null()
        & (pl.col("_hit") >= pl.col("created_frame"))
    )
    destroyed = (
        destroyed.with_columns(
            pl.when(crashed).then(pl.col("hit_team")).otherwise(pl.col("by_team")).alias("by_team"),
            pl.when(crashed)
            .then(pl.col("by_def"))
            .otherwise(pl.col("attacker_def"))
            .alias("attacker_def"),
        )
        .drop("by_ally")
        .join(allies.rename({"team": "by_team", "ally": "by_ally"}), on="by_team", how="left")
    )
    weapon = pl.col("weapon_def")
    cause = (
        pl.when(enemy)
        .then(pl.lit("enemy"))
        .when(weapon.is_in(RECLAIMED) | pl.col("reclaimed").fill_null(False))
        .then(pl.lit("reclaimed"))
        .when(weapon.is_in(SELF_DESTRUCT))
        .then(pl.lit("self_destruct"))
        .when(weapon == WATER)
        .then(pl.lit("water"))
        .when(
            (weapon >= 0) & pl.col("by_ally").is_not_null() & (pl.col("by_team") != pl.col("team"))
        )
        .then(pl.lit("friendly"))
        .otherwise(pl.lit("other"))
    )
    attacker_class = types.select(
        pl.col("unit_def").alias("attacker_def"),
        pl.col("strike_class").alias("attacker_class"),
        pl.col("nuke_silo").alias("attacker_nuke"),
    )
    return (
        destroyed.with_columns(cause.alias("cause"))
        .join(attacker_class, on="attacker_def", how="left")
        .select(
            "frame",
            "unit_id",
            "unit_def",
            pl.col("team").cast(pl.Int16),
            "ally",
            "bucket",
            "side",
            "static",
            pl.col("commander").fill_null(False),
            "lost_value",
            "cause",
            pl.when(pl.col("cause") == "enemy").then(pl.col("by_team")).alias("killer"),
            pl.col("attacker_class").fill_null("ground"),
            pl.col("attacker_nuke").fill_null(False),
        )
        .sort("frame")
    )


LOSS_CAUSES = ("enemy", "friendly", "reclaimed", "self_destruct", "water", "other")


def _strikes(deaths: pl.DataFrame, values: pl.DataFrame) -> list[dict]:
    """The gadget's strikes: an enemy's kills on a team no more than `STRIKE_GAP` apart, a
    milestone of a side (economy: ``eco_strike``, military: ``army_loss``) once it cost
    `STRIKE_VALUE` and a `STRIKE_SHARE` of what that side was worth before, or `STRIKE_BIG`
    outright; and a ``raid`` for the team that dealt the most of it."""
    kills = deaths.filter(
        (pl.col("cause") == "enemy")
        & ~pl.col("commander")
        & ~pl.col("attacker_nuke")
        & (pl.col("lost_value") > 0)
        & pl.col("side").is_not_null()
    ).sort("team", "frame")
    if kills.is_empty():
        return []
    kills = kills.with_columns(
        (
            (pl.col("frame") - pl.col("frame").shift(1).over("team")).fill_null(STRIKE_GAP + 1)
            > STRIKE_GAP
        )
        .cast(pl.Int32)
        .cum_sum()
        .over("team")
        .alias("strike")
    )
    starts = kills.group_by("team", "strike").agg(pl.col("frame").min())
    bases = _at(values, starts.select("team", "frame", "strike"), ["eco_value", "mil_value"])
    marks: list[dict] = []
    for (team, strike), group in kills.group_by("team", "strike", maintain_order=True):
        base_row = bases.filter((pl.col("team") == team) & (pl.col("strike") == strike)).row(
            0, named=True
        )
        start = base_row["frame"]
        lost = {
            side: group.filter(pl.col("side") == side)["lost_value"].sum()
            for side in ("eco", "mil")
        }
        # worth before it: the gadget adds the first loss back, which the tally here never took off
        base = {"eco": base_row["eco_value"], "mil": base_row["mil_value"]}
        by_class = (
            group.group_by("attacker_class")
            .agg(pl.col("lost_value").sum())
            .sort("lost_value", descending=True)
        )
        cause = by_class["attacker_class"][0]
        killers = (
            group.group_by("killer")
            .agg(pl.col("lost_value").sum(), pl.len())
            .sort("lost_value", descending=True)
        )
        severest, dearest = -1.0, None
        for side, key in (("eco", "eco_strike"), ("mil", "army_loss")):
            share = min(1.0, lost[side] / base[side]) if base[side] > 0 else 1.0
            if lost[side] >= STRIKE_VALUE and (share >= STRIKE_SHARE or lost[side] >= STRIKE_BIG):
                marks.append(
                    {
                        "team": team,
                        "key": key,
                        "frame": start,
                        "value": lost[side],
                        "share": share,
                        "cause": cause,
                        "side": side,
                        "victim": None,
                        "end_frame": group["frame"].max(),
                    }
                )
                if share >= severest:
                    severest, dearest = share, side
        if dearest is not None and killers["killer"][0] is not None:
            marks.append(
                {
                    "team": killers["killer"][0],
                    "key": "raid",
                    "frame": start,
                    "value": killers["lost_value"][0],
                    "share": severest,
                    "cause": cause,
                    "side": dearest,
                    "victim": team,
                    "end_frame": group["frame"].max(),
                }
            )
    return marks


def _first(frame: pl.DataFrame, team: str, key: str) -> list[dict]:
    """The first frame per `team` column of `frame`, as milestones `key`."""
    if frame.is_empty():
        return []
    return [
        {"team": row[team], "key": key, "frame": row["frame"]}
        for row in frame.group_by(team).agg(pl.col("frame").min()).iter_rows(named=True)
        if row[team] is not None
    ]


def _every(frame: pl.DataFrame, team: str, key: str) -> list[dict]:
    return [
        {"team": row[team], "key": key, "frame": row["frame"]}
        for row in frame.select(team, "frame").iter_rows(named=True)
        if row[team] is not None
    ]


def _starts(lives: pl.DataFrame, types: pl.DataFrame) -> pl.DataFrame:
    """Each team's start: where its first commander was created."""
    commanders = types.filter(pl.col("commander")).select("unit_def")
    return (
        lives.filter(pl.col("kind") == "created")
        .join(commanders, on="unit_def")
        .sort("frame")
        .group_by("team", maintain_order=True)
        .first()
        .select(
            pl.col("team").cast(pl.Int16),
            pl.col("x").alias("start_x"),
            pl.col("z").alias("start_z"),
        )
    )


def _enemy_in_area(
    units: pl.DataFrame, types: pl.DataFrame, starts: pl.DataFrame, ally_of: Mapping[int, int]
) -> pl.DataFrame:
    """Per snapshot and team, the value of the enemy's finished land and sea army standing in
    the team's area (``enemy_near``), and of the enemy's whole land and sea army
    (``enemy_army``). A team's area is the part of the map nearer to its start than to any
    other team's start, allied or enemy: every enemy unit on its own side's half of the line
    to the nearest start stands in no one's area."""
    army = types.filter(pl.col("bucket").is_in(["army", "sea"])).select("unit_def", "value")
    allies = pl.DataFrame(
        {"team": list(ally_of), "ally": list(ally_of.values())},
        schema={"team": pl.Int16, "ally": pl.Int16},
    )
    teams = starts.join(allies, on="team")
    empty = pl.DataFrame(
        schema={
            "team": pl.Int16,
            "frame": pl.Int32,
            "enemy_near": pl.Float64,
            "enemy_army": pl.Float64,
        }
    )
    if teams.is_empty():
        return empty
    snapshots = (
        units.filter(pl.col("build_pct") >= 100)
        .with_columns(pl.col("unit_def").cast(pl.String), pl.col("team").cast(pl.Int16))
        .join(army, on="unit_def")
        .join(allies, on="team")
        .select("frame", "unit_id", pl.col("ally").alias("unit_ally"), "x", "z", "value")
    )
    frames = units.select(pl.col("frame").unique())
    grid = teams.select("team", "ally").join(frames, how="cross")
    if snapshots.is_empty():
        return grid.select(
            "team", "frame", pl.lit(0.0).alias("enemy_near"), pl.lit(0.0).alias("enemy_army")
        )
    # the nearest start of every army unit in every snapshot
    nearest = (
        snapshots.join(teams.rename({"team": "area_team", "ally": "area_ally"}), how="cross")
        .with_columns(
            ((pl.col("x") - pl.col("start_x")) ** 2 + (pl.col("z") - pl.col("start_z")) ** 2).alias(
                "_d"
            )
        )
        .sort("_d")
        .group_by("frame", "unit_id", maintain_order=True)
        .first()
    )
    near = (
        nearest.filter(pl.col("area_ally") != pl.col("unit_ally"))
        .group_by(pl.col("area_team").alias("team"), "frame")
        .agg(pl.col("value").sum().cast(pl.Float64).alias("enemy_near"))
    )
    army_value = snapshots.group_by("unit_ally", "frame").agg(
        pl.col("value").sum().cast(pl.Float64).alias("enemy_army")
    )
    enemy_army = (
        grid.join(army_value, on="frame")
        .filter(pl.col("unit_ally") != pl.col("ally"))
        .group_by("team", "frame")
        .agg(pl.col("enemy_army").sum())
    )
    return (
        grid.join(near, on=["team", "frame"], how="left")
        .join(enemy_army, on=["team", "frame"], how="left")
        .select("team", "frame", pl.col("enemy_near", "enemy_army").fill_null(0.0))
        .sort("team", "frame")
    )


def game_measures(
    stem: Path,
    types: pl.DataFrame,
    shares: pl.DataFrame,
    team_messages: pl.DataFrame,
    minutes: Sequence[int] = MINUTES,
) -> dict[str, pl.DataFrame]:
    """The milestones, the measures at each of `minutes` and the per-team facts of one game.

    `types` are the unit types of the game's version (`unit_types`), `shares` the explicit
    resource and unit shares of its replay (with the sending ``team``), `team_messages` its
    ``team_died`` (``team``) and ``resign`` (``team``) messages."""
    tables = {
        name: pl.read_parquet(state_tables.table_path(stem, name))
        for name in ("game", "events", "units", "resources", "damage", "hits")
    }
    game = tables["game"].row(0, named=True)
    replay = game["replay"]
    ally_of = {row["team"]: row["ally_team"] for row in game["teams"] if not row["gaia"]}
    last_frame = game["last_frame"]
    types = types.drop("game")
    events = tables["events"].with_columns(
        pl.col("team").cast(pl.Int16), pl.col("from_team").cast(pl.Int16)
    )
    units = tables["units"]
    lives = _lives(events)
    values = _value_changes(lives, types)
    deaths = _deaths(lives, units, tables["hits"], types, ally_of)
    starts = _starts(lives, types)
    near = _enemy_in_area(units, types, starts, ally_of)

    # --- milestones
    marks: list[dict] = []
    finished = lives.filter(pl.col("kind") == "finished").join(types, on="unit_def", how="left")
    for key in BUILT_MILESTONES:
        marks += _first(finished.filter(pl.col(f"m_{key}").fill_null(False)), "team", key)
    enemy_kills = deaths.filter(pl.col("cause") == "enemy")
    marks += _first(enemy_kills.filter(pl.col("lost_value") > 0), "killer", "first_kill")
    marks += _first(deaths, "team", "first_loss")
    marks += _first(enemy_kills, "team", "first_enemy_loss")
    marks += _every(enemy_kills.filter(pl.col("commander")), "killer", "commander_kill")
    marks += _every(deaths.filter(pl.col("commander")), "team", "commander_lost")
    marks += _strikes(deaths, values)
    for key in ("team_died", "resign"):
        marks += _first(team_messages.filter(pl.col("action") == key), "team", key)
    milestone_schema = {
        "replay": pl.String,
        "team": pl.Int16,
        "key": pl.String,
        "frame": pl.Int32,
        "value": pl.Float64,
        "share": pl.Float64,
        "cause": pl.String,
        "side": pl.String,
        "victim": pl.Int16,
        "end_frame": pl.Int32,
    }
    milestones = pl.DataFrame(
        [
            {"replay": replay, **{key: None for key in milestone_schema if key != "replay"}, **mark}
            for mark in marks
        ],
        schema=milestone_schema,
    ).filter(pl.col("team").is_in(list(ally_of)))

    # --- when a position fell and was breached
    structure_kills = (
        enemy_kills.filter(pl.col("static") & ~pl.col("commander"))
        .select("team", "frame", "lost_value")
        .with_columns(pl.col("lost_value").cum_sum().over("team").alias("structures_killed"))
    )
    standing = _at(values, structure_kills.select("team", pl.col("frame") + 1), ["structure_value"])
    fell_structures = (
        structure_kills.with_columns(pl.col("frame") + 1)
        .join(standing, on=["team", "frame"])
        .filter(
            (pl.col("structures_killed") >= FALL_VALUE)
            & (pl.col("structures_killed") >= pl.col("structure_value"))
        )
        .group_by("team")
        .agg((pl.col("frame").min() - 1).alias("fell_structures"))
    )
    fell_commander = (
        enemy_kills.filter(pl.col("commander"))
        .group_by("team")
        .agg(pl.col("frame").min().alias("fell_commander"))
    )
    breached = (
        near.filter(pl.col("enemy_near") >= BREACH_VALUE)
        .group_by("team")
        .agg(pl.col("frame").min().alias("breach_frame"))
    )
    team_facts = (
        starts.join(fell_structures, on="team", how="left")
        .join(fell_commander, on="team", how="left")
        .join(breached, on="team", how="left")
        .with_columns(pl.min_horizontal("fell_structures", "fell_commander").alias("fell_frame"))
        .with_columns(
            pl.when(pl.col("fell_frame").is_null())
            .then(None)
            .when(pl.col("fell_frame") == pl.col("fell_commander"))
            .then(pl.lit("commander"))
            .otherwise(pl.lit("structures"))
            .alias("fell_by"),
            pl.lit(replay).alias("replay"),
            pl.lit(last_frame).alias("last_frame"),
        )
    )

    # --- the running measures at each minute
    wanted = pl.DataFrame(
        [
            {"team": team, "minute": minute, "frame": minute * 60 * GAME_SPEED}
            for team in ally_of
            for minute in minutes
            if minute * 60 * GAME_SPEED <= last_frame
        ],
        schema={"team": pl.Int16, "minute": pl.Int32, "frame": pl.Int32},
    )
    if wanted.is_empty():
        return {"milestones": milestones, "minutes": pl.DataFrame(), "teams": team_facts}
    at = _at(
        values, wanted.with_columns(pl.col("frame") + 1), list(values.columns[2:])
    ).with_columns(pl.col("frame") - 1)
    resources = tables["resources"].with_columns(pl.col("team").cast(pl.Int16))
    income = (
        wanted.join(
            resources.select("team", pl.col("frame").alias("_r"), "metal_income", "energy_income"),
            on="team",
        )
        .filter(
            (pl.col("_r") <= pl.col("frame"))
            & (pl.col("_r") > pl.col("frame") - INCOME_SECONDS * GAME_SPEED)
        )
        .group_by("team", "minute")
        .agg(pl.col("metal_income").mean(), pl.col("energy_income").mean())
    )

    def running(frame: pl.DataFrame, team: str, aggregations: Sequence[pl.Expr]) -> pl.DataFrame:
        return (
            wanted.join(frame.rename({team: "team"}).rename({"frame": "_f"}), on="team", how="left")
            .filter(pl.col("_f").is_null() | (pl.col("_f") <= pl.col("frame")))
            .group_by("team", "minute")
            .agg(*aggregations)
        )

    in_window = pl.col("_f").is_not_null()
    value = pl.col("lost_value")
    killed = running(
        enemy_kills.select(
            pl.col("killer").cast(pl.Int16), "frame", "lost_value", "bucket", "static"
        ),
        "killer",
        [
            (value * in_window).sum().alias("killed_value"),
            (value * in_window * pl.col("bucket").is_in(KILLED_ARMY)).sum().alias("killed_army"),
            (value * in_window * pl.col("bucket").is_in(KILLED_ECO)).sum().alias("killed_eco"),
            (value * in_window * pl.col("static").fill_null(False))
            .sum()
            .alias("killed_structures"),
        ],
    )
    lost = running(
        deaths.select("team", "frame", "lost_value", "cause", "static", "commander"),
        "team",
        [
            *(
                (value * in_window * (pl.col("cause") == cause)).sum().alias(f"lost_{cause}")
                for cause in LOSS_CAUSES
            ),
            (
                value
                * in_window
                * (pl.col("cause") == "enemy")
                * pl.col("static").fill_null(False)
                * ~pl.col("commander").fill_null(False)
            )
            .sum()
            .alias("structures_killed"),
        ],
    )
    damage = tables["damage"].with_columns(
        pl.col("team").cast(pl.Int16), pl.col("by_team").cast(pl.Int16)
    )
    enemy_damage = damage.filter(
        pl.col("team").replace_strict(ally_of, default=-1)
        != pl.col("by_team").replace_strict(ally_of, default=-2)
    )
    dealt = running(
        enemy_damage.select(pl.col("by_team"), "frame", "damage"),
        "by_team",
        [(pl.col("damage") * in_window).sum().alias("damage_dealt")],
    )
    taken = running(
        enemy_damage.select("team", "frame", "damage"),
        "team",
        [(pl.col("damage") * in_window).sum().alias("damage_taken")],
    )
    sent = running(
        shares.select(pl.col("team").cast(pl.Int16), "frame", "metal", "energy", "units_given"),
        "team",
        [
            (pl.col("metal").fill_null(0) * in_window).sum().alias("metal_sent"),
            (pl.col("energy").fill_null(0) * in_window).sum().alias("energy_sent"),
            (pl.col("units_given").fill_null(0) * in_window).sum().alias("unit_shares"),
        ],
    )
    nearby = running(
        near.select("team", "frame", "enemy_near", "enemy_army"),
        "team",
        [
            pl.col("enemy_near").filter(in_window).mean().alias("enemy_near_mean"),
            pl.col("enemy_army").filter(in_window).mean().alias("enemy_army_mean"),
            pl.col("enemy_near").filter(in_window).last().alias("enemy_near_now"),
        ],
    )
    measures = at
    for part in (income, killed, lost, dealt, taken, sent, nearby):
        measures = measures.join(part, on=["team", "minute"], how="left")
    fill = [
        name
        for name in measures.columns
        if name
        not in ("team", "minute", "frame", "enemy_near_mean", "enemy_army_mean", "enemy_near_now")
    ]
    measures = measures.with_columns(pl.col(fill).fill_null(0)).with_columns(
        pl.lit(replay).alias("replay")
    )
    return {"milestones": milestones, "minutes": measures, "teams": team_facts}


# --- many games


def _chunk(arguments: tuple) -> dict[str, pl.DataFrame]:
    stems, types_path, shares, messages, minutes = arguments
    all_types = pl.read_parquet(types_path)
    out: dict[str, list[pl.DataFrame]] = {"milestones": [], "minutes": [], "teams": []}
    for stem, game, replay in stems:
        result = game_measures(
            stem,
            all_types.filter(pl.col("game") == game),
            shares.filter(pl.col("replay") == replay),
            messages.filter(pl.col("replay") == replay),
            minutes,
        )
        for name, frame in result.items():
            if not frame.is_empty():
                out[name].append(frame)
    return {
        name: pl.concat(frames, how="diagonal_relaxed") for name, frames in out.items() if frames
    }


def replay_shares(source: replay_tables.Source, names: Sequence[str]) -> pl.DataFrame:
    """The explicit shares of the replays `names`: replay, frame, the sending ``team``, metal,
    energy and ``units_given`` (1 when the player's selected units went too)."""
    players = (
        source.scan(replay_tables.PLAYERS, names)
        .filter(pl.col("player_id").is_not_null())
        .select(
            "replay",
            pl.col("player_id").cast(pl.Int16).alias("player"),
            pl.col("team_id").cast(pl.Int16).alias("team"),
        )
        .unique(["replay", "player"])
    )
    return (
        source.scan(replay_tables.SHARES, names)
        .filter(pl.col("type") == "share")
        .drop("team")  # the team of a change of share levels, not the sender
        .join(players, on=["replay", "player"])
        .select(
            "replay",
            "frame",
            "team",
            "metal",
            "energy",
            pl.col("selected_units").fill_null(False).cast(pl.Int32).alias("units_given"),
        )
        .collect()
    )


def replay_team_messages(source: replay_tables.Source, names: Sequence[str]) -> pl.DataFrame:
    """The ``team_died`` (param: the team) and ``resign`` (the player's team) messages of the
    replays `names`: replay, frame, action, team."""
    players = (
        source.scan(replay_tables.PLAYERS, names)
        .filter(pl.col("player_id").is_not_null())
        .select(
            "replay",
            pl.col("player_id").cast(pl.Int16).alias("player"),
            pl.col("team_id").cast(pl.Int16).alias("player_team"),
        )
        .unique(["replay", "player"])
    )
    return (
        source.scan(replay_tables.EVENTS, names)
        .filter(
            (pl.col("type") == "team")
            & pl.col("action").is_in(["team_died", "resign"])
            & (pl.col("frame") >= 0)
        )
        .join(players, on=["replay", "player"], how="left")
        .select(
            "replay",
            "frame",
            "action",
            pl.when(pl.col("action") == "team_died")
            .then(pl.col("param").cast(pl.Int16))
            .otherwise(pl.col("player_team"))
            .alias("team"),
        )
        .collect()
    )


def build(
    out_dir: Path,
    *,
    states: Path,
    openings_dir: Path,
    content_dir: Path,
    tables: Path | None = None,
    workers: int = WORKERS,
    minutes: Sequence[int] = MINUTES,
    log=lambda message: print(message, file=sys.stderr),
) -> dict[str, Path]:
    """Compute the milestones and measures of every game of `states` that the opening dataset
    has; write the tables of the module's docstring to `out_dir`."""
    openings_games = pl.read_parquet(
        openings_dir / "games.parquet",
        columns=["match_id", "replay_file_name", "map", "split", "game_duration"],
    ).with_columns(pl.col("replay_file_name").str.replace(r"\.sdfz$", "").alias("replay"))
    found = game_states(states, openings_games["replay"].to_list())
    games = openings_games.join(
        found.select("replay", "game", "last_frame", "complete", "end_reason"), on="replay"
    )
    names = games["replay"].to_list()
    log(f"{len(names)} games in {states}")
    out_dir.mkdir(parents=True, exist_ok=True)
    types_path = out_dir / "unit_types.parquet"
    if not types_path.is_file():
        unit_types(games["game"].unique().to_list(), content_dir).write_parquet(types_path)
    source = replay_tables.open_source(
        tables,
        replays=names,
        tables=(replay_tables.SHARES, replay_tables.EVENTS, replay_tables.PLAYERS),
        log=log,
    )
    shares = replay_shares(source, names)
    messages = replay_team_messages(source, names)
    stems = [
        (state_stem(states, row["replay"]), row["game"], row["replay"])
        for row in games.iter_rows(named=True)
    ]
    chunks = [
        stems[start : start + GAMES_PER_CHUNK] for start in range(0, len(stems), GAMES_PER_CHUNK)
    ]
    parts: dict[str, list[pl.DataFrame]] = {"milestones": [], "minutes": [], "teams": []}
    with ProcessPoolExecutor(workers) as pool:
        arguments = [
            (
                chunk,
                types_path,
                shares.filter(pl.col("replay").is_in([replay for _, _, replay in chunk])),
                messages.filter(pl.col("replay").is_in([replay for _, _, replay in chunk])),
                tuple(minutes),
            )
            for chunk in chunks
        ]
        for done, result in enumerate(pool.map(_chunk, arguments), 1):
            for name, frame in result.items():
                parts[name].append(frame)
            if done % 10 == 0 or done == len(chunks):
                log(f"{min(done * GAMES_PER_CHUNK, len(stems))} of {len(stems)} games")
    paths = {}
    for name, frames in parts.items():
        paths[name] = out_dir / f"{name}.parquet"
        pl.concat(frames, how="diagonal_relaxed").write_parquet(paths[name])
    openings = pl.read_parquet(
        openings_dir / "openings.parquet",
        columns=[
            "match_id",
            "player_slot",
            "ally_team",
            "faction",
            "position",
            "role",
            "position_side",
            "position_index",
            "won",
            "skill",
        ],
    )
    players = (
        games.select(
            "match_id",
            "replay",
            "map",
            "split",
            "game",
            "last_frame",
            "complete",
            "end_reason",
            "game_duration",
        )
        .join(openings, on="match_id")
        .rename({"player_slot": "team"})
        .with_columns(pl.col("team").cast(pl.Int16))
    )
    paths["players"] = out_dir / "players.parquet"
    players.write_parquet(paths["players"])
    return paths


# --- measuring


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--state-dir", type=Path, help="default: <data dir>/state-v8")
    parser.add_argument(
        "--tables", type=Path, help="the replay tables (default: <data dir>/tables)"
    )
    parser.add_argument(
        "--openings",
        type=Path,
        help=f"the opening dataset (default: <data dir>/datasets/{openings.NAME})",
    )
    parser.add_argument(
        "--content-dir", type=Path, help="installed game versions (default: <data dir>/bar)"
    )
    parser.add_argument("--out", type=Path, help="default: <data dir>/player-objectives")
    parser.add_argument(
        "--workers", type=int, default=WORKERS, help=f"processes (default: {WORKERS})"
    )
    parser.add_argument(
        "--last-minute",
        type=int,
        default=MINUTES[-1],
        help=f"measure every minute up to this one (default {MINUTES[-1]}; whole games need more)",
    )
    parser.add_argument("--report", action="store_true", help="print the tables of a run")


def run(args: argparse.Namespace) -> int:
    out_dir = args.out or data_dir() / "player-objectives"
    if args.report:
        from reason8.analysis import player_objectives_report

        print(player_objectives_report.report(out_dir))
        return 0
    paths = build(
        out_dir,
        states=args.state_dir or state_dir(),
        openings_dir=args.openings or openings.dataset_dir(),
        content_dir=args.content_dir or data_dir() / "bar",
        tables=args.tables,
        workers=args.workers,
        minutes=tuple(range(1, args.last_minute + 1)),
    )
    print(json.dumps({name: str(path) for name, path in paths.items()}))
    return 0
