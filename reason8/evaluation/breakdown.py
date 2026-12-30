"""Break each team's game down by minute: what it made, lost, killed and kept, and how.

Usage::

    # the bot's games against BARb (both sides of every game)
    uv run reason8 eval breakdown data/eval/neural-policy-cap1-no-limits-20 \\
        --out data/eval/neural-policy-cap1-no-limits-20/breakdown
    # human players on the same map, from the re-simulated replays
    uv run reason8 eval breakdown --humans "Supreme Isthmus" --games 300 \\
        --out data/eval/humans-supreme-isthmus/breakdown

`reason8 eval report` compares the AIs' economy; this pass says where it went. It reads
the state tables every evaluation game keeps (`reason8.headless.tables`), and the same
tables of the re-simulated human replays (``data/state-v8``), so the bot, BARb and human
players at the same position are measured the same way.

Every unit type gets a kind from its unit file (`unit_kind`): ``extractor``, ``energy``,
``converter`` (metal maker), ``factory``, ``turret`` (construction turret), ``defence``,
``structure`` (the other structures: walls, radar, storage), ``commander``, ``builder``
(mobile, rezbots included), ``fighter`` (armed, worth at least `SCOUT_VALUE`) and
``scout`` (the cheap and the unarmed rest); mobile units also a domain (land, air, sea).
A unit's value is its metal cost plus a sixtieth of its energy cost
(`reason8.analysis.player_objectives`).

Outputs, in ``--out``:

``deaths.parquet``
    every unit lost to the enemy: when, its kind and value, where (``base``: within
    `BASE_RADIUS` of the team's start; else ``own``, ``middle`` or ``enemy`` side, by the
    distance to the nearest start of each side), the attacking type and its kind, and how
    long the unit had stood since it was finished;
``minutes.parquet``
    one row per game, team and minute: per kind, the value and count made (finished) by
    then, lost to the enemy, killed of the enemy and standing; what the team's factories
    made by then; its land army's value by place and the share of it that moved in the
    last 30 seconds; the share of the minute's seconds its metal or energy was empty
    (``stalled``, under `EMPTY_SHARE` of storage) or full (``full``, over `FULL_SHARE`);
    the share of its build power that worked on nothing; and the structures standing
    unfinished, with the value put into them;
``teams.parquet``
    per game and team: the AI or player, faction, position and role, its start, and the
    seconds at which it started its first extractor, energy structure and factory
    (``first_extractor_seconds`` and so on; empty for none).

With ``--summary`` it also prints, per AI and team at the last minute played (or up to
``--minutes``) (`summary`): extractors standing and lost, the value lost to the enemy at home
(its base and its side of the map) and at the front (the middle and the enemy's side), the
fighters' value standing, lost and killed of the enemy's, and the share of the land army's
value that stood on the enemy's side, over every minute's snapshot; and when the team started
its first extractor, energy structure and factory.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from reason8.analysis.player_objectives import ENERGY_PER_METAL, _deaths, _lives
from reason8.evaluation.games import result_paths
from reason8.game.unitdefs import UnitDef, build_task, game_unit_defs
from reason8.headless import tables as state_tables
from reason8.paths import data_dir
from reason8.replays.replay import GAME_SPEED

SCOUT_VALUE = 45  # mobile armed units cheaper than this (fleas, rovers) count as scouts
BASE_RADIUS = 1600  # elmos around a team's start that count as its base
MOVED = 64  # elmos a unit must have moved in `MOVED_SECONDS` to count as moving
MOVED_SECONDS = 30
EMPTY_SHARE = 0.02
#: The kinds of structure whose first one each team started is kept (``teams.parquet``).
OPENING_KINDS = ("extractor", "energy", "factory")
FULL_SHARE = 0.98
KINDS = (
    "extractor",
    "energy",
    "converter",
    "factory",
    "turret",
    "defence",
    "structure",
    "commander",
    "builder",
    "fighter",
    "scout",
)
PLACES = ("base", "own", "middle", "enemy")
BUILD_GROUPS = ("all", "turret", "mobile")  # factories have no work lines
ROLE_OF = {  # Supreme Isthmus, from the map metadata (`reason8 analysis map-meta`)
    "P1": "sea",
    "P2": "tech",
    "P3": "air",
    "P4": "front",
    "P5": "front",
    "P6": "front",
    "P7": "front/tech",
    "P8": "sea",
    "P9": "sea",
    "P10": "tech",
    "P11": "air",
    "P12": "front",
    "P13": "front",
    "P14": "front",
    "P15": "front/tech",
    "P16": "sea",
}


# --- unit kinds


def unit_kind(unit: UnitDef) -> tuple[str, str | None]:
    """The kind of a unit type (see the module docstring) and, for a mobile one, its
    domain."""
    task = build_task(unit)
    if unit.is_static:
        kind = {
            "mex": "extractor",
            "energy": "energy",
            "convert": "converter",
            "factory": "factory",
            "nano": "turret",
            "defence": "defence",
        }.get(task or "", "structure")
        return kind, None
    if bool(unit.fields.get("canfly")):
        domain = "air"
    elif any(
        word in str(unit.fields.get("movementclass") or "").lower()
        for word in ("boat", "ship", "uboat")
    ):
        domain = "sea"
    else:
        domain = "land"
    value = unit.number("metalcost") + unit.number("energycost") / ENERGY_PER_METAL
    if unit.custom.get("iscommander") is not None:
        kind = "commander"
    elif bool(unit.fields.get("builder")) or unit.number("workertime") > 0:
        kind = "builder"
    elif unit.has_weapons and value >= SCOUT_VALUE:
        kind = "fighter"
    else:
        kind = "scout"
    return kind, domain


def kinds_table(unit_defs: Mapping[str, UnitDef]) -> pl.DataFrame:
    """unit_def, kind, domain, value and static of every unit type."""
    rows = []
    for name, unit in unit_defs.items():
        kind, domain = unit_kind(unit)
        rows.append(
            {
                "unit_def": name,
                "kind": kind,
                "domain": domain,
                "value": unit.number("metalcost") + unit.number("energycost") / ENERGY_PER_METAL,
                "metal": unit.number("metalcost"),
                "static": unit.is_static,
                "commander": kind == "commander",
                # what `_deaths` reads
                "bucket": kind,
                "side": None,
                "strike_class": "air" if domain == "air" else "ground",
                "nuke_silo": False,
            }
        )
    return pl.DataFrame(rows)


# --- one game


def _places(frame: pl.DataFrame, starts: pl.DataFrame, team: str = "team") -> pl.DataFrame:
    """`frame` (with `team`, x, z) with ``place``: base, own, middle or enemy side."""
    if frame.is_empty():
        return frame.with_columns(pl.lit(None, pl.String).alias("place"))
    keyed = frame.with_row_index("_row")
    own_start = starts.select(
        pl.col("team").alias(team), pl.col("start_x").alias("_sx"), pl.col("start_z").alias("_sz")
    )
    keyed = keyed.join(own_start, on=team, how="left")
    team_ally = starts.select(pl.col("team").alias(team), pl.col("ally").alias("_ally"))
    keyed = keyed.join(team_ally, on=team, how="left")
    distances = (
        keyed.select("_row", "x", "z", "_ally")
        .join(starts.select("ally", "start_x", "start_z"), how="cross")
        .with_columns(
            (
                (
                    (pl.col("x") - pl.col("start_x")) ** 2 + (pl.col("z") - pl.col("start_z")) ** 2
                ).sqrt()
            ).alias("_d"),
            (pl.col("ally") == pl.col("_ally")).alias("_own"),
        )
        .group_by("_row")
        .agg(
            pl.col("_d").filter(pl.col("_own")).min().alias("_own_d"),
            pl.col("_d").filter(~pl.col("_own")).min().alias("_enemy_d"),
        )
    )
    keyed = keyed.join(distances, on="_row", how="left")
    to_base = ((pl.col("x") - pl.col("_sx")) ** 2 + (pl.col("z") - pl.col("_sz")) ** 2).sqrt()
    share = pl.col("_own_d") / (pl.col("_own_d") + pl.col("_enemy_d"))
    place = (
        pl.when(to_base <= BASE_RADIUS)
        .then(pl.lit("base"))
        .when(share < 0.4)
        .then(pl.lit("own"))
        .when(share <= 0.6)
        .then(pl.lit("middle"))
        .otherwise(pl.lit("enemy"))
    )
    return (
        keyed.with_columns(place.alias("place"))
        .sort("_row")
        .drop("_row", "_sx", "_sz", "_ally", "_own_d", "_enemy_d")
    )


def enemy_deaths(
    lives: pl.DataFrame,
    units: pl.DataFrame,
    hits: pl.DataFrame,
    kinds: pl.DataFrame,
    ally_of: Mapping[int, int],
) -> pl.DataFrame:
    """Every unit of a game destroyed by the enemy (`reason8.analysis.player_objectives.
    _deaths`), with its kind, value, where it died, the killing team and the attacker's
    type and kind, and how long it stood finished. `lives` are the game's life events
    (`_lives`), `units` its snapshots, `hits` its first hits and `kinds` the unit kinds
    (`kinds_table`)."""
    deaths = _deaths(lives, units, hits, kinds, ally_of)
    deaths = deaths.filter(pl.col("cause") == "enemy").rename({"bucket": "kind"})
    lives = lives.rename({"kind": "event"})  # "kind" is the unit's kind from here on
    destroyed = lives.filter(pl.col("event") == "destroyed").select(
        "frame", "unit_id", "x", "z", "attacker", "created_frame"
    )
    finished_at = lives.filter(pl.col("event") == "finished").select(
        "unit_id", "created_frame", pl.col("frame").alias("finished_frame")
    )
    attacker_types = lives.select(
        pl.col("unit_id").alias("attacker"),
        pl.col("frame").alias("_at"),
        pl.col("unit_def").alias("attacker_def"),
    ).sort("_at")
    deaths = (
        deaths.join(destroyed, on=["frame", "unit_id"], how="left")
        .unique(["frame", "unit_id"], keep="first")
        .join(finished_at, on=["unit_id", "created_frame"], how="left")
        .sort("frame")
        .join_asof(
            attacker_types, left_on="frame", right_on="_at", by="attacker", check_sortedness=False
        )
        .join(
            kinds.select(
                pl.col("unit_def").alias("attacker_def"), pl.col("kind").alias("attacker_kind")
            ),
            on="attacker_def",
            how="left",
        )
        .with_columns(
            ((pl.col("frame") - pl.col("finished_frame")) / GAME_SPEED).alias("stood_seconds")
        )
    )
    return deaths


def game_breakdown(
    stem: Path, kinds: pl.DataFrame, minutes: Sequence[int] | None = None
) -> dict[str, pl.DataFrame]:
    """The deaths, minutes and starts of one game's state tables (see the module docstring)."""
    tables = {
        name: pl.read_parquet(state_tables.table_path(stem, name))
        for name in ("game", "events", "units", "resources", "hits", "work")
    }
    game = tables["game"].row(0, named=True)
    ally_of = {row["team"]: row["ally_team"] for row in game["teams"] if not row["gaia"]}
    last_frame = game["last_frame"]
    build_power = {row["name"]: row["build_power"] for row in game["unit_defs"] or []}
    events = tables["events"].with_columns(
        pl.col("team").cast(pl.Int16), pl.col("from_team").cast(pl.Int16)
    )
    lives = _lives(events)
    typed = kinds.select("unit_def", "kind", "domain", "value", "static")
    allies = pl.DataFrame(
        {"team": list(ally_of), "ally": list(ally_of.values())},
        schema={"team": pl.Int16, "ally": pl.Int16},
    )
    starts = (
        lives.filter(pl.col("kind") == "created")
        .join(kinds.filter(pl.col("commander")).select("unit_def"), on="unit_def")
        .sort("frame")
        .group_by("team", maintain_order=True)
        .first()
        .select(
            pl.col("team").cast(pl.Int16),
            pl.col("x").alias("start_x"),
            pl.col("z").alias("start_z"),
        )
        .join(allies, on="team")
    )
    # --- the opening: when each team started its first extractor, energy and factory
    firsts = (
        lives.filter(pl.col("kind") == "created")
        .join(typed.select("unit_def", pl.col("kind").alias("unit_kind")), on="unit_def")
        .filter(pl.col("unit_kind").is_in(OPENING_KINDS))
        .group_by("team", "unit_kind")
        .agg((pl.col("frame").min() / GAME_SPEED).alias("seconds"))
        .with_columns(pl.col("team").cast(pl.Int16))
        .pivot(on="unit_kind", index="team", values="seconds")
    )
    starts = (
        starts.join(firsts, on="team", how="left")
        .with_columns(
            pl.col(kind).alias(f"first_{kind}_seconds")
            if kind in firsts.columns
            else pl.lit(None, pl.Float64).alias(f"first_{kind}_seconds")
            for kind in OPENING_KINDS
        )
        .drop([kind for kind in OPENING_KINDS if kind in firsts.columns])
    )

    # --- the deaths to the enemy, with where and by what
    deaths = enemy_deaths(lives, tables["units"], tables["hits"], kinds, ally_of)
    lives = lives.rename({"kind": "event"})  # "kind" is the unit's kind from here on
    deaths = _places(deaths, starts).select(
        "frame",
        "team",
        "unit_def",
        "kind",
        "static",
        "lost_value",
        "x",
        "z",
        "place",
        "killer",
        "attacker_def",
        "attacker_kind",
        "stood_seconds",
    )

    if minutes is None:
        wanted = list(range(1, last_frame // (60 * GAME_SPEED) + 1))
    else:
        wanted = [minute for minute in minutes if minute * 60 * GAME_SPEED <= last_frame]
    frames = pl.DataFrame({"minute": wanted}, schema={"minute": pl.Int32}).with_columns(
        (pl.col("minute") * 60 * GAME_SPEED).alias("at")
    )
    teams = allies.select("team")
    grid = teams.join(frames, how="cross")

    def by_minute(rows: pl.DataFrame, team: str, columns: dict[str, pl.Expr]) -> pl.DataFrame:
        """Running totals per team up to each minute of `rows` (with frame and `team`)."""
        joined = grid.join(
            rows.rename({team: "team"}) if team != "team" else rows, on="team", how="left"
        )
        return (
            joined.filter(pl.col("frame").is_null() | (pl.col("frame") <= pl.col("at")))
            .group_by("team", "minute")
            .agg(
                **{
                    name: expression.filter(pl.col("frame").is_not_null()).sum()
                    for name, expression in columns.items()
                }
            )
        )

    def per_kind(prefix: str, value: str) -> dict[str, pl.Expr]:
        columns = {}
        for kind in KINDS:
            columns[f"{prefix}_{kind}_value"] = (
                pl.when(pl.col("kind") == kind).then(pl.col(value)).otherwise(0.0)
            )
            columns[f"{prefix}_{kind}_count"] = (pl.col("kind") == kind).cast(pl.Int32)
        return columns

    finished = (
        lives.filter(pl.col("event") == "finished")
        .join(typed, on="unit_def", how="left")
        .with_columns(pl.col("value").fill_null(0.0))
    )
    made = by_minute(
        finished.select("team", "frame", "kind", "value"), "team", per_kind("made", "value")
    )
    # what the factories made: every mobile unit but the commanders and the resurrected
    # (the created event rarely names the builder, and only factories make mobile units)
    resurrected = lives.filter(
        (pl.col("event") == "created") & pl.col("resurrected_from").is_not_null()
    ).select("unit_id", "created_frame", pl.lit(True).alias("_resurrected"))
    from_factories = (
        finished.join(resurrected, on=["unit_id", "created_frame"], how="left")
        .filter(
            ~pl.col("_resurrected").fill_null(False)
            & pl.col("kind").is_in(["builder", "fighter", "scout"])
        )
        .select("team", "frame", "kind", "value", "domain")
    )
    factory_columns = {}
    for kind in ("builder", "fighter", "scout"):
        factory_columns[f"factory_{kind}_count"] = (pl.col("kind") == kind).cast(pl.Int32)
        factory_columns[f"factory_{kind}_value"] = (
            pl.when(pl.col("kind") == kind).then(pl.col("value")).otherwise(0.0)
        )
    for domain in ("land", "air", "sea"):
        factory_columns[f"factory_fighter_{domain}_value"] = (
            pl.when((pl.col("kind") == "fighter") & (pl.col("domain") == domain))
            .then(pl.col("value"))
            .otherwise(0.0)
        )
    factory_made = by_minute(from_factories, "team", factory_columns)
    lost = by_minute(
        deaths.select("team", "frame", "kind", "lost_value"), "team", per_kind("lost", "lost_value")
    )
    lost_places = by_minute(
        deaths.select("team", "frame", "place", "lost_value", "static"),
        "team",
        {
            f"lost_structures_{place}_value": pl.when((pl.col("place") == place) & pl.col("static"))
            .then(pl.col("lost_value"))
            .otherwise(0.0)
            for place in PLACES
        },
    )
    killed = by_minute(
        deaths.filter(pl.col("killer").is_not_null()).select(
            pl.col("killer").cast(pl.Int16).alias("killer"), "frame", "kind", "lost_value"
        ),
        "killer",
        per_kind("killed", "lost_value"),
    )

    # --- standing: finished, not yet lost or given away
    in_and_out = pl.concat(
        [
            finished.select("team", "frame", "kind", "value", pl.lit(1).alias("sign")),
            lives.filter(pl.col("event") == "destroyed", pl.col("finished_before"))
            .join(typed, on="unit_def", how="left")
            .select(
                "team", "frame", "kind", pl.col("value").fill_null(0.0), pl.lit(-1).alias("sign")
            ),
            lives.filter(pl.col("event") == "given", pl.col("finished_before"))
            .join(typed, on="unit_def", how="left")
            .select(
                pl.col("from_team").alias("team"),
                "frame",
                "kind",
                pl.col("value").fill_null(0.0),
                pl.lit(-1).alias("sign"),
            ),
            lives.filter(pl.col("event") == "given", pl.col("finished_before"))
            .join(typed, on="unit_def", how="left")
            .select(
                "team", "frame", "kind", pl.col("value").fill_null(0.0), pl.lit(1).alias("sign")
            ),
        ]
    )
    standing_columns = {}
    for kind in KINDS:
        standing_columns[f"standing_{kind}_value"] = (
            pl.when(pl.col("kind") == kind).then(pl.col("value") * pl.col("sign")).otherwise(0.0)
        )
        standing_columns[f"standing_{kind}_count"] = (
            pl.when(pl.col("kind") == kind).then(pl.col("sign")).otherwise(0)
        )
    standing = by_minute(in_and_out, "team", standing_columns)

    # --- the land army: where it stands and whether it moves
    units = tables["units"].with_columns(
        pl.col("unit_def").cast(pl.String), pl.col("team").cast(pl.Int16)
    )
    army_kinds = typed.filter(pl.col("kind") == "fighter")
    army = units.filter(pl.col("build_pct") >= 100).join(
        army_kinds.select("unit_def", "value", "domain"), on="unit_def"
    )
    snapshot_frames = frames.select(pl.col("at").alias("frame"), "minute")
    army_now = army.join(snapshot_frames, on="frame")
    army_before = army.select(
        "unit_id",
        (pl.col("frame") + MOVED_SECONDS * GAME_SPEED).alias("frame"),
        pl.col("x").alias("_x"),
        pl.col("z").alias("_z"),
    )
    army_now = army_now.join(army_before, on=["unit_id", "frame"], how="left").with_columns(
        (((pl.col("x") - pl.col("_x")) ** 2 + (pl.col("z") - pl.col("_z")) ** 2).sqrt() >= MOVED)
        .fill_null(True)
        .alias("moved")
    )
    army_now = _places(army_now, starts)
    army_columns = {
        "army_value": pl.col("value").sum(),
        "army_moved_value": pl.col("value").filter(pl.col("moved")).sum(),
        **{
            f"army_{place}_value": pl.col("value").filter(pl.col("place") == place).sum()
            for place in PLACES
        },
    }
    army_minutes = army_now.group_by("team", "minute").agg(**army_columns)

    # --- the economy: empty and full storage, idle build power, unfinished structures
    resources = tables["resources"].with_columns(
        pl.col("team").cast(pl.Int16),
        ((pl.col("frame") - 1) // (60 * GAME_SPEED) + 1).alias("minute"),
    )
    economy = (
        resources.filter(pl.col("frame") > 0)
        .group_by("team", "minute")
        .agg(
            (pl.col("metal") < EMPTY_SHARE * pl.col("metal_storage")).mean().alias("metal_stalled"),
            (pl.col("metal") > FULL_SHARE * pl.col("metal_storage")).mean().alias("metal_full"),
            (pl.col("energy") < EMPTY_SHARE * pl.col("energy_storage"))
            .mean()
            .alias("energy_stalled"),
            (pl.col("energy") > FULL_SHARE * pl.col("energy_storage")).mean().alias("energy_full"),
            pl.col("metal_income").mean(),
            pl.col("metal_expense").mean(),
            pl.col("energy_income").mean(),
            pl.col("energy_expense").mean(),
            # metal that came in while the storage was full (rows are a second apart)
            (
                (pl.col("metal_income") - pl.col("metal_expense")).clip(lower_bound=0)
                * (pl.col("metal") > FULL_SHARE * pl.col("metal_storage"))
            )
            .sum()
            .alias("metal_wasted"),
        )
    )
    idle = _idle_build_power(tables["work"], lives, build_power, typed, frames, last_frame)
    unfinished = (
        units.filter(pl.col("build_pct") < 100)
        .join(snapshot_frames, on="frame")
        .join(typed.filter(pl.col("static")).select("unit_def", "value"), on="unit_def")
        .group_by("team", "minute")
        .agg(
            pl.len().alias("unfinished_count"),
            (pl.col("value") * pl.col("build_pct") / 100).sum().alias("unfinished_value"),
        )
    )

    minutes_frame = grid.drop("at")
    for part in (
        made,
        factory_made,
        lost,
        lost_places,
        killed,
        standing,
        army_minutes,
        economy,
        idle,
        unfinished,
    ):
        minutes_frame = minutes_frame.join(part, on=["team", "minute"], how="left")
    keep_null = {
        "metal_stalled",
        "metal_full",
        "energy_stalled",
        "energy_full",
        *(f"idle_{group}" for group in BUILD_GROUPS),
    }
    minutes_frame = minutes_frame.with_columns(
        pl.col(name).fill_null(0)
        for name in minutes_frame.columns
        if name not in keep_null and name not in ("team", "minute")
    )
    return {"deaths": deaths, "minutes": minutes_frame, "starts": starts}


def _idle_build_power(
    work: pl.DataFrame,
    lives: pl.DataFrame,
    build_power: Mapping[str, float],
    typed: pl.DataFrame,
    frames: pl.DataFrame,
    last_frame: int,
) -> pl.DataFrame:
    """Per team and minute, the share of its finished builders' build power that worked on
    nothing in that minute: of all (``idle_all``), of its construction turrets and of its
    mobile builders (commanders included); and the build power each had (``power_...``).
    Factories have no work lines in the state, so they are left out."""
    power = pl.DataFrame(
        {"unit_def": list(build_power), "power": list(build_power.values())},
        schema={"unit_def": pl.String, "power": pl.Float64},
    ).filter(pl.col("power") > 0)
    group = pl.when(pl.col("kind") == "turret").then(pl.lit("turret")).otherwise(pl.lit("mobile"))
    finished = (
        lives.filter(pl.col("event") == "finished")
        .join(power, on="unit_def")
        .join(typed.select("unit_def", "kind"), on="unit_def", how="left")
        .with_columns(group.alias("group"))
        .filter(pl.col("kind") != "factory")
    )
    ended = (
        lives.filter(pl.col("event").is_in(["destroyed", "given"]))
        .select("unit_id", "created_frame", pl.col("frame").alias("end"))
        .group_by("unit_id", "created_frame")
        .agg(pl.col("end").min())
    )
    spans = (
        finished.select(
            "unit_id", "created_frame", "team", "group", "power", pl.col("frame").alias("start")
        )
        .join(ended, on=["unit_id", "created_frame"], how="left")
        .with_columns(pl.col("end").fill_null(last_frame))
    )
    # work rows within each life: working (any task but none) from each row to the next
    rows = work.select(
        "unit_id", "frame", (pl.col("task").cast(pl.String) != "none").alias("working")
    ).sort("unit_id", "frame")
    rows = rows.with_columns(pl.col("frame").shift(-1).over("unit_id").alias("next"))
    working = (
        rows.filter(pl.col("working"))
        .join(spans.select("unit_id", "team", "group", "power", "start", "end"), on="unit_id")
        .filter((pl.col("frame") >= pl.col("start")) & (pl.col("frame") < pl.col("end")))
        .with_columns(
            pl.min_horizontal(pl.col("next").fill_null(last_frame), pl.col("end")).alias("next")
        )
    )
    minute_spans = frames.select(
        "minute", (pl.col("at") - 60 * GAME_SPEED).alias("m0"), pl.col("at").alias("m1")
    )

    def overlap(frame: pl.DataFrame, begin: str, finish: str) -> pl.DataFrame:
        return (
            frame.join(minute_spans, how="cross")
            .with_columns(
                (
                    pl.min_horizontal(pl.col(finish), pl.col("m1"))
                    - pl.max_horizontal(pl.col(begin), pl.col("m0"))
                )
                .clip(lower_bound=0)
                .alias("_frames")
            )
            .filter(pl.col("_frames") > 0)
            .group_by("team", "minute", "group")
            .agg((pl.col("_frames") * pl.col("power")).sum().alias("_power_frames"))
        )

    available = overlap(spans, "start", "end").rename({"_power_frames": "available"})
    used = overlap(working, "frame", "next").rename({"_power_frames": "used"})
    both = available.join(used, on=["team", "minute", "group"], how="left").with_columns(
        pl.col("used").fill_null(0)
    )
    total = (
        both.group_by("team", "minute")
        .agg(pl.col("available", "used").sum())
        .with_columns(pl.lit("all").alias("group"))
    )
    both = pl.concat([both, total.select(both.columns)])
    return both.with_columns(
        (1 - pl.col("used") / pl.col("available")).alias("idle"),
        (pl.col("available") / (60 * GAME_SPEED)).alias("power"),
    ).pivot("group", index=["team", "minute"], values=["idle", "power"])


# --- many games


def eval_games(run_dir: Path) -> list[tuple[Path, dict]]:
    """The games of an evaluation run: each one's state stem and teams (from its result)."""
    found = []
    for result_path in result_paths(run_dir):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("ok") is False:
            continue
        stem = result_path.parent / "state"
        events_path = state_tables.table_path(stem, "events")
        if not events_path.is_file():
            raise FileNotFoundError(f"{result_path.parent}: missing state table {events_path.name}")
        teams = {
            row["team"]: {
                "ai": row["ai"],
                "faction": row["faction"],
                "position": row["position"],
                "ally_team": row["ally_team"],
            }
            for row in result["teams"]
        }
        found.append(
            (
                stem,
                {
                    "run": run_dir.name,
                    "game": result["game"],
                    "seed": result["seed"],
                    "teams": teams,
                },
            )
        )
    return found


def human_games(map_prefix: str, count: int, seed: int = 0) -> list[tuple[Path, dict]]:
    """`count` re-simulated human games on the map, picked at random, with each player's
    position and role from the player objectives (`reason8 analysis player-objectives`)."""
    from reason8.context.table import state_dir, state_stem

    players = pl.read_parquet(data_dir() / "player-objectives" / "players.parquet").filter(
        pl.col("map").str.starts_with(map_prefix) & pl.col("complete")
    )
    replays = (
        players.select("replay")
        .unique()
        .sort("replay")
        .sample(min(count, players["replay"].n_unique()), seed=seed)
    )
    found = []
    missing = 0
    for (replay,) in replays.iter_rows():
        stem = state_stem(state_dir(), replay)
        if not state_tables.table_path(stem, "events").is_file():
            missing += 1
            continue
        rows = players.filter(pl.col("replay") == replay)
        teams = {
            row["team"]: {
                "ai": "human",
                "faction": row["faction"],
                "position": row["position"],
                "ally_team": row["ally_team"],
                "skill": row["skill"],
                "won": row["won"],
            }
            for row in rows.iter_rows(named=True)
        }
        found.append((stem, {"run": "humans", "game": replay, "seed": None, "teams": teams}))
    if missing:
        print(
            f"skipped {missing} human replays missing state tables",
            file=sys.stderr,
        )
    if not found and missing:
        raise FileNotFoundError(
            f"none of the {missing} sampled human replays have state tables in {state_dir()}"
        )
    return found


def build(
    games: Sequence[tuple[Path, dict]],
    kinds: pl.DataFrame,
    out_dir: Path,
    log=print,
    minutes: Sequence[int] | None = None,
) -> dict[str, Path]:
    parts: dict[str, list[pl.DataFrame]] = {"deaths": [], "minutes": [], "teams": []}
    for done, (stem, info) in enumerate(games, 1):
        tables = game_breakdown(stem, kinds, minutes=minutes)
        key = [pl.lit(info["run"]).alias("run"), pl.lit(info["game"]).alias("game")]
        parts["deaths"].append(tables["deaths"].with_columns(*key))
        parts["minutes"].append(tables["minutes"].with_columns(*key))
        team_rows = [
            {
                "team": team,
                **facts,
                "role": ROLE_OF.get(facts["position"]),
            }
            for team, facts in info["teams"].items()
        ]
        team_frame = pl.DataFrame(team_rows).with_columns(
            pl.col("team").cast(pl.Int16), *key, pl.lit(info["seed"]).alias("seed")
        )
        parts["teams"].append(team_frame.join(tables["starts"].drop("ally"), on="team", how="left"))
        if done % 25 == 0 or done == len(games):
            log(f"{done} of {len(games)} games")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, frames in parts.items():
        paths[name] = out_dir / f"{name}.parquet"
        pl.concat(frames, how="diagonal_relaxed").write_parquet(paths[name])
    return paths


def summary(out_dir: Path, minute: int | None = None) -> dict[str, dict[str, float]]:
    """Per AI, the mean per team of what `--summary` prints (module docs), from the tables
    `build` wrote to `out_dir`, at `minute` (when given) or each game's last minute."""
    minutes = pl.read_parquet(out_dir / "minutes.parquet")
    deaths = pl.read_parquet(out_dir / "deaths.parquet")
    teams = pl.read_parquet(out_dir / "teams.parquet")
    firsts = [
        f"first_{kind}_seconds"
        for kind in OPENING_KINDS
        if f"first_{kind}_seconds" in teams.columns
    ]
    teams = teams.select("run", "game", "team", "ai", *firsts)
    key = ["run", "game", "team"]
    scoped = minutes.filter(pl.col("minute") <= minute) if minute is not None else minutes
    last = scoped.group_by(key).agg(pl.col("minute").max().alias("minute"))
    at = minutes.join(last, on=[*key, "minute"])
    home = pl.col("place").is_in(["base", "own"])
    lost = deaths.join(last, on=key).filter(pl.col("frame") <= pl.col("minute") * 60 * GAME_SPEED)
    lost = lost.group_by(key).agg(
        pl.col("lost_value").filter(home).sum().alias("lost_at_home"),
        pl.col("lost_value").filter(~home).sum().alias("lost_at_the_front"),
    )
    army = (
        minutes.join(last.rename({"minute": "_last"}), on=key)
        .filter(pl.col("minute") <= pl.col("_last"))
        .group_by(key)
        .agg(
            pl.when(pl.col("army_value").sum() > 0)
            .then(pl.col("army_enemy_value").sum() / pl.col("army_value").sum())
            .alias("army_on_enemy_side")
        )
    )
    rows = (
        at.select(
            *key,
            "minute",
            pl.col("standing_extractor_count").alias("extractors_standing"),
            pl.col("lost_extractor_count").alias("extractors_lost"),
            pl.col("standing_fighter_value").alias("fighters_standing"),
            pl.col("lost_fighter_value").alias("fighters_lost"),
            pl.col("killed_fighter_value").alias("enemy_fighters_killed"),
        )
        .join(lost, on=key, how="left")
        .join(army, on=key, how="left")
        .join(teams, on=key)
        .with_columns(pl.exclude(firsts).fill_null(0))
    )
    measures = [name for name in rows.columns if name not in (*key, "ai", "minute")]
    found = {}
    for (ai,), part in rows.group_by("ai", maintain_order=True):
        found[ai] = {
            "teams": part.height,
            "minute": float(part["minute"].mean()),
            **{
                name: round(float(part[name].mean()), 3)
                if part[name].null_count() < part.height
                else None
                for name in measures
            },
        }
    return found


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "runs", nargs="*", type=Path, help="evaluation runs (`reason8 eval games --out`)"
    )
    parser.add_argument(
        "--humans", metavar="MAP", help="human games on this map instead (name prefix)"
    )
    parser.add_argument("--games", type=int, default=300, help="how many human games (default 300)")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/bar"), help="the installed game content"
    )
    parser.add_argument(
        "--game",
        default="Beyond All Reason test-32018-ad135b9",
        help="the game version whose unit files give the kinds",
    )
    parser.add_argument("--out", type=Path, required=True, help="where the tables go")
    parser.add_argument(
        "--minutes",
        type=int,
        default=None,
        help="measure every minute up to this one (default: every full minute in each game)",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="also print the army's measures per AI (extractors, losses, fighters)",
    )


def run(args: argparse.Namespace) -> int:
    if args.minutes is not None and args.minutes < 1:
        print("--minutes must be at least 1", file=sys.stderr)
        return 1
    if args.humans:
        games = human_games(args.humans, args.games)
    else:
        games = [game for run_dir in args.runs for game in eval_games(run_dir)]
    if not games:
        print("no games with state tables", file=sys.stderr)
        return 1
    kinds = kinds_table(game_unit_defs(args.data_dir, args.game))
    minutes = tuple(range(1, args.minutes + 1)) if args.minutes is not None else None
    paths = build(
        games, kinds, args.out, log=lambda message: print(message, file=sys.stderr), minutes=minutes
    )
    for path in paths.values():
        print(path)
    if args.summary:
        print(json.dumps(summary(args.out, minute=args.minutes), indent=1))
    return 0
