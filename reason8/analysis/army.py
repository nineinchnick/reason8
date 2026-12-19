"""Army orders, threats, the answers to them, and fights, from the re-simulated games.

Usage::

    uv run reason8 analysis army            # state and replay tables -> data/answering/
    uv run reason8 analysis army --report   # the tables of answering-the-enemy.md

The decision table (`reason8.context.table`) and the policy table (`reason8.context.policy`)
hold the orders of builders and factories. Most of what players command is the army, and to
beat an opponent the bot has to answer what the enemy does. This pass reads every command of
the policy table's games (the replay tables), joins it with the game as the player's side
had it (the policy table's entity timelines) and with what hurt whom (the state tables'
``hits``, ``damage`` and ``destroyed`` lines), and writes four tables per chunk of games
under ``data/answering/parts/``:

``orders``
    One row per **gesture**: the commands of one kind that a player gave in one frame from
    one source (`ORIGINS`), with the shift bit. A click to a selection is one gesture, and so
    is a formation move that a widget turns into one command per unit. It says which of the
    player's units it went to by class (`reason8.analysis.unit_classes`), what it pointed at
    (a unit, resolved at the frame before it as the policy table does, or a place), and how
    the place lies against the player's units, base and start, the enemy in sight or seen in
    the last minute, the player's own units hurt in the last 30 s, and the place of the
    previous order to the same unit.
``episodes``
    One row per **threat** to a player (`EPISODE_KINDS`): its kind, when and where it began,
    and what the player did in the 5, 15, 30 and 60 s after (`RESPONSES`), next to the same
    counts at a **control** moment of the same player without a threat, measured against the
    same place.
``fights``
    One row per **fight**: damage between the two sides within `FIGHT_RADIUS` map units and
    `FIGHT_GAP` seconds of each other, with each side's losses, the army and defences near
    it when it began, and the orders each side gave its units there.
``players``
    One row per player and game: role, skill, the span, and how long the player had units of
    each class (for orders per unit and minute).

Each chunk is written once; a run picks up after the chunks already written. The report
(`reason8.analysis.army_report`) reads the parts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, timedelta
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.analysis import unit_classes as classes
from reason8.context import builders
from reason8.context import policy as policy_table
from reason8.context import table as decision_table
from reason8.context.entities import GameEntities, read_timelines
from reason8.context.views_sql import temporary_database
from reason8.game import unitdefs, versions
from reason8.game.versions import current_unit_name
from reason8.headless import tables as state_tables
from reason8.paths import data_dir
from reason8.replays import tables as replay_tables
from reason8.replays.replay import GAME_SPEED

#: The current tables, those the models the bot plays are trained on: the evaluation and
#: the bot's checks read their unit types and spots, which a model's inputs are numbered by.
POLICY_TABLE = policy_table.NAME
DECISION_TABLE = decision_table.NAME
UNIT_BIRTHS_SQL = Path(__file__).with_name("unit_births.sql")
TARGET_SIGHT_SQL = Path(__file__).with_name("target_sight.sql")
GAME_SOURCES = (
    "analysis/army.py",
    f"analysis/{UNIT_BIRTHS_SQL.name}",
    f"analysis/{TARGET_SIGHT_SQL.name}",
    "context/views_sql.py",
)
OUT = "answering"
SPLITS = ("train", "validation", "test")
GAMES_PER_CHUNK = 25
WORKERS = 6
SPAN_FRAMES = 20 * 60 * GAME_SPEED

# Where a gesture came from: a click (``COMMAND``), a widget's formation move (a widget
# packet with the right-button bit: the player's right-drag, sent one unit at a time), or
# another widget packet (automation).
CLICKED, FORMATION, WIDGET = "clicked", "formation", "widget"
ORIGINS = (CLICKED, FORMATION, WIDGET)
OPTION = replay_tables.OPTION

#: Commands whose one parameter is a unit (or a feature, offset by `MAX_UNITS`).
UNIT_TARGET_COMMANDS = frozenset(
    {
        "ATTACK",
        "GUARD",
        "REPAIR",
        "RECLAIM",
        "RESURRECT",
        "CAPTURE",
        "LOAD_UNITS",
        "LOAD_ONTO",
        "UNLOAD_UNIT",
        "MANUALFIRE",
        "UNIT_SET_TARGET",
        "UNIT_SET_TARGET_NO_GROUND",
        "AREA_ATTACK",
    }
)
#: Commands that set a state or mode of the units; their one parameter is the value.
STATE_COMMANDS = frozenset(
    {
        "FIRE_STATE",
        "MOVE_STATE",
        "REPEAT",
        "IDLEMODE",
        "ONOFF",
        "CLOAK",
        "WANT_CLOAK",
        "PRIORITY",
        "TRAJECTORY",
        "STOCKPILE",
        "AUTOREPAIRLEVEL",
        "USER_FIRESTATE",
        "SMART_TOGGLE",
        "HOUND_WEAPON_TOGGLE",
        "QUOTA_BUILD_TOGGLE",
        "CARRIER_SPAWN_ONOFF",
        "FACTORY_GUARD",
    }
)
MAX_UNITS = builders.MAX_UNITS
#: The classes counted per gesture (``n_<class>``).
GESTURE_CLASSES = (
    classes.COMMANDER,
    classes.BUILDER,
    classes.FACTORY,
    *classes.ARMY,
    classes.DEFENCE,
)

#: A threat begins when nothing of its kind happened to the player for this long.
EPISODE_GAP = 60 * GAME_SPEED
#: A unit destroyed with no destroyer named was lost to the enemy that hurt it this
#: long before, at most.
HIT_BEFORE = 30 * GAME_SPEED
#: An enemy seen this close to one of the player's structures is near its base.
NEAR_BASE = 1200
#: A unit hurt this close to one of its player's structures is hurt at home (the front).
HOME = 1500
#: Enemy army in sight within this of the player's structures, worth at least this much
#: metal, is massing against the player.
MASSING_RADIUS = 2500
MASSING_METAL = 1500
#: An order is about a threat when its place, or its units, are within this of the threat.
NEAR_THREAT = 800
#: A threat's surroundings, for units arriving and builders leaving.
AROUND_THREAT = 1000
#: A drop of a mobile unit's health between snapshots counts as damage from this much.
HEALTH_DROP = 3
WINDOWS_S = (5, 15, 30, 60)
#: Control moments are searched on a grid of this many frames, up to `CONTROL_RANGE` away
#: from the threat, and need no threat of the player within `EPISODE_GAP` of them.
CONTROL_STEP = 5 * GAME_SPEED
CONTROL_RANGE = 180 * GAME_SPEED

EPISODE_KINDS = (
    "sighted",  # enemy army enters sight or radar near the player's structures
    "massing",  # enemy army in sight, worth MASSING_METAL, within MASSING_RADIUS of them
    "economy",  # a builder, factory or other structure (not a defence) of the player hurt
    "front",  # an army unit or defence of the player hurt near its structures
    "away",  # an army unit of the player hurt far from its structures
    "commander",  # the player's commander hurt
)
#: What a player does after a threat (`response_counts`).
RESPONSES = (
    "orders",  # every gesture
    "clicked",  # clicked gestures
    "army",  # gestures to army units
    "army_clicked",
    "army_toward",  # to army units, with a place or target near the threat
    "army_away",  # to army units near the threat, to a place farther from it
    "attack_unit",  # an attack on a unit
    "defence",  # orders to build a defence, anywhere
    "defence_near",  # within NEAR_THREAT of the threat
    "defence_aa",  # an anti-air defence, anywhere
    "factory",  # factory orders
    "factory_army",  # factory orders for army units
    "factory_aa",  # for anti-air units or fighters
    "builder_move",  # builders near the threat moved, without army
    "builder_away",  # ... to a place farther from it
    "repair_near",  # repairs of units near the threat
)
#: Fights: hurt events within this of a fight's middle and this long after its last event
#: belong to it.
FIGHT_RADIUS = 1000
FIGHT_GAP = 10 * GAME_SPEED
#: A fight that has gone on this long is closed and the next event starts another: a front
#: that is fought over for minutes is a run of fights, not one.
FIGHT_LONGEST = 120 * GAME_SPEED
#: How far a fight's middle moves toward each new event.
FIGHT_FOLLOW = 0.2
#: Units within this of a fight's middle when it begins count as its army and defences.
FIGHT_REACH = 1200
#: ... and within this, the army that could join it.
FIGHT_WIDE = 2500
SECOND = GAME_SPEED


def _distance(ax, az, bx, bz):
    return np.hypot(np.asarray(ax, np.float64) - bx, np.asarray(az, np.float64) - bz)


def _nearest(x: float, z: float, xs: np.ndarray, zs: np.ndarray) -> tuple[float, int]:
    if xs.size == 0 or not np.isfinite(x):
        return np.nan, -1
    d = (xs - x) ** 2 + (zs - z) ** 2
    index = int(np.argmin(d))
    return float(np.sqrt(d[index])), index


# --- one game


class Game:
    """The units, places, sight and hurt events of one game, as arrays."""

    def __init__(
        self,
        timelines: dict[str, pl.DataFrame],
        teams: dict[int, int],
        unit_class: dict[str, tuple[str, float, bool]],
        vocabulary: list[str],
        extractors: list[str],
        spots: pl.DataFrame,
        *,
        state: dict[str, pl.DataFrame],
    ) -> None:
        self.entities = GameEntities(timelines, teams, spots, vocabulary, extractors)
        self.teams = teams
        units = timelines["units"].sort("unit_id", "from_frame")
        with temporary_database() as database:
            database.register(
                "units", units.select("unit_id", "from_frame", "until_frame").to_arrow()
            )
            database.register(
                "events", state["events"].select("unit_id", "kind", "frame").to_arrow()
            )
            query = UNIT_BIRTHS_SQL.read_text()
            self.birth = database.execute(query).fetchnumpy()["birth"]
            visibility = state["visibility"].select(
                "unit_id", "ally_team", "sense", "frame", "entered"
            )
            database.register("visibility", visibility.with_row_index("sequence").to_arrow())
            query = TARGET_SIGHT_SQL.read_text()
            self.target_sight = database.execute(query).fetchnumpy()
        self.life_id = units["unit_id"].to_numpy().astype(np.int64)
        self.life_from = units["from_frame"].to_numpy().astype(np.int64)
        self.life_until = units["until_frame"].fill_null(2**31 - 1).to_numpy().astype(np.int64)
        self.life_finished = units["finished_frame"].fill_null(2**31 - 1).to_numpy()
        self.life_team = units["team"].to_numpy().astype(np.int32)
        self.life_ally = np.array([teams.get(int(t), -1) for t in self.life_team], np.int32)
        self.life_x = units["x"].to_numpy().astype(np.float64)
        self.life_z = units["z"].to_numpy().astype(np.float64)
        self.life_def = units["unit_def"].to_list()
        found = [unit_class.get(name, (classes.OTHER, 0.0, True, False)) for name in self.life_def]
        self.life_class = np.array([row[0] for row in found], dtype=object)
        self.life_metal = np.array([row[1] for row in found], np.float64)
        self.life_moves = units["moves"].fill_null(True).to_numpy().astype(bool)
        self.life_extractor = np.array([row[3] for row in found], bool)
        self.life_key = (self.life_id << 32) | self.life_from
        self.is_army = np.isin(self.life_class, classes.ARMY)
        self.is_static_class = ~self.life_moves

        sight = timelines["sight"]
        self.sight_unit = sight["unit_id"].to_numpy().astype(np.int64)
        self.sight_ally = sight["ally_team"].to_numpy().astype(np.int32)
        self.sight_los = (sight["sense"].cast(pl.String) == "los").to_numpy()
        self.sight_from = sight["from_frame"].to_numpy().astype(np.int64)
        self.sight_until = sight["until_frame"].fill_null(2**31 - 1).to_numpy().astype(np.int64)
        self.sight_life = self.life_at(self.sight_unit, self.sight_from)
        self._visible: dict[tuple[int, int], tuple] = {}
        self._recent: dict[tuple[int, int, int], tuple] = {}
        self._army: dict[tuple[int, int], tuple] = {}

    def life_at(self, unit_ids: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """The index of the life of each unit id at each frame, or -1."""
        unit_ids = np.asarray(unit_ids, np.int64)
        frames = np.asarray(frames, np.int64)
        if self.life_key.size == 0:
            return np.full(unit_ids.size, -1, np.int64)
        wanted = (unit_ids << 32) | np.maximum(frames, 0)
        found = np.searchsorted(self.life_key, wanted, side="right") - 1
        ok = found >= 0
        index = np.maximum(found, 0)
        ok &= self.life_id[index] == unit_ids
        ok &= self.life_until[index] > frames
        return np.where(ok, found, -1)

    def places(self, lives: np.ndarray, frame: int | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where each life's unit was at `frame` (its last snapshot, unit line or, from
        state format 8, position each second; a structure where it was created)."""
        lives = np.asarray(lives, np.int64)
        x = self.life_x[lives].copy()
        z = self.life_z[lives].copy()
        frames = np.asarray(frame, np.int64)
        timed = self.life_moves[lives] | (self.life_finished[lives] > frames)
        if timed.any():
            found = self.entities.track(
                self.life_id[lives[timed]],
                frames[timed] if frames.ndim else frames,
                self.life_from[lives[timed]],
            )
            ok = found["found"]
            sub_x, sub_z = x[timed], z[timed]
            sub_x[ok] = found["x"][ok]
            sub_z[ok] = found["z"][ok]
            x[timed], z[timed] = sub_x, sub_z
        return x, z

    def alive(self, frame: int) -> np.ndarray:
        return (self.life_from <= frame) & (self.life_until > frame)

    def finished_army(self, team: int, frame: int) -> tuple:
        """The finished army units of `team` alive at `frame`: life indices, x, z (kept per
        team and frame: every threat open at a moment asks for the same)."""
        key = (team, frame)
        if key not in self._army:
            lives = np.nonzero(
                self.alive(frame)
                & self.is_army
                & (self.life_team == team)
                & (self.life_finished <= frame)
            )[0]
            self._army[key] = (lives, *self.places(lives, frame))
        return self._army[key]

    def target_seen(self, life: int, ally_team: int, frame: int) -> str:
        sight = self.target_sight
        unit = self.life_id[life]
        start, stop = np.searchsorted(sight["unit_id"], [unit, unit + 1])
        stretches = sight["ally_team"][start:stop] == ally_team
        entered = sight["from_frame"][start:stop]
        stretches &= (entered >= self.birth[life]) & (entered <= frame)
        now = stretches & (sight["until_frame"][start:stop] > frame)
        if (now & sight["los"][start:stop]).any():
            return "los"
        if now.any():
            return "radar"
        return "seen_before" if stretches.any() else "never"

    def visible_enemies(self, ally_team: int, frame: int) -> tuple:
        """The enemy units in `ally_team`'s sight or radar at `frame` (cached per second):
        life indices, x, z, and whether in sight (not radar only)."""
        second = frame // SECOND * SECOND
        key = (ally_team, second)
        if key not in self._visible:
            now = (
                (self.sight_ally == ally_team)
                & (self.sight_from <= second)
                & (self.sight_until > second)
                & (self.sight_life >= 0)
            )
            lives = self.sight_life[now]
            los = self.sight_los[now]
            if lives.size:
                order = np.lexsort((~los, lives))
                lives, los = lives[order], los[order]
                first = np.r_[True, lives[1:] != lives[:-1]]
                lives, los = lives[first], los[first]
                keep = self.life_until[lives] > second
                lives, los = lives[keep], los[keep]
            x, z = self.places(lives, second)
            self._visible[key] = (lives, x, z, los)
        return self._visible[key]

    def recent_enemies(self, ally_team: int, frame: int, seconds: int = 60) -> tuple:
        """Enemy units `ally_team` had in sight or radar in the last `seconds`, at the last
        place it saw them (sampled every 5 s; cached per second, as what was visible is)."""
        key = (ally_team, frame // SECOND, seconds)
        if key not in self._recent:
            self._recent[key] = self._recent_enemies(ally_team, frame, seconds)
        return self._recent[key]

    def _recent_enemies(self, ally_team: int, frame: int, seconds: int) -> tuple:
        found = [
            self.visible_enemies(ally_team, frame - step * SECOND)
            for step in range(0, seconds + 1, 5)
            if frame - step * SECOND >= 0
        ]
        if not found:
            return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
        lives = np.concatenate([f[0] for f in found])
        x = np.concatenate([f[1] for f in found])
        z = np.concatenate([f[2] for f in found])
        _, first = np.unique(lives, return_index=True)
        return lives[first], x[first], z[first]


def lost_to_the_enemy(hurt: pl.DataFrame) -> pl.DataFrame:
    """`hurt` without the units that were not lost to the enemy. The game names no destroyer
    (``by_team`` of -1) for a crashed aircraft and for a unit its owner blew up, took apart
    or replaced by its upgrade, which is most structures that go. Such a ``lost`` row goes
    to the enemy team that last hurt the unit within `HIT_BEFORE`, and is dropped when none
    did: an extractor replaced in peace is no loss."""
    hits = (
        hurt.filter((pl.col("how") != "lost") & (pl.col("by_team") >= 0))
        .select("unit_id", "birth", pl.col("frame").alias("_hit"), pl.col("by_team").alias("_by"))
        .sort("_hit")
    )
    found = hurt.sort("frame").join_asof(
        hits,
        left_on="frame",
        right_on="_hit",
        by=["unit_id", "birth"],
        tolerance=HIT_BEFORE,
        check_sortedness=False,
    )
    unnamed = (pl.col("how") == "lost") & (pl.col("by_team") < 0)
    return (
        found.filter(~unnamed | pl.col("_by").is_not_null())
        .with_columns(
            pl.when(unnamed).then(pl.col("_by")).otherwise(pl.col("by_team")).alias("by_team")
        )
        .drop("_hit", "_by")
    )


def hurt_events(
    game: Game,
    hits: pl.DataFrame,
    events: pl.DataFrame,
    damage: pl.DataFrame,
    span: int,
) -> pl.DataFrame:
    """Every time a unit was hurt by an enemy: its first hit by each enemy team (``hit``),
    a drop of a mobile unit's health between snapshots while an enemy team damaged its
    team (``damaged``, at the first second of that damage), and its destruction by an enemy
    (``lost``, `lost_to_the_enemy`). Columns: frame, unit life, team, x, z, attacker team
    and type (when known), lost."""
    ally = game.teams
    rows: list[pl.DataFrame] = []
    if hits.height:
        found = hits.filter(pl.col("frame") <= span).with_columns(
            pl.col("team").cast(pl.Int32), pl.col("by_team").cast(pl.Int32)
        )
        found = found.filter(
            pl.col("team").replace_strict(ally, default=-1)
            != pl.col("by_team").replace_strict(ally, default=-2)
        )
        rows.append(
            found.select(
                pl.col("frame").cast(pl.Int64),
                pl.col("unit_id").cast(pl.Int64),
                pl.col("x").cast(pl.Float64),
                pl.col("z").cast(pl.Float64),
                pl.col("by_team").cast(pl.Int32).alias("by_team"),
                pl.col("by_def").cast(pl.String).alias("by_def"),
                pl.col("by").cast(pl.Int64).alias("by_unit"),
                pl.lit("hit").alias("how"),
            )
        )
    destroyed = events.filter(
        (pl.col("kind") == "destroyed")
        & (pl.col("frame") <= span)
        & pl.col("by_team").is_not_null()
        & ~pl.col("reclaimed").fill_null(False)
    ).with_columns(pl.col("team").cast(pl.Int32), pl.col("by_team").cast(pl.Int32))
    destroyed = destroyed.filter(
        pl.col("team").replace_strict(ally, default=-1)
        != pl.col("by_team").replace_strict(ally, default=-2)
    )
    rows.append(
        destroyed.select(
            pl.col("frame").cast(pl.Int64),
            pl.col("unit_id").cast(pl.Int64),
            pl.col("x").cast(pl.Float64),
            pl.col("z").cast(pl.Float64),
            pl.col("by_team").cast(pl.Int32),
            pl.lit(None, pl.String).alias("by_def"),
            pl.col("attacker").cast(pl.Int64).alias("by_unit"),
            pl.lit("lost").alias("how"),
        )
    )
    # health drops of mobile units between snapshots, put at the first second in which an
    # enemy team damaged the unit's team
    places = game.entities
    keys = places.place_key
    unit_ids = keys >> 32
    health = places.place_health
    frames = places.place_frame.astype(np.int64)
    has = ~np.isnan(health)
    index = np.nonzero(has)[0]
    if index.size > 1:
        previous, current = index[:-1], index[1:]
        same = unit_ids[previous] == unit_ids[current]
        drop = same & ((health[previous] - health[current]) * 100 >= HEALTH_DROP)
        drop &= places.place_build[current] >= 0.999
        if drop.any():
            cur = current[drop]
            prev = previous[drop]
            lives = game.life_at(unit_ids[cur], frames[cur])
            ok = lives >= 0
            ok[ok] = frames[prev[ok]] >= game.birth[lives[ok]]
            cur, prev, lives = cur[ok], prev[ok], lives[ok]
            team = game.life_team[lives]
            dmg = damage.filter(pl.col("frame") <= span).select(
                pl.col("frame").cast(pl.Int64), pl.col("team").cast(pl.Int32), "by_team"
            )
            dmg = dmg.with_columns(pl.col("by_team").cast(pl.Int32)).filter(
                pl.col("team").replace_strict(ally, default=-1)
                != pl.col("by_team").replace_strict(ally, default=-2)
            )
            first_damage = np.full(cur.size, -1, np.int64)
            by_team = np.full(cur.size, -1, np.int32)
            for team_id, group in dmg.sort("frame").group_by("team"):
                wanted = np.nonzero(team == team_id[0])[0]
                if wanted.size == 0:
                    continue
                dframes = group["frame"].to_numpy()
                dby = group["by_team"].to_numpy()
                position = np.searchsorted(dframes, frames[prev[wanted]], side="right")
                inside = position < dframes.size
                inside[inside] = dframes[position[inside]] <= frames[cur[wanted]][inside]
                first_damage[wanted[inside]] = dframes[position[inside]]
                by_team[wanted[inside]] = dby[position[inside]]
            ok = first_damage >= 0
            rows.append(
                pl.DataFrame(
                    {
                        "frame": first_damage[ok],
                        "unit_id": unit_ids[cur[ok]],
                        "x": places.place_x[cur[ok]].astype(np.float64),
                        "z": places.place_z[cur[ok]].astype(np.float64),
                        "by_team": by_team[ok],
                        "by_def": pl.Series([None] * int(ok.sum()), dtype=pl.String),
                        "by_unit": pl.Series([None] * int(ok.sum()), dtype=pl.Int64),
                        "how": ["damaged"] * int(ok.sum()),
                    },
                    schema_overrides={"by_team": pl.Int32},
                )
            )
    hurt = pl.concat(rows, how="vertical_relaxed").sort("frame")
    ids = hurt["unit_id"].to_numpy()
    frames = hurt["frame"].to_numpy()
    lost = hurt["how"].to_numpy() == "lost"
    # A destroyed unit's life ends in its frame. Its last hit can be in that frame too.
    lives = game.life_at(ids, frames - 1)
    first_frame = (lives < 0) & ~lost
    lives[first_frame] = game.life_at(ids[first_frame], frames[first_frame])
    hurt = hurt.with_columns(pl.Series("life", lives)).filter(pl.col("life") >= 0)
    hurt = lost_to_the_enemy(
        hurt.with_columns(pl.Series("birth", game.birth[hurt["life"].to_numpy()]))
    ).drop("birth")
    life = hurt["life"].to_numpy()
    return hurt.with_columns(
        pl.Series("team", game.life_team[life]),
        pl.Series("class", game.life_class[life].astype(str)),
        pl.Series("metal", game.life_metal[life]),
        pl.Series("extractor", game.life_extractor[life]),
        pl.Series("moves", game.life_moves[life]),
    )


def gestures(game: Game, commands: pl.DataFrame, span: int) -> pl.DataFrame:
    """The commands of a game grouped into gestures (module docs), with the units of the
    player each went to, counted by class, and their middle."""
    options = pl.col("options").cast(pl.Int32).fill_null(0)
    found = commands.filter(pl.col("frame").is_between(0, span)).with_columns(
        pl.when(pl.col("via") == "COMMAND")
        .then(pl.lit(CLICKED))
        .when(options & OPTION["right"] != 0)
        .then(pl.lit(FORMATION))
        .otherwise(pl.lit(WIDGET))
        .alias("origin"),
        (options & OPTION["shift"] != 0).alias("shift"),
        (options & OPTION["ctrl"] != 0).alias("ctrl"),
        (options & OPTION["alt"] != 0).alias("alt"),
        pl.col("params").list.len().alias("n_params"),
    )
    found = found.with_columns(pl.int_range(pl.len()).alias("row"))
    key = ["team", "frame", "command", "origin", "shift"]
    found = found.with_columns(pl.struct(key).rank("dense").cast(pl.Int64).alias("gesture"))
    # the player's own units each packet went to, alive at the frame before it
    pairs = found.select("gesture", "frame", "team", pl.col("targets").alias("unit_id")).explode(
        "unit_id"
    )
    pairs = pairs.filter(pl.col("unit_id").is_not_null())
    lives = game.life_at(pairs["unit_id"].to_numpy(), pairs["frame"].to_numpy() - 1)
    pairs = pairs.with_columns(pl.Series("life", lives)).filter(pl.col("life") >= 0)
    life = pairs["life"].to_numpy()
    pairs = pairs.with_columns(
        pl.Series("life_team", game.life_team[life]),
        pl.Series("class", game.life_class[life].astype(str)),
    ).filter(pl.col("life_team") == pl.col("team"))
    pairs = pairs.unique(["gesture", "life"])
    px, pz = game.places(pairs["life"].to_numpy(), np.maximum(pairs["frame"].to_numpy() - 1, 0))
    pairs = pairs.with_columns(pl.Series("ux", px), pl.Series("uz", pz))
    counts = pairs.group_by("gesture").agg(
        pl.len().alias("n_units"),
        *[(pl.col("class") == name).sum().alias(f"n_{name}") for name in GESTURE_CLASSES],
        pl.col("ux").mean().alias("units_x"),
        pl.col("uz").mean().alias("units_z"),
        (
            ((pl.col("ux") - pl.col("ux").mean()) ** 2 + (pl.col("uz") - pl.col("uz").mean()) ** 2)
            .mean()
            .sqrt()
        ).alias("units_spread"),
        pl.col("life").min().alias("lead_life"),
        pl.col("unit_id").min().alias("lead_unit"),
    )
    params = pl.col("params")
    place = pl.col("n_params") >= 3
    grouped = (
        found.sort("seq")
        .group_by("gesture")
        .agg(
            *[pl.col(name).first() for name in [*key, "seq", "ctrl", "alt", "unit", "n_params"]],
            pl.col("params").first().alias("first_params"),
            pl.len().alias("packets"),
            pl.when(place).then(params.list.get(0, null_on_oob=True)).mean().alias("place_x"),
            pl.when(place).then(params.list.get(2, null_on_oob=True)).mean().alias("place_z"),
            pl.when(pl.col("n_params") >= 4)
            .then(params.list.get(3, null_on_oob=True))
            .first()
            .alias("radius"),
        )
        .join(counts, on="gesture", how="left")
    )
    return (
        grouped.with_columns(pl.col(f"n_{name}").fill_null(0) for name in GESTURE_CLASSES)
        .with_columns(
            pl.col("n_units").fill_null(0),
            pl.sum_horizontal(*[pl.col(f"n_{name}") for name in classes.ARMY]).alias("n_army"),
        )
        .sort("seq")
    )


def resolve_gestures(
    game: Game,
    found: pl.DataFrame,
    hurt: pl.DataFrame,
    starts: dict[int, tuple[float, float]],
    enemy_side: dict[int, tuple[float, float]],
    class_of: dict[str, str],
) -> pl.DataFrame:
    """Each gesture's target and where its place lies against what the player knew."""
    n = found.height
    out = {
        name: np.full(n, np.nan)
        for name in (
            "target_x",
            "target_z",
            "d_units",
            "d_enemy",
            "d_enemy_recent",
            "d_threat",
            "threat_age",
            "d_threat_structure",
            "d_prev",
            "d_own",
            "d_ally",
            "d_start",
            "axis",
            "units_enemy",
            "closing",
        )
    }
    target_kind = np.full(n, None, object)
    target_status = np.full(n, None, object)
    target_seen = np.full(n, None, object)
    target_class = np.full(n, None, object)
    target_def = np.full(n, None, object)
    target_rank = np.full(n, -1, np.int32)
    enemies_visible = np.zeros(n, np.int32)
    build_class = np.full(n, None, object)

    hurt_frame = hurt["frame"].to_numpy()
    hurt_team = hurt["team"].to_numpy()
    hurt_x, hurt_z = hurt["x"].to_numpy(), hurt["z"].to_numpy()
    hurt_moves = hurt["moves"].to_numpy()
    last_place: dict[int, tuple[float, float]] = {}

    teams = found["team"].to_numpy()
    frames = found["frame"].to_numpy()
    command = found["command"].to_list()
    n_params = found["n_params"].to_numpy()
    first_params = found["first_params"].to_list()
    place_x = found["place_x"].to_numpy()
    place_z = found["place_z"].to_numpy()
    units_x = found["units_x"].to_numpy()
    units_z = found["units_z"].to_numpy()
    lead = found["lead_life"].fill_null(-1).to_numpy()
    build_unit = found["unit"].to_list()
    n_units = found["n_units"].to_numpy()
    for row in range(n):
        team = int(teams[row])
        ally_team = game.teams.get(team, -1)
        frame = int(frames[row])
        state = max(frame - 1, 0)
        name = command[row]
        if build_unit[row]:
            build_class[row] = class_of.get(current_unit_name(build_unit[row]), classes.OTHER)
        tx, tz = np.nan, np.nan
        if name in STATE_COMMANDS:
            target_kind[row] = "state"
        elif n_params[row] == 1 and name in UNIT_TARGET_COMMANDS:
            target = int(first_params[row][0])
            if target >= MAX_UNITS:
                target_kind[row] = "feature"
            else:
                target_kind[row] = "unit"
                life = int(game.life_at(np.array([target]), np.array([state]))[0])
                if life < 0:
                    target_status[row] = "dead" if (game.life_id == target).any() else "unknown"
                else:
                    target_def[row] = game.life_def[life]
                    target_class[row] = game.life_class[life]
                    tx, tz = (v[0] for v in game.places(np.array([life]), state))
                    other_ally = game.life_ally[life]
                    if game.life_team[life] == team:
                        target_status[row] = "own"
                    elif other_ally == ally_team:
                        target_status[row] = "ally"
                    elif other_ally < 0:
                        target_status[row] = "gaia"
                    else:
                        target_status[row] = "enemy"
                        target_seen[row] = game.target_seen(life, ally_team, state)
        elif n_params[row] >= 3:
            target_kind[row] = "area" if n_params[row] == 4 and name != "BUILD" else "place"
            tx, tz = place_x[row], place_z[row]
        else:
            target_kind[row] = "none"
        out["target_x"][row], out["target_z"][row] = tx, tz
        if ally_team < 0:
            continue
        # context: only for gestures that went to units and have a place or a target
        lives, ex, ez, _ = game.visible_enemies(ally_team, state)
        enemies_visible[row] = lives.size
        ux, uz = units_x[row], units_z[row]
        if n_units[row] and np.isfinite(ux) and lives.size:
            out["units_enemy"][row], nearest_to_units = _nearest(ux, uz, ex, ez)
            if target_status[row] == "enemy" and target_seen[row] in ("los", "radar"):
                target = int(first_params[row][0])
                life = int(game.life_at(np.array([target]), np.array([state]))[0])
                distances = _distance(ex, ez, ux, uz)
                at = np.nonzero(lives == life)[0]
                if at.size:
                    target_rank[row] = int((distances < distances[at[0]]).sum())
        else:
            nearest_to_units = -1
        if not np.isfinite(tx):
            if n_units[row] and lead[row] >= 0 and name in ("STOP", "WAIT"):
                last_place.pop(int(lead[row]), None)
            continue
        if n_units[row] and np.isfinite(ux):
            out["d_units"][row] = float(np.hypot(tx - ux, tz - uz))
        if lives.size:
            out["d_enemy"][row], _ = _nearest(tx, tz, ex, ez)
            if nearest_to_units >= 0 and np.isfinite(ux):
                to_enemy = np.hypot(ex[nearest_to_units] - tx, ez[nearest_to_units] - tz)
                out["closing"][row] = to_enemy - out["units_enemy"][row]
        _, rx, rz = game.recent_enemies(ally_team, state)
        if rx.size:
            out["d_enemy_recent"][row], _ = _nearest(tx, tz, rx, rz)
        recent = (hurt_team == team) & (hurt_frame <= state) & (hurt_frame > state - 30 * SECOND)
        if recent.any():
            distances = _distance(hurt_x[recent], hurt_z[recent], tx, tz)
            nearest = int(np.argmin(distances))
            out["d_threat"][row] = distances[nearest]
            out["threat_age"][row] = (state - hurt_frame[recent][nearest]) / SECOND
            structures_hurt = recent & ~hurt_moves
            if structures_hurt.any():
                out["d_threat_structure"][row] = float(
                    _distance(hurt_x[structures_hurt], hurt_z[structures_hurt], tx, tz).min()
                )
        alive = game.alive(state)
        structures = alive & ~game.life_moves & (game.life_finished <= state)
        own = structures & (game.life_team == team)
        allied = structures & (game.life_ally == ally_team) & (game.life_team != team)
        if own.any():
            out["d_own"][row], _ = _nearest(tx, tz, game.life_x[own], game.life_z[own])
        if allied.any():
            out["d_ally"][row], _ = _nearest(tx, tz, game.life_x[allied], game.life_z[allied])
        if team in starts:
            sx, sz = starts[team]
            out["d_start"][row] = float(np.hypot(tx - sx, tz - sz))
            if ally_team in enemy_side:
                fx, fz = enemy_side[ally_team]
                axis = np.array([fx - sx, fz - sz])
                length = float(np.hypot(*axis))
                if length > 0:
                    out["axis"][row] = float(np.dot([tx - sx, tz - sz], axis) / length**2)
        if n_units[row] and lead[row] >= 0:
            previous = last_place.get(int(lead[row]))
            if previous is not None:
                out["d_prev"][row] = float(np.hypot(tx - previous[0], tz - previous[1]))
            if name not in STATE_COMMANDS:
                last_place[int(lead[row])] = (tx, tz)
    return (
        found.drop("first_params", "lead_life")
        .with_columns(
            pl.Series("target_kind", target_kind.tolist(), pl.String),
            pl.Series("target_status", target_status.tolist(), pl.String),
            pl.Series("target_seen", target_seen.tolist(), pl.String),
            pl.Series("target_class", target_class.tolist(), pl.String),
            pl.Series("target_def", target_def.tolist(), pl.String),
            pl.Series("target_rank", target_rank).replace(-1, None),
            pl.Series("enemies_visible", enemies_visible),
            pl.Series("build_class", build_class.tolist(), pl.String),
            *[pl.Series(name, values) for name, values in out.items()],
        )
        .with_columns(pl.col(pl.Float64).fill_nan(None))
    )


def nearest_structure(
    game: Game, team: int, frames: np.ndarray, x: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """For each place at each frame, how far the nearest finished structure of `team` that
    stood then was (infinite when it had none)."""
    frames = np.asarray(frames, np.int64)
    x, z = np.asarray(x, np.float64), np.asarray(z, np.float64)
    found = np.full(frames.size, np.inf)
    mine = np.nonzero((game.life_team == team) & ~game.life_moves)[0]
    if mine.size == 0 or frames.size == 0:
        return found
    born, gone = game.life_from[mine], game.life_until[mine]
    finished = game.life_finished[mine]
    sx, sz = game.life_x[mine], game.life_z[mine]
    for lo in range(0, frames.size, 1024):
        part = slice(lo, lo + 1024)
        when = frames[part, None]
        standing = (born <= when) & (gone > when) & (finished <= when)
        squared = (x[part, None] - sx) ** 2 + (z[part, None] - sz) ** 2
        squared[~standing] = np.inf
        found[part] = np.sqrt(squared.min(axis=1))
    return found


def threat_events(
    game: Game,
    hurt: pl.DataFrame,
    visibility: pl.DataFrame,
    players: list[int],
    span: int,
    sighted_senses: tuple[str, ...] = ("los", "radar"),
) -> pl.DataFrame:
    """Every event that makes or continues a threat to one of `players` (`EPISODE_KINDS`),
    with ``run``: the events of a player and kind with no gap longer than `EPISODE_GAP`
    share a run, numbered from 1 in time. A sighting is enemy army entering one of
    `sighted_senses`: on radar only the team does not know a unit is army, so a model's
    inputs count sightings in sight (``("los",)``)."""
    frames = hurt["frame"].to_numpy()
    team = hurt["team"].to_numpy()
    klass = hurt["class"].to_numpy().astype(str)
    x, z = hurt["x"].to_numpy(), hurt["z"].to_numpy()
    kind = np.full(hurt.height, None, object)
    kind[klass == classes.COMMANDER] = "commander"
    kind[np.isin(klass, classes.ECONOMY)] = "economy"
    fighting = np.isin(klass, [*classes.ARMY, classes.DEFENCE])
    for player in players:
        wanted = np.nonzero(fighting & (team == player))[0]
        near = nearest_structure(game, player, frames[wanted], x[wanted], z[wanted])
        kind[wanted] = np.where(near <= HOME, "front", "away")
    kind[~np.isin(team, players)] = None
    keep = kind != None  # noqa: E711 - an array of objects
    lost = (hurt["how"] == "lost").to_numpy()
    parts = [
        pl.DataFrame(
            {
                "team": team[keep].astype(np.int32),
                "kind": kind[keep].astype(str),
                "frame": frames[keep].astype(np.int64),
                "x": x[keep].astype(np.float64),
                "z": z[keep].astype(np.float64),
                "unit_class": klass[keep],
                "by_def": hurt["by_def"].filter(pl.Series(keep)),
                "lost": lost[keep],
                "metal": hurt["metal"].to_numpy()[keep].astype(np.float64),
            }
        )
    ]
    rows: list[dict] = []
    # enemy army entering sight or radar near a player's structures
    entered = visibility.filter(
        pl.col("entered")
        & (pl.col("frame") <= span)
        & pl.col("sense").cast(pl.String).is_in(list(sighted_senses))
    ).select(
        pl.col("frame").cast(pl.Int64), pl.col("unit_id").cast(pl.Int64), "ally_team", "x", "z"
    )
    if entered.height:
        lives = game.life_at(entered["unit_id"].to_numpy(), entered["frame"].to_numpy())
        ok = lives >= 0
        army = np.zeros(lives.size, bool)
        army[ok] = np.isin(game.life_class[lives[ok]], [*classes.ARMY, classes.COMMANDER])
        army[ok] &= game.life_class[lives[ok]] != classes.SCOUT
        entered = entered.filter(pl.Series(army)).with_columns(pl.Series("life", lives[army]))
        for player in players:
            ally_team = game.teams[player]
            mine = entered.filter(pl.col("ally_team") == ally_team)
            near = nearest_structure(
                game,
                player,
                mine["frame"].to_numpy(),
                mine["x"].to_numpy().astype(np.float64),
                mine["z"].to_numpy().astype(np.float64),
            )
            close = mine.filter(pl.Series(near <= NEAR_BASE))
            parts.append(
                pl.DataFrame(
                    {
                        "team": np.full(close.height, player, np.int32),
                        "kind": ["sighted"] * close.height,
                        "frame": close["frame"].to_numpy().astype(np.int64),
                        "x": close["x"].to_numpy().astype(np.float64),
                        "z": close["z"].to_numpy().astype(np.float64),
                        "unit_class": pl.Series([None] * close.height, dtype=pl.String),
                        "by_def": [game.life_def[life] for life in close["life"].to_list()],
                        "lost": np.zeros(close.height, bool),
                        "metal": game.life_metal[close["life"].to_numpy()].astype(np.float64),
                    }
                )
            )
    # enemy army massing in sight, every 5 s
    for player in players:
        ally_team = game.teams[player]
        for frame in range(0, span + 1, 5 * SECOND):
            lives, ex, ez, los = game.visible_enemies(ally_team, frame)
            if lives.size == 0:
                continue
            armed = los & game.is_army[lives] & (game.life_class[lives] != classes.SCOUT)
            if not armed.any():
                continue
            own = (
                game.alive(frame)
                & ~game.life_moves
                & (game.life_team == player)
                & (game.life_finished <= frame)
            )
            if not own.any():
                continue
            sx, sz = game.life_x[own], game.life_z[own]
            ax, az, am = ex[armed], ez[armed], game.life_metal[lives[armed]]
            d = np.sqrt(
                ((ax[:, None] - sx[None, :]) ** 2 + (az[:, None] - sz[None, :]) ** 2).min(1)
            )
            close = d <= MASSING_RADIUS
            value = float(am[close].sum())
            if value < MASSING_METAL:
                continue
            weights = am[close]
            rows.append(
                {
                    "team": player,
                    "kind": "massing",
                    "frame": frame,
                    "x": float(np.average(ax[close], weights=weights)),
                    "z": float(np.average(az[close], weights=weights)),
                    "unit_class": None,
                    "by_def": None,
                    "lost": False,
                    "metal": value,
                }
            )
    schema = {
        "team": pl.Int32,
        "kind": pl.String,
        "frame": pl.Int64,
        "x": pl.Float64,
        "z": pl.Float64,
        "unit_class": pl.String,
        "by_def": pl.String,
        "lost": pl.Boolean,
        "metal": pl.Float64,
    }
    parts.append(pl.DataFrame(rows, schema=schema))
    events = pl.concat([part.cast(schema) for part in parts]).sort(  # type: ignore[arg-type]
        "team", "kind", "frame", maintain_order=True
    )
    # runs: a new episode when the player had no event of the kind for EPISODE_GAP
    return events.with_columns(
        (pl.col("frame").diff().over("team", "kind").fill_null(EPISODE_GAP + 1) > EPISODE_GAP)
        .cum_sum()
        .over("team", "kind")
        .alias("run")
    )


def episode_events(
    game: Game,
    hurt: pl.DataFrame,
    visibility: pl.DataFrame,
    players: list[int],
    span: int,
) -> pl.DataFrame:
    """The threats to each player (`EPISODE_KINDS`), one row per first event of a run of
    events of a kind with no gap longer than `EPISODE_GAP` (`threat_events`)."""
    events = threat_events(game, hurt, visibility, players, span)
    return (
        events.group_by("team", "kind", "run", maintain_order=True)
        .agg(
            pl.col("frame").first().alias("frame"),
            pl.col("x").first(),
            pl.col("z").first(),
            pl.col("unit_class").first(),
            pl.col("by_def").drop_nulls().first(),
            pl.len().alias("events"),
            pl.col("frame").last().alias("last_frame"),
            pl.col("lost").sum().alias("lost"),
            pl.col("metal").filter(pl.col("lost")).sum().alias("metal_lost"),
            pl.col("metal").max().alias("metal_max"),
        )
        .drop("run")
        .sort("team", "frame", maintain_order=True)
    )


def response_counts(
    orders: dict[str, np.ndarray],
    team: int,
    start: int,
    x: float,
    z: float,
    aa_classes: np.ndarray,
) -> dict[str, list[int]]:
    """What `team` did in each window after `start` with respect to a place: counts per
    `RESPONSES`, one per window of `WINDOWS_S`, and the seconds to the first clicked
    answer (an order of the army toward the place or away from it, a defence near it, a
    repair near it, a builder moved away; null when none within the last window)."""
    lo = np.searchsorted(orders["key"], (team << 32) | (start + 1), side="left")
    hi = np.searchsorted(orders["key"], (team << 32) | (start + WINDOWS_S[-1] * SECOND), "right")
    sel = slice(lo, hi)
    frame = orders["frame"][sel]
    army = orders["n_army"][sel] > 0
    clicked = orders["clicked"][sel]
    tx, tz = orders["target_x"][sel], orders["target_z"][sel]
    ux, uz = orders["units_x"][sel], orders["units_z"][sel]
    with np.errstate(invalid="ignore"):
        d_target = np.hypot(tx - x, tz - z)
        d_units = np.hypot(ux - x, uz - z)
        near_target = d_target <= NEAR_THREAT
        units_near = d_units <= AROUND_THREAT
        away = units_near & (d_target > d_units + 300)
    command = orders["command"][sel]
    move_like = np.isin(command, ["MOVE", "FIGHT", "PATROL", "ATTACK", "AREA_ATTACK"])
    build = orders["build_class"][sel]
    builders_only = (orders["n_builder"][sel] + orders["n_commander"][sel] > 0) & ~army
    factory = orders["n_factory"][sel] > 0
    flags = {
        "orders": np.ones(frame.size, bool),
        "clicked": clicked,
        "army": army,
        "army_clicked": army & clicked,
        "army_toward": army & move_like & near_target,
        "army_away": army & move_like & away,
        "attack_unit": (command == "ATTACK") & (orders["target_kind"][sel] == "unit"),
        "defence": (command == "BUILD") & (build == classes.DEFENCE),
        "defence_near": (command == "BUILD") & (build == classes.DEFENCE) & near_target,
        "defence_aa": (command == "BUILD") & aa_classes[sel],
        "factory": factory & (command == "BUILD"),
        "factory_army": factory & (command == "BUILD") & np.isin(build, classes.ARMY),
        "factory_aa": factory & (command == "BUILD") & orders["build_aa"][sel],
        "builder_move": builders_only & (command == "MOVE") & units_near,
        "builder_away": builders_only & (command == "MOVE") & away,
        "repair_near": (command == "REPAIR") & near_target,
    }
    result = {}
    for name, flag in flags.items():
        result[name] = [int((flag & (frame < start + w * SECOND)).sum()) for w in WINDOWS_S]
    answer = clicked & (
        flags["army_toward"]
        | flags["army_away"]
        | flags["defence_near"]
        | flags["repair_near"]
        | flags["builder_away"]
        | (flags["attack_unit"] & near_target)
    )
    first = frame[answer]
    result["answer_s"] = float((first.min() - start) / SECOND) if first.size else None
    return result


def control_moment(threats: np.ndarray, start: int, until: int) -> int | None:
    """The nearest frame to `start`, on a grid of `CONTROL_STEP` up to `CONTROL_RANGE` away
    (earlier first at the same distance), with a whole window of `WINDOWS_S` before `until`
    and no frame of `threats` (the player's threats) within `EPISODE_GAP`; None when none."""
    for step in range(1, CONTROL_RANGE // CONTROL_STEP + 1):
        for sign in (-1, 1):
            candidate = start + sign * step * CONTROL_STEP
            if candidate < 0 or candidate + WINDOWS_S[-1] * SECOND > until:
                continue
            if threats.size and np.abs(threats - candidate).min() <= EPISODE_GAP:
                continue
            return candidate
    return None


def episode_responses(
    game: Game,
    episodes: pl.DataFrame,
    found: pl.DataFrame,
    until: dict[int, int],
    aa_defs: set[str],
) -> pl.DataFrame:
    """`episodes` with the responses after each and after its control moment."""
    orders = {
        "frame": found["frame"].to_numpy().astype(np.int64),
        "team": found["team"].to_numpy().astype(np.int64),
        "n_army": found["n_army"].to_numpy(),
        "n_builder": found["n_builder"].to_numpy(),
        "n_commander": found["n_commander"].to_numpy(),
        "n_factory": found["n_factory"].to_numpy(),
        "clicked": (found["origin"] == CLICKED).to_numpy(),
        "target_x": found["target_x"].fill_null(np.nan).to_numpy(),
        "target_z": found["target_z"].fill_null(np.nan).to_numpy(),
        "units_x": found["units_x"].fill_null(np.nan).to_numpy(),
        "units_z": found["units_z"].fill_null(np.nan).to_numpy(),
        "command": found["command"].to_numpy().astype(str),
        "target_kind": found["target_kind"].fill_null("").to_numpy().astype(str),
        "build_class": found["build_class"].fill_null("").to_numpy().astype(str),
    }
    unit = found["unit"].fill_null("").map_elements(current_unit_name, return_dtype=pl.String)
    build_aa = unit.is_in(list(aa_defs)).to_numpy()
    orders["build_aa"] = build_aa
    aa_defence = build_aa & (orders["build_class"] == classes.DEFENCE)
    key = (orders["team"] << 32) | orders["frame"]
    order = np.argsort(key, kind="stable")
    orders = {name: values[order] for name, values in orders.items()}
    orders["key"] = key[order]
    aa_defence = aa_defence[order]

    busy: dict[int, np.ndarray] = {
        team: np.sort(group["frame"].to_numpy()) for (team,), group in episodes.group_by("team")
    }
    rows = []
    for record in episodes.iter_rows(named=True):
        team, start, x, z = record["team"], record["frame"], record["x"], record["z"]
        if start + WINDOWS_S[-1] * SECOND > until.get(team, 0):
            continue
        result = dict(record)
        for name, values in response_counts(orders, team, start, x, z, aa_defence).items():
            if isinstance(values, list):
                for window, value in zip(WINDOWS_S, values, strict=True):
                    result[f"{name}_{window}"] = value
            else:
                result[name] = values
        # a control moment of the same player with no threat around it
        control = control_moment(busy.get(team, np.zeros(0, np.int64)), start, until.get(team, 0))
        result["control_frame"] = control
        if control is not None:
            found_control = response_counts(orders, team, control, x, z, aa_defence)
            for name, values in found_control.items():
                if isinstance(values, list):
                    for window, value in zip(WINDOWS_S, values, strict=True):
                        result[f"c_{name}_{window}"] = value
                else:
                    result[f"c_{name}"] = values
        # own and allied army around the place, at the start and 60 s later
        ally_team = game.teams[team]
        for label, frame in (("at", start), ("after", start + WINDOWS_S[-1] * SECOND)):
            alive = game.alive(frame) & game.is_army & (game.life_ally == ally_team)
            index = np.nonzero(alive)[0]
            px, pz = game.places(index, frame)
            near = np.hypot(px - x, pz - z) <= AROUND_THREAT
            own = game.life_team[index] == team
            result[f"own_army_{label}"] = int((near & own).sum())
            result[f"ally_army_{label}"] = int((near & ~own).sum())
            result[f"ally_army_metal_{label}"] = float(game.life_metal[index][near & ~own].sum())
        rows.append(result)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def fight_rows(
    game: Game,
    hurt: pl.DataFrame,
    found: pl.DataFrame,
    starts_by_ally: dict[int, tuple[float, float]],
    skill: dict[int, float],
) -> pl.DataFrame:
    """The fights of a game (module docs), one row each, sides ``a`` (ally team 0) and
    ``b`` (ally team 1)."""
    events = hurt.sort("frame")
    frames = events["frame"].to_numpy()
    xs, zs = events["x"].to_numpy(), events["z"].to_numpy()
    fights: list[dict] = []
    active: list[int] = []
    member = np.full(events.height, -1, np.int64)
    for index in range(events.height):
        frame, x, z = frames[index], xs[index], zs[index]
        active = [
            f
            for f in active
            if frame - fights[f]["last"] <= FIGHT_GAP
            and frame - fights[f]["start"] <= FIGHT_LONGEST
        ]
        best, best_distance = -1, FIGHT_RADIUS
        for f in active:
            fight = fights[f]
            distance = np.hypot(fight["x"] - x, fight["z"] - z)
            if distance <= best_distance:
                best, best_distance = f, distance
        if best < 0:
            fights.append({"start": frame, "last": frame, "x": x, "z": z})
            best = len(fights) - 1
            active.append(best)
        fight = fights[best]
        # the middle follows the fight: the latest events weigh most
        fight["x"] += FIGHT_FOLLOW * (x - fight["x"])
        fight["z"] += FIGHT_FOLLOW * (z - fight["z"])
        fight["last"] = frame
        member[index] = best
    team_ally = game.teams
    ally = np.array([team_ally.get(int(t), -1) for t in events["team"].to_numpy()])
    by_unit = events["by_unit"].fill_null(-1).to_numpy()
    by_life = np.full(events.height, -1, np.int64)
    known = by_unit >= 0
    by_life[known] = game.life_at(by_unit[known], frames[known] - 1)
    by_metal = np.where(by_life >= 0, game.life_metal[np.maximum(by_life, 0)], 0.0)
    by_ally = np.where(by_life >= 0, game.life_ally[np.maximum(by_life, 0)], -1)
    events = events.with_columns(
        pl.Series("fight", member),
        pl.Series("ally", ally),
        pl.Series("by_life", by_life),
        pl.Series("by_metal", by_metal),
        pl.Series("by_ally", by_ally),
    )
    by_fight = events.group_by("fight").agg(
        pl.col("frame").min().alias("start"),
        pl.col("frame").max().alias("end"),
        pl.col("x").mean(),
        pl.col("z").mean(),
        pl.len().alias("events"),
        *[
            agg
            for side, ally_team in (("a", 0), ("b", 1))
            for agg in (
                pl.col("life").filter(pl.col("ally") == ally_team).n_unique().alias(f"{side}_hurt"),
                pl.col("life")
                .filter((pl.col("ally") == ally_team) & (pl.col("how") == "lost"))
                .n_unique()
                .alias(f"{side}_lost"),
                pl.col("metal")
                .filter((pl.col("ally") == ally_team) & (pl.col("how") == "lost"))
                .sum()
                .alias(f"{side}_metal_lost"),
                pl.col("team")
                .filter(pl.col("ally") == ally_team)
                .n_unique()
                .alias(f"{side}_players_hurt"),
                # the value that took part: units hurt, and the attackers that hurt the other
                # side's
                (
                    pl.struct("life", "metal")
                    .filter(pl.col("ally") == ally_team)
                    .unique()
                    .struct.field("metal")
                    .sum()
                ).alias(f"{side}_hurt_metal"),
                (
                    pl.struct("by_life", "by_metal")
                    .filter((pl.col("by_ally") == ally_team) & (pl.col("by_life") >= 0))
                    .unique()
                    .struct.field("by_metal")
                    .sum()
                ).alias(f"{side}_attacker_metal"),
                pl.col("by_life")
                .filter((pl.col("by_ally") == ally_team) & (pl.col("by_life") >= 0))
                .n_unique()
                .alias(f"{side}_attackers"),
            )
        ],
    )
    by_fight = by_fight.filter(pl.col("events") >= 2).sort("start")
    rows = []
    order_frames = found["frame"].to_numpy()
    order_team = found["team"].to_numpy()
    order_ally = np.array([team_ally.get(int(t), -1) for t in order_team])
    command = found["command"].to_numpy().astype(str)
    target_kind = found["target_kind"].fill_null("").to_numpy().astype(str)
    army = found["n_army"].to_numpy()
    clicked = (found["origin"] == CLICKED).to_numpy()
    tx = found["target_x"].fill_null(np.nan).to_numpy()
    tz = found["target_z"].fill_null(np.nan).to_numpy()
    ux = found["units_x"].fill_null(np.nan).to_numpy()
    uz = found["units_z"].fill_null(np.nan).to_numpy()
    for record in by_fight.iter_rows(named=True):
        start, end, x, z = record["start"], record["end"], record["x"], record["z"]
        result = dict(record)
        result["duration_s"] = (end - start) / SECOND
        frame = max(start - 1, 0)
        # the army within reach of the fight's middle, every 5 s while it lasts: the most
        # each side had there, and what each side had within FIGHT_WIDE when it began
        peak = {0: 0.0, 1: 0.0}
        for sample in range(frame, end + 1, 5 * SECOND):
            there = np.nonzero(game.alive(sample) & game.is_army & (game.life_finished <= sample))[
                0
            ]
            qx, qz = game.places(there, sample)
            inside = np.hypot(qx - x, qz - z) <= FIGHT_REACH
            for ally_team in peak:
                mine = inside & (game.life_ally[there] == ally_team)
                peak[ally_team] = max(peak[ally_team], float(game.life_metal[there][mine].sum()))
        alive = np.nonzero(game.alive(frame))[0]
        px, pz = game.places(alive, frame)
        near = np.hypot(px - x, pz - z) <= FIGHT_REACH
        finished = game.life_finished[alive] <= frame
        for side, ally_team in (("a", 0), ("b", 1)):
            mine = near & finished & (game.life_ally[alive] == ally_team)
            klass = game.life_class[alive]
            metal = game.life_metal[alive]
            result[f"{side}_army_metal"] = float(metal[mine & game.is_army[alive]].sum())
            result[f"{side}_army_units"] = int((mine & game.is_army[alive]).sum())
            result[f"{side}_army_peak"] = peak[ally_team]
            wide = (
                (np.hypot(px - x, pz - z) <= FIGHT_WIDE)
                & finished
                & (game.life_ally[alive] == ally_team)
                & game.is_army[alive]
            )
            result[f"{side}_army_wide"] = float(game.life_metal[alive][wide].sum())
            result[f"{side}_defence_metal"] = float(metal[mine & (klass == classes.DEFENCE)].sum())
            result[f"{side}_commander"] = int((mine & (klass == classes.COMMANDER)).sum())
            for name in classes.ARMY:
                result[f"{side}_metal_{name}"] = float(metal[mine & (klass == name)].sum())
            teams_here = set(game.life_team[alive][mine & game.is_army[alive]].tolist())
            result[f"{side}_players"] = len(teams_here)
            skills = [skill[t] for t in teams_here if t in skill and skill[t] is not None]
            result[f"{side}_skill"] = float(np.mean(skills)) if skills else None
            if ally_team in starts_by_ally:
                sx, sz = starts_by_ally[ally_team]
                result[f"{side}_home_distance"] = float(np.hypot(x - sx, z - sz))
            # the orders the side gave around the fight while it lasted
            window = (order_frames >= start - 5 * SECOND) & (order_frames <= end)
            window &= order_ally == ally_team
            with np.errstate(invalid="ignore"):
                units_in = np.hypot(ux - x, uz - z) <= FIGHT_REACH
                target_in = np.hypot(tx - x, tz - z) <= FIGHT_REACH
                d_target = np.hypot(tx - x, tz - z)
                d_units = np.hypot(ux - x, uz - z)
            to_army = window & (army > 0)
            in_fight = to_army & units_in
            result[f"{side}_orders"] = int(in_fight.sum())
            result[f"{side}_orders_clicked"] = int((in_fight & clicked).sum())
            result[f"{side}_attack_unit"] = int(
                (in_fight & (command == "ATTACK") & (target_kind == "unit")).sum()
            )
            moves = np.isin(command, ["MOVE", "FIGHT", "PATROL", "ATTACK"])
            result[f"{side}_retreat"] = int((in_fight & moves & (d_target > d_units + 300)).sum())
            result[f"{side}_reinforce"] = int((to_army & ~units_in & moves & target_in).sum())
            result[f"{side}_fight_moves"] = int((in_fight & (command == "MOVE")).sum())
            result[f"{side}_attack_moves"] = int(
                (in_fight & np.isin(command, ["FIGHT", "PATROL"])).sum()
            )
        rows.append(result)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def player_rows(game: Game, players: list[int], until: dict[int, int]) -> pl.DataFrame:
    """Seconds each player had finished units of each class, up to its span's end."""
    rows = []
    for team in players:
        end = until.get(team, 0)
        mine = game.life_team == team
        start = np.maximum(game.life_finished, 0)
        stop = np.minimum(game.life_until, end)
        seconds = np.clip(stop - start, 0, None) / SECOND
        row = {"team": team, "ally_team": game.teams.get(team, -1)}
        for name in classes.CLASSES:
            row[f"seconds_{name}"] = float(seconds[mine & (game.life_class == name)].sum())
        rows.append(row)
    return pl.DataFrame(rows, schema_overrides={"team": pl.Int32})


class GameInputs:
    def __init__(self, game_row: dict, settings: dict, *, until_frame: int) -> None:
        match_id = game_row["match_id"]
        replay = game_row["replay"]
        teams = settings["teams"].get(match_id, {})
        self._state_stem = decision_table.state_stem(settings["states"], replay)
        self.events = self.read_state_table("events")
        self.visibility = self.read_state_table("visibility")
        self.game = Game(
            state={"events": self.events, "visibility": self.visibility},
            timelines=read_timelines(settings["policy"], game_row["split"], match_id),
            teams=teams,
            unit_class=settings["unit_class"],
            vocabulary=settings["vocabulary"],
            extractors=settings["extractors"],
            spots=settings["spots"].filter(pl.col("map") == game_row["map"]),
        )
        self.hits = self.read_state_table("hits")
        damage = self.read_state_table("damage")
        self.hurt = hurt_events(self.game, self.hits, self.events, damage, until_frame)

        self.commands = read_commands(settings["tables"], replay, until_frame=until_frame)
        self.players_info = settings["players"].filter(pl.col("match_id") == match_id)
        commanding_teams = set(self.commands["team"].unique().to_list())
        self.players = sorted(team for team in teams if team in commanding_teams)
        self.starts = {
            int(team): (float(x), float(z))
            for team, x, z in self.players_info.select(
                "player_slot", "start_x", "start_z"
            ).iter_rows()
            if x is not None
        }
        by_ally: dict[int, list[tuple[float, float]]] = {}
        for team, place in self.starts.items():
            by_ally.setdefault(teams.get(team, -1), []).append(place)
        self.starts_by_ally = {
            ally: tuple(np.mean(points, axis=0)) for ally, points in by_ally.items()
        }
        self.enemy_side = {
            ally: place
            for ally in self.starts_by_ally
            for opponent, place in self.starts_by_ally.items()
            if ally != opponent
        }

    def read_state_table(self, table: str) -> pl.DataFrame:
        path = state_tables.table_path(self._state_stem, table)
        return pl.read_parquet(path) if path.is_file() else pl.DataFrame()


def read_commands(tables: Path, replay: str, *, until_frame: int) -> pl.DataFrame:
    day = date.fromisoformat(replay[:10])
    source = replay_tables.open_source(
        tables,
        since=day,
        until=day + timedelta(days=1),
        replays=[replay],
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
        log=lambda _: None,
    )
    in_span = pl.col("frame").is_null() | (pl.col("frame") <= until_frame)
    return builders.command_units(
        source.scan(replay_tables.COMMANDS, [replay])
        .filter(in_span)
        .select(builders.COMMAND_COLUMNS),
        source.scan(replay_tables.SELECTIONS, [replay]).filter(in_span),
    ).collect()


def analyse_game(game_row: dict, settings: dict) -> dict[str, pl.DataFrame]:
    """The four tables of one game (module docs)."""
    match_id, split = game_row["match_id"], game_row["split"]
    span = min(int(game_row["until_frame"] or SPAN_FRAMES), SPAN_FRAMES)
    inputs = GameInputs(game_row, settings, until_frame=span)
    game, hurt = inputs.game, inputs.hurt
    until = {team: span for team in inputs.players}
    found = gestures(game, inputs.commands, span)
    found = resolve_gestures(
        game, found, hurt, inputs.starts, inputs.enemy_side, settings["class_of"]
    )
    episodes = episode_events(game, hurt, inputs.visibility, inputs.players, span)
    responses = episode_responses(game, episodes, found, until, settings["aa_defs"])
    skill = {
        int(team): value
        for team, value in inputs.players_info.select("player_slot", "skill").iter_rows()
    }
    fights = fight_rows(game, hurt, found, inputs.starts_by_ally, skill)
    people = player_rows(game, inputs.players, until).join(
        inputs.players_info.select(
            pl.col("player_slot").cast(pl.Int32).alias("team"),
            "role",
            "position",
            "skill",
            "faction",
        ),
        on="team",
        how="left",
    )
    stamp = [pl.lit(match_id, pl.Int64).alias("match_id"), pl.lit(split).alias("split")]
    hurt_counts = hurt.group_by("how", "moves").agg(
        pl.len().alias("events"), pl.col("life").n_unique().alias("units")
    )
    return {
        "orders": found.with_columns(stamp),
        "episodes": responses.with_columns(stamp) if responses.height else responses,
        "fights": fights.with_columns(stamp) if fights.height else fights,
        "players": people.with_columns(*stamp, pl.lit(span).alias("until_frame")),
        "hurt": hurt_counts.with_columns(stamp),
    }


def _chunk(path: Path, games: Sequence[dict], settings: dict) -> dict[str, Any]:
    started = time.monotonic()
    tables: dict[str, list[pl.DataFrame]] = {}
    failed = []
    for row in games:
        try:
            result = analyse_game(row, settings)
        except Exception as error:  # noqa: BLE001 - one broken game must not stop a chunk
            failed.append({"match_id": row["match_id"], "error": repr(error)[:300]})
            continue
        for name, frame in result.items():
            if frame.height:
                tables.setdefault(name, []).append(frame)
    staging = path.with_name(path.name + ".tmp")
    staging.mkdir(parents=True, exist_ok=True)
    for name, frames in tables.items():
        pl.concat(frames, how="diagonal_relaxed").write_parquet(staging / f"{name}.parquet")
    (staging / "failed.json").write_text(json.dumps(failed))
    staging.rename(path)
    return {"games": len(games), "failed": len(failed), "seconds": time.monotonic() - started}


def load_settings(
    data: Path, policy: Path | None = None, decisions: Path | None = None
) -> dict[str, Any]:
    """What every game needs: unit classes, players, teams, spots and paths, from the
    policy table `policy` and the decision table `decisions` (by default `POLICY_TABLE`
    and `DECISION_TABLE` in the data directory)."""
    policy = policy or data / "datasets" / POLICY_TABLE
    decisions = decisions or data / "datasets" / DECISION_TABLE
    teams: dict[int, dict[int, int]] = {}
    for match_id, team, ally_team in (
        pl.read_parquet(policy / "teams.parquet")
        .select("match_id", "team", "ally_team")
        .iter_rows()
    ):
        teams.setdefault(match_id, {})[int(team)] = int(ally_team)
    players = (
        pl.scan_parquet([decisions / f"{split}.parquet" for split in SPLITS])
        .select(
            "match_id", "player_slot", "role", "position", "skill", "faction", "start_x", "start_z"
        )
        .unique(["match_id", "player_slot"])
        .collect()
    )
    return {
        "policy": policy,
        "states": data / decision_table.STATE_AREA,
        "tables": data / "tables",
        **unit_settings(data, policy),
        "teams": teams,
        "players": players,
    }


def prepare_classes(data: Path, policy: Path, *, refresh: bool = False) -> Path:
    path = data / OUT / "unit_classes.parquet"
    if path.is_file() and not refresh:
        check_classes(path, policy, data / "bar")
        return path
    if (path.parent / "parts").is_dir():
        raise ValueError(f"{path}: move the old analysis parts aside before rebuilding classes")
    games, wanted = _class_inputs(policy)
    content = data / "bar"
    signature = _class_signature(content, games, wanted)
    table = classes.unit_classes(games, content, wanted)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".building")
    table.write_parquet(temporary, metadata={"reason8.classes": signature})
    temporary.replace(path)
    return path


def check_classes(path: Path, policy: Path, content: Path) -> None:
    expected = _class_signature(content, *_class_inputs(policy))
    if pl.read_parquet_metadata(path).get("reason8.classes") != expected:
        raise ValueError(
            f"{path}: unit definitions or classification rules changed or unknown; "
            f"run reason8 analysis army --classes-only --policy {policy}"
        )


def _class_inputs(policy: Path) -> tuple[list[str], list[str]]:
    games = pl.read_parquet(policy / "games.parquet", columns=["game"])
    vocabulary = pl.read_parquet(policy / "unit_types.parquet", columns=["unit_def"])
    wanted = sorted(name for name in vocabulary["unit_def"] if not name.startswith("<"))
    return sorted(set(games["game"])), wanted


def _class_signature(content: Path, games: list[str], wanted: list[str]) -> str:
    digest = hashlib.sha256(json.dumps([games, wanted]).encode())
    digest.update(unitdefs.unit_files_sha256(content, set(games)).encode())
    for module in (classes, unitdefs, versions):
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def army_classes(data: Path, policy: Path) -> pl.DataFrame:
    path = data / OUT / "unit_classes.parquet"
    check_classes(path, policy, data / "bar")
    return _with_builders(pl.read_parquet(path), policy)


def unit_settings(data: Path, policy: Path) -> dict[str, Any]:
    unit_types = pl.read_parquet(policy / "unit_types.parquet")
    found = army_classes(data, policy)
    unit_class = {}
    class_of = {}
    aa_defs = set()
    for row in found.iter_rows(named=True):
        kind = row["class"]
        unit_class[row["unit_def"]] = (kind, row["metal"] or 0.0, row["moves"], row["extractor"])
        class_of[row["unit_def"]] = kind
        if row["detail"] in ("aa", "fighter") or row["class"] == classes.ANTIAIR:
            aa_defs.add(row["unit_def"])
    return {
        "unit_class": unit_class,
        "class_of": class_of,
        "aa_defs": aa_defs,
        "vocabulary": unit_types.sort("type")["unit_def"].to_list(),
        "extractors": unit_types.filter("extractor")["unit_def"].to_list(),
        "spots": pl.read_parquet(policy / "metal_spots.parquet"),
    }


def _with_builders(found: pl.DataFrame, policy: Path) -> pl.DataFrame:
    kinds = (
        pl.read_parquet(policy / "builder_types.parquet")
        .select("builder_unit", "builder_kind")
        .unique("builder_unit")
    )
    override = {
        name: (
            classes.FACTORY
            if kind == "factory"
            else classes.COMMANDER
            if kind == "commander"
            else classes.BUILDER
        )
        for name, kind in kinds.iter_rows()
    }
    return found.with_columns(
        pl.col("unit_def").replace_strict(override, default=pl.col("class")).alias("class")
    )


def build(
    data: Path,
    *,
    workers: int = WORKERS,
    limit: int | None = None,
    splits: tuple[str, ...] = ("train", "validation", "test"),
    log=lambda message: print(message, file=sys.stderr),
) -> None:
    out = data / OUT
    policy = data / "datasets" / POLICY_TABLE
    games = pl.read_parquet(policy / "games.parquet").sort("match_id")
    prepare_classes(data, policy)
    games = games.filter(pl.col("split").is_in(splits))
    if limit is not None:
        games = games.group_by("split", maintain_order=True).head(limit).sort("match_id")
    settings = load_settings(data)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    chunks = list(batched(games.iter_rows(named=True), GAMES_PER_CHUNK, strict=False))
    todo = []
    for chunk in chunks:
        name = f"{chunk[0]['match_id']}-{chunk[-1]['match_id']}"
        if not (parts / name).is_dir():
            todo.append((parts / name, chunk))
    log(f"{len(chunks) - len(todo)} of {len(chunks)} chunks done; {len(todo)} to go")
    started = time.monotonic()
    done = 0
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = [pool.submit(_chunk, path, chunk, settings) for path, chunk in todo]
        for future in as_completed(futures):
            result = future.result()
            done += 1
            log(
                f"{done}/{len(todo)} chunks ({result['games']} games, {result['failed']} failed, "
                f"{result['seconds']:.0f} s); {time.monotonic() - started:.0f} s in all"
            )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--limit", type=int, help="the first games of each split, for a try")
    parser.add_argument(
        "--split", action="append", help="only these splits (repeat); all by default"
    )
    parser.add_argument(
        "--classes-only", action="store_true", help="refresh unit classifications only"
    )
    parser.add_argument(
        "--policy", type=Path, help="policy for --classes-only (default: policy_v2)"
    )
    parser.add_argument("--report", action="store_true", help="print the report's tables")


def run(args: argparse.Namespace) -> int:
    if args.classes_only:
        policy = args.policy or data_dir() / "datasets" / POLICY_TABLE
        print(prepare_classes(data_dir(), policy, refresh=True))
        return 0
    if args.policy:
        raise ValueError("--policy requires --classes-only")
    if args.report:
        from reason8.analysis import army_report

        army_report.report(data_dir() / OUT)
        return 0
    build(
        data_dir(),
        workers=args.workers,
        limit=args.limit,
        splits=tuple(args.split) if args.split else ("train", "validation", "test"),
    )
    return 0
