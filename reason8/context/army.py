"""The army-order table: every step a player gave their army, the threats to each player
and what they did about them, and the moments a model decides whether to send anyone.

Usage::

    uv run reason8 context army                  # policy_v2's games -> data/datasets/army_v5/
    uv run reason8 context army --limit 3 --out data/datasets/army_try   # a quick try

The policy table (`reason8.context.policy`, ``policy_v2``) holds the orders of builders and
factories. The first army model answers threats: it sends groups of army units to a front
attack, a raid, a hurt commander or an enemy seen near the base, and pulls them back, as
players do. This table holds what it learns from, for the same games and splits, with the
entities of the policy table's timelines (`reason8.context.entities`):

``steps``
    One row per **army step** of a player: a gesture (`reason8.analysis.army`: the commands
    of one kind given in one frame from one source) that went to at least one of the
    player's own army units, with the gestures of a held button that repeat it within
    `REPEAT_FRAMES` folded in (``repeats``). It has the units it went to (``unit_ids``),
    the command, its place or target resolved at the frame before it, what the place lies
    at (the nearest enemy in sight or radar, own units or structures hurt in the last 30 s,
    own and allied structures, the units' previous order), where it came from (clicked, a
    formation move, a widget), its batch and queue, and a group the bot could keep itself
    (`GROUP_OVERLAP`).
``threats``
    One row per threat to a player (`reason8.analysis.army.EPISODE_KINDS`), with every event
    of it, what was hit and by what, and the enemy army the team saw near it; and as
    outcomes, never inputs, what happened at it (``outcome_*``,
    `reason8.analysis.threat_outcomes`, as ``reason8 eval fights`` measures the bot's
    threats): what the player lost and killed there, the enemy army that came and what
    became of it, how much of the player's army came, and from state format 8 the damage
    taken and dealt.
``answers``
    For each threat with a whole minute after it, and for its control moment (the same
    player at a quiet time, measured against the same place), what the player did in the
    5, 15, 30 and 60 s after: army sent and which, from how far, to where, when pulled back,
    defences ordered, builders moved, and the time of the first answer.
``decisions``
    The moments a model decides whether to send anyone (`decision_frames`): every
    `DECISION_STEP` while a threat is open, and each threat's control moment, with what the
    player did in the next `DECISION_STEP` (send, pull back, another army order, nothing)
    and the step that did it. One per threat: the first army model's points.
``moments``
    The moments a team decides at, all its open threats together, while any threat is
    open (by the events known then, `open_spans`): when something happens, and
    `DECISION_STEP` after the last moment otherwise. What happens is a threat opening, a
    new event of an open one that tells more (enemy army sighted, a unit or structure
    lost: `threat_triggers`), and an answering group's own events (the units of a
    gesture going idle, as they do when they arrive, or one of them lost:
    `group_frames`). A moment comes no sooner than `MOMENT_GAP` after the last, so a
    burst of events makes one. ``until_frame`` is the next moment, and
    ``since_last_moment_s`` how long since the last (at most a minute).
``moment_threats``
    The threats open at each moment, those whose latest events lie within `MERGE_RADIUS`
    of each other joined into one (`merge_places`): their kinds, their place (the latest
    event of any of them), age, events and the enemy and own army near it; the most
    recent first.
``moment_answers``
    What the player did by hand about them before ``until_frame``: each army step that
    sends army to one of them, pulls army near one away or moves army within one
    (`step_relation`), in order, with its units less those an earlier step of the moment
    took. Sightings in these tables are enemy army entering sight, not radar
    (`SIGHTED_SENSES`).
``hurt``
    Every time an enemy hurt a unit of a player (`reason8.analysis.army.hurt_events`), for
    the loader's own units and structures recently hurt.

docs/reference/army-dataset.md describes the files and columns, and
docs/research/army-baselines.md what they hold and the rules a model has to beat.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.analysis import army as analysis
from reason8.analysis import threat_outcomes
from reason8.analysis import unit_classes as classes
from reason8.analysis.player_objectives import _lives
from reason8.context import builders, policy
from reason8.context import table as decision_table
from reason8.context.entities import read_timelines
from reason8.evaluation import breakdown
from reason8.game.unitdefs import game_unit_defs
from reason8.game.versions import current_unit_name
from reason8.headless import tables as state_tables
from reason8.openings import clean
from reason8.openings import dataset as openings
from reason8.paths import data_dir
from reason8.replays import tables as replay_tables
from reason8.replays.replay import GAME_SPEED

NAME = "army_v5"
FORMAT = "reason8.army/4"
#: The policy table whose games, splits and entity timelines this table uses.
POLICY_TABLE = policy.NAME
#: Games a worker builds the tables of at a time, and workers at once.
GAMES_PER_CHUNK = 10
WORKERS = 4
SECOND = GAME_SPEED
SPLITS = tuple(split for split, _ in openings.SPLITS)
TABLES = (
    "steps",
    "threats",
    "answers",
    "decisions",
    "moments",
    "moment_threats",
    "moment_answers",
    "hurt",
)

CLICKED, FORMATION, WIDGET = analysis.CLICKED, analysis.FORMATION, analysis.WIDGET
#: Origins of the gestures a player gave by hand: a click, or a right-drag that the
#: formation widget sends one unit at a time.
BY_HAND = (CLICKED, FORMATION)
#: Gestures to the same lead unit with the same command at most this many frames apart are
#: one step: holding the right button repeats a move every 4 frames, and ADR 0016's rule for
#: runs of clicks uses 6.
REPEAT_FRAMES = 6
#: Commands that send units somewhere: an answer to a threat is one of these near it.
SEND_COMMANDS = ("MOVE", "FIGHT", "PATROL", "ATTACK", "AREA_ATTACK")
#: The place of an order lies at something when it is within this of it.
AT = 400
NEAR_THREAT = analysis.NEAR_THREAT
AROUND_THREAT = analysis.AROUND_THREAT
#: Units are pulled away from a place when sent this much farther from it than they are.
AWAY_MARGIN = 300
#: Own units hurt this recently are what an order can point at.
RECENT_HURT = 30 * SECOND
#: Enemy units seen this recently are remembered.
REMEMBER = 60 * SECOND
#: A step joins the group of an earlier step of the player, used at most `GROUP_WINDOW`
#: before, whose units it shares at least this much (units in both over units in either).
GROUP_OVERLAP = 0.5
GROUP_WINDOW = 60 * SECOND
#: The enemy army seen within this of a threat is its size.
THREAT_REACH = analysis.NEAR_BASE
WINDOWS_S = analysis.WINDOWS_S
#: A threat is open from its first event until this long after its last one, at most
#: `OPEN_LONGEST` after its first; a model decides every `DECISION_STEP` while it is open.
OPEN_AFTER = 30 * SECOND
OPEN_LONGEST = 120 * SECOND
DECISION_STEP = 5 * SECOND
#: Threats open at a moment whose latest events lie this close are one enemy presence, one
#: threat to answer: an order within `NEAR_THREAT` of one is about the other as well.
MERGE_RADIUS = NEAR_THREAT
#: Besides every `DECISION_STEP`, a team decides when something happens (`moment_rows`),
#: but never sooner than this after its last moment: the events of a burst, and those
#: within this of a moment, make one moment this long after it.
MOMENT_GAP = SECOND
#: The units of a gesture are an answering group whose events (going idle, a loss) make
#: a moment this long after the gesture.
GROUP_EVENTS_WITHIN = OPEN_LONGEST
#: How long since a team's last moment, at most: a moment with none before is this long.
SINCE_LAST_MOMENT_CAP = 60 * SECOND
#: A sighting is enemy army entering sight: on radar only the team cannot tell it is army.
SIGHTED_SENSES = ("los",)
#: Units sent to a threat are pulled back by the first later order, within this, that sends
#: at least half of them farther than `NEAR_THREAT` from it.
PULL_BACK_WITHIN = 180 * SECOND
#: What a player did in the `DECISION_STEP` after a decision point (`decision_label`):
#: sent army to the place from farther away, pulled army near it away, moved army that was
#: there already within it (the fight going on), gave another army order, or none.
SEND, PULL_BACK, IN_PLACE, OTHER, NONE = "send", "pull_back", "in_place", "other", "none"
ANSWERS = (SEND, PULL_BACK, IN_PLACE, OTHER, NONE)
#: What the place of a step lies at, the first of these within `AT` (`relative_to`).
RELATIVE = (
    "enemy",  # an enemy unit in sight or radar
    "hurt",  # an own unit or structure hurt in the last 30 s
    "own",  # an own finished structure
    "ally",  # an ally's finished structure
    "remembered",  # an enemy unit seen in the last minute
    "units",  # where the units are
    "open",  # none of these
)
#: The kinds of what a step points at.
TARGET_KINDS = ("place", "unit", "area", "feature", "state", "none")

_FLOAT = np.float64


def _nearest(x: float, z: float, xs: np.ndarray, zs: np.ndarray) -> tuple[float, int]:
    if xs.size == 0 or not np.isfinite(x):
        return np.nan, -1
    squared = (xs - x) ** 2 + (zs - z) ** 2
    index = int(np.argmin(squared))
    return float(np.sqrt(squared[index])), index


# --- gestures and steps


def gesture_table(game: analysis.Game, commands: pl.DataFrame, span: int) -> pl.DataFrame:
    """Every gesture of the game (`reason8.analysis.army.gestures`) with the player's own
    units it went to: their count by class, their middle, ``lead_unit`` (the lowest id),
    and ``unit_ids``, the army units among them; with the place (the mean of its commands'
    places) and ``place_spread``, how far a formation move's places lie from it."""
    options = pl.col("options").cast(pl.Int32).fill_null(0)
    option = replay_tables.OPTION
    found = commands.filter(pl.col("frame").is_between(0, span)).with_columns(
        pl.when(pl.col("via") == "COMMAND")
        .then(pl.lit(CLICKED))
        .when(options & option["right"] != 0)
        .then(pl.lit(FORMATION))
        .otherwise(pl.lit(WIDGET))
        .alias("origin"),
        (options & option["shift"] != 0).alias("shift"),
        (options & option["ctrl"] != 0).alias("ctrl"),
        (options & option["alt"] != 0).alias("alt"),
        pl.col("params").list.len().alias("n_params"),
    )
    key = ["team", "frame", "command", "origin", "shift"]
    found = found.with_columns(pl.struct(key).rank("dense").cast(pl.Int64).alias("gesture"))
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
        pl.Series("unit_metal", game.life_metal[life]),
        pl.Series("is_army", game.is_army[life]),
    ).filter(pl.col("life_team") == pl.col("team"))
    pairs = pairs.unique(["gesture", "life"])
    px, pz = game.places(pairs["life"].to_numpy(), np.maximum(pairs["frame"].to_numpy() - 1, 0))
    pairs = pairs.with_columns(pl.Series("ux", px), pl.Series("uz", pz))
    army = pl.col("is_army")
    counts = pairs.group_by("gesture").agg(
        pl.len().alias("n_units"),
        *[(pl.col("class") == name).sum().alias(f"n_{name}") for name in analysis.GESTURE_CLASSES],
        pl.col("ux").mean().alias("units_x"),
        pl.col("uz").mean().alias("units_z"),
        pl.col("ux").filter(army).mean().alias("army_x"),
        pl.col("uz").filter(army).mean().alias("army_z"),
        pl.col("unit_metal").filter(army).sum().alias("army_metal"),
        pl.col("unit_id").min().alias("lead_unit"),
        pl.col("unit_id").filter(army).sort().cast(pl.Int32).alias("unit_ids"),
    )
    params = pl.col("params")
    place = pl.col("n_params") >= 3
    place_x = pl.when(place).then(params.list.get(0, null_on_oob=True))
    place_z = pl.when(place).then(params.list.get(2, null_on_oob=True))
    grouped = (
        found.sort("seq")
        .group_by("gesture")
        .agg(
            *[pl.col(name).first() for name in [*key, "seq", "ctrl", "alt", "unit", "n_params"]],
            pl.col("params").first().alias("first_params"),
            pl.len().alias("packets"),
            place_x.mean().alias("place_x"),
            place_z.mean().alias("place_z"),
            ((place_x - place_x.mean()) ** 2 + (place_z - place_z.mean()) ** 2)
            .mean()
            .sqrt()
            .alias("place_spread"),
        )
        .join(counts, on="gesture", how="left")
    )
    army_classes = [pl.col(f"n_{name}") for name in classes.ARMY]
    return (
        grouped.with_columns(pl.col(f"n_{name}").fill_null(0) for name in analysis.GESTURE_CLASSES)
        .with_columns(
            pl.col("n_units").fill_null(0),
            pl.sum_horizontal(*army_classes).alias("n_army"),
            pl.col("unit_ids").fill_null([]),
        )
        .sort("seq")
        .drop("gesture")
    )


def resolve_targets(
    game: analysis.Game, found: pl.DataFrame, class_of: dict[str, str]
) -> pl.DataFrame:
    """`found` (`gesture_table`) with what each gesture points at, at the frame before it:
    ``target_kind`` (`TARGET_KINDS`), for a unit its id, side, class, type and whether the
    team had it in sight, on radar, or saw it before; ``point_x``, ``point_z``, the place
    or the target unit's place; ``build_class`` for a build order."""
    n = found.height
    command = found["command"].to_numpy().astype(str)
    n_params = found["n_params"].to_numpy()
    first = np.array(
        [p[0] if p is not None and len(p) else np.nan for p in found["first_params"].to_list()],
        _FLOAT,
    )
    frames = found["frame"].to_numpy().astype(np.int64)
    state = np.maximum(frames - 1, 0)
    teams = found["team"].to_numpy().astype(np.int64)
    kind = np.full(n, "none", object)
    is_state = np.isin(command, list(analysis.STATE_COMMANDS))
    single = (n_params == 1) & np.isin(command, list(analysis.UNIT_TARGET_COMMANDS)) & ~is_state
    on_feature = single & (first >= analysis.MAX_UNITS)
    on_unit = single & ~on_feature
    with_place = (n_params >= 3) & ~is_state & ~single
    kind[with_place] = "place"
    kind[with_place & (n_params == 4) & (command != "BUILD")] = "area"
    kind[on_unit] = "unit"
    kind[on_feature] = "feature"
    kind[is_state] = "state"

    target_unit = np.full(n, -1, np.int64)
    target_unit[on_unit] = first[on_unit].astype(np.int64)
    side = np.full(n, None, object)
    target_class = np.full(n, None, object)
    target_def = np.full(n, None, object)
    seen = np.full(n, None, object)
    point_x = found["place_x"].fill_null(np.nan).to_numpy().astype(_FLOAT)
    point_z = found["place_z"].fill_null(np.nan).to_numpy().astype(_FLOAT)
    point_x[~with_place], point_z[~with_place] = np.nan, np.nan
    rows = np.nonzero(on_unit)[0]
    lives = game.life_at(target_unit[rows], state[rows])
    known = lives >= 0
    ever = np.isin(target_unit[rows], game.life_id)
    side[rows[~known]] = np.where(ever[~known], "dead", "unknown")
    found_rows, found_lives = rows[known], lives[known]
    tx, tz = game.places(found_lives, state[found_rows])
    point_x[found_rows], point_z[found_rows] = tx, tz
    target_class[found_rows] = game.life_class[found_lives]
    target_def[found_rows] = [game.life_def[life] for life in found_lives]
    ally_of = np.array([game.teams.get(int(t), -1) for t in teams[found_rows]], np.int32)
    other_ally = game.life_ally[found_lives]
    side[found_rows] = np.where(
        game.life_team[found_lives] == teams[found_rows],
        "own",
        np.where(other_ally == ally_of, "ally", np.where(other_ally < 0, "gaia", "enemy")),
    )
    for row, ally_team in zip(found_rows, ally_of, strict=True):
        if side[row] != "enemy":
            continue
        unit = target_unit[row]
        stretches = (game.sight_unit == unit) & (game.sight_ally == ally_team)
        stretches &= game.sight_from <= state[row]
        if not stretches.any():
            seen[row] = "never"
            continue
        now = stretches & (game.sight_until > state[row])
        if (now & game.sight_los).any():
            seen[row] = "los"
        elif now.any():
            seen[row] = "radar"
        else:
            seen[row] = "seen_before"
    build = [
        class_of.get(current_unit_name(unit), classes.OTHER) if unit else None
        for unit in found["unit"].to_list()
    ]
    return found.drop("first_params").with_columns(
        pl.Series("target_kind", kind.tolist(), pl.String),
        pl.Series("target_unit", np.where(on_unit, target_unit, -1)).replace(-1, None),
        pl.Series("target_side", side.tolist(), pl.String),
        pl.Series("target_class", target_class.tolist(), pl.String),
        pl.Series("target_def", target_def.tolist(), pl.String),
        pl.Series("target_seen", seen.tolist(), pl.String),
        pl.Series("point_x", point_x).fill_nan(None),
        pl.Series("point_z", point_z).fill_nan(None),
        pl.Series("build_class", build, pl.String),
        pl.Series("state_frame", state.astype(np.int32)),
    )


def army_steps(gestures: pl.DataFrame) -> pl.DataFrame:
    """The army steps (module docs) of `gestures` (`resolve_targets`): one row per player
    and step, the first gesture's columns with ``repeats`` (the gestures folded in), and
    the place of the last of them (``last_point_x``, ``last_point_z``, ``last_frame``)."""
    found = (
        gestures.filter(pl.col("n_army") > 0)
        .sort("team", "seq")
        .with_columns(
            (
                (pl.col("command") == pl.col("command").shift(1))
                & (pl.col("lead_unit") == pl.col("lead_unit").shift(1))
                & (pl.col("frame") - pl.col("frame").shift(1) <= REPEAT_FRAMES)
            )
            .over("team")
            .fill_null(False)
            .alias("_repeat")
        )
        .with_columns(
            ((~pl.col("_repeat")).cast(pl.Int32).cum_sum().over("team") - 1).alias("step_index")
        )
    )
    first = found.filter(~pl.col("_repeat")).drop("_repeat")
    tail = found.group_by("team", "step_index").agg(
        (pl.len() - 1).cast(pl.Int32).alias("repeats"),
        pl.col("packets").sum().alias("step_packets"),
        pl.col("frame").last().alias("last_frame"),
        pl.col("point_x").last().alias("last_point_x"),
        pl.col("point_z").last().alias("last_point_z"),
    )
    return first.join(tail, on=["team", "step_index"]).sort("team", "step_index")


# --- what a step's place lies at


class Surroundings:
    """What a player knew around a place at a frame: the enemy in sight, radar or memory,
    own units hurt lately, own and allied structures, and the start (module docs)."""

    def __init__(
        self,
        game: analysis.Game,
        hurt: pl.DataFrame,
        starts: dict[int, tuple[float, float]],
        enemy_side: dict[int, tuple[float, float]],
    ) -> None:
        self.game = game
        self.starts = starts
        self.enemy_side = enemy_side
        self.hurt: dict[int, dict[str, np.ndarray]] = {}
        ordered = hurt.sort("frame")
        for (team,), part in ordered.group_by("team"):
            self.hurt[int(team)] = {
                "frame": part["frame"].to_numpy().astype(np.int64),
                "x": part["x"].to_numpy().astype(_FLOAT),
                "z": part["z"].to_numpy().astype(_FLOAT),
                "unit_id": part["unit_id"].to_numpy().astype(np.int64),
                "moves": part["moves"].to_numpy().astype(bool),
            }
        structures = ~game.life_moves
        self.structures = {
            team: np.nonzero(structures & (game.life_team == team))[0]
            for team in np.unique(game.life_team)
        }
        # the structures of each team's allies together, so that a step asks once for
        # those standing and not once per ally
        none = np.zeros(0, np.int64)
        self.allied_structures = {
            team: np.concatenate(
                [
                    none,
                    *(
                        self.structures.get(other, none)
                        for other, other_ally in game.teams.items()
                        if other_ally == ally_team and other != team
                    ),
                ]
            )
            for team, ally_team in game.teams.items()
        }

    def standing(self, team: int, frame: int) -> np.ndarray:
        """The lives of the finished structures of `team` standing at `frame`."""
        return self._standing(self.structures.get(team, np.zeros(0, np.int64)), frame)

    def _standing(self, lives: np.ndarray, frame: int) -> np.ndarray:
        game = self.game
        keep = (
            (game.life_from[lives] <= frame)
            & (game.life_until[lives] > frame)
            & (game.life_finished[lives] <= frame)
        )
        return lives[keep]

    def hurt_near(
        self, team: int, frame: int, x: float, z: float
    ) -> tuple[float, int, float, float]:
        """The nearest own unit or structure of `team` hurt in the `RECENT_HURT` up to
        `frame`: distance, unit id, age in seconds, and the distance of the nearest hurt
        structure."""
        found = self.hurt.get(team)
        if found is None or not np.isfinite(x):
            return np.nan, -1, np.nan, np.nan
        lo = np.searchsorted(found["frame"], frame - RECENT_HURT, side="right")
        hi = np.searchsorted(found["frame"], frame, side="right")
        if hi <= lo:
            return np.nan, -1, np.nan, np.nan
        part = slice(lo, hi)
        distance = np.hypot(found["x"][part] - x, found["z"][part] - z)
        nearest = int(np.argmin(distance))
        structure = ~found["moves"][part]
        return (
            float(distance[nearest]),
            int(found["unit_id"][part][nearest]),
            float((frame - found["frame"][part][nearest]) / SECOND),
            float(distance[structure].min()) if structure.any() else np.nan,
        )

    def step_columns(self, steps: pl.DataFrame) -> pl.DataFrame:
        """`steps` (`army_steps`) with where each step's point lies (module docs)."""
        game = self.game
        n = steps.height
        names = (
            "enemy_distance",
            "units_enemy_distance",
            "remembered_distance",
            "hurt_distance",
            "hurt_age_s",
            "hurt_structure_distance",
            "own_distance",
            "ally_distance",
            "start_distance",
            "axis",
            "units_distance",
            "previous_distance",
        )
        out = {name: np.full(n, np.nan) for name in names}
        enemy_unit = np.full(n, -1, np.int64)
        enemy_in_sight = np.zeros(n, bool)
        hurt_unit = np.full(n, -1, np.int64)
        visible = np.zeros(n, np.int32)
        teams = steps["team"].to_numpy()
        state = steps["state_frame"].to_numpy().astype(np.int64)
        px = steps["point_x"].fill_null(np.nan).to_numpy().astype(_FLOAT)
        pz = steps["point_z"].fill_null(np.nan).to_numpy().astype(_FLOAT)
        ux = steps["army_x"].fill_null(np.nan).to_numpy().astype(_FLOAT)
        uz = steps["army_z"].fill_null(np.nan).to_numpy().astype(_FLOAT)
        command = steps["command"].to_numpy().astype(str)
        unit_ids = steps["unit_ids"].to_list()
        last_point: dict[int, tuple[float, float]] = {}
        for row in range(n):
            team = int(teams[row])
            ally_team = game.teams.get(team, -1)
            frame = int(state[row])
            x, z = px[row], pz[row]
            if ally_team < 0:
                continue
            lives, ex, ez, los = game.visible_enemies(ally_team, frame)
            visible[row] = lives.size
            if lives.size and np.isfinite(ux[row]):
                out["units_enemy_distance"][row], _ = _nearest(ux[row], uz[row], ex, ez)
            previous = [last_point[u] for u in unit_ids[row] if u in last_point]
            if np.isfinite(x):
                for unit in unit_ids[row]:
                    last_point[unit] = (x, z)
            elif command[row] in ("STOP", "WAIT"):
                for unit in unit_ids[row]:
                    last_point.pop(unit, None)
            if not np.isfinite(x):
                continue
            if previous:
                points = np.array(previous)
                out["previous_distance"][row] = float(
                    np.hypot(points[:, 0].mean() - x, points[:, 1].mean() - z)
                )
            if np.isfinite(ux[row]):
                out["units_distance"][row] = float(np.hypot(x - ux[row], z - uz[row]))
            if lives.size:
                out["enemy_distance"][row], index = _nearest(x, z, ex, ez)
                enemy_unit[row] = game.life_id[lives[index]]
                enemy_in_sight[row] = los[index]
            _, rx, rz = game.recent_enemies(ally_team, frame, REMEMBER // SECOND)
            if rx.size:
                out["remembered_distance"][row], _ = _nearest(x, z, rx, rz)
            (
                out["hurt_distance"][row],
                hurt_unit[row],
                out["hurt_age_s"][row],
                out["hurt_structure_distance"][row],
            ) = self.hurt_near(team, frame, x, z)
            own = self.standing(team, frame)
            if own.size:
                out["own_distance"][row], _ = _nearest(x, z, game.life_x[own], game.life_z[own])
            allied = self._standing(self.allied_structures[team], frame)
            if allied.size:
                out["ally_distance"][row], _ = _nearest(
                    x, z, game.life_x[allied], game.life_z[allied]
                )
            if team in self.starts:
                sx, sz = self.starts[team]
                out["start_distance"][row] = float(np.hypot(x - sx, z - sz))
                if ally_team in self.enemy_side:
                    fx, fz = self.enemy_side[ally_team]
                    axis = np.array([fx - sx, fz - sz])
                    length = float(np.hypot(*axis))
                    if length > 0:
                        out["axis"][row] = float(np.dot([x - sx, z - sz], axis) / length**2)
        relative = np.full(n, None, object)
        has_point = np.isfinite(px)
        relative[has_point] = "open"
        for name, column in reversed(
            (
                ("enemy", "enemy_distance"),
                ("hurt", "hurt_distance"),
                ("own", "own_distance"),
                ("ally", "ally_distance"),
                ("remembered", "remembered_distance"),
                ("units", "units_distance"),
            )
        ):
            with np.errstate(invalid="ignore"):
                relative[out[column] <= AT] = name
        return steps.with_columns(
            pl.Series("enemies_visible", visible),
            pl.Series("enemy_unit", enemy_unit).replace(-1, None),
            pl.Series("enemy_in_sight", enemy_in_sight),
            pl.Series("hurt_unit", hurt_unit).replace(-1, None),
            *[pl.Series(name, values).fill_nan(None) for name, values in out.items()],
            pl.Series("relative_to", relative.tolist(), pl.String),
        ).with_columns(pl.when(pl.col("enemy_unit").is_not_null()).then(pl.col("enemy_in_sight")))


def with_batches(steps: pl.DataFrame) -> pl.DataFrame:
    """`steps` with how the player gave them, as the policy table numbers builders' orders
    (`reason8.context.policy.with_batches`): ``batch_index`` numbers the player's batches,
    the steps of one frame to the same units; ``batch_size`` and ``in_batch``; and
    ``queue_index``, a batch given without shift and the shift-queued batches to the same
    units after it."""
    player = ["team"]
    found = steps.sort("team", "step_index").with_columns(
        (
            (pl.col("frame") != pl.col("frame").shift(1).over(player))
            | (pl.col("unit_ids") != pl.col("unit_ids").shift(1).over(player))
        )
        .fill_null(True)
        .alias("_new_batch")
    )
    found = found.with_columns(
        (pl.col("_new_batch").cum_sum().over(player) - 1).cast(pl.Int32).alias("batch_index")
    )
    starts = (
        found.filter("_new_batch")
        .with_columns(
            (~pl.col("shift") | (pl.col("unit_ids") != pl.col("unit_ids").shift(1).over(player)))
            .fill_null(True)
            .alias("_new_queue")
        )
        .with_columns(
            (pl.col("_new_queue").cum_sum().over(player) - 1).cast(pl.Int32).alias("queue_index")
        )
        .select(*player, "batch_index", "queue_index")
    )
    return (
        found.join(starts, on=[*player, "batch_index"], how="left")
        .with_columns(
            pl.len().over(*player, "batch_index").cast(pl.Int32).alias("batch_size"),
            pl.int_range(pl.len()).over(*player, "batch_index").cast(pl.Int32).alias("in_batch"),
        )
        .drop("_new_batch")
        .sort("team", "step_index")
    )


def with_groups(steps: pl.DataFrame) -> pl.DataFrame:
    """`steps` with a group the bot could keep itself: ``group_id`` numbers the player's
    groups; a step joins the group, used within `GROUP_WINDOW` before it, whose units of
    its last step overlap the step's most, if by at least `GROUP_OVERLAP`
    (``group_overlap``, 0 for a new group), and the group takes the step's units.
    ``group_age_s`` is how long ago the group was last used."""
    group_id = np.full(steps.height, -1, np.int32)
    overlap = np.zeros(steps.height, np.float32)
    age = np.full(steps.height, np.nan, np.float32)
    teams = steps["team"].to_numpy()
    frames = steps["frame"].to_numpy()
    unit_ids = steps["unit_ids"].to_list()
    groups: dict[int, list[list]] = {}
    for row in range(steps.height):
        units = set(unit_ids[row])
        if not units:
            continue
        mine = groups.setdefault(int(teams[row]), [])
        best, best_overlap = -1, 0.0
        for index, (members, last) in enumerate(mine):
            if frames[row] - last > GROUP_WINDOW:
                continue
            shared = len(units & members) / len(units | members)
            if shared > best_overlap:
                best, best_overlap = index, shared
        if best >= 0 and best_overlap >= GROUP_OVERLAP:
            age[row] = (frames[row] - mine[best][1]) / SECOND
            mine[best] = [units, frames[row]]
            overlap[row] = best_overlap
        else:
            mine.append([units, frames[row]])
            best = len(mine) - 1
        group_id[row] = best
    return steps.with_columns(
        pl.Series("group_id", group_id).replace(-1, None),
        pl.Series("group_overlap", overlap),
        pl.Series("group_age_s", age).fill_nan(None),
    )


# --- threats, answers and decision points


def threat_rows(
    game: analysis.Game, events: pl.DataFrame, class_of: dict[str, str]
) -> pl.DataFrame:
    """One row per threat (`reason8.analysis.army.threat_events` runs), numbered per player
    in time (``threat_index``), with its events, what was hit and by what, and the enemy
    army the team saw within `THREAT_REACH` of it when it began."""
    threats = (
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
            pl.col("frame").alias("event_frames"),
            pl.col("x").cast(pl.Float32).alias("event_x"),
            pl.col("z").cast(pl.Float32).alias("event_z"),
            pl.col("lost").alias("event_lost"),
        )
        .drop("run")
        .sort("team", "frame", "kind", maintain_order=True)
        .with_columns(pl.int_range(pl.len()).over("team").cast(pl.Int32).alias("threat_index"))
    )
    rows = {
        name: np.zeros(threats.height, dtype)
        for name, dtype in (
            ("enemy_metal", np.float32),
            ("enemy_units", np.int32),
            ("enemy_radar", np.int32),
            ("own_army_units", np.int32),
            ("own_army_metal", np.float32),
        )
    }
    for row, (team, frame, x, z) in enumerate(
        threats.select("team", "frame", "x", "z").iter_rows()
    ):
        found = threat_size(game, int(team), int(frame), x, z)
        for name, value in found.items():
            rows[name][row] = value
    by_class = [
        class_of.get(current_unit_name(name), classes.OTHER) if name else None
        for name in threats["by_def"].to_list()
    ]
    return threats.with_columns(
        pl.Series("by_class", by_class, pl.String),
        *[pl.Series(name, values) for name, values in rows.items()],
    )


#: What happened at a threat (`reason8.analysis.threat_outcomes`), as columns of the threats.
OUTCOMES = {name: f"outcome_{name}" for name in list(threat_outcomes.THREAT_SCHEMA)[7:]}
#: The state tables the outcomes read besides the events and hits.
OUTCOME_TABLES = ("game", "units", "unit_damage")
_KINDS: dict[str, pl.DataFrame] = {}


def unit_kinds(content: Path, game_version: str) -> pl.DataFrame:
    """The unit kinds and values of a game version (`reason8.evaluation.breakdown.
    kinds_table`), read once per process."""
    if game_version not in _KINDS:
        _KINDS[game_version] = breakdown.kinds_table(game_unit_defs(content, game_version))
    return _KINDS[game_version]


def with_outcomes(
    threats: pl.DataFrame,
    game: analysis.Game,
    events: pl.DataFrame,
    found: dict[str, pl.DataFrame],
    game_version: str,
    settings: dict,
    span: int,
) -> pl.DataFrame:
    """`threats` (`threat_rows`) with what happened at each (`OUTCOMES`), from the game's
    state tables `found` (`reason8.headless.tables.read_game`) up to `span`, measured as
    ``reason8 eval fights`` measures the bot's threats."""
    columns = [pl.lit(None, pl.Float64).alias(name) for name in OUTCOMES.values()]
    if threats.height == 0:
        return threats.with_columns(columns)
    kinds = unit_kinds(settings["content"], game_version)
    life_events = _lives(
        found["events"]
        .filter(pl.col("frame") <= span)
        .with_columns(pl.col("team").cast(pl.Int16), pl.col("from_team").cast(pl.Int16))
    )
    deaths = breakdown.enemy_deaths(
        life_events, found["units"], found["hits"], kinds, game.teams
    ).with_columns(pl.col("killer").cast(pl.Int64))
    format_8 = int(found["game"]["version"][0]) >= state_tables.ARMY_FORMAT
    outcomes = threat_outcomes.threat_rows(
        game,
        events,
        deaths,
        span,
        found["unit_damage"].filter(pl.col("frame") <= span) if format_8 else None,
    )
    return threats.join(
        outcomes.select(
            pl.col("team").cast(threats.schema["team"]),
            "kind",
            pl.col("first").cast(threats.schema["frame"]).alias("frame"),
            *[pl.col(name).cast(pl.Float64).alias(alias) for name, alias in OUTCOMES.items()],
        ),
        on=["team", "kind", "frame"],
        how="left",
    )


def threat_size(game: analysis.Game, team: int, frame: int, x: float, z: float) -> dict:
    """The enemy army `team`'s ally team had in sight within `THREAT_REACH` of a place at
    `frame` (its metal and count, and the enemy units on radar only there), and the team's
    own finished army within `AROUND_THREAT`."""
    ally_team = game.teams.get(team, -1)
    lives, ex, ez, los = game.visible_enemies(ally_team, frame)
    near = np.hypot(ex - x, ez - z) <= THREAT_REACH
    armed = near & los & game.is_army[lives]
    own, ox, oz = game.finished_army(team, frame)
    close = own[np.hypot(ox - x, oz - z) <= AROUND_THREAT]
    return {
        "enemy_metal": float(game.life_metal[lives[armed]].sum()),
        "enemy_units": int(armed.sum()),
        "enemy_radar": int((near & ~los).sum()),
        "own_army_units": int(close.size),
        "own_army_metal": float(game.life_metal[close].sum()),
    }


class Orders:
    """A player's steps and gestures as arrays sorted by frame, for what they did in a
    window after a moment (`Orders.answers`)."""

    def __init__(self, game: analysis.Game, steps: pl.DataFrame, gestures: pl.DataFrame):
        self.game = game
        self.steps: dict[int, dict[str, Any]] = {}
        for (team,), part in steps.sort("frame", "step_index").group_by("team"):
            self.steps[int(team)] = {
                "frame": part["frame"].to_numpy().astype(np.int64),
                "state_frame": part["state_frame"].to_numpy().astype(np.int64),
                "step_index": part["step_index"].to_numpy(),
                "by_hand": part["origin"].is_in(list(BY_HAND)).to_numpy(),
                "clicked": (part["origin"] == CLICKED).to_numpy(),
                "send": part["command"].is_in(SEND_COMMANDS).to_numpy(),
                "attack": (part["target_kind"] == "unit").to_numpy()
                & part["command"].is_in(["ATTACK", "UNIT_SET_TARGET"]).to_numpy(),
                "x": part["point_x"].fill_null(np.nan).to_numpy().astype(_FLOAT),
                "z": part["point_z"].fill_null(np.nan).to_numpy().astype(_FLOAT),
                "ux": part["army_x"].fill_null(np.nan).to_numpy().astype(_FLOAT),
                "uz": part["army_z"].fill_null(np.nan).to_numpy().astype(_FLOAT),
                "units": part["unit_ids"].to_list(),
            }
        self.gestures: dict[int, dict[str, Any]] = {}
        others = gestures.filter(pl.col("n_army") == 0)
        for (team,), part in others.sort("frame").group_by("team"):
            command = part["command"].to_numpy().astype(str)
            builders_only = (part["n_builder"] + part["n_commander"] > 0).to_numpy()
            self.gestures[int(team)] = {
                "frame": part["frame"].to_numpy().astype(np.int64),
                "by_hand": part["origin"].is_in(list(BY_HAND)).to_numpy(),
                "clicked": (part["origin"] == CLICKED).to_numpy(),
                "defence": (command == "BUILD")
                & (part["build_class"] == classes.DEFENCE).fill_null(False).to_numpy(),
                "builder_move": builders_only & (command == "MOVE"),
                "repair": command == "REPAIR",
                "x": part["point_x"].fill_null(np.nan).to_numpy().astype(_FLOAT),
                "z": part["point_z"].fill_null(np.nan).to_numpy().astype(_FLOAT),
                "ux": part["units_x"].fill_null(np.nan).to_numpy().astype(_FLOAT),
                "uz": part["units_z"].fill_null(np.nan).to_numpy().astype(_FLOAT),
            }

    def window(self, found: dict[str, Any], start: int, end: int) -> slice:
        frames = found["frame"]
        return slice(
            int(np.searchsorted(frames, start, side="right")),
            int(np.searchsorted(frames, end, side="right")),
        )

    def classify(self, team: int, start: int, end: int, x: float, z: float) -> dict:
        """The player's steps by hand in (`start`, `end`] about the place (`x`, `z`): the
        positions in the team's arrays of those that send army to it from farther away (the
        place `AWAY_MARGIN` nearer it than the units), pull army near it away, move army
        within it, attack a unit near it, and every one."""
        found = self.steps.get(team)
        if found is None:
            empty = np.zeros(0, np.int64)
            return {
                "all": empty,
                "send": empty,
                "away": empty,
                "in_place": empty,
                "attack": empty,
                "found": None,
            }
        part = self.window(found, start, end)
        index = np.arange(part.start, part.stop)
        index = index[found["by_hand"][part]]
        with np.errstate(invalid="ignore"):
            d_point = np.hypot(found["x"][index] - x, found["z"][index] - z)
            d_units = np.hypot(found["ux"][index] - x, found["uz"][index] - z)
            near = d_point <= NEAR_THREAT
            moving = found["send"][index]
            send = moving & near & (d_units > d_point + AWAY_MARGIN)
            away = moving & (d_units <= AROUND_THREAT) & (d_point > d_units + AWAY_MARGIN)
            in_place = moving & near & ~send & ~away
        return {
            "all": index,
            "send": index[send],
            "away": index[away & ~send],
            "in_place": index[in_place],
            "attack": index[found["attack"][index] & near],
            "found": found,
        }

    def answers(self, team: int, start: int, x: float, z: float) -> dict[str, Any]:
        """What `team` did in each window of `WINDOWS_S` after `start` about the place
        (module docs, ``answers``)."""
        game = self.game
        result: dict[str, Any] = {}
        last = start + WINDOWS_S[-1] * SECOND
        found = self.classify(team, start, last, x, z)
        steps = found["found"]
        others = self.gestures.get(team)
        if others is not None:
            part = self.window(others, start, last)
            frames = others["frame"][part]
            with np.errstate(invalid="ignore"):
                d_point = np.hypot(others["x"][part] - x, others["z"][part] - z)
                d_units = np.hypot(others["ux"][part] - x, others["uz"][part] - z)
            defence = others["defence"][part]
            defence_near = defence & (d_point <= NEAR_THREAT)
            moved = others["builder_move"][part] & (d_units <= AROUND_THREAT)
            builders_away = moved & (d_point > d_units + AWAY_MARGIN)
            repair_near = others["repair"][part] & (d_point <= NEAR_THREAT)
            other_by_hand = others["by_hand"][part]
            other_clicked = others["clicked"][part]
        else:
            frames = np.zeros(0, np.int64)
            defence = defence_near = moved = builders_away = repair_near = np.zeros(0, bool)
            other_by_hand = other_clicked = np.zeros(0, bool)
        send = found["send"]
        for window in WINDOWS_S:
            end = start + window * SECOND
            in_window = frames <= end
            if steps is not None:
                sent = send[steps["frame"][send] <= end]
                away = found["away"][steps["frame"][found["away"]] <= end]
                orders = found["all"][steps["frame"][found["all"]] <= end]
            else:
                sent = away = orders = np.zeros(0, np.int64)
            units: dict[int, int] = {}
            for index in sent:
                for unit in steps["units"][index]:
                    units.setdefault(unit, int(steps["state_frame"][index]))
            result[f"army_orders_{window}"] = int(orders.size)
            result[f"sent_{window}"] = bool(sent.size)
            result[f"sent_units_{window}"] = len(units)
            metal, distance = 0.0, np.nan
            if units:
                ids = np.fromiter(units, np.int64)
                at = np.fromiter(units.values(), np.int64)
                lives = game.life_at(ids, at)
                ok = lives >= 0
                metal = float(game.life_metal[lives[ok]].sum())
                if ok.any():
                    ux, uz = game.places(lives[ok], at[ok])
                    distance = float(np.median(np.hypot(ux - x, uz - z)))
            result[f"sent_metal_{window}"] = metal
            result[f"sent_from_{window}"] = distance
            result[f"pulled_away_{window}"] = bool(away.size)
            in_place = found["in_place"]
            if steps is not None:
                in_place = in_place[steps["frame"][in_place] <= end]
            result[f"in_place_{window}"] = bool(in_place.size)
            result[f"defence_{window}"] = bool((defence & in_window).any())
            result[f"defence_near_{window}"] = bool((defence_near & in_window).any())
            result[f"builders_moved_{window}"] = bool((moved & in_window).any())
            result[f"builders_away_{window}"] = bool((builders_away & in_window).any())
        # the first send, where it went, and when its units were pulled back
        result.update(first_send_step=None, first_send_s=None, send_distance=None)
        result.update(pull_back_step=None, pull_back_s=None)
        if send.size:
            first = int(send[0])
            result["first_send_step"] = int(steps["step_index"][first])
            result["first_send_s"] = float((steps["frame"][first] - start) / SECOND)
            result["send_distance"] = float(np.hypot(steps["x"][first] - x, steps["z"][first] - z))
            pulled = self.pull_back(steps, first, x, z)
            if pulled is not None:
                result["pull_back_step"] = int(steps["step_index"][pulled])
                result["pull_back_s"] = float(
                    (steps["frame"][pulled] - steps["frame"][first]) / SECOND
                )
        # the first answer: by hand, and clicked only (as the research counted)
        candidates_by_hand, candidates_clicked = [], []
        if steps is not None:
            answer = np.concatenate([send, found["away"], found["attack"]])
            for index in answer:
                candidates_by_hand.append(steps["frame"][index])
                if steps["clicked"][index]:
                    candidates_clicked.append(steps["frame"][index])
        answering = defence_near | repair_near | builders_away
        candidates_by_hand += frames[answering & other_by_hand].tolist()
        candidates_clicked += frames[answering & other_clicked].tolist()
        result["answer_s"] = (
            float((min(candidates_by_hand) - start) / SECOND) if candidates_by_hand else None
        )
        result["clicked_answer_s"] = (
            float((min(candidates_clicked) - start) / SECOND) if candidates_clicked else None
        )
        return result

    def pull_back(self, steps: dict[str, Any], first: int, x: float, z: float) -> int | None:
        """The first step by hand after `first`, within `PULL_BACK_WITHIN`, that sends at
        least half of `first`'s units farther than `NEAR_THREAT` from the place."""
        sent = set(steps["units"][first])
        if not sent:
            return None
        frame = steps["frame"][first]
        part = self.window(steps, frame, frame + PULL_BACK_WITHIN)
        for index in range(part.start, part.stop):
            if index <= first or not steps["by_hand"][index]:
                continue
            if not np.isfinite(steps["x"][index]) or not steps["send"][index]:
                continue
            if np.hypot(steps["x"][index] - x, steps["z"][index] - z) <= NEAR_THREAT:
                continue
            if len(sent & set(steps["units"][index])) * 2 >= len(sent):
                return index
        return None


def decision_frames(start: int, last_event: int, span: int) -> list[int]:
    """The frames a model decides at while a threat is open: from its first event, every
    `DECISION_STEP` until `OPEN_AFTER` after its last event and at most `OPEN_LONGEST` after
    its first, with a whole `DECISION_STEP` after each before `span`."""
    end = min(last_event + OPEN_AFTER, start + OPEN_LONGEST, span - DECISION_STEP)
    return list(range(start, end + 1, DECISION_STEP))


def decision_label(orders: Orders, team: int, frame: int, x: float, z: float) -> tuple:
    """What the player did by hand in the `DECISION_STEP` after `frame` about the place:
    the first step that sends army to it from farther away (`SEND`), else the first that
    pulls army near it away (`PULL_BACK`), else the first that moves army within it
    (`IN_PLACE`), else the first other army step (`OTHER`), else `NONE`; and the index of
    that step."""
    found = orders.classify(team, frame, frame + DECISION_STEP, x, z)
    steps = found["found"]
    labelled = (
        (SEND, found["send"]),
        (PULL_BACK, found["away"]),
        (IN_PLACE, found["in_place"]),
        (OTHER, found["all"]),
    )
    for answer, index in labelled:
        if index.size:
            return answer, int(steps["step_index"][index[0]])
    return NONE, None


def decision_rows(
    game: analysis.Game,
    threats: pl.DataFrame,
    answers: pl.DataFrame,
    orders: Orders,
    span: int,
) -> pl.DataFrame:
    """The decision points (module docs): for each threat, every `DECISION_STEP` while it is
    open (``moment`` ``threat``), and its control moment (``quiet``), with the threat as the
    team knew it then and what the player did in the step after."""
    rows: list[dict] = []
    controls = {
        (team, index): frame
        for team, index, frame in answers.filter(pl.col("moment") == "quiet")
        .select("player_slot", "threat_index", "frame")
        .iter_rows()
    }
    for threat in threats.iter_rows(named=True):
        team, index = threat["team"], threat["threat_index"]
        event_frames = np.asarray(threat["event_frames"], np.int64)
        event_x = np.asarray(threat["event_x"], _FLOAT)
        event_z = np.asarray(threat["event_z"], _FLOAT)
        moments = [
            ("threat", f) for f in decision_frames(threat["frame"], threat["last_frame"], span)
        ]
        if (team, index) in controls:
            moments.append(("quiet", controls[(team, index)]))
        for moment, frame in moments:
            if moment == "threat":
                known = int(np.searchsorted(event_frames, frame, side="right"))
                x, z = float(event_x[known - 1]), float(event_z[known - 1])
                centre_x = float(event_x[:known].mean())
                centre_z = float(event_z[:known].mean())
                since_last = (frame - event_frames[known - 1]) / SECOND
            else:
                known = 0
                x, z = threat["x"], threat["z"]
                centre_x, centre_z, since_last = x, z, None
            answer, step = decision_label(orders, team, frame, x, z)
            row = {
                "team": team,
                "threat_index": index,
                "moment": moment,
                "frame": frame,
                "kind": threat["kind"],
                "since_threat_s": (frame - threat["frame"]) / SECOND
                if moment == "threat"
                else None,
                "events_known": known,
                "since_last_event_s": since_last,
                "x": x,
                "z": z,
                "centre_x": centre_x,
                "centre_z": centre_z,
                "answer": answer,
                "answer_step": step,
            }
            row.update(threat_size(game, team, frame, x, z))
            rows.append(row)
    schema = {
        "team": pl.Int32,
        "threat_index": pl.Int32,
        "moment": pl.String,
        "frame": pl.Int32,
        "kind": pl.String,
        "since_threat_s": pl.Float32,
        "events_known": pl.Int32,
        "since_last_event_s": pl.Float32,
        "x": pl.Float32,
        "z": pl.Float32,
        "centre_x": pl.Float32,
        "centre_z": pl.Float32,
        "answer": pl.String,
        "answer_step": pl.Int32,
        "enemy_metal": pl.Float32,
        "enemy_units": pl.Int32,
        "enemy_radar": pl.Int32,
        "own_army_units": pl.Int32,
        "own_army_metal": pl.Float32,
    }
    found = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    return found.sort("team", "frame", "threat_index", "moment").with_columns(
        pl.int_range(pl.len()).over("team").cast(pl.Int32).alias("decision_index"),
        pl.max_horizontal(pl.col("frame") - 1, pl.lit(0)).cast(pl.Int32).alias("state_frame"),
    )


def open_spans(event_frames: Sequence[int]) -> list[tuple[int, int]]:
    """The stretches a threat is open, by the events known at each frame (as the library
    has it): from each event until `OPEN_AFTER` after it, at most `OPEN_LONGEST` after the
    first; overlapping stretches joined."""
    if not len(event_frames):
        return []
    limit = int(event_frames[0]) + OPEN_LONGEST
    found: list[tuple[int, int]] = []
    for frame in event_frames:
        frame = int(frame)
        if frame > limit:
            break
        end = min(frame + OPEN_AFTER, limit)
        if found and frame <= found[-1][1]:
            found[-1] = (found[-1][0], max(found[-1][1], end))
        else:
            found.append((frame, end))
    return found


def merge_places(xs: np.ndarray, zs: np.ndarray, radius: float = MERGE_RADIUS) -> np.ndarray:
    """Groups of places joined by links of at most `radius` (single linkage), numbered from
    0 in the order of their first member."""
    count = len(xs)
    group = np.arange(count)
    for first in range(count):
        for second in range(first + 1, count):
            if np.hypot(xs[first] - xs[second], zs[first] - zs[second]) <= radius:
                old, new = max(group[first], group[second]), min(group[first], group[second])
                group[group == old] = new
    _, numbered = np.unique(group, return_inverse=True)
    order = {}
    for value in numbered.tolist():
        order.setdefault(value, len(order))
    return np.array([order[value] for value in numbered.tolist()], np.int32)


def step_relation(found: dict[str, Any], index: int, places: np.ndarray) -> tuple[str | None, int]:
    """How the step at `index` of a team's arrays (`Orders.steps`) answers the threats at
    `places` (threats, 2): it sends army to one from farther away (the nearest such to its
    point), else pulls army near one away, else moves army within one; or none."""
    if not found["send"][index] or not np.isfinite(found["x"][index]) or not len(places):
        return None, -1
    with np.errstate(invalid="ignore"):
        to_point = np.hypot(places[:, 0] - found["x"][index], places[:, 1] - found["z"][index])
        to_units = np.hypot(places[:, 0] - found["ux"][index], places[:, 1] - found["uz"][index])
        near = to_point <= NEAR_THREAT
        send = near & (to_units > to_point + AWAY_MARGIN)
        away = (to_units <= AROUND_THREAT) & (to_point > to_units + AWAY_MARGIN)
        in_place = near & ~send & ~away
    for answer, chosen, distance in (
        (SEND, send, to_point),
        (PULL_BACK, away & ~send, to_units),
        (IN_PLACE, in_place, to_point),
    ):
        if chosen.any():
            return answer, int(np.argmin(np.where(chosen, distance, np.inf)))
    return None, -1


def threat_triggers(rows: Sequence[dict], spans: dict[int, list]) -> list[int]:
    """The frames at which a team's threats make it decide (module docs, ``moments``):
    when one opens, and at a new event of an open one that tells more than that it goes
    on: enemy army sighted, or a unit or structure lost."""
    found = {start for stretches in spans.values() for start, _ in stretches}
    for row in rows:
        limit = row["event_frames"][0] + OPEN_LONGEST
        lost = row.get("event_lost") or [False] * len(row["event_frames"])
        for frame, was_lost in zip(row["event_frames"], lost, strict=True):
            if frame <= limit and (row["kind"] == "sighted" or was_lost):
                found.add(int(frame))
    return sorted(found)


def _team_events(events: pl.DataFrame | None, team: int) -> tuple[np.ndarray, np.ndarray]:
    """The frames and units of a team's events, by frame."""
    if events is None or events.height == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    mine = events.filter(pl.col("team") == team).sort("frame")
    return mine["frame"].to_numpy().astype(np.int64), mine["unit_id"].to_numpy().astype(np.int64)


def _after(frames: Sequence[int], frame: int) -> int | None:
    """The first of sorted `frames` after `frame`."""
    position = int(np.searchsorted(np.asarray(frames, np.int64), frame, side="right"))
    return int(frames[position]) if position < len(frames) else None


def group_frames(
    units: Sequence[int],
    given: int,
    idle: tuple[np.ndarray, np.ndarray],
    losses: tuple[np.ndarray, np.ndarray],
) -> list[int]:
    """The events of the answering group of `units` given an order at the frame `given`,
    within `GROUP_EVENTS_WITHIN`: the first time one of them went idle (as units do when
    they arrive), and every loss of one of them."""
    found = []
    for (frames, unit_ids), first_only in ((idle, True), (losses, False)):
        keep = (frames > given) & (frames <= given + GROUP_EVENTS_WITHIN)
        keep &= np.isin(unit_ids, list(units))
        hits = frames[keep].tolist()
        found += hits[:1] if first_only else hits
    return sorted(found)


def moment_rows(
    game: analysis.Game,
    threats: pl.DataFrame,
    orders: Orders,
    span: int,
    idle_events: pl.DataFrame | None = None,
    lost_events: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """The moments a team decides at, the threats open at each (merged), and the answers
    the player gave in each (module docs: ``moments``, ``moment_threats``,
    ``moment_answers``). `idle_events` and `lost_events` (``team``, ``frame``,
    ``unit_id``) are when the team's units went idle and were lost, for the answering
    groups' events."""
    moments: list[dict] = []
    open_rows: list[dict] = []
    answer_rows: list[dict] = []
    for (team,), mine in threats.sort("frame").group_by("team", maintain_order=True):
        team = int(team)
        mine_rows = mine.to_dicts()
        spans = {row["threat_index"]: open_spans(row["event_frames"]) for row in mine_rows}
        every = [stretch for stretches in spans.values() for stretch in stretches]
        found = orders.steps.get(team)
        statics = threat_triggers(mine_rows, spans)
        idle = _team_events(idle_events, team)
        losses = _team_events(lost_events, team)
        group_events: list[int] = []

        frame = statics[0] if statics else None
        while frame is not None and frame <= span - DECISION_STEP:
            if not any(start <= frame <= end for start, end in every):
                frame = _after(statics, frame)
                continue
            # the next moment: the next trigger, no sooner than MOMENT_GAP, else 5 s on
            later = [_after(statics, frame), _after(group_events, frame)]
            trigger = min((value for value in later if value is not None), default=None)
            until = frame + DECISION_STEP
            if trigger is not None:
                until = min(until, max(trigger, frame + MOMENT_GAP))
            present = []
            for row in mine_rows:
                if not any(start <= frame <= end for start, end in spans[row["threat_index"]]):
                    continue
                events = np.asarray(row["event_frames"], np.int64)
                known = int(np.searchsorted(events, frame, side="right"))
                present.append((row, known))
            xs = np.array([row["event_x"][known - 1] for row, known in present], _FLOAT)
            zs = np.array([row["event_z"][known - 1] for row, known in present], _FLOAT)
            groups = merge_places(xs, zs)
            merged = []
            for group in range(int(groups.max()) + 1 if groups.size else 0):
                members = [present[k] for k in np.nonzero(groups == group)[0]]
                latest = max(
                    members,
                    key=lambda item: (
                        item[0]["event_frames"][item[1] - 1],
                        item[0]["threat_index"],
                    ),
                )
                row, known = latest
                x, z = float(row["event_x"][known - 1]), float(row["event_z"][known - 1])
                merged.append((members, x, z))
            # the most recent first: a model keeps the first `MAX_THREATS`
            merged.sort(key=lambda item: -max(r["event_frames"][k - 1] for r, k in item[0]))
            places = np.array([(x, z) for _, x, z in merged], _FLOAT).reshape(-1, 2)
            for number, (members, x, z) in enumerate(merged):
                kinds = sorted({r["kind"] for r, _ in members})
                last_event = max(r["event_frames"][k - 1] for r, k in members)
                record = {
                    "team": team,
                    "frame": frame,
                    "threat_number": number,
                    "threat_indices": [int(r["threat_index"]) for r, _ in members],
                    "kinds": kinds,
                    "x": x,
                    "z": z,
                    "first_frame": min(int(r["frame"]) for r, _ in members),
                    "since_threat_s": (frame - min(int(r["frame"]) for r, _ in members)) / SECOND,
                    "events_known": sum(k for _, k in members),
                    "since_last_event_s": (frame - last_event) / SECOND,
                }
                record.update(threat_size(game, team, frame, x, z))
                open_rows.append(record)
            given: set[int] = set()
            labelled = 0
            if found is not None and len(merged):
                window = orders.window(found, frame, frame + DECISION_STEP)
                for index in range(window.start, window.stop):
                    if found["frame"][index] > until:
                        break  # an answering group's event made the next moment sooner
                    if not found["by_hand"][index]:
                        continue
                    answer, number = step_relation(found, index, places)
                    if answer is None:
                        continue
                    units = [unit for unit in found["units"][index] if unit not in given]
                    if not units:
                        continue
                    given.update(units)
                    answer_rows.append(
                        {
                            "team": team,
                            "frame": frame,
                            "position": labelled,
                            "answer": answer,
                            "threat_number": number,
                            "step_index": int(found["step_index"][index]),
                            "step_frame": int(found["frame"][index]),
                            "unit_ids": [int(unit) for unit in units],
                        }
                    )
                    labelled += 1
                    events = group_frames(units, int(found["frame"][index]), idle, losses)
                    group_events = sorted(group_events + events)
                    sooner = _after(events, frame)
                    if sooner is not None:
                        until = min(until, max(sooner, frame + MOMENT_GAP))
            moments.append(
                {
                    "team": team,
                    "frame": frame,
                    "until_frame": until,
                    "threats_open": len(present),
                    "threats_merged": len(merged),
                    "answers": labelled,
                }
            )
            frame = until
    moment_schema = {
        "team": pl.Int32,
        "frame": pl.Int32,
        "until_frame": pl.Int32,
        "threats_open": pl.Int32,
        "threats_merged": pl.Int32,
        "answers": pl.Int32,
    }
    threat_schema = {
        "team": pl.Int32,
        "frame": pl.Int32,
        "threat_number": pl.Int32,
        "threat_indices": pl.List(pl.Int32),
        "kinds": pl.List(pl.String),
        "x": pl.Float32,
        "z": pl.Float32,
        "first_frame": pl.Int32,
        "since_threat_s": pl.Float32,
        "events_known": pl.Int32,
        "since_last_event_s": pl.Float32,
        "enemy_metal": pl.Float32,
        "enemy_units": pl.Int32,
        "enemy_radar": pl.Int32,
        "own_army_units": pl.Int32,
        "own_army_metal": pl.Float32,
    }
    answer_schema = {
        "team": pl.Int32,
        "frame": pl.Int32,
        "position": pl.Int32,
        "answer": pl.String,
        "threat_number": pl.Int32,
        "step_index": pl.Int32,
        "step_frame": pl.Int32,
        "unit_ids": pl.List(pl.Int32),
    }

    def frame_of(rows: list[dict], schema: dict) -> pl.DataFrame:
        return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)

    moment_frame = frame_of(moments, moment_schema).sort("team", "frame")
    moment_frame = moment_frame.with_columns(
        pl.int_range(pl.len()).over("team").cast(pl.Int32).alias("moment_index"),
        pl.max_horizontal(pl.col("frame") - 1, pl.lit(0)).cast(pl.Int32).alias("state_frame"),
        (
            (pl.col("frame") - pl.col("frame").shift(1).over("team"))
            .fill_null(SINCE_LAST_MOMENT_CAP)
            .clip(upper_bound=SINCE_LAST_MOMENT_CAP)
            / SECOND
        )
        .cast(pl.Float32)
        .alias("since_last_moment_s"),
    )
    index = moment_frame.select("team", "frame", "moment_index")
    return (
        moment_frame,
        frame_of(open_rows, threat_schema)
        .join(index, on=["team", "frame"])
        .sort("team", "moment_index", "threat_number"),
        frame_of(answer_rows, answer_schema)
        .join(index, on=["team", "frame"])
        .sort("team", "moment_index", "position"),
    )


def answer_rows(threats: pl.DataFrame, orders: Orders, span: int) -> pl.DataFrame:
    """For each threat with a whole last window before `span`, what the player did after it
    (``moment`` ``threat``) and after its control moment (``quiet``), about its place."""
    rows = []
    busy = {team: np.sort(part["frame"].to_numpy()) for (team,), part in threats.group_by("team")}
    for threat in threats.select("team", "threat_index", "frame", "x", "z").iter_rows(named=True):
        team, start = threat["team"], threat["frame"]
        if start + WINDOWS_S[-1] * SECOND > span:
            continue
        control = analysis.control_moment(busy[team], start, span)
        for moment, frame in (("threat", start), ("quiet", control)):
            if frame is None:
                continue
            row = {
                "player_slot": team,
                "threat_index": threat["threat_index"],
                "moment": moment,
                "frame": frame,
            }
            row.update(orders.answers(team, frame, threat["x"], threat["z"]))
            rows.append(row)
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col("player_slot").cast(pl.Int16),
        pl.col("threat_index").cast(pl.Int32),
        pl.col("frame").cast(pl.Int32),
        pl.col(pl.Float64).fill_nan(None),
    )


# --- one game


#: The columns of the steps table, in this order (module docs; docs/reference).
STEP_COLUMNS = (
    "match_id",
    "player_slot",
    "step_index",
    "split",
    "frame",
    "state_frame",
    "seq",
    "last_frame",
    "command",
    "origin",
    "shift",
    "ctrl",
    "alt",
    "repeats",
    "packets",
    "step_packets",
    "unit_ids",
    "n_army",
    "n_units",
    *[f"n_{name}" for name in analysis.GESTURE_CLASSES],
    "army_metal",
    "army_x",
    "army_z",
    "target_kind",
    "place_x",
    "place_z",
    "place_spread",
    "target_unit",
    "target_side",
    "target_class",
    "target_def",
    "target_seen",
    "point_x",
    "point_z",
    "last_point_x",
    "last_point_z",
    "relative_to",
    "enemies_visible",
    "enemy_unit",
    "enemy_in_sight",
    "enemy_distance",
    "units_enemy_distance",
    "remembered_distance",
    "hurt_unit",
    "hurt_distance",
    "hurt_age_s",
    "hurt_structure_distance",
    "own_distance",
    "ally_distance",
    "start_distance",
    "axis",
    "units_distance",
    "previous_distance",
    "batch_index",
    "batch_size",
    "in_batch",
    "queue_index",
    "group_id",
    "group_overlap",
    "group_age_s",
)


def game_tables(game_row: dict, settings: dict) -> dict[str, pl.DataFrame]:
    """The tables of one game (module docs)."""
    match_id, replay, split = game_row["match_id"], game_row["replay"], game_row["split"]
    # the policy table's span of the game: the whole game, or where its state ends
    span = int(game_row["until_frame"])
    timelines = read_timelines(settings["policy"], split, match_id)
    teams = settings["teams"].get(match_id, {})
    game = analysis.Game(
        timelines,
        teams,
        settings["unit_class"],
        settings["vocabulary"],
        settings["extractors"],
        settings["spots"].filter(pl.col("map") == game_row["map"]),
    )
    stem = decision_table.state_stem(settings["states"], replay)

    def state(table: str) -> pl.DataFrame:
        path = state_tables.table_path(stem, table)
        return pl.read_parquet(path) if path.is_file() else pl.DataFrame()

    hits, events, damage, visibility = (
        state(name) for name in ("hits", "events", "damage", "visibility")
    )
    hurt = analysis.hurt_events(game, hits, events, damage, span)
    day = date.fromisoformat(replay[:10])
    source = replay_tables.open_source(
        settings["tables"],
        since=day,
        until=day + timedelta(days=1),
        replays=[replay],
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
        log=lambda _: None,
    )
    in_span = pl.col("frame").is_null() | (pl.col("frame") <= span)
    commands = builders.command_units(
        source.scan(replay_tables.COMMANDS, [replay])
        .filter(in_span)
        .select(builders.COMMAND_COLUMNS),
        source.scan(replay_tables.SELECTIONS, [replay]).filter(in_span),
    ).collect()
    players_info = settings["players"].filter(pl.col("match_id") == match_id)
    players = sorted(t for t in teams if t in set(commands["team"].unique().to_list()))
    starts = {
        int(t): (float(x), float(z))
        for t, x, z in players_info.select("player_slot", "start_x", "start_z").iter_rows()
        if x is not None
    }
    by_ally: dict[int, list] = {}
    for team, place in starts.items():
        by_ally.setdefault(teams.get(team, -1), []).append(place)
    side = {a: tuple(np.mean(points, axis=0)) for a, points in by_ally.items()}
    enemy_side = {a: side[b] for a in side for b in side if a != b}

    gestures = resolve_targets(game, gesture_table(game, commands, span), settings["class_of"])
    steps = army_steps(gestures)
    steps = Surroundings(game, hurt, starts, enemy_side).step_columns(steps)
    steps = with_groups(with_batches(steps))
    events_found = analysis.threat_events(
        game, hurt, visibility, players, span, sighted_senses=SIGHTED_SENSES
    )
    threats = threat_rows(game, events_found, settings["class_of"])
    threats = with_outcomes(
        threats,
        game,
        events_found,
        {"events": events, "hits": hits, **{name: state(name) for name in OUTCOME_TABLES}},
        game_row["game"],
        settings,
        span,
    )
    orders = Orders(game, steps, gestures)
    answers = answer_rows(threats, orders, span)
    decisions = decision_rows(game, threats, answers, orders, span)
    idle = (
        events.filter(
            (pl.col("kind").cast(pl.String) == "idle") & (pl.col("frame") <= span)
        ).select(pl.col("team").cast(pl.Int64), pl.col("frame").cast(pl.Int64), "unit_id")
        if events.height
        else None
    )
    lost = hurt.filter(pl.col("how") == "lost").select(
        pl.col("team").cast(pl.Int64), pl.col("frame").cast(pl.Int64), "unit_id"
    )
    moments, moment_threats, moment_answers = moment_rows(game, threats, orders, span, idle, lost)

    stamp = [pl.lit(match_id, pl.Int64).alias("match_id"), pl.lit(split).alias("split")]
    slot = pl.col("team").cast(pl.Int16).alias("player_slot")
    return {
        "steps": steps.with_columns(*stamp, slot).select(STEP_COLUMNS),
        "threats": threats.with_columns(*stamp, slot).drop("team"),
        "answers": answers.with_columns(*stamp) if answers.height else answers,
        "decisions": decisions.with_columns(*stamp, slot).drop("team"),
        **{
            name: frame.with_columns(*stamp, slot).drop("team")
            for name, frame in (
                ("moments", moments),
                ("moment_threats", moment_threats),
                ("moment_answers", moment_answers),
            )
        },
        "hurt": hurt.select(
            *stamp,
            pl.col("frame").cast(pl.Int32),
            pl.col("unit_id").cast(pl.Int32),
            pl.col("team").cast(pl.Int16),
            pl.col("x").cast(pl.Float32),
            pl.col("z").cast(pl.Float32),
            pl.col("how"),
            pl.col("class"),
            pl.col("metal").cast(pl.Float32),
            pl.col("moves"),
            pl.col("by_team").cast(pl.Int16),
        ),
    }


def _order(name: str) -> tuple[str, ...]:
    """The columns the rows of table `name` are sorted by in its files."""
    return ("match_id", "frame") if name == "hurt" else ("match_id", "player_slot")


def _chunk(path: Path, games: list[dict], settings: dict) -> dict[str, Any]:
    started = time.monotonic()
    tables: dict[str, list[pl.DataFrame]] = {}
    failed = []
    for row in games:
        try:
            result = game_tables(row, settings)
        except Exception as error:  # noqa: BLE001 - one broken game must not stop a chunk
            failed.append({"match_id": row["match_id"], "error": repr(error)[:300]})
            continue
        for name, frame in result.items():
            if frame.height:
                tables.setdefault(name, []).append(frame)
    staging = path.with_name(path.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for name, frames in tables.items():
        # sorted here, a chunk at a time: the split files take the parts in pieces, and a
        # sort of a piece would not order the rows across pieces
        pl.concat(frames, how="diagonal_relaxed").sort(
            *_order(name), maintain_order=True
        ).write_parquet(staging / f"{name}.parquet")
    (staging / "failed.json").write_text(json.dumps(failed))
    staging.rename(path)
    return {"games": len(games), "failed": failed, "seconds": time.monotonic() - started}


def load_settings(data: Path, policy_dir: Path) -> dict[str, Any]:
    """What every game needs (`reason8.analysis.army.load_settings`), from `policy_dir` and
    the decision table it was built from, next to it."""
    manifest = json.loads((policy_dir / "manifest.json").read_text())
    decisions = policy_dir.parent / manifest["decision_table"]["name"]
    return {**analysis.load_settings(data, policy_dir, decisions), "content": data / "bar"}


def build(
    out_dir: Path,
    *,
    data: Path,
    policy_dir: Path,
    workers: int = WORKERS,
    games_per_chunk: int = GAMES_PER_CHUNK,
    limit: int | None = None,
    clean_games: Path | None = None,
    log=lambda message: print(message, file=sys.stderr),
) -> dict[str, Any]:
    """Build the army table for the clean games (by the clean-games table `clean_games`, by
    default `reason8.openings.clean.dataset_dir`) of the policy table `policy_dir` into
    `out_dir`; return its manifest. `workers` processes build `games_per_chunk` games each
    at a time, which bounds the memory. Chunks already written to
    ``<out_dir>.building/parts`` are kept, so a stopped build goes on where it stopped."""
    started = time.monotonic()
    classes_path = data / analysis.OUT / "unit_classes.parquet"
    games = pl.read_parquet(policy_dir / "games.parquet").sort("match_id")
    kept_games = clean.clean_match_ids(games["match_id"], resimulated=True, directory=clean_games)
    log(f"{len(kept_games)} of {games.height} games of the policy table are clean")
    games = games.filter(pl.col("match_id").is_in(list(kept_games)))
    if not classes_path.is_file():
        classes_path.parent.mkdir(parents=True, exist_ok=True)
        vocabulary = pl.read_parquet(policy_dir / "unit_types.parquet")
        classes.unit_classes(
            games["game"].unique().to_list(),
            data / "bar",
            [name for name in vocabulary["unit_def"].to_list() if not name.startswith("<")],
        ).write_parquet(classes_path)
    if limit is not None:
        games = games.group_by("split", maintain_order=True).head(limit).sort("match_id")
    settings = load_settings(data, policy_dir)
    work_dir = out_dir.with_name(out_dir.name + ".building")
    parts_dir = work_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    rows = games.to_dicts()
    chunks = [rows[i : i + games_per_chunk] for i in range(0, len(rows), games_per_chunk)]
    parts = [parts_dir / f"{chunk[0]['match_id']}-{chunk[-1]['match_id']}" for chunk in chunks]
    todo = [(part, chunk) for part, chunk in zip(parts, chunks, strict=True) if not part.is_dir()]
    log(f"{len(chunks) - len(todo)} of {len(chunks)} chunks done; {len(todo)} to go")
    done = 0
    # the work is mostly Python, one game at a time: Polars' threads in every worker would
    # only crowd the machine
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = [pool.submit(_chunk, part, chunk, settings) for part, chunk in todo]
        for future in as_completed(futures):
            result = future.result()
            done += 1
            log(
                f"{done}/{len(todo)} chunks ({result['games']} games, "
                f"{len(result['failed'])} failed, {result['seconds']:.0f} s); "
                f"{time.monotonic() - started:.0f} s in all"
            )
    failed = [item for part in parts for item in json.loads((part / "failed.json").read_text())]
    counts: dict[str, dict[str, int]] = {name: {} for name in TABLES}
    for name in TABLES:
        (work_dir / name).mkdir(exist_ok=True)
        files = [part / f"{name}.parquet" for part in parts if (part / f"{name}.parquet").is_file()]
        for split in SPLITS:
            # the parts hold games in order, a part at a time keeps the memory bounded
            counts[name][split] = decision_table.append_parts(
                files,
                work_dir / name / f"{split}.parquet",
                lambda frame, split=split: frame.filter(pl.col("split") == split),
            )
    ids = games.select("match_id")
    settings["players"].join(ids, on="match_id").write_parquet(work_dir / "players.parquet")
    games.select("match_id", "replay", "map", "split", "until_frame", "game").write_parquet(
        work_dir / "games.parquet"
    )
    pl.read_parquet(classes_path).with_columns(
        pl.col("unit_def").replace_strict(settings["class_of"], default=None).alias("class_used")
    ).with_columns(pl.coalesce("class_used", "class").alias("class")).drop(
        "class_used"
    ).write_parquet(work_dir / "unit_classes.parquet")
    policy_manifest = json.loads((policy_dir / "manifest.json").read_text())
    shutil.rmtree(parts_dir)
    sizes = {
        path.relative_to(work_dir).as_posix(): path.stat().st_size
        for path in sorted(work_dir.rglob("*.parquet"))
    }
    manifest = {
        "format": FORMAT,
        "name": out_dir.name,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": openings._code_version(),
        "policy_table": {
            "name": policy_dir.name,
            "built_at": policy_manifest.get("built_at"),
            "code": policy_manifest.get("code"),
        },
        "span_frames": policy_manifest.get("span_frames"),
        "clean_games": str(clean_games or clean.dataset_dir()),
        "settings": {
            "repeat_frames": REPEAT_FRAMES,
            "by_hand": list(BY_HAND),
            "send_commands": list(SEND_COMMANDS),
            "at": AT,
            "near_threat": NEAR_THREAT,
            "around_threat": AROUND_THREAT,
            "away_margin": AWAY_MARGIN,
            "recent_hurt_frames": RECENT_HURT,
            "remember_frames": REMEMBER,
            "group_overlap": GROUP_OVERLAP,
            "group_window_frames": GROUP_WINDOW,
            "threat_reach": THREAT_REACH,
            "windows_s": list(WINDOWS_S),
            "open_after_frames": OPEN_AFTER,
            "open_longest_frames": OPEN_LONGEST,
            "decision_step_frames": DECISION_STEP,
            "merge_radius": MERGE_RADIUS,
            "moment_gap_frames": MOMENT_GAP,
            "group_events_within_frames": GROUP_EVENTS_WITHIN,
            "sighted_senses": list(SIGHTED_SENSES),
            "pull_back_within_frames": PULL_BACK_WITHIN,
            "episode_gap_frames": analysis.EPISODE_GAP,
            "threat_kinds": list(analysis.EPISODE_KINDS),
            "answers": list(ANSWERS),
            "relative_to": list(RELATIVE),
        },
        "counts": {
            **counts,
            "games": {split: games.filter(pl.col("split") == split).height for split in SPLITS},
            "failed": len(failed),
        },
        "failed": failed[:20],
        "bytes": sizes,
        "build_seconds": round(time.monotonic() - started),
    }
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(work_dir, out_dir)
    return manifest


def dataset_dir(name: str = NAME) -> Path:
    return data_dir() / "datasets" / name


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, default=dataset_dir())
    parser.add_argument(
        "--policy", type=Path, default=policy.dataset_dir(), help="the policy table"
    )
    parser.add_argument(
        "--workers", type=int, default=WORKERS, help=f"games' chunks at once (default: {WORKERS})"
    )
    parser.add_argument(
        "--games-per-chunk",
        type=int,
        default=GAMES_PER_CHUNK,
        help=f"games a worker builds at a time (default: {GAMES_PER_CHUNK})",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N games of each split"
    )
    parser.add_argument(
        "--clean-games",
        type=Path,
        default=None,
        help="the clean-games table: only its clean games are built "
        "(default: <data dir>/datasets/clean_games)",
    )


def run(args: argparse.Namespace) -> int:
    manifest = build(
        args.out,
        data=data_dir(),
        policy_dir=args.policy,
        workers=args.workers,
        games_per_chunk=args.games_per_chunk,
        limit=args.limit,
        clean_games=args.clean_games,
    )
    print(json.dumps(manifest["counts"], indent=2))
    return 0
