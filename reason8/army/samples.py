"""The samples the army model learns from: one per gesture of every moment of the army
table, and one for the "nothing more" after the last.

A team decides at a moment (`reason8.context.army`, ``moments``): while any threat to it is
open, when something happens and every 5 s otherwise. Its answer for the moment is a few
gestures, each a decision of its own (ADR 0004's action): one group of its own army units
sent to one of the open threats, pulled back from one, or moved within one; then nothing
more. The gestures of a moment are what the player did by hand about the open threats
before the next moment (``moment_answers``), in order, each with its units less those an
earlier gesture of the moment took, so no unit goes twice. The table finds a gesture at a
threat by where its order points, so some are not answers to it: those of scouts alone and
the sends whose units are ordered away at once are dropped (`passes_by`), unless every
gesture is asked for (`TARGETS`). A moment gives one sample per
gesture and one for "nothing more" after the last (or for "nothing" when the player did
nothing), up to `MAX_GESTURES`. Each sample holds:

the moment
    its features (`MOMENT_FEATURES`: gestures before this one, threats, threats open and
    seconds since the team's last moment), the game minute, and where the player's base is
    from the most recent threat, every place's origin.
the open threats
    as entities of their own (``threats``: place, kinds joined, members, age, events, the
    enemy and own army near, and whether an earlier gesture answered it; up to
    `MAX_THREATS`, the most recent first).
the team vector
    the team's state as the builders' policy has it (`reason8.policy.samples`): time,
    economy, the player's units by role done and being built, build power, skill, and the
    faction, map, start position and its role, from the decision table's last builder order
    of the player at or before the moment (``context_v4``), with how old it is.
the entities
    as the team knew them (`reason8.context.army_loader`), nearest to any open threat: the
    player's own army with each unit's current order, kept group and whether an earlier
    gesture of the moment gave it an order (that order is then its current one), the
    enemy in sight or radar, own units and structures hurt in the last 30 s, the remembered
    enemy, and the allies' army.
the label
    the gesture: its answer (`ANSWERS`: send, pull back, move in place, or nothing), the
    threat it answers (``threat_label``), which of the own army units it went to (one yes
    or no per unit kept), where it pointed, and whether it was a move or an attack-move
    (`COMMANDS`).

The entities are stored ragged, one flat array per field and group with the offsets of
each sample's entities; the training reads them into padded arrays
(`reason8.army.training`). Where the gesture pointed is kept as a place relative to the
most recent threat: the network labels it with an anchor and a cell itself
(`reason8.army.network.place_labels`).

`prepare` writes the samples of every split into a directory, one sub-directory of NumPy
files per chunk of `GAMES_PER_CHUNK` games, made by `workers` processes; a chunk that is
complete is kept, so a stopped run goes on where it stopped.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import sys
import time
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.analysis import unit_classes as classes
from reason8.army import sample_entities
from reason8.context import army, army_views_sql, views_sql
from reason8.context.army_loader import (
    CLASS_INDEX,
    ORDER_COMMANDS,
    OTHER_ORDER,
    THREAT_FEATURES,
    THREAT_KINDS,
    ArmyDataset,
    ArmyView,
)
from reason8.context.entities import RADAR_BLIP
from reason8.context.table import dataset_dir as decision_table_dir
from reason8.openings import clean
from reason8.openings.dataset import _code_version
from reason8.paths import data_dir
from reason8.policy.samples import WRITING, signed_log, write_part

FORMAT = "reason8.army-samples/3"
#: The samples of the cleaned targets; those of every gesture have `UNCLEANED` after it.
NAME = "army_samples_v6"
UNCLEANED = "_uncleaned"
SPLITS = ("train", "validation", "test")
GAMES_PER_CHUNK = 25
WORKERS = 6
#: The views of a chunk's moments come from DuckDB (`reason8.context.army_views_sql`), this
#: many games to a run of its queries, each worker with these threads and this memory.
GAMES_PER_RUN = 5
SQL_THREADS = 4
SQL_MEMORY = "2GB"
#: Where DuckDB puts what does not fit in its memory, in the samples' directory.
SQL_TEMPORARY = "duckdb-temporary"
SECOND = army.SECOND

#: The 64 own army units nearest the threat hold 93.7% of the units players send, answer
#: or pull back; every unit at the point holds 93.9% (the rest are made after it) (10
#: validation games).
MAX_ARMY = 64
MAX_ENEMIES = 32
MAX_HURT = 24
MAX_REMEMBERED = 24
MAX_ALLIES = 16
#: The threats open at a moment, joined (`reason8.context.army.merge_places`): players
#: have at most 5 (two games of each split); the most recent are kept.
MAX_THREATS = 8
LIMITS = {
    "army": MAX_ARMY,
    "enemies": MAX_ENEMIES,
    "hurt": MAX_HURT,
    "remembered": MAX_REMEMBERED,
    "allies": MAX_ALLIES,
    "threats": MAX_THREATS,
}
GROUPS = tuple(LIMITS)
#: The fields of each group, with their types.
FIELDS: dict[str, dict[str, type]] = {
    "army": {
        "type": np.int16,
        "dx": np.int16,
        "dz": np.int16,
        "health": np.uint8,
        "order": np.int8,
        "order_dx": np.int16,
        "order_dz": np.int16,
        "order_age": np.uint8,
        "group": np.int8,
        "given": np.uint8,  # given an order earlier in the moment (`moment_samples`)
    },
    "enemies": {
        "type": np.int16,
        "dx": np.int16,
        "dz": np.int16,
        "health": np.uint8,
        "flags": np.uint8,
    },
    "hurt": {"class": np.int8, "dx": np.int16, "dz": np.int16, "age": np.uint8, "flags": np.uint8},
    "remembered": {
        "type": np.int16,
        "dx": np.int16,
        "dz": np.int16,
        "age": np.uint8,
        "flags": np.uint8,
    },
    "allies": {
        "type": np.int16,
        "dx": np.int16,
        "dz": np.int16,
        "health": np.uint8,
    },
    # every open threat of the moment
    "threats": {
        "dx": np.int16,
        "dz": np.int16,
        "kinds": np.uint8,  # a bit per kind of `THREAT_KINDS` among the joined threats
        "answered": np.uint8,  # answered earlier in the moment
        **{name: np.float16 for name in ("members", *THREAT_FEATURES[1 + len(THREAT_KINDS) :])},
    },
}
#: The columns of each group the samples' entities are read with: its fields, and the
#: army's unit ids, which the labels need.
ENTITY_COLUMNS = {
    group: (*(("unit_id",) if group == "army" else ()), *FIELDS[group])
    for group in sample_entities.GROUPS
}
HEALTH_UNKNOWN = 255
IN_SIGHT, MOVES, LOST = 1, 2, 4
#: Ages are kept in seconds (army orders, hurt events) or in 4 s (remembered enemies), up
#: to 255.
REMEMBERED_AGE_UNIT = 4
#: Which gestures are learned from: those left when the ones that only pass by a threat
#: are dropped (`passes_by`), or all the table has, to compare with.
TARGETS = ("clean", "all")
#: The file of a samples directory that says which of `TARGETS` it holds; a directory
#: without it was written before the cleaning and holds all.
TARGETS_FILE = "targets"
#: The file of a chunk with how many gestures it saw and how many of them it dropped.
GESTURES_FILE = "gestures"
#: The file of a chunk whose remembered structures stand where the team saw them. A chunk
#: without it has those that radar showed last off their place by radar's error.
REMEMBERED_IN_PLACE = "remembered_in_place"
#: A send's units ordered beyond this distance of the threat within this time passed by.
PASSES_WITHIN = 20 * SECOND
PASSED_BEYOND = 800.0
SCOUT_CLASS = CLASS_INDEX[classes.SCOUT]
#: Kept groups of a point, numbered by their nearest unit to the threat; more are none.
MAX_KEPT_GROUPS = 16

ANSWERS = army.ANSWERS  # send, pull back, in place, other, none
SEND, PULL_BACK, IN_PLACE, OTHER, NONE = range(len(ANSWERS))
#: The answers that move units somewhere: they have units, a place and a command.
MOVING = (SEND, PULL_BACK, IN_PLACE)
COMMANDS = ("move", "attack-move")
ATTACK_MOVES = ("FIGHT", "PATROL", "ATTACK", "AREA_ATTACK")

#: The team's state from the decision table, as the builders' policy has it.
ECONOMY = (
    "time_s",
    "metal",
    "metal_storage",
    "metal_income",
    "metal_expense",
    "energy",
    "energy_storage",
    "energy_income",
    "energy_expense",
)
BUILD_POWER = (
    "team_build_power",
    "team_build_power_commander",
    "team_build_power_factory",
    "team_build_power_construction",
    "team_build_power_tower",
    "team_build_power_other",
)
CATEGORICAL = ("faction", "map", "position", "role")


def cache_dir(name: str = NAME) -> Path:
    return data_dir() / "cache" / name


def name_of(targets: str) -> str:
    """The name of the samples of `targets` (`TARGETS`): never one directory for both."""
    return NAME if targets == TARGETS[0] else NAME + UNCLEANED


def targets_of(directory: Path) -> str | None:
    """Which of `TARGETS` the samples in `directory` hold; None when it has none yet."""
    marker = directory / TARGETS_FILE
    if marker.is_file():
        return marker.read_text().strip()
    return TARGETS[1] if (directory / "inputs.json").is_file() else None


@dataclass
class Inputs:
    """What the samples encode: the vector's columns and categories, the unit types."""

    numeric: list[str]
    categorical: dict[str, list[str]]
    unit_types: list[str]
    type_class: list[int]  # the class of each unit type, `army_loader.CLASS_INDEX`
    radar_type: int  # the type of an enemy on radar only

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)


def make_inputs(army_dir: Path, decision_dir: Path) -> Inputs:
    schema = pl.read_parquet_schema(decision_dir / "validation.parquet")
    own = [name for name in schema if name.startswith("own_")]
    numeric = [*ECONOMY, *own, *BUILD_POWER, "skill"]
    categories = (
        pl.scan_parquet(decision_dir / "train.parquet").select(CATEGORICAL).unique().collect()
    )
    categorical = {
        name: sorted(categories[name].drop_nulls().unique().to_list()) for name in CATEGORICAL
    }
    dataset = ArmyDataset(army_dir, "validation", match_ids=[])
    return Inputs(
        numeric=numeric,
        categorical=categorical,
        unit_types=list(dataset.vocabulary),
        type_class=dataset.type_class.tolist(),
        radar_type=dataset.vocabulary.index(RADAR_BLIP)
        if RADAR_BLIP in dataset.vocabulary
        else len(dataset.vocabulary),
    )


# --- one game


def _rounded(values, low: int, high: int) -> np.ndarray:
    """`values` rounded to whole numbers from `low` to `high`, 0 where they are NaN. A
    moment calls this some twenty times on a few dozen values, where what NumPy's own
    ``nan_to_num``, ``round`` and ``clip`` do before they reach the numbers took a sixth of
    the samples' time: these are the same steps as bare element-wise calls."""
    found = np.minimum(np.maximum(np.rint(np.asarray(values, np.float64)), low), high)
    return np.where(np.isnan(found), 0.0, found)


def _clip16(values) -> np.ndarray:
    return _rounded(values, -32000, 32000).astype(np.int16)


def _byte(values) -> np.ndarray:
    return _rounded(values, 0, 255).astype(np.uint8)


def _health(values: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(values), HEALTH_UNKNOWN, _byte(values * 100)).astype(np.uint8)


def kept_groups(groups: np.ndarray) -> np.ndarray:
    """The kept groups of the units (nearest first), numbered in the order they first
    come; -1 for none or beyond `MAX_KEPT_GROUPS`."""
    found = np.full(groups.size, -1, np.int8)
    numbers: dict[int, int] = {}
    for index, group in enumerate(groups.tolist()):
        if group < 0:
            continue
        if group not in numbers:
            if len(numbers) >= MAX_KEPT_GROUPS:
                continue
            numbers[group] = len(numbers)
        found[index] = numbers[group]
    return found


def _nearest_any(x: np.ndarray, z: np.ndarray, places: np.ndarray, limit: int) -> np.ndarray:
    """The indices of the `limit` entities nearest to any of `places` (places, 2), nearest
    first; of entities as near as each other, the one that comes first in the view."""
    squared = (
        ((x[:, None] - places[None, :, 0]) ** 2 + (z[:, None] - places[None, :, 1]) ** 2).min(1)
        if x.size
        else np.zeros(0)
    )
    return np.argsort(squared, kind="stable")[:limit]


def entity_fields(
    view: ArmyView, centre: tuple[float, float], near: np.ndarray | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """The entities of `view` nearest to `centre` (or to any of the places `near`), up to
    `LIMITS`, as the fields of `FIELDS`, placed relative to `centre`; with ``unit_id`` of
    the army, which the labels need."""
    x0, z0 = centre
    places = np.array([centre], np.float64) if near is None else np.asarray(near, np.float64)

    def nearest(x: np.ndarray, z: np.ndarray, limit: int) -> np.ndarray:
        return _nearest_any(np.asarray(x, np.float64), np.asarray(z, np.float64), places, limit)

    found: dict[str, dict[str, np.ndarray]] = {}
    group = view.army
    kept = nearest(group["x"], group["z"], MAX_ARMY)
    has_order = np.isfinite(group["order_x"][kept])
    found["army"] = {
        "unit_id": group["unit_id"][kept],
        "type": group["type"][kept].astype(np.int16),
        "dx": _clip16(group["x"][kept] - x0),
        "dz": _clip16(group["z"][kept] - z0),
        "health": _health(group["health"][kept]),
        "order": group["order"][kept].astype(np.int8),
        "order_dx": np.where(has_order, _clip16(group["order_x"][kept] - x0), 0).astype(np.int16),
        "order_dz": np.where(has_order, _clip16(group["order_z"][kept] - z0), 0).astype(np.int16),
        "order_age": np.where(
            group["order_age"][kept] >= 0, _byte(group["order_age"][kept] / SECOND), 255
        ).astype(np.uint8),
        "group": kept_groups(group["group"][kept]),
        "given": np.zeros(kept.size, np.uint8),
    }
    group = view.enemies
    kept = nearest(group["x"], group["z"], MAX_ENEMIES)
    found["enemies"] = {
        "type": group["type"][kept].astype(np.int16),
        "dx": _clip16(group["x"][kept] - x0),
        "dz": _clip16(group["z"][kept] - z0),
        "health": _health(group["health"][kept]),
        "flags": (
            np.where(group["in_sight"][kept], IN_SIGHT, 0)
            | np.where(group["moves"][kept], MOVES, 0)
        ).astype(np.uint8),
    }
    group = view.hurt
    kept = nearest(group["x"], group["z"], MAX_HURT)
    found["hurt"] = {
        "class": group["class"][kept].astype(np.int8),
        "dx": _clip16(group["x"][kept] - x0),
        "dz": _clip16(group["z"][kept] - z0),
        "age": _byte(group["age"][kept] / SECOND),
        "flags": (
            np.where(group["lost"][kept], LOST, 0) | np.where(group["moves"][kept], MOVES, 0)
        ).astype(np.uint8),
    }
    group = view.remembered
    kept = nearest(group["x"], group["z"], MAX_REMEMBERED)
    found["remembered"] = {
        "type": group["type"][kept].astype(np.int16),
        "dx": _clip16(group["x"][kept] - x0),
        "dz": _clip16(group["z"][kept] - z0),
        "age": _byte(group["age"][kept] / (SECOND * REMEMBERED_AGE_UNIT)),
        "flags": np.where(group["moves"][kept], MOVES, 0).astype(np.uint8),
    }
    group = view.allies
    kept = nearest(group["x"], group["z"], MAX_ALLIES)
    found["allies"] = {
        "type": group["type"][kept].astype(np.int16),
        "dx": _clip16(group["x"][kept] - x0),
        "dz": _clip16(group["z"][kept] - z0),
        "health": _health(group["health"][kept]),
    }
    found["threats"] = {name: np.zeros(0, kind) for name, kind in FIELDS["threats"].items()}
    return found


class LaterOrders:
    """A game's army steps given by hand, by player and frame: what a gesture's units were
    ordered next."""

    def __init__(self, steps: pl.DataFrame) -> None:
        self.found: dict[int, tuple[np.ndarray, list, np.ndarray, np.ndarray]] = {}
        by_hand = steps.filter(pl.col("origin").is_in(list(army.BY_HAND))).sort("frame")
        for (slot,), part in by_hand.group_by("player_slot"):
            self.found[int(slot)] = (
                part["frame"].to_numpy().astype(np.int64),
                [set(unit_ids or ()) for unit_ids in part["unit_ids"].to_list()],
                part["point_x"].fill_null(np.nan).to_numpy().astype(np.float64),
                part["point_z"].fill_null(np.nan).to_numpy().astype(np.float64),
            )

    def next_place(
        self, slot: int, frame: int, unit_ids: Sequence[int], within: int
    ) -> tuple[float, float] | None:
        """Where the next step after `frame`, within `within` frames, to at least half of
        `unit_ids` points; None without one or when it has no place."""
        if slot not in self.found or not unit_ids:
            return None
        frames, units, xs, zs = self.found[slot]
        wanted = set(unit_ids)
        first = int(np.searchsorted(frames, frame, side="right"))
        last = int(np.searchsorted(frames, frame + within, side="right"))
        for index in range(first, last):
            if 2 * len(wanted & units[index]) >= len(wanted):
                return (xs[index], zs[index]) if np.isfinite(xs[index]) else None
        return None


def passes_by(
    gesture: Mapping[str, Any],
    view: ArmyView,
    later: LaterOrders,
    slot: int,
    threat: tuple[float, float],
) -> bool:
    """Whether a gesture found at a threat by where its order points is not an answer to
    it: all its units are scouts (they scout: a player picks 27% of their scouts for an
    answer and 42% of their other army), or it is a send whose units are ordered away from
    the threat, beyond `PASSED_BEYOND`, within `PASSES_WITHIN` (13.6% of players' sends,
    a median of 1.6 s later: the units went on or the click was taken back)."""
    unit_ids = gesture["unit_ids"] or []
    if not unit_ids:
        return False
    chosen = np.isin(view.army["unit_id"], unit_ids)
    if chosen.any() and (view.army["class"][chosen] == SCOUT_CLASS).all():
        return True
    return ordered_away(gesture, later, slot, threat)


def ordered_away(
    gesture: Mapping[str, Any], later: LaterOrders, slot: int, threat: tuple[float, float]
) -> bool:
    """Whether a gesture is a send whose units are ordered away from the threat soon after
    (`passes_by`)."""
    unit_ids = gesture["unit_ids"] or []
    if not unit_ids or gesture["answer"] != ANSWERS[SEND]:
        return False
    place = later.next_place(slot, int(gesture["step_frame"]), unit_ids, PASSES_WITHIN)
    if place is None:
        return False
    return bool(np.hypot(place[0] - threat[0], place[1] - threat[1]) > PASSED_BEYOND)


def _jaccard(picked: set, truth: set) -> float:
    union = len(picked | truth)
    return len(picked & truth) / union if union else 1.0


class Writer:
    """The arrays of a chunk's samples, filled one sample at a time."""

    def __init__(self) -> None:
        self.fixed: dict[str, list] = {}
        self.ragged: dict[str, dict[str, list[np.ndarray]]] = {
            group: {name: [] for name in FIELDS[group]} for group in GROUPS
        }
        self.counts: dict[str, list[int]] = {group: [] for group in GROUPS}
        self.chosen: list[np.ndarray] = []

    def add(self, entities: dict[str, dict[str, np.ndarray]], chosen: np.ndarray, **fixed) -> None:
        for group in GROUPS:
            fields = entities[group]
            for name in FIELDS[group]:
                self.ragged[group][name].append(fields[name])
            self.counts[group].append(int(fields["dx"].size))
        self.chosen.append(chosen.astype(np.uint8))
        for name, value in fixed.items():
            self.fixed.setdefault(name, []).append(value)

    def compact(self) -> None:
        """Join what was added so far into one array per field. A sample adds some forty
        arrays of a few dozen values, each several times the size of its values in memory:
        joined after every game, a chunk holds its samples at about their size on disk."""
        for fields in self.ragged.values():
            for name, parts in fields.items():
                if len(parts) > 1:
                    fields[name] = [np.concatenate(parts)]
        if len(self.chosen) > 1:
            self.chosen = [np.concatenate(self.chosen)]

    def arrays(self, types: dict[str, type]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for name, values in self.fixed.items():
            found[name] = np.asarray(values, dtype=types.get(name))
        for group in GROUPS:
            counts = np.asarray(self.counts[group], np.int64)
            found[f"{group}_offset"] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
            for name, kind in FIELDS[group].items():
                parts = self.ragged[group][name]
                found[f"{group}_{name}"] = (
                    np.concatenate(parts).astype(kind) if parts else np.zeros(0, kind)
                )
        found["army_chosen"] = (
            np.concatenate(self.chosen).astype(np.uint8) if self.chosen else np.zeros(0, np.uint8)
        )
        return found


#: The fixed arrays of a sample. ``decision_index`` holds the moment's index;
#: ``threat_index``, ``moment`` and ``kind`` are constants of the layout (-1, 1, -1).
FIXED_TYPES: dict[str, type] = {
    "match_id": np.int64,
    "player_slot": np.int16,
    "decision_index": np.int32,
    "threat_index": np.int32,
    "frame": np.int32,
    "moment": np.uint8,
    "kind": np.int8,
    "answer": np.int8,
    "threat": np.float16,
    "base_dx": np.int16,
    "base_dz": np.int16,
    "vector_index": np.int32,
    "vector_age": np.float16,
    "command": np.int8,
    "has_place": np.uint8,
    "place_dx": np.int16,
    "place_dz": np.int16,
    "true_units": np.int16,
    "army_total": np.int16,
    "every_jaccard": np.float32,
}


def vector_rows(
    decision_dir: Path, split: str, match_ids: Sequence[int], inputs: Inputs
) -> pl.DataFrame:
    """The team's state at every builder order of the players of `match_ids`, one row per
    player and state frame. The table has a row per builder order, about six of them with
    the same state, and hundreds of columns: a game is read at a time, first the players
    and frames of its orders alone, then the columns of one order of each state, so that a
    process never holds every order of a game, or of a chunk of them, at that width."""
    keys = ["match_id", "player_slot", "state_frame"]
    columns = [*keys, *inputs.numeric, *CATEGORICAL]
    orders = pl.scan_parquet(decision_dir / f"{split}.parquet", row_index_name="_order")

    def states(of_games: Sequence[int]) -> pl.DataFrame:
        of_games = orders.filter(pl.col("match_id").is_in(list(of_games)))
        first = of_games.select("_order", *keys).unique(keys).collect()["_order"]
        return of_games.filter(pl.col("_order").is_in(first.implode())).select(columns).collect()

    games = [states([match_id]) for match_id in sorted(set(match_ids))]
    return pl.concat(games or [states([])]).sort(keys)


def vector_arrays(rows: pl.DataFrame, inputs: Inputs) -> dict[str, np.ndarray]:
    numeric = np.column_stack(
        [rows[name].cast(pl.Float32).fill_null(0.0).to_numpy() for name in inputs.numeric]
    )
    categorical = np.column_stack(
        [
            rows[name]
            .cast(pl.String)
            .replace_strict(
                {value: code for code, value in enumerate(values)},
                default=len(values),
                return_dtype=pl.Int16,
            )
            .to_numpy()
            for name, values in inputs.categorical.items()
        ]
    )
    return {
        "vectors_numeric": signed_log(np.nan_to_num(numeric)).astype(np.float16),
        "vectors_categorical": categorical.astype(np.int16),
    }


def complete(directory: Path) -> bool:
    return not directory.name.endswith(WRITING) and (directory / "complete").is_file()


def parts_of(directory: Path, split: str) -> list[Path]:
    if not (directory / split).is_dir():
        return []
    return sorted(path for path in (directory / split).iterdir() if complete(path))


#: Gestures of a moment learned from; players give at most 2 at 99.4% of moments and 3 at
#: 99.9% (six games): later ones are left out.
MAX_GESTURES = 3
#: The features of a moment (the fixed ``threat`` array of a sample), in this order.
MOMENT_FEATURES = ("gestures_before", "threats", "threats_open", "since_last_moment_s")
#: The features of each open threat besides its place, kinds and whether it was answered.
THREAT_NUMBERS = ("members", *THREAT_FEATURES[1 + len(THREAT_KINDS) :])
MOMENT_TYPES = FIXED_TYPES | {"threat_label": np.int8, "position": np.int8}


def threat_fields(
    threats: Sequence[dict[str, Any]], centre: tuple[float, float]
) -> dict[str, np.ndarray]:
    """The open threats of a moment (``moment_threats`` rows, most recent first) as the
    fields of the ``threats`` group, placed relative to `centre`."""
    kept = threats[:MAX_THREATS]
    kinds = [sum(1 << THREAT_KINDS.index(kind) for kind in row["kinds"]) for row in kept]

    def numbers(name: str) -> np.ndarray:
        values = np.array([row[name] or 0 for row in kept], np.float32)
        return signed_log(values).astype(np.float16)

    found = {
        "dx": _clip16([row["x"] - centre[0] for row in kept]),
        "dz": _clip16([row["z"] - centre[1] for row in kept]),
        "kinds": np.array(kinds, np.uint8),
        "answered": np.zeros(len(kept), np.uint8),
        "members": signed_log(
            np.array([len(row["threat_indices"]) for row in kept], np.float32)
        ).astype(np.float16),
    }
    for name in THREAT_NUMBERS[1:]:
        found[name] = numbers(name)
    return found


def order_index(command: str | None) -> int:
    return ORDER_COMMANDS.index(command) if command in ORDER_COMMANDS else OTHER_ORDER


def moment_samples(
    writer: Writer,
    entities: dict[str, dict[str, np.ndarray]],
    moment: dict[str, Any],
    answers: Sequence[dict[str, Any]],
    centre: tuple[float, float],
    fixed: dict[str, Any],
) -> int:
    """Add the samples of one moment (module docs) to `writer`: the gestures `answers`
    (``moment_answers`` rows with their step's ``command``, ``point_x``, ``point_z``) on
    the moment's `entities` (`entity_fields` with ``threats``); how many."""
    army_fields = entities["army"]
    kept_ids = army_fields["unit_id"]
    threat_count = entities["threats"]["dx"].size
    every = set(kept_ids.tolist())
    given = np.zeros(kept_ids.size, bool)
    answered = np.zeros(threat_count, bool)
    order = {name: army_fields[name].copy() for name in FIELDS["army"]}
    count = min(len(answers), MAX_GESTURES)
    positions = count + (1 if len(answers) < MAX_GESTURES else 0)
    for position in range(positions):
        found = {group: dict(values) for group, values in entities.items()}
        found["army"] = {
            "unit_id": kept_ids,
            **{name: values.copy() for name, values in order.items()},
        }
        found["army"]["given"] = given.astype(np.uint8)
        found["threats"] = dict(entities["threats"])
        found["threats"]["answered"] = answered.astype(np.uint8)
        chosen = np.zeros(kept_ids.size, bool)
        label = {
            "answer": NONE,
            "threat_label": -1,
            "command": -1,
            "has_place": 0,
            "place_dx": 0,
            "place_dz": 0,
            "true_units": 0,
            "every_jaccard": np.nan,
        }
        if position < count:
            gesture = answers[position]
            truth = set(gesture["unit_ids"] or [])
            chosen = np.isin(kept_ids, list(truth))
            number = int(gesture["threat_number"])
            label.update(
                answer=ANSWERS.index(gesture["answer"]),
                threat_label=number if number < threat_count else -1,
                command=int(gesture["command"] in ATTACK_MOVES),
                true_units=len(truth),
                every_jaccard=_jaccard(every - set(kept_ids[given].tolist()), truth),
            )
            point = (gesture["point_x"], gesture["point_z"])
            if point[0] is not None and np.isfinite(point[0]):
                label.update(
                    has_place=1,
                    place_dx=_clip16(point[0] - centre[0]),
                    place_dz=_clip16(point[1] - centre[1]),
                )
        moment_features = np.array(
            [position, threat_count, moment["threats_open"], moment["since_last_moment_s"]],
            np.float32,
        )
        writer.add(
            found,
            chosen,
            **fixed,
            **label,
            position=position,
            threat=signed_log(moment_features).astype(np.float16),
            army_total=len(every),
        )
        if position < count:
            # the gesture's units now have its order; they and its threat are taken
            gesture = answers[position]
            new = chosen & ~given
            order["order"][new] = order_index(gesture["command"])
            if label["has_place"]:
                order["order_dx"][new] = label["place_dx"]
                order["order_dz"][new] = label["place_dz"]
            order["order_age"][new] = 0
            given |= chosen
            if label["threat_label"] >= 0:
                answered[label["threat_label"]] = True
    return positions


def chunk_samples(
    army_dir: Path,
    decision_dir: Path,
    split: str,
    match_ids: list[int],
    inputs: Inputs,
    out: Path,
    targets: str = TARGETS[0],
    sql_threads: int = SQL_THREADS,
    sql_memory: str = SQL_MEMORY,
) -> dict[str, Any]:
    """The samples of the moments of the games `match_ids` of `split`, written to the
    directory `out` as one NumPy file per array; their count and how long it took. With
    `targets` ``"clean"`` the sends that only pass by (`passes_by`) are left out of the
    labels. What a team knew at each moment comes from DuckDB, `GAMES_PER_RUN` games at a
    time, with `sql_threads` threads and `sql_memory` of memory."""
    started = time.monotonic()
    # a directory of this chunk's own: the workers' databases must not share one
    temporary = out.parent.parent / SQL_TEMPORARY / f"{split}-{out.name}"
    temporary.mkdir(parents=True, exist_ok=True)
    connection = views_sql.connect(sql_threads, sql_memory, temporary)
    sample_entities.set_settings(
        connection, LIMITS, MAX_KEPT_GROUPS, SCOUT_CLASS, SECOND, SECOND * REMEMBERED_AGE_UNIT
    )
    dropped = seen = 0
    dataset = ArmyDataset(army_dir, split, match_ids=match_ids)
    bases = {
        (match_id, slot): (x, z)
        for match_id, slot, x, z in dataset.players.filter(pl.col("match_id").is_in(match_ids))
        .select("match_id", "player_slot", "start_x", "start_z")
        .iter_rows()
    }
    vectors = vector_rows(decision_dir, split, match_ids, inputs)
    moments = (
        dataset.moment_rows.with_columns(pl.col("player_slot").cast(pl.Int32))
        .sort("match_id", "player_slot", "moment_index")
        .with_row_index("_row")
    )
    joined = (
        moments.select("_row", "match_id", "player_slot", "state_frame")
        .sort("state_frame")
        .join_asof(
            vectors.select("match_id", "player_slot", "state_frame")
            .with_row_index("vector_index")
            .with_columns(pl.col("state_frame").alias("vector_frame"))
            .sort("state_frame"),
            on="state_frame",
            by=["match_id", "player_slot"],
            strategy="backward",
            check_sortedness=False,
        )
        .sort("_row")
    )
    used = joined["vector_index"].drop_nulls().unique().sort()
    vectors = vectors[used.to_numpy()]
    renumber = {int(old): new for new, old in enumerate(used.to_list())}
    vector_index = np.array(
        [renumber.get(index, -1) for index in joined["vector_index"].fill_null(-1).to_list()],
        np.int32,
    )
    vector_age = ((joined["state_frame"] - joined["vector_frame"]) / army.SECOND).fill_null(0)
    vector_age = vector_age.to_numpy()

    def by_moment(rows: pl.DataFrame, match_id: int, order: str) -> dict[tuple, list[dict]]:
        """The rows of one game by moment, in `order`: a game at a time, as the rows of
        a chunk as dictionaries take several times the samples made from them."""
        found: dict[tuple, list[dict]] = {}
        for row in (
            rows.filter(pl.col("match_id") == match_id)
            .sort("player_slot", "moment_index", order)
            .iter_rows(named=True)
        ):
            key = (row["match_id"], int(row["player_slot"]), row["moment_index"])
            found.setdefault(key, []).append(row)
        return found

    writer = Writer()
    written = 0
    games = moments.partition_by("match_id", maintain_order=True, as_dict=True)
    for index, ((match_id,), rows) in enumerate(games.items()):
        if index % GAMES_PER_RUN == 0:
            together = [key[0] for key in list(games)[index : index + GAMES_PER_RUN]]
            army_views_sql.load_games(connection, dataset, together)
            army_views_sql.run_queries(connection)
            sample_entities.load_moments(connection, dataset, together)
            sample_entities.run_queries(connection)
        open_threats = by_moment(dataset.moment_threat_rows, match_id, "threat_number")
        gestures = by_moment(dataset.moment_answer_rows, match_id, "position")
        game = sample_entities.GameEntities(connection, match_id, ENTITY_COLUMNS)
        game_steps = dataset.steps(match_id)
        steps = {
            (slot, index): (command, x, z)
            for slot, index, command, x, z in game_steps.select(
                "player_slot", "step_index", "command", "point_x", "point_z"
            ).iter_rows()
        }
        later = LaterOrders(game_steps) if targets == "clean" else None
        for moment in rows.iter_rows(named=True):
            key = (match_id, moment["player_slot"], moment["moment_index"])
            threats = open_threats[key]
            kept = threats[:MAX_THREATS]
            centre = (float(kept[0]["x"]), float(kept[0]["z"]))
            entities = game.at(moment["state_frame"], moment["player_slot"])
            entities["threats"] = threat_fields(threats, centre)
            answers = []
            if key in gestures:
                for gesture in gestures[key]:
                    command, x, z = steps.get(
                        (moment["player_slot"], gesture["step_index"]), (None, None, None)
                    )
                    number = int(gesture["threat_number"])
                    seen += 1
                    if later is not None:
                        place = (float(threats[number]["x"]), float(threats[number]["z"]))
                        slot = moment["player_slot"]
                        scouts = (slot, moment["moment_index"], gesture["position"]) in game.scouts
                        if scouts or ordered_away(gesture, later, slot, place):
                            dropped += 1
                            continue
                    answers.append({**gesture, "command": command, "point_x": x, "point_z": z})
            position = moment["_row"]
            base = bases.get((match_id, moment["player_slot"]), (np.nan, np.nan))
            written += moment_samples(
                writer,
                entities,
                moment,
                answers,
                centre,
                {
                    "match_id": match_id,
                    "player_slot": moment["player_slot"],
                    "decision_index": moment["moment_index"],
                    "threat_index": -1,
                    "frame": moment["frame"],
                    "moment": 1,
                    "kind": -1,
                    "base_dx": _clip16(base[0] - centre[0]),
                    "base_dz": _clip16(base[1] - centre[1]),
                    "vector_index": int(vector_index[position]),
                    "vector_age": float(vector_age[position]),
                },
            )
        writer.compact()
    connection.close()
    shutil.rmtree(temporary, ignore_errors=True)
    arrays = writer.arrays(MOMENT_TYPES)
    arrays |= vector_arrays(vectors, inputs)
    texts = {
        GESTURES_FILE: f"{seen} {dropped}\n",
        REMEMBERED_IN_PLACE: "1\n",
        "complete": f"{written}\n",
    }
    write_part(out, arrays, texts)
    return {
        "part": out.name,
        "samples": written,
        "gestures": seen,
        "dropped": dropped,
        "seconds": time.monotonic() - started,
    }


def check_remembered_places(directory: Path) -> None:
    """Never mix chunks with remembered structures off their place into a resumed build."""
    for split in SPLITS:
        for part in parts_of(directory, split):
            if not (part / REMEMBERED_IN_PLACE).is_file():
                raise ValueError(
                    f"{part} predates remembering structures where they stand. "
                    "Prepare samples in a fresh output directory."
                )


def gesture_counts(directory: Path) -> dict[str, int]:
    """How many gestures the chunks of the samples in `directory` saw at their moments and
    how many of them they dropped as passing by."""
    seen = dropped = 0
    for split in SPLITS:
        for part in parts_of(directory, split):
            if (part / GESTURES_FILE).is_file():
                counts = (part / GESTURES_FILE).read_text().split()
                seen += int(counts[0])
                dropped += int(counts[1])
    return {"seen": seen, "dropped": dropped}


def chunks(
    army_dir: Path,
    split: str,
    games_per_chunk: int,
    share: float = 1.0,
    kept_games: Collection[int] | None = None,
) -> list[list[int]]:
    """The games of a split of the army table, among `kept_games` when given, in chunks."""
    match_ids = sorted(
        pl.scan_parquet(army_dir / "moments" / f"{split}.parquet")
        .select("match_id")
        .unique()
        .collect()["match_id"]
        .to_list()
    )
    if kept_games is not None:
        match_ids = [match_id for match_id in match_ids if match_id in kept_games]
    if share < 1.0:
        kept = np.random.default_rng(0).permutation(len(match_ids))[
            : max(1, round(len(match_ids) * share))
        ]
        match_ids = sorted(match_ids[index] for index in kept.tolist())
    return [list(chunk) for chunk in batched(match_ids, games_per_chunk, strict=False)]


def prepare(
    army_dir: Path,
    decision_dir: Path,
    out: Path,
    workers: int = WORKERS,
    games_per_chunk: int = GAMES_PER_CHUNK,
    splits: Sequence[str] = SPLITS,
    log=lambda message: print(message, file=sys.stderr, flush=True),
    targets: str = TARGETS[0],
    share: float = 1.0,
    sql_threads: int = SQL_THREADS,
    sql_memory: str = SQL_MEMORY,
    clean_games: Path | None = None,
) -> dict[str, Any]:
    """Write the samples of `splits` of the army table `army_dir` to `out`, of the games that
    the clean-games table `clean_games` (by default `reason8.openings.clean.dataset_dir`)
    calls clean, with the team
    vectors of the decision table `decision_dir`, using `workers` processes; the manifest
    written next to them. Chunks already complete are kept. `targets` says which gestures
    are learned from (`TARGETS`); a directory that holds samples of the other is refused,
    so the chunks of one directory never mix the two. `share` below 1 keeps that share of
    every split's games, the same ones for every run (a trial)."""
    started = time.monotonic()
    held = targets_of(out)
    if held is not None and held != targets:
        raise SystemExit(f"{out} holds samples of the targets {held!r}, not {targets!r}")
    check_remembered_places(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / TARGETS_FILE).write_text(f"{targets}\n")
    inputs_path = out / "inputs.json"
    if inputs_path.is_file():
        inputs = Inputs(**json.loads(inputs_path.read_text()))
    else:
        inputs = make_inputs(army_dir, decision_dir)
        inputs_path.write_text(json.dumps(inputs.to_json(), indent=1) + "\n")
    # the work is mostly Python, one moment at a time: Polars' threads in every worker would
    # only crowd the machine, and each takes memory while it reads the tables
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    table_games = pl.read_parquet(army_dir / "games.parquet", columns=["match_id"])["match_id"]
    kept_games = clean.clean_match_ids(table_games, resimulated=True, directory=clean_games)
    log(f"{len(kept_games)} of {table_games.len()} games of the army table are clean")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = []
        for split in splits:
            split_chunks = chunks(army_dir, split, games_per_chunk, share, kept_games)
            for index, match_ids in enumerate(split_chunks):
                part = out / split / f"part-{index:04d}"
                if complete(part):
                    continue
                futures.append(
                    pool.submit(
                        chunk_samples,
                        army_dir,
                        decision_dir,
                        split,
                        match_ids,
                        inputs,
                        part,
                        targets,
                        sql_threads,
                        sql_memory,
                    )
                )
        log(f"{len(futures)} chunks to make")
        for future in futures:
            result = future.result()
            log(f"{result['part']}: {result['samples']} samples in {result['seconds']:.0f} s")
    shutil.rmtree(out / SQL_TEMPORARY, ignore_errors=True)
    manifest = {
        "format": FORMAT,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": _code_version(),
        "army_table": army_dir.name,
        "decision_table": decision_dir.name,
        "clean_games": {"table": str(clean_games or clean.dataset_dir()), "games": len(kept_games)},
        "inputs": inputs.to_json(),
        "settings": {
            "limits": LIMITS,
            "answers": list(ANSWERS),
            "commands": list(COMMANDS),
            "order_commands": list(ORDER_COMMANDS),
            "max_kept_groups": MAX_KEPT_GROUPS,
            "remembered_age_unit": REMEMBERED_AGE_UNIT,
            "max_gestures": MAX_GESTURES,
            "moment_features": list(MOMENT_FEATURES),
            "threat_numbers": list(THREAT_NUMBERS),
            "threat_kinds": list(THREAT_KINDS),
            "targets": targets,
            "share": share,
        },
        "gestures": gesture_counts(out),
        "samples": {
            split: sum(int((part / "complete").read_text()) for part in parts_of(out, split))
            for split in SPLITS
        },
        "bytes": sum(path.stat().st_size for path in out.rglob("*.npy")),
        "seconds": time.monotonic() - started,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def default_dirs() -> tuple[Path, Path]:
    return army.dataset_dir(), decision_table_dir()
