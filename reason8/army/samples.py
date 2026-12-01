"""The samples the army model learns from: one per gesture of every moment of the army
table, and one for the "nothing more" after the last.

A team decides at a moment (`reason8.context.army`, ``moments``): while any threat to it is
open, when something happens and every 5 s otherwise. Its answer for the moment is a few
gestures, each a decision of its own (ADR 0004's action): one group of its own army units
sent to one of the open threats, pulled back from one, or moved within one; then nothing
more. The gestures of a moment are what the player did by hand about the open threats
before the next moment (``moment_answers``), in order, each with its units less those an
earlier gesture of the moment took, so no unit goes twice. A moment gives one sample per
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
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.context import army
from reason8.context.army_loader import (
    ORDER_COMMANDS,
    OTHER_ORDER,
    THREAT_FEATURES,
    THREAT_KINDS,
    ArmyDataset,
    ArmyView,
)
from reason8.context.entities import RADAR_BLIP
from reason8.context.table import dataset_dir as decision_table_dir
from reason8.openings.dataset import _code_version
from reason8.paths import data_dir
from reason8.policy.samples import signed_log

FORMAT = "reason8.army-samples/2"
NAME = "army_samples_v4"
SPLITS = ("train", "validation", "test")
GAMES_PER_CHUNK = 25
WORKERS = 6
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
HEALTH_UNKNOWN = 255
IN_SIGHT, MOVES, LOST = 1, 2, 4
#: Ages are kept in seconds (army orders, hurt events) or in 4 s (remembered enemies), up
#: to 255.
REMEMBERED_AGE_UNIT = 4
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


def _clip16(values) -> np.ndarray:
    return np.clip(np.round(np.nan_to_num(np.asarray(values, np.float64))), -32000, 32000).astype(
        np.int16
    )


def _byte(values) -> np.ndarray:
    return np.clip(np.round(np.nan_to_num(np.asarray(values, np.float64))), 0, 255).astype(np.uint8)


def _health(values: np.ndarray) -> np.ndarray:
    return np.where(np.isnan(values), HEALTH_UNKNOWN, _byte(np.nan_to_num(values) * 100)).astype(
        np.uint8
    )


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
    first."""
    squared = (
        ((x[:, None] - places[None, :, 0]) ** 2 + (z[:, None] - places[None, :, 1]) ** 2).min(1)
        if x.size
        else np.zeros(0)
    )
    if squared.size <= limit:
        return np.argsort(squared, kind="stable")
    chosen = np.argpartition(squared, limit - 1)[:limit]
    return chosen[np.argsort(squared[chosen], kind="stable")]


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
    player and state frame."""
    columns = ["match_id", "player_slot", "state_frame", *inputs.numeric, *CATEGORICAL]
    return (
        pl.scan_parquet(decision_dir / f"{split}.parquet")
        .filter(pl.col("match_id").is_in(list(match_ids)))
        .select(columns)
        .unique(["match_id", "player_slot", "state_frame"])
        .sort("match_id", "player_slot", "state_frame")
        .collect()
    )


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
    return (directory / "complete").is_file()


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
) -> dict[str, Any]:
    """The samples of the moments of the games `match_ids` of `split`, written to the
    directory `out` as one NumPy file per array; their count and how long it took."""
    started = time.monotonic()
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
    open_threats: dict[tuple, list[dict]] = {}
    for row in dataset.moment_threat_rows.sort(
        "match_id", "player_slot", "moment_index", "threat_number"
    ).iter_rows(named=True):
        key = (row["match_id"], int(row["player_slot"]), row["moment_index"])
        open_threats.setdefault(key, []).append(row)
    gestures: dict[tuple, list[dict]] = {}
    for row in dataset.moment_answer_rows.sort(
        "match_id", "player_slot", "moment_index", "position"
    ).iter_rows(named=True):
        key = (row["match_id"], int(row["player_slot"]), row["moment_index"])
        gestures.setdefault(key, []).append(row)
    writer = Writer()
    written = 0
    for (match_id,), rows in moments.group_by("match_id", maintain_order=True):
        game = dataset.game(match_id)
        steps = {
            (slot, index): (command, x, z)
            for slot, index, command, x, z in dataset.steps(match_id)
            .select("player_slot", "step_index", "command", "point_x", "point_z")
            .iter_rows()
        }
        for moment in rows.iter_rows(named=True):
            key = (match_id, moment["player_slot"], moment["moment_index"])
            threats = open_threats[key]
            kept = threats[:MAX_THREATS]
            centre = (float(kept[0]["x"]), float(kept[0]["z"]))
            near = np.array([(row["x"], row["z"]) for row in kept], np.float64)
            view = game.at(moment["state_frame"], moment["player_slot"])
            entities = entity_fields(view, centre, near)
            entities["threats"] = threat_fields(threats, centre)
            answers = []
            if key in gestures:
                for gesture in gestures[key]:
                    command, x, z = steps.get(
                        (moment["player_slot"], gesture["step_index"]), (None, None, None)
                    )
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
        dataset.game.cache_clear()
    arrays = writer.arrays(MOMENT_TYPES)
    arrays |= vector_arrays(vectors, inputs)
    out.mkdir(parents=True, exist_ok=True)
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", array)
    (out / "complete").write_text(f"{written}\n")
    return {"part": out.name, "samples": written, "seconds": time.monotonic() - started}


def chunks(army_dir: Path, split: str, games_per_chunk: int) -> list[list[int]]:
    match_ids = sorted(
        pl.scan_parquet(army_dir / "moments" / f"{split}.parquet")
        .select("match_id")
        .unique()
        .collect()["match_id"]
        .to_list()
    )
    return [match_ids[k : k + games_per_chunk] for k in range(0, len(match_ids), games_per_chunk)]


def prepare(
    army_dir: Path,
    decision_dir: Path,
    out: Path,
    workers: int = WORKERS,
    games_per_chunk: int = GAMES_PER_CHUNK,
    splits: Sequence[str] = SPLITS,
    log=lambda message: print(message, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Write the samples of `splits` of the army table `army_dir` to `out`, with the team
    vectors of the decision table `decision_dir`, using `workers` processes; the manifest
    written next to them. Chunks already complete are kept."""
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    inputs_path = out / "inputs.json"
    if inputs_path.is_file():
        inputs = Inputs(**json.loads(inputs_path.read_text()))
    else:
        inputs = make_inputs(army_dir, decision_dir)
        inputs_path.write_text(json.dumps(inputs.to_json(), indent=1) + "\n")
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = []
        for split in splits:
            for index, match_ids in enumerate(chunks(army_dir, split, games_per_chunk)):
                part = out / split / f"part-{index:04d}"
                if complete(part):
                    continue
                futures.append(
                    pool.submit(
                        chunk_samples, army_dir, decision_dir, split, match_ids, inputs, part
                    )
                )
        log(f"{len(futures)} chunks to make")
        for future in futures:
            result = future.result()
            log(f"{result['part']}: {result['samples']} samples in {result['seconds']:.0f} s")
    manifest = {
        "format": FORMAT,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": _code_version(),
        "army_table": army_dir.name,
        "decision_table": decision_dir.name,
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
        },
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
