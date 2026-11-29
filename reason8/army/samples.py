"""The samples the army model learns from: one per decision point of the army table.

A sample is one decision point of ``army_v1`` (`reason8.context.army`, ``decisions``): a
moment, every 5 s while a threat to the player is open and once at a quiet moment, at
which the model decides how the player answers. It holds:

the threat
    `army_loader.threat_features` (kind, age, events so far, the enemy seen and own army
    near it), whether the point is at a quiet moment, the game minute, and where the
    player's base is from the threat.
the team vector
    the team's state as the builders' policy has it (`reason8.policy.samples`): time,
    economy, the player's units by role done and being built, build power, skill, and the
    faction, map, start position and its role. It is taken from the decision table's last
    builder order of the player at or before the point (``context_v3``), with how old it
    is; the points of one player share these rows, so each chunk keeps them once.
the entities
    as the team knew them at the point (`reason8.context.army_loader`), placed relative to
    the threat's latest event, nearest to it first: the player's own army with each
    unit's current order and kept group (`MAX_ARMY`), the enemy in sight or radar
    (`MAX_ENEMIES`), own units and structures hurt in the last 30 s (`MAX_HURT`), the
    remembered enemy at its last seen place (`MAX_REMEMBERED`), and the allies' army
    (`MAX_ALLIES`).
the answer
    what the player did by hand in the next 5 s (`ANSWERS`), and for a send, pull back or
    move in place, from the step that did it: which of the own army units it went to
    (one yes or no per unit kept), where it pointed, and whether it was a move or an
    attack-move (`COMMANDS`).

The entities are stored ragged, one flat array per field and group with the offsets of
each sample's entities, since most points have far fewer entities than the limits; the
training reads them into padded arrays (`reason8.army.training`). Where the step pointed
is kept as a place relative to the threat: the network labels it with an anchor and a cell
itself (`reason8.army.network.place_labels`), so that a model trained without some
entities is labelled among the anchors it has.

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
    THREAT_KINDS,
    ArmyDataset,
    ArmyView,
    threat_features,
)
from reason8.context.entities import RADAR_BLIP
from reason8.context.table import dataset_dir as decision_table_dir
from reason8.openings.dataset import _code_version
from reason8.paths import data_dir
from reason8.policy.samples import _nearest, signed_log

FORMAT = "reason8.army-samples/1"
NAME = "army_samples_v1"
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
LIMITS = {
    "army": MAX_ARMY,
    "enemies": MAX_ENEMIES,
    "hurt": MAX_HURT,
    "remembered": MAX_REMEMBERED,
    "allies": MAX_ALLIES,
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
#: What a sample takes from the step that answered: its units, point and command.
STEP_FIELDS = ("unit_ids", "point_x", "point_z", "command")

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


def entity_fields(view: ArmyView, centre: tuple[float, float]) -> dict[str, dict[str, np.ndarray]]:
    """The entities of `view` nearest to `centre`, up to `LIMITS`, as the fields of
    `FIELDS`; with ``unit_id`` of the army, which the labels need."""
    x0, z0 = centre
    found: dict[str, dict[str, np.ndarray]] = {}
    group = view.army
    kept = _nearest(group["x"], group["z"], centre, MAX_ARMY)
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
    }
    group = view.enemies
    kept = _nearest(group["x"], group["z"], centre, MAX_ENEMIES)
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
    kept = _nearest(group["x"], group["z"], centre, MAX_HURT)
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
    kept = _nearest(group["x"], group["z"], centre, MAX_REMEMBERED)
    found["remembered"] = {
        "type": group["type"][kept].astype(np.int16),
        "dx": _clip16(group["x"][kept] - x0),
        "dz": _clip16(group["z"][kept] - z0),
        "age": _byte(group["age"][kept] / (SECOND * REMEMBERED_AGE_UNIT)),
        "flags": np.where(group["moves"][kept], MOVES, 0).astype(np.uint8),
    }
    group = view.allies
    kept = _nearest(group["x"], group["z"], centre, MAX_ALLIES)
    found["allies"] = {
        "type": group["type"][kept].astype(np.int16),
        "dx": _clip16(group["x"][kept] - x0),
        "dz": _clip16(group["z"][kept] - z0),
        "health": _health(group["health"][kept]),
    }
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


def decision_sample(
    writer: Writer,
    view: ArmyView,
    row: dict[str, Any],
    threat: np.ndarray,
    base: tuple[float, float],
    vector: tuple[int, float],
    step: dict[str, Any] | None,
) -> None:
    """Add the sample of one decision point `row` (with its `threat` features, the
    player's `base`, the index and age of its team vector, and the step that answered it)
    to `writer`."""
    centre = (float(row["x"]), float(row["z"]))
    entities = entity_fields(view, centre)
    answer = ANSWERS.index(row["answer"])
    kept_ids = entities["army"]["unit_id"]
    chosen = np.zeros(kept_ids.size, bool)
    command, has_place, place = -1, 0, (0.0, 0.0)
    truth: set = set()
    if answer in MOVING and step is not None:
        truth = set(step["unit_ids"] or [])
        chosen = np.isin(kept_ids, list(truth))
        command = int(step["command"] in ATTACK_MOVES)
        if step["point_x"] is not None and np.isfinite(step["point_x"]):
            has_place = 1
            place = (step["point_x"] - centre[0], step["point_z"] - centre[1])
    every = set(view.army["unit_id"].tolist())
    writer.add(
        entities,
        chosen,
        match_id=row["match_id"],
        player_slot=row["player_slot"],
        decision_index=row["decision_index"],
        threat_index=row["threat_index"],
        frame=row["frame"],
        moment=int(row["moment"] == "threat"),
        kind=army_kind(row["kind"]),
        answer=answer,
        threat=signed_log(threat).astype(np.float16),
        base_dx=_clip16(base[0] - centre[0]),
        base_dz=_clip16(base[1] - centre[1]),
        vector_index=vector[0],
        vector_age=vector[1],
        command=command,
        has_place=has_place,
        place_dx=_clip16(place[0]),
        place_dz=_clip16(place[1]),
        true_units=len(truth),
        army_total=len(every),
        every_jaccard=_jaccard(every, truth) if truth else np.nan,
    )


def army_kind(kind: str | None) -> int:
    return THREAT_KINDS.index(kind) if kind in THREAT_KINDS else -1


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


def chunk_samples(
    army_dir: Path,
    decision_dir: Path,
    split: str,
    match_ids: list[int],
    inputs: Inputs,
    out: Path,
) -> dict[str, Any]:
    """The samples of the games `match_ids` of `split`, written to the directory `out` as
    one NumPy file per array; their count and how long it took."""
    started = time.monotonic()
    dataset = ArmyDataset(army_dir, split, match_ids=match_ids)
    players = dataset.players.filter(pl.col("match_id").is_in(match_ids))
    bases = {
        (match_id, slot): (x, z)
        for match_id, slot, x, z in players.select(
            "match_id", "player_slot", "start_x", "start_z"
        ).iter_rows()
    }
    vectors = vector_rows(decision_dir, split, match_ids, inputs)
    decisions = (
        dataset.decision_rows.with_columns(pl.col("player_slot").cast(pl.Int32))
        .sort("match_id", "player_slot", "decision_index")
        .with_row_index("_row")
    )
    # each point's team vector: the last builder order at or before its state frame
    joined = (
        decisions.select("_row", "match_id", "player_slot", "state_frame")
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
    # only the rows the points use, numbered again
    used = joined["vector_index"].drop_nulls().unique().sort()
    vectors = vectors[used.to_numpy()]
    renumber = {int(old): new for new, old in enumerate(used.to_list())}
    vector_index = np.array(
        [renumber.get(index, -1) for index in joined["vector_index"].fill_null(-1).to_list()],
        np.int32,
    )
    vector_age = ((joined["state_frame"] - joined["vector_frame"]) / SECOND).fill_null(0).to_numpy()
    threats = threat_features(decisions)
    writer = Writer()
    for (match_id,), rows in decisions.group_by("match_id", maintain_order=True):
        game = dataset.game(match_id)
        steps = {
            (slot, index): row
            for slot, index, *row in dataset.steps(match_id)
            .select("player_slot", "step_index", *STEP_FIELDS)
            .iter_rows()
        }
        views: dict[tuple[int, int], ArmyView] = {}
        for row in rows.iter_rows(named=True):
            key = (row["state_frame"], row["player_slot"])
            if key not in views:
                views = {key: game.at(*key)}
            step = None
            if row["answer_step"] is not None:
                found = steps.get((row["player_slot"], row["answer_step"]))
                if found is not None:
                    step = dict(zip(STEP_FIELDS, found, strict=True))
            position = row["_row"]
            decision_sample(
                writer,
                views[key],
                row,
                threats[position],
                bases.get((match_id, row["player_slot"]), (np.nan, np.nan)),
                (int(vector_index[position]), float(vector_age[position])),
                step,
            )
        dataset.game.cache_clear()
    arrays = writer.arrays(FIXED_TYPES)
    arrays |= vector_arrays(vectors, inputs)
    out.mkdir(parents=True, exist_ok=True)
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", array)
    (out / "complete").write_text(f"{decisions.height}\n")
    return {"part": out.name, "samples": decisions.height, "seconds": time.monotonic() - started}


def complete(directory: Path) -> bool:
    return (directory / "complete").is_file()


def chunks(army_dir: Path, split: str, games_per_chunk: int) -> list[list[int]]:
    match_ids = sorted(
        pl.scan_parquet(army_dir / "decisions" / f"{split}.parquet")
        .select("match_id")
        .unique()
        .collect()["match_id"]
        .to_list()
    )
    return [match_ids[k : k + games_per_chunk] for k in range(0, len(match_ids), games_per_chunk)]


def parts_of(directory: Path, split: str) -> list[Path]:
    if not (directory / split).is_dir():
        return []
    return sorted(path for path in (directory / split).iterdir() if complete(path))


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
