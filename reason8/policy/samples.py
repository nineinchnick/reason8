"""The samples the neural policy learns from: one per decision step, as fixed-size arrays.

A sample is one step of the decision table in the order view (ADR 0016: the order that
starts a step, for the builder with the most build power). It holds:

the vector
    the inputs of the definition the models share (``inputs_and_answers_v2``,
    `reason8.context.inputs_and_answers`): the order history, the builder, the time, the
    economy, the team's units and build power and skill. Numbers are kept as
    ``sign(x) * log(1 + |x|)``, categories as codes of the file's categories.
the strategy
    the player's summary from ``strategies.parquet`` (`reason8.context.strategy`): the
    first ten units of the opening and the first four factories as role indices, and which
    roles the team had at minutes 10 and 20, with whether the game reached that minute.
the entities
    as the team had them at the step's state frame (`reason8.context.entities`; made for
    all the steps of some games at once by `reason8.context.team_views_sql`), with the
    build progress of the team's and its allies' structures under construction read from
    the snapshots of the games' state tables (`game_builds`), placed
    relative to the builder: the `MAX_UNITS` units and `MAX_FEATURES` features nearest to
    it, and every metal spot of the map with who holds it.
the orders
    the orders of the batch the step starts, from it to the batch's end, at most
    `SEQUENCE` of them: each one's answer, what its target is among the entities, its
    metal spot, its anchor and grid cell and facing, where it is, and whether another
    order of the batch follows. The nearest-candidate baselines of
    docs/research/policy-table.md are computed here on the full entity set, so that the
    policy and the baselines are scored on the same orders.

A place is an anchor plus a cell: the anchor is the candidate nearest to the place (in the
larger of the two axis distances) among the builder, the previous order of the batch, the
team's and its allies' units in the set and the metal spots; the cell is one of a
`GRID` x `GRID` grid of `CELL` map units centred on the anchor. A place farther than the
grid from every anchor has no cell.

`prepare` writes the samples of every split into a directory, one sub-directory of NumPy
files per chunk of games (those `reason8.context.builder_measure.load_builder_steps`
writes).
"""

from __future__ import annotations

import bisect
import dataclasses
import hashlib
import itertools
import json
import multiprocessing
import os
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from reason8.analysis import unit_classes
from reason8.context import builders, factory_state, inputs_and_answers, team_views_sql, views_sql
from reason8.context import policy as policy_table
from reason8.context.builder_measure import HISTORY_GROUP, load_builder_steps
from reason8.context.entities import ALLY, BUILD_SCHEMA, ENEMY, FREE, OWN, TAKEN_OWN, build_rows
from reason8.context.factory_state import (
    IDLE_SAMPLE_WEIGHT,
    STAY_IDLE,
    V5_NUMERIC,
    FactoryTimeline,
    IdleCheckpoint,
    play_back_factories,
    unit_metal_costs,
)
from reason8.context.global_awareness import (
    GLOBAL_AWARENESS_NUMERIC,
    unit_awareness_traits,
    visible_enemy_types,
)
from reason8.context.inputs_and_answers import CATEGORICAL, InputsAndAnswers
from reason8.context.policy_loader import PolicyDataset
from reason8.context.rebuild_cache import (
    MARKER,
    fingerprint,
    read_record,
    record_chunk,
    stale,
    write_record,
)
from reason8.context.table import OTHER, PLAYER, RESOURCES, state_dir, state_stem
from reason8.game.unitdefs import game_unit_defs
from reason8.headless import tables as state_tables
from reason8.models.ngram import START, UNKNOWN
from reason8.openings import clean
from reason8.openings.dataset import _code_version
from reason8.openings.extract import unit_role
from reason8.paths import data_dir, file_date
from reason8.policy import looks, memory_views_sql, sample_scalars_sql
from reason8.replays import tables as replay_tables
from reason8.replays.replay import GAME_SPEED

#: The folder `prepare` writes the samples to under the data directory's cache. On top of
#: v5 its samples add what a team remembers (enemy structures it does not see now, its own
#: structures it lost, the level of the extractors on each spot), its idle builders without
#: the one a sample is for, the wreck metal it knows of, ``stay_idle`` checkpoints of idle
#: mobile builders, and whether a job is given on an area and its radius.
NAME = "policy_samples_v6"
LOOK_NAME = f"{NAME}_looks"
RECLAIM_UNIT_ANSWER = "reclaim_unit"
#: The answers whose order goes to a target, by the group of entities the target is in: a
#: unit to assist, guard, repair or, for one of the team's own buildings, reclaim; a
#: feature to reclaim or resurrect. Every other answer goes to a spot or a place.
UNIT_TARGET_ANSWERS = (builders.ASSIST, builders.REPAIR, RECLAIM_UNIT_ANSWER)
FEATURE_TARGET_ANSWERS = (builders.RECLAIM, builders.RESURRECT)
TARGET_ANSWERS = (*UNIT_TARGET_ANSWERS, *FEATURE_TARGET_ANSWERS)
FORMAT = "reason8.policy-samples/5"
MAX_UNITS = 128
#: The nearest 64 features hold 33% of the features players reclaim or resurrect, 256 hold
#: 65% (8 validation games): most features are trees and rocks, and reclaims are often
#: given far from the builder.
MAX_FEATURES = 256
MAX_SPOTS = 160  # the sample's maps have 90 to 152
SEQUENCE = 16  # orders of a batch kept, as docs/research/replay-learning.md caps them
#: A 24 x 24 grid of 32 map units reaches 86% of the places from their nearest anchor, a
#: 16 x 16 one 74% (8 validation games).
GRID = 24
CELL = 32
HALF_GRID = GRID * CELL // 2
#: Of the enemy structures the team remembers and its own it lost, the nearest to the
#: builder: a team remembers a few hundred enemy structures late in a game, most of them
#: wind turbines and walls, and loses a few dozen structures in five minutes of a raid.
MAX_REMEMBERED = 64
MAX_LOST = 32
#: Wrecks this near to one of the team's units, or to an enemy it sees or remembers, count
#: as near it: about the median radius of the areas players reclaim (604 map units on the
#: validation games).
WRECK_NEAR = 600.0
WRECK_NUMERIC = ("wreck_metal", "wreck_metal_near_own", "wreck_metal_near_enemy")
#: The radius of a job on an area as one of these bins, in map units: steps of about a
#: third, from the 10th percentile of repairs (96) to the 90th of resurrections (1,872).
RADIUS_EDGES = (100, 150, 200, 300, 400, 500, 650, 800, 1000, 1300, 1700, 2200)
RADIUS_BINS = len(RADIUS_EDGES) + 1
AREA_JOBS = ("reclaim", "repair", "resurrect")
#: An idle mobile builder's ``stay_idle`` checkpoints: the first a second after it goes
#: idle, then every 10 s while the player gives it no command in the next 10 s. Players
#: give their rezbots the next order about 6 s after a repair, so 10 s keeps a check from
#: leaving a builder much longer than a player's usual pause. One in `MOBILE_STAY_MOD` is
#: kept, by a hash, with that weight. Idle factories are looked at on the same schedule.
MOBILE_STAY_START = factory_state.IDLE_START_OFFSET
MOBILE_STAY_INTERVAL = factory_state.IDLE_INTERVAL
MOBILE_STAY_MOD = factory_state.IDLE_SUBSAMPLE_MOD
#: What a folder of samples holds: every step and ``stay_idle`` checkpoint, or only the
#: looks at idle units (`reason8.policy.looks`) of the same games, which a training reads
#: beside a folder of every step.
ALL_ROWS = "all"
LOOK_ROWS = "looks"
ROWS = (ALL_ROWS, LOOK_ROWS)
#: A look row's array: 1 when the unit is still idle at the next look, 0 when the player
#: orders it before then; `NOT_A_LOOK` in every other row.
LOOK_LEFT = "look_left"
LOOK_UNIT_ID = "look_unit_id"
LOOK_IDLE_FRAME = "look_idle_frame"
#: frames from a look to the order that ended its stretch before the next look;
#: `NOT_A_LOOK` at a look the player left the unit and in a row that is no look
LOOK_ORDERED_AFTER = "look_ordered_after"
NOT_A_LOOK = -1
#: The answer of a row that teaches no answer: a look.
NO_ANSWER = -1
OPENING = 10
FACTORIES = 4
STRATEGY_MINUTES = (10, 20)
#: Games whose samples a process makes at a time: 25 games take about 1 GB.
GAMES_PER_CHUNK = 25
#: The entities a team had at each step come from DuckDB (`reason8.context.team_views_sql`),
#: this many games to a run of its queries, each worker with these threads and this memory.
#: Running one game at a time keeps intermediate tables inside the memory limit instead of
#: spilling to disk while Parquet row-group pruning keeps load overhead small.
GAMES_PER_RUN = 1
SQL_THREADS = 4
SQL_MEMORY = "2GB"
#: Where DuckDB puts what does not fit in its memory, in the samples' directory.
SQL_TEMPORARY = "duckdb-temporary"
#: Steps of the training split after this frame (20 minutes) can be kept at a share
#: (`--late-share`): a step is 7 KB of samples, every step of the 2,991 whole games about
#: 85 GB, and a third of the training steps come after 20:00, so half of those saves about
#: 8 GB. The held-out splits keep every step, so that the scores by minute are those of all
#: steps. By default every step is kept.
LATE_FRAME = 20 * 60 * 30
LATE_SHARE = 1.0

# what an order is, for its target and for scoring
(
    PAD,
    EXTRACTOR,
    STRUCTURE,
    FACTORY,
    ASSIST_BUILD,
    GUARD,
    REPAIR,
    RECLAIM_FEATURE,
    RECLAIM_UNIT,
    RESURRECT,
    AREA_JOB,
    UNRESOLVED_JOB,
    MOBILE_STAY,
) = range(13)
ORDER_KINDS = (
    "none",
    "extractor",
    "structure",
    "factory",
    "assist (build)",
    "assist (guard)",
    "repair",
    "reclaim (feature)",
    "reclaim (unit)",
    "resurrect",
    "job on an area",
    "job, target not found",
    "leave a mobile builder idle",
)
#: Extractors that upgrade one already on the spot: their baseline is the nearest spot with
#: the team's own extractor, not the nearest free one.
UPGRADE_EXTRACTOR_MARKS = ("moho", "mexp", "shockwave")
BUILDER_KINDS = (*builders.BUILDER_KINDS, "none")

# anchors: the builder, the previous order of the batch, the units, the spots
ANCHOR_BUILDER = 0
ANCHOR_PREVIOUS = 1
ANCHOR_UNITS = 2
ANCHOR_SPOTS = ANCHOR_UNITS + MAX_UNITS
ANCHORS = ANCHOR_SPOTS + MAX_SPOTS

UNIT_PRESENT, UNIT_FINISHED, UNIT_IN_SIGHT, UNIT_MOVES = 1, 2, 4, 8
HEALTH_UNKNOWN = 255

POLICY_COLUMNS = [
    *PLAYER,
    "decision_index",
    "kind",
    "answer",
    "job",
    "job_command",
    "job_target",
    "target_unit",
    "target_feature",
    "target_resolved",
    "target_x",
    "target_z",
    "place_x",
    "place_z",
    "facing",
    "spot",
    "builder_id",
    "builder_x",
    "builder_z",
    "state_frame",
    "batch_index",
    "batch_size",
    "in_batch",
    "area_radius",
]
STEP_COLUMNS = [
    *PLAYER,
    "split",
    "step_idx",
    "decision_index",
    "unit",
    "game_version",
    "builder_unit",
    "builder_kind",
    "frame",
    "via",
    "in_opening",
    "map",
]

VECTOR_ARRAYS = ("numeric", "categorical")
ENTITY_ARRAYS = (
    "units_type",
    "units_side",
    "units_task",
    "units_dx",
    "units_dz",
    "units_health",
    "units_build",
    "units_age",
    "units_flags",
    "features_dx",
    "features_dz",
    "features_metal",
    "features_energy",
    "features_wreck",
    "features_present",
    "spots_dx",
    "spots_dz",
    "spots_metal",
    "spots_state",
)
#: Input order of the policy encoder in the native library (``ai/native/Policy.h``).
ENCODER_INPUTS = (*VECTOR_ARRAYS, *ENTITY_ARRAYS)
MEMORY_ARRAYS = (
    "remembered_type",
    "remembered_dx",
    "remembered_dz",
    "remembered_age",
    "lost_type",
    "lost_dx",
    "lost_dz",
    "lost_age",
    "spots_level",
)


def cache_dir(name: str = NAME) -> Path:
    return data_dir() / "cache" / name


def game_builds(
    policy_dir: Path, states: Path, split: str, match_ids: Sequence[int]
) -> pl.DataFrame:
    """The ``builds`` (`BUILD_SCHEMA`) of the games `match_ids` of a split of the policy
    table, from the snapshots of their state tables in `states`: those of the structures
    alone, since the snapshots hold every unit that moves too."""
    games = pl.read_parquet(policy_dir / "games.parquet", columns=["match_id", "replay"]).filter(
        pl.col("match_id").is_in(list(match_ids))
    )
    structures = (
        pl.scan_parquet(policy_dir / "timelines" / "units" / f"{split}.parquet")
        .filter(pl.col("match_id").is_in(list(match_ids)), ~pl.col("moves"))
        .select("match_id", "unit_id")
        .unique()
        .collect()
    )
    found = []
    for match_id, replay in games.iter_rows():
        path = state_tables.table_path(state_stem(states, replay), "units")
        if not path.is_file():
            raise FileNotFoundError(f"{path}: the snapshots of a game of the policy table")
        ids = structures.filter(pl.col("match_id") == match_id)["unit_id"]
        snapshots = (
            pl.scan_parquet(path)
            .select("unit_id", "frame", "health_pct", "build_pct")
            .filter(pl.col("unit_id").is_in(ids.implode()))
            .collect()
        )
        found.append(
            build_rows(snapshots)
            .with_columns(pl.lit(match_id, pl.Int64).alias("match_id"))
            .select(list(BUILD_SCHEMA))
        )
    return pl.concat(found) if found else pl.DataFrame(schema=BUILD_SCHEMA)


@dataclass
class Inputs:
    """What the samples encode and in which order: from the definition of the inputs and
    answers and the table."""

    answers: list[str]  # the definition's answers, `UNKNOWN` last
    numeric: list[str]  # vector columns kept as numbers
    categorical: dict[str, list[str]]  # vector columns kept as codes, with their categories
    roles: list[str]  # the strategy's unit roles
    unit_types: list[str]  # the entities' unit types (policy table's `unit_types`)
    masks: list[list[int]]  # the answers each builder can give; row 0 allows everything
    mask_index: dict[str, int]  # "<game>|<builder_unit>" -> row of `masks`
    extractors: list[str]
    maps: list[str]

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_json(cls, document: Mapping[str, Any]) -> Inputs:
        return cls(**document)


def make_inputs(
    definition: InputsAndAnswers, policy_dir: Path, numbered_as: Path | None = None
) -> Inputs:
    """The inputs of the `definition` and the policy table in `policy_dir`; with
    `numbered_as`, an earlier sample folder, numbered as its samples are (`extend_numbering`)."""
    found = _found_inputs(definition, policy_dir)
    if numbered_as is None:
        return found
    earlier = Inputs.from_json(json.loads((numbered_as / "manifest.json").read_text())["inputs"])
    return extend_numbering(earlier, found, str(numbered_as))


def _found_inputs(definition: InputsAndAnswers, policy_dir: Path) -> Inputs:
    answers = list(definition.answers)
    for extra in (RECLAIM_UNIT_ANSWER, STAY_IDLE):
        if extra not in answers:
            unknown_pos = answers.index(UNKNOWN) if UNKNOWN in answers else len(answers)
            answers.insert(unknown_pos, extra)
    numeric, categorical = [], {}
    for entry in definition.inputs:
        if entry.type == CATEGORICAL:
            categorical[entry.name] = list(entry.categories)
        else:
            numeric.append(entry.name)
    for name in (
        *V5_NUMERIC,
        *GLOBAL_AWARENESS_NUMERIC,
        *memory_views_sql.IDLE_SCALARS,
        *WRECK_NUMERIC,
        *memory_views_sql.LOSS_NUMERIC,
    ):
        if name not in numeric:
            numeric.append(name)
    manifest = json.loads((policy_dir / "manifest.json").read_text())
    types = pl.read_parquet(policy_dir / "unit_types.parquet").sort("type")
    index = {answer: position for position, answer in enumerate(answers)}
    masks: list[list[int]] = [list(range(len(answers)))]
    mask_index: dict[str, int] = {}
    builder_types = pl.read_parquet(policy_dir / "builder_types.parquet")
    factory_keys = set(
        builder_types.filter(pl.col("builder_kind") == builders.FACTORY)
        .select("game", "builder_unit")
        .iter_rows()
    )
    # Players reclaim their own buildings with every kind of builder that reclaims,
    # construction turrets most of all, to make room or to move on from a factory.
    reclaim_unit_keys = set(
        builder_types.filter(pl.col("builder_kind") != builders.FACTORY)
        .select("game", "builder_unit")
        .iter_rows()
    )
    stay_keys = set(
        builder_types.filter(
            pl.col("builder_kind").is_in([builders.COMMANDER, builders.CONSTRUCTION])
            | ((pl.col("builder_kind") == builders.OTHER_BUILDER) & pl.col("can_resurrect"))
        )
        .select("game", "builder_unit")
        .iter_rows()
    )
    reclaim_idx = index.get("reclaim")
    reclaim_unit_idx = index[RECLAIM_UNIT_ANSWER]
    table = builders.answers_of(builder_types).sort("game", "builder_unit")
    rows: dict[tuple[int, ...], int] = {}
    for game, unit, options in table.iter_rows():
        allowed_set = {index[option] for option in options if option in index}
        if (game, unit) in factory_keys or (game, unit) in stay_keys:
            allowed_set.add(index[STAY_IDLE])
        if (
            (game, unit) in reclaim_unit_keys
            and reclaim_idx is not None
            and reclaim_idx in allowed_set
        ):
            allowed_set.add(reclaim_unit_idx)
        allowed = (*sorted(allowed_set), index[UNKNOWN])
        if allowed not in rows:
            rows[allowed] = len(masks)
            masks.append(list(allowed))
        mask_index[f"{game}|{unit}"] = rows[allowed]
    maps = sorted(pl.read_parquet(policy_dir / "games.parquet")["map"].unique().to_list())
    return Inputs(
        answers=answers,
        numeric=numeric,
        categorical=categorical,
        roles=list(manifest["strategy"]["roles"]),
        unit_types=types["unit_def"].to_list(),
        masks=masks,
        mask_index=mask_index,
        extractors=list(manifest["extractors"]),
        maps=maps,
    )


#: How many maps a sample's `map` (int8) can number.
MAPS_HELD = np.iinfo(np.int8).max + 1
#: Numberings the definition of the inputs and answers fixes: samples of other ones cannot
#: be read together.
FIXED_NUMBERINGS = ("answers", "numeric", "categorical", "roles")
#: Numberings that grow with the games: a later build keeps the earlier entries where they
#: are and appends its own.
APPENDED_NUMBERINGS = ("unit_types", "extractors", "maps", "masks")


def extend_numbering(earlier: Inputs, found: Inputs, earlier_name: str) -> Inputs:
    """`found` numbered as `earlier`: every index of an earlier sample means what it meant,
    and what only `found` has follows. The unit types are numbered by the policy table
    (`reason8.context.policy.build_policy_table`), which has to have numbered them so."""
    for name in FIXED_NUMBERINGS:
        before, after = _ordered(getattr(earlier, name)), _ordered(getattr(found, name))
        if after != before:
            raise ValueError(
                f"cannot number these samples as {earlier_name}: its {name} differ"
                f" ({_first_difference(before, after)})"
            )
    if found.unit_types[: len(earlier.unit_types)] != earlier.unit_types:
        raise ValueError(
            f"cannot number these samples as {earlier_name}: the policy table numbers unit "
            f"types otherwise ({_first_difference(earlier.unit_types, found.unit_types)}); "
            "build it numbered as that folder"
        )
    masks = [list(allowed) for allowed in earlier.masks]
    row_of = {tuple(allowed): row for row, allowed in enumerate(masks)}
    mask_index = dict(earlier.mask_index)
    for key, found_row in sorted(found.mask_index.items()):
        allowed = tuple(found.masks[found_row])
        if allowed not in row_of:
            row_of[allowed] = len(masks)
            masks.append(list(allowed))
        if mask_index.setdefault(key, row_of[allowed]) != row_of[allowed]:
            raise ValueError(
                f"cannot number these samples as {earlier_name}: builder {key} has mask "
                f"{mask_index[key]} there, {list(allowed)} here"
            )
    maps = policy_table.appended(earlier.maps, found.maps)
    if len(maps) > MAPS_HELD:
        raise ValueError(
            f"cannot number these samples as {earlier_name}: {len(maps)} maps, and a sample "
            f"holds the index of at most {MAPS_HELD}"
        )
    return dataclasses.replace(
        found,
        extractors=policy_table.appended(earlier.extractors, found.extractors),
        maps=maps,
        masks=masks,
        mask_index=mask_index,
    )


def numbering_difference(earlier: Inputs, later: Inputs) -> str | None:
    """Why an index of a sample numbered by `earlier` can mean something else in `later`,
    or None when `later` numbers everything of `earlier` as it does."""
    for name in FIXED_NUMBERINGS:
        before, after = _ordered(getattr(earlier, name)), _ordered(getattr(later, name))
        if after != before:
            return f"its {name} differ ({_first_difference(before, after)})"
    for name in APPENDED_NUMBERINGS:
        before, after = getattr(earlier, name), getattr(later, name)
        if after[: len(before)] != before:
            return f"its {name} are numbered otherwise ({_first_difference(before, after)})"
    for key, row in sorted(earlier.mask_index.items()):
        if later.mask_index.get(key) != row:
            return f"builder {key} has mask {row} in one, {later.mask_index.get(key)} in the other"
    return None


def _ordered(numbering: Sequence | Mapping) -> list:
    # The categorical inputs are encoded in the order of their columns, which a dict's
    # equality ignores.
    return list(numbering.items()) if isinstance(numbering, Mapping) else list(numbering)


def _first_difference(earlier: Sequence, found: Sequence) -> str:
    """The first entry of two numberings that differs, for a message."""
    # the shorter one has run out where they differ
    for position, (before, after) in enumerate(itertools.zip_longest(earlier, found)):
        if before != after:
            return f"entry {position}: {before!r} against {after!r}"
    return "equal"


@lru_cache(maxsize=64)
def game_classes(content_dir: Path, game_version: str) -> pl.DataFrame:
    """The class of every unit type of a game version, by today's name."""
    return pl.DataFrame(
        unit_classes.class_rows(game_unit_defs(content_dir, game_version)),
        schema=unit_classes.SCHEMA,
    )


def whole_queue_emptied(path: Path) -> pl.DataFrame:
    """Each row of the ``queues`` table at `path` (``frame``, ``unit_id``) with whether
    the unit's whole queue is empty after it. A row is a change, and one that drops a
    finished order adds none while others may still wait."""
    queues = pl.read_parquet(
        path, columns=["replay", "frame", "unit_id", "change", "dropped", "orders"]
    )
    return queues.select(
        "frame", "unit_id", (state_tables.queue_lengths(queues) == 0).alias("empty")
    )


def signed_log(values: np.ndarray) -> np.ndarray:
    return (np.sign(values) * np.log1p(np.abs(values))).astype(np.float32)


# --- one game


def _nearest(x: np.ndarray, z: np.ndarray, centre: tuple[float, float], limit: int) -> np.ndarray:
    squared = (x - centre[0]) ** 2 + (z - centre[1]) ** 2
    if squared.size <= limit:
        return np.argsort(squared, kind="stable")
    chosen = np.argpartition(squared, limit - 1)[:limit]
    return chosen[np.argsort(squared[chosen], kind="stable")]


def _nearest_of(x, z, centre, candidates: np.ndarray) -> int:
    """The index of the candidate (a boolean mask over x, z) nearest to `centre`, or -1."""
    if not candidates.any():
        return -1
    squared = np.where(candidates, (x - centre[0]) ** 2 + (z - centre[1]) ** 2, np.inf)
    return int(np.argmin(squared))


def place_label(
    place: tuple[float, float], anchors_x: np.ndarray, anchors_z: np.ndarray, valid: np.ndarray
) -> tuple[int, int]:
    """The anchor nearest to `place` by the larger axis distance among the `valid` ones and
    the cell of the place in its grid, or (-1, -1) when no anchor's grid reaches it."""
    if not valid.any():
        return -1, -1
    distance = np.maximum(np.abs(anchors_x - place[0]), np.abs(anchors_z - place[1]))
    distance = np.where(valid, distance, np.inf)
    anchor = int(np.argmin(distance))
    if distance[anchor] >= HALF_GRID:
        return -1, -1
    column = int(np.floor((place[0] - anchors_x[anchor] + HALF_GRID) / CELL))
    row = int(np.floor((place[1] - anchors_z[anchor] + HALF_GRID) / CELL))
    column, row = min(max(column, 0), GRID - 1), min(max(row, 0), GRID - 1)
    return anchor, column * GRID + row


def cell_centre(cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The offset of a cell's centre from its anchor."""
    column, row = np.divmod(cell, GRID)
    return (column + 0.5) * CELL - HALF_GRID, (row + 0.5) * CELL - HALF_GRID


def order_kind(row: Mapping[str, Any], extractors: set[str]) -> int:
    if row["kind"] == "factory":
        return FACTORY
    if row["kind"] == "structure":
        return EXTRACTOR if row["answer"] in extractors else STRUCTURE
    if row["job_target"] == "area":
        return AREA_JOB
    if not row["target_resolved"]:
        return UNRESOLVED_JOB
    job = row["job"]
    if job == "assist":
        return GUARD if row["job_command"] == "GUARD" else ASSIST_BUILD
    if job == "repair":
        return REPAIR
    if job == "resurrect":
        return RESURRECT
    if job == "reclaim":
        return RECLAIM_FEATURE if row["target_feature"] is not None else RECLAIM_UNIT
    return UNRESOLVED_JOB


def _empty(count: int) -> dict[str, np.ndarray]:
    sequence = (count, SEQUENCE)
    return {
        "numeric": None,  # filled from the steps
        "units_type": np.zeros((count, MAX_UNITS), np.int16),
        "units_side": np.zeros((count, MAX_UNITS), np.int8),
        "units_task": np.full((count, MAX_UNITS), -1, np.int8),
        "units_dx": np.zeros((count, MAX_UNITS), np.int16),
        "units_dz": np.zeros((count, MAX_UNITS), np.int16),
        "units_health": np.full((count, MAX_UNITS), HEALTH_UNKNOWN, np.uint8),
        "units_build": np.zeros((count, MAX_UNITS), np.uint8),
        "units_age": np.zeros((count, MAX_UNITS), np.uint8),
        "units_flags": np.zeros((count, MAX_UNITS), np.uint8),
        "features_dx": np.zeros((count, MAX_FEATURES), np.int16),
        "features_dz": np.zeros((count, MAX_FEATURES), np.int16),
        "features_metal": np.zeros((count, MAX_FEATURES), np.float16),
        "features_energy": np.zeros((count, MAX_FEATURES), np.float16),
        "features_wreck": np.full((count, MAX_FEATURES), -1, np.int16),
        "features_present": np.zeros((count, MAX_FEATURES), np.uint8),
        "spots_dx": np.zeros((count, MAX_SPOTS), np.int16),
        "spots_dz": np.zeros((count, MAX_SPOTS), np.int16),
        "spots_metal": np.zeros((count, MAX_SPOTS), np.float16),
        "spots_state": np.full((count, MAX_SPOTS), -1, np.int8),
        "spots_level": np.zeros((count, MAX_SPOTS), np.int8),
        "remembered_type": np.full((count, MAX_REMEMBERED), -1, np.int16),
        "remembered_dx": np.zeros((count, MAX_REMEMBERED), np.int16),
        "remembered_dz": np.zeros((count, MAX_REMEMBERED), np.int16),
        "remembered_age": np.zeros((count, MAX_REMEMBERED), np.uint16),
        "lost_type": np.full((count, MAX_LOST), -1, np.int16),
        "lost_dx": np.zeros((count, MAX_LOST), np.int16),
        "lost_dz": np.zeros((count, MAX_LOST), np.int16),
        "lost_age": np.zeros((count, MAX_LOST), np.uint16),
        "orders_what": np.full(sequence, -1, np.int16),
        "orders_kind": np.zeros(sequence, np.int8),
        "orders_target": np.full(sequence, -1, np.int16),
        "orders_spot": np.full(sequence, -1, np.int16),
        "orders_anchor": np.full(sequence, -1, np.int16),
        "orders_cell": np.full(sequence, -1, np.int16),
        "orders_facing": np.full(sequence, -1, np.int8),
        "orders_dx": np.zeros(sequence, np.int16),
        "orders_dz": np.zeros(sequence, np.int16),
        "orders_has_place": np.zeros(sequence, np.uint8),
        "orders_stop": np.full(sequence, -1, np.int8),
        "orders_baseline": np.full(sequence, -1, np.int8),
        "orders_area": np.full(sequence, -1, np.int8),
        "orders_radius": np.full(sequence, -1, np.int8),
        "batch_size": np.zeros(count, np.int16),
        "sample_weight": np.ones(count, np.float32),
    }


def _clip16(values: np.ndarray) -> np.ndarray:
    # the element-wise calls ``np.round`` and ``np.clip`` end in, without what those do
    # first: a sample calls this six times on at most a few hundred values
    return np.minimum(np.maximum(np.rint(values), -32000), 32000).astype(np.int16)


@dataclass
class EntitySlots:
    """Which entities of a team's view the slots of a sample hold: the indices of the units
    chosen, nearest first, and each unit's, feature's and metal spot's slot by its id."""

    units: np.ndarray
    unit_slot: dict[int, int]
    feature_slot: dict[int, int]
    spot_slot: dict[int, int]
    spots: int


def entity_arrays(
    view,
    centre: tuple[float, float],
    type_moves: np.ndarray,
    arrays: dict[str, np.ndarray],
    sample: int,
) -> EntitySlots:
    """Fill the entity arrays of row `sample` of `arrays` from a team's `view`
    (`reason8.context.entities.TeamView`) around `centre`: the `MAX_UNITS` units and
    `MAX_FEATURES` features nearest to it and every metal spot."""
    units, features, spots = view.units, view.features, view.spots
    chosen_units = _nearest(units["x"], units["z"], centre, MAX_UNITS)
    count = chosen_units.size
    arrays["units_type"][sample, :count] = units["type"][chosen_units]
    arrays["units_side"][sample, :count] = units["side"][chosen_units]
    arrays["units_task"][sample, :count] = units["task"][chosen_units]
    arrays["units_dx"][sample, :count] = _clip16(units["x"][chosen_units] - centre[0])
    arrays["units_dz"][sample, :count] = _clip16(units["z"][chosen_units] - centre[1])
    health = units["health"][chosen_units]
    arrays["units_health"][sample, :count] = np.where(
        np.isnan(health), HEALTH_UNKNOWN, np.rint(health * 100)
    ).astype(np.uint8)
    arrays["units_build"][sample, :count] = np.round(
        np.clip(units["build"][chosen_units], 0, 1) * 100
    ).astype(np.uint8)
    arrays["units_age"][sample, :count] = np.clip(
        units["place_age"][chosen_units] // 2, 0, 255
    ).astype(np.uint8)
    unit_types = units["type"][chosen_units]
    moves = type_moves[np.clip(unit_types, 0, type_moves.size - 1)]
    arrays["units_flags"][sample, :count] = (
        UNIT_PRESENT
        | np.where(units["finished"][chosen_units], UNIT_FINISHED, 0)
        | np.where(units["in_sight"][chosen_units], UNIT_IN_SIGHT, 0)
        | np.where(moves, UNIT_MOVES, 0)
    ).astype(np.uint8)
    unit_slot = {int(unit): k for k, unit in enumerate(units["unit_id"][chosen_units])}

    chosen_features = _nearest(features["x"], features["z"], centre, MAX_FEATURES)
    count = chosen_features.size
    arrays["features_dx"][sample, :count] = _clip16(features["x"][chosen_features] - centre[0])
    arrays["features_dz"][sample, :count] = _clip16(features["z"][chosen_features] - centre[1])
    arrays["features_metal"][sample, :count] = features["metal"][chosen_features]
    arrays["features_energy"][sample, :count] = features["energy"][chosen_features]
    arrays["features_wreck"][sample, :count] = features["wreck_of"][chosen_features]
    arrays["features_present"][sample, :count] = 1
    feature_slot = {
        int(feature): k for k, feature in enumerate(features["feature_id"][chosen_features])
    }

    count = min(spots["x"].size, MAX_SPOTS)
    arrays["spots_dx"][sample, :count] = _clip16(spots["x"][:count] - centre[0])
    arrays["spots_dz"][sample, :count] = _clip16(spots["z"][:count] - centre[1])
    arrays["spots_metal"][sample, :count] = spots["metal"][:count]
    arrays["spots_state"][sample, :count] = spots["state"][:count]
    spot_slot = {int(spot): k for k, spot in enumerate(spots["spot"][:count])}
    return EntitySlots(chosen_units, unit_slot, feature_slot, spot_slot, count)


def memory_arrays(
    memories: memory_views_sql.Memories,
    centre: tuple[float, float],
    arrays: dict[str, np.ndarray],
    sample: int,
) -> None:
    """Fill the memory arrays of row `sample` of `arrays`: the `MAX_REMEMBERED` remembered
    enemy structures and the `MAX_LOST` lost own ones nearest to `centre`, and every metal
    spot's extractor level (in the order of the spots of `entity_arrays`)."""
    for group, rows, limit in (
        ("remembered", memories.remembered, MAX_REMEMBERED),
        ("lost", memories.lost, MAX_LOST),
    ):
        chosen = _nearest(rows["x"].astype(np.float32), rows["z"].astype(np.float32), centre, limit)
        count = chosen.size
        arrays[f"{group}_type"][sample, :count] = rows["type"][chosen]
        arrays[f"{group}_dx"][sample, :count] = _clip16(rows["x"][chosen] - centre[0])
        arrays[f"{group}_dz"][sample, :count] = _clip16(rows["z"][chosen] - centre[1])
        arrays[f"{group}_age"][sample, :count] = np.minimum(
            rows["age"][chosen] // GAME_SPEED, np.iinfo(np.uint16).max
        )
    count = min(memories.spot_levels.size, MAX_SPOTS)
    arrays["spots_level"][sample, :count] = memories.spot_levels[:count]


def wreck_metal(view, memories: memory_views_sql.Memories) -> tuple[float, float, float]:
    """The metal in the wrecks of `view` (`WRECK_NUMERIC`): all of it, in those within
    `WRECK_NEAR` of one of the team's own units, and in those within it of an enemy the
    team sees, has on radar or remembers. Every team sees every feature (BAR's
    ``featureVisibility``), so every wreck is one the team knows of."""
    features, units = view.features, view.units
    wreck = features["wreck_of"] >= 0
    metal = features["metal"][wreck].astype(np.float64)
    if metal.size == 0:
        return 0.0, 0.0, 0.0
    places = np.column_stack([features["x"][wreck], features["z"][wreck]]).astype(np.float64)
    own = units["side"] == OWN
    enemy = units["side"] == ENEMY
    enemies = np.concatenate(
        [
            np.column_stack([units["x"][enemy], units["z"][enemy]]),
            np.column_stack([memories.remembered["x"], memories.remembered["z"]]),
        ]
    ).astype(np.float64)
    return (
        float(metal.sum()),
        float(metal[_within(places, np.column_stack([units["x"][own], units["z"][own]]))].sum()),
        float(metal[_within(places, enemies)].sum()),
    )


def _within(places: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Whether each of `places` is within `WRECK_NEAR` of one of `others`."""
    if others.shape[0] == 0:
        return np.zeros(places.shape[0], bool)
    distance, _ = cKDTree(others.astype(np.float64)).query(places, k=1)
    return distance <= WRECK_NEAR


def radius_bin(radius: float) -> int:
    return bisect.bisect_right(RADIUS_EDGES, radius)


def game_samples(
    steps: pl.DataFrame,
    orders: pl.DataFrame,
    game,
    inputs: Inputs,
    type_moves: np.ndarray,
    arrays: dict[str, np.ndarray],
    offset: int,
    memories: memory_views_sql.MemoryViews | None = None,
) -> None:
    """Fill the rows `offset` onwards of `arrays` with the samples of one game's `steps`
    (sorted as stored), from its policy-table `orders` (order view), its entities and what
    its teams remember (`memories`; none without)."""
    answer_index = {answer: position for position, answer in enumerate(inputs.answers)}
    unknown = answer_index[UNKNOWN]
    extractors = set(inputs.extractors)
    orders = orders.sort("player_slot", "decision_index")
    rows = orders.to_dicts()
    position = {(row["player_slot"], row["decision_index"]): k for k, row in enumerate(rows)}
    builder_kinds = steps["builder_kind"].to_list() if "builder_kind" in steps.columns else None
    views: dict[tuple[int, int], Any] = {}
    for row_index, (slot, decision) in enumerate(
        steps.select("player_slot", "decision_index").iter_rows()
    ):
        sample = offset + row_index
        start = position.get((slot, decision))
        if start is None:
            continue
        first = rows[start]
        state_frame = first["state_frame"]
        key = (state_frame, slot)
        if key not in views:
            views = {key: game.at(*key)}  # the steps of one frame come together
        view = views[key]
        units, features, spots = view.units, view.features, view.spots
        builder_id = first["builder_id"]
        if first["builder_x"] is not None:
            centre = (float(first["builder_x"]), float(first["builder_z"]))
        else:
            own = units["side"] == OWN
            centre = (
                (float(units["x"][own].mean()), float(units["z"][own].mean()))
                if own.any()
                else (0.0, 0.0)
            )

        slots = entity_arrays(view, centre, type_moves, arrays, sample)
        if memories is not None:
            memory_arrays(memories.at(*key), centre, arrays, sample)
        chosen_units, count = slots.units, slots.spots
        unit_slot, feature_slot, spot_slot = slots.unit_slot, slots.feature_slot, slots.spot_slot

        # the anchors of a place: the builder, the previous order, friendly units, spots
        anchors_x = np.zeros(ANCHORS, np.float32)
        anchors_z = np.zeros(ANCHORS, np.float32)
        valid = np.zeros(ANCHORS, bool)
        anchors_x[ANCHOR_BUILDER], anchors_z[ANCHOR_BUILDER] = centre
        valid[ANCHOR_BUILDER] = True
        friendly = units["side"][chosen_units] <= ALLY
        anchor_units = slice(ANCHOR_UNITS, ANCHOR_UNITS + chosen_units.size)
        anchors_x[anchor_units] = units["x"][chosen_units]
        anchors_z[anchor_units] = units["z"][chosen_units]
        valid[anchor_units] = friendly
        anchor_spots = slice(ANCHOR_SPOTS, ANCHOR_SPOTS + count)
        anchors_x[anchor_spots] = spots["x"][:count]
        anchors_z[anchor_spots] = spots["z"][:count]
        valid[anchor_spots] = True

        not_builder = units["unit_id"] != (builder_id if builder_id is not None else -1)
        friendly_all = units["side"] <= ALLY
        unit_moves = type_moves[np.clip(units["type"], 0, max(type_moves.size - 1, 0))]
        own_structures = (units["side"] == OWN) & ~unit_moves & not_builder
        own_structure_ids = set(units["unit_id"][own_structures].tolist())
        can_reclaim_unit = builder_kinds is None or builder_kinds[row_index] != builders.FACTORY
        arrays["batch_size"][sample] = first["batch_size"]
        previous: tuple[float, float] | None = None
        for step in range(SEQUENCE):
            index = start + step
            if index >= len(rows):
                break
            row = rows[index]
            if step and (
                row["player_slot"] != slot
                or row["batch_index"] != first["batch_index"]
                or row["in_batch"] != first["in_batch"] + step
            ):
                break
            kind = order_kind(row, extractors)
            if kind == RECLAIM_UNIT and (
                not can_reclaim_unit
                or row["target_unit"] is None
                or int(row["target_unit"]) not in own_structure_ids
            ):
                # Enemy, ally and mobile-unit reclaims, and own structures beyond the
                # nearest units, are not an own-structure reclaim_unit; keep them on
                # "reclaim" with an unresolved target so masks and the unit head stay
                # aligned with C++ CanGive/JobTargets.
                kind = UNRESOLVED_JOB
            answer_name = RECLAIM_UNIT_ANSWER if kind == RECLAIM_UNIT else row["answer"]
            arrays["orders_what"][sample, step] = answer_index.get(answer_name, unknown)
            arrays["orders_kind"][sample, step] = kind
            arrays["orders_stop"][sample, step] = int(row["in_batch"] >= row["batch_size"] - 1)
            if row["kind"] == "job" and row["job"] in AREA_JOBS:
                on_area = row["job_target"] == "area"
                arrays["orders_area"][sample, step] = int(on_area)
                if on_area and row["area_radius"] is not None:
                    arrays["orders_radius"][sample, step] = radius_bin(float(row["area_radius"]))
            where: tuple[float, float] | None = None
            if row["kind"] == "structure" and row["place_x"] is not None:
                where = (float(row["place_x"]), float(row["place_z"]))
                if row["facing"] is not None:
                    arrays["orders_facing"][sample, step] = row["facing"]
            elif kind == AREA_JOB and row["place_x"] is not None:
                where = (float(row["place_x"]), float(row["place_z"]))
            elif row["kind"] == "job" and row["target_x"] is not None:
                where = (float(row["target_x"]), float(row["target_z"]))
            if where is not None:
                arrays["orders_dx"][sample, step] = _clip16(np.array(where[0] - centre[0]))
                arrays["orders_dz"][sample, step] = _clip16(np.array(where[1] - centre[1]))
                arrays["orders_has_place"][sample, step] = 1

            baseline = -1
            if kind == EXTRACTOR:
                if row["spot"] is not None and int(row["spot"]) in spot_slot:
                    arrays["orders_spot"][sample, step] = spot_slot[int(row["spot"])]
                upgrade = any(mark in row["answer"] for mark in UPGRADE_EXTRACTOR_MARKS)
                wanted = spots["state"] == (TAKEN_OWN if upgrade else FREE)
                found = _nearest_of(spots["x"], spots["z"], centre, wanted)
                baseline = int(
                    row["spot"] is not None and found >= 0 and spots["spot"][found] == row["spot"]
                )
            elif kind in (STRUCTURE, AREA_JOB) and where is not None:
                valid[ANCHOR_PREVIOUS] = previous is not None
                if previous is not None:
                    anchors_x[ANCHOR_PREVIOUS], anchors_z[ANCHOR_PREVIOUS] = previous
                anchor, cell = place_label(where, anchors_x, anchors_z, valid)
                arrays["orders_anchor"][sample, step] = anchor
                arrays["orders_cell"][sample, step] = cell
            elif kind in (ASSIST_BUILD, GUARD, REPAIR, RECLAIM_UNIT):
                target = row["target_unit"]
                if target is not None and int(target) in unit_slot:
                    arrays["orders_target"][sample, step] = unit_slot[int(target)]
                candidates = {
                    ASSIST_BUILD: friendly_all & ~units["finished"] & not_builder,
                    GUARD: friendly_all & not_builder,
                    REPAIR: friendly_all & units["finished"] & not_builder,
                    RECLAIM_UNIT: own_structures,
                }[kind]
                found = _nearest_of(units["x"], units["z"], centre, candidates)
                baseline = int(found >= 0 and units["unit_id"][found] == target)
            elif kind in (RECLAIM_FEATURE, RESURRECT):
                target = row["target_feature"]
                if target is not None and int(target) in feature_slot:
                    arrays["orders_target"][sample, step] = MAX_UNITS + feature_slot[int(target)]
                candidates = (
                    (features["metal"] > 0) | (features["energy"] > 0)
                    if kind == RECLAIM_FEATURE
                    else features["wreck_of"] >= 0
                )
                found = _nearest_of(features["x"], features["z"], centre, candidates)
                baseline = int(found >= 0 and features["feature_id"][found] == target)
            arrays["orders_baseline"][sample, step] = baseline
            previous = where


@dataclass(kw_only=True)
class IdleRows:
    """These arrays hold only idle checkpoints. Entity and order arrays start with normal steps."""

    numeric: np.ndarray
    categorical: np.ndarray
    metadata: dict[str, np.ndarray]
    idle_offset: int


def idle_checkpoint_samples(
    checkpoints: Sequence[IdleCheckpoint],
    *,
    match_id: int,
    game_version: str,
    game_steps: pl.DataFrame,
    factory_orders: pl.DataFrame,
    scalars: pl.DataFrame,
    builder_info: Mapping[str, tuple[str, float]],
    game,
    inputs: Inputs,
    type_moves: np.ndarray,
    arrays: dict[str, np.ndarray],
    sample_offset: int,
    idle: IdleRows,
    builder_orders: pl.DataFrame | None = None,
    memories: memory_views_sql.MemoryViews | None = None,
    look_weight: float = looks.LOOK_KEEP_ONE_IN,
) -> None:
    """Fill entity, order, vector, and metadata arrays for one game's checkpoints of idle
    factories and idle mobile builders (`STAY_IDLE`). A mobile builder's previous answer
    comes from `builder_orders` (`builder_answers`), a factory's from `factory_orders`."""
    if not checkpoints:
        return
    answer_index = {answer: position for position, answer in enumerate(inputs.answers)}
    stay_idle_idx = answer_index[STAY_IDLE]
    numeric_index = {name: pos for pos, name in enumerate(inputs.numeric)}
    categorical_maps = [
        (name, {value: code for code, value in enumerate(values)}, len(values))
        for name, values in inputs.categorical.items()
    ]
    kind_index = {kind: position for position, kind in enumerate(BUILDER_KINDS)}
    mobile_kinds = {
        memory_views_sql.RESURRECTOR: builders.OTHER_BUILDER,
        builders.COMMANDER: builders.COMMANDER,
        builders.CONSTRUCTION: builders.CONSTRUCTION,
    }
    map_index = {name: position for position, name in enumerate(inputs.maps)}

    # Precompute unit_type index -> (role_done_col, role_building_col, builder_kind, build_power).
    roles = {
        name.removeprefix("own_done_") for name in inputs.numeric if name.startswith("own_done_")
    }
    type_done_col = np.full(len(inputs.unit_types), -1, dtype=np.int32)
    type_building_col = np.full(len(inputs.unit_types), -1, dtype=np.int32)
    type_bp_kind_col = np.full(len(inputs.unit_types), -1, dtype=np.int32)
    type_bp = np.zeros(len(inputs.unit_types), dtype=np.float32)
    team_bp_col = numeric_index.get("team_build_power", -1)
    for type_idx, unit_name in enumerate(inputs.unit_types):
        role = unit_role(unit_name)
        role_key = role if role in roles else OTHER
        type_done_col[type_idx] = numeric_index.get(f"own_done_{role_key}", -1)
        type_building_col[type_idx] = numeric_index.get(f"own_building_{role_key}", -1)
        info = builder_info.get(unit_name)
        if info is not None and info[1] > 0.0:
            type_bp[type_idx] = info[1]
            type_bp_kind_col[type_idx] = numeric_index.get(f"team_build_power_{info[0]}", -1)

    # Index player metadata and order history from normal steps (without mutating OrderHistory).
    ordered_cols = [name for name in inputs.numeric if name.startswith("ordered_")]
    ordered_col_indices = [numeric_index[name] for name in ordered_cols]
    player_static: dict[int, dict[str, Any]] = {}
    player_frames: dict[int, list[int]] = {}
    player_history: dict[int, list[tuple[int, str, str, np.ndarray]]] = {}
    for (slot,), group in game_steps.group_by("player_slot", maintain_order=True):
        slot_int = int(slot)
        first_row = group.row(0, named=True)
        player_static[slot_int] = {
            "faction": first_row.get("faction"),
            "map": first_row.get("map"),
            "position": first_row.get("position"),
            "role": first_row.get("role"),
            "skill": float(first_row["skill"]) if first_row.get("skill") is not None else 0.0,
        }
        frames_list = group["frame"].to_list()
        step_indices = group["step_idx"].to_list()
        prev_list = group["previous_1"].to_list() if "previous_1" in group.columns else []
        units_list = group["unit"].to_list()
        ordered_matrix = (
            np.column_stack(
                [group[name].cast(pl.Float32).fill_null(0.0).to_numpy() for name in ordered_cols]
            )
            if ordered_cols
            else np.zeros((group.height, 0), dtype=np.float32)
        )
        player_frames[slot_int] = frames_list
        player_history[slot_int] = [
            (
                int(step_indices[i]),
                str(prev_list[i]) if prev_list and prev_list[i] is not None else START,
                str(units_list[i]) if units_list[i] is not None else START,
                ordered_matrix[i],
            )
            for i in range(group.height)
        ]

    # Index per-factory previous answer from factory_orders.
    factory_prev_frames: dict[int, list[int]] = {}
    factory_prev_answers: dict[int, list[str]] = {}
    if factory_orders.height > 0:
        for fid, frame, unit in (
            factory_orders.filter(pl.col("builder_id").is_not_null(), pl.col("unit").is_not_null())
            .sort("frame")
            .select("builder_id", "frame", "unit")
            .iter_rows()
        ):
            factory_prev_frames.setdefault(int(fid), []).append(int(frame))
            factory_prev_answers.setdefault(int(fid), []).append(str(unit))
    if builder_orders is not None and builder_orders.height > 0:
        for unit_id, (frames, answers) in builder_answers(builder_orders).items():
            factory_prev_frames[unit_id] = frames
            factory_prev_answers[unit_id] = answers

    scalar_names = [name for name in scalars.columns if name in numeric_index]
    scalar_columns = [numeric_index[name] for name in scalar_names]
    scalar_values = scalars.select(scalar_names).to_numpy()
    step_idx_col = numeric_index.get("step_idx", -1)
    time_s_col = numeric_index.get("time_s", -1)
    builder_moves_col = numeric_index.get("builder_moves", -1)
    builder_bp_col = numeric_index.get("builder_build_power", -1)
    skill_col = numeric_index.get("skill", -1)

    views: dict[tuple[int, int], Any] = {}
    for checkpoint_index, checkpoint in enumerate(checkpoints):
        sample = sample_offset + checkpoint_index
        idle_row = idle.idle_offset + checkpoint_index
        slot = checkpoint.team
        state_frame = max(checkpoint.frame - 1, 0)
        key = (state_frame, slot)
        if key not in views:
            views = {key: game.at(*key)}
        view = views[key]
        units = view.units
        factory = checkpoint.builder_kind == builders.FACTORY
        builder_kind = builders.FACTORY if factory else mobile_kinds[checkpoint.builder_kind]
        centre = (checkpoint.x, checkpoint.z)
        if not factory:
            here = np.flatnonzero(units["unit_id"] == checkpoint.unit_id)
            if here.size:
                centre = (float(units["x"][here[0]]), float(units["z"][here[0]]))

        entity_arrays(view, centre, type_moves, arrays, sample)
        if memories is not None:
            memory_arrays(memories.at(*key), centre, arrays, sample)
        if checkpoint.left is None:
            arrays["orders_what"][sample, 0] = stay_idle_idx
            arrays["orders_kind"][sample, 0] = FACTORY if factory else MOBILE_STAY
            arrays["orders_stop"][sample, 0] = 1
            arrays["batch_size"][sample] = 1
            arrays["sample_weight"][sample] = IDLE_SAMPLE_WEIGHT if factory else MOBILE_STAY_MOD
        else:
            # a look teaches only whether the player leaves the unit until the next look:
            # it has no order for the other answers, which the order's own step teaches
            arrays[LOOK_LEFT][sample] = int(checkpoint.left)
            if isinstance(checkpoint, looks.LookCheckpoint):
                arrays[LOOK_UNIT_ID][sample] = checkpoint.unit_id
                arrays[LOOK_IDLE_FRAME][sample] = checkpoint.idle_frame
            if checkpoint.ordered_after is not None:
                arrays[LOOK_ORDERED_AFTER][sample] = checkpoint.ordered_after
            arrays["sample_weight"][sample] = look_weight

        # Order history strictly before checkpoint.frame without polluting normal steps.
        frames_list = player_frames.get(slot, [])
        hist_list = player_history.get(slot, [])
        pos = bisect.bisect_left(frames_list, checkpoint.frame)
        if pos < len(hist_list):
            cur_step_idx, prev_1, _, ordered_vec = hist_list[pos]
        elif hist_list:
            last_step_idx, _, last_unit, last_ordered = hist_list[-1]
            cur_step_idx = last_step_idx + 1
            prev_1 = last_unit
            ordered_vec = last_ordered.copy()
            last_col = (
                f"ordered_{last_unit}"
                if last_unit in builders.JOBS
                else f"ordered_{unit_role(last_unit) if unit_role(last_unit) in roles else OTHER}"
            )
            if last_col in ordered_cols:
                ordered_vec[ordered_cols.index(last_col)] += 1.0
        else:
            cur_step_idx = 0
            prev_1 = START
            ordered_vec = np.zeros(len(ordered_cols), dtype=np.float32)

        f_frames = factory_prev_frames.get(checkpoint.unit_id)
        if f_frames:
            f_pos = bisect.bisect_left(f_frames, checkpoint.frame) - 1
            builder_prev = factory_prev_answers[checkpoint.unit_id][f_pos] if f_pos >= 0 else START
        else:
            builder_prev = START

        num_row = np.zeros(len(inputs.numeric), dtype=np.float32)
        if step_idx_col >= 0:
            num_row[step_idx_col] = float(cur_step_idx)
        for col_idx, val in zip(ordered_col_indices, ordered_vec, strict=True):
            num_row[col_idx] = val
        if time_s_col >= 0:
            num_row[time_s_col] = checkpoint.frame / GAME_SPEED
        if builder_moves_col >= 0:
            num_row[builder_moves_col] = 0.0 if factory else 1.0
        if builder_bp_col >= 0:
            num_row[builder_bp_col] = builder_info.get(checkpoint.builder_unit, ("factory", 0.0))[1]
        static = player_static.get(slot, {})
        if skill_col >= 0:
            num_row[skill_col] = float(static.get("skill", 0.0))

        num_row[scalar_columns] = scalar_values[checkpoint_index]

        # Own unit counts and build power from view.units (exact parity with table.py / C++).
        own_mask = units["side"] == OWN
        if own_mask.any():
            own_types = np.clip(units["type"][own_mask], 0, len(inputs.unit_types) - 1)
            own_finished = units["finished"][own_mask]
            total_bp = 0.0
            for unit_type, is_done in zip(own_types, own_finished, strict=True):
                if is_done:
                    col = type_done_col[unit_type]
                    if col >= 0:
                        num_row[col] += 1.0
                    bp = float(type_bp[unit_type])
                    if bp > 0.0:
                        total_bp += bp
                        bp_col = type_bp_kind_col[unit_type]
                        if bp_col >= 0:
                            num_row[bp_col] += bp
                else:
                    col = type_building_col[unit_type]
                    if col >= 0:
                        num_row[col] += 1.0
            if team_bp_col >= 0:
                num_row[team_bp_col] = total_bp

        idle.numeric[idle_row] = signed_log(np.nan_to_num(num_row)).astype(np.float16)

        cat_values = {
            "faction": static.get("faction"),
            "map": static.get("map"),
            "position": static.get("position"),
            "role": static.get("role"),
            "previous_1": prev_1,
            "builder_kind": builder_kind,
            "builder_role": unit_role(checkpoint.builder_unit),
            "builder_previous": builder_prev,
        }
        for col_pos, (cat_name, mapping, default_code) in enumerate(categorical_maps):
            raw_value = cat_values.get(cat_name)
            idle.categorical[idle_row, col_pos] = (
                mapping.get(str(raw_value), default_code) if raw_value is not None else default_code
            )

        idle.metadata["match_id"][idle_row] = match_id
        idle.metadata["player_slot"][idle_row] = slot
        idle.metadata["step_idx"][idle_row] = cur_step_idx
        idle.metadata["frame"][idle_row] = checkpoint.frame
        idle.metadata["what"][idle_row] = stay_idle_idx if checkpoint.left is None else NO_ANSWER
        idle.metadata["mask"][idle_row] = inputs.mask_index.get(
            f"{game_version}|{checkpoint.builder_unit}", 0
        )
        idle.metadata["builder_kind"][idle_row] = kind_index[builder_kind]
        idle.metadata["map"][idle_row] = map_index.get(static.get("map"), -1)
        idle.metadata["in_opening"][idle_row] = 0
        idle.metadata["clicked"][idle_row] = 1


def builder_answers(builder_orders: pl.DataFrame) -> dict[int, tuple[list[int], list[str]]]:
    """The frames and answers of the orders each mobile builder of `builder_orders`
    (``player_slot``, ``decision_index``, ``frame``, ``builder_id``, ``answer``) got, in
    the order `reason8.context.builders.with_builder_history` gives the steps their
    builder's previous answer: by frame, then player and decision."""
    found: dict[int, tuple[list[int], list[str]]] = {}
    for unit_id, frame, answer in (
        builder_orders.filter(pl.col("builder_id").is_not_null(), pl.col("answer").is_not_null())
        .sort("frame", "player_slot", "decision_index")
        .select("builder_id", "frame", "answer")
        .iter_rows()
    ):
        frames, answers = found.setdefault(int(unit_id), ([], []))
        frames.append(int(frame))
        answers.append(str(answer))
    return found


def strategy_arrays(
    steps: pl.DataFrame, strategies: pl.DataFrame, roles: Sequence[str]
) -> dict[str, np.ndarray]:
    """The strategy of each step's player (`reason8.context.strategy`) as arrays."""
    role_index = {role: position for position, role in enumerate(roles)}
    found = {
        (row["match_id"], row["player_slot"]): row
        for row in strategies.filter(
            pl.col("match_id").is_in(steps["match_id"].unique().implode())
        ).iter_rows(named=True)
    }
    count = steps.height
    opening = np.full((count, OPENING), -1, np.int16)
    factories = np.full((count, FACTORIES), -1, np.int16)
    have = np.zeros((count, len(STRATEGY_MINUTES), len(roles)), np.uint8)
    known = np.zeros((count, len(STRATEGY_MINUTES)), np.uint8)
    cache: dict[tuple[int, int], tuple] = {}
    for sample, key in enumerate(steps.select(*PLAYER).iter_rows()):
        if key not in cache:
            row = found.get(key)
            first = np.full(OPENING, -1, np.int16)
            built = np.full(FACTORIES, -1, np.int16)
            had = np.zeros((len(STRATEGY_MINUTES), len(roles)), np.uint8)
            reached = np.zeros(len(STRATEGY_MINUTES), np.uint8)
            if row is not None:
                names = (row["opening"] or [])[:OPENING]
                first[: len(names)] = [role_index.get(name, len(roles) - 1) for name in names]
                names = (row["factories"] or [])[:FACTORIES]
                built[: len(names)] = [role_index.get(name, len(roles) - 1) for name in names]
                for k, minute in enumerate(STRATEGY_MINUTES):
                    counts = row[f"counts_{minute}"]
                    if counts is not None:
                        had[k] = np.asarray(counts) > 0
                        reached[k] = 1
            cache[key] = (first, built, had, reached)
        opening[sample], factories[sample], have[sample], known[sample] = cache[key]
    return {
        "strategy_opening": opening,
        "strategy_factories": factories,
        "strategy_roles": have,
        "strategy_known": known,
    }


def vector_arrays(steps: pl.DataFrame, inputs: Inputs) -> dict[str, np.ndarray]:
    available = set(steps.columns)
    numeric = np.column_stack(
        [
            steps[name].cast(pl.Float32).fill_null(0.0).to_numpy()
            if name in available
            else np.zeros(steps.height, dtype=np.float32)
            for name in inputs.numeric
        ]
    )
    categorical = np.column_stack(
        [
            steps[name]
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
        "numeric": signed_log(np.nan_to_num(numeric)).astype(np.float16),
        "categorical": categorical.astype(np.int16),
    }


def meta_arrays(steps: pl.DataFrame, inputs: Inputs) -> dict[str, np.ndarray]:
    answer_index = {answer: position for position, answer in enumerate(inputs.answers)}
    unknown = answer_index[UNKNOWN]
    keys = [
        f"{game}|{unit}" for game, unit in steps.select("game_version", "builder_unit").iter_rows()
    ]
    kind_index = {kind: position for position, kind in enumerate(BUILDER_KINDS)}
    map_index = {name: position for position, name in enumerate(inputs.maps)}
    return {
        "match_id": steps["match_id"].to_numpy().astype(np.int64),
        "player_slot": steps["player_slot"].to_numpy().astype(np.int16),
        "step_idx": steps["step_idx"].to_numpy().astype(np.int32),
        "frame": steps["frame"].to_numpy().astype(np.int32),
        "what": np.array(
            [answer_index.get(unit, unknown) for unit in steps["unit"].to_list()], np.int16
        ),
        "mask": np.array([inputs.mask_index.get(key, 0) for key in keys], np.int16),
        "builder_kind": np.array(
            [kind_index.get(kind, len(BUILDER_KINDS) - 1) for kind in steps["builder_kind"]],
            np.int8,
        ),
        "map": np.array([map_index.get(name, -1) for name in steps["map"]], np.int8),
        "in_opening": steps["in_opening"].fill_null(False).to_numpy().astype(np.uint8),
        "clicked": (steps["via"] == "COMMAND").fill_null(False).to_numpy().astype(np.uint8),
    }


_DATASETS: dict[str, PolicyDataset] = {}


def kept_steps(steps: pl.DataFrame, late_share: float) -> pl.DataFrame:
    """`steps` of the training split with those after `LATE_FRAME` kept at `late_share`,
    drawn by a hash of the step so that the same are kept each time; other splits whole."""
    if late_share >= 1 or steps.height == 0 or steps["split"][0] != "train":
        return steps
    draw = pl.struct(*PLAYER, "step_idx").hash(seed=8) % 1_000_000
    return steps.filter((pl.col("frame") <= LATE_FRAME) | (draw < int(late_share * 1_000_000)))


def _keep_late_idle(match_id: int, team: int, unit_id: int, frame: int, late_share: float) -> bool:
    if late_share >= 1.0 or frame <= LATE_FRAME:
        return True
    digest = hashlib.blake2b(
        f"{match_id}|{team}|{unit_id}|{frame}".encode(), digest_size=8
    ).digest()
    return (int.from_bytes(digest, "little") % 1_000_000) < int(late_share * 1_000_000)


def moment_scalars(
    rows: pl.DataFrame,
    game,
    memories: memory_views_sql.MemoryViews,
    type_moves: np.ndarray,
    metal_costs: np.ndarray,
    armed: np.ndarray,
) -> pl.DataFrame:
    """For each of a game's sample `rows` (``state_frame``, ``team``), the numbers of its
    team's view that do not depend on the builder: `WRECK_NUMERIC`, and the metal value of
    its finished armed mobile units (``army_metal``), which only the reports read. A row
    without a state frame has zeros."""
    found: dict[tuple[int, int] | None, tuple[float, ...]] = {None: (0.0,) * 4}
    keys = [
        None if frame is None else (int(frame), int(team))
        for frame, team in rows.select("state_frame", "team").iter_rows()
    ]
    for key in keys:
        if key in found:
            continue
        view = game.at(*key)
        units = view.units
        types = np.clip(units["type"], 0, type_moves.size - 1)
        army = (units["side"] == OWN) & units["finished"] & type_moves[types] & armed[types]
        army_metal = float(metal_costs[types[army]].sum())
        found[key] = (*wreck_metal(view, memories.at(*key)), army_metal)
    return pl.DataFrame(
        [found[key] for key in keys], schema=[*WRECK_NUMERIC, "army_metal"], orient="row"
    ).cast(pl.Float64)


def part_samples(
    part: Path,
    policy_dir: Path,
    inputs: Inputs,
    out: Path,
    type_moves: np.ndarray,
    late_share: float = 1.0,
    sql_threads: int = SQL_THREADS,
    sql_memory: str = SQL_MEMORY,
    states: Path | None = None,
    content_dir: Path | None = None,
    replay_tables_dir: Path | None = None,
    rows: str = ALL_ROWS,
    look_keep_one_in: int = looks.LOOK_KEEP_ONE_IN,
) -> dict[str, Any]:
    """The samples of one steps file `part` (one split, a chunk of games), written to the
    directory `out` as one NumPy file per array; their count and how long it took. The
    training split keeps the steps after `LATE_FRAME` at `late_share` (`kept_steps`). What
    a team had at each step comes from DuckDB, `GAMES_PER_RUN` games at a time, with
    `sql_threads` threads and `sql_memory` of memory, the build progress of its
    structures from the state tables in `states` (by default `state_dir`), and the
    commands that end its builders' idle stretches from the replay tables in
    `replay_tables_dir` (by default `reason8.replays.tables.tables_dir`). With `rows`
    `LOOK_ROWS` only the looks at idle units (`reason8.policy.looks`) are written, with
    the steps read for the players' order history."""
    states = states or state_dir()
    replay_tables_dir = replay_tables_dir or replay_tables.tables_dir()
    content = content_dir or (data_dir() / "bar")
    started = time.monotonic()
    part_schema = pl.scan_parquet(part).collect_schema().names()
    columns = [
        name
        for name in dict.fromkeys([*STEP_COLUMNS, *inputs.numeric, *inputs.categorical])
        if name in part_schema
    ]
    raw_steps = (
        pl.read_parquet(part, columns=columns)
        .filter(pl.col("step_idx").is_not_null())
        .sort(*PLAYER, "step_idx")
    )
    steps = kept_steps(raw_steps, late_share)
    written_steps = steps if rows == ALL_ROWS else steps.clear()
    split = steps["split"][0]
    if split not in _DATASETS:
        _DATASETS[split] = PolicyDataset(policy_dir, split, columns=["match_id"])
    dataset = _DATASETS[split]
    games = steps["match_id"].unique().sort().to_list()
    policy_scan = pl.scan_parquet(policy_dir / f"{split}.parquet").filter(
        pl.col("match_id").is_in(games)
    )
    orders = policy_scan.filter(pl.col("builder_index") == 0).select(POLICY_COLUMNS).collect()
    factory_orders = (
        policy_scan.filter(pl.col("kind") == "factory")
        .select("match_id", "player_slot", "frame", "builder_id", "unit", "count", "seq", "options")
        .collect()
    )
    mobile_orders = (
        policy_scan.filter(pl.col("kind") != "factory")
        .select("match_id", "player_slot", "decision_index", "frame", "builder_id", "answer")
        .collect()
    )
    game_meta = {
        int(row["match_id"]): row
        for row in pl.read_parquet(
            policy_dir / "games.parquet", columns=["match_id", "replay", "game", "until_frame"]
        )
        .filter(pl.col("match_id").is_in(games))
        .iter_rows(named=True)
    }
    builder_types_table = pl.read_parquet(policy_dir / "builder_types.parquet")
    resurrectors_by_game = {
        str(game): set(group["unit_def"].to_list()) | set(group["builder_unit"].to_list())
        for (game,), group in builder_types_table.filter(
            (pl.col("builder_kind") == builders.OTHER_BUILDER) & pl.col("can_resurrect")
        ).group_by("game")
    }
    factory_defs_by_game: dict[str, set[str]] = {}
    builder_info_by_game: dict[str, dict[str, tuple[str, float]]] = {}
    for game_ver, unit_def, builder_unit, b_kind, bp in builder_types_table.select(
        "game", "unit_def", "builder_unit", "builder_kind", "build_power"
    ).iter_rows():
        builder_info_by_game.setdefault(game_ver, {})[builder_unit] = (b_kind, float(bp))
        if b_kind == builders.FACTORY:
            factory_defs_by_game.setdefault(game_ver, set()).add(unit_def)
            factory_defs_by_game[game_ver].add(builder_unit)

    # Play back factory queues and extract subsampled idle-factory checkpoints per game.
    timelines: dict[int, FactoryTimeline] = {}
    idle_by_game: dict[int, list[IdleCheckpoint]] = {}
    resources_by_game: dict[int, pl.DataFrame] = {}
    players_by_game = {
        int(match_id): set(group["player_slot"].unique().to_list())
        for (match_id,), group in steps.group_by("match_id")
    }
    idle_moment_rows: list[tuple[int, int, int, int]] = []
    stretches_by_game: dict[int, pl.DataFrame] = {}
    destroyed_by_game: list[pl.DataFrame] = []
    hits_by_game: list[pl.DataFrame] = []
    # a directory of this chunk's own: the workers' databases must not share one
    temporary = out.parent.parent / SQL_TEMPORARY / f"{split}-{out.name}"
    temporary.mkdir(parents=True, exist_ok=True)
    connection = views_sql.connect(sql_threads, sql_memory, temporary)
    replays = [str(game_meta[match_id]["replay"]) for match_id in games]
    days = [file_date(name) for name in replays]
    dated = bool(days) and None not in days
    replay_source = replay_tables.open_source(
        replay_tables_dir,
        since=min(days) if dated else None,
        until=max(days) + timedelta(days=1) if dated else None,
        replays=replays,
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
        log=lambda _: None,
    )
    for match_id in games:
        meta = game_meta[match_id]
        replay = str(meta["replay"])
        game_ver = str(meta["game"])
        stem = state_stem(states, replay)
        events_df = pl.read_parquet(state_tables.table_path(stem, "events"))
        game_row = pl.read_parquet(
            state_tables.table_path(stem, "game"), columns=["teams", "last_frame"]
        )
        ally_teams = {
            int(team_entry["team"]): int(team_entry["ally_team"])
            for team_entry in game_row["teams"][0]
            if not team_entry.get("gaia")
        }
        until_frame = int(
            meta["until_frame"]
            if meta["until_frame"] is not None
            else (game_row["last_frame"][0] or 0)
        )
        timeline = play_back_factories(
            events_df,
            factory_commands(
                replay_source, replay, factory_orders.filter(pl.col("match_id") == match_id)
            ),
            factory_defs_by_game.get(game_ver, ()),
            ally_teams,
            until_frame,
        )
        timelines[match_id] = timeline
        human_players = players_by_game.get(match_id, set())
        destroyed_by_game.append(
            events_df.filter(pl.col("kind") == "destroyed").select(
                pl.lit(match_id, pl.Int64).alias("match_id"),
                "unit_id",
                "frame",
                "reclaimed",
                "attacker",
                "by_team",
            )
        )
        hits_by_game.append(
            pl.read_parquet(
                state_tables.table_path(stem, "hits"),
                columns=["frame", "unit_id", "by", "by_team"],
            ).with_columns(pl.lit(match_id, pl.Int64).alias("match_id"))
        )
        game_types = builder_types_table.filter(pl.col("game") == game_ver)
        idle_kinds = memory_views_sql.idle_builder_kinds(builder_types_table, game_ver)
        stretches = memory_views_sql.idle_builders(
            connection,
            events_df,
            whole_queue_emptied(state_tables.table_path(stem, "queues")),
            memory_views_sql.builder_commands(
                replay_source,
                replay,
                events_df.filter(
                    pl.col("unit_def").cast(pl.String).is_in(idle_kinds["unit_def"].implode())
                )["unit_id"].unique(),
            ),
            idle_kinds,
            until_frame,
        )
        stretches_by_game[match_id] = stretches
        builder_units = dict(game_types.select("unit_def", "builder_unit").iter_rows())
        if rows == LOOK_ROWS:
            found = [
                *looks.factory_looks(
                    timeline, replay, looks.LOOK_GRID, keep_one_in=look_keep_one_in
                ),
                *looks.mobile_looks(
                    stretches, replay, builder_units, looks.LOOK_GRID, keep_one_in=look_keep_one_in
                ),
            ]
        else:
            found = [
                *timeline.idle_checkpoints(replay, subsample=True),
                *memory_views_sql.stay_checkpoints(
                    stretches,
                    replay,
                    builder_units,
                    start=MOBILE_STAY_START,
                    interval=MOBILE_STAY_INTERVAL,
                    keep_one_in=MOBILE_STAY_MOD,
                ),
            ]
        checkpoints = [
            cp
            for cp in found
            if cp.team in human_players
            and (
                split != "train"
                or _keep_late_idle(match_id, cp.team, cp.unit_id, cp.frame, late_share)
            )
        ]
        checkpoints.sort(key=lambda item: (item.team, item.frame, item.unit_id))
        idle_by_game[match_id] = checkpoints
        if checkpoints:
            resources_by_game[match_id] = pl.read_parquet(
                state_tables.table_path(stem, "resources"), columns=["team", "frame", *RESOURCES]
            )
            for cp in checkpoints:
                idle_moment_rows.append((match_id, max(cp.frame - 1, 0), cp.team, cp.unit_id))

    # Keep one row per sample for builder-specific counts, but request each view only once.
    keys = [*PLAYER, "decision_index"]
    income = pl.col("metal_income") if "metal_income" in steps.columns else pl.lit(0)
    step_rows = (
        written_steps.select(*keys, income.cast(pl.Float32).fill_null(0).alias("step_income"))
        .join(
            orders.select(*keys, "state_frame", "builder_id"),
            on=keys,
            how="left",
            maintain_order="left",
            validate="m:1",
        )
        .select(
            pl.col("match_id").cast(pl.Int64),
            pl.col("state_frame").cast(pl.Int32),
            pl.col("player_slot").cast(pl.Int16).alias("team"),
            pl.col("builder_id").cast(pl.Int32),
            "step_income",
        )
    )
    idle_rows = pl.DataFrame(
        idle_moment_rows,
        schema={
            "match_id": pl.Int64,
            "state_frame": pl.Int32,
            "team": pl.Int16,
            "builder_id": pl.Int32,
        },
        orient="row",
    )
    sample_rows = pl.concat([step_rows, idle_rows], how="diagonal")
    moments = sample_rows.select("match_id", "state_frame", "team").drop_nulls().unique()

    normal_count = written_steps.height
    idle_count = sum(len(cps) for cps in idle_by_game.values())
    total_count = normal_count + idle_count
    destroyed = pl.concat(destroyed_by_game)
    hits = pl.concat(hits_by_game)
    arrays = _empty(total_count)
    arrays["army_metal"] = np.zeros(total_count, np.float32)
    if rows == LOOK_ROWS:
        arrays[LOOK_LEFT] = np.full(total_count, NOT_A_LOOK, np.int8)
        arrays[LOOK_UNIT_ID] = np.full(total_count, NOT_A_LOOK, np.int32)
        arrays[LOOK_IDLE_FRAME] = np.full(total_count, NOT_A_LOOK, np.int32)
        arrays[LOOK_ORDERED_AFTER] = np.full(total_count, NOT_A_LOOK, np.int16)
    step_scalars: list[pl.DataFrame] = []
    idle_numeric = np.zeros((idle_count, len(inputs.numeric)), dtype=np.float16)
    idle_categorical = np.zeros((idle_count, len(inputs.categorical)), dtype=np.int16)
    idle_meta = {
        "match_id": np.zeros(idle_count, dtype=np.int64),
        "player_slot": np.zeros(idle_count, dtype=np.int16),
        "step_idx": np.zeros(idle_count, dtype=np.int32),
        "frame": np.zeros(idle_count, dtype=np.int32),
        "what": np.zeros(idle_count, dtype=np.int16),
        "mask": np.zeros(idle_count, dtype=np.int16),
        "builder_kind": np.zeros(idle_count, dtype=np.int8),
        "map": np.zeros(idle_count, dtype=np.int8),
        "in_opening": np.zeros(idle_count, dtype=np.uint8),
        "clicked": np.zeros(idle_count, dtype=np.uint8),
    }

    raw_by_game = (
        {int(mid): grp for (mid,), grp in raw_steps.group_by("match_id", maintain_order=True)}
        if late_share < 1.0
        else {}
    )
    offset = 0
    idle_offset = 0
    for index, (match_id, game_steps) in enumerate(steps.group_by("match_id", maintain_order=True)):
        mid = int(match_id[0])
        game_written = game_steps if rows == ALL_ROWS else game_steps.clear()
        if index % GAMES_PER_RUN == 0:
            together = games[index : index + GAMES_PER_RUN]
            team_views_sql.load_games(
                connection,
                policy_dir,
                split,
                together,
                moments.filter(pl.col("match_id").is_in(together)),
                dataset.vocabulary,
                dataset.extractors,
                game_builds(policy_dir, states, split, together),
            )
            memory_views_sql.load_memory_tables(
                connection,
                policy_dir,
                split,
                together,
                destroyed.filter(pl.col("match_id").is_in(together)),
                hits.filter(pl.col("match_id").is_in(together)),
                dataset.vocabulary,
                dataset.extractors,
            )
            team_views_sql.run_queries(connection, observed=memory_views_sql.OBSERVED_QUERIES)
            memory_views_sql.run_memory_queries(connection)
        game = team_views_sql.GameViews(connection, mid)
        memories = memory_views_sql.MemoryViews(connection, mid, game.spots["spot"].size)
        game_ver = str(game_meta[mid]["game"])
        costs = unit_metal_costs(content, game_ver, inputs.unit_types)
        can_fly, armed = unit_awareness_traits(content, game_ver, inputs.unit_types)
        enemy_types_by_id = visible_enemy_types(content, game_ver, inputs.unit_types)
        game_rows = sample_rows.filter(pl.col("match_id") == mid)
        scalars = sample_scalars_sql.game_scalars(
            connection,
            mid,
            game_rows,
            sample_scalars_sql.unit_traits(type_moves, costs, can_fly, armed, enemy_types_by_id),
            timelines[mid],
            resources_by_game.get(mid),
        )
        idle_now = memory_views_sql.idle_scalars(connection, stretches_by_game[mid])
        losses = memory_views_sql.own_losses(
            connection,
            memory_views_sql.unit_roles(
                game_classes(content, game_ver),
                resurrectors_by_game.get(game_ver, set()),
                inputs.unit_types,
                enemy_types_by_id,
            ),
        )
        moment_numbers = moment_scalars(game_rows, game, memories, type_moves, costs, armed)
        scalars = scalars.with_columns(
            [
                *idle_now.select(*memory_views_sql.IDLE_SCALARS).get_columns(),
                *moment_numbers.select(*WRECK_NUMERIC, "army_metal").get_columns(),
                *losses.get_columns(),
            ]
        )
        arrays["army_metal"][offset : offset + game_written.height] = (
            moment_numbers["army_metal"].head(game_written.height).to_numpy()
        )
        arrays["army_metal"][normal_count + idle_offset :][: len(idle_by_game[mid])] = (
            moment_numbers["army_metal"].slice(game_written.height).to_numpy()
        )
        step_scalars.append(
            scalars.head(game_written.height).select(
                *V5_NUMERIC,
                *GLOBAL_AWARENESS_NUMERIC,
                *memory_views_sql.IDLE_SCALARS,
                *WRECK_NUMERIC,
                *memory_views_sql.LOSS_NUMERIC,
            )
        )
        if game_written.height:
            game_samples(
                game_written,
                orders.filter(pl.col("match_id") == mid),
                game,
                inputs,
                type_moves,
                arrays,
                offset,
                memories,
            )
        offset += game_written.height
        checkpoints = idle_by_game[mid]
        if checkpoints:
            idle_checkpoint_samples(
                checkpoints,
                match_id=mid,
                game_version=game_ver,
                game_steps=raw_by_game.get(mid, game_steps),
                factory_orders=factory_orders.filter(pl.col("match_id") == mid),
                scalars=scalars.slice(game_written.height),
                builder_info=builder_info_by_game.get(game_ver, {}),
                game=game,
                inputs=inputs,
                type_moves=type_moves,
                arrays=arrays,
                sample_offset=normal_count + idle_offset,
                idle=IdleRows(
                    numeric=idle_numeric,
                    categorical=idle_categorical,
                    metadata=idle_meta,
                    idle_offset=idle_offset,
                ),
                builder_orders=mobile_orders.filter(pl.col("match_id") == mid),
                memories=memories,
                look_weight=look_keep_one_in,
            )
            idle_offset += len(checkpoints)
        del game, memories
    connection.close()
    shutil.rmtree(temporary, ignore_errors=True)

    written_steps = written_steps.with_columns(pl.concat(step_scalars).get_columns())
    base_vector = vector_arrays(written_steps, inputs)
    base_meta = meta_arrays(written_steps, inputs)
    first_reclaim_unit = arrays["orders_kind"][:normal_count, 0] == RECLAIM_UNIT
    if first_reclaim_unit.any():
        base_meta["what"][first_reclaim_unit] = inputs.answers.index(RECLAIM_UNIT_ANSWER)
    strategies = pl.read_parquet(policy_dir / "strategies.parquet")
    if idle_count > 0:
        arrays["numeric"] = np.concatenate([base_vector["numeric"], idle_numeric], axis=0)
        arrays["categorical"] = np.concatenate(
            [base_vector["categorical"], idle_categorical], axis=0
        )
        for key in base_meta:
            arrays[key] = np.concatenate([base_meta[key], idle_meta[key]], axis=0)
        all_players = pl.DataFrame(
            {"match_id": arrays["match_id"], "player_slot": arrays["player_slot"]}
        )
        arrays |= strategy_arrays(all_players, strategies, inputs.roles)
    else:
        arrays |= base_vector
        arrays |= base_meta
        arrays |= strategy_arrays(written_steps, strategies, inputs.roles)
    texts = {ENEMY_DISGUISES: "1\n", MASK_NUMBERING: mask_numbering(inputs.mask_index)}
    record = sample_settings(rows, look_keep_one_in=look_keep_one_in, late_share=late_share)
    if rows == LOOK_ROWS:
        record["games_without_looks"] = [mid for mid in games if not idle_by_game[mid]]
    texts[CHUNK_SETTINGS] = json.dumps(record) + "\n"
    write_part(out, arrays, texts)
    return {
        "part": out.name,
        "samples": total_count,
        "idle_samples": idle_count,
        "seconds": time.monotonic() - started,
    }


def factory_commands(
    source: replay_tables.Source, replay: str, orders: pl.DataFrame
) -> pl.DataFrame:
    """Interleave factory queue controls with the policy table's build orders."""
    if replay not in source.stored:
        raise LookupError(f"{replay}: not in the replay tables, its factory commands unknown")
    commands = (
        source.scan(replay_tables.COMMANDS, [replay])
        .filter(
            pl.col("frame").is_not_null(),
            pl.col("command").is_in(["REPEAT", "WAIT", "STOP_PRODUCTION"])
            | (pl.col("inserted") & (pl.col("command") == "BUILD")),
        )
        .collect()
    )
    # Shift-WAIT goes to the units leaving the factory, not the production queue.
    controls = commands.filter(
        ~pl.col("inserted").fill_null(False),
        pl.col("command").ne("WAIT") | (pl.col("options") & replay_tables.SHIFT == 0),
        pl.col("command").ne("REPEAT") | pl.col("params").list.first().is_in([0.0, 1.0]),
    )
    targeted = (
        builders.command_units(controls.lazy(), source.scan(replay_tables.SELECTIONS, [replay]))
        .select(
            "frame",
            "seq",
            "command",
            pl.col("targets").alias("builder_id"),
            (pl.col("params").list.first() == 1).alias("on"),
        )
        .explode("builder_id")
        .collect()
    )
    positions = commands.filter(
        pl.col("inserted"), pl.col("insert_options") & replay_tables.OPTION["alt"] != 0
    ).select("seq", pl.col("insert_position").cast(pl.Int32))
    builds = orders.join(positions, on="seq", how="left").with_columns(
        alt=pl.col("options") & replay_tables.OPTION["alt"] != 0,
        internal=pl.col("options") & replay_tables.INTERNAL != 0,
    )
    return pl.concat([builds, targeted], how="diagonal_relaxed").sort("seq")


#: What the folder of a chunk is called while it is being written.
WRITING = ".writing"


def write_part(
    out: Path, arrays: Mapping[str, np.ndarray], texts: Mapping[str, str] | None = None
) -> None:
    """Write `arrays` (as ``<name>.npy``) and `texts` (as files of their names) to the
    folder `out` so that it is there whole or not at all. Files go to a temporary folder
    next to `out` and are moved into place with an atomic rename once every file is
    written."""
    writing = out.with_name(out.name + WRITING)
    shutil.rmtree(writing, ignore_errors=True)
    writing.mkdir(parents=True)
    for name, array in arrays.items():
        with open(writing / f"{name}.npy", "wb") as file:
            np.save(file, array)
    for name, text in (texts or {}).items():
        (writing / name).write_text(text)
    record_chunk(writing, destination=out)
    shutil.rmtree(out, ignore_errors=True)
    writing.rename(out)


def type_moves_of(policy_dir: Path, unit_types: Sequence[str]) -> np.ndarray:
    """Whether each unit type moves, from the units timelines of every split."""
    found = (
        pl.scan_parquet(policy_dir / "timelines" / "units" / "*.parquet")
        .group_by("unit_def")
        .agg(pl.col("moves").first())
        .collect()
    )
    moves = dict(zip(found["unit_def"].to_list(), found["moves"].to_list(), strict=True))
    return np.array([bool(moves.get(name, True)) for name in unit_types], bool)


#: The last array `part_samples` writes: a chunk that has it is complete.
LAST_ARRAY = "strategy_known"


def complete(directory: Path) -> bool:
    return not directory.name.endswith(WRITING) and (directory / f"{LAST_ARRAY}.npy").is_file()


# Stored with each chunk, including interrupted builds without a manifest.
ENEMY_DISGUISES = "enemy_disguises"
#: Stored with each chunk: which numbering of the builders' masks its samples use
#: (`mask_numbering`).
MASK_NUMBERING = "mask_numbering"
CHUNK_SETTINGS = "samples.json"
LOOK_SETTINGS = "looks.json"  # Earlier builds recorded only the sampling of looks.


def mask_numbering(mask_index: Mapping[str, int]) -> str:
    """A hash of the numbering of the builders' masks (`Inputs.mask_index`), every
    builder of it included, also those that only idle checkpoints have."""
    return hashlib.sha256(json.dumps(sorted(mask_index.items())).encode()).hexdigest() + "\n"


def check_map_inputs(
    out: Path,
    *,
    rows: str = ALL_ROWS,
    look_keep_one_in: int = looks.LOOK_KEEP_ONE_IN,
    late_share: float = LATE_SHARE,
) -> None:
    """Never mix older omniscient enemy counts or different labels into a resumed build."""
    expected = sample_settings(rows, look_keep_one_in=look_keep_one_in, late_share=late_share)
    path = out / "manifest.json"
    if path.is_file():
        check_sample_settings(path, expected)
    for split in ("train", "validation", "test"):
        for directory in (out / split).glob("*"):
            if not complete(directory):
                continue
            if not (directory / ENEMY_DISGUISES).is_file():
                raise ValueError(
                    f"{directory} predates enemy disguises in map inputs. "
                    "Prepare samples in a fresh output directory."
                )
            has_looks = (directory / f"{LOOK_LEFT}.npy").is_file()
            if has_looks != (rows == LOOK_ROWS):
                raise ValueError(f"{directory}: rows differ. Use a fresh output directory.")
            check_sample_settings(directory / CHUNK_SETTINGS, expected)


def check_sample_settings(path: Path, expected: Mapping[str, Any]) -> dict:
    saved = read_record(path) if path.is_file() else {}
    if (
        saved.get("rows") not in ROWS
        or saved.get("rows") != expected.get("rows")
        or saved.get("settings") != expected.get("settings")
        or saved.get("looks") != expected.get("looks")
        or (saved.get("rows") == LOOK_ROWS and type(saved["looks"]["keep_one_in"]) is not int)
    ):
        raise ValueError(f"{path}: unknown or changed settings. Use a fresh output directory.")
    return saved


def sample_settings(rows: str, *, look_keep_one_in: int, late_share: float) -> dict[str, Any]:
    return {
        "rows": rows,
        **({"looks": _look_settings(look_keep_one_in)} if rows == LOOK_ROWS else {}),
        "settings": {
            "factory_playback": "queue-controls-v1",
            "max_units": MAX_UNITS,
            "max_features": MAX_FEATURES,
            "max_spots": MAX_SPOTS,
            "sequence": SEQUENCE,
            "grid": GRID,
            "cell": CELL,
            "late_frame": LATE_FRAME,
            "late_share": late_share,
            "friendly_build_progress": True,
            "v5_numeric": list(V5_NUMERIC),
            "enemy_disguises": True,
            "global_awareness_numeric": list(GLOBAL_AWARENESS_NUMERIC),
            "idle_numeric": list(memory_views_sql.IDLE_SCALARS),
            "wreck_numeric": list(WRECK_NUMERIC),
            "loss_numeric": list(memory_views_sql.LOSS_NUMERIC),
            "wreck_near": WRECK_NEAR,
            "max_remembered": MAX_REMEMBERED,
            "max_lost": MAX_LOST,
            "lost_frames": memory_views_sql.LOST_FRAMES,
            "radius_edges": list(RADIUS_EDGES),
            "mobile_stay": {
                "start_offset_frames": MOBILE_STAY_START,
                "interval_frames": MOBILE_STAY_INTERVAL,
                "subsample_mod": MOBILE_STAY_MOD,
                "sample_weight": MOBILE_STAY_MOD,
            },
            "stay_idle": {
                "start_offset_frames": factory_state.IDLE_START_OFFSET,
                "interval_frames": factory_state.IDLE_INTERVAL,
                "subsample_mod": factory_state.IDLE_SUBSAMPLE_MOD,
                "sample_weight": factory_state.IDLE_SAMPLE_WEIGHT,
            },
        },
    }


def _look_settings(keep_one_in: int) -> dict[str, object]:
    return {**looks.LOOK_GRID.to_json(), "keep_one_in": keep_one_in}


def renumber_masks(part: Path, inputs: Inputs, out: Path, late_share: float = 1.0) -> None:
    """Write the builders' masks of the samples of `part` again, numbered as `inputs`, for
    the steps `part_samples` kept with `late_share`. The idle checkpoints that follow the
    steps keep their masks, since the steps do not name their builders; a chunk with idle
    checkpoints written with another numbering (`MASK_NUMBERING`), or without one, has to
    be written again."""
    numbering = mask_numbering(inputs.mask_index)
    if (out / f"{LOOK_LEFT}.npy").is_file():
        if _saved_numbering(out) != numbering:
            raise RuntimeError(f"{out}: the masks are numbered anew; write the chunk again")
        return
    steps = kept_steps(
        pl.read_parquet(
            part, columns=[*PLAYER, "split", "step_idx", "frame", "game_version", "builder_unit"]
        )
        .filter(pl.col("step_idx").is_not_null())
        .sort(*PLAYER, "step_idx"),
        late_share,
    )
    keys = [
        f"{game}|{unit}" for game, unit in steps.select("game_version", "builder_unit").iter_rows()
    ]
    masks = np.load(out / "mask.npy")
    if masks.shape[0] < len(keys):
        raise RuntimeError(f"{out}: the samples do not match the steps of {part}")
    if len(masks) > len(keys) and _saved_numbering(out) != numbering:
        raise RuntimeError(f"{out}: the masks are numbered anew; write the chunk again")
    masks[: len(keys)] = [inputs.mask_index.get(key, 0) for key in keys]
    np.save(out / "mask.npy", masks)
    (out / MASK_NUMBERING).write_text(numbering)


def _saved_numbering(chunk: Path) -> str | None:
    path = chunk / MASK_NUMBERING
    return path.read_text() if path.is_file() else None


def prepare(
    table_dir: Path,
    policy_dir: Path,
    inputs_file: Path | None,
    out: Path,
    workers: int,
    games_per_chunk: int = GAMES_PER_CHUNK,
    steps_dir: Path | None = None,
    late_share: float = LATE_SHARE,
    log=lambda message: print(message, file=sys.stderr, flush=True),
    sql_threads: int = SQL_THREADS,
    sql_memory: str = SQL_MEMORY,
    states: Path | None = None,
    content_dir: Path | None = None,
    clean_games: Path | None = None,
    games: set[int] | None = None,
    *,
    verified_chunks: bool = False,
    replay_tables_dir: Path | None = None,
    numbered_as: Path | None = None,
    rows: str = ALL_ROWS,
    look_keep_one_in: int = looks.LOOK_KEEP_ONE_IN,
) -> dict[str, Any]:
    """Write the samples of the clean players (by the clean-games table `clean_games`, by
    default `reason8.openings.clean.dataset_dir`) of every split of the decision table
    `table_dir` and the policy table `policy_dir` to `out`, with the inputs of
    `inputs_file` (by default the definition the models share), using `workers`
    processes; the manifest written next to them; with `games`, only those games. The
    training split keeps its steps after `LATE_FRAME` at `late_share`. Each process has
    `sql_threads` threads and `sql_memory` of memory for DuckDB besides. The build progress
    of structures comes from the state tables in `states` (by default `state_dir`), those
    the policy table was built from, and the replays' commands from the replay tables in
    `replay_tables_dir`.

    The steps are written to `steps_dir` (default: a new directory under the data
    directory's scratch) and removed at the end. A run that stopped is resumed by giving
    its `steps_dir`. The saved steps must match the record written after the last file.
    A verified rebuild can keep complete chunks with their original masks. With
    `numbered_as`, an earlier sample folder, the samples are numbered as its samples, so
    that both can be read as one set (`reason8.policy.sample_set`). With `rows`
    `LOOK_ROWS` only the looks at idle units are written, to be read beside a folder of
    every step of the same games."""
    if rows not in ROWS:
        raise ValueError(f"rows must be one of {', '.join(ROWS)}, not {rows!r}")
    if type(look_keep_one_in) is not int or look_keep_one_in <= 0:
        raise ValueError("look_keep_one_in must be a positive integer")
    check_map_inputs(out, rows=rows, look_keep_one_in=look_keep_one_in, late_share=late_share)
    started = time.monotonic()
    definition = inputs_and_answers.load(inputs_file)
    inputs = make_inputs(definition, policy_dir, numbered_as)
    groups = sorted({entry.group for entry in definition.inputs} - {HISTORY_GROUP})
    type_moves = type_moves_of(policy_dir, inputs.unit_types)
    scratch = steps_dir or data_dir() / "scratch" / f"policy-steps-{os.getpid()}"
    kept_players = check_player_selection(
        policy_dir, out, steps_dir=scratch, clean_games=clean_games, games=games
    )
    kept_games = {match_id for match_id, _ in kept_players}
    log(f"{len(kept_players)} clean players in {len(kept_games)} games")
    steps_record = scratch / "steps.json"
    if not _steps_complete(scratch, out):
        log(f"writing the steps to {scratch}")
        load_builder_steps(
            table_dir,
            groups,
            games_per_chunk=games_per_chunk,
            order_view=True,
            parts_dir=scratch,
            match_ids=kept_games,
            player_keys=kept_players,
        )
        write_record(steps_record, _steps_record(scratch, out))
    parts = sorted(scratch.glob("part-*.parquet"))
    log(f"{len(parts)} steps files in {time.monotonic() - started:.0f} s")
    done = [part for part in parts if complete(out / part.stem.split("-")[1] / part.stem)]
    if done:
        # A rebuild checked the exact inputs and arrays. Reconstructing masks from
        # the steps would lose the extra rows for factories that stayed idle.
        if not verified_chunks:
            for part in done:
                renumber_masks(part, inputs, out / part.stem.split("-")[1] / part.stem, late_share)
        log(f"{len(done)} chunks already done")
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    context = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        futures = []
        for part in parts:
            if part in done:
                continue
            split = part.stem.split("-")[1]
            futures.append(
                pool.submit(
                    part_samples,
                    part,
                    policy_dir,
                    inputs,
                    out / split / part.stem,
                    type_moves,
                    late_share,
                    sql_threads,
                    sql_memory,
                    states,
                    content_dir,
                    replay_tables_dir,
                    rows,
                    look_keep_one_in,
                )
            )
        idle_label = LOOK_ROWS if rows == LOOK_ROWS else STAY_IDLE
        for future in futures:
            result = future.result()
            results.append(result)
            log(
                f"{result['part']}: {result['samples']} samples "
                f"({result.get('idle_samples', 0)} {idle_label}) in {result['seconds']:.0f} s"
            )
    for part in parts:
        part.unlink()
    steps_record.unlink()
    (scratch / "selection.sha256").unlink()
    scratch.rmdir()
    shutil.rmtree(out / SQL_TEMPORARY, ignore_errors=True)
    sampled_players = set()
    for part in parts:
        directory = out / part.stem.split("-")[1] / part.stem
        keys = pl.DataFrame({name: np.load(directory / f"{name}.npy") for name in PLAYER})
        sampled_players.update(keys.unique().iter_rows())
    manifest = {
        "format": FORMAT,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": _code_version(),
        "decision_table": str(table_dir.name),
        "policy_table": str(policy_dir.name),
        "state": str((states or state_dir()).name),
        "clean_games": {
            "table": str(clean_games or clean.dataset_dir()),
            "games": len({match_id for match_id, _ in sampled_players}),
            "players": len(sampled_players),
        },
        "inputs_and_answers": definition.name,
        **sample_settings(rows, look_keep_one_in=look_keep_one_in, late_share=late_share),
        "inputs": inputs.to_json(),
        "samples": {
            split: sum(
                np.load(directory / "what.npy", mmap_mode="r").shape[0]
                for directory in sorted((out / split).iterdir())
                if complete(directory)
            )
            for split in ("train", "validation", "test")
            if (out / split).is_dir()
        },
        "seconds": time.monotonic() - started,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _steps_complete(scratch: Path, out: Path) -> bool:
    record = scratch / "steps.json"
    if not record.is_file():
        if any(scratch.glob("part-*.parquet")):
            raise stale(scratch, "missing steps record")
        return False
    if read_record(record) != _steps_record(scratch, out):
        raise stale(scratch, "changed or incomplete steps")
    return True


def _steps_record(scratch: Path, out: Path) -> dict[str, str]:
    return {
        "build": fingerprint([out / MARKER], contents=True),
        "parts": fingerprint(scratch.glob("part-*.parquet")),
    }


def check_player_selection(
    policy_dir: Path,
    out: Path,
    *,
    steps_dir: Path | None = None,
    clean_games: Path | None = None,
    games: set[int] | None = None,
) -> set[tuple[int, int]]:
    table_games = pl.read_parquet(policy_dir / "games.parquet", columns=["match_id"])["match_id"]
    if games is not None:
        table_games = table_games.filter(table_games.is_in(list(games)))
    players = clean.clean_player_keys(table_games, resimulated=True, directory=clean_games)
    selection = hashlib.sha256(json.dumps(sorted(players)).encode()).hexdigest()
    _check_selection(out, selection)
    if steps_dir is not None:
        _check_selection(steps_dir, selection)
    return players


def _check_selection(directory: Path, selection: str) -> None:
    marker = directory / "selection.sha256"
    if marker.is_file() and marker.read_text().strip() == selection:
        return
    if (
        (directory / "manifest.json").is_file()
        or any(directory.glob("part-*.parquet"))
        or any(directory.glob("*/part-*"))
    ):
        raise ValueError(
            f"{directory}: unknown or changed players. Use fresh steps and output directories."
        )
    directory.mkdir(parents=True, exist_ok=True)
    marker.write_text(selection + "\n")
