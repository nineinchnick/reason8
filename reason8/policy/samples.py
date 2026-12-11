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
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.context import (
    builders,
    factory_state,
    inputs_and_answers,
    queue_cancel,
    team_views_sql,
    views_sql,
)
from reason8.context.builder_measure import HISTORY_GROUP, load_builder_steps
from reason8.context.entities import ALLY, BUILD_SCHEMA, FREE, OWN, TAKEN_OWN, build_rows
from reason8.context.factory_state import (
    IDLE_SAMPLE_WEIGHT,
    STAY_IDLE,
    V5_NUMERIC,
    FactoryTimeline,
    IdleCheckpoint,
    play_back_factories,
    unfinished_structure_scalars,
    unit_metal_costs,
)
from reason8.context.global_awareness import (
    GLOBAL_AWARENESS_NUMERIC,
    global_awareness_scalars,
    unit_awareness_traits,
)
from reason8.context.inputs_and_answers import CATEGORICAL, InputsAndAnswers
from reason8.context.policy_loader import PolicyDataset
from reason8.context.queue_cancel import (
    QUEUE_CANCEL_NUMERIC,
    QueueCancelCheckpoint,
    extract_queue_cancel_checkpoints,
)
from reason8.context.table import OTHER, PLAYER, RESOURCES, state_dir, state_stem
from reason8.headless import tables as state_tables
from reason8.models.ngram import START, UNKNOWN
from reason8.openings.dataset import _code_version
from reason8.openings.extract import unit_role
from reason8.paths import data_dir
from reason8.replays.replay import GAME_SPEED

#: The folder `prepare` writes the samples to under the data directory's cache. Its
#: samples add the five compact unfinished-build and factory-busyness scalars,
#: factory-only ``stay_idle`` checkpoints, and the split ``reclaim_unit`` answer on top
#: of v4.
NAME = "policy_samples_v5"
RECLAIM_UNIT_ANSWER = "reclaim_unit"
FORMAT = "reason8.policy-samples/4"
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
) = range(12)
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


def make_inputs(definition: InputsAndAnswers, policy_dir: Path) -> Inputs:
    """The inputs of the `definition` and the policy table in `policy_dir`."""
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
    for name in (*V5_NUMERIC, *GLOBAL_AWARENESS_NUMERIC, *QUEUE_CANCEL_NUMERIC):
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
    reclaim_unit_keys = set(
        builder_types.filter(
            pl.col("builder_kind").is_in([builders.COMMANDER, builders.CONSTRUCTION])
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
        if (game, unit) in factory_keys:
            allowed_set.add(index[STAY_IDLE])
        elif (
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
        "batch_size": np.zeros(count, np.int16),
        "sample_weight": np.ones(count, np.float32),
        "cancel_label": np.full(count, -1, np.int8),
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


def game_samples(
    steps: pl.DataFrame,
    orders: pl.DataFrame,
    game,
    inputs: Inputs,
    type_moves: np.ndarray,
    arrays: dict[str, np.ndarray],
    offset: int,
    *,
    type_metal_costs: np.ndarray | None = None,
    type_can_fly: np.ndarray | None = None,
    type_armed: np.ndarray | None = None,
    factory_timeline: FactoryTimeline | None = None,
    v5_scalars: np.ndarray | None = None,
    awareness_scalars: np.ndarray | None = None,
) -> None:
    """Fill the rows `offset` onwards of `arrays` with the samples of one game's `steps`
    (sorted as stored), from its policy-table `orders` (order view) and its entities.

    When `v5_scalars` is provided (shape ``(total_samples, 5)``), also fills the five
    raw v5 numeric scalars (`V5_NUMERIC`) for each step from the full team view and
    `factory_timeline`. When `awareness_scalars` is provided (shape ``(total_samples, 12)``),
    also fills the 12 raw global awareness numeric scalars (`GLOBAL_AWARENESS_NUMERIC`).
    """
    answer_index = {answer: position for position, answer in enumerate(inputs.answers)}
    unknown = answer_index[UNKNOWN]
    extractors = set(inputs.extractors)
    orders = orders.sort("player_slot", "decision_index")
    rows = orders.to_dicts()
    position = {(row["player_slot"], row["decision_index"]): k for k, row in enumerate(rows)}
    metal_incomes = (
        steps["metal_income"].cast(pl.Float32).fill_null(0.0).to_numpy()
        if "metal_income" in steps.columns
        else np.zeros(steps.height, dtype=np.float32)
    )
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
        if v5_scalars is not None and type_metal_costs is not None:
            rem, heavy, seconds = unfinished_structure_scalars(
                units, type_moves, type_metal_costs, float(metal_incomes[row_index])
            )
            busy, idle = (
                factory_timeline.counts_at(
                    int(slot),
                    int(state_frame),
                    exclude_unit_id=int(builder_id) if builder_id is not None else None,
                )
                if factory_timeline is not None
                else (0, 0)
            )
            v5_scalars[sample] = (rem, heavy, seconds, float(busy), float(idle))
        if (
            awareness_scalars is not None
            and type_metal_costs is not None
            and type_can_fly is not None
            and type_armed is not None
        ):
            awareness_scalars[sample] = global_awareness_scalars(
                units, type_moves, type_metal_costs, type_can_fly, type_armed
            )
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
        can_reclaim_unit = builder_kinds is None or builder_kinds[row_index] in (
            builders.COMMANDER,
            builders.CONSTRUCTION,
        )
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
                # Non-constructor/commander, enemy, ally, and mobile-unit reclaims do not map
                # to own-structure reclaim_unit; keep them on "reclaim" with an unresolved
                # target so masks and the unit head stay aligned with C++ CanGive/JobTargets.
                kind = UNRESOLVED_JOB
            answer_name = RECLAIM_UNIT_ANSWER if kind == RECLAIM_UNIT else row["answer"]
            arrays["orders_what"][sample, step] = answer_index.get(answer_name, unknown)
            arrays["orders_kind"][sample, step] = kind
            arrays["orders_stop"][sample, step] = int(row["in_batch"] >= row["batch_size"] - 1)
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
            elif kind == STRUCTURE and where is not None:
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


def idle_checkpoint_samples(
    checkpoints: Sequence[IdleCheckpoint],
    match_id: int,
    game_version: str,
    game_steps: pl.DataFrame,
    factory_orders: pl.DataFrame,
    resources: pl.DataFrame,
    builder_info: Mapping[str, tuple[str, float]],
    game,
    inputs: Inputs,
    type_moves: np.ndarray,
    type_metal_costs: np.ndarray,
    factory_timeline: FactoryTimeline,
    arrays: dict[str, np.ndarray],
    offset: int,
    idle_numeric: np.ndarray,
    idle_categorical: np.ndarray,
    idle_meta: dict[str, np.ndarray],
    idle_offset: int,
    *,
    type_can_fly: np.ndarray | None = None,
    type_armed: np.ndarray | None = None,
) -> None:
    """Fill entity, order, vector, and metadata arrays for one game's idle-factory
    checkpoints (`STAY_IDLE`)."""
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
    factory_kind_idx = kind_index[builders.FACTORY]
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

    # Index resources per team for fast asof lookup.
    res_frames: dict[int, list[int]] = {}
    res_values: dict[int, np.ndarray] = {}
    if resources.height > 0:
        present_res = [name for name in RESOURCES if name in resources.columns]
        for (team,), group in resources.sort("frame").group_by("team", maintain_order=True):
            team_int = int(team)
            res_frames[team_int] = group["frame"].to_list()
            res_values[team_int] = np.column_stack(
                [group[name].cast(pl.Float32).fill_null(0.0).to_numpy() for name in present_res]
            )
        res_col_indices = [numeric_index.get(name, -1) for name in present_res]
        metal_income_res_pos = (
            present_res.index("metal_income") if "metal_income" in present_res else -1
        )
    else:
        res_col_indices = []
        metal_income_res_pos = -1

    v5_col_indices = [numeric_index.get(name, -1) for name in V5_NUMERIC]
    awareness_col_indices = [numeric_index.get(name, -1) for name in GLOBAL_AWARENESS_NUMERIC]
    step_idx_col = numeric_index.get("step_idx", -1)
    time_s_col = numeric_index.get("time_s", -1)
    builder_moves_col = numeric_index.get("builder_moves", -1)
    builder_bp_col = numeric_index.get("builder_build_power", -1)
    skill_col = numeric_index.get("skill", -1)

    views: dict[tuple[int, int], Any] = {}
    for idx, checkpoint in enumerate(checkpoints):
        sample = offset + idx
        idle_row = idle_offset + idx
        slot = checkpoint.team
        state_frame = max(checkpoint.frame - 1, 0)
        key = (state_frame, slot)
        if key not in views:
            views = {key: game.at(*key)}
        view = views[key]
        units = view.units

        entity_arrays(view, (checkpoint.x, checkpoint.z), type_moves, arrays, sample)
        arrays["orders_what"][sample, 0] = stay_idle_idx
        arrays["orders_kind"][sample, 0] = FACTORY
        arrays["orders_stop"][sample, 0] = 1
        arrays["batch_size"][sample] = 1
        arrays["sample_weight"][sample] = IDLE_SAMPLE_WEIGHT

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
            num_row[builder_moves_col] = 0.0
        if builder_bp_col >= 0:
            num_row[builder_bp_col] = builder_info.get(checkpoint.builder_unit, ("factory", 0.0))[1]
        static = player_static.get(slot, {})
        if skill_col >= 0:
            num_row[skill_col] = float(static.get("skill", 0.0))

        metal_income = 0.0
        t_res_frames = res_frames.get(slot)
        if t_res_frames:
            r_pos = bisect.bisect_right(t_res_frames, state_frame) - 1
            if r_pos >= 0:
                r_row = res_values[slot][r_pos]
                for col_idx, val in zip(res_col_indices, r_row, strict=True):
                    if col_idx >= 0:
                        num_row[col_idx] = val
                if metal_income_res_pos >= 0:
                    metal_income = float(r_row[metal_income_res_pos])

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

        rem, heavy, seconds = unfinished_structure_scalars(
            units, type_moves, type_metal_costs, metal_income
        )
        busy, idle = factory_timeline.counts_at(
            slot, state_frame, exclude_unit_id=checkpoint.unit_id
        )
        for col_idx, val in zip(
            v5_col_indices, (rem, heavy, seconds, float(busy), float(idle)), strict=True
        ):
            if col_idx >= 0:
                num_row[col_idx] = val
        if type_can_fly is not None and type_armed is not None:
            awareness_vals = global_awareness_scalars(
                units, type_moves, type_metal_costs, type_can_fly, type_armed
            )
            for col_idx, val in zip(awareness_col_indices, awareness_vals, strict=True):
                if col_idx >= 0:
                    num_row[col_idx] = val

        idle_numeric[idle_row] = signed_log(np.nan_to_num(num_row)).astype(np.float16)

        cat_values = {
            "faction": static.get("faction"),
            "map": static.get("map"),
            "position": static.get("position"),
            "role": static.get("role"),
            "previous_1": prev_1,
            "builder_kind": builders.FACTORY,
            "builder_role": unit_role(checkpoint.builder_unit),
            "builder_previous": builder_prev,
        }
        for col_pos, (cat_name, mapping, default_code) in enumerate(categorical_maps):
            raw_value = cat_values.get(cat_name)
            idle_categorical[idle_row, col_pos] = (
                mapping.get(str(raw_value), default_code) if raw_value is not None else default_code
            )

        idle_meta["match_id"][idle_row] = match_id
        idle_meta["player_slot"][idle_row] = slot
        idle_meta["step_idx"][idle_row] = cur_step_idx
        idle_meta["frame"][idle_row] = checkpoint.frame
        idle_meta["what"][idle_row] = stay_idle_idx
        idle_meta["mask"][idle_row] = inputs.mask_index.get(
            f"{game_version}|{checkpoint.builder_unit}", 0
        )
        idle_meta["builder_kind"][idle_row] = factory_kind_idx
        idle_meta["map"][idle_row] = map_index.get(static.get("map"), -1)
        idle_meta["in_opening"][idle_row] = 0
        idle_meta["clicked"][idle_row] = 1


def queue_cancel_checkpoint_samples(
    checkpoints: Sequence[QueueCancelCheckpoint],
    match_id: int,
    game_version: str,
    game_steps: pl.DataFrame,
    resources: pl.DataFrame,
    builder_info: Mapping[str, tuple[str, float]],
    game,
    inputs: Inputs,
    type_moves: np.ndarray,
    type_metal_costs: np.ndarray,
    factory_timeline: FactoryTimeline,
    arrays: dict[str, np.ndarray],
    offset: int,
    cancel_numeric: np.ndarray,
    cancel_categorical: np.ndarray,
    cancel_meta: dict[str, np.ndarray],
    cancel_offset: int,
    *,
    type_can_fly: np.ndarray | None = None,
    type_armed: np.ndarray | None = None,
) -> None:
    """Fill entity, vector, label, and metadata arrays for one game's mobile-builder
    queue-cancellation checkpoints."""
    if not checkpoints:
        return
    numeric_index = {name: pos for pos, name in enumerate(inputs.numeric)}
    categorical_maps = [
        (name, {value: code for code, value in enumerate(values)}, len(values))
        for name, values in inputs.categorical.items()
    ]
    kind_index = {kind: position for position, kind in enumerate(BUILDER_KINDS)}
    map_index = {name: position for position, name in enumerate(inputs.maps)}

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

    ordered_cols = [name for name in inputs.numeric if name.startswith("ordered_")]
    ordered_col_indices = [numeric_index[name] for name in ordered_cols]
    player_static: dict[int, dict[str, Any]] = {}
    player_frames: dict[int, list[int]] = {}
    player_history: dict[int, list[tuple[int, str, str, np.ndarray]]] = {}
    builder_prev_frames: dict[int, list[int]] = {}
    builder_prev_answers: dict[int, list[str]] = {}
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
        if "builder_id" in group.columns:
            for bid, bframe, bunit in (
                group.filter(pl.col("builder_id").is_not_null(), pl.col("unit").is_not_null())
                .sort("frame")
                .select("builder_id", "frame", "unit")
                .iter_rows()
            ):
                builder_prev_frames.setdefault(int(bid), []).append(int(bframe))
                builder_prev_answers.setdefault(int(bid), []).append(str(bunit))

    res_frames: dict[int, list[int]] = {}
    res_values: dict[int, np.ndarray] = {}
    if resources.height > 0:
        present_res = [name for name in RESOURCES if name in resources.columns]
        for (team,), group in resources.sort("frame").group_by("team", maintain_order=True):
            team_int = int(team)
            res_frames[team_int] = group["frame"].to_list()
            res_values[team_int] = np.column_stack(
                [group[name].cast(pl.Float32).fill_null(0.0).to_numpy() for name in present_res]
            )
        res_col_indices = [numeric_index.get(name, -1) for name in present_res]
        metal_income_res_pos = (
            present_res.index("metal_income") if "metal_income" in present_res else -1
        )
    else:
        res_col_indices = []
        metal_income_res_pos = -1

    v5_col_indices = [numeric_index.get(name, -1) for name in V5_NUMERIC]
    awareness_col_indices = [numeric_index.get(name, -1) for name in GLOBAL_AWARENESS_NUMERIC]
    cancel_col_indices = [numeric_index.get(name, -1) for name in QUEUE_CANCEL_NUMERIC]
    step_idx_col = numeric_index.get("step_idx", -1)
    time_s_col = numeric_index.get("time_s", -1)
    builder_moves_col = numeric_index.get("builder_moves", -1)
    builder_bp_col = numeric_index.get("builder_build_power", -1)
    skill_col = numeric_index.get("skill", -1)

    views: dict[tuple[int, int], Any] = {}
    for idx, checkpoint in enumerate(checkpoints):
        sample = offset + idx
        cancel_row = cancel_offset + idx
        slot = checkpoint.team
        state_frame = max(checkpoint.frame - 1, 0)
        key = (state_frame, slot)
        if key not in views:
            views = {key: game.at(*key)}
        view = views[key]
        units = view.units

        centre = (0.0, 0.0)
        if units["unit_id"].size > 0:
            matches = np.flatnonzero(units["unit_id"] == checkpoint.unit_id)
            if matches.size > 0:
                pos_idx = int(matches[0])
                centre = (float(units["x"][pos_idx]), float(units["z"][pos_idx]))

        entity_arrays(view, centre, type_moves, arrays, sample)
        arrays["cancel_label"][sample] = checkpoint.cancel
        arrays["sample_weight"][sample] = checkpoint.sample_weight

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

        b_frames = builder_prev_frames.get(checkpoint.unit_id)
        if b_frames:
            b_pos = bisect.bisect_left(b_frames, checkpoint.frame) - 1
            builder_prev = builder_prev_answers[checkpoint.unit_id][b_pos] if b_pos >= 0 else START
        else:
            builder_prev = START

        default_kind = (
            builders.COMMANDER
            if "com" in unit_role(checkpoint.builder_unit)
            else builders.CONSTRUCTION
        )
        b_kind, b_power = builder_info.get(checkpoint.builder_unit, (default_kind, 0.0))

        num_row = np.zeros(len(inputs.numeric), dtype=np.float32)
        if step_idx_col >= 0:
            num_row[step_idx_col] = float(cur_step_idx)
        for col_idx, val in zip(ordered_col_indices, ordered_vec, strict=True):
            num_row[col_idx] = val
        if time_s_col >= 0:
            num_row[time_s_col] = checkpoint.frame / GAME_SPEED
        if builder_moves_col >= 0:
            num_row[builder_moves_col] = 1.0
        if builder_bp_col >= 0:
            num_row[builder_bp_col] = b_power
        static = player_static.get(slot, {})
        if skill_col >= 0:
            num_row[skill_col] = float(static.get("skill", 0.0))

        metal_income = 0.0
        t_res_frames = res_frames.get(slot)
        if t_res_frames:
            r_pos = bisect.bisect_right(t_res_frames, state_frame) - 1
            if r_pos >= 0:
                r_row = res_values[slot][r_pos]
                for col_idx, val in zip(res_col_indices, r_row, strict=True):
                    if col_idx >= 0:
                        num_row[col_idx] = val
                if metal_income_res_pos >= 0:
                    metal_income = float(r_row[metal_income_res_pos])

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

        rem, heavy, seconds = unfinished_structure_scalars(
            units, type_moves, type_metal_costs, metal_income
        )
        busy, idle = factory_timeline.counts_at(slot, state_frame)
        for col_idx, val in zip(
            v5_col_indices, (rem, heavy, seconds, float(busy), float(idle)), strict=True
        ):
            if col_idx >= 0:
                num_row[col_idx] = val
        if type_can_fly is not None and type_armed is not None:
            awareness_vals = global_awareness_scalars(
                units, type_moves, type_metal_costs, type_can_fly, type_armed
            )
            for col_idx, val in zip(awareness_col_indices, awareness_vals, strict=True):
                if col_idx >= 0:
                    num_row[col_idx] = val
        for col_idx, val in zip(cancel_col_indices, checkpoint.scalars(), strict=True):
            if col_idx >= 0:
                num_row[col_idx] = val

        cancel_numeric[cancel_row] = signed_log(np.nan_to_num(num_row)).astype(np.float16)

        cat_values = {
            "faction": static.get("faction"),
            "map": static.get("map"),
            "position": static.get("position"),
            "role": static.get("role"),
            "previous_1": prev_1,
            "builder_kind": b_kind,
            "builder_role": unit_role(checkpoint.builder_unit),
            "builder_previous": builder_prev,
        }
        for col_pos, (cat_name, mapping, default_code) in enumerate(categorical_maps):
            raw_value = cat_values.get(cat_name)
            cancel_categorical[cancel_row, col_pos] = (
                mapping.get(str(raw_value), default_code) if raw_value is not None else default_code
            )

        cancel_meta["match_id"][cancel_row] = match_id
        cancel_meta["player_slot"][cancel_row] = slot
        cancel_meta["step_idx"][cancel_row] = cur_step_idx
        cancel_meta["frame"][cancel_row] = checkpoint.frame
        cancel_meta["what"][cancel_row] = -1
        cancel_meta["mask"][cancel_row] = inputs.mask_index.get(
            f"{game_version}|{checkpoint.builder_unit}", 0
        )
        cancel_meta["builder_kind"][cancel_row] = kind_index.get(b_kind, 0)
        cancel_meta["map"][cancel_row] = map_index.get(static.get("map"), -1)
        cancel_meta["in_opening"][cancel_row] = 0
        cancel_meta["clicked"][cancel_row] = 1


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
) -> dict[str, Any]:
    """The samples of one steps file `part` (one split, a chunk of games), written to the
    directory `out` as one NumPy file per array; their count and how long it took. The
    training split keeps the steps after `LATE_FRAME` at `late_share` (`kept_steps`). What
    a team had at each step comes from DuckDB, `GAMES_PER_RUN` games at a time, with
    `sql_threads` threads and `sql_memory` of memory, and the build progress of its
    structures from the state tables in `states` (by default `state_dir`)."""
    states = states or state_dir()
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
        .select("match_id", "player_slot", "frame", "builder_id", "unit", "count")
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
    factory_defs_by_game: dict[str, set[str]] = {}
    builder_info_by_game: dict[str, dict[str, tuple[str, float]]] = {}
    for game_ver, unit_def, builder_unit, b_kind, bp in builder_types_table.select(
        "game", "unit_def", "builder_unit", "builder_kind", "build_power"
    ).iter_rows():
        builder_info_by_game.setdefault(game_ver, {})[builder_unit] = (b_kind, float(bp))
        if b_kind == builders.FACTORY:
            factory_defs_by_game.setdefault(game_ver, set()).add(unit_def)
            factory_defs_by_game[game_ver].add(builder_unit)

    # Play back factory queues and extract subsampled idle-factory and queue-cancel checkpoints.
    timelines: dict[int, FactoryTimeline] = {}
    idle_by_game: dict[int, list[IdleCheckpoint]] = {}
    cancel_by_game: dict[int, list[QueueCancelCheckpoint]] = {}
    resources_by_game: dict[int, pl.DataFrame] = {}
    players_by_game = {
        int(match_id): set(group["player_slot"].unique().to_list())
        for (match_id,), group in steps.group_by("match_id")
    }
    extra_moment_rows: list[tuple[int, int, int]] = []
    for match_id in games:
        meta = game_meta[match_id]
        replay = str(meta["replay"])
        game_ver = str(meta["game"])
        stem = state_stem(states, replay)
        events_df = pl.read_parquet(state_tables.table_path(stem, "events"))
        game_row = pl.read_parquet(
            state_tables.table_path(stem, "game"), columns=["teams", "unit_defs", "last_frame"]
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
            factory_orders.filter(pl.col("match_id") == match_id),
            factory_defs_by_game.get(game_ver, ()),
            ally_teams,
            until_frame,
        )
        timelines[match_id] = timeline
        human_players = players_by_game.get(match_id, set())
        checkpoints = [
            cp
            for cp in timeline.idle_checkpoints(replay, subsample=True)
            if cp.team in human_players
            and (
                split != "train"
                or _keep_late_idle(match_id, cp.team, cp.unit_id, cp.frame, late_share)
            )
        ]
        idle_by_game[match_id] = checkpoints
        queues_path = state_tables.table_path(stem, "queues")
        if queues_path.is_file():
            cancel_cps = [
                cp
                for cp in extract_queue_cancel_checkpoints(
                    pl.read_parquet(queues_path),
                    events_df,
                    game_row,
                    replay,
                    subsample=True,
                    until_frame=until_frame,
                    allowed_teams=human_players,
                )
                if split != "train"
                or _keep_late_idle(match_id, cp.team, cp.unit_id, cp.frame, late_share)
            ]
        else:
            cancel_cps = []
        cancel_by_game[match_id] = cancel_cps
        if checkpoints or cancel_cps:
            resources_by_game[match_id] = pl.read_parquet(
                state_tables.table_path(stem, "resources")
            )
            for cp in checkpoints:
                extra_moment_rows.append((match_id, max(cp.frame - 1, 0), cp.team))
            for cp in cancel_cps:
                extra_moment_rows.append((match_id, max(cp.frame - 1, 0), cp.team))

    # the frames each team's entities are looked at: normal steps + extra checkpoints
    keys = ["match_id", "player_slot", "decision_index"]
    step_moments = (
        steps.select(keys)
        .join(orders.select(*keys, "state_frame"), on=keys)
        .select(
            pl.col("match_id").cast(pl.Int64),
            pl.col("state_frame").cast(pl.Int32),
            pl.col("player_slot").cast(pl.Int16).alias("team"),
        )
    )
    if extra_moment_rows:
        extra_moments = pl.DataFrame(
            extra_moment_rows,
            schema={"match_id": pl.Int64, "state_frame": pl.Int32, "team": pl.Int16},
            orient="row",
        )
        moments = pl.concat([step_moments, extra_moments]).unique()
    else:
        moments = step_moments.unique()

    normal_count = steps.height
    idle_count = sum(len(cps) for cps in idle_by_game.values())
    cancel_count = sum(len(cps) for cps in cancel_by_game.values())
    total_count = normal_count + idle_count + cancel_count
    # a directory of this chunk's own: the workers' databases must not share one
    temporary = out.parent.parent / SQL_TEMPORARY / f"{split}-{out.name}"
    temporary.mkdir(parents=True, exist_ok=True)
    connection = views_sql.connect(sql_threads, sql_memory, temporary)
    arrays = _empty(total_count)
    v5_scalars = np.zeros((normal_count, len(V5_NUMERIC)), dtype=np.float32)
    awareness_scalars = np.zeros((normal_count, len(GLOBAL_AWARENESS_NUMERIC)), dtype=np.float32)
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
    cancel_numeric = np.zeros((cancel_count, len(inputs.numeric)), dtype=np.float16)
    cancel_categorical = np.zeros((cancel_count, len(inputs.categorical)), dtype=np.int16)
    cancel_meta = {
        "match_id": np.zeros(cancel_count, dtype=np.int64),
        "player_slot": np.zeros(cancel_count, dtype=np.int16),
        "step_idx": np.zeros(cancel_count, dtype=np.int32),
        "frame": np.zeros(cancel_count, dtype=np.int32),
        "what": np.zeros(cancel_count, dtype=np.int16),
        "mask": np.zeros(cancel_count, dtype=np.int16),
        "builder_kind": np.zeros(cancel_count, dtype=np.int8),
        "map": np.zeros(cancel_count, dtype=np.int8),
        "in_opening": np.zeros(cancel_count, dtype=np.uint8),
        "clicked": np.zeros(cancel_count, dtype=np.uint8),
    }

    raw_by_game = (
        {int(mid): grp for (mid,), grp in raw_steps.group_by("match_id", maintain_order=True)}
        if late_share < 1.0
        else {}
    )
    offset = 0
    idle_offset = 0
    cancel_offset = 0
    for index, (match_id, game_steps) in enumerate(steps.group_by("match_id", maintain_order=True)):
        mid = int(match_id[0])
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
            team_views_sql.run_queries(connection)
        game = team_views_sql.GameViews(connection, mid)
        game_ver = str(game_meta[mid]["game"])
        costs = unit_metal_costs(content, game_ver, inputs.unit_types)
        can_fly, armed = unit_awareness_traits(content, game_ver, inputs.unit_types)
        timeline = timelines[mid]
        game_samples(
            game_steps,
            orders.filter(pl.col("match_id") == mid),
            game,
            inputs,
            type_moves,
            arrays,
            offset,
            type_metal_costs=costs,
            type_can_fly=can_fly,
            type_armed=armed,
            factory_timeline=timeline,
            v5_scalars=v5_scalars,
            awareness_scalars=awareness_scalars,
        )
        offset += game_steps.height
        checkpoints = idle_by_game[mid]
        if checkpoints:
            idle_checkpoint_samples(
                checkpoints,
                mid,
                game_ver,
                raw_by_game.get(mid, game_steps),
                factory_orders.filter(pl.col("match_id") == mid),
                resources_by_game[mid],
                builder_info_by_game.get(game_ver, {}),
                game,
                inputs,
                type_moves,
                costs,
                timeline,
                arrays,
                normal_count + idle_offset,
                idle_numeric,
                idle_categorical,
                idle_meta,
                idle_offset,
                type_can_fly=can_fly,
                type_armed=armed,
            )
            idle_offset += len(checkpoints)
        cancel_cps = cancel_by_game[mid]
        if cancel_cps:
            queue_cancel_checkpoint_samples(
                cancel_cps,
                mid,
                game_ver,
                raw_by_game.get(mid, game_steps),
                resources_by_game[mid],
                builder_info_by_game.get(game_ver, {}),
                game,
                inputs,
                type_moves,
                costs,
                timeline,
                arrays,
                normal_count + idle_count + cancel_offset,
                cancel_numeric,
                cancel_categorical,
                cancel_meta,
                cancel_offset,
                type_can_fly=can_fly,
                type_armed=armed,
            )
            cancel_offset += len(cancel_cps)
        del game
    connection.close()
    shutil.rmtree(temporary, ignore_errors=True)

    base_vector = vector_arrays(steps, inputs)
    numeric_index = {name: pos for pos, name in enumerate(inputs.numeric)}
    encoded_v5 = signed_log(np.nan_to_num(v5_scalars)).astype(np.float16)
    for col_offset, name in enumerate(V5_NUMERIC):
        if name in numeric_index:
            base_vector["numeric"][:, numeric_index[name]] = encoded_v5[:, col_offset]
    encoded_awareness = signed_log(np.nan_to_num(awareness_scalars)).astype(np.float16)
    for col_offset, name in enumerate(GLOBAL_AWARENESS_NUMERIC):
        if name in numeric_index:
            base_vector["numeric"][:, numeric_index[name]] = encoded_awareness[:, col_offset]
    base_meta = meta_arrays(steps, inputs)
    first_reclaim_unit = arrays["orders_kind"][:normal_count, 0] == RECLAIM_UNIT
    if first_reclaim_unit.any():
        base_meta["what"][first_reclaim_unit] = inputs.answers.index(RECLAIM_UNIT_ANSWER)
    strategies = pl.read_parquet(policy_dir / "strategies.parquet")
    if idle_count > 0 or cancel_count > 0:
        num_parts = [base_vector["numeric"]]
        cat_parts = [base_vector["categorical"]]
        if idle_count > 0:
            num_parts.append(idle_numeric)
            cat_parts.append(idle_categorical)
        if cancel_count > 0:
            num_parts.append(cancel_numeric)
            cat_parts.append(cancel_categorical)
        arrays["numeric"] = np.concatenate(num_parts, axis=0)
        arrays["categorical"] = np.concatenate(cat_parts, axis=0)
        for key in base_meta:
            meta_parts = [base_meta[key]]
            if idle_count > 0:
                meta_parts.append(idle_meta[key])
            if cancel_count > 0:
                meta_parts.append(cancel_meta[key])
            arrays[key] = np.concatenate(meta_parts, axis=0)
        all_players = pl.DataFrame(
            {"match_id": arrays["match_id"], "player_slot": arrays["player_slot"]}
        )
        arrays |= strategy_arrays(all_players, strategies, inputs.roles)
    else:
        arrays |= base_vector
        arrays |= base_meta
        arrays |= strategy_arrays(steps, strategies, inputs.roles)
    write_part(out, arrays)
    return {
        "part": out.name,
        "samples": total_count,
        "idle_samples": idle_count,
        "cancel_samples": cancel_count,
        "seconds": time.monotonic() - started,
    }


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


def renumber_masks(part: Path, inputs: Inputs, out: Path, late_share: float = 1.0) -> None:
    """Write the builders' masks of the samples of `part` again, numbered as `inputs`, for
    the steps `part_samples` kept with `late_share`."""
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
    masks = np.array([inputs.mask_index.get(key, 0) for key in keys], np.int16)
    if masks.shape != np.load(out / "mask.npy", mmap_mode="r").shape:
        raise RuntimeError(f"{out}: the samples do not match the steps of {part}")
    np.save(out / "mask.npy", masks)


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
) -> dict[str, Any]:
    """Write the samples of every split of the decision table `table_dir` and the policy
    table `policy_dir` to `out`, with the inputs of `inputs_file` (by default the definition
    the models share), using `workers` processes; the manifest written next to them. The
    training split keeps its steps after `LATE_FRAME` at `late_share`. Each process has
    `sql_threads` threads and `sql_memory` of memory for DuckDB besides. The build progress
    of structures comes from the state tables in `states` (by default `state_dir`), those
    the policy table was built from.

    The steps are written to `steps_dir` (default: a new directory under the data
    directory's scratch) and removed at the end. A run that stopped is resumed by giving
    its `steps_dir`: the steps files there are taken as they are, and the chunks whose
    samples are complete are kept, with their masks numbered again."""
    started = time.monotonic()
    definition = inputs_and_answers.load(inputs_file)
    inputs = make_inputs(definition, policy_dir)
    groups = sorted({entry.group for entry in definition.inputs} - {HISTORY_GROUP})
    type_moves = type_moves_of(policy_dir, inputs.unit_types)
    scratch = steps_dir or data_dir() / "scratch" / f"policy-steps-{os.getpid()}"
    if not any(scratch.glob("part-*.parquet")):
        log(f"writing the steps to {scratch}")
        load_builder_steps(
            table_dir,
            groups,
            games_per_chunk=games_per_chunk,
            order_view=True,
            parts_dir=scratch,
        )
    parts = sorted(scratch.glob("part-*.parquet"))
    log(f"{len(parts)} steps files in {time.monotonic() - started:.0f} s")
    done = [part for part in parts if complete(out / part.stem.split("-")[1] / part.stem)]
    for part in done:
        renumber_masks(part, inputs, out / part.stem.split("-")[1] / part.stem, late_share)
    if done:
        log(f"{len(done)} chunks already done, their masks numbered again")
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
                )
            )
        for future in futures:
            result = future.result()
            results.append(result)
            log(
                f"{result['part']}: {result['samples']} samples "
                f"({result.get('idle_samples', 0)} stay_idle, "
                f"{result.get('cancel_samples', 0)} queue_cancel) in {result['seconds']:.0f} s"
            )
    for part in parts:
        part.unlink()
    scratch.rmdir()
    shutil.rmtree(out / SQL_TEMPORARY, ignore_errors=True)
    manifest = {
        "format": FORMAT,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": _code_version(),
        "decision_table": str(table_dir.name),
        "policy_table": str(policy_dir.name),
        "state": str((states or state_dir()).name),
        "inputs_and_answers": definition.name,
        "inputs": inputs.to_json(),
        "settings": {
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
            "global_awareness_numeric": list(GLOBAL_AWARENESS_NUMERIC),
            "queue_cancel_numeric": list(QUEUE_CANCEL_NUMERIC),
            "queue_cancel": {
                "subsample_mod": queue_cancel.CANCEL_SUBSAMPLE_MOD,
                "negative_weight": queue_cancel.CANCEL_NEGATIVE_WEIGHT,
                "positive_weight": queue_cancel.CANCEL_POSITIVE_WEIGHT,
            },
            "stay_idle": {
                "start_offset_frames": factory_state.IDLE_START_OFFSET,
                "interval_frames": factory_state.IDLE_INTERVAL,
                "subsample_mod": factory_state.IDLE_SUBSAMPLE_MOD,
                "sample_weight": factory_state.IDLE_SAMPLE_WEIGHT,
            },
        },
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
