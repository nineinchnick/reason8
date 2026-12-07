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
    order of the batch follows; for a factory's order, how many units it queued and
    whether the factory was on repeat after it (`reason8.policy.factory_queue`). The
    nearest-candidate baselines of docs/research/policy-table.md are computed here on the
    full entity set, so that the policy and the baselines are scored on the same orders.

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

from reason8.context import builders, inputs_and_answers, team_views_sql, views_sql
from reason8.context.builder_measure import HISTORY_GROUP, load_builder_steps
from reason8.context.entities import ALLY, BUILD_SCHEMA, FREE, OWN, TAKEN_OWN, build_rows
from reason8.context.inputs_and_answers import CATEGORICAL, InputsAndAnswers
from reason8.context.policy_loader import PolicyDataset
from reason8.context.table import PLAYER, state_dir, state_stem
from reason8.headless import tables as state_tables
from reason8.models.ngram import UNKNOWN
from reason8.openings.dataset import _code_version
from reason8.paths import data_dir
from reason8.policy import factory_queue, factory_visits
from reason8.replays import tables as replay_tables

#: The folder `prepare` writes the samples to under the data directory's cache. Its
#: samples have the observed build progress of the team's structures under construction,
#: which those of ``policy_samples_v2`` (format 1) lack, and how many units each factory
#: order queued and whether repeat was on (`reason8.policy.factory_queue`) and the
#: factory's queue with when players come back to a busy factory and what they do there
#: (`reason8.policy.factory_visits`), which those of ``policy_samples_v4`` (format 3)
#: lack.
NAME = "policy_samples_v6"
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
#: More games a run do not fit the memory and take longer: 5 a run 72 s and more where 2
#: take 63 s for 25 games.
GAMES_PER_RUN = 2
SQL_THREADS = 4
SQL_MEMORY = "1GB"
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
    "frame",
    "kind",
    "answer",
    "unit",
    "count",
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
    numeric, categorical = [], {}
    for entry in definition.inputs:
        if entry.type == CATEGORICAL:
            categorical[entry.name] = list(entry.categories)
        else:
            numeric.append(entry.name)
    manifest = json.loads((policy_dir / "manifest.json").read_text())
    types = pl.read_parquet(policy_dir / "unit_types.parquet").sort("type")
    index = {answer: position for position, answer in enumerate(answers)}
    masks: list[list[int]] = [list(range(len(answers)))]
    mask_index: dict[str, int] = {}
    table = builders.answers_of(pl.read_parquet(policy_dir / "builder_types.parquet")).sort(
        "game", "builder_unit"
    )
    rows: dict[tuple[int, ...], int] = {}
    for game, unit, options in table.iter_rows():
        allowed = (*sorted({index[option] for option in options if option in index}),)
        allowed = (*allowed, index[UNKNOWN])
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


def batch_rows(rows: Sequence[Mapping[str, Any]], start: int) -> range:
    """The indices in `rows` (policy-table orders of a game sorted by player and
    ``decision_index``) of the orders of the sample whose step starts at `start`: the
    orders of its batch from it to the batch's end, at most `SEQUENCE`."""
    first = rows[start]
    end = min(start + SEQUENCE, len(rows))
    for index in range(start + 1, end):
        row = rows[index]
        if (
            row["player_slot"] != first["player_slot"]
            or row["batch_index"] != first["batch_index"]
            or row["in_batch"] != first["in_batch"] + index - start
        ):
            return range(start, index)
    return range(start, end)


def batch_is_visit(row: Mapping[str, Any]) -> bool:
    """Whether the batch of a sample that starts at `row` is a factory visit's
    (`with_visits`) rather than the policy table's."""
    return row.get("visit") is not None


def rows_of_visits(rows: Sequence[Mapping[str, Any]]) -> dict[int, list[int]]:
    """The indices in `rows` of each factory visit's orders (`with_visits`), in order."""
    found: dict[int, list[int]] = {}
    for index, row in enumerate(rows):
        if row.get("visit") is not None:
            found.setdefault(row["visit"], []).append(index)
    return found


def sample_batch(
    rows: Sequence[Mapping[str, Any]], start: int, visit_rows: Mapping[int, Sequence[int]]
) -> tuple[list[int], int]:
    """The indices in `rows` of the orders of the sample whose step starts at `start`, at
    most `SEQUENCE`, and the index of its batch's last order (the stop target; -1 when the
    batch goes on past the sample). A factory's batch is its visit's orders from the step
    on (`with_visits`); every other builder's is the policy table's (`batch_rows`)."""
    first = rows[start]
    if batch_is_visit(first):
        visit = visit_rows[first["visit"]]
        later = visit[visit.index(start) :]
        return later[:SEQUENCE], visit[-1]
    batch = list(batch_rows(rows, start))
    last = batch[-1] if rows[batch[-1]]["in_batch"] >= rows[batch[-1]]["batch_size"] - 1 else -1
    return batch, last


def with_visits(
    orders: pl.DataFrame, moments: Mapping[int, factory_visits.GameMoments]
) -> pl.DataFrame:
    """`orders` with ``visit``: for the factory orders that start a step and queue units
    within a player's visit to a factory (`factory_visits.Visit`), an id of the visit, so
    that the visit's steps are one batch, as a player's queue of a builder is; null for
    every other order. A step's own quick clicks are its order's quantity
    (`factory_queue`), so a visit's batch has one order per step."""
    visits = pl.DataFrame(
        [
            (match_id, visit.player_slot, visit.factory, visit.start, visit.end)
            for match_id, found in moments.items()
            for visit in found.visits
        ],
        schema={
            "match_id": pl.Int64,
            "player_slot": orders.schema["player_slot"],
            "factory": pl.Int64,
            "visit_start": pl.Int32,
            "visit_end": pl.Int32,
        },
        orient="row",
    ).with_row_index("visit")
    keys = [*PLAYER, "decision_index"]
    starts = factory_queue.step_starts(orders).select(keys)
    candidates = (
        orders.join(starts, on=keys, how="semi")
        .filter(
            pl.col("kind") == "factory", pl.col("count") > 0, pl.col("builder_id").is_not_null()
        )
        .select(
            *keys,
            pl.col("builder_id").cast(pl.Int64).alias("factory"),
            pl.col("frame").cast(pl.Int32),
        )
        .sort("frame")
    )
    found = (
        candidates.join_asof(
            visits.sort("visit_start"),
            left_on="frame",
            right_on="visit_start",
            by=["match_id", "player_slot", "factory"],
            strategy="backward",
            check_sortedness=False,
        )
        .filter(pl.col("frame") <= pl.col("visit_end"))
        .select(*keys, pl.col("visit").cast(pl.Int64))
    )
    return orders.join(found, on=keys, how="left")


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
        "orders_quantity": np.full(sequence, factory_queue.NONE, np.int8),
        "orders_repeat": np.full(sequence, factory_queue.NONE, np.int8),
        "batch_size": np.zeros(count, np.int16),
        **factory_visits.queue_arrays([None] * count, [UNKNOWN]),
        "act": np.full(count, factory_visits.NONE, np.int8),
        "act_weight": np.zeros(count, np.uint8),
        "adds": np.full(count, factory_visits.NONE, np.int8),
        "visit_repeat": np.full(count, factory_visits.NONE, np.int8),
        "remove": np.full((count, factory_visits.QUEUE_SLOTS), factory_visits.NONE, np.int8),
        "moment": np.full(count, factory_visits.STEP, np.uint8),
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
) -> None:
    """Fill the rows `offset` onwards of `arrays` with the samples of one game's `steps`
    (sorted as stored), from its policy-table `orders` (order view, with the factory
    orders' ``quantity`` and ``repeat`` of `reason8.policy.factory_queue.with_targets`)
    and its entities."""
    answer_index = {answer: position for position, answer in enumerate(inputs.answers)}
    unknown = answer_index[UNKNOWN]
    extractors = set(inputs.extractors)
    orders = orders.sort("player_slot", "decision_index")
    rows = orders.to_dicts()
    position = {(row["player_slot"], row["decision_index"]): k for k, row in enumerate(rows)}
    visit_rows = rows_of_visits(rows)
    views: dict[tuple[int, int], Any] = {}
    for sample, (slot, decision) in enumerate(
        steps.select("player_slot", "decision_index").iter_rows(), start=offset
    ):
        start = position.get((slot, decision))
        if start is None:
            continue
        first = rows[start]
        key = (first["state_frame"], slot)
        if key not in views:
            views = {key: game.at(*key)}  # the steps of one frame come together
        view = views[key]
        units, features, spots = view.units, view.features, view.spots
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

        builder_id = first["builder_id"]
        not_builder = units["unit_id"] != (builder_id if builder_id is not None else -1)
        friendly_all = units["side"] <= ALLY
        batch, last = sample_batch(rows, start, visit_rows)
        visit = visit_rows.get(first["visit"]) if batch_is_visit(first) else None
        arrays["batch_size"][sample] = len(visit) if visit else first["batch_size"]
        previous: tuple[float, float] | None = None
        for step, index in enumerate(batch):
            row = rows[index]
            kind = order_kind(row, extractors)
            arrays["orders_what"][sample, step] = answer_index.get(row["answer"], unknown)
            arrays["orders_kind"][sample, step] = kind
            arrays["orders_stop"][sample, step] = int(index == last)
            arrays["orders_quantity"][sample, step] = row["quantity"]
            arrays["orders_repeat"][sample, step] = row["repeat"]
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
                    RECLAIM_UNIT: not_builder,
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


#: The builder's inputs a moment without a step (`factory_visits`) takes from the
#: factory's own last step: the others are the player's.
BUILDER_INPUTS = ("builder_kind", "builder_role", "builder_moves", "builder_build_power")


@dataclass
class Moment:
    """What a sample of a factory moment holds besides its step's vector: its kind
    (`factory_visits.STEP`, ``VISIT`` or ``POLL``), the factory's queue, and the targets."""

    kind: int
    snapshot: factory_visits.Snapshot | None
    act: int = factory_visits.NONE
    weight: int = 0
    adds: int = factory_visits.NONE
    remove: list[int] | None = None
    repeat: int = factory_visits.NONE


def visit_moment(visit: factory_visits.Visit, kind: int) -> Moment:
    """The moment of a visit to a busy factory: act, with the queue before it as the poll
    whose window it falls in sees it."""
    before = visit.before
    snapshot = factory_visits.Snapshot(
        before.slots, before.repeat, factory_visits.on_grid(before.since)
    )
    return Moment(
        kind,
        snapshot,
        act=1,
        weight=1,
        adds=int(visit.adds),
        remove=factory_visits.remove_classes(before, visit.removed),
        repeat=int(visit.repeat_after),
    )


def step_moments(
    steps: pl.DataFrame,
    orders: pl.DataFrame,
    moments: Mapping[int, factory_visits.GameMoments],
) -> list[Moment]:
    """The `Moment` of each of `steps` (sorted as stored): a factory's order has its queue
    before it, and the first order of a visit to a busy factory the visit's targets."""
    keys = ["match_id", "player_slot", "decision_index"]
    kinds = steps.select(keys).join(
        orders.select(*keys, "kind"), on=keys, how="left", maintain_order="left"
    )["kind"]
    first_add = {
        (visit.match_id, *visit.first_add): visit
        for found in moments.values()
        for visit in found.visits
        if visit.first_add is not None and visit.before.busy
    }
    found: list[Moment] = []
    for (match_id, slot, decision), kind in zip(
        steps.select(keys).iter_rows(), kinds.to_list(), strict=True
    ):
        if kind != "factory" or match_id not in moments:
            found.append(Moment(factory_visits.STEP, None))
            continue
        visit = first_add.get((match_id, slot, decision))
        if visit is not None:
            found.append(visit_moment(visit, factory_visits.STEP))
        else:
            found.append(
                Moment(factory_visits.STEP, moments[match_id].touched.get((slot, decision)))
            )
    return found


def moment_steps(
    steps: pl.DataFrame,
    orders: pl.DataFrame,
    moments: Mapping[int, factory_visits.GameMoments],
) -> tuple[pl.DataFrame, list[Moment]]:
    """The steps of the moments without one (`factory_visits`: visits to a busy factory
    without an order, and kept polls), sorted by game as `steps` are, and their `Moment`.
    Each has the columns of `steps` from the player's last step at or before it, the
    builder's (`BUILDER_INPUTS`, ``builder_unit``,
    ``builder_previous`` the factory's last answer) from the factory's last step before it,
    the moment's frame and time, and ``state_frame``, ``centre_x`` and ``centre_z`` for its
    entities; a moment without both steps is left out."""
    items: list[tuple[int, int, int, int, Moment]] = []
    for match_id, found in moments.items():
        for visit in found.visits:
            if visit.before.busy and not visit.adds:
                moment = visit_moment(visit, factory_visits.VISIT)
                items.append((match_id, visit.player_slot, visit.start, visit.factory, moment))
        for poll in found.polls:
            moment = Moment(
                factory_visits.POLL,
                poll.before,
                act=0,
                weight=factory_visits.KEEP_ONE_IN,
            )
            items.append((match_id, poll.player_slot, poll.frame, poll.factory, moment))
    keys = ["match_id", "player_slot", "decision_index"]
    with_orders = steps.join(
        orders.select(*keys, "builder_id", "builder_x", "builder_z", "state_frame"),
        on=keys,
        how="left",
    )
    wanted = pl.DataFrame(
        {
            "match_id": [item[0] for item in items],
            "player_slot": [item[1] for item in items],
            "moment_frame": [item[2] for item in items],
            "factory": [item[3] for item in items],
            "item": list(range(len(items))),
        },
        schema={
            "match_id": pl.Int64,
            "player_slot": steps.schema["player_slot"],
            "moment_frame": pl.Int32,
            "factory": pl.Int64,
            "item": pl.Int64,
        },
    )
    following = wanted.sort("moment_frame").join_asof(
        with_orders.with_columns(pl.col("frame").cast(pl.Int32)).sort("frame"),
        left_on="moment_frame",
        right_on="frame",
        by=["match_id", "player_slot"],
        strategy="backward",
        check_sortedness=False,
    )
    factory_steps = (
        with_orders.filter(pl.col("builder_id").is_not_null())
        .select(
            "match_id",
            pl.col("builder_id").cast(pl.Int64).alias("factory"),
            pl.col("frame").cast(pl.Int32).alias("factory_frame"),
            *[
                pl.col(name).alias(f"factory_{name}")
                for name in BUILDER_INPUTS
                if name in steps.columns
            ],
            pl.col("builder_unit").alias("factory_builder_unit"),
            pl.col("unit").alias("factory_answer"),
            pl.col("builder_x").alias("centre_x"),
            pl.col("builder_z").alias("centre_z"),
        )
        .sort("factory_frame")
    )
    joined = (
        following.filter(pl.col("frame").is_not_null())
        .sort("moment_frame")
        .join_asof(
            factory_steps,
            left_on="moment_frame",
            right_on="factory_frame",
            by=["match_id", "factory"],
            strategy="backward",
            check_sortedness=False,
        )
        .filter(pl.col("factory_frame").is_not_null(), pl.col("centre_x").is_not_null())
        .sort("match_id", "item")
    )
    replaced = {name: pl.col(f"factory_{name}") for name in BUILDER_INPUTS if name in steps.columns}
    replaced["builder_unit"] = pl.col("factory_builder_unit")
    if "builder_previous" in steps.columns:
        replaced["builder_previous"] = pl.col("factory_answer")
    if "time_s" in steps.columns:
        replaced["time_s"] = pl.col("moment_frame") / 30
    replaced["frame"] = pl.col("moment_frame").cast(steps.schema["frame"])
    replaced["unit"] = pl.lit(None, steps.schema["unit"])
    replaced["via"] = pl.lit(None, steps.schema["via"])
    found = joined.with_columns(
        **{name: expression.cast(steps.schema[name]) for name, expression in replaced.items()}
    )
    chosen = [items[item][4] for item in found["item"].to_list()]
    return (
        found.select(*steps.columns, "state_frame", "centre_x", "centre_z", "item"),
        chosen,
    )


def moment_entities(
    rows: pl.DataFrame,
    game,
    type_moves: np.ndarray,
    arrays: dict[str, np.ndarray],
    offset: int,
) -> None:
    """Fill the entities of rows `offset` onwards of `arrays` with those of one game's
    moment steps `rows` (`moment_steps`): around the factory, at the state frame of the
    player's step the moment's vector comes from."""
    views: dict[tuple[int, int], Any] = {}
    for sample, (state_frame, slot, x, z) in enumerate(
        rows.select("state_frame", "player_slot", "centre_x", "centre_z").iter_rows(),
        start=offset,
    ):
        key = (state_frame, slot)
        if key not in views:
            views = {key: game.at(*key)}
        entity_arrays(views[key], (float(x), float(z)), type_moves, arrays, sample)


def moment_arrays(found: Sequence[Moment], answers: Sequence[str]) -> dict[str, np.ndarray]:
    """The queue inputs and the act, adds and remove targets of samples with `found`."""
    arrays = factory_visits.queue_arrays([moment.snapshot for moment in found], answers)
    count = len(found)
    remove = np.full((count, factory_visits.QUEUE_SLOTS), factory_visits.NONE, np.int8)
    for sample, moment in enumerate(found):
        if moment.remove is not None:
            remove[sample] = moment.remove
    return arrays | {
        "act": np.array([moment.act for moment in found], np.int8),
        "act_weight": np.array([moment.weight for moment in found], np.uint8),
        "adds": np.array([moment.adds for moment in found], np.int8),
        "visit_repeat": np.array([moment.repeat for moment in found], np.int8),
        "remove": remove,
        "moment": np.array([moment.kind for moment in found], np.uint8),
    }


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
    numeric = np.column_stack(
        [steps[name].cast(pl.Float32).fill_null(0.0).to_numpy() for name in inputs.numeric]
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
    replays: replay_tables.Source | None = None,
) -> dict[str, Any]:
    """The samples of one steps file `part` (one split, a chunk of games), written to the
    directory `out` as one NumPy file per array; their count and how long it took. The
    training split keeps the steps after `LATE_FRAME` at `late_share` (`kept_steps`). What
    a team had at each step comes from DuckDB, `GAMES_PER_RUN` games at a time, with
    `sql_threads` threads and `sql_memory` of memory, and the build progress of its
    structures from the state tables in `states` (by default `state_dir`). The factory
    orders' repeat comes from the commands of the replay tables `replays` (by default
    those of the games in the replay tables' directory)."""
    states = states or state_dir()
    started = time.monotonic()
    columns = list(dict.fromkeys([*STEP_COLUMNS, *inputs.numeric, *inputs.categorical]))
    steps = kept_steps(
        pl.read_parquet(part, columns=columns)
        .filter(pl.col("step_idx").is_not_null())
        .sort(*PLAYER, "step_idx"),
        late_share,
    )
    split = steps["split"][0]
    if split not in _DATASETS:
        _DATASETS[split] = PolicyDataset(policy_dir, split, columns=["match_id"])
    dataset = _DATASETS[split]
    games = steps["match_id"].unique().sort().to_list()
    orders = (
        pl.scan_parquet(policy_dir / f"{split}.parquet")
        .filter(pl.col("match_id").is_in(games), pl.col("builder_index") == 0)
        .select(POLICY_COLUMNS)
        .collect()
    )
    repeats = factory_queue.chunk_repeats(games, policy_dir, replays)
    orders = factory_queue.chunk_targets(orders, policy_dir, split, repeats)
    factory_moments = chunk_moments(orders, repeats, policy_dir, states, games)
    orders = with_visits(orders, factory_moments)
    extra, extra_moments = moment_steps(steps, orders, factory_moments)
    if late_share < 1 and split == "train":
        keep = kept_steps(extra.with_columns(pl.lit(split).alias("split")), late_share)["item"]
        kept = set(keep.to_list())
        extra_moments = [
            moment
            for moment, item in zip(extra_moments, extra["item"].to_list(), strict=True)
            if item in kept
        ]
        extra = extra.filter(pl.col("item").is_in(list(kept)))
    # the frames each team's entities are looked at: the state frames of the steps' orders
    keys = ["match_id", "player_slot", "decision_index"]
    moments = (
        steps.select(keys)
        .join(orders.select(*keys, "state_frame"), on=keys)
        .select("match_id", "state_frame", pl.col("player_slot").alias("team"))
        .unique()
    )
    # a directory of this chunk's own: the workers' databases must not share one
    temporary = out.parent.parent / SQL_TEMPORARY / f"{split}-{out.name}"
    temporary.mkdir(parents=True, exist_ok=True)
    connection = views_sql.connect(sql_threads, sql_memory, temporary)
    arrays = _empty(steps.height + extra.height)
    offset = 0
    extra_offset = steps.height
    for index, (match_id, game_steps) in enumerate(steps.group_by("match_id", maintain_order=True)):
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
        game = team_views_sql.GameViews(connection, match_id[0])
        game_samples(
            game_steps,
            orders.filter(pl.col("match_id") == match_id[0]),
            game,
            inputs,
            type_moves,
            arrays,
            offset,
        )
        offset += game_steps.height
        game_extra = extra.filter(pl.col("match_id") == match_id[0])
        moment_entities(game_extra, game, type_moves, arrays, extra_offset)
        extra_offset += game_extra.height
        del game
    connection.close()
    shutil.rmtree(temporary, ignore_errors=True)
    if extra_offset != steps.height + extra.height:
        raise RuntimeError(f"{part}: the moments of some games were not filled")
    every = pl.concat([steps, extra.select(steps.columns)])
    arrays |= vector_arrays(every, inputs)
    arrays |= meta_arrays(every, inputs)
    arrays["what"][steps.height :] = -1  # a moment without a step answers nothing
    strategies = pl.read_parquet(policy_dir / "strategies.parquet")
    arrays |= strategy_arrays(every, strategies, inputs.roles)
    arrays |= moment_arrays(
        [*step_moments(steps, orders, factory_moments), *extra_moments], inputs.answers
    )
    keys = [
        f"{game}|{unit}" for game, unit in extra.select("game_version", "builder_unit").iter_rows()
    ]
    write_part(out, arrays, {MOMENT_MASKS: json.dumps(keys)})
    return {
        "part": out.name,
        "samples": steps.height,
        "moments": extra.height,
        "seconds": time.monotonic() - started,
    }


def chunk_moments(
    orders: pl.DataFrame,
    repeats: pl.DataFrame,
    policy_dir: Path,
    states: Path,
    games: Sequence[int],
) -> dict[int, factory_visits.GameMoments]:
    """The factory moments (`factory_visits.game_moments`) of the `games` of a chunk, from
    their policy-table `orders` and ``REPEAT`` commands `repeats`."""
    replays = dict(
        pl.read_parquet(policy_dir / "games.parquet", columns=["match_id", "replay"])
        .filter(pl.col("match_id").is_in(list(games)))
        .iter_rows()
    )
    factory = orders.filter(
        pl.col("kind") == "factory", pl.col("count") != 0, pl.col("builder_id").is_not_null()
    )
    return {
        match_id: factory_visits.game_moments(
            match_id,
            factory.filter(pl.col("match_id") == match_id),
            repeats.filter(pl.col("match_id") == match_id),
            states,
            replays[match_id],
        )
        for match_id in games
    }


#: What the folder of a chunk is called while it is being written.
WRITING = ".writing"
#: The file of a chunk with the builders' keys of its moments without a step, after its
#: steps' samples (`moment_steps`), for their masks.
MOMENT_MASKS = "moment_masks.json"


def write_part(
    out: Path, arrays: Mapping[str, np.ndarray], texts: Mapping[str, str] | None = None
) -> None:
    """Write `arrays` (as ``<name>.npy``) and `texts` (as files of their names) to the
    folder `out` so that it is there whole or not at all. A machine that goes down while a
    chunk is written otherwise leaves files that exist and are empty, which the next run
    would take for a finished chunk: so the files go to a folder next to `out`, are flushed
    to the disk, and only then does the folder get its name."""
    writing = out.with_name(out.name + WRITING)
    shutil.rmtree(writing, ignore_errors=True)
    writing.mkdir(parents=True)
    for name, array in arrays.items():
        with open(writing / f"{name}.npy", "wb") as file:
            np.save(file, array)
            file.flush()
            os.fsync(file.fileno())
    for name, text in (texts or {}).items():
        with open(writing / name, "w") as file:
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
    _flush_folder(writing)
    shutil.rmtree(out, ignore_errors=True)
    writing.rename(out)
    _flush_folder(out.parent)


def _flush_folder(folder: Path) -> None:
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def type_moves_of(policy_dir: Path, unit_types: Sequence[str]) -> np.ndarray:
    """Whether each unit type moves, from the units timelines of the validation split."""
    found = (
        pl.scan_parquet(policy_dir / "timelines" / "units" / "validation.parquet")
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
    moment_keys = out / MOMENT_MASKS
    if moment_keys.is_file():
        keys += json.loads(moment_keys.read_text())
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
    replay_dir: Path | None = None,
) -> dict[str, Any]:
    """Write the samples of every split of the decision table `table_dir` and the policy
    table `policy_dir` to `out`, with the inputs of `inputs_file` (by default the definition
    the models share), using `workers` processes; the manifest written next to them. The
    training split keeps its steps after `LATE_FRAME` at `late_share`. Each process has
    `sql_threads` threads and `sql_memory` of memory for DuckDB besides. The build progress
    of structures comes from the state tables in `states` (by default `state_dir`), those
    the policy table was built from, and the factory orders' repeat from the commands of
    the replay tables in `replay_dir` (by default `reason8.replays.tables.tables_dir`).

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
    replays = factory_queue.replay_source(policy_dir, replay_dir)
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
                    replays,
                )
            )
        for future in futures:
            result = future.result()
            results.append(result)
            log(f"{result['part']}: {result['samples']} samples in {result['seconds']:.0f} s")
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
            "factory_queue": factory_queue.settings(),
            "factory_visits": factory_visits.settings(),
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
