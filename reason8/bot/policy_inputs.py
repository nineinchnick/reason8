"""The neural policy's entities as the library gave them in a game, checked against the
state export of the same game.

With the policy our library logs the entities of every 32nd decision of a team, from the
first (``LogEntities`` in ``ai/native/NextOrder.cpp``): where the builder is, and every unit,
feature and metal spot of the decision's slots, as the network got them::

    Reason8 next order: team 0: frame 25: armcom 18284 commander: entities at 711 7215;
    units 18284:50:0:-1:0:0:100:100:12:15 ...; features 28536:-39:386:0:250:-1 ...;
    spots 0:5745:-6903:9.01562:0 ...

(a unit is ``id:type:side:task:dx:dz:health:build:age:flags``, a feature
``id:dx:dz:metal:energy:wreck``, a metal spot ``index:dx:dz:metal:state``.)

`compare` makes the entities the team had at the decision's state frame from the export, as
``reason8 policy prepare`` makes them from a re-simulated replay
(`reason8.context.entities.GameEntities.at`, `reason8.policy.samples.entity_arrays`),
around the same place, and counts where the two differ: which units and features are in the
slots, and for those in both each field. Metal spots are matched by place, since BARb
numbers them its own way. The export's entities are those of the state format the team's
policy was trained on, which its ``model`` record names (`reason8.bot.events.state_format`):
with the positions each second and structures' health of format 8, or without.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.bot import engine_log, events
from reason8.bot.events import Event
from reason8.context import builders, entities, factory_state, global_awareness, views_sql
from reason8.headless import tables
from reason8.paths import data_dir
from reason8.policy import memory_views_sql, sample_scalars_sql, samples
from reason8.replays import tables as replay_tables

UNIT_FIELDS = ("type", "side", "task", "dx", "dz", "health", "build", "age", "flags")
FEATURE_FIELDS = ("dx", "dz", "metal", "energy", "wreck")
V5_SCALAR_TOLERANCE = 1e-3
#: The numbers of the asked builder's idle the policy reads: whether it stands idle and for
#: how many seconds (``idle_scalars.sql``).
IDLE_INPUTS = ("builder_idle", "builder_idle_seconds")
#: Idle seconds within this are the same: the log writes 9 significant digits.
IDLE_TOLERANCE = 1e-3
#: Decisions whose idle inputs differ that a report lists.
LISTED_MISMATCHES = 5
#: A place within this many map units of the export's is the same: units that move are
#: where the last snapshot saw them in both, but the export rounds places to whole units.
PLACE_TOLERANCE = 2
#: Metal and energy within this share are the same (the library stores halves).
AMOUNT_TOLERANCE = 0.01
#: A metal spot of BARb's within this of one of the map metadata's is that spot.
SPOT_MATCH = 48


def entities_of(event: Event) -> dict[str, Any]:
    """An ``entities`` record as the comparison takes it: the builder's place and the units,
    features and spots, each as a dict of its fields by id."""
    units = {}
    for row in event.units or []:
        units[int(row[0])] = dict(zip(UNIT_FIELDS, (int(value) for value in row[1:]), strict=True))
    features = {}
    for row in event.features or []:
        features[int(row[0])] = {
            "dx": int(row[1]),
            "dz": int(row[2]),
            "metal": float(row[3]),
            "energy": float(row[4]),
            "wreck": int(row[5]),
        }
    spots = [
        {
            "index": int(row[0]),
            "dx": int(row[1]),
            "dz": int(row[2]),
            "metal": float(row[3]),
            "state": int(row[4]),
        }
        for row in event.spots or []
    ]
    return {
        "centre": (float(event.centre[0]), float(event.centre[1])),
        "units": units,
        "features": features,
        "spots": spots,
    }


def parse_entities(text: str) -> dict[str, Any]:
    """The part of an engine log's entities line after ``entities at``, as `entities_of`."""
    event = engine_log.next_order(-1, f"frame 0: unit 0 builder: entities at {text}")
    if event is None:
        raise ValueError(f"not an entities line: {text[:80]}")
    return entities_of(event)


def _read_state_tables(state: Path) -> dict[str, pl.DataFrame]:
    if str(state).endswith(".parquet") or tables.converted(state):
        return tables.read_game(state)
    from reason8.headless.state import read_lines

    return tables.to_tables(read_lines(state, snapshots=True), tables.replay_name(state))


def game_entities(
    state: Path,
    vocabulary: Sequence[str],
    extractors: Sequence[str],
    spots: pl.DataFrame,
    format_8: bool = False,
) -> entities.GameEntities:
    """The entities of the game whose state is `state` (a state file or one of its tables),
    with the unit types `vocabulary` and the map's metal spots `spots` (``spot``, ``x``,
    ``z``, ``metal``), as the policy table makes them from a re-simulated replay: with
    `format_8` as from state format 8, else as format 7 placed units."""
    game = _read_state_tables(state)
    return _entities_from_tables(game, vocabulary, extractors, spots, format_8=format_8)


def _entities_from_tables(
    game: Mapping[str, pl.DataFrame],
    vocabulary: Sequence[str],
    extractors: Sequence[str],
    spots: pl.DataFrame,
    format_8: bool = False,
) -> entities.GameEntities:
    rows = game["game"]
    lines = entities.game_timelines(game, format_8=format_8)
    # the build progress of the team's structures, as the policy's samples have it
    lines["builds"] = entities.build_rows(game["units"])
    teams = {
        int(row["team"]): int(row["ally_team"]) for row in rows["teams"][0] if not row.get("gaia")
    }
    return entities.GameEntities(lines, teams, spots, vocabulary, extractors)


def _share(found: int, total: int) -> float | None:
    return round(found / total, 3) if total else None


def compare(
    lines: Iterable[Event | str],
    game: entities.GameEntities,
    team: int,
    type_moves: np.ndarray,
) -> dict[str, Any]:
    """Where the entities of a team's logged decisions (`lines`, its records or its log
    lines) differ from those of `game` at each decision's state frame, around the same
    place."""
    decisions = 0
    totals: dict[str, Any] = {
        "units_logged": 0,
        "units_expected": 0,
        "units_in_both": 0,
        "unit_fields_equal": dict.fromkeys(UNIT_FIELDS, 0),
        "features_logged": 0,
        "features_expected": 0,
        "features_in_both": 0,
        "feature_fields_equal": dict.fromkeys(FEATURE_FIELDS, 0),
        "spots_logged": 0,
        "spots_matched": 0,
        "spot_states_equal": 0,
        "spot_metal_equal": 0,
    }
    differences: dict[str, int] = {}
    for event in engine_log.records(lines, engine_log.next_order):
        if event.kind != "entities":
            continue
        decisions += 1
        frame = event.frame
        logged = entities_of(event)
        view = game.at(frame - 1, team)
        arrays = samples._empty(1)
        slots = samples.entity_arrays(view, logged["centre"], type_moves, arrays, 0)
        expected_units = {
            unit: {
                "type": int(arrays["units_type"][0, slot]),
                "side": int(arrays["units_side"][0, slot]),
                "task": int(arrays["units_task"][0, slot]),
                "dx": int(arrays["units_dx"][0, slot]),
                "dz": int(arrays["units_dz"][0, slot]),
                "health": int(arrays["units_health"][0, slot]),
                "build": int(arrays["units_build"][0, slot]),
                "age": int(arrays["units_age"][0, slot]),
                "flags": int(arrays["units_flags"][0, slot]),
            }
            for unit, slot in slots.unit_slot.items()
        }
        totals["units_logged"] += len(logged["units"])
        totals["units_expected"] += len(expected_units)
        for unit, fields in logged["units"].items():
            expected = expected_units.get(unit)
            if expected is None:
                continue
            totals["units_in_both"] += 1
            for name in UNIT_FIELDS:
                tolerance = PLACE_TOLERANCE if name in ("dx", "dz") else 0
                if abs(fields[name] - expected[name]) <= tolerance:
                    totals["unit_fields_equal"][name] += 1
                else:
                    key = f"unit {name}"
                    differences[key] = differences.get(key, 0) + 1
        expected_features = {
            feature: {
                "dx": int(arrays["features_dx"][0, slot]),
                "dz": int(arrays["features_dz"][0, slot]),
                "metal": float(arrays["features_metal"][0, slot]),
                "energy": float(arrays["features_energy"][0, slot]),
                "wreck": int(arrays["features_wreck"][0, slot]),
            }
            for feature, slot in slots.feature_slot.items()
        }
        totals["features_logged"] += len(logged["features"])
        totals["features_expected"] += len(expected_features)
        for feature, fields in logged["features"].items():
            expected = expected_features.get(feature)
            if expected is None:
                continue
            totals["features_in_both"] += 1
            for name in FEATURE_FIELDS:
                if name in ("metal", "energy"):
                    same = abs(fields[name] - expected[name]) <= AMOUNT_TOLERANCE * max(
                        1.0, abs(expected[name])
                    )
                else:
                    same = abs(fields[name] - expected[name]) <= (
                        PLACE_TOLERANCE if name in ("dx", "dz") else 0
                    )
                totals["feature_fields_equal"][name] += same
        count = slots.spots
        spot_dx = arrays["spots_dx"][0, :count].astype(np.int32)
        spot_dz = arrays["spots_dz"][0, :count].astype(np.int32)
        for spot in logged["spots"]:
            totals["spots_logged"] += 1
            if not count:
                continue
            apart = np.hypot(spot_dx - spot["dx"], spot_dz - spot["dz"])
            nearest = int(np.argmin(apart))
            if apart[nearest] > SPOT_MATCH:
                continue
            totals["spots_matched"] += 1
            totals["spot_states_equal"] += int(arrays["spots_state"][0, nearest]) == spot["state"]
            totals["spot_metal_equal"] += (
                abs(float(arrays["spots_metal"][0, nearest]) - spot["metal"]) <= 0.05
            )
    both = totals["units_in_both"]
    features_both = totals["features_in_both"]
    return {
        "decisions": decisions,
        **{name: value for name, value in totals.items() if not isinstance(value, dict)},
        "units_in_both_share": _share(both, totals["units_logged"]),
        "unit_fields_equal_share": {
            name: _share(value, both) for name, value in totals["unit_fields_equal"].items()
        },
        "features_in_both_share": _share(features_both, totals["features_logged"]),
        "feature_fields_equal_share": {
            name: _share(value, features_both)
            for name, value in totals["feature_fields_equal"].items()
        },
        "spot_states_equal_share": _share(totals["spot_states_equal"], totals["spots_matched"]),
        "spot_metal_equal_share": _share(totals["spot_metal_equal"], totals["spots_matched"]),
    }


def compare_v5_scalars(
    lines: Iterable[Event | str],
    game: entities.GameEntities,
    team: int,
    type_moves: np.ndarray,
    type_metal_costs: np.ndarray,
    *,
    factory_timeline: factory_state.FactoryTimeline | None = None,
    resources: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Compare the five v5 numeric scalars logged in ``inputs`` lines against the state
    export at each decision's state frame (`frame - 1`), using the exact same formulas as
    `reason8.policy.samples`."""
    res_frames: list[int] = []
    res_incomes: list[float] = []
    if resources is not None and resources.height > 0 and "metal_income" in resources.columns:
        team_res = resources.filter(pl.col("team") == team).sort("frame")
        res_frames = [int(frame) for frame in team_res["frame"].to_list()]
        res_incomes = [
            float(value) if value is not None else 0.0
            for value in team_res["metal_income"].to_list()
        ]

    checked = dict.fromkeys(factory_state.V5_NUMERIC, 0)
    equal = dict.fromkeys(factory_state.V5_NUMERIC, 0)
    max_diff = dict.fromkeys(factory_state.V5_NUMERIC, 0.0)
    decisions = 0
    for event in engine_log.records(lines, engine_log.next_order):
        if event.kind != "inputs":
            continue
        logged = events.numbers(event.inputs)
        present = [name for name in factory_state.V5_NUMERIC if name in logged]
        if not present:
            continue
        decisions += 1
        state_frame = max(event.frame - 1, 0)
        view = game.at(state_frame, team)
        if res_frames:
            pos = bisect.bisect_right(res_frames, state_frame) - 1
            metal_income = res_incomes[pos] if pos >= 0 else 0.0
        else:
            raw_income = logged.get("metal_income", 0.0)
            metal_income = float(raw_income) if isinstance(raw_income, (int, float)) else 0.0
        rem, heavy, seconds = factory_state.unfinished_structure_scalars(
            view.units, type_moves, type_metal_costs, metal_income
        )
        expected: dict[str, float] = {
            "unfinished_metal_remaining": rem,
            "unfinished_heavy_count": heavy,
            "unfinished_metal_seconds": seconds,
        }
        if factory_timeline is not None:
            busy, idle = factory_timeline.counts_at(team, state_frame, exclude_unit_id=event.unit)
            expected["busy_factories"] = float(busy)
            expected["idle_factories"] = float(idle)
        for name in present:
            if name not in expected:
                continue
            logged_val = logged.get(name)
            actual = float(logged_val) if isinstance(logged_val, (int, float)) else 0.0
            target = expected[name]
            diff = abs(actual - target)
            checked[name] += 1
            if diff > max_diff[name]:
                max_diff[name] = diff
            if math.isclose(
                actual, target, rel_tol=V5_SCALAR_TOLERANCE, abs_tol=V5_SCALAR_TOLERANCE
            ):
                equal[name] += 1
    return {
        "decisions": decisions,
        "checked": checked,
        "equal": equal,
        "equal_share": {
            name: _share(equal[name], checked[name]) for name in factory_state.V5_NUMERIC
        },
        "max_diff": {name: round(max_diff[name], 5) for name in factory_state.V5_NUMERIC},
    }


def compare_idle_inputs(
    lines: Iterable[Event | str],
    raw_game: Mapping[str, pl.DataFrame],
    team: int,
    builder_types: pl.DataFrame,
    factory_timeline: factory_state.FactoryTimeline,
    commands: pl.DataFrame,
) -> dict[str, Any]:
    """Compare `IDLE_INPUTS` logged in ``inputs`` lines with what the samples' queries give
    at each decision's state frame (`frame - 1`), a number left out of the line being
    zero: the idle stretches of the game's mobile builders from the state export's events
    and queues and the game's `commands` to them (``frame``, ``unit_id``:
    `recorded_commands`) (``idle_builders.sql``), a factory's idle from its played-back
    queue (`factory_timeline`), and the asked builder's of both (``idle_scalars.sql``).
    The builder types of `builder_types` count for the game's version whichever version
    they were read from."""
    logged_rows = []
    missing = 0
    for event in engine_log.records(lines, engine_log.next_order):
        if event.kind != "inputs":
            continue
        logged = events.numbers(event.inputs)
        if any(logged.get(name, 0.0) is None for name in IDLE_INPUTS):
            missing += 1  # the library did not compute it
            continue
        logged_rows.append(
            {
                "sample_index": len(logged_rows),
                "team": team,
                "builder_id": event.unit,
                "state_frame": max(event.frame - 1, 0),
                **{name: float(logged.get(name, 0.0)) for name in IDLE_INPUTS},
            }
        )
    found: dict[str, Any] = {
        "decisions": len(logged_rows),
        "missing": missing,
        "first_mismatches": [],
    }
    if not logged_rows:
        return found
    game_version = str(raw_game["game"]["game"][0])
    kinds = memory_views_sql.idle_builder_kinds(
        builder_types.with_columns(pl.lit(game_version).alias("game")).unique(
            "unit_def", keep="last", maintain_order=True
        ),
        game_version,
    )
    # whether the whole queue is empty after each change, as the samples read it
    # (`samples.whole_queue_emptied`): a change that drops orders lists only those it adds
    queues = raw_game["queues"].select(
        "frame", "unit_id", (tables.queue_lengths(raw_game["queues"]) == 0).alias("empty")
    )
    rows = pl.DataFrame(logged_rows)
    connection = views_sql.connect(threads=2, memory_limit="1GB")
    try:
        stretches = memory_views_sql.idle_builders(
            connection,
            raw_game["events"],
            queues,
            commands,
            kinds,
            int(raw_game["game"]["last_frame"][0] or 0),
        )
        views_sql.table_of(
            connection,
            "sample_rows",
            rows.select(
                "sample_index",
                pl.col("team").cast(pl.Int32),
                pl.col("builder_id").cast(pl.Int32),
                pl.col("state_frame").cast(pl.Int32),
            ),
        )
        sample_scalars_sql.factory_tables(connection, factory_timeline)
        expected = memory_views_sql.idle_scalars(connection, stretches)
    finally:
        connection.close()
    joined = rows.join(
        expected.select("sample_index", *IDLE_INPUTS), on="sample_index", suffix="_expected"
    )
    mismatches = []
    for name in IDLE_INPUTS:
        difference = (pl.col(name) - pl.col(f"{name}_expected")).abs()
        equal = joined.filter(difference <= IDLE_TOLERANCE).height
        found[name] = {
            "equal": equal,
            "equal_share": _share(equal, joined.height),
            "max_diff": round(float(joined.select(difference.max()).item() or 0.0), 5),
        }
        mismatches.append(difference > IDLE_TOLERANCE)
    differing = joined.filter(pl.any_horizontal(mismatches)).sort("state_frame")
    found["first_mismatches"] = differing.head(LISTED_MISMATCHES).to_dicts()
    return found


def compare_global_awareness_scalars(
    lines: Iterable[Event | str],
    game: entities.GameEntities,
    team: int,
    type_moves: np.ndarray,
    type_metal_costs: np.ndarray,
    type_can_fly: np.ndarray,
    type_armed: np.ndarray,
    enemy_types_by_id: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare the 12 global map awareness scalars logged in ``inputs`` lines against the
    state export at each decision's state frame (`frame - 1`), using the exact same
    formulas as `reason8.policy.samples`."""
    names = global_awareness.GLOBAL_AWARENESS_NUMERIC
    checked = dict.fromkeys(names, 0)
    equal = dict.fromkeys(names, 0)
    max_diff = dict.fromkeys(names, 0.0)
    decisions = 0
    first_mismatch = {}
    for event in engine_log.records(lines, engine_log.next_order):
        if event.kind != "inputs":
            continue
        decisions += 1
        state_frame = max(event.frame - 1, 0)
        values = global_awareness.global_awareness_scalars(
            game.units_at(state_frame, team),
            type_moves,
            type_metal_costs,
            type_can_fly,
            type_armed,
            enemy_types_by_id,
        )
        for name, target in zip(names, values, strict=True):
            # LogInputs omits numeric zero. A missing model input is explicitly null.
            actual = event.inputs.get(name, 0)
            checked[name] += 1
            if isinstance(actual, (int, float)):
                diff = abs(actual - target)
                max_diff[name] = max(max_diff[name], diff)
                if diff <= V5_SCALAR_TOLERANCE:
                    equal[name] += 1
                    continue
            if name not in first_mismatch:
                first_mismatch[name] = dict(
                    state_frame=state_frame, unit=event.unit, live=actual, replay=target
                )
    return {
        "decisions": decisions,
        "first_mismatch": first_mismatch,
        "checked": checked,
        "equal": equal,
        "equal_share": {name: _share(equal[name], checked[name]) for name in names},
        "max_diff": {name: round(max_diff[name], 5) for name in names},
    }


def _logged_factory_orders(records: Sequence[Event], factory_units: set[str]) -> pl.DataFrame:
    rows = []
    for event in records:
        if event.kind not in ("carried_out", "barb_ordered"):
            continue
        if event.unit_def and event.unit_def not in factory_units:
            continue
        if event.answer and event.answer != factory_state.STAY_IDLE:
            rows.append((event.frame, event.unit, event.answer, 1))
    if not rows:
        return pl.DataFrame(
            schema={"frame": pl.Int32, "builder_id": pl.Int32, "unit": pl.String, "count": pl.Int32}
        )
    return pl.DataFrame(
        rows,
        schema={"frame": pl.Int32, "builder_id": pl.Int32, "unit": pl.String, "count": pl.Int32},
        orient="row",
    )


def uses_map_awareness(records: Sequence[Event], policy_file: Path | None = None) -> bool:
    """Check each team's model separately. Older logs have no capability flag."""
    for event in records:
        if event.kind == "model" and event.role == "policy" and event.map_awareness is not None:
            return bool(event.map_awareness)
    if any(
        event.kind == "inputs"
        and any(name in event.inputs for name in global_awareness.GLOBAL_AWARENESS_NUMERIC)
        for event in records
    ):
        return True
    if policy_file is None:
        return False
    from reason8.policy import export

    return "ally_air" in export.read_header(policy_file)["inputs"]["numeric"]


@dataclass
class _RecordedGame(replay_tables.Source):
    """One recorded game's replay tables in memory (`replay_tables.replay_tables`), read
    as the tables of the replays on disk are."""

    frames: Mapping[str, pl.DataFrame] = field(default_factory=dict)

    def scan(self, table: str, replays: Iterable[str] | None = None) -> pl.LazyFrame:
        return self.frames[table].lazy()


#: The key the recorded game's rows take in its replay tables.
RECORDED_GAME = "recorded"


def recorded_commands(document: Mapping[str, Any], unit_ids: pl.Series) -> pl.DataFrame:
    """The frames (``frame``, ``unit_id``) at which the commands of a recorded game's demo
    (`document`, as the parser gives it) reached each unit of `unit_ids`, as the samples
    take them from the replay tables (`memory_views_sql.builder_commands`)."""
    game = _RecordedGame(
        files={},
        stored=frozenset({RECORDED_GAME}),
        frames=replay_tables.replay_tables(document, RECORDED_GAME),
    )
    return memory_views_sql.builder_commands(game, RECORDED_GAME, unit_ids)


def uses_idle_inputs(records: Sequence[Event], policy_file: Path | None = None) -> bool:
    """Whether a team's policy reads `IDLE_INPUTS`: a line that logs one, or else the policy
    file's inputs. A line leaves zeros out, so a team whose asked builders all had none
    logs no idle input at all."""
    if any(
        event.kind == "inputs" and any(name in event.inputs for name in IDLE_INPUTS)
        for event in records
    ):
        return True
    if policy_file is None:
        return False
    from reason8.policy import export

    numeric = export.read_header(policy_file)["inputs"]["numeric"]
    return any(name in numeric for name in IDLE_INPUTS)


def compare_game(
    lines_by_team: Mapping[int, Sequence[Event | str]],
    state: Path,
    map_name: str | None,
    policy_dir: Path | None = None,
    content_dir: Path | None = None,
    policy_file: Path | None = None,
    document: Mapping[str, Any] | None = None,
) -> dict[int, dict[str, Any]]:
    """`compare` for teams with logged entities or map inputs, using the policy table's types and
    metal spots (`policy_dir`, by default the current policy table,
    `reason8.context.policy.NAME`, which the policy the bot plays is trained on), against
    the entities of the state format each team's policy reads (``state_format`` in the
    result). The idle inputs need the game's demo, parsed (`document`)."""
    from reason8.context.policy import NAME, dataset_dir

    directory = policy_dir or dataset_dir(NAME)
    types = pl.read_parquet(directory / "unit_types.parquet").sort("type")
    vocabulary = types["unit_def"].to_list()
    extractors = types.filter("extractor")["unit_def"].to_list()
    spots = pl.read_parquet(directory / "metal_spots.parquet").filter(pl.col("map") == map_name)
    type_moves = samples.type_moves_of(directory, vocabulary)
    by_team = {
        team: engine_log.records(lines, engine_log.next_order)
        for team, lines in sorted(lines_by_team.items())
    }
    awareness_teams = {
        team
        for team, found in by_team.items()
        if any(event.kind == "inputs" for event in found) and uses_map_awareness(found, policy_file)
    }
    by_team = {
        team: found
        for team, found in by_team.items()
        if team in awareness_teams or any(event.kind == "entities" for event in found)
    }
    formats = {team: events.state_format(lines_by_team[team], "policy") for team in by_team}
    raw_game = _read_state_tables(state) if by_team else None
    games = {
        state_format: _entities_from_tables(
            raw_game,
            vocabulary,
            extractors,
            spots.select("spot", "x", "z", "metal"),
            format_8=state_format >= tables.ARMY_FORMAT,
        )
        for state_format in sorted(set(formats.values()))
        if raw_game is not None
    }
    idle_teams = {
        team
        for team, found in by_team.items()
        if any(event.kind == "inputs" for event in found) and uses_idle_inputs(found, policy_file)
    }
    has_v5 = bool(idle_teams) or any(
        any(
            event.kind == "inputs"
            and any(name in event.inputs for name in factory_state.V5_NUMERIC)
            for event in found
        )
        for found in by_team.values()
    )
    costs: np.ndarray | None = None
    can_fly: np.ndarray | None = None
    armed: np.ndarray | None = None
    enemy_types_by_id = None
    factory_defs: set[str] = set()
    builder_types = pl.DataFrame()
    ally_teams: dict[int, int] = {}
    until_frame = 0
    commands = pl.DataFrame(schema={"frame": pl.Int32, "unit_id": pl.Int32})
    if (has_v5 or awareness_teams) and raw_game is not None:
        game_ver = str(raw_game["game"]["game"][0])
        bar_dir = content_dir or (data_dir() / "bar")
        costs = factory_state.unit_metal_costs(bar_dir, game_ver, vocabulary)
        if awareness_teams:
            enemy_types_by_id = global_awareness.visible_enemy_types(bar_dir, game_ver, vocabulary)
            can_fly, armed = global_awareness.unit_awareness_traits(bar_dir, game_ver, vocabulary)
        if has_v5:
            bt = pl.read_parquet(directory / "builder_types.parquet")
            builder_types = bt
            factory_defs = set(
                bt.filter(pl.col("builder_kind") == builders.FACTORY)["unit_def"].unique().to_list()
            ) | set(
                bt.filter(pl.col("builder_kind") == builders.FACTORY)["builder_unit"]
                .unique()
                .to_list()
            )
            ally_teams = {
                int(row["team"]): int(row["ally_team"])
                for row in raw_game["game"]["teams"][0]
                if not row.get("gaia")
            }
            until_frame = int(raw_game["game"]["last_frame"][0] or 0)
        if idle_teams:
            if document is None:
                raise ValueError(
                    f"teams {sorted(idle_teams)}: their idle inputs are checked against the "
                    "game's commands, and no demo was given"
                )
            commands = recorded_commands(document, raw_game["queues"]["unit_id"].unique())

    results: dict[int, dict[str, Any]] = {}
    for team, found in by_team.items():
        entry: dict[str, Any] = {
            "state_format": formats[team],
            **compare(found, games[formats[team]], team, type_moves),
        }
        if has_v5 and costs is not None and raw_game is not None:
            timeline = factory_state.play_back_factories(
                raw_game["events"],
                _logged_factory_orders(found, factory_defs),
                factory_defs,
                ally_teams,
                until_frame,
            )
            v5_result = compare_v5_scalars(
                found,
                games[formats[team]],
                team,
                type_moves,
                costs,
                factory_timeline=timeline,
                resources=raw_game.get("resources"),
            )
            if v5_result["decisions"] > 0:
                entry["v5_scalars"] = v5_result
            if team in idle_teams:
                idle_result = compare_idle_inputs(
                    found, raw_game, team, builder_types, timeline, commands
                )
                if idle_result["decisions"] or idle_result["missing"]:
                    entry["idle_inputs"] = idle_result
        if (
            team in awareness_teams
            and costs is not None
            and can_fly is not None
            and armed is not None
        ):
            awareness_result = compare_global_awareness_scalars(
                found,
                games[formats[team]],
                team,
                type_moves,
                costs,
                can_fly,
                armed,
                enemy_types_by_id,
            )
            if awareness_result["decisions"] > 0:
                entry["global_awareness_scalars"] = awareness_result
        results[team] = entry
    return results


def decision_arrays(
    values: Mapping[str, Any], logged: Mapping[str, Any], header: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """One sample's arrays from a decision's logged inputs (by name, numbers as floats) and
    entities (`entities_of`), encoded as the samples are (`header`: a policy file's,
    `reason8.policy.export.read_header`)."""
    names = header["inputs"]["numeric"]
    numbers = np.array(
        [[value if isinstance(value := values.get(name), float) else 0.0 for name in names]],
        np.float32,
    )
    arrays = samples._empty(1)
    arrays["numeric"] = samples.signed_log(numbers).astype(np.float16)
    codes = []
    for name, categories in header["inputs"]["categorical"]:
        value = values.get(name)
        codes.append(categories.index(value) if value in categories else len(categories))
    arrays["categorical"] = np.array([codes], np.int16)
    for slot, fields in enumerate(logged["units"].values()):
        for name in UNIT_FIELDS:
            arrays[f"units_{name}"][0, slot] = fields[name]
    for slot, fields in enumerate(logged["features"].values()):
        for name in FEATURE_FIELDS:
            arrays[f"features_{name}"][0, slot] = fields[name]
        arrays["features_present"][0, slot] = 1
    for slot, spot in enumerate(logged["spots"]):
        for name in ("dx", "dz", "metal", "state"):
            arrays[f"spots_{name}"][0, slot] = spot[name]
    return arrays


def compare_stops(lines: Iterable[Event | str], policy_file: Path) -> dict[str, Any]:
    """The stop probabilities the library computed for the orders of the batches of the
    decisions whose entities it logged, against the ONNX policy bundle evaluated from the
    same inputs and the same earlier orders of the batch: how many there were, at which
    orders, and how far apart the two are."""
    from reason8.policy import export

    policy = export.OnnxPolicy.load(policy_file)
    header = policy.header
    answers = {name: index for index, name in enumerate(header["inputs"]["answers"])}
    by_decision: dict[tuple[int, int], dict[str, Any]] = {}
    for event in engine_log.records(lines, engine_log.next_order):
        if event.kind == "inputs":
            by_decision.setdefault((event.frame, event.unit), {})["inputs"] = events.numbers(
                event.inputs
            )
        elif event.kind == "entities":
            by_decision.setdefault((event.frame, event.unit), {})["entities"] = entities_of(event)
        elif event.kind == "batch_follows":
            decision = by_decision.setdefault((event.frame, event.unit), {})
            decision.setdefault("orders", []).append(
                (
                    event.position - 1,  # the order whose stop it is, from 1
                    answers[event.follows],
                    event.dx,
                    event.dz,
                    bool(event.placed),
                    float(event.stop),
                )
            )
    differences: list[float] = []
    by_order: dict[int, int] = {}
    for decision in by_decision.values():
        if "orders" not in decision or "inputs" not in decision or "entities" not in decision:
            continue
        arrays = decision_arrays(decision["inputs"], decision["entities"], header)
        for order, answer, dx, dz, placed, _ in decision["orders"]:
            arrays["orders_what"][0, order - 1] = answer
            arrays["orders_dx"][0, order - 1] = dx
            arrays["orders_dz"][0, order - 1] = dz
            arrays["orders_has_place"][0, order - 1] = int(placed)
        logits = policy.stop_logits(arrays)
        stops = 1.0 / (1.0 + np.exp(-logits))
        for order, _, _, _, _, logged in decision["orders"]:
            differences.append(abs(float(stops[order - 1]) - logged))
            by_order[order] = by_order.get(order, 0) + 1
    found = np.array(differences)
    return {
        "orders": int(found.size),
        "by_order": dict(sorted(by_order.items())),
        "largest_difference": round(float(found.max()), 5) if found.size else None,
        "within_0.001": round(float((found <= 1e-3).mean()), 4) if found.size else None,
    }
