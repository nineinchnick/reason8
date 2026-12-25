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
import hashlib
import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.bot import engine_log, events, factory_looks
from reason8.bot.events import Event
from reason8.context import builders, entities, factory_state, global_awareness
from reason8.headless import tables
from reason8.paths import data_dir
from reason8.policy import samples
from reason8.replays.replay import Replay, build_order_of, units_of_click

UNIT_FIELDS = ("type", "side", "task", "dx", "dz", "health", "build", "age", "flags")
FEATURE_FIELDS = ("dx", "dz", "metal", "energy", "wreck")
V5_SCALAR_TOLERANCE = 1e-3
#: The engine can still list a unit destroyed in the state frame or the one before: crashing
#: aircraft, buildings and cloaked units whose health does not show yet that they are gone.
JUST_DESTROYED_FRAMES = 2
#: The most units that may explain one decision's map inputs. One explains each difference
#: measured; the second allows for two aircraft shot down together.
MAX_EXPLAINING_UNITS = 2
#: The decisions of a team that may be one enemy radar contact off with no unit to explain
#: it. A contact at the edge of radar can flicker between the live read and the export.
RADAR_FLICKER_DECISIONS = 1
#: A place within this many map units of the export's is the same: units that move are
#: where the last snapshot saw them in both, but the export rounds places to whole units.
PLACE_TOLERANCE = 2
#: How far an enemy aircraft may be from its place in the export, in map units. The game tells
#: an AI where an enemy's middle is and the export writes its base. Banking moves the two
#: apart, by up to 9 in 376 decisions of a game with a bomber or gunship in sight.
STRIKE_AIR_TOLERANCE = 16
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
    lines["entries"] = entities.entry_rows(game["visibility"])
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


def compare_global_awareness_scalars(
    lines: Iterable[Event | str],
    game: entities.GameEntities,
    team: int,
    type_moves: np.ndarray,
    type_metal_costs: np.ndarray,
    type_can_fly: np.ndarray,
    type_armed: np.ndarray,
    enemy_types_by_id: np.ndarray | None = None,
    state_events: pl.DataFrame | None = None,
) -> dict[str, Any]:
    """Compare the 12 global map awareness scalars logged in ``inputs`` lines against the
    state export at each decision's state frame (`frame - 1`), using the exact same
    formulas as `reason8.policy.samples`.

    A difference is accepted when units the two may disagree about (`_disputed_units`)
    account for all 12 inputs at once, and counted in ``explained_decisions``. Everything
    else is a mismatch, but for `RADAR_FLICKER_DECISIONS`."""
    names = global_awareness.GLOBAL_AWARENESS_NUMERIC

    def scalars(units: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.array(
            global_awareness.global_awareness_scalars(
                units,
                type_moves,
                type_metal_costs,
                type_can_fly,
                type_armed,
                enemy_types_by_id,
            )
        )

    captured = _given_to_the_enemy(game, team, state_events)
    one_radar_contact = np.array([name == "enemy_radar_count" for name in names], float)
    explained: dict[str, int] = {}
    radar_flickers = []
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
        values = scalars(game.units_at(state_frame, team))
        # LogInputs omits numeric zero. A missing model input is explicitly null.
        logged = [event.inputs.get(name, 0) for name in names]
        mismatches = {}
        for name, actual, target in zip(names, logged, values.tolist(), strict=True):
            checked[name] += 1
            if isinstance(actual, (int, float)):
                diff = abs(actual - target)
                max_diff[name] = max(max_diff[name], diff)
                if diff <= V5_SCALAR_TOLERANCE:
                    equal[name] += 1
                    continue
            mismatches[name] = dict(
                state_frame=state_frame, unit=event.unit, live=actual, replay=target
            )
        if not mismatches:
            continue
        if all(isinstance(actual, (int, float)) for actual in logged):
            difference = np.array(logged, float) - values
            disputed = _disputed_units(game, team, state_frame, captured, scalars)
            if reasons := _explanation(difference, disputed):
                for reason in reasons:
                    explained[reason] = explained.get(reason, 0) + 1
                continue
            if np.allclose(np.abs(difference), one_radar_contact, rtol=0, atol=V5_SCALAR_TOLERANCE):
                radar_flickers.append(mismatches)
                if len(radar_flickers) <= RADAR_FLICKER_DECISIONS:
                    continue
        for name, mismatch in mismatches.items():
            first_mismatch.setdefault(name, mismatch)
    return {
        "decisions": decisions,
        "first_mismatch": first_mismatch,
        "explained_decisions": explained,
        "radar_flicker_decisions": len(radar_flickers),
        "checked": checked,
        "equal": equal,
        "equal_share": {name: _share(equal[name], checked[name]) for name in names},
        "max_diff": {name: round(max_diff[name], 5) for name in names},
    }


def compare_strike_air_scalars(
    lines: Iterable[Event | str],
    game: entities.GameEntities,
    team: int,
    type_strike_air: np.ndarray,
    enemy_types_by_id: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare how near enemy bombers and gunships are in ``inputs`` lines with the state
    export at each decision's state frame, from the place the ``decision`` line before gives
    the builder.

    A distance may be `STRIKE_AIR_TOLERANCE` off, and an aircraft that close to a count's limit
    may be on either side of it. One shot down as the team was read may still count, as in
    `compare_global_awareness_scalars`."""
    nearest, *counts = global_awareness.STRIKE_AIR_NUMERIC
    limits = (global_awareness.STRIKE_AIR_NEAR, global_awareness.STRIKE_AIR_FAR)

    def distances(state_frame: int, builder: tuple[float, float]) -> dict[int, float]:
        units = game.units_at(state_frame, team)
        striking = global_awareness.strike_air_units(units, type_strike_air, enemy_types_by_id)
        return dict(
            zip(
                units["unit_id"][striking].tolist(),
                np.hypot(
                    units["x"][striking].astype(np.float64) - builder[0],
                    units["z"][striking].astype(np.float64) - builder[1],
                ).tolist(),
                strict=True,
            )
        )

    def agrees(logged: Mapping[str, float], away: Sequence[float]) -> bool:
        expected = min([global_awareness.NO_STRIKE_AIR_DISTANCE, *away])
        return abs(logged[nearest] - expected) <= STRIKE_AIR_TOLERANCE and all(
            sum(distance < limit - STRIKE_AIR_TOLERANCE for distance in away)
            <= logged[name]
            <= sum(distance < limit + STRIKE_AIR_TOLERANCE for distance in away)
            for name, limit in zip(counts, limits, strict=True)
        )

    decisions = in_sight = just_destroyed = 0
    largest = 0.0
    mismatches = []
    builder: tuple[int, int, tuple[float, float]] | None = None
    for event in engine_log.records(lines, engine_log.next_order):
        if event.kind in ("decision", "factory_check") and (place := _logged_place(event)):
            builder = (event.frame, event.unit, place)
        if event.kind != "inputs":
            continue
        decisions += 1
        state_frame = max(event.frame - 1, 0)
        # LogInputs omits numeric zero. A missing model input is explicitly null.
        logged = {
            name: math.nan if (value := event.inputs.get(name, 0)) is None else float(value)
            for name in global_awareness.STRIKE_AIR_NUMERIC
        }
        if builder is None or builder[:2] != (event.frame, event.unit):
            mismatches.append(
                {
                    "state_frame": state_frame,
                    "unit": event.unit,
                    "live": logged,
                    "replay": "no decision tells where the builder is",
                }
            )
            continue
        now = distances(state_frame, builder[2])
        in_sight += bool(now)
        if agrees(logged, list(now.values())):
            if now:
                largest = max(
                    largest,
                    abs(
                        logged[nearest]
                        - min(global_awareness.NO_STRIKE_AIR_DISTANCE, *now.values())
                    ),
                )
            continue
        gone = (game.until_frame <= state_frame) & (
            game.until_frame > state_frame - JUST_DESTROYED_FRAMES
        )
        before = distances(state_frame - JUST_DESTROYED_FRAMES, builder[2])
        disputed = [before[unit] for unit in game.unit_id[gone].tolist() if unit in before]
        if any(
            agrees(logged, [*now.values(), *units])
            for count in range(1, MAX_EXPLAINING_UNITS + 1)
            for units in itertools.combinations(disputed, count)
        ):
            just_destroyed += 1
            continue
        mismatches.append(
            {
                "state_frame": state_frame,
                "unit": event.unit,
                "live": logged,
                "replay": {unit: round(distance, 1) for unit, distance in now.items()},
            }
        )
    return {
        "decisions": decisions,
        "decisions_with_one_in_sight": in_sight,
        "largest_distance_difference": round(largest, 3),
        "just_destroyed_decisions": just_destroyed,
        "mismatches": len(mismatches),
        "first_mismatch": mismatches[0] if mismatches else None,
    }


def _logged_place(event: Event) -> tuple[float, float] | None:
    """Where a ``decision`` or ``factory_check`` says its builder is, None when it does not."""
    try:
        return float(event.x), float(event.z)
    except TypeError, ValueError:
        return None


def _given_to_the_enemy(
    game: entities.GameEntities, team: int, state_events: pl.DataFrame | None
) -> dict[int, int]:
    """The units `team`'s side gave to its enemy, with the frame of each: BAR gives an
    extractor built over an enemy's to that enemy at once."""
    if state_events is None:
        return {}
    ally_team = game.teams[team]
    given = state_events.filter(pl.col("kind").cast(pl.String) == "given")
    return {
        unit: frame
        for frame, unit, giver, receiver in given.select(
            "frame", "unit_id", "from_team", "team"
        ).iter_rows()
        if game.teams.get(giver) == ally_team and game.teams.get(receiver) != ally_team
    }


def _disputed_units(
    game: entities.GameEntities,
    team: int,
    state_frame: int,
    captured: Mapping[int, int],
    scalars: Callable[[Mapping[str, np.ndarray]], np.ndarray],
) -> list[tuple[str, np.ndarray]]:
    """The units the library and the export may rightly disagree about at `state_frame`: why,
    and what the library's reading adds to the 12 scalars of the export."""
    ally_team = game.teams[team]
    alive = (game.from_frame <= state_frame) & (game.until_frame > state_frame)

    def contribution(row: int) -> np.ndarray:
        side = entities.ALLY if game.ally_team[row] == ally_team else entities.ENEMY
        return scalars(
            {
                "type": game.unit_type[[row]],
                "side": np.array([side]),
                "in_sight": np.array([True]),
            }
        )

    just_gone = (game.until_frame <= state_frame) & (
        game.until_frame > state_frame - JUST_DESTROYED_FRAMES
    )
    # a unit given away lives on under its new owner; the team's own are not counted
    destroyed = just_gone & ~np.isin(game.unit_id, game.unit_id[alive])
    destroyed &= (game.team != team) & (game.ally_team >= 0)
    found = [("just_destroyed", contribution(row)) for row in np.nonzero(destroyed)[0]]

    # The engine reports such a unit as seen while its builder's side still owns it. If the
    # side loses sight of it with the change of owner, no line tells the export.
    unconfirmed = (
        (game.sight_ally == ally_team)
        & game.sight_los
        & (game.sight_from <= state_frame)
        & (game.sight_until > state_frame)
    )
    for unit, sight_from in zip(
        game.sight_unit[unconfirmed].tolist(), game.sight_from[unconfirmed].tolist(), strict=True
    ):
        if captured.get(unit) != sight_from:
            continue
        rows = np.nonzero(alive & (game.unit_id == unit) & (game.ally_team != ally_team))[0]
        found += [("sight_after_capture", -contribution(row)) for row in rows]
    return found


def _explanation(
    difference: np.ndarray, disputed: Sequence[tuple[str, np.ndarray]]
) -> set[str] | None:
    """Why the fewest of the `disputed` units add up to `difference` in every scalar, or None
    when no `MAX_EXPLAINING_UNITS` of them do."""
    for count in range(1, MAX_EXPLAINING_UNITS + 1):
        for units in itertools.combinations(disputed, count):
            total = np.sum([change for _, change in units], axis=0)
            if np.allclose(total, difference, rtol=0, atol=V5_SCALAR_TOLERANCE):
                return {reason for reason, _ in units}
    return None


def _replayed_factory_orders(replay: Replay) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The units every team added to its factories' queues and took out of them, and the
    switches of their repeat, as the replay has them and `factory_state.play_back_factories`
    reads them. A factory given to an ally keeps the queue and the repeat its owner before
    gave it, so no team's own orders are enough. A person's click goes to what the person has
    selected, which the replay tells apart from it (docs/reference/replay-format.md).

    The bot sends a place with its clicks in a factory, which the replay reader takes for orders
    of structures. The playback leaves out those of other builders."""
    orders: list[tuple[int, int, int, str, int, bool, bool]] = []
    switches: list[tuple[int, int, int, bool]] = []
    selected: dict[int, Sequence[int]] = {}
    for seq, event in enumerate(replay.events):
        if event["type"] == "select":
            selected[event["player"]] = event["units"] or ()
        if event["type"] != "cmd" or event["frame"] is None:
            continue
        clicked = event["via"] == "COMMAND"
        frame = event["frame"]
        units = selected.get(event["player"], ()) if clicked else event.get("units") or ()
        if event["cmd"] == "REPEAT" and event.get("params"):
            switches += [(frame, seq, factory, event["params"][0] != 0) for factory in units]
            continue
        order = build_order_of(event)
        if order is None or not order.unit:
            continue
        count = units_of_click(order.opts)
        orders += [
            (frame, seq, factory, order.unit, count, "alt" in order.opts, order.inserted)
            for factory in units
        ]
    return (
        pl.DataFrame(
            orders,
            schema={
                "frame": pl.Int32,
                "seq": pl.Int32,
                "builder_id": pl.Int32,
                "unit": pl.String,
                "count": pl.Int32,
                "alt": pl.Boolean,
                "inserted": pl.Boolean,
            },
            orient="row",
        ),
        pl.DataFrame(
            switches,
            schema={"frame": pl.Int32, "seq": pl.Int32, "factory": pl.Int32, "on": pl.Boolean},
            orient="row",
        ),
    )


def compare_factory_repeat(
    lines: Iterable[Event | str], timeline: factory_state.FactoryTimeline
) -> dict[str, Any]:
    """Compare whether the deciding factory is on repeat in ``inputs`` lines with the switches
    in the replay up to each decision's state frame. Every other builder has 0."""
    decisions = on_repeat = 0
    mismatches = []
    for event in engine_log.records(lines, engine_log.next_order):
        if event.kind != "inputs":
            continue
        decisions += 1
        state_frame = max(event.frame - 1, 0)
        # LogInputs omits numeric zero. A missing model input is explicitly null.
        live = event.inputs.get(factory_state.FACTORY_REPEAT, 0)
        frames = timeline.repeat_frames.get(event.unit, [])
        switches = bisect.bisect_right(frames, state_frame)
        expected = int(switches > 0 and timeline.repeat_states[event.unit][switches - 1])
        on_repeat += expected
        if live != expected:
            mismatches.append(
                {"state_frame": state_frame, "unit": event.unit, "live": live, "replay": expected}
            )
    return {
        "decisions": decisions,
        "decisions_on_repeat": on_repeat,
        "mismatches": len(mismatches),
        "first_mismatch": mismatches[0] if mismatches else None,
    }


def queue_answers(records: Sequence[Event], policy_file: Path | None = None) -> set[str]:
    """What a team's policy answers about a factory's queue (`factory_looks.QUEUE_ANSWERS`), as
    the file it played says, or else the library when it read the file. Older logs say
    neither: there it is what the looks at the factories tell."""
    header = _played_header(records, policy_file)
    if header is not None:
        return _queue_answers_of(header)
    model = _policy_model(records)
    if model is not None and model.queue_answers is not None:
        return set(model.queue_answers)
    told = {
        factory_looks.CHANGE: ("factory_check", "p"),
        factory_looks.REPLACE: ("factory_queue", "p_replace"),
        factory_looks.REPEAT: ("factory_queue", "p_repeat"),
    }
    return {
        answer
        for answer, (kind, field) in told.items()
        if any(event.kind == kind and getattr(event, field) is not None for event in records)
    }


def _queue_answers_of(header: Mapping[str, Any]) -> set[str]:
    return {
        answer for answer in factory_looks.QUEUE_ANSWERS if header["shape"].get(f"factory_{answer}")
    }


def reads_factory_repeat(records: Sequence[Event], policy_file: Path | None = None) -> bool:
    """Whether a team's policy reads if the deciding factory is on repeat, told as in
    `reads_strike_air`."""
    header = _played_header(records, policy_file)
    if header is not None:
        return factory_state.FACTORY_REPEAT in header["inputs"]["numeric"]
    model = _policy_model(records)
    if model is not None and model.factory_repeat is not None:
        return bool(model.factory_repeat)
    return any(
        event.kind == "inputs" and factory_state.FACTORY_REPEAT in event.inputs for event in records
    )


def queue_record_errors(records: Sequence[Event], policy_file: Path | None = None) -> list[str]:
    """What is wrong with a team's records of its factories' queues
    (`factory_looks.record_errors`), as one line for each kind of fault: the first of them and
    how many more there are."""
    header = _played_header(records, policy_file)
    errors = factory_looks.record_errors(
        records,
        queue_answers(records, policy_file),
        header["inputs"]["answers"] if header is not None else None,
    )
    alike: dict[str, list[dict[str, Any]]] = {}
    for error in errors:
        alike.setdefault(error["error"], []).append(error)
    return [
        f"frame {found[0]['frame']}: unit {found[0]['unit']}: {what}"
        + (f" (and {len(found) - 1} more)" if len(found) > 1 else "")
        for what, found in alike.items()
    ]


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


def reads_strike_air(records: Sequence[Event], policy_file: Path | None = None) -> bool:
    """Whether a team's policy reads how near enemy bombers and gunships are. The file it
    played says so, or else the library when it read the file: a library that then leaves the
    numbers out must not pass for a policy without them. Older logs say neither."""
    nearest = global_awareness.STRIKE_AIR_NUMERIC[0]
    header = _played_header(records, policy_file)
    if header is not None:
        return nearest in header["inputs"]["numeric"]
    model = _policy_model(records)
    if model is not None and model.strike_air is not None:
        return bool(model.strike_air)
    return any(event.kind == "inputs" and nearest in event.inputs for event in records)


def _policy_model(records: Sequence[Event]) -> Event | None:
    """The line in which the library says which policy the team plays."""
    return next((line for line in records if line.kind == "model" and line.role == "policy"), None)


def plays_another_policy(records: Sequence[Event], policy_file: Path) -> bool:
    """Whether the library read another file than `policy_file`. Older logs do not say."""
    model = _policy_model(records)
    if model is None or model.sha256 is None:
        return False
    return model.sha256 != hashlib.sha256(policy_file.read_bytes()).hexdigest()


def _played_header(records: Sequence[Event], policy_file: Path | None) -> dict[str, Any] | None:
    """The header of `policy_file`, or None when the team played another file."""
    if policy_file is None or plays_another_policy(records, policy_file):
        return None
    from reason8.policy import export

    return export.read_header(policy_file)


def compare_game(
    lines_by_team: Mapping[int, Sequence[Event | str]],
    state: Path,
    replay: Replay,
    policy_dir: Path | None = None,
    content_dir: Path | None = None,
    policy_file: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """`compare` for teams with logged entities or map inputs, using the policy table's types and
    metal spots (`policy_dir`, by default the current policy table,
    `reason8.context.policy.NAME`, which the policy the bot plays is trained on), against
    the entities of the state format each team's policy reads (``state_format`` in the
    result). The factories' queues are those the orders in the `replay` make."""
    from reason8.context.policy import NAME, dataset_dir

    map_name = replay.meta.get("map")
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
    strike_air_teams = {
        team
        for team, found in by_team.items()
        if any(event.kind == "inputs" for event in found) and reads_strike_air(found, policy_file)
    }
    queue_teams = {
        team: answers
        for team, found in by_team.items()
        if (answers := queue_answers(found, policy_file))
    }
    repeat_teams = {
        team for team, found in by_team.items() if reads_factory_repeat(found, policy_file)
    }
    by_team = {
        team: found
        for team, found in by_team.items()
        if team in awareness_teams | strike_air_teams | set(queue_teams)
        or any(event.kind == "entities" for event in found)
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
    has_v5 = any(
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
    strike_air: np.ndarray | None = None
    enemy_types_by_id = None
    plays_back_factories = has_v5 or bool(queue_teams) or bool(repeat_teams & by_team.keys())
    timeline: factory_state.FactoryTimeline | None = None
    if (plays_back_factories or awareness_teams or strike_air_teams) and raw_game is not None:
        game_ver = str(raw_game["game"]["game"][0])
        bar_dir = content_dir or (data_dir() / "bar")
        costs = factory_state.unit_metal_costs(bar_dir, game_ver, vocabulary)
        if awareness_teams or strike_air_teams:
            enemy_types_by_id = global_awareness.visible_enemy_types(bar_dir, game_ver, vocabulary)
            can_fly, armed = global_awareness.unit_awareness_traits(bar_dir, game_ver, vocabulary)
            strike_air = global_awareness.strike_air_types(bar_dir, game_ver, vocabulary)
        if plays_back_factories:
            bt = pl.read_parquet(directory / "builder_types.parquet")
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
            orders, repeats = _replayed_factory_orders(replay)
            timeline = factory_state.play_back_factories(
                raw_game["events"],
                orders,
                factory_defs,
                ally_teams,
                int(raw_game["game"]["last_frame"][0] or 0),
                repeats,
            )

    results: dict[int, dict[str, Any]] = {}
    for team, found in by_team.items():
        entry: dict[str, Any] = {
            "state_format": formats[team],
            **compare(found, games[formats[team]], team, type_moves),
        }
        if timeline is not None and team in repeat_teams:
            entry["factory_repeat"] = compare_factory_repeat(found, timeline)
        if timeline is not None and factory_looks.CHANGE in queue_teams.get(team, ()):
            last_frame = max(event.frame for event in found)
            entry["factory_checks"] = factory_looks.compare_checks(
                found, timeline, team, last_frame
            )
        if has_v5 and timeline is not None and costs is not None and raw_game is not None:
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
                state_events=raw_game["events"],
            )
            if awareness_result["decisions"] > 0:
                entry["global_awareness_scalars"] = awareness_result
        if team in strike_air_teams and strike_air is not None:
            entry["strike_air_scalars"] = compare_strike_air_scalars(
                found, games[formats[team]], team, strike_air, enemy_types_by_id
            )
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


def compare_answers(
    records_by_team: Mapping[int, Sequence[Event]], policy_file: Path
) -> dict[str, dict[int, dict[str, Any]]]:
    """`compare_stops` and `compare_queue_answers` for every team that logged such answers of
    `policy_file`. A team that played another file gave the answers of that one."""
    played = {
        team: records
        for team, records in records_by_team.items()
        if not plays_another_policy(records, policy_file)
    }
    return {
        "policy_stops_by_team": {
            team: compare_stops(records, policy_file)
            for team, records in played.items()
            if any(event.kind == "batch_follows" for event in records)
        },
        "queue_answers_by_team": {
            team: compare_queue_answers(records, policy_file)
            for team, records in played.items()
            if queue_answers(records, policy_file)
        },
    }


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


def compare_queue_answers(lines: Iterable[Event | str], policy_file: Path) -> dict[str, Any]:
    """The probabilities the library drew from for what a look does with a factory's queue
    (``change``, ``replace`` and ``repeat``), against the ONNX policy bundle evaluated from the
    same inputs and the same orders, for the looks whose entities it logged: per answer, how
    many there were and how far apart the two are. Records that do not hold
    (`factory_looks.record_error`) are left out here and are errors of `queue_record_errors`."""
    from reason8.policy import export

    policy = export.OnnxPolicy.load(policy_file)
    answers = {name: index for index, name in enumerate(policy.header["inputs"]["answers"])}
    given = _queue_answers_of(policy.header)
    looks: dict[tuple[int, int], dict[str, Event]] = {}
    for event in engine_log.records(lines, engine_log.next_order):
        if event.kind in factory_looks.KINDS and factory_looks.record_error(event, given, answers):
            continue
        if event.kind in ("inputs", "entities", *factory_looks.KINDS):
            looks.setdefault((event.frame, event.unit), {})[event.kind] = event
    differences: dict[str, list[float]] = {"change": [], "replace": [], "repeat": []}

    def compare_probability(answer: str, logit: np.ndarray, logged: float) -> None:
        expected = 1.0 / (1.0 + math.exp(-float(np.asarray(logit).reshape(-1)[0])))
        differences[answer].append(abs(expected - logged))

    for look in looks.values():
        check, queue = look.get("factory_check"), look.get("factory_queue")
        if not (check or queue) or "inputs" not in look or "entities" not in look:
            continue
        arrays = decision_arrays(
            events.numbers(look["inputs"].inputs), entities_of(look["entities"]), policy.header
        )
        if check:
            compare_probability("change", policy.encode(arrays)["change"], check.p)
        if queue:
            # a factory's orders have no place
            orders = [
                {"answer": answers[name], "dx": 0, "dz": 0, "has_place": False}
                for name in queue.answers
            ]
            last = policy.evaluate_decision(arrays, orders)[-1]
            for answer, logged in (("replace", queue.p_replace), ("repeat", queue.p_repeat)):
                if logged is not None:
                    compare_probability(answer, last[answer], logged)
    return {
        answer: {
            "looks": len(found),
            "largest_difference": round(max(found), 5) if found else None,
            "within_0.001": _share(sum(value <= 1e-3 for value in found), len(found)),
        }
        for answer, found in differences.items()
    }
