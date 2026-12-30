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
import itertools
import math
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.bot import engine_log, events
from reason8.bot.events import Event, is_number
from reason8.context import builders, entities, factory_state, global_awareness
from reason8.headless import tables
from reason8.paths import data_dir
from reason8.policy import samples
from reason8.replays.replay import CTRL_MULTIPLIER, SHIFT_MULTIPLIER, BuildOrder, Replay

# NextOrder takes full snapshots every five seconds. Between them only units in
# direct sight have position and health readings, from state format 8 on.
SNAPSHOT_FRAMES = 150
POSITION_FRAMES = 30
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
#: Metal and energy within this share are the same (the library stores halves).
AMOUNT_TOLERANCE = 0.01
#: A metal spot of BARb's within this of one of the map metadata's is that spot.
SPOT_MATCH = 48
#: The least share of the units in the slots of both sides, over a game's teams, whose field
#: is the same. Moments of reading differ a little in a sound game too: one of a corrected
#: library agrees on 99.8% of the healths and 99.6% of the ages. The best of 96 games of the
#: library before, which placed structures under construction unlike the samples, agree on
#: 98.1% and 97.8%.
UNIT_FIELD_FLOORS = {"type": 0.999, "side": 0.999, "flags": 0.995, "health": 0.985, "age": 0.985}
#: The same for what the team's own finished builders work on, without the units that have no
#: build list (`builders.OTHER_BUILDER`, resurrection bots), whose help the library often
#: misses. The corrected library agrees on 97%, the one before, which took the way to a site
#: for work, on at most 51% in 11 games. Over all units the share is no measure: allies and
#: enemies have no work the library sees.
OWN_BUILDER_TASK_FLOOR = 0.85
#: The least share of the units either side has that both have.
UNITS_IN_BOTH_FLOOR = 0.95
#: The least share of a policy's decisions with the same unfinished structures and factories.
V5_FLOOR = 0.99
#: The library and the policy's file agree on a stop's chance within this.
STOP_TOLERANCE = 1e-3
#: Shares of fewer units than this are not judged.
FEWEST_UNITS = 200
#: A type of which the export has this many units is missing when the library has less than
#: half of them.
FEWEST_OF_A_TYPE = 20
#: Walls and turrets that close are neutral in BAR, and the library's lists of units leave
#: neutral ones out. Accepted: without them a policy answers 0.2% of decisions otherwise.
NEUTRAL_STRUCTURES = frozenset(
    {
        *("armdrag", "armfdrag", "armfort", "armclaw", "armlwall"),
        *("cordrag", "corfdrag", "corfort", "cormaw", "cormwall"),
        *("legdrag", "legfdrag", "legfort", "legforti", "legdtr", "legrwall"),
    }
)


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
    builder_types: Collection[int] = (),
    *,
    each_second: bool = False,
) -> dict[str, Any]:
    """Where the entities of a team's logged decisions (`lines`, its records or its log
    lines) differ from those of `game` at each decision's state frame, around the same
    place. ``own_builder_tasks`` are the team's own finished units of `builder_types`: the
    library sees no other unit's work."""
    decisions = 0
    own_builder_tasks = own_builder_tasks_equal = 0
    expected_types: Counter[int] = Counter()
    missing_types: Counter[int] = Counter()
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
    radar = _RadarObservations(game, team, each_second=each_second)
    for event in engine_log.records(lines, engine_log.next_order):
        if event.kind != "entities":
            continue
        decisions += 1
        frame = event.frame
        logged = entities_of(event)
        view = game.at(frame - 1, team)
        radar.apply(view.units, frame - 1)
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
        expected_types.update(fields["type"] for fields in expected_units.values())
        missing_types.update(
            fields["type"] for unit, fields in expected_units.items() if unit not in logged["units"]
        )
        for unit, fields in logged["units"].items():
            expected = expected_units.get(unit)
            if expected is None:
                continue
            totals["units_in_both"] += 1
            if (
                expected["side"] == entities.OWN
                and expected["flags"] & samples.UNIT_FINISHED
                and expected["type"] in builder_types
            ):
                own_builder_tasks += 1
                own_builder_tasks_equal += fields["task"] == expected["task"]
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
        "unit_fields_equal": totals["unit_fields_equal"],
        "own_builder_tasks": own_builder_tasks,
        "own_builder_tasks_equal": own_builder_tasks_equal,
        "types_expected": _by_name(game, expected_types),
        "types_missing": _by_name(game, missing_types),
        "features_in_both_share": _share(features_both, totals["features_logged"]),
        "feature_fields_equal_share": {
            name: _share(value, features_both)
            for name, value in totals["feature_fields_equal"].items()
        },
        "spot_states_equal_share": _share(totals["spot_states_equal"], totals["spots_matched"]),
        "spot_metal_equal_share": _share(totals["spot_metal_equal"], totals["spots_matched"]),
    }


class _RadarObservations:
    def __init__(self, game: entities.GameEntities, team: int, *, each_second: bool):
        self.game = game
        self.team = team
        self.each_second = each_second
        self.snapshots: dict[int, dict[int, tuple[bool, bool, float]]] = {}

        # A transfer between enemies never tells SeenPlaces to forget the unit.
        self.since = game.from_frame.copy()
        enemy = (game.ally_team >= 0) & (game.ally_team != game.teams[team])
        previous = {}
        for row in np.argsort(game.from_frame, kind="stable"):
            if not enemy[row]:
                continue
            unit = game.unit_id[row]
            earlier = previous.get(unit)
            if earlier is not None and game.until_frame[earlier] == game.from_frame[row]:
                self.since[row] = self.since[earlier]
            previous[unit] = row

    def apply(self, units: Mapping[str, np.ndarray], frame: int) -> None:
        radar = np.flatnonzero((units["side"] == entities.ENEMY) & ~units["in_sight"])
        if not radar.size:
            return

        units["health"][radar] = np.nan
        units["place_age"][radar] = 0
        game = self.game
        alive = np.flatnonzero((game.from_frame <= frame) & (frame < game.until_frame))
        lives = dict(zip(game.unit_id[alive], alive, strict=True))
        interval = POSITION_FRAMES if self.each_second else SNAPSHOT_FRAMES
        for row in radar:
            unit = units["unit_id"][row]
            life = lives[unit]
            placed = False
            for at in range(frame - frame % interval, int(self.since[life]) - 1, -interval):
                whole = at % SNAPSHOT_FRAMES == 0
                reading = self._snapshot(at).get(unit)
                if reading is None:
                    if whole:
                        break
                    continue
                in_sight, finished, health = reading
                if not whole and not (in_sight and finished):
                    continue
                if not self.each_second and in_sight and finished and not game.moves[life]:
                    continue
                # A radar line refreshes the place but keeps the last health seen.
                if not placed:
                    units["place_age"][row] = frame - at
                    placed = True
                if in_sight:
                    units["health"][row] = health
                    break

    def _snapshot(self, frame: int) -> dict[int, tuple[bool, bool, float]]:
        if frame not in self.snapshots:
            observed = self.game.units_at(frame, self.team)
            self.snapshots[frame] = {
                observed["unit_id"][row]: (
                    observed["in_sight"][row],
                    observed["finished"][row],
                    observed["health"][row],
                )
                for row in np.flatnonzero(observed["side"] == entities.ENEMY)
            }
        return self.snapshots[frame]


def errors(reports: Mapping[int, Mapping[str, Any]]) -> list[str]:
    """What a game's check fails on, from its `compare_game`. One library plays every team, so
    the shares are over all of them."""
    found = []
    both = sum(report["units_in_both"] for report in reports.values())
    for side in ("units_logged", "units_expected"):
        units = sum(report[side] for report in reports.values())
        if units >= FEWEST_UNITS and both / units < UNITS_IN_BOTH_FLOOR:
            found.append(
                f"policy units: {both / units:.1%} of the {units} {side.removeprefix('units_')} "
                f"are in both the log and the export, not {UNITS_IN_BOTH_FLOOR:.0%}"
            )
    for name, floor in UNIT_FIELD_FLOORS.items():
        equal = sum(report["unit_fields_equal"][name] for report in reports.values())
        if both >= FEWEST_UNITS and equal / both < floor:
            hint = " (is --policy-table the one of the policy played?)" if name == "type" else ""
            found.append(
                f"policy units: {name} agrees with the export for {equal / both:.1%} of {both}, "
                f"not {floor:.1%}{hint}"
            )
    tasks = sum(report["own_builder_tasks"] for report in reports.values())
    equal = sum(report["own_builder_tasks_equal"] for report in reports.values())
    if tasks >= FEWEST_UNITS and equal / tasks < OWN_BUILDER_TASK_FLOOR:
        found.append(
            f"policy units: the work of own builders agrees with the export for "
            f"{equal / tasks:.1%} of {tasks}, not {OWN_BUILDER_TASK_FLOOR:.0%}"
        )
    return found + _missing_types(reports) + _v5_errors(reports)


def _missing_types(reports: Mapping[int, Mapping[str, Any]]) -> list[str]:
    missing: Counter[str] = Counter()
    expected: Counter[str] = Counter()
    for report in reports.values():
        missing.update(report["types_missing"])
        expected.update(report["types_expected"])
    return [
        f"policy units: {absent} of {expected[name]} {name} are missing from the log"
        for name, absent in missing.most_common()
        if name not in NEUTRAL_STRUCTURES
        and expected[name] >= FEWEST_OF_A_TYPE
        and 2 * absent > expected[name]
    ]


def _v5_errors(reports: Mapping[int, Mapping[str, Any]]) -> list[str]:
    scalars = [report["v5_scalars"] for report in reports.values() if "v5_scalars" in report]
    found = []
    for name in factory_state.V5_NUMERIC:
        checked = sum(report["checked"][name] for report in scalars)
        equal = sum(report["equal"][name] for report in scalars)
        if checked and equal / checked < V5_FLOOR:
            found.append(
                f"policy input {name} agrees with the export in {equal / checked:.1%} of "
                f"{checked} decisions, not {V5_FLOOR:.0%}"
            )
    return found


def _by_name(game: entities.GameEntities, counts: Counter[int]) -> dict[str, int]:
    return {_type_name(game, kind): count for kind, count in counts.most_common()}


def _type_name(game: entities.GameEntities, kind: int) -> str:
    return next((name for name, index in game.index.items() if index == kind), entities.RADAR_BLIP)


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
    `reason8.policy.samples`. The library leaves out a number that is zero."""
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
        decisions += 1
        state_frame = max(event.frame - 1, 0)
        view = game.at(state_frame, team)
        if res_frames:
            pos = bisect.bisect_right(res_frames, state_frame) - 1
            metal_income = res_incomes[pos] if pos >= 0 else 0.0
        else:
            raw_income = logged.get("metal_income", 0.0)
            metal_income = float(raw_income) if is_number(raw_income) else 0.0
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
        for name, target in expected.items():
            logged_val = logged.get(name, 0.0)
            actual = float(logged_val) if is_number(logged_val) else math.inf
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
            if is_number(actual):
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
        if all(is_number(actual) for actual in logged):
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
    """The units added to and taken from every factory's queue and the switches of its
    repeat, as `factory_state.play_back_factories` reads them. The replay has every order the
    engine took, whoever gave it: the library's own records miss BARb's counts and what an
    earlier owner queued. The bot sends a place with its factory orders, which the replay
    reader takes for orders of structures; the playback leaves out those of other builders."""
    orders = [
        (order.frame, factory, order.unit, _units_added(order))
        for order in replay.build_orders()
        if order.unit
        for factory in order.builders or ()
    ]
    switches = [
        (command["frame"], factory, command["params"][0] != 0)
        for command in replay.commands("REPEAT")
        if command.get("params")
        for factory in command.get("units") or ()
    ]
    schema = {"frame": pl.Int32, "builder_id": pl.Int32, "unit": pl.String, "count": pl.Int32}
    repeats = {"frame": pl.Int32, "factory": pl.Int32, "on": pl.Boolean}
    return (
        pl.DataFrame(orders, schema=schema, orient="row"),
        pl.DataFrame(switches, schema=repeats, orient="row"),
    )


def _units_added(order: BuildOrder) -> int:
    """The reader counts the units of a factory order alone, by its shift and ctrl, and
    those a right click takes away below zero."""
    if order.kind == "factory":
        return order.count
    count = SHIFT_MULTIPLIER if "shift" in order.opts else 1
    count *= CTRL_MULTIPLIER if "ctrl" in order.opts else 1
    return -count if "right" in order.opts else count


def uses_map_awareness(records: Sequence[Event], policy_file: Path | None = None) -> bool:
    """Check each team's model separately. Older logs have no capability flag."""
    for event in records:
        if event.kind == "model" and event.role == "policy" and event.map_awareness is not None:
            return bool(event.map_awareness)
    return _reads(global_awareness.GLOBAL_AWARENESS_NUMERIC, records, policy_file)


def _reads(names: Collection[str], records: Sequence[Event], policy_file: Path | None) -> bool:
    """Whether a team's policy reads any of the inputs `names`, by its logged inputs or its
    file. The library leaves out an input that is zero, so the log alone cannot say no."""
    if any(
        event.kind == "inputs" and any(name in event.inputs for name in names) for event in records
    ):
        return True
    if policy_file is None:
        return False
    from reason8.policy import export

    return not set(names).isdisjoint(export.read_header(policy_file)["inputs"]["numeric"])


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

    directory = policy_dir or dataset_dir(NAME)
    types = pl.read_parquet(directory / "unit_types.parquet").sort("type")
    vocabulary = types["unit_def"].to_list()
    extractors = types.filter("extractor")["unit_def"].to_list()
    map_name = replay.meta.get("map")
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
    v5_teams = {
        team
        for team, found in by_team.items()
        if any(event.kind == "inputs" for event in found)
        and _reads(factory_state.V5_NUMERIC, found, policy_file)
    }
    builder_kinds = pl.read_parquet(directory / "builder_types.parquet")
    others = builder_kinds.filter(pl.col("builder_kind") == builders.OTHER_BUILDER)["unit_def"]
    judged = set(builder_kinds["unit_def"]) - set(others)
    builder_types = {code for code, name in enumerate(vocabulary) if name in judged}
    costs: np.ndarray | None = None
    can_fly: np.ndarray | None = None
    armed: np.ndarray | None = None
    enemy_types_by_id = None
    timeline: factory_state.FactoryTimeline | None = None
    if (v5_teams or awareness_teams) and raw_game is not None:
        game_ver = str(raw_game["game"]["game"][0])
        bar_dir = content_dir or (data_dir() / "bar")
        costs = factory_state.unit_metal_costs(bar_dir, game_ver, vocabulary)
        if awareness_teams:
            enemy_types_by_id = global_awareness.visible_enemy_types(bar_dir, game_ver, vocabulary)
            can_fly, armed = global_awareness.unit_awareness_traits(bar_dir, game_ver, vocabulary)
        if v5_teams:
            factories = builder_kinds.filter(pl.col("builder_kind") == builders.FACTORY)
            factory_defs = set(factories["unit_def"]) | set(factories["builder_unit"])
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
            **compare(
                found,
                games[formats[team]],
                team,
                type_moves,
                builder_types,
                each_second=formats[team] >= tables.ARMY_FORMAT,
            ),
        }
        if team in v5_teams and costs is not None and raw_game is not None:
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
        "largest_difference": float(found.max()) if found.size else None,
        "within_0.001": round(float((found <= 1e-3).mean()), 4) if found.size else None,
    }


def stop_errors(reports: Mapping[int, Mapping[str, Any]]) -> list[str]:
    """What a game's check fails on, from its teams' `compare_stops`."""
    return [
        f"policy stops of team {team}: a chance is {report['largest_difference']:.5f} from the "
        f"policy file's, over {STOP_TOLERANCE}"
        for team, report in reports.items()
        # a chance that is no number is not within the tolerance either
        if report["orders"] and not report["largest_difference"] <= STOP_TOLERANCE
    ]
