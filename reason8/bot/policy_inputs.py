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
numbers them its own way.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.context import entities
from reason8.headless import tables
from reason8.policy import samples

ENTITIES_LINE = re.compile(r"frame (\d+): (\w+) (\d+) (\w+): entities at (\S+) (\S+); (.*)$")
UNIT_FIELDS = ("type", "side", "task", "dx", "dz", "health", "build", "age", "flags")
FEATURE_FIELDS = ("dx", "dz", "metal", "energy", "wreck")
#: A place within this many map units of the export's is the same: units that move are
#: where the last snapshot saw them in both, but the export rounds places to whole units.
PLACE_TOLERANCE = 2
#: Metal and energy within this share are the same (the library stores halves).
AMOUNT_TOLERANCE = 0.01
#: A metal spot of BARb's within this of one of the map metadata's is that spot.
SPOT_MATCH = 48


def parse_entities(text: str) -> dict[str, Any]:
    """The part of an entities line after ``entities at``: the builder's place and the
    units, features and spots, each as a dict of its fields by id."""
    match = re.match(r"(\S+) (\S+); units(.*); features(.*); spots(.*)$", text)
    if match is None:
        raise ValueError(f"not an entities line: {text[:80]}")
    units = {}
    for item in match.group(3).split():
        fields = [int(value) for value in item.split(":")]
        units[fields[0]] = dict(zip(UNIT_FIELDS, fields[1:], strict=True))
    features = {}
    for item in match.group(4).split():
        values = item.split(":")
        features[int(values[0])] = {
            "dx": int(values[1]),
            "dz": int(values[2]),
            "metal": float(values[3]),
            "energy": float(values[4]),
            "wreck": int(values[5]),
        }
    spots = []
    for item in match.group(5).split():
        index, dx, dz, metal, state = item.split(":")
        spots.append(
            {
                "index": int(index),
                "dx": int(dx),
                "dz": int(dz),
                "metal": float(metal),
                "state": int(state),
            }
        )
    return {
        "centre": (float(match.group(1)), float(match.group(2))),
        "units": units,
        "features": features,
        "spots": spots,
    }


def game_entities(
    state: Path, vocabulary: Sequence[str], extractors: Sequence[str], spots: pl.DataFrame
) -> entities.GameEntities:
    """The entities of the game whose state is `state` (a state file or one of its tables),
    with the unit types `vocabulary` and the map's metal spots `spots` (``spot``, ``x``,
    ``z``, ``metal``), as the policy table makes them from a re-simulated replay."""
    if str(state).endswith(".parquet") or tables.converted(state):
        game = tables.read_game(state)
    else:
        from reason8.headless.state import read_lines

        game = tables.to_tables(read_lines(state), tables.replay_name(state))
    rows = game["game"]
    replay = rows["replay"][0]
    moving = (
        rows.select("replay", "unit_defs")
        .explode("unit_defs")
        .unnest("unit_defs")
        .select("replay", pl.col("name").alias("unit_def"), (~pl.col("static")).alias("moves"))
    )
    lines = entities.timelines(
        game["events"],
        game["units"],
        game["features"],
        game["reclaim"],
        game["visibility"],
        game["work"],
        moving,
        pl.DataFrame({"replay": [replay], "match_id": [0]}),
    )
    teams = {
        int(row["team"]): int(row["ally_team"]) for row in rows["teams"][0] if not row.get("gaia")
    }
    return entities.GameEntities(lines, teams, spots, vocabulary, extractors)


def _share(found: int, total: int) -> float | None:
    return round(found / total, 3) if total else None


def compare(
    lines: Iterable[str],
    game: entities.GameEntities,
    team: int,
    type_moves: np.ndarray,
) -> dict[str, Any]:
    """Where the entities of a team's logged decisions (`lines`, its log lines) differ from
    those of `game` at each decision's state frame, around the same place."""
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
    for line in lines:
        match = ENTITIES_LINE.search(line)
        if match is None:
            continue
        decisions += 1
        frame = int(match.group(1))
        logged = parse_entities(f"{match.group(5)} {match.group(6)}; {match.group(7)}")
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


def compare_game(
    lines_by_team: Mapping[int, Sequence[str]],
    state: Path,
    map_name: str | None,
    policy_dir: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """`compare` for every team with logged entities, with the policy table's unit types and
    metal spots (`policy_dir`, by default the data directory's ``policy_v1``)."""
    from reason8.context.policy import dataset_dir

    directory = policy_dir or dataset_dir()
    types = pl.read_parquet(directory / "unit_types.parquet").sort("type")
    vocabulary = types["unit_def"].to_list()
    extractors = types.filter("extractor")["unit_def"].to_list()
    spots = pl.read_parquet(directory / "metal_spots.parquet").filter(pl.col("map") == map_name)
    type_moves = samples.type_moves_of(directory, vocabulary)
    game = game_entities(state, vocabulary, extractors, spots.select("spot", "x", "z", "metal"))
    return {
        team: compare(lines, game, team, type_moves)
        for team, lines in sorted(lines_by_team.items())
        if any(ENTITIES_LINE.search(line) for line in lines)
    }
