"""The neural policy's entities as the library gave them in a game, checked against the
state export of the same game.

With the policy our library logs the entities of every 32nd decision of a team, from the
first (``LogEntities`` in ``ai/native/NextOrder.cpp``): where the builder is, and every unit,
feature and metal spot of the decision's slots, as the network got them::

    Reason8 next order: team 0: frame 25: armcom 18284 commander: entities at 711 7215;
    units 18284:50:0:-1:0:0:100:100:12:15 ...; features 28536:-39:386:0:250:-1 ...;
    spots 0:5745:-6903:9.01562:0 ...

(a unit is ``id:type:side:task:dx:dz:health:build:age:flags``, a feature
``id:dx:dz:metal:energy:wreck``, a metal spot ``index:dx:dz:metal:state``, followed for a
policy that reads the danger at the spots by ``enemies:remembered:allies:enemy_land:
own_land``; the event file has the same as arrays.)

`compare` makes the entities the team had at the decision's state frame from the export, as
``reason8 policy prepare`` makes them from a re-simulated replay (the views of
`reason8.context.team_views_sql`, `reason8.policy.samples.entity_arrays`), around the same
place, and counts where the two differ: which units and features are in the slots, for
those in both each field, and each metal spot's state, worth and danger. Metal spots are
matched by place, since BARb numbers them its own way. The export's entities are those of
the state format the team's policy was trained on, which its ``model`` record names
(`reason8.bot.events.state_format`): with the positions each second and structures' health
of format 8, or without.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.bot import engine_log, events
from reason8.bot.events import Event
from reason8.context import entities, team_views_sql, views_sql
from reason8.headless import tables
from reason8.policy import samples

UNIT_FIELDS = ("type", "side", "task", "dx", "dz", "health", "build", "age", "flags")
FEATURE_FIELDS = ("dx", "dz", "metal", "energy", "wreck")
#: A place within this many map units of the export's is the same: units that move are
#: where the last snapshot saw them in both, but the export rounds places to whole units.
PLACE_TOLERANCE = 2
#: Metal and energy within this share are the same (the library stores halves).
AMOUNT_TOLERANCE = 0.01
#: A metal spot of BARb's within this of one of the map metadata's is that spot.
SPOT_MATCH = 48
#: The danger at a spot (`reason8.policy.samples`): the counts are the same when equal,
#: how far a side's land is when within this many map units, as BARb's spots and the map
#: metadata's lie up to `SPOT_MATCH` apart.
DANGER_COUNTS = ("enemies", "remembered", "allies")
DANGER_LANDS = ("enemy_land", "own_land")
LAND_TOLERANCE = 2 * SPOT_MATCH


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
    spots = []
    for row in event.spots or []:
        spot = {
            "index": int(row[0]),
            "dx": int(row[1]),
            "dz": int(row[2]),
            "metal": float(row[3]),
            "state": int(row[4]),
        }
        if len(row) >= 10:  # the danger, from a policy that reads it
            names = (*DANGER_COUNTS, *DANGER_LANDS)
            spot |= {name: int(value) for name, value in zip(names, row[5:10], strict=True)}
        spots.append(spot)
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
    if str(state).endswith(".parquet") or tables.converted(state):
        game = tables.read_game(state)
    else:
        from reason8.headless.state import read_lines

        game = tables.to_tables(read_lines(state, snapshots=True), tables.replay_name(state))
    rows = game["game"]
    lines = entities.game_timelines(game, format_8=format_8)
    teams = {
        int(row["team"]): int(row["ally_team"]) for row in rows["teams"][0] if not row.get("gaia")
    }
    return entities.GameEntities(lines, teams, spots, vocabulary, extractors)


def game_views(
    state: Path,
    vocabulary: Sequence[str],
    extractors: Sequence[str],
    spots: pl.DataFrame,
    moments: Sequence[tuple[int, int]],
    format_8: bool = False,
) -> team_views_sql.GameViews:
    """What each team had at the `moments` (frame, team) of the game whose state is `state`,
    as `game_entities` reads it, from the SQL the policy samples are made with
    (`reason8.context.team_views_sql`): with the danger at the metal spots."""
    if str(state).endswith(".parquet") or tables.converted(state):
        game = tables.read_game(state)
    else:
        from reason8.headless.state import read_lines

        game = tables.to_tables(read_lines(state, snapshots=True), tables.replay_name(state))
    rows = game["game"]
    lines = entities.game_timelines(game, match_id=1, format_8=format_8)
    teams = {
        int(row["team"]): int(row["ally_team"]) for row in rows["teams"][0] if not row.get("gaia")
    }
    connection = views_sql.connect(threads=4, memory_limit="4GB")
    team_views_sql.load_frames(
        connection, lines, teams, spots, sorted(set(moments)), vocabulary, extractors
    )
    team_views_sql.run_queries(connection)
    return team_views_sql.GameViews(connection, 1)


def _share(found: int, total: int) -> float | None:
    return round(found / total, 3) if total else None


def compare(
    lines: Iterable[Event | str],
    game: entities.GameEntities | team_views_sql.GameViews,
    team: int,
    type_moves: np.ndarray,
) -> dict[str, Any]:
    """Where the entities of a team's logged decisions (`lines`, its records or its log
    lines) differ from those of `game` at each decision's state frame, around the same
    place. The danger at the spots is compared where both have it."""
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
        "spots_with_danger": 0,
        "spot_danger_equal": dict.fromkeys((*DANGER_COUNTS, *DANGER_LANDS), 0),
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
            if view.danger is None or "enemies" not in spot:
                continue
            totals["spots_with_danger"] += 1
            for name in DANGER_COUNTS:
                same = int(arrays[f"spots_{name}"][0, nearest]) == spot[name]
                totals["spot_danger_equal"][name] += same
                if not same:
                    differences[f"spot {name}"] = differences.get(f"spot {name}", 0) + 1
            for name in DANGER_LANDS:
                expected = int(arrays[f"spots_{name}"][0, nearest])
                same = (expected < 0) == (spot[name] < 0) and (
                    abs(expected - spot[name]) <= LAND_TOLERANCE
                )
                totals["spot_danger_equal"][name] += same
                if not same:
                    differences[f"spot {name}"] = differences.get(f"spot {name}", 0) + 1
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
        "spot_danger_equal_share": {
            name: _share(value, totals["spots_with_danger"])
            for name, value in totals["spot_danger_equal"].items()
        },
    }


def compare_game(
    lines_by_team: Mapping[int, Sequence[Event | str]],
    state: Path,
    map_name: str | None,
    policy_dir: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """`compare` for every team with logged entities, with the policy table's unit types and
    metal spots (`policy_dir`, by default the table of the models the bot plays today,
    `reason8.analysis.army.POLICY_TABLE`), against the entities of the state format each
    team's policy reads (``state_format`` in the result)."""
    from reason8.analysis.army import POLICY_TABLE
    from reason8.context.policy import dataset_dir

    directory = policy_dir or dataset_dir(POLICY_TABLE)
    types = pl.read_parquet(directory / "unit_types.parquet").sort("type")
    vocabulary = types["unit_def"].to_list()
    extractors = types.filter("extractor")["unit_def"].to_list()
    spots = pl.read_parquet(directory / "metal_spots.parquet").filter(pl.col("map") == map_name)
    type_moves = samples.type_moves_of(directory, vocabulary)
    by_team = {
        team: engine_log.records(lines, engine_log.next_order)
        for team, lines in sorted(lines_by_team.items())
    }
    by_team = {
        team: found
        for team, found in by_team.items()
        if any(event.kind == "entities" for event in found)
    }
    formats = {team: events.state_format(lines_by_team[team], "policy") for team in by_team}
    games = {
        state_format: game_views(
            state,
            vocabulary,
            extractors,
            spots.select("spot", "x", "z", "metal"),
            [
                (event.frame - 1, team)
                for team, found in by_team.items()
                if formats[team] == state_format
                for event in found
                if event.kind == "entities"
            ],
            format_8=state_format >= tables.ARMY_FORMAT,
        )
        for state_format in sorted(set(formats.values()))
    }
    return {
        team: {
            "state_format": formats[team],
            **compare(found, games[formats[team]], team, type_moves),
        }
        for team, found in by_team.items()
    }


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
        for name in ("dx", "dz", "metal", "state", *DANGER_COUNTS, *DANGER_LANDS):
            if name in spot:
                arrays[f"spots_{name}"][0, slot] = spot[name]
    return arrays


def compare_stops(lines: Iterable[Event | str], policy_file: Path) -> dict[str, Any]:
    """The stop probabilities the library computed for the orders of the batches of the
    decisions whose entities it logged, against the policy computed again in PyTorch from
    the same inputs and the same earlier orders of the batch: how many there were, at which
    orders, and how far apart the two are."""
    import torch

    from reason8.policy import export

    header = export.read_header(policy_file)
    model = export.read_file(policy_file)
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
        with torch.no_grad():
            out = model({name: torch.from_numpy(array) for name, array in arrays.items()})
        stops = torch.sigmoid(out["stop"][0]).numpy()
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
