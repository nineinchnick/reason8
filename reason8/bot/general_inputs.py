"""The army general's inputs as the library had them in a game, checked against the
inputs its training builds from the same game's state export.

With ``army_control=general`` and ``log_inputs=on`` the general
(``ai/native/GeneralController.cpp``) logs the grid of every decision
(``general_inputs``: every channel of every cell, as half-precision numbers in base64)
next to the decision itself (``general_decision``: its moment, whether a 30 s tick
made it and the kinds of the events that did).

`compare_game` runs the training's queries (``reason8/army/sql/general`` with the settings
of `reason8.army.general_data`) over the game's state tables, as the training runs them over
a re-simulated replay's: the timelines of `reason8.context.entities.game_timelines`, the
threats and hurt units of the army table (`reason8.analysis.army.hurt_events`,
`reason8.context.army.threat_rows`) and the teammates' pings, here those the bots logged.
It runs the queries of what else the team knew (`training.KNOWLEDGE_FILES`) the same way,
with the unit kinds of the general's bundle (its ``unit_classes.json``), and packs the
queries' cells at the library's moments as the training packs them
(`reason8.army.general.pack`). It counts, per channel the bundle's network reads, the
moments where a cell differs.
It also sets the moments the queries make against the library's: the ticks, and the
moments of events by the 5 s stretch they fall in.

Radar blips stand where radar's error puts them: the engine's error in the game, the
queries' own error (``radar_error.sql``) in the training, so ``enemy_radar`` differs in
place where the enemy is on radar only.

The engine's interface for AIs gives a unit's middle (``Unit_getPos``: the middle of its
body, plus radar's error on radar), where the export writes its base, and gives AIs no
other place. A unit near a cell's edge can stand in the cell across it live. A channel
whose differences at a moment are all such moves, metal or counts gone from one cell and
come to the next, across an edge a unit stands near (`position_points`), is counted as a
``position point`` of its own and not as a difference.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb
import numpy as np
import polars as pl
import torch

from reason8.analysis import army as analysis
from reason8.analysis.unit_classes import ARMY, SCOUT
from reason8.army import general
from reason8.army import general_data as training
from reason8.bot.events import Event
from reason8.context import army as context_army
from reason8.context import entities, views_sql
from reason8.context.army_loader import CLASS_INDEX
from reason8.context.army_views_sql import set_numbering
from reason8.headless import tables
from reason8.paths import data_dir

#: The game every table of the check is keyed by.
MATCH = 0
#: The library's pings that ask for help (``ai/native/TeamPings.h``).
HELP_PING = "need_help"
#: Inputs within this, relative, plus `ABSOLUTE_TOLERANCE` are the same: both sides store
#: half-precision numbers, which keep about three digits.
TOLERANCE = 2e-3
ABSOLUTE_TOLERANCE = 2e-3
#: What the export rebuilds from its samples, every 5 s, where the library sees every
#: frame: the enemy the team saw and remembers, hurt units and damage, wrecks and the
#: events. The training reads the export's.
SAMPLED = frozenset(
    {
        "enemy_army",
        "enemy_structures",
        "enemy_radar",
        "enemy_players",
        "enemy_raider",
        "enemy_assault",
        "enemy_artillery",
        "enemy_antiair",
        "enemy_support",
        "enemy_air",
        "enemy_fighter",
        "enemy_naval",
        "enemy_seen_buildings_energy",
        "enemy_seen_buildings_extractors",
        "enemy_seen_buildings_production",
        "enemy_seen_buildings_towers",
        "enemy_seen_buildings_antiair",
        "enemy_remembered_buildings_energy",
        "enemy_remembered_buildings_extractors",
        "enemy_remembered_buildings_production",
        "enemy_remembered_buildings_towers",
        "enemy_remembered_buildings_antiair",
        "enemy_remembered_blips",
        "enemy_remembered_army",
        "enemy_remembered_age",
        "enemy_army_before",
        "enemy_commanders",
        "enemy_army_damage",
        "enemy_army_tech2",
        "enemy_tower_reach",
        "enemy_antiair_reach",
        "enemy_starts_uncleared",
        "event_ping",
        "event_help",
        "event_threat",
        "event_ally_threat",
        "event_big",
        "event_loss",
        "event_sighting",
        "event_arrival",
        "lost_metal",
        "damaged",
        "own_army_damage",
        "wreck_metal",
        "in_sight",
        "unseen_age",
    }
)
#: What lights up at one moment: judged by the share of moments that differ.
FLAGS = frozenset(general.MOMENT_KINDS)
#: A channel fails when its differences, in metal or counts, exceed this share of its
#: values in more than `MOMENTS_LIMIT` of the moments compared. In the four games of the
#: confirmation and one played with this check's build, own and allied units and buildings
#: differed by up to 6.4%, the sampled channels by up to 71% (``enemy_remembered_blips``,
#: of which the library holds fewer than the export in every game) and the flags in 8% of
#: the moments, but for three teams that the library's two known faults fail: one on its
#: losses (all of ``event_loss``), two on a fusion reactor on a cell's edge
#: (``own_buildings_energy`` 43%, ``ally_buildings_energy`` 11%). Doubling a sampled
#: channel gave at least 85% in those games, but for tower and anti-air reach and
#: remembered towers and anti-air (64% to 70%).
EXACT_LIMIT = 0.10
SAMPLED_LIMIT = 0.80
FLAGS_LIMIT = 0.15
MOMENTS_LIMIT = 0.05
#: The channels `reason8.army.general.pack` writes as logarithms of metal and of counts.
LOG_SCALES = {
    **dict.fromkeys(general.LOG_METAL_CHANNELS, 100),
    **dict.fromkeys(general.LOG_COUNT_CHANNELS, 1),
    "metal_spots": 1,
    "army_metal": 1000,
    "scout_metal": 100,
    "own_metal_income": 10,
    "own_energy_income": 100,
    "team_metal_income": 10,
    "team_energy_income": 100,
    "largest_enemy_army": 1000,
}
LOG_CHANNELS = [general.CHANNELS.index(name) for name in LOG_SCALES]
SCALES = np.array(list(LOG_SCALES.values()))[:, None]
ARMY_UNITS = general.CHANNELS.index("army_units")
#: The queries that make the moments; those after them read the moments.
MOMENT_FILES = 6
#: The live moments, in place of the queries' own, for the queries after `MOMENT_FILES`.
LIVE_MOMENTS = Path(__file__).parent / "sql" / "general_live_moments.sql"
#: The cells across the edges units stand near (module docs).
POSITION_POINTS = Path(__file__).parent / "sql" / "general_position_points.sql"
#: The most the library's place of a unit was found off the export's, in map units: the
#: middle of a structure's body against its base, and of a unit that moves, which leans
#: with the ground it stands on.
STRUCTURE_POINT_OFFSET = 16
MOBILE_POINT_OFFSET = 40

type Edges = Mapping[tuple[int, int], frozenset[tuple[int, int]]]


def compare_game(
    lines_by_team: Mapping[int, Sequence[Event]],
    state: Path,
    map_name: str,
    data: Path | None = None,
    bundle: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """For every team whose general logged its inputs: its moments against the queries'
    and its inputs against theirs at its moments (module docs). `bundle` is the general's
    folder the AI played, for its unit kinds and the channels its network reads; without
    it the kinds come from the game's unit files and every channel is compared."""
    logged = {
        team: [event for event in lines if event.kind == "general_inputs"]
        for team, lines in lines_by_team.items()
    }
    logged = {team: found for team, found in logged.items() if found}
    if not logged:
        return {}
    decisions = {
        team: [event for event in lines_by_team[team] if event.kind == "general_decision"]
        for team in logged
    }
    pings = [
        {
            "team": team,
            "frame": event.frame,
            "x": float(event.x),
            "z": float(event.z),
            "help": event.ping == HELP_PING,
        }
        for team, lines in lines_by_team.items()
        for event in lines
        if event.kind == "ping"
    ]
    unclamped = {
        team
        for team, lines in lines_by_team.items()
        if any(event.kind == "general_models" and event.clamp_game_time is False for event in lines)
    }
    data = data or data_dir()
    game = GameTables(state, data, map_name, bundle_kinds(bundle) if bundle else None)
    read = bundle_channels(bundle) if bundle else list(general.CHANNELS)
    with TemporaryDirectory() as temporary:
        built = game.run(Path(temporary), decisions, pings, unclamped)
    return {
        team: {
            "moments": compare_moments(decisions[team], built["queried"], team),
            "inputs": compare_inputs(
                logged[team],
                built["inputs"],
                built["frames"],
                team,
                channels=read,
                edges=built["edges"],
            ),
        }
        for team in logged
    }


def bundle_kinds(bundle: Path) -> pl.DataFrame:
    """The unit kinds the general's bundle gives the library (``unit_classes.json``), as
    `training.general_kinds` makes them."""
    classes = json.loads((bundle / "unit_classes.json").read_text(encoding="utf-8"))
    return pl.DataFrame(
        [
            {
                "unit_def": name,
                "class": kind["class"],
                "metal": kind["metal"],
                "extractor": kind["extractor"],
                "building": kind.get("building"),
                "tech": kind.get("tech", 1),
                "range": kind.get("range", 0.0),
            }
            for name, kind in sorted(classes.items())
        ],
        schema={
            "unit_def": pl.String,
            "class": pl.String,
            "metal": pl.Float64,
            "extractor": pl.Boolean,
            "building": pl.String,
            "tech": pl.Int8,
            "range": pl.Float64,
        },
    )


def bundle_channels(bundle: Path) -> list[str]:
    """The channels the bundle's network reads, by its manifest."""
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    channels = manifest["channels"]
    return [*channels["cells"], *channels["static"], *channels["global"]]


def live_settings(span: int) -> dict:
    return {**training.SETTINGS, "end_frame": span, "last_frame": span}


def clamp_times(packed: general.Packed, unclamped: set[int]) -> None:
    late = (
        packed.moments.select(
            (pl.col("frame") > training.LAST_MOMENT) & ~pl.col("team").is_in(unclamped)
        )
        .to_series()
        .to_numpy()
    )
    packed.globals[late, general.GLOBAL.index("minute")] = training.LAST_MOMENT / (
        20 * 60 * general.SECOND
    )


class GameTables:
    """The tables of one game that the training's queries read, from its state export."""

    def __init__(self, state: Path, data: Path, map_name: str, kinds: pl.DataFrame | None):
        self.map_name = map_name
        if str(state).endswith(".parquet") or tables.converted(state):
            found = tables.read_game(state)
        else:
            from reason8.headless.state import read_lines

            found = tables.to_tables(read_lines(state, snapshots=True), tables.replay_name(state))
        rows = found["game"]
        self.span = int(rows["last_frame"][0])
        self.timelines = entities.game_timelines(found, match_id=MATCH, format_8=True)
        teams = [row for row in rows["teams"][0] if not row.get("gaia")]
        self.teams = pl.DataFrame(
            {
                "match_id": [MATCH] * len(teams),
                "team": [int(row["team"]) for row in teams],
                "ally_team": [int(row["ally_team"]) for row in teams],
                "map_x": [int(rows["map_x"][0])] * len(teams),
                "map_z": [int(rows["map_z"][0])] * len(teams),
            },
            schema={
                "match_id": pl.Int64,
                "team": pl.Int16,
                "ally_team": pl.Int16,
                "map_x": pl.Int32,
                "map_z": pl.Int32,
            },
        )
        army = data / "datasets" / "army_v5"
        self.kinds = (
            kinds
            if kinds is not None
            else training.general_kinds(
                pl.read_parquet(army / "unit_classes.parquet"),
                data / "bar",
                [str(rows["game"][0])],
            )
        )
        self.army_queues = found["army_queues"]
        self.visibility = found["visibility"]
        self.resources = found["resources"]
        self.spots = pl.read_parquet(data / "datasets" / "policy_v2" / "metal_spots.parquet")
        policy = data / "datasets" / context_army.POLICY_TABLE
        vocabulary = (
            pl.read_parquet(policy / "unit_types.parquet").sort("type")["unit_def"].to_list()
        )
        extractors = (
            pl.read_parquet(policy / "unit_types.parquet").filter("extractor")["unit_def"].to_list()
        )
        unit_class = {
            row["unit_def"]: (row["class"], row["metal"] or 0.0, row["moves"], row["extractor"])
            for row in pl.read_parquet(army / "unit_classes.parquet").iter_rows(named=True)
        }
        class_of = {name: kind for name, (kind, *_) in unit_class.items()}
        ally = {int(row["team"]): int(row["ally_team"]) for row in teams}
        map_spots = self.spots.filter(pl.col("map") == map_name).select("spot", "x", "z", "metal")
        analysed = analysis.Game(
            self.timelines, ally, unit_class, vocabulary, extractors, map_spots
        )
        hurt = analysis.hurt_events(
            analysed, found["hits"], found["events"], found["damage"], self.span
        )
        threat_events = analysis.threat_events(
            analysed,
            hurt,
            found["visibility"],
            sorted(ally),
            self.span,
            sighted_senses=context_army.SIGHTED_SENSES,
        )
        threats = context_army.threat_rows(analysed, threat_events, class_of)
        self.threats = threats.select(
            pl.lit(MATCH, pl.Int64).alias("match_id"),
            pl.col("team").cast(pl.Int16).alias("player_slot"),
            "frame",
            "kind",
            "x",
            "z",
            "enemy_metal",
        )
        self.hurt = hurt.with_columns(pl.lit(MATCH, pl.Int64).alias("match_id"))

    def run(
        self,
        temporary: Path,
        decisions: Mapping[int, Sequence[Event]],
        pings: list[dict],
        unclamped: set[int],
    ) -> dict[str, Any]:
        """The queries' moments (``queried``) and the inputs at
        the library's moments (``inputs``, by team and frame of ``frames``)."""
        files = {
            **{
                f"{name}_file": self.timelines[name]
                for name in (
                    "units",
                    "positions",
                    "sight",
                    "places",
                    "coverage",
                    "features",
                    "reclaim",
                )
            },
            "teams_file": self.teams,
            "threats_file": self.threats,
            "hurt_file": self.hurt,
        }
        variables = {}
        for name, frame in files.items():
            path = temporary / f"{name}.parquet"
            frame.write_parquet(path)
            variables[name] = str(path)
        columns = int(self.teams["map_x"][0]) // training.CELL
        rows = int(self.teams["map_z"][0]) // training.CELL
        variables |= {
            **live_settings(self.span),
            **training.KNOWLEDGE_SETTINGS,
            "game": MATCH,
            "game_end_frame": self.span,
            "horizons": list(training.HORIZONS),
            "army_classes": [name for name in ARMY if name != SCOUT] + [training.FIGHTER],
            "moment_kinds": list(training.MOMENT_KINDS),
            "columns": columns,
            "rows": rows,
            "structure_point_offset": STRUCTURE_POINT_OFFSET,
            "mobile_point_offset": MOBILE_POINT_OFFSET,
        }
        live = pl.DataFrame(
            [
                {
                    "team": team,
                    "frame": int(event.moment),
                    "tick": bool(event.tick),
                }
                for team, found in decisions.items()
                for event in found
            ],
            schema={
                "team": pl.Int32,
                "frame": pl.Int32,
                "tick": pl.Boolean,
            },
        ).unique(["team", "frame"], keep="first", maintain_order=True)
        with views_sql.temporary_database(threads=4, memory_limit="6GB") as connection:
            vocabulary = self.kinds["unit_def"].to_list()
            # the views number fighters as the aircraft they are, as the training does
            type_class = [
                CLASS_INDEX.get("air" if name == training.FIGHTER else name, CLASS_INDEX["other"])
                for name in self.kinds["class"]
            ]
            set_numbering(connection, vocabulary, type_class)
            views_sql.table_of(connection, "kinds", self.kinds)
            views_sql.table_of(connection, "pings", pings_frame(pings))
            views_sql.table_of(connection, "live_moments", live)
            for name, value in variables.items():
                connection.execute(f"set variable {name} = ?", [value])
            training.load_sight_entries(connection, self.visibility)
            for index, file in enumerate(training.FILES):
                if index == MOMENT_FILES:
                    queried = read(
                        connection,
                        "select moment.team, moment.frame, moment.tick, moment.kinds "
                        "from candidate_moments as moment semi join moment_army "
                        "using (team, frame) order by team, frame",
                    )
                    training.run_files(connection, [LIVE_MOMENTS])
                training.run_files(connection, [file])
            training.load_knowledge(
                connection,
                variables,
                MATCH,
                self.span,
                army_queues=self.army_queues,
                resources=self.resources,
            )
            training.run_files(connection, training.KNOWLEDGE_FILES)
            training.run_files(connection, [POSITION_POINTS])
            near_edges = read(
                connection,
                "select team, frame, cx, cz, other_cx, other_cz from position_points order by all",
            )
            moments = read(
                connection,
                "select moment.team, moment.frame, moment.tick, moment.kinds, army.metal, "
                "army.units from candidate_moments as moment "
                "join moment_army as army using (team, frame) order by team, frame",
            )
            if moments.is_empty():
                return {
                    "queried": queried,
                    "inputs": np.empty((0, len(general.CHANNELS) * general.CELLS), np.float32),
                    "frames": moments.select("team", "frame"),
                    "edges": {},
                }
            directory = temporary / "game"
            directory.mkdir()
            moments.with_columns(
                pl.lit(MATCH, pl.Int64).alias("match_id"),
                pl.lit(self.map_name).alias("map"),
                pl.lit(columns, pl.Int16).alias("columns"),
                pl.lit(rows, pl.Int16).alias("rows"),
            ).write_parquet(directory / "moments.parquet")
            for name, query in (
                ("cells", "select * from moment_cells order by team, frame"),
                ("targets", "select * from moment_targets order by team, frame, horizon"),
                ("starts", "select * from starts order by team"),
                ("knowledge", "select * from knowledge_cells order by team, frame"),
                ("globals", "select * from knowledge_globals order by team, frame"),
            ):
                read(connection, query).write_parquet(directory / f"{name}.parquet")
        packed = general.pack(temporary, ["game"], self.spots)
        clamp_times(packed, unclamped)
        on_cpu = general.OnDevice(packed, torch.device("cpu"))
        inputs = on_cpu.inputs(torch.arange(on_cpu.size)).reshape(on_cpu.size, -1).numpy()
        frames = packed.moments.select("team", "frame")
        edges = edges_in_grid(near_edges, packed.moments, columns, rows)
        return {"queried": queried, "inputs": inputs, "frames": frames, "edges": edges}


def edges_in_grid(
    near_edges: pl.DataFrame, moments: pl.DataFrame, columns: int, rows: int
) -> dict[tuple[int, int], frozenset[tuple[int, int]]]:
    """The pairs of cells of `position_points`, by team and frame, as cells of the
    packed grid, flipped as `reason8.army.general.pack` flips each team's."""
    flips = dict(moments.select("team", "flips").unique().iter_rows())
    found: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for team, frame, cx, cz, other_cx, other_cz in near_edges.iter_rows():
        flip = flips.get(team)
        if flip is None:
            continue
        pair = sorted(
            (
                grid_cell(cx, cz, flip, columns, rows),
                grid_cell(other_cx, other_cz, flip, columns, rows),
            )
        )
        found.setdefault((int(team), int(frame)), set()).add((pair[0], pair[1]))
    return {key: frozenset(pairs) for key, pairs in found.items()}


def grid_cell(column: int, row: int, flips: int, columns: int, rows: int) -> int:
    """The packed grid's cell of a map's column and row, `flips` as the packed moments
    have it: 1 across the columns, 2 across the rows."""
    column = columns - 1 - column if flips & 1 else column
    row = rows - 1 - row if flips & 2 else row
    return row * general.SIDE + column


def pings_frame(pings: list[dict]) -> pl.DataFrame:
    schema = {
        "team": pl.Int32,
        "frame": pl.Int32,
        "x": pl.Float32,
        "z": pl.Float32,
        "help": pl.Boolean,
    }
    return pl.DataFrame(pings, schema=schema)


def compare_moments(decisions: Sequence[Event], queried: pl.DataFrame, team: int) -> dict:
    """The library's moments against the queries': ticks by frame, the moments of events
    by the stretch of `training.SETTINGS` ``debounce_frames`` they fall in, with whether
    their frames and kinds agree. Only the queries' moments up to the library's last are
    counted, as the game ends there."""
    debounce = training.SETTINGS["debounce_frames"]
    last = max((int(event.moment) for event in decisions), default=-1)
    mine = queried.filter(pl.col("team") == team, pl.col("frame") <= last)
    sql_ticks = set(mine.filter("tick")["frame"].to_list())
    sql_events = {
        frame // debounce: (frame, sorted(kinds))
        for frame, kinds in mine.filter(~pl.col("tick")).select("frame", "kinds").iter_rows()
    }
    live_ticks = {int(event.moment) for event in decisions if event.tick}
    live_events = {
        int(event.moment) // debounce: (int(event.moment), sorted(event.kinds or []))
        for event in decisions
        if not event.tick
    }
    both = set(sql_events) & set(live_events)
    missed = sorted(set(sql_events) - set(live_events))
    extra = sorted(set(live_events) - set(sql_events))
    return {
        "ticks": {
            "library": len(live_ticks),
            "queries": len(sql_ticks),
            "both": len(live_ticks & sql_ticks),
        },
        "events": {
            "library": len(live_events),
            "queries": len(sql_events),
            "same_stretch": len(both),
            "same_frame": sum(live_events[key][0] == sql_events[key][0] for key in both),
            "same_kinds": sum(live_events[key][1] == sql_events[key][1] for key in both),
            "first_missed": [sql_events[key] for key in missed[:3]],
            "first_extra": [live_events[key] for key in extra[:3]],
        },
    }


def compare_inputs(
    logged: Sequence[Event],
    inputs: np.ndarray,
    frames: pl.DataFrame,
    team: int,
    *,
    channels: Sequence[str] = general.CHANNELS,
    edges: Edges | None = None,
) -> dict:
    """Per channel of `channels`, the moments where a cell of the library's grid differs
    from the queries' and by how much: the largest difference, and the differences summed
    over all moments and cells, in metal or counts, as a share of the queries' values
    summed (``difference_share``, None where the queries' are all zero), with the first
    such moment's cells. A channel whose differences at a moment all moved across `edges`
    of that moment (module docs) counts in ``position_points`` instead."""
    index = {
        (int(row_team), int(frame)): row for row, (row_team, frame) in enumerate(frames.iter_rows())
    }
    names = general.CHANNELS
    differ = dict.fromkeys(names, 0)
    largest = dict.fromkeys(names, 0.0)
    gaps = np.zeros(len(names))
    totals = np.zeros(len(names))
    first: dict[str, dict] = {}
    non_finite: dict[str, int] = {}
    position_points = dict.fromkeys(names, 0)
    compared = 0
    for event in logged:
        row = index.get((team, int(event.moment)))
        if row is None:
            continue
        compared += 1
        mine = decode(event.grid).reshape(len(names), general.CELLS)
        theirs = inputs[row].reshape(len(names), general.CELLS)
        valid = np.isfinite(mine) & np.isfinite(theirs)
        if not valid.all():
            for channel in np.flatnonzero(~valid.all(axis=1)):
                if names[channel] in channels:
                    non_finite.setdefault(names[channel], int(event.moment))
            mine = np.where(valid, mine, 0)
            theirs = np.where(valid, theirs, 0)
        gap = np.abs(mine - theirs)
        wrong = gap > ABSOLUTE_TOLERANCE + TOLERANCE * np.abs(theirs)
        # judged in metal and counts, not in the logarithms the network reads, which
        # would make twice the metal look like a small difference
        mine_units, theirs_units = in_units(mine), in_units(theirs)
        near = (edges or {}).get((team, int(event.moment)), frozenset())
        for channel, name in enumerate(names):
            if name not in channels or not wrong[channel].any() or not near:
                continue
            if moved_across_edges(mine_units[channel], theirs_units[channel], wrong[channel], near):
                position_points[name] += 1
                wrong[channel] = False
        gaps += np.where(wrong, np.abs(mine_units - theirs_units), 0).sum(axis=1)
        totals += np.abs(theirs_units).sum(axis=1)
        for channel, name in enumerate(names):
            if name not in channels or not wrong[channel].any():
                continue
            differ[name] += 1
            largest[name] = max(largest[name], float(gap[channel].max()))
            if name not in first:
                cells = np.nonzero(wrong[channel])[0][:4]
                first[name] = {
                    "moment": int(event.moment),
                    "cells": [
                        [int(cell), float(mine[channel, cell]), float(theirs[channel, cell])]
                        for cell in cells
                    ],
                }
    channels_differ = {
        name: {
            "moments": count,
            "largest": round(largest[name], 4),
            "difference_share": round(float(gaps[channel] / totals[channel]), 4)
            if totals[channel]
            else None,
            "first": first[name],
        }
        for channel, (name, count) in enumerate(differ.items())
        if count
    }
    return {
        "logged": len(logged),
        "compared": compared,
        "non_finite": non_finite,
        "position_points": {name: count for name, count in position_points.items() if count},
        "channels_differ": channels_differ,
        "beyond_tolerance": beyond_tolerance(channels_differ, compared),
    }


def moved_across_edges(
    mine: np.ndarray, theirs: np.ndarray, wrong: np.ndarray, near: frozenset[tuple[int, int]]
) -> bool:
    """Whether every cell of a channel that differs, in metal or counts, pairs with the
    cell across one of the `near` edges so that what one has too much the other lacks."""
    change = mine - theirs
    size = np.abs(mine) + np.abs(theirs)
    left = set(np.flatnonzero(wrong).tolist())
    for cell, other in sorted(near):
        if cell not in left or other not in left:
            continue
        if abs(change[cell] + change[other]) <= ABSOLUTE_TOLERANCE + TOLERANCE * (
            size[cell] + size[other]
        ):
            left -= {cell, other}
    return not left


def comparison_errors(team: int, inputs: dict) -> list[str]:
    if inputs["logged"] and not inputs["compared"]:
        return [f"team {team} has no matching general inputs ({inputs['logged']} logged)"]
    errors = [
        f"team {team} non-finite general input {name} at moment {moment}"
        for name, moment in inputs["non_finite"].items()
    ]
    if failed := inputs["beyond_tolerance"]:
        errors.append(f"team {team} general inputs differ beyond tolerance: {', '.join(failed)}")
    return errors


def beyond_tolerance(channels_differ: Mapping[str, dict], compared: int) -> list[str]:
    """The channels of `compare_inputs` that differ beyond their group's limit, in the
    order of `channels_differ`."""
    failed = []
    for name, found in channels_differ.items():
        moments = found["moments"] / compared
        if found["difference_share"] is None:
            failed.append(name)
            continue
        if name in FLAGS:
            if moments > FLAGS_LIMIT:
                failed.append(name)
            continue
        limit = SAMPLED_LIMIT if name in SAMPLED else EXACT_LIMIT
        if moments > MOMENTS_LIMIT and found["difference_share"] > limit:
            failed.append(name)
    return failed


def in_units(grid: np.ndarray) -> np.ndarray:
    """A grid of channels by cells as `reason8.army.general.pack` writes it, in metal and
    counts: the logarithms of metal and of counts undone."""
    values = grid.astype(np.float64, copy=True)
    values[LOG_CHANNELS] = np.expm1(values[LOG_CHANNELS]) * SCALES
    values[ARMY_UNITS] = np.expm1(values[ARMY_UNITS] * 5)
    return values


def decode(grid: str) -> np.ndarray:
    """A logged grid: half-precision numbers, little-endian, in base64."""
    return np.frombuffer(base64.b64decode(grid), "<f2").astype(np.float32)


def read(connection: duckdb.DuckDBPyConnection, query: str) -> pl.DataFrame:
    return pl.from_arrow(connection.sql(query).to_arrow_table())
