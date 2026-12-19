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

The inputs lines also list the enemies of the general's view with their ids. `compare_units`
joins them with the queries' enemies at the same moments (``enemy_placed`` and
``view_remembered``) and counts how each side holds a unit: in sight, on radar,
remembered or not at all. A remembered unit last seen on radar only also stands where
each side's radar error puts it, so it can fall in another cell without either side
being wrong.

The library also logs each threat of the team's news it reads (``general_threat``): the
size it measured then and the enemy units that made it, the threat's size when it opens
and a later look when its first event moved earlier. `threat_openings` gives
them as a table, to set the library's size of a threat against the table's
(`reason8.context.army.threat_size`) unit by unit.
"""

from __future__ import annotations

import base64
import functools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from reason8.game import maps, terrain
from reason8.headless import tables
from reason8.paths import data_dir

#: Each enemy as either side holds it at a moment, for `compare_units`.
UNIT_SCHEMA = {
    "frame": pl.Int32,
    "unit_id": pl.Int32,
    "state": pl.String,
    "cx": pl.Int32,
    "cz": pl.Int32,
    "age": pl.Int32,
    "moves": pl.Boolean,
    "army": pl.Boolean,
    # whether the side knows the unit's type: in sight always, on radar alone never;
    # null for a remembered unit of an older log, which said nothing of it
    "typed": pl.Boolean,
}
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
        "enemy_local_tower_reach",
        "enemy_map_weapon_reach",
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
#: The friendly units at the library's moments near a cell edge, with what each adds to
#: the cells (`explained_by_middles`).
FRIENDLY_PARTS = Path(__file__).parent / "sql" / "general_friendly_parts.sql"
#: How far each unit type's middle lies from its base, in map units along x or z, as one
#: game measured it. The library reads a unit's middle (the engine's interface for AIs
#: gives no other point), the state export its base.
UNIT_MIDDLES = Path(__file__).parent / "unit_middles.json"
#: The choices of units to move `explained_by_middles` tries in full before it gives up:
#: every unit that can take part is moved across one of its edges or kept, so the choices
#: grow as two to four to the power of those units.
CROSSING_SEARCH = 20_000
#: The most units near an edge `explained_by_middles` searches over at a moment; with
#: more it explains nothing.
CROSSING_UNITS = 64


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
    cells = (
        int(game.teams["map_x"][0]) // training.CELL,
        int(game.teams["map_z"][0]) // training.CELL,
    )
    return {
        team: {
            "moments": compare_moments(decisions[team], built["queried"], team),
            "inputs": compare_inputs(
                logged[team],
                built["inputs"],
                built["frames"],
                team,
                channels=read,
                middles=Middles(
                    near_edges=built["units"]["friendly"].filter(pl.col("team") == team),
                    totals=built["units"]["friendly_totals"].filter(pl.col("team") == team),
                    gaps=unit_middles(),
                    flips=built["flips"].get(team, (False, False)),
                    grid=cells,
                ),
            ),
            "units": compare_units(logged[team], built["units"], built["frames"], team, cells),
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
                "map_weapon": kind.get("map_weapon", False),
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
            "map_weapon": pl.Boolean,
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
        self.start_spots = training.start_spots(
            map_name, self.teams, MATCH, map_list=maps.map_list_path(data / maps.DIRECTORY)
        )
        self.submerged = training.submerged_structures(
            self.timelines["units"],
            training.structure_shapes(data / "bar", [str(rows["game"][0])], self.kinds["unit_def"]),
            terrain.map_heights(map_name, data / "bar" / "maps"),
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
            "start_spots_file": self.start_spots,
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
                submerged=self.submerged,
            )
            training.run_files(connection, training.KNOWLEDGE_FILES)
            connection.execute("set variable edge_reach = ?", [max(unit_middles().values()) + 1])
            training.run_files(connection, [FRIENDLY_PARTS])
            unmatched = read(
                connection, "select * from friendly_parts_unmatched order by all limit 3"
            )
            if not unmatched.is_empty():
                raise ValueError(
                    f"{FRIENDLY_PARTS.name}: the units do not add up to the training's cells, "
                    f"first {unmatched.to_dicts()}"
                )
            units = {
                "friendly": read(
                    connection,
                    "select team, frame, unit_id, unit_def, x, z, cx, cz, name, value "
                    "from friendly_near_edges order by team, frame, name, unit_id",
                ),
                "friendly_totals": read(
                    connection,
                    "select team, frame, cx, cz, name, value "
                    "from friendly_edge_totals order by team, frame, name, cx, cz",
                ),
                "enemies": read(
                    connection,
                    "select team, frame, unit_id, in_sight, mobile_army, cell.cx as cx, "
                    "cell.cz as cz from enemy_placed",
                ),
                "remembered": read(
                    connection,
                    "select remembered.team, remembered.frame, remembered.unit_id, remembered.x, "
                    "remembered.z, remembered.age, remembered.moves, "
                    "remembered.class >= 0 as typed, "
                    "coalesce(remembered.class >= 0 and kind.mobile_army, false) as mobile_army "
                    "from view_remembered as remembered "
                    "left join type_kinds as kind on kind.type = remembered.type",
                ),
            }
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
                    "units": units,
                    "flips": {},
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
                ("enemy_starts", "select * from enemy_starts order by ally_team, spot"),
                ("knowledge", "select * from knowledge_cells order by team, frame"),
                ("globals", "select * from knowledge_globals order by team, frame"),
            ):
                read(connection, query).write_parquet(directory / f"{name}.parquet")
        packed = general.pack(temporary, ["game"], self.spots)
        clamp_times(packed, unclamped)
        on_cpu = general.OnDevice(packed, torch.device("cpu"))
        inputs = on_cpu.inputs(torch.arange(on_cpu.size)).reshape(on_cpu.size, -1).numpy()
        frames = packed.moments.select("team", "frame")
        flips = {
            int(team): (bool(flip & 1), bool(flip & 2))
            for team, flip in packed.moments.select("team", "flips").unique().iter_rows()
        }
        return {
            "queried": queried,
            "inputs": inputs,
            "frames": frames,
            "units": units,
            "flips": flips,
        }


def pings_frame(pings: list[dict]) -> pl.DataFrame:
    schema = {
        "team": pl.Int32,
        "frame": pl.Int32,
        "x": pl.Float32,
        "z": pl.Float32,
        "help": pl.Boolean,
    }
    return pl.DataFrame(pings, schema=schema)


def threat_openings(lines_by_team: Mapping[int, Sequence[Event]]) -> pl.DataFrame:
    """Every threat news the generals read, one row each, an opening or a first event
    that moved earlier: the team that read it, the frame it did (`frame`) and its state
    frame (`moment`), the threat's first event (`threat_frame`), whether it was the team's
    own, its place as the size was measured from it, the metal of the enemy army in sight
    within reach (`metal`) and those units' ids (`enemies`)."""
    rows = [
        {
            "team": team,
            "frame": event.frame,
            "moment": event.moment,
            "threat_frame": event.threat_frame,
            "own": bool(event.own),
            "x": float(event.x),
            "z": float(event.z),
            "metal": float(event.metal),
            "enemies": list(event.enemies),
        }
        for team, lines in lines_by_team.items()
        for event in lines
        if event.kind == "general_threat"
    ]
    schema = {
        "team": pl.Int64,
        "frame": pl.Int64,
        "moment": pl.Int64,
        "threat_frame": pl.Int64,
        "own": pl.Boolean,
        "x": pl.Float64,
        "z": pl.Float64,
        "metal": pl.Float64,
        "enemies": pl.List(pl.Int64),
    }
    return pl.DataFrame(rows, schema=schema)


def structure_forgets(lines_by_team: Mapping[int, Sequence[Event]]) -> pl.DataFrame:
    """Every structure the army's memory forgot as gone, one row each: the team, the
    coverage sample (`moment`), the unit and its type, the place the team knew, the frame
    it left sight and radar (`until`), the half side of the ground looked at (`half`),
    whether the team saw it under water, the ground's height there, whether sonar covered
    that ground, and the sight map's cell size and the cells read (`cells`: first column,
    first row, last column, last row)."""
    rows = [
        {
            "team": team,
            "moment": event.moment,
            "unit": event.unit,
            "unit_def": event.unit_def,
            "x": float(event.x),
            "z": float(event.z),
            "until": event.until,
            "half": float(event.half),
            "under_water": bool(event.under_water),
            "ground": float(event.ground),
            "sonar": bool(event.sonar),
            "cell": float(event.cell),
            "cells": list(event.cells),
        }
        for team, lines in lines_by_team.items()
        for event in lines
        if event.kind == "structure_forgotten"
    ]
    schema = {
        "team": pl.Int64,
        "moment": pl.Int64,
        "unit": pl.Int64,
        "unit_def": pl.String,
        "x": pl.Float64,
        "z": pl.Float64,
        "until": pl.Int64,
        "half": pl.Float64,
        "under_water": pl.Boolean,
        "ground": pl.Float64,
        "sonar": pl.Boolean,
        "cell": pl.Float64,
        "cells": pl.List(pl.Int64),
    }
    return pl.DataFrame(rows, schema=schema)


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


def compare_units(
    logged: Sequence[Event],
    units: Mapping[str, pl.DataFrame],
    frames: pl.DataFrame,
    team: int,
    cells: tuple[int, int],
) -> dict | None:
    """The library's enemies against the queries', unit by unit, at the moments both
    have: how each side holds each unit (in sight, on radar, remembered or not at all),
    over all units and over those either side remembers as structures, whether the two
    place a unit both see or both remember in the same cell, and by how many frames the
    remembered ages differ (the library's less the queries'). A unit either side lists
    twice at a moment is counted under ``duplicates``, by side and as the distinct keys
    left out (``excluded``), and left out of both sides, so
    that it pairs with nothing and counts as held by neither; units both hold but class
    differently, as a structure, by whether they know its type or, where both know it,
    as army, are counted under ``classes``.
    ``moments`` counts the moments compared and those only one side has. These are
    diagnostics: the check's verdict comes from the grids (`comparison_errors`). None
    for a game whose inputs lines list no enemies."""
    listed = [event for event in logged if event.enemies is not None]
    if not listed:
        return None
    queried = set(frames.filter(pl.col("team") == team)["frame"].to_list())
    logged_frames = {int(event.moment) for event in listed}
    moments = logged_frames & queried
    mine = _library_units(listed, moments, cells)
    theirs = _queries_units(units, team, moments, cells)
    keys = ["frame", "unit_id"]
    repeated = pl.concat([_repeated(mine), _repeated(theirs)]).unique()
    # `excluded` counts each key once, also one both sides list twice
    duplicates = {
        "library": _duplicates(mine),
        "queries": _duplicates(theirs),
        "excluded": repeated.height,
    }
    both = mine.join(repeated, on=keys, how="anti").join(
        theirs.join(repeated, on=keys, how="anti"),
        on=keys,
        how="full",
        coalesce=True,
        suffix="_queries",
    )
    held = both.with_columns(
        pl.col("state").fill_null("not held"),
        pl.col("state_queries").fill_null("not held"),
        # a structure for either side; an enemy in sight or on radar logs no mobility
        (pl.col("moves").not_() | pl.col("moves_queries").not_())
        .fill_null(False)
        .alias("structure"),
    )
    same = held.filter(pl.col("state") == pl.col("state_queries"))
    gaps = same.filter(pl.col("state") == "remembered").select(
        (pl.col("age") - pl.col("age_queries")).alias("gap")
    )["gap"]
    matched = held.filter(pl.col("state") != "not held", pl.col("state_queries") != "not held")
    # older logs say nothing of the library's knowledge of a remembered unit's type
    known = matched.filter(pl.col("typed").is_not_null(), pl.col("typed_queries").is_not_null())
    # army where both know the type; a remembered unit of an older log counts as known
    typed = matched.filter(pl.col("typed").fill_null(True), pl.col("typed_queries"))
    return {
        "moments": {
            "compared": len(moments),
            "library_only": len(logged_frames - queried),
            "queries_only": len(queried - logged_frames),
        },
        "states": _states(held),
        "states_structures": _states(held.filter("structure")),
        "places": {
            state: {
                "units": group.height,
                "same_cell": group.filter(
                    (pl.col("cx") == pl.col("cx_queries")) & (pl.col("cz") == pl.col("cz_queries"))
                ).height,
            }
            for state in ("in sight", "remembered")
            for group in [same.filter(pl.col("state") == state)]
        },
        "age_gap": {
            "units": len(gaps),
            "equal": int((gaps == 0).sum()),
            "median": float(gaps.median()) if len(gaps) else None,
            "quantiles": [float(gaps.quantile(q)) for q in (0.1, 0.9)] if len(gaps) else None,
        },
        "duplicates": duplicates,
        "classes": {
            "moves_differ": matched.filter(pl.col("moves") != pl.col("moves_queries")).height,
            "typed_differ": known.filter(pl.col("typed") != pl.col("typed_queries")).height,
            "army_differ": typed.filter(pl.col("army") != pl.col("army_queries")).height,
        },
    }


def _library_units(
    listed: Sequence[Event], moments: set[int], cells: tuple[int, int]
) -> pl.DataFrame:
    columns, rows = cells
    seen = [
        {
            "frame": int(event.moment),
            "unit_id": unit,
            "state": "in sight" if in_sight else "on radar",
            "cx": cell_index(x, columns),
            "cz": cell_index(z, rows),
            "age": None,
            "moves": None,
            "army": bool(army),
            "typed": bool(in_sight),
        }
        for event in listed
        if int(event.moment) in moments
        for unit, x, z, in_sight, army in event.enemies
    ]
    remembered = [
        {
            "frame": int(event.moment),
            "unit_id": unit,
            "state": "remembered",
            "cx": cell_index(x, columns),
            "cz": cell_index(z, rows),
            "age": age,
            "moves": bool(moves),
            "army": bool(army),
            "typed": bool(typed[0]) if typed else None,
        }
        for event in listed
        if int(event.moment) in moments
        for unit, x, z, age, moves, army, *typed in event.remembered or []
    ]
    return pl.DataFrame(seen + remembered, schema=UNIT_SCHEMA)


def _queries_units(
    units: Mapping[str, pl.DataFrame], team: int, moments: set[int], cells: tuple[int, int]
) -> pl.DataFrame:
    columns, rows = cells
    at_moments = [pl.col("team") == team, pl.col("frame").is_in(moments)]
    enemies = (
        units["enemies"]
        .filter(*at_moments)
        .select(
            "frame",
            "unit_id",
            pl.when("in_sight")
            .then(pl.lit("in sight"))
            .otherwise(pl.lit("on radar"))
            .alias("state"),
            "cx",
            "cz",
            pl.lit(None, pl.Int32).alias("age"),
            pl.lit(None, pl.Boolean).alias("moves"),
            pl.col("mobile_army").alias("army"),
            pl.col("in_sight").alias("typed"),
        )
    )
    remembered = (
        units["remembered"]
        .filter(*at_moments)
        .select(
            "frame",
            "unit_id",
            pl.lit("remembered").alias("state"),
            (pl.col("x") // training.CELL).clip(0, columns - 1).alias("cx"),
            (pl.col("z") // training.CELL).clip(0, rows - 1).alias("cz"),
            "age",
            "moves",
            pl.col("mobile_army").alias("army"),
            "typed",
        )
    )
    return pl.concat([part.cast(UNIT_SCHEMA) for part in (enemies, remembered)])


def _duplicates(units: pl.DataFrame) -> dict[str, int]:
    """The units listed more than once at a moment, by the states they are listed in."""
    repeated = units.filter(pl.len().over("frame", "unit_id") > 1)
    return {
        " and ".join(states): count
        for states, count in repeated.group_by("frame", "unit_id")
        .agg(pl.col("state").sort())
        .group_by("state")
        .len()
        .sort("state")
        .iter_rows()
    }


def _repeated(units: pl.DataFrame) -> pl.DataFrame:
    return units.filter(pl.len().over("frame", "unit_id") > 1).select("frame", "unit_id")


def _states(held: pl.DataFrame) -> dict[str, int]:
    return {
        f"queries {theirs_state}, library {mine_state}": count
        for mine_state, theirs_state, count in held.group_by("state", "state_queries")
        .len()
        .sort("state_queries", "state")
        .iter_rows()
    }


def cell_index(coordinate: float, cells: int) -> int:
    """The cell of a map coordinate, clamped to the map as `cell_of` clamps it."""
    return min(max(int(coordinate // training.CELL), 0), cells - 1)


def compare_inputs(
    logged: Sequence[Event],
    inputs: np.ndarray,
    frames: pl.DataFrame,
    team: int,
    *,
    channels: Sequence[str] = general.CHANNELS,
    middles: Middles | None = None,
) -> dict:
    """Per channel of `channels`, the moments where a cell of the library's grid differs
    from the queries' and by how much: the largest difference, and the differences summed
    over all moments and cells, in metal or counts, as a share of the queries' values
    summed (``difference_share``, None where the queries' are all zero), with the first
    such moment's cells. With `middles`, a moment whose differences units standing across
    a cell's edge by their middles explain (`explained_by_middles`) is counted under
    ``accepted`` instead, with the units moved, and the types of units near the edges of
    a differing moment's cells that have no measured middle under ``unmeasured``."""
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
    accepted: dict[str, dict[str, int]] = {}
    unmeasured: dict[str, set[str]] = {}
    near_edges = middles.by_moment() if middles is not None else {}
    cell_totals = middles.totals_by_moment() if middles is not None else {}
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
        parts = [part for part in near_edges.get(int(event.moment), []) if part["name"] in channels]
        judged = sorted({part["name"] for part in parts})
        rows = [names.index(name) for name in judged]
        differing = [name for name, row in zip(judged, rows, strict=True) if wrong[row].any()]
        # a value the library or the queries could not give, or one past what a float
        # holds in metal, is never explained
        readable = (
            valid[rows].all()
            and np.isfinite(mine_units[rows]).all()
            and np.isfinite(theirs_units[rows]).all()
        )
        if differing and readable:
            explanation = explained_by_middles(
                {name: mine[row] for name, row in zip(judged, rows, strict=True)},
                {
                    name: cell_totals.get(int(event.moment), {}).get(name, np.zeros(general.CELLS))
                    for name in judged
                },
                {name: wrong[row] for name, row in zip(judged, rows, strict=True)},
                parts,
                middles,
            )
            for name in differing:
                if name not in explanation.moved:
                    continue
                found = accepted.setdefault(name, {"moments": 0, "units": 0})
                found["moments"] += 1
                found["units"] += explanation.moved[name]
                wrong[names.index(name)] = False
            for name, types in explanation.unmeasured.items():
                unmeasured.setdefault(name, set()).update(types)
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
        "channels_differ": channels_differ,
        "beyond_tolerance": beyond_tolerance(channels_differ, compared),
        "accepted": accepted,
        "unmeasured": {name: sorted(types) for name, types in unmeasured.items() if types},
    }


@dataclass(frozen=True, kw_only=True)
class Middles:
    """What `compare_inputs` needs to tell a unit the library counts one cell over by its
    middle: the team's friendly units near a cell's edge (``friendly_near_edges`` of
    `FRIENDLY_PARTS`, map cells ``cx`` and ``cz``), the training's cells of the channels
    and moments they count in before they are logged (``friendly_edge_totals``), the
    measured gaps by unit type, the team's flips of the grid (x, z) and the map's columns
    and rows."""

    near_edges: pl.DataFrame
    totals: pl.DataFrame
    gaps: Mapping[str, float]
    flips: tuple[bool, bool]
    grid: tuple[int, int]

    def by_moment(self) -> dict[int, list[dict]]:
        found: dict[int, list[dict]] = {}
        for part in self.near_edges.iter_rows(named=True):
            found.setdefault(int(part["frame"]), []).append(part)
        return found

    def totals_by_moment(self) -> dict[int, dict[str, np.ndarray]]:
        """Per moment and channel, the training's grid in metal or counts."""
        found: dict[int, dict[str, np.ndarray]] = {}
        for row in self.totals.iter_rows(named=True):
            grids = found.setdefault(int(row["frame"]), {})
            grid = grids.setdefault(row["name"], np.zeros(general.CELLS))
            grid[self.cell(row["cx"], row["cz"])] += row["value"]
        return found

    def cell(self, column: int, row: int) -> int:
        """The grid's cell of a map cell, flipped as `reason8.army.general.pack` flips it."""
        columns, rows = self.grid
        flip_x, flip_z = self.flips
        x = columns - 1 - column if flip_x else column
        z = rows - 1 - row if flip_z else row
        return z * general.SIDE + x


@dataclass(frozen=True)
class Explanation:
    """The channels whose differences `explained_by_middles` explains, each with the units
    moved across an edge that count in it (empty when none is explained), and per channel
    left unexplained the unit types it could not judge, having no measured middle."""

    moved: Mapping[str, int]
    unmeasured: Mapping[str, frozenset[str]]


@dataclass(frozen=True)
class _Crossing:
    """A unit near an edge: its value per channel, the grid cell it stands in by its base
    and the cells across the edges its middle can lie beyond."""

    values: Mapping[str, float]
    source: int
    targets: tuple[int, ...]


def explained_by_middles(
    logged: Mapping[str, np.ndarray],
    queried: Mapping[str, np.ndarray],
    wrong: Mapping[str, np.ndarray],
    parts: Sequence[dict],
    middles: Middles,
) -> Explanation:
    """Which channels whose cells differ (`wrong`: per channel, the library's grid
    `logged`, in the logarithms it logs, beyond `TOLERANCE` of the queries', whose cells
    are `queried` in metal or counts before they are logged) agree once units of `parts`
    are moved into the next cell across one edge, each standing by its base, as the export
    truncates it, within its type's measured gap of that edge. A unit moves whole and to
    the same cell in every channel of `logged` it counts in, so that one middle gives all
    the grids. The queries' metal with the units moved is logged as the samples log it,
    so that rounding cannot leave metal behind, and compared with the library's as
    before: every cell the moves change has to agree in every channel, and a channel is
    explained when no cell differs any more. `TOLERANCE` can then still hide a small unit
    that vanished beside much metal: 40 metal more on 5,500 passes. The choice of units
    that explains the most channels counts. Only the channels of `friendly_cells` and the
    friendly classes of `class_cells` take part (`FRIENDLY_PARTS`); those made from them,
    such as ``own_share``, and the knowledge channels keep the plain comparison. This finds
    a possible explanation: a library one cell late at such an edge gives the same grids.
    The search gives up, explaining nothing, after `CROSSING_SEARCH` choices or with more
    than `CROSSING_UNITS` units."""
    crossings, unmeasured = _crossings(wrong, parts, middles)
    differing = [name for name in logged if wrong[name].any()]
    moved_in = {name: np.zeros(len(values)) for name, values in queried.items()}
    best: tuple[int, tuple[int | None, ...]] = (0, ())
    choices = 0

    def explained() -> list[str] | None:
        """The differing channels the moves made explain, None when a cell they change
        differs in any channel."""
        found = []
        for name in logged:
            changed = moved_in[name] != 0
            if not changed.any():
                continue
            now = wrong[name].copy()
            now[changed] = _differs(
                logged[name][changed], queried[name][changed] + moved_in[name][changed], name
            )
            if now[changed].any():
                return None
            if name in differing and not now.any():
                found.append(name)
        return found

    def move(crossing: _Crossing, target: int, sign: int) -> None:
        for name, value in crossing.values.items():
            moved_in[name][crossing.source] -= sign * value
            moved_in[name][target] += sign * value

    chosen: list[int | None] = []
    # depth first, without recursion: each level holds the targets of its unit left to
    # try, the unit kept last
    pending: list[list[int | None]] = []
    if crossings and differing and len(crossings) <= CROSSING_UNITS:
        pending.append([*crossings[0].targets, None][::-1])
    while pending:
        level = len(pending) - 1
        if len(chosen) > level:
            undone = chosen.pop()
            if undone is not None:
                move(crossings[level], undone, -1)
        if not pending[-1]:
            pending.pop()
            continue
        target = pending[-1].pop()
        chosen.append(target)
        if target is not None:
            move(crossings[level], target, 1)
        if len(chosen) < len(crossings):
            pending.append([*crossings[len(chosen)].targets, None][::-1])
            continue
        choices += 1
        channels = explained() or []
        if len(channels) > best[0]:
            best = (len(channels), tuple(chosen))
        if len(channels) == len(differing):
            break
        if choices >= CROSSING_SEARCH:
            best = (0, ())
            break
    for name in moved_in:
        moved_in[name][:] = 0
    if not best[0]:
        return Explanation(moved={}, unmeasured=unmeasured)
    for crossing, target in zip(crossings, best[1], strict=True):
        if target is not None:
            move(crossing, target, 1)
    moved = dict.fromkeys(explained() or [], 0)
    for crossing, target in zip(crossings, best[1], strict=True):
        for name in crossing.values:
            if target is not None and name in moved:
                moved[name] += 1
    left_unmeasured = {name: types for name, types in unmeasured.items() if name not in moved}
    return Explanation(moved=moved, unmeasured=left_unmeasured)


def _differs(logged: np.ndarray, queried: np.ndarray, name: str) -> np.ndarray:
    """Whether the library's logged values differ from the queries' metal or counts, logged
    as the samples log them (`reason8.army.general.logged_cells` in single precision, then
    half), as `compare_inputs` judges a cell. Less than nothing, which a unit taken from a
    cell that did not hold it would leave, is logged with its sign and differs."""
    single = queried.astype(np.float32)
    logged_magnitude = np.array(
        [_logged_as_trained(name, value) for value in np.abs(single).tolist()]
    )
    expected = (np.sign(single) * logged_magnitude).astype(np.float16).astype(np.float64)
    return np.abs(logged - expected) > ABSOLUTE_TOLERANCE + TOLERANCE * np.abs(expected)


@functools.cache
def _logged_as_trained(name: str, value: float) -> float:
    """A cell's metal or count of channel `name` as `reason8.army.general.logged_cells`
    logs it in the training, in single precision. The search asks for the same sums
    again and again."""
    # Polars rounds the logarithm of a frame of one row otherwise than of the training's
    # many: a row of padding keeps the cell on the training's path
    rows = pl.DataFrame(
        {"name": [name, name], "value": [value, 0.0]},
        schema={"name": pl.String, "value": pl.Float32},
    )
    return float(rows.select(general.logged_cells()).to_series()[0])


def _crossings(
    wrong: Mapping[str, np.ndarray], parts: Sequence[dict], middles: Middles
) -> tuple[list[_Crossing], dict[str, frozenset[str]]]:
    """The units of `parts` that can take part in explaining a difference, by unit id: those
    with a measured gap that reaches a neighbouring cell, standing in or reaching a differing
    cell of a channel they count in, or a cell such a unit stands in or reaches, so that a
    row of units each crossing into the next one's cell is found. Also the types without a
    measured gap of the units that stand in a differing cell, per channel."""
    by_unit: dict[int, list[dict]] = {}
    for part in parts:
        by_unit.setdefault(int(part["unit_id"]), []).append(part)
    reachable: dict[int, _Crossing] = {}
    unmeasured: dict[str, set[str]] = {}
    for unit_id in sorted(by_unit):
        unit = by_unit[unit_id]
        first = unit[0]
        source = middles.cell(first["cx"], first["cz"])
        gap = middles.gaps.get(first["unit_def"])
        if gap is None:
            for part in unit:
                if wrong[part["name"]][source]:
                    unmeasured.setdefault(part["name"], set()).add(first["unit_def"])
            continue
        if targets := _cells_across_edges(first, gap, middles):
            values = {part["name"]: float(part["value"]) for part in unit}
            reachable[unit_id] = _Crossing(values=values, source=source, targets=tuple(targets))
    cells = {
        (name, cell) for name, differs in wrong.items() for cell in np.flatnonzero(differs).tolist()
    }
    included: set[int] = set()
    while True:
        added = {
            unit_id
            for unit_id, crossing in reachable.items()
            if unit_id not in included
            and any(
                (name, cell) in cells
                for name in crossing.values
                for cell in (crossing.source, *crossing.targets)
            )
        }
        if not added:
            break
        included |= added
        cells |= {
            (name, cell)
            for unit_id in added
            for name in reachable[unit_id].values
            for cell in (reachable[unit_id].source, *reachable[unit_id].targets)
        }
    crossings = [reachable[unit_id] for unit_id in sorted(included)]
    return crossings, {name: frozenset(types) for name, types in unmeasured.items()}


def _cells_across_edges(part: dict, gap: float, middles: Middles) -> list[int]:
    """The grid cells next to a unit's map cell across an edge its middle can lie beyond.
    The export truncates the base: a middle past the cell's upper edge E puts the base
    above E - gap, so the truncated base within gap + 1 below E; past the lower edge E
    puts the base less than gap above E, and so the truncated base."""
    columns, rows = middles.grid
    column, row = part["cx"], part["cz"]
    x, z = part["x"], part["z"]
    lower_x, lower_z = column * training.CELL, row * training.CELL
    across = []
    if column > 0 and x - lower_x < gap:
        across.append(middles.cell(column - 1, row))
    if column < columns - 1 and lower_x + training.CELL - x < gap + 1:
        across.append(middles.cell(column + 1, row))
    if row > 0 and z - lower_z < gap:
        across.append(middles.cell(column, row - 1))
    if row < rows - 1 and lower_z + training.CELL - z < gap + 1:
        across.append(middles.cell(column, row + 1))
    return across


def unit_middles() -> dict[str, float]:
    """`UNIT_MIDDLES`: each measured unit type's gap between middle and base."""
    gaps = json.loads(UNIT_MIDDLES.read_text())["gaps"]
    if not gaps:
        raise ValueError(f"{UNIT_MIDDLES} holds no measured gaps: measure them again")
    return gaps


def comparison_errors(team: int, inputs: dict) -> list[str]:
    if inputs["logged"] and not inputs["compared"]:
        return [f"team {team} has no matching general inputs ({inputs['logged']} logged)"]
    errors = [
        f"team {team} non-finite general input {name} at moment {moment}"
        for name, moment in inputs["non_finite"].items()
    ]
    if failed := inputs["beyond_tolerance"]:
        errors.append(f"team {team} general inputs differ beyond tolerance: {', '.join(failed)}")
        for name in failed:
            if types := inputs["unmeasured"].get(name):
                errors.append(
                    f"team {team} general input {name}: units of {', '.join(types)} stand near "
                    f"the edge of a differing cell, and {UNIT_MIDDLES.name} has no measured "
                    "gap between their middle and base: measure them before looking for a lag"
                )
    return errors


def comparison_notes(team: int, inputs: dict) -> list[str]:
    """The differences `compare_inputs` accepted as units counted across a cell's edge by
    their middle, per channel, so that a count that grows is seen."""
    return [
        f"team {team} general input {name}: accepted moments {found['moments']}, "
        f"units moved in the explanations found {found['units']}"
        for name, found in inputs["accepted"].items()
    ]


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
