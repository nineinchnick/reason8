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
#: The queries that make the moments; those after them read the moments.
MOMENT_FILES = 6
#: The live moments, in place of the queries' own, for the queries after `MOMENT_FILES`.
LIVE_MOMENTS = Path(__file__).parent / "sql" / "general_live_moments.sql"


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
                logged[team], built["inputs"], built["frames"], team, channels=read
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
            moments = read(
                connection,
                "select moment.team, moment.frame, moment.tick, moment.kinds, army.metal, "
                "army.units from candidate_moments as moment "
                "join moment_army as army using (team, frame) order by team, frame",
            )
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
        return {"queried": queried, "inputs": inputs, "frames": frames}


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
) -> dict:
    """Per channel of `channels`, the moments where a cell of the library's grid differs
    from the queries' and by how much: the largest difference, and the differences summed
    over all moments and cells as a share of the queries' values summed
    (``difference_share``), with the first such moment's cells."""
    index = {
        (int(row_team), int(frame)): row for row, (row_team, frame) in enumerate(frames.iter_rows())
    }
    names = general.CHANNELS
    differ = dict.fromkeys(names, 0)
    largest = dict.fromkeys(names, 0.0)
    gaps = np.zeros(len(names))
    totals = np.zeros(len(names))
    first: dict[str, dict] = {}
    compared = 0
    for event in logged:
        row = index.get((team, int(event.moment)))
        if row is None:
            continue
        compared += 1
        mine = decode(event.grid).reshape(len(names), general.CELLS)
        theirs = inputs[row].reshape(len(names), general.CELLS)
        gap = np.abs(mine - theirs)
        wrong = gap > ABSOLUTE_TOLERANCE + TOLERANCE * np.abs(theirs)
        gaps += np.where(wrong, gap, 0).sum(axis=1)
        totals += np.abs(theirs).sum(axis=1)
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
    return {
        "logged": len(logged),
        "compared": compared,
        "channels_differ": {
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
        },
    }


def decode(grid: str) -> np.ndarray:
    """A logged grid: half-precision numbers, little-endian, in base64."""
    return np.frombuffer(base64.b64decode(grid), "<f2").astype(np.float32)


def read(connection: duckdb.DuckDBPyConnection, query: str) -> pl.DataFrame:
    return pl.from_arrow(connection.sql(query).to_arrow_table())
