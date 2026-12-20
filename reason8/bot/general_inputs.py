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
moments of events by the 5 s stretch they fall in. For an orders network that reads
where the army is headed (its manifest's ``headed``), the library logs those shares
(``headed``) and `compare_headed` sets them against the training's, which the answers'
query (``10_answers.sql``) gives at the same steps: the game has no replay, so no
command of one marks a send, which the shares do not need.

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
# a class's share headed elsewhere that the log's half floats cannot explain: each
# share rounds by under 2^-11 of itself, so a class's shares sum to under 1e-3 of error
HEADED_ROUNDING = 1e-2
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
#: The kinds of difference measured to change the general's main target in about 1% of
#: moments or fewer (``docs/reference/in-game.md``), with their channels; the notes count
#: the team-moments in which a channel of a kind differs.
ACCEPTED_KINDS = {
    # the library reads a unit's middle, the export its base: a unit near a cell's edge
    # can count in the next cell
    "unit positions": (
        "own_army",
        "own_scouts",
        "ally_army",
        "own_extractors",
        "ally_extractors",
        "own_builders",
        "own_commander",
        "own_structures",
        "ally_structures",
        *general.OWN_CLASSES,
        *general.ALLY_CLASSES,
    ),
    # a threat one side opens and the other does not, or opens big on the other side of the
    # 2,000 metal line, differs whole for as long as it lasts
    "own threats": ("event_threat", "event_big", "threat", "big"),
    "allies' threats": ("event_ally_threat",),
    "damaged": ("damaged",),
    "remembered enemies": tuple(
        name for name in general.CHANNELS if name.startswith("enemy_remembered_")
    ),
    "radar": ("enemy_radar",),
    "tower reach": tuple(name for name in general.CHANNELS if name.endswith("_reach")),
    "losses and help": ("event_loss", "loss", "event_help", "help"),
}
#: The kinds judged over all the game's team-moments, not per channel and team
#: (`kind_errors`), and the share of them each may differ in. In seven check games the
#: unit positions differed in up to 13.3% (most of it falling aircraft, which the library
#: now counts as the training does), own threats in 14.0% and allies' in 51.2%; a library
#: that dated threats late gave 24.7% and 86.2%, and one a decision late in placing units
#: would differ in their positions in 96% to 100% of the moments.
KIND_LIMITS = {"unit positions": 0.25, "own threats": 0.20, "allies' threats": 0.65}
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
        built = game.run(
            Path(temporary),
            decisions,
            pings,
            unclamped,
            bundle_step_frames(bundle) if bundle else 0,
            placed_classes=bundle_classes(bundle) if bundle else len(general.CLASSES),
        )
    cells = (
        int(game.teams["map_x"][0]) // training.CELL,
        int(game.teams["map_z"][0]) // training.CELL,
    )
    return {
        team: {
            "moments": compare_moments(decisions[team], built["queried"], team),
            "inputs": compare_inputs(
                logged[team], built["inputs"], built["frames"], team, channels=read
            ),
            "units": compare_units(logged[team], built["units"], built["frames"], team, cells),
            **(
                {"headed": compare_headed(logged[team], built["headed"], built["frames"], team)}
                if bundle is not None and bundle_headed(bundle)
                else {}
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


def bundle_classes(bundle: Path) -> int:
    """How many classes the bundle's network places."""
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    return len(manifest["classes"])


def bundle_step_frames(bundle: Path) -> int:
    """The step the bundle's network decides at, in frames: 0 for a network that decides
    at ticks and events."""
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    return int(manifest.get("settings", {}).get("step_frames", 0))


def bundle_headed(bundle: Path) -> bool:
    """Whether the bundle's network reads where the army is headed."""
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    return manifest.get("headed", False) is True


def live_settings(span: int) -> dict:
    """The settings the training gives its queries (tools/army_general_data.py), for a game
    that ends at `span`: a step's threat sizes read `threat_reach` of the answers' settings."""
    return {
        **training.SETTINGS,
        **training.KNOWLEDGE_SETTINGS,
        **training.ANSWER_SETTINGS,
        "end_frame": span,
        "last_frame": span,
    }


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
            self.timelines,
            ally,
            unit_class,
            vocabulary,
            extractors,
            map_spots,
            state=found,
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
        step_frames: int = 0,
        *,
        placed_classes: int = len(general.CLASSES),
    ) -> dict[str, Any]:
        """The queries' moments (``queried``) and the inputs at
        the library's moments (``inputs``, by team and frame of ``frames``). With
        `step_frames`, the moments are the steps of an orders network, and ``headed``
        holds where the army was headed at each (moments x `placed_classes` x cells)."""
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
        commanded = temporary / "commanded.parquet"
        pl.DataFrame(
            schema={"match_id": pl.Int64, "unit_id": pl.Int32, "frame": pl.Int32}
        ).write_parquet(commanded)
        variables |= {
            **live_settings(self.span),
            "commanded_file": str(commanded),
            "step_frames": step_frames,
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
            if step_frames:
                training.run_files(connection, training.ANSWER_FILES)
            units = {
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
                    "headed": None,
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
            if step_frames:
                # as the samples' extraction writes them (tools/army_general_data.py)
                for name, query in (
                    ("answers", "select * from moment_answers order by team, frame"),
                    (
                        "destinations",
                        "select team, frame, is_scout, class, cell.cx as cx, cell.cz as cz, "
                        "metal from moment_destinations "
                        "order by team, frame, is_scout, class, cx, cz",
                    ),
                ):
                    read(connection, query).write_parquet(directory / f"{name}.parquet")
        packed = general.pack(temporary, ["game"], self.spots, placed_classes=placed_classes)
        clamp_times(packed, unclamped)
        on_cpu = general.OnDevice(packed, torch.device("cpu"))
        everything = torch.arange(on_cpu.size)
        inputs = on_cpu.inputs(everything).reshape(on_cpu.size, -1).numpy()
        frames = packed.moments.select("team", "frame")
        # a step's answer is where its army was headed at the next step, which reads it
        headed = on_cpu.headed(everything).numpy() if step_frames else None
        return {
            "queried": queried,
            "inputs": inputs,
            "frames": frames,
            "units": units,
            "headed": headed,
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
) -> dict:
    """Per channel of `channels`, the moments where a cell of the library's grid differs
    from the queries' and by how much: the largest difference, and the differences summed
    over all moments and cells, in metal or counts, as a share of the queries' values
    summed (``difference_share``, None where the queries' are all zero), with the first
    such moment's cells."""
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
    kinds = dict.fromkeys(ACCEPTED_KINDS, 0)
    kind_rows = {
        kind: [names.index(name) for name in found if name in channels]
        for kind, found in ACCEPTED_KINDS.items()
    }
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
        tolerance = ABSOLUTE_TOLERANCE + TOLERANCE * np.abs(theirs)
        wrong = gap > tolerance
        # judged in metal and counts, not in the logarithms the network reads, which
        # would make twice the metal look like a small difference
        mine_units, theirs_units = in_units(mine), in_units(theirs)
        # a unit counted one cell over keeps the channel's total within the cells' rounding;
        # a total that differs is judged by the channel's own limit
        rounding = (in_units(theirs + tolerance) - theirs_units).sum(axis=1)
        moved = [
            channel
            for channel in kind_rows["unit positions"]
            if wrong[channel].any()
            and abs(mine_units[channel].sum() - theirs_units[channel].sum()) <= rounding[channel]
        ]
        wrong[moved] = False
        kinds["unit positions"] += bool(moved)
        for kind, rows in kind_rows.items():
            if kind != "unit positions":
                kinds[kind] += bool(wrong[rows].any())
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
        "kinds": kinds,
    }


def compare_headed(
    logged: Sequence[Event], headed: np.ndarray, frames: pl.DataFrame, team: int
) -> dict:
    """At the library's steps, how far its shares of where each class is headed are
    from the training's: per class, half the summed differences over the cells, the
    share of the class's metal headed elsewhere (1 where one side has the class and the
    other not). Counts the steps where a class differs beyond the logs' rounding, and
    the mean share over all classes at every step either side has."""
    index = {
        (int(row_team), int(frame)): row for row, (row_team, frame) in enumerate(frames.iter_rows())
    }
    classes = headed.shape[1]
    compared = differ = missing = 0
    shares = []
    largest = 0.0
    first = None
    for event in logged:
        row = index.get((team, int(event.moment)))
        if row is None:
            continue
        compared += 1
        if not getattr(event, "headed", None):
            missing += 1
            continue
        mine = decode(event.headed).reshape(classes, general.CELLS)
        theirs = headed[row]
        present = (mine.sum(1) > 0) | (theirs.sum(1) > 0)
        moved = 0.5 * np.abs(mine - theirs).sum(1)
        moved = np.where((mine.sum(1) > 0) != (theirs.sum(1) > 0), 1.0, moved)[present]
        shares.extend(moved.tolist())
        if (moved > HEADED_ROUNDING).any():
            differ += 1
            largest = max(largest, float(moved.max()))
            first = first or {"moment": int(event.moment), "largest": round(float(moved.max()), 4)}
    mean = float(np.mean(shares)) if shares else 0.0
    beyond = bool(compared) and differ / compared > MOMENTS_LIMIT and mean > EXACT_LIMIT
    return {
        "compared": compared,
        "missing": missing,
        "moments": differ,
        "largest": round(largest, 4),
        "mean_share_elsewhere": round(mean, 4),
        "first": first,
        "beyond_tolerance": beyond,
    }


def headed_errors(team: int, headed: dict) -> list[str]:
    """Where the army is headed, judged as the inputs of own units are: beyond the limit
    when more than `MOMENTS_LIMIT` of the steps differ and on average more than
    `EXACT_LIMIT` of a class's metal is headed elsewhere."""
    if not headed["compared"]:
        return [f"team {team} logged no headed shares at the steps of a network that reads them"]
    if headed["missing"]:
        return [
            f"team {team} logged no headed shares at {headed['missing']} of "
            f"{headed['compared']} steps of a network that reads them"
        ]
    if headed["beyond_tolerance"]:
        return [
            f"team {team} where the army is headed differs beyond tolerance: "
            f"{headed['mean_share_elsewhere']:.1%} of a class's metal elsewhere on average, "
            f"in {headed['moments']} of {headed['compared']} steps"
        ]
    return []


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


def kind_errors(inputs_by_team: Mapping[int, dict]) -> list[str]:
    """The kinds of `KIND_LIMITS` that differ in more than their share of the game's
    team-moments, summed over the teams' `compare_inputs`."""
    compared = sum(inputs["compared"] for inputs in inputs_by_team.values())
    errors = []
    for kind, limit in KIND_LIMITS.items():
        moments = sum(inputs["kinds"][kind] for inputs in inputs_by_team.values())
        if compared and moments / compared > limit:
            errors.append(
                f"general inputs, {kind}: differ in {moments} of {compared} team-moments, "
                f"more than {limit:.0%}"
            )
    return errors


def kind_notes(inputs_by_team: Mapping[int, dict]) -> list[str]:
    """Per kind of `ACCEPTED_KINDS`, the game's team-moments in which it differs, so that
    a count that grows is seen."""
    compared = sum(inputs["compared"] for inputs in inputs_by_team.values())
    return [
        f"general inputs, {kind}: differ in "
        f"{sum(inputs['kinds'][kind] for inputs in inputs_by_team.values())} of {compared} "
        "team-moments"
        for kind in ACCEPTED_KINDS
    ]


def beyond_tolerance(channels_differ: Mapping[str, dict], compared: int) -> list[str]:
    """The channels of `compare_inputs` that differ beyond their group's limit, in the
    order of `channels_differ`; the threats are judged by `kind_errors`."""
    judged_by_kind = {*ACCEPTED_KINDS["own threats"], *ACCEPTED_KINDS["allies' threats"]}
    failed = []
    for name, found in channels_differ.items():
        if name in judged_by_kind:
            continue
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
