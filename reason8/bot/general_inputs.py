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

The library reads the middle of a unit's model and the export its base, so a unit near a
cell's edge can count in the next cell for as long as it stands there.
``sql/general_edge_cells.sql`` gives the cells each unit's middle can fall in, from the
size of that offset in its model, and `compare_inputs` takes such a place for no
difference. A unit in any other cell is one.

The inputs lines also list the enemies of the general's view with their ids. `compare_units`
joins them with the queries' enemies at the same moments (``enemy_placed`` and
``view_remembered``) and counts how each side holds a unit: in sight, on radar,
remembered or not at all. A remembered unit last seen on radar only also stands where
each side's radar error puts it, so it can fall in another cell without either side
being wrong. The lists hold no type of a unit, so the two sides are compared by whether it
moves, whether its type is known and whether it is army (`class_errors`).

Whether the inputs lean one way over the game is judged in `reason8.bot.general_bias`, from
each team's `signed_sums`.

In three cases the library knows what the export cannot tell, or tells otherwise, and
the queries take the library's side, so that the rest is compared in full:

- a building once seen and last on radar stands where it was built, not where radar's
  error puts it (``sql/general_library_memory.sql``);
- a dead building the queries have forgotten counts for them while the library remembers
  it (same file): `memory_errors` fails a library that keeps too many;
- a unit killed by a shot whose shooter died first is lost to the enemy
  (`name_unseen_shooters`).

`library_memory_notes` says how much the first two changed the queries' totals.

The library also logs each threat of the team's news it reads (``general_threat``): the
size it measured then and the enemy units that made it, the threat's size when it opens
and a later look when its first event moved earlier. `threat_openings` gives
them as a table, to set the library's size of a threat against the table's
(`reason8.context.army.threat_size`) unit by unit.
"""

from __future__ import annotations

import base64
import json
import math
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
from reason8.army.own_games import chains
from reason8.bot import general_bias
from reason8.bot.events import Event
from reason8.context import army as context_army
from reason8.context import entities, views_sql
from reason8.context.army_loader import CLASS_INDEX
from reason8.context.army_views_sql import set_numbering
from reason8.game import maps, models, terrain, unitdefs
from reason8.game.versions import current_unit_name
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
#: How far a unit's middle can lie from its base, for `middle_reaches`.
REACH_SCHEMA = {"unit_def": pl.String, "reach": pl.Float64}
#: What the library may count in another cell than the queries (``edge_cells``), by the
#: network's channels and cells.
EDGE_SCHEMA = {
    "team": pl.Int32,
    "frame": pl.Int32,
    "channel": pl.Int32,
    "cell": pl.Int32,
    "leaving": pl.Float64,
    "entering": pl.Float64,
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
#: The kinds of difference measured to change the general's main target in about 1% of
#: moments or fewer (``docs/reference/in-game.md``), with their channels; the notes count
#: the team-moments in which a channel of a kind differs.
ACCEPTED_KINDS = {
    # a unit in another cell than its model's middle can fall in (`EDGE_CHANNELS`)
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
    "own threats": ("event_threat", "threat"),
    # the team's threats of 2,000 metal and more: each lights every teammate's input, and
    # in a late game nearly every threat is near the line, sized by the library as it
    # opens and by the queries with what came later
    "big threats": ("event_big", "big"),
    "allies' threats": ("event_ally_threat",),
    "damaged": ("damaged",),
    "remembered enemies": tuple(
        name for name in general.CHANNELS if name.startswith("enemy_remembered_")
    ),
    "radar": ("enemy_radar",),
    "tower reach": tuple(name for name in general.CHANNELS if name.endswith("_reach")),
    "losses and help": ("event_loss", "loss", "event_help", "help"),
}
#: The channels of units whose place both sides know: the library reads the middle of a
#: unit's model and the export its base, so a unit near a cell's edge can count in the next
#: cell, for a whole game when it is a building. Such moments are counted as `EDGE_KIND`
#: and are no difference.
EDGE_CHANNELS = (
    *ACCEPTED_KINDS["unit positions"],
    *(name for name in general.STRUCTURE_CHANNELS if name != "enemy_remembered_blips"),
)
EDGE_KIND = "units at a cell's edge"
#: How far the engine's arithmetic can put a middle off its exact place, in map units: a
#: building whose base and middle share a cell's edge reads as 1023.9999 or as 1024.
PLACE_ROUNDING = 0.01
#: The kinds judged over all the game's team-moments, not per channel and team
#: (`kind_errors`), and the share of them each may differ in. In seven check games the
#: own threats, then with the big ones, differed in up to 14.0% and allies' in 51.2%; a
#: library that dated threats late gave 24.7% and 86.2%.
#:
#: The unit positions leave out the units at a cell's edge (`EDGE_KIND`), which alone
#: reached 100% in games with a building on an edge. The rest differed in up to 1.5% of
#: the moments of 48 full games. With the armies of one of them logged a decision late,
#: 91.5% differed, and 9.0% with one decision in ten late.
#:
#: The big threats are judged over the team-moments in which either side lights them
#: (`LIT_KINDS`): the share of all moments grows with a game's length, from a median of 0%
#: at 10:00 to 26% at 45:00. In 48 games of 45 minutes they differed in 10% to 59% of the
#: lit ones; a library that never lit them would differ in 100%, and one that took every
#: threat for big in 87% or more.
KIND_LIMITS = {
    "unit positions": 0.05,
    "own threats": 0.20,
    "big threats": 0.75,
    "allies' threats": 0.65,
}
#: The kinds whose share is of the team-moments in which either side has one of their
#: channels lit, not of all compared.
LIT_KINDS = frozenset({"big threats"})
#: The share of the moments since the queries forgot a dead building at which the library
#: may still remember it, on average over the buildings, and the fewest buildings that
#: can fail a game (`memory_errors`). In 96 saved full games the share was 5% at the median
#: and up to 34% with three buildings or more kept; two of only four gave 50%. A library
#: that never forgot would give 100%.
FORGET_LIMIT = 0.60
FORGET_BUILDINGS = 3
#: The questions of `compare_units` on an enemy both sides hold, and the share of a game's
#: such enemies they may answer differently. In 24 saved full games they did for none, but
#: for the type of up to 135 of about 400,000 (0.03%).
CLASS_QUESTIONS = {
    "moves_differ": "whether it moves",
    "typed_differ": "whether its type is known",
    "army_differ": "whether it is army",
}
CLASSES_LIMIT = 0.001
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
#: The cells the library can count each unit in, after the training's queries.
EDGE_CELLS = Path(__file__).parent / "sql" / "general_edge_cells.sql"
#: The remembered buildings as the library has them, before what the team knew is counted.
LIBRARY_MEMORY = Path(__file__).parent / "sql" / "general_library_memory.sql"
#: The query of `training.KNOWLEDGE_FILES` that counts what the team knew.
KNOWLEDGE_CELLS = "08_knowledge.sql"
#: Per team and quantity, the total over the moments and cells as the training's queries have
#: it alone and with the library's memory (`LIBRARY_MEMORY`).
MEMORY_TOTALS = """
with totals as (
    select team, name, sum(value) as queries, 0 as with_library
    from without_library_memory group by all
    union all
    select team, name, 0, sum(value) from knowledge_cells group by all
)
select team, name, sum(queries) as queries, sum(with_library) as with_library
from totals
group by all
order by team, name
"""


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
    facts = general_bias.load_facts(bundle) if bundle else None
    with TemporaryDirectory() as temporary:
        built = game.run(
            Path(temporary), decisions, pings, unclamped, structures=remembered_structures(logged)
        )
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
                edges=built["edges"],
            ),
            "signed": signed_sums(
                logged[team], built["inputs"], built["frames"], team, channels=read, facts=facts
            ),
            "units": compare_units(logged[team], built["units"], built["frames"], team, cells),
            "forgotten": forgotten_structures(built["forgotten"], team),
            "library_memory": {
                name: {"queries": queries, "with_library": with_library}
                for name, queries, with_library in built["memory"]
                .filter(pl.col("team") == team)
                .select("name", "queries", "with_library")
                .iter_rows()
            },
            "unseen_shooters": None
            if game.unseen_shooters is None
            else game.unseen_shooters.get(team, 0),
        }
        for team in logged
    }


def bundle_kinds(bundle: Path) -> pl.DataFrame:
    """The unit kinds the general's bundle gives the library (``unit_classes.json``), as
    `training.general_kinds` makes them but for what the engine shows an enemy
    (`training.with_disguises`), which the library learns from the engine."""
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


def bundle_problem(bundle: Path) -> str | None:
    """What keeps the general's folder from being compared with a game, None when nothing."""
    try:
        channels = bundle_channels(bundle)
        bundle_kinds(bundle)
        general_bias.load_facts(bundle)
    except (
        AttributeError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        pl.exceptions.PolarsError,
    ) as error:
        return f"{bundle}: not a general's folder: {type(error).__name__}: {error}"
    unknown = [name for name in channels if name not in general.CHANNELS]
    return f"{bundle}: unknown channels {unknown}" if unknown else None


def middle_reaches(content_dir: Path, game: str) -> pl.DataFrame:
    """How far the middle of each unit's model can lie from its base over the map, in map
    units: a building stands upright and only turns, and a unit that moves also tilts."""
    units = unitdefs.game_unit_defs(content_dir, game)
    middles = models.unit_middles(content_dir, game, units.values())
    return pl.DataFrame(
        [
            {
                "unit_def": current_unit_name(name),
                "reach": math.hypot(side, forward)
                if units[name].is_static
                else math.hypot(side, up, forward),
            }
            for name, (side, up, forward) in sorted(middles.items())
        ],
        schema=REACH_SCHEMA,
    )


def explosion_weapons(game_data: Path, game: str) -> set[int] | None:
    """The weapon numbers of units' death and self-destruct explosions in `game`, or None
    without its weapon table (`chains.read_weapons`)."""
    try:
        owners = chains.read_weapons(game_data, game, {}).owners
    except FileNotFoundError:
        return None
    return set(
        owners.filter(pl.col("role").is_in([chains.EXPLOSION, chains.SELF_DESTRUCT]))["weapon_def"]
    )


def name_unseen_shooters(
    events: pl.DataFrame, ally_teams: Mapping[int, int], explosions: set[int] | None
) -> tuple[pl.DataFrame, dict[int, int] | None]:
    """`events` with the units a shot killed after its shooter died, whose destroyer the
    export cannot name, given to an enemy team, as the library counts them
    (``LostToTheEnemy`` of ``ai/native/ArmyState.h``), and how many each team has. The
    unnamed weapon is an enemy's unless it is one of `explosions`. Without those, nothing
    tells a shot from a chain of the team's own exploding buildings: every event stays as
    the export has it, and the counts are None."""
    if explosions is None:
        return events, None
    enemy_of = {
        team: next((other for other in sorted(ally_teams) if ally_teams[other] != ally), -1)
        for team, ally in ally_teams.items()
    }
    unnamed = (
        (pl.col("kind") == "destroyed")
        & (pl.col("by_team") < 0)
        & (pl.col("weapon_def") >= 0)
        & ~pl.col("weapon_def").is_in(sorted(explosions))
        & ~pl.col("reclaimed").fill_null(False)
    ).fill_null(False)
    counts = events.filter(unnamed).group_by("team").len().iter_rows()
    enemy = pl.col("team").replace_strict(enemy_of, default=-1, return_dtype=pl.Int16)
    named = events.with_columns(
        pl.when(unnamed).then(enemy).otherwise(pl.col("by_team")).alias("by_team")
    )
    return named, {int(team): count for team, count in counts}


def remembered_structures(logged: Mapping[int, Sequence[Event]]) -> pl.DataFrame:
    """The buildings the library remembers at each logged moment, by team and frame."""
    rows = [
        (team, int(event.moment), unit)
        for team, events in logged.items()
        for event in events
        for unit, _x, _z, _age, moves, *_ in event.remembered or []
        if not moves
    ]
    schema = {"team": pl.Int32, "frame": pl.Int32, "unit_id": pl.Int32}
    return pl.DataFrame(rows, schema=schema, orient="row").unique(maintain_order=True)


def forgotten_structures(forgotten: pl.DataFrame, team: int) -> dict[str, Any]:
    """The dead buildings the queries have forgotten (``buildings``), and of those the
    library still remembered at a later moment, by unit id, the share of the moments since
    at which it did (``kept``)."""
    shares = (
        forgotten.filter(pl.col("team") == team)
        .group_by("unit_id")
        .agg(pl.col("kept").mean())
        .sort("unit_id")
    )
    return {
        "buildings": shares.height,
        "kept": {unit: round(share, 4) for unit, share in shares.iter_rows() if share},
    }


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
        played = [str(rows["game"][0])]
        self.kinds = (
            training.general_kinds(
                pl.read_parquet(army / "unit_classes.parquet"), data / "bar", played
            )
            if kinds is None
            else training.with_disguises(kinds, data / "bar", played)
        )
        self.start_spots = training.start_spots(
            map_name, self.teams, MATCH, map_list=maps.map_list_path(data / maps.DIRECTORY)
        )
        self.submerged = training.submerged_structures(
            self.timelines["units"],
            training.structure_shapes(data / "bar", [str(rows["game"][0])], self.kinds["unit_def"]),
            terrain.map_heights(map_name, data / "bar" / "maps"),
        )
        self.middle_reaches = middle_reaches(data / "bar", str(rows["game"][0]))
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
        explosions = explosion_weapons(data / "bar", str(rows["game"][0]))
        events, self.unseen_shooters = name_unseen_shooters(found["events"], ally, explosions)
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
        hurt = analysis.hurt_events(analysed, found["hits"], events, found["damage"], self.span)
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
        *,
        structures: pl.DataFrame | None = None,
    ) -> dict[str, Any]:
        """The queries' moments (``queried``), the inputs at the library's moments
        (``inputs``, by team and frame of ``frames``), what of them the library can
        count in another cell (``edges``, `EDGE_SCHEMA`), the dead buildings the
        queries forgot (``forgotten``), with whether the library, which remembers
        `structures` (`remembered_structures`), kept them, and what giving the queries
        its memory gave (``memory``, `MEMORY_TOTALS`)."""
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
            "place_rounding": PLACE_ROUNDING,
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
            training.check_disguises(self.kinds, self.timelines["units"]["unit_def"])
            views_sql.table_of(connection, "kinds", self.kinds)
            views_sql.table_of(connection, "middle_reach", self.middle_reaches)
            views_sql.table_of(connection, "pings", pings_frame(pings))
            views_sql.table_of(connection, "live_moments", live)
            views_sql.table_of(
                connection,
                "live_structures",
                remembered_structures({}) if structures is None else structures,
            )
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
            for file in training.KNOWLEDGE_FILES:
                if file == KNOWLEDGE_CELLS:
                    training.run_files(connection, [file])
                    connection.execute(
                        "create temp table without_library_memory as from knowledge_cells"
                    )
                    training.run_files(connection, [LIBRARY_MEMORY])
                training.run_files(connection, [file])
            training.run_files(connection, [EDGE_CELLS])
            forgotten = read(
                connection, "select team, frame, unit_id, kept from forgotten_structures"
            )
            memory = read(connection, MEMORY_TOTALS)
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
                    "edges": pl.DataFrame(schema=EDGE_SCHEMA),
                    "forgotten": forgotten,
                    "memory": memory,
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
            edge_cells = read(connection, "select * from edge_cells")
        packed = general.pack(temporary, ["game"], self.spots)
        clamp_times(packed, unclamped)
        on_cpu = general.OnDevice(packed, torch.device("cpu"))
        inputs = on_cpu.inputs(torch.arange(on_cpu.size)).reshape(on_cpu.size, -1).numpy()
        frames = packed.moments.select("team", "frame")
        return {
            "queried": queried,
            "inputs": inputs,
            "frames": frames,
            "units": units,
            "edges": packed_edges(edge_cells, packed.moments, columns, rows),
            "forgotten": forgotten,
            "memory": memory,
        }


def packed_edges(
    edge_cells: pl.DataFrame, moments: pl.DataFrame, columns: int, rows: int
) -> pl.DataFrame:
    """The ``edge_cells`` of the queries by the network's channels and cells
    (`EDGE_SCHEMA`), flipped as `general.pack` flipped each of `moments`."""
    flips = pl.col("flips")
    column = pl.when(flips & 1 != 0).then(columns - 1 - pl.col("cx")).otherwise("cx")
    row = pl.when(flips & 2 != 0).then(rows - 1 - pl.col("cz")).otherwise("cz")
    channels = {name: general.CHANNELS.index(name) for name in EDGE_CHANNELS}
    return (
        edge_cells.with_columns(pl.col("team", "frame").cast(pl.Int32))
        .join(
            moments.select(pl.col("team", "frame").cast(pl.Int32), "flips"),
            on=["team", "frame"],
        )
        .with_columns(
            channel=pl.col("name").replace_strict(channels, return_dtype=pl.Int32),
            cell=row * general.SIDE + column,
        )
        .select(*EDGE_SCHEMA)
        .cast(EDGE_SCHEMA)
    )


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
            "units": matched.height,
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
    edges: pl.DataFrame | None = None,
) -> dict:
    """Per channel of `channels`, the moments where a cell of the library's grid differs
    from the queries' and by how much: the largest difference, and the differences summed
    over all moments and cells, in metal or counts, as a share of the queries' values
    summed (``difference_share``, None where the queries' are all zero), with the first
    such moment's cells. `edges` (`EDGE_SCHEMA`) are the units the library can count in
    another cell than the queries: there they are no difference."""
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
    kinds = dict.fromkeys([*ACCEPTED_KINDS, EDGE_KIND], 0)
    kind_rows = {
        kind: [names.index(name) for name in found if name in channels]
        for kind, found in ACCEPTED_KINDS.items()
    }
    edge_rows = [names.index(name) for name in EDGE_CHANNELS if name in channels]
    edges_at = (
        {}
        if edges is None
        else edges.filter(pl.col("team") == team).partition_by("frame", as_dict=True)
    )
    lit = dict.fromkeys(LIT_KINDS, 0)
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
        rounding = in_units(theirs + tolerance) - theirs_units
        same_total = np.abs((mine_units - theirs_units).sum(axis=1)) <= rounding.sum(axis=1)
        moved = wrong.any(axis=1) & same_total
        rounding += in_units(mine + ABSOLUTE_TOLERANCE + TOLERANCE * np.abs(mine)) - mine_units
        lowest, highest = edge_bounds(theirs_units, edges_at.get((int(event.moment),)))
        within = (mine_units >= lowest - rounding) & (mine_units <= highest + rounding)
        at_edge = [row for row in edge_rows if moved[row] and within[row].all()]
        elsewhere = [
            row for row in kind_rows["unit positions"] if moved[row] and row not in at_edge
        ]
        wrong[at_edge + elsewhere] = False
        kinds[EDGE_KIND] += bool(at_edge)
        kinds["unit positions"] += bool(elsewhere)
        for kind in LIT_KINDS:
            rows = kind_rows[kind]
            lit[kind] += bool(mine[rows].any() or theirs[rows].any())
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
        "lit": lit,
    }


def signed_sums(
    logged: Sequence[Event],
    inputs: np.ndarray,
    frames: pl.DataFrame,
    team: int,
    *,
    channels: Sequence[str] = general.CHANNELS,
    facts: Any = None,
) -> dict[str, Any]:
    """The team's side of `general_bias.over_game`: over the moments both have, the library's
    and the queries' totals of each of `general_bias.CHANNELS` the network reads, in metal,
    and how far apart its facts are, with `facts` from `general_bias.load_facts`."""
    row_of = {
        int(frame): row
        for row, (row_team, frame) in enumerate(frames.iter_rows())
        if row_team == team
    }
    shape = (-1, len(general.CHANNELS), general.CELLS)
    found = [event for event in logged if int(event.moment) in row_of]
    if not found:
        return {"moments": 0, "channels": {}, "facts": None}
    mine = np.stack([decode(event.grid) for event in found]).reshape(shape)
    theirs = inputs[[row_of[int(event.moment)] for event in found]].reshape(shape)
    valid = np.isfinite(mine) & np.isfinite(theirs)
    mine, theirs = np.where(valid, mine, 0), np.where(valid, theirs, 0)
    totals = [
        in_units(grids.swapaxes(0, 1).reshape(len(general.CHANNELS), -1)).sum(axis=1)
        for grids in (mine, theirs)
    ]
    return {
        "moments": len(found),
        "channels": {
            name: [float(total[general.CHANNELS.index(name)]) for total in totals]
            for name in general_bias.CHANNELS
            if name in channels
        },
        "facts": general_bias.facts_apart(facts, mine, theirs) if facts is not None else None,
    }


def edge_bounds(
    theirs_units: np.ndarray, edges: pl.DataFrame | None
) -> tuple[np.ndarray, np.ndarray]:
    """The least and the most a cell can hold for the library, in metal and counts, where
    the queries hold `theirs_units` and `edges` are the moment's rows of `EDGE_SCHEMA`."""
    lowest, highest = theirs_units.copy(), theirs_units.copy()
    if edges is not None:
        places = (edges["channel"].to_numpy(), edges["cell"].to_numpy())
        np.subtract.at(lowest, places, edges["leaving"].to_numpy())
        np.add.at(highest, places, edges["entering"].to_numpy())
    return lowest, highest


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
    team-moments, of the lit ones for `LIT_KINDS`, summed over the teams'
    `compare_inputs`."""
    compared = sum(inputs["compared"] for inputs in inputs_by_team.values())
    errors = []
    for kind, limit in KIND_LIMITS.items():
        moments = sum(inputs["kinds"][kind] for inputs in inputs_by_team.values())
        judged, described = compared, "team-moments"
        if kind in LIT_KINDS:
            judged = sum(inputs["lit"][kind] for inputs in inputs_by_team.values())
            described = "team-moments that have one"
        if judged and moments / judged > limit:
            errors.append(
                f"general inputs, {kind}: differ in {moments} of {judged} {described}, "
                f"more than {limit:.0%}"
            )
    return errors


def kind_notes(inputs_by_team: Mapping[int, dict]) -> list[str]:
    """Per kind of `ACCEPTED_KINDS` and for `EDGE_KIND`, the game's team-moments in which
    it differs, so that a count that grows is seen."""
    compared = sum(inputs["compared"] for inputs in inputs_by_team.values())
    return [
        f"general inputs, {kind}: differ in "
        f"{sum(inputs['kinds'][kind] for inputs in inputs_by_team.values())} of {compared} "
        "team-moments"
        for kind in [*ACCEPTED_KINDS, EDGE_KIND]
    ]


def memory_errors(reports: Mapping[int, dict]) -> list[str]:
    """Whether the library remembers the dead buildings the queries have forgotten for more
    than `FORGET_LIMIT` of the moments since, on average over the buildings of
    `compare_game`'s teams, so that one it never forgets weighs no more than another. A
    corner of its ground the team never sees again keeps a building for the rest of the
    game, so fewer than `FORGET_BUILDINGS` are no error."""
    buildings, kept = _kept_buildings(reports)
    if len({unit for unit, _ in kept}) < FORGET_BUILDINGS:
        return []
    share = sum(share for _, share in kept) / buildings
    if share <= FORGET_LIMIT:
        return []
    return [
        f"general inputs, dead buildings: the library remembers the {buildings} the queries "
        f"forgot for {share:.0%} of the moments since, more than {FORGET_LIMIT:.0%}"
    ]


def memory_notes(reports: Mapping[int, dict]) -> list[str]:
    """What the queries took from the library's side (module docs), so that a count that
    grows is seen."""
    buildings, kept = _kept_buildings(reports)
    shot = [report["unseen_shooters"] for report in reports.values()]
    return [
        f"general inputs, dead buildings: the library forgets {len(kept)} of {buildings} later "
        "than the queries, counted per team",
        "general inputs, units shot by an enemy that died first: not counted as lost, without "
        "the game's weapon table (tools/own_games_weapons.py)"
        if None in shot
        else f"general inputs, units shot by an enemy that died first: {sum(shot)} counted as lost",
    ]


def class_errors(reports: Mapping[int, dict]) -> list[str]:
    """Whether the two sides class an enemy they both hold differently (`compare_units`) for
    more than `CLASSES_LIMIT` of a game's enemies over its moments. The library logs no type,
    so this is all of it that can be compared unit by unit."""
    classes = [report["units"]["classes"] for report in reports.values() if report["units"]]
    held = sum(found["units"] for found in classes)
    return [
        f"general inputs, enemies: the two sides disagree on {described} of {count} of the "
        f"{held} they both hold, more than {CLASSES_LIMIT:.1%}"
        for name, described in CLASS_QUESTIONS.items()
        for count in [sum(found[name] for found in classes)]
        if held and count / held > CLASSES_LIMIT
    ]


def library_memory_notes(reports: Mapping[int, dict]) -> list[str]:
    """How much giving the queries the library's memory (`LIBRARY_MEMORY`) changed what they
    count over the game, which the comparison no longer shows. The totals are over all teams,
    those it changed nothing for too."""
    totals: dict[str, list[float]] = {}
    for report in reports.values():
        for name, found in report["library_memory"].items():
            total = totals.setdefault(name, [0.0, 0.0])
            total[0] += found["queries"]
            total[1] += found["with_library"]
    changed = [
        f"{name} {with_library / queries - 1:+.1%}" if queries else f"{name} from nothing"
        for name, (queries, with_library) in sorted(totals.items())
        if not math.isclose(queries, with_library, rel_tol=1e-6)
    ]
    return [f"general inputs, taken from the library's memory: {', '.join(changed or ['nothing'])}"]


def _kept_buildings(reports: Mapping[int, dict]) -> tuple[int, list[tuple[int, float]]]:
    found = [report["forgotten"] for report in reports.values()]
    return (
        sum(forgotten["buildings"] for forgotten in found),
        [kept for forgotten in found for kept in forgotten["kept"].items()],
    )


def beyond_tolerance(channels_differ: Mapping[str, dict], compared: int) -> list[str]:
    """The channels of `compare_inputs` that differ beyond their group's limit, in the
    order of `channels_differ`; the threats are judged by `kind_errors`."""
    judged_by_kind = {
        name
        for kind in ("own threats", "big threats", "allies' threats")
        for name in ACCEPTED_KINDS[kind]
    }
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
