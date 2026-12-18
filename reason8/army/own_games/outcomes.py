"""How the fight of each mission went, from one game's state tables.

The queries of ``sql`` run in a DuckDB database (`connect`) after `load` has put a game in
it (ADR 0022):

``00_ownership.sql``
    every unit's lives and who owned it when, from the life events: a sent unit counts as
    sent only while the player who sent it owns it, in the life it was sent in, and a
    structure stands for each of its owners in turn.
``01_death_chains.sql``
    who each death counts for (`counted_deaths`, `death_causes`): a death the engine names
    no destroyer for is followed back along the deaths that caused it, with the game
    version's weapon table (`reason8.army.own_games.chains`), and is a loss in the fight
    when its chain holds a unit or an action of the other side; a crawling bomb detonated
    is its own side's loss.
``02_extractor_income.sql``
    what each extractor makes a second: the metal of the spot it stands on times what
    its type extracts (`METAL_MAP_SCALE`), from the map and the unit definitions, so that
    nothing is fitted on the games scored. An extractor on no spot takes its type's rate
    on the map's median spot.
``03_extractor_steps.sql``
    the step in its team's income when an extractor is finished or destroyed alone, beside
    what ``02`` gives it: the check of that income on the games.
``04_mission_deaths.sql`` to ``06_mission_outcomes.sql``
    each mission's fight (`score_missions`): what the side destroyed and lost after the
    mission's start until `TAIL_SECONDS` after its end, or until the team's next mission
    starts when that is sooner, within `AROUND` of the target, of the units sent, and of
    the player's structures anywhere; its trade; and when the army first met the
    enemy within `CONTACT_REACH` of the target.
``07_threat_check.sql``
    deaths summed at `reason8 eval fights`'s threats as eval fights sums them
    (`deaths_at_threats`): with eval fights' deaths it checks the sums against eval fights',
    and with these it shows how far the destroyer rule here and eval fights' part; it does
    not check that the missions are scored right.
``08_mission_state.sql``
    the situation at each mission's start (`mission_state`), for `baseline`.

The deaths start from the units `reason8.army.outcomes.Deaths.of` counts as destroyed by
the enemy (`game_deaths`). Those with a destroyer the game names are kept as they are.
For the others the two rules differ: `Deaths.of` gives such a unit to the enemy team that
last hurt it within `reason8.army.outcomes.HIT_BEFORE`, so a unit hurt in a fight and then
caught in the explosion of its own side's dying building counts as the enemy's kill, and
one the enemy's dying building blew up unhurt counts for nobody. ``01_death_chains.sql``
counts it for the other side when the chain of deaths behind it holds a unit or an action
of that side, which is what the fight's score has to credit; a death whose chain is only
its own side's or cannot be traced counts for nobody. `reason8 eval fights`
(`reason8.analysis.player_objectives._deaths`) has a rule of its own: a death counts for
the side of the team the engine names as its destroyer, a unit reclaimed for the side of
the builder, and a crashed aircraft for the enemy team whose first hit on it in its life
came last; it credits no death explosion. So its sums differ from the scoring's by the deaths
the two rules give to different sides. Reclaimed units are never among the deaths here.
Each keeps its unit, the unit that destroyed it (the other side's nearest unit or action
in the chain, when the game names none), when that unit acted (``action_frame``: for a
death it caused after its own, its own death) and how much of it was built: a unit lost
unfinished counts for its share built (`reason8.analysis.player_objectives._deaths`), and
only a finished extractor counts the income it would have made, `EXTRACTOR_SECONDS` of
it, which the maintainer decided. An unfinished one has made nothing and would not have,
without more building.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import duckdb
import polars as pl

from reason8.analysis import army as analysis
from reason8.analysis import threat_outcomes
from reason8.analysis.player_objectives import _deaths, _lives
from reason8.army.outcomes import HIT_BEFORE, Deaths
from reason8.army.own_games.chains import Weapons
from reason8.army.own_games.missions import SCORED, TAIL_SECONDS, Missions
from reason8.context import views_sql
from reason8.evaluation import breakdown, fights
from reason8.headless import tables as state_tables
from reason8.replays.replay import GAME_SPEED

SQL = Path(__file__).parent / "sql"
#: A unit destroyed this near the target counts in the mission's fight, as near a threat.
AROUND = float(threat_outcomes.AROUND)
#: The army met the enemy at the target when the unit hit was this near it (the plan's
#: definition of contact, which the hold of a drawn target ends on).
CONTACT_REACH = 1500.0
#: An extractor counts for its cost and what it would have made in this long.
EXTRACTOR_SECONDS = 120
#: What an extractor makes a second is its type's ``extractsmetal`` times the spot's metal
#: as `reason8.game.metal_spots` gives it times this: the metal map's byte values are
#: scaled to the map's ``maxMetal`` there, and the engine extracts from the bytes.
METAL_MAP_SCALE = 255.0
#: An extractor this near a spot stands on it (the game places them on the spot's middle;
#: 99.5% of players' extractors stand within it).
SPOT_REACH = 64.0
#: The income before and after an extractor's change is the mean over this long.
STEP_SECONDS = 10
#: A change is measured only with no other extractor change of the team this near in time.
QUIET_SECONDS = 15
#: The state export sums damage per victim and attacker over this many frames and writes
#: the sums at the last (``Reason8DamageFrames``, its default).
DAMAGE_FRAMES = 30
#: A death follows a death explosion this soon after the unit that exploded: the
#: explosion's damage lands in the frame of the death, and its victims' own explosions in
#: the frames after.
EXPLOSION_FRAMES = 1 * GAME_SPEED
#: A shot of a dead shooter lands this soon after its death, and within this reach of it:
#: shells, missiles and bombs in flight when the shooter died.
SHOT_FRAMES = 10 * GAME_SPEED
SHOT_REACH = 2000.0
#: An explosion's victims are within this of the radius it damages, of the unit that
#: exploded: a unit is hurt where its body is in the radius, and is placed where its middle
#: is. On the saved games 13,451 of the 13,748 explosion victims with a source of the
#: weapon's type in the frames before lie within the radius, 13,721 within it and this.
EXPLOSION_MARGIN = 50.0
#: What `chains.weapon_roles` guesses the weapon numbers by, only to check it against the
#: weapon table: a weapon number is a death explosion when at least this share of its kills
#: name no destroyer (a unit's own weapon names its shooter in almost every kill).
UNNAMED_SHARE = 0.5
#: Its victims are within its ``areaofeffect`` and this margin of the unit that exploded,
#: and at least `NEIGHBOUR_REACH` of it.
REACH_MARGIN = 50.0
#: A unit type that died this near before at least `NEIGHBOUR_SHARE` of a death
#: explosion's victims names the explosion, when no destroyer of its kills is named.
NEIGHBOUR_REACH = 400.0
NEIGHBOUR_SHARE = 0.2
THREADS = 4
MEMORY_LIMIT = "8GB"
#: The tables the queries read straight from the state tables: name, state table, columns.
STATE_READS = {
    "damage": ("unit_damage", "frame, unit_id, team, attacker, attacker_team, damage"),
    "first_hits": (
        "hits",
        'frame, unit_id, team, x, z, "by" as attacker, by_team as attacker_team',
    ),
    "positions": ("positions", "frame, unit_id, x, z"),
    "resources": ("resources", "frame, team, metal_income"),
    "snapshots": ("units", "frame, unit_id, unit_def, team, x, z, build_pct"),
}
DEATH_SCHEMA = {
    "frame": pl.Int64,
    "unit_id": pl.Int64,
    "unit_def": pl.String,
    "team": pl.Int32,
    "ally": pl.Int32,
    "killer_ally": pl.Int32,
    "attacker": pl.Int64,  # the unit that destroyed it, or last hurt it; null when unknown
    # when the attacker acted: the death's frame, or for a death the attacker caused after
    # its own (its explosion, its shell in flight) the attacker's death
    "action_frame": pl.Int64,
    "x": pl.Float64,
    "z": pl.Float64,
    "static": pl.Boolean,
    "extractor": pl.Boolean,
    "finished": pl.Boolean,
    "metal": pl.Float64,  # for the share built
    "value": pl.Float64,  # metal plus a sixtieth of energy, for the share built
}
#: Every destroyed event, in the order of `EVENT_SCHEMA`'s ``event_order``.
DESTROYED_SCHEMA = {
    "event_order": pl.Int64,
    "frame": pl.Int64,
    "unit_id": pl.Int64,
    "unit_def": pl.String,
    "team": pl.Int32,
    "attacker": pl.Int64,  # -1 when the game names none
    "by_team": pl.Int32,  # -1 when the game names none
    "weapon_def": pl.Int64,  # the weapon, or the negated damage type
    "built": pl.Boolean,  # finished: a unit dies with its explosion only then
    "reclaimed": pl.Boolean,
    "x": pl.Float64,
    "z": pl.Float64,
}
#: Every unit's creations with the unit that began building it, null when none did.
BUILT_BY_SCHEMA = {"unit_id": pl.Int64, "frame": pl.Int64, "builder": pl.Int64}
EVENT_SCHEMA = {
    "event_order": pl.Int64,
    "frame": pl.Int64,
    "kind": pl.String,
    "unit_id": pl.Int64,
    "unit_def": pl.String,
    "team": pl.Int32,
    "x": pl.Float64,
    "z": pl.Float64,
}


@dataclass(frozen=True, kw_only=True)
class Game:
    """What the queries read of one game: tables made here and state tables read as
    files."""

    stem: Path
    teams: pl.DataFrame  # team, ally_team
    starts: pl.DataFrame  # team, x, z: where its commander was created
    deaths_of: pl.DataFrame  # `Deaths.of`'s deaths, `DEATH_SCHEMA`
    destroyed: pl.DataFrame  # `DESTROYED_SCHEMA`
    built_by: pl.DataFrame  # `BUILT_BY_SCHEMA`
    death_costs: pl.DataFrame  # every destroyed unit's cost as built (`lost_cost`)
    events: pl.DataFrame  # the life events, `EVENT_SCHEMA`
    spots: pl.DataFrame  # the map's metal spots: x, z, metal
    map_x: int
    map_z: int
    last_frame: int


def unit_kinds(unit_defs: Mapping) -> pl.DataFrame:
    """`breakdown.kinds_table` with what each type extracts (``extracts_metal``)."""
    rates = pl.DataFrame(
        {
            "unit_def": list(unit_defs),
            "extracts_metal": [float(unit.number("extractsmetal")) for unit in unit_defs.values()],
        }
    )
    return breakdown.kinds_table(unit_defs).join(rates, on="unit_def", how="left")


def connect(temp_directory: Path) -> duckdb.DuckDBPyConnection:
    """A database with the limits of this machine's shared use set, and the queries'
    settings as variables."""
    connection = views_sql.connect(THREADS, MEMORY_LIMIT, temp_directory)
    for name, value in settings().items():
        connection.execute(f"set variable {name} = ?", [value])
    return connection


def settings() -> dict[str, float | int]:
    """The queries' settings: what a result depends on besides the game."""
    return {
        "around": AROUND,
        "contact_reach": CONTACT_REACH,
        "tail_frames": TAIL_SECONDS * GAME_SPEED,
        "extractor_frames": EXTRACTOR_SECONDS * GAME_SPEED,
        "frames_per_second": GAME_SPEED,
        "damage_frames": DAMAGE_FRAMES,
        "metal_map_scale": METAL_MAP_SCALE,
        "spot_reach": SPOT_REACH,
        "step_frames": STEP_SECONDS * GAME_SPEED,
        "quiet_frames": QUIET_SECONDS * GAME_SPEED,
        "explosion_frames": EXPLOSION_FRAMES,
        "shot_frames": SHOT_FRAMES,
        "shot_reach": SHOT_REACH,
        "explosion_margin": EXPLOSION_MARGIN,
        "unnamed_share": UNNAMED_SHARE,
        "reach_margin": REACH_MARGIN,
        "neighbour_reach": NEIGHBOUR_REACH,
        "neighbour_share": NEIGHBOUR_SHARE,
        "hit_before": HIT_BEFORE,
    }


def read_game(game_dir: Path, kinds: pl.DataFrame, army: fights.Settings) -> Game:
    """One evaluation game's tables. `kinds` are the unit kinds of `unit_kinds`, `army`
    what the army table's view of a game needs (`reason8.evaluation.fights.Settings`)."""
    stem = game_dir / "state"
    army_game, found = fights.load_game(stem, army)
    game = found["game"].row(0, named=True)
    ally_of = {row["team"]: row["ally_team"] for row in game["teams"] if not row["gaia"]}
    last_frame = int(game["last_frame"])
    events = found["events"].with_columns(
        pl.col("team").cast(pl.Int16), pl.col("from_team").cast(pl.Int16)
    )
    lives = _lives(events)
    hurt = analysis.hurt_events(
        army_game, found["hits"], found["events"], found["damage"], last_frame
    )
    progress = death_progress(lives, found["units"], found["hits"], kinds, ally_of)
    teams = pl.DataFrame(
        {"team": list(ally_of), "ally_team": list(ally_of.values())},
        schema={"team": pl.Int32, "ally_team": pl.Int32},
    )
    spots = army.spots.filter(pl.col("map") == game["map"]).select(
        pl.col("x").cast(pl.Float64), pl.col("z").cast(pl.Float64), pl.col("metal").cast(pl.Float64)
    )
    if spots.is_empty():
        raise ValueError(f"{stem}: no metal spots of {game['map']} in the policy table")
    return Game(
        stem=stem,
        teams=teams,
        starts=_starts(lives, kinds),
        deaths_of=game_deaths(hurt, progress, kinds, ally_of),
        destroyed=destroyed_events(found["events"]),
        built_by=built_by(found["events"]),
        death_costs=lost_cost(progress, kinds),
        events=life_events(found["events"]),
        spots=spots,
        map_x=int(game["map_x"]),
        map_z=int(game["map_z"]),
        last_frame=last_frame,
    )


def game_deaths(
    hurt: pl.DataFrame,
    progress: pl.DataFrame,
    kinds: pl.DataFrame,
    ally_of: Mapping[int, int],
) -> pl.DataFrame:
    """The units `Deaths.of` counts as destroyed by the enemy (module docs),
    `DEATH_SCHEMA`.

    `hurt` are the game's ``hurt`` rows (`reason8.analysis.army.hurt_events`), from which
    `Deaths.of` decides which units the enemy destroyed and which side did; `progress` are
    every destroyed unit's ``frame``, ``unit_id``, ``unit_def``, ``finished`` and
    ``lost_value`` (`death_progress`). `Deaths.of`
    keeps neither the unit nor its destroyer, so each of its deaths is matched to the
    ``lost`` row of `hurt` of its frame, team and place, and the two must agree on the side
    that destroyed it."""
    decided = Deaths.of(hurt, ally_of)
    key = ["frame", "team", "x", "z"]
    chosen = pl.DataFrame(
        {
            "frame": decided.frame,
            "team": decided.team,
            "x": decided.x,
            "z": decided.z,
            "ally": decided.side,
            "killer_ally": decided.by_side,
        },
        schema={
            "frame": pl.Int64,
            "team": pl.Int64,
            "x": pl.Float64,
            "z": pl.Float64,
            "ally": pl.Int64,
            "killer_ally": pl.Int64,
        },
    ).filter(pl.col("ally") >= 0)
    side = pl.DataFrame(
        {"by_team": list(ally_of), "_by_side": list(ally_of.values())},
        schema={"by_team": pl.Int64, "_by_side": pl.Int64},
    )
    last_hurt = (
        hurt.filter((pl.col("how") != "lost") & (pl.col("by_team") >= 0))
        .select(
            pl.col("unit_id").cast(pl.Int64),
            pl.col("frame").cast(pl.Int64).alias("_hurt"),
            pl.col("by_team").cast(pl.Int64).alias("_hurt_team"),
            pl.col("by_unit").cast(pl.Int64).alias("_hurt_unit"),
        )
        .sort("_hurt")
    )
    lost = (
        hurt.filter(pl.col("how") == "lost")
        .select(
            *(pl.col(name).cast(chosen.schema[name]) for name in key),
            pl.col("unit_id").cast(pl.Int64),
            pl.col("by_team").cast(pl.Int64),
            pl.col("by_unit").cast(pl.Int64),
        )
        .sort("frame")
        .join_asof(
            last_hurt,
            left_on="frame",
            right_on="_hurt",
            by="unit_id",
            tolerance=HIT_BEFORE,
            check_sortedness=False,
        )
        .with_columns(
            pl.when(pl.col("by_team") >= 0)
            .then(pl.col("by_team"))
            .otherwise(pl.col("_hurt_team"))
            .alias("by_team")
        )
        .join(side, on="by_team", how="left")
    )
    lost = lost.filter(
        pl.col("_by_side").is_not_null() & pl.col("team").is_in(list(ally_of))
    ).with_columns(
        pl.when(pl.col("by_unit") >= 0)
        .then(pl.col("by_unit"))
        .when(pl.col("_hurt_team") == pl.col("by_team"))
        .then(pl.col("_hurt_unit"))
        .alias("attacker")
    )
    ranked = [
        frame.sort([*key, *order]).with_columns(pl.int_range(pl.len()).over(key).alias("_rank"))
        for frame, order in ((chosen, ["killer_ally"]), (lost, ["_by_side", "unit_id"]))
    ]
    matched = ranked[0].join(ranked[1], on=[*key, "_rank"], how="left")
    unmatched = matched.filter(
        pl.col("unit_id").is_null() | (pl.col("killer_ally") != pl.col("_by_side"))
    )
    if unmatched.height:
        raise ValueError(
            f"{unmatched.height} deaths of Deaths.of match no lost row of the same side: "
            f"{unmatched.head(3).to_dicts()}"
        )
    return (
        matched.join(lost_cost(progress, kinds), on=["frame", "unit_id"], how="left")
        .select(
            "frame",
            "unit_id",
            "unit_def",
            "team",
            "ally",
            "killer_ally",
            "attacker",
            pl.col("frame").alias("action_frame"),
            "x",
            "z",
            pl.col("static").fill_null(False),
            pl.col("extractor").fill_null(False),
            pl.col("finished").fill_null(False),
            pl.col("metal").fill_null(0),
            pl.col("value").fill_null(0),
        )
        .cast(DEATH_SCHEMA)
        .sort("frame", "unit_id")
    )


def lost_cost(progress: pl.DataFrame, kinds: pl.DataFrame) -> pl.DataFrame:
    """The metal and the value (metal plus a sixtieth of energy) of the part built of each
    destroyed unit of `progress` (`death_progress`): its type's, times the share of the
    value it had (``lost_value``), so that a half-built unit costs half its metal."""
    typed = kinds.select(
        "unit_def",
        pl.col("metal").alias("_metal"),
        pl.col("value").alias("_value"),
        pl.col("static").fill_null(False),
        (pl.col("kind") == "extractor").alias("extractor"),
    )
    share = (
        pl.when(pl.col("_value") > 0)
        .then(pl.col("lost_value") / pl.col("_value"))
        .otherwise(0.0)
        .fill_null(0.0)
    )
    return (
        progress.select(
            pl.col("frame").cast(pl.Int64),
            pl.col("unit_id").cast(pl.Int64),
            pl.col("unit_def").cast(pl.String),
            pl.col("finished").fill_null(False),
            pl.col("lost_value").cast(pl.Float64),
        )
        .unique(["frame", "unit_id"], keep="first")
        .join(typed, on="unit_def", how="left")
        .select(
            "frame",
            "unit_id",
            "unit_def",
            "finished",
            "static",
            "extractor",
            (pl.col("_metal").fill_null(0) * share).alias("metal"),
            (pl.col("_value").fill_null(0) * share).alias("value"),
        )
    )


def death_progress(
    lives: pl.DataFrame,
    units: pl.DataFrame,
    hits: pl.DataFrame,
    kinds: pl.DataFrame,
    ally_of: Mapping[int, int],
) -> pl.DataFrame:
    """Every unit destroyed: frame, unit_id, unit_def, whether it was ``finished`` and its
    value for the share built (``lost_value``, `player_objectives._deaths`)."""
    finished = lives.filter(pl.col("kind") == "destroyed").select(
        "frame",
        "unit_id",
        (pl.col("finished_before") | pl.col("built").fill_null(False)).alias("finished"),
    )
    return (
        _deaths(lives, units, hits, kinds, ally_of)
        .select("frame", "unit_id", pl.col("unit_def").cast(pl.String), "lost_value")
        .join(finished, on=["frame", "unit_id"], how="left")
    )


def destroyed_events(events: pl.DataFrame) -> pl.DataFrame:
    """The destroyed events of the state table ``events``, `DESTROYED_SCHEMA`."""
    return (
        _numbered(events)
        .filter(pl.col("kind") == "destroyed")
        .select(
            *(pl.col(name).fill_null(-1) for name in ("event_order", "frame", "unit_id")),
            "unit_def",
            "team",
            *(pl.col(name).fill_null(-1) for name in ("attacker", "by_team", "weapon_def")),
            pl.col("built").fill_null(True),
            pl.col("reclaimed").fill_null(False),
            "x",
            "z",
        )
        .cast(DESTROYED_SCHEMA)
    )


def built_by(events: pl.DataFrame) -> pl.DataFrame:
    """`BUILT_BY_SCHEMA` of the state table ``events``."""
    return (
        events.filter(pl.col("kind") == "created")
        .select(
            "unit_id",
            "frame",
            pl.when(pl.col("builder") >= 0).then(pl.col("builder")).alias("builder"),
        )
        .cast(BUILT_BY_SCHEMA)
    )


def life_events(events: pl.DataFrame) -> pl.DataFrame:
    """The created, finished, given and destroyed events of the state table ``events`` in
    the order they were written (``event_order``), `EVENT_SCHEMA`."""
    return (
        _numbered(events)
        .filter(pl.col("kind").is_in(["created", "finished", "given", "destroyed"]))
        .select(list(EVENT_SCHEMA))
        .cast(EVENT_SCHEMA)
    )


def _numbered(events: pl.DataFrame) -> pl.DataFrame:
    """`events` with ``event_order``, their place in the table, which both `life_events`
    and `destroyed_events` number them by."""
    return events.with_row_index("event_order").with_columns(
        pl.col("kind").cast(pl.String), pl.col("unit_def").cast(pl.String)
    )


def load(
    connection: duckdb.DuckDBPyConnection,
    game: Game,
    kinds: pl.DataFrame,
    weapons: Weapons,
) -> None:
    """Put `game` in `connection`: its tables, the state tables the queries read, the
    units' lives and owners (``00_ownership.sql``), who each death counts for
    (``01_death_chains.sql``) and each extractor's income (``02_extractor_income.sql``).
    `kinds` are `unit_kinds`, `weapons` the game version's (`chains.read_weapons`)."""
    connection.execute("set variable last_frame = ?", [game.last_frame])
    for name in (
        "teams",
        "starts",
        "deaths_of",
        "destroyed",
        "built_by",
        "death_costs",
        "events",
        "spots",
    ):
        views_sql.table_of(connection, name, getattr(game, name))
    views_sql.table_of(connection, "weapon_owners", weapons.owners)
    views_sql.table_of(connection, "crawling_bombs", weapons.bombs)
    views_sql.table_of(
        connection,
        "unit_kinds",
        kinds.select(
            "unit_def",
            "kind",
            "metal",
            pl.col("static").fill_null(False),
            pl.col("extracts_metal").fill_null(0.0),
        ),
    )
    for name, (table, columns) in STATE_READS.items():
        path = state_tables.table_path(game.stem, table)
        connection.execute(
            f"create or replace temp table {name} as select {columns} from read_parquet(?)",
            [str(path)],
        )
    run(connection, "00_ownership.sql")
    run(connection, "01_death_chains.sql")
    run(connection, "02_extractor_income.sql")


def counted_deaths(connection: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """The deaths the missions count in the loaded game, `DEATH_SCHEMA`."""
    return (
        connection.sql("select * from deaths order by frame, unit_id")
        .pl()
        .select(list(DEATH_SCHEMA))
        .cast(DEATH_SCHEMA)
    )


def death_causes(connection: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Every death of the loaded game with how its chain began and whom it counts for
    (``01_death_chains.sql``)."""
    return connection.sql("select * from death_causes order by event_order").pl()


def extractor_steps(connection: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """The income step of each extractor finished or destroyed alone in the loaded game,
    beside the income ``02_extractor_income.sql`` gives it."""
    run(connection, "03_extractor_steps.sql")
    return connection.sql("select * from extractor_steps order by team, frame, unit_id").pl()


def score_missions(connection: duckdb.DuckDBPyConnection, missions: Missions) -> pl.DataFrame:
    """One row per mission of the loaded game with its fight and contact (module docs);
    missions not of `SCORED` have no fight. `mission_deaths` gives the deaths counted."""
    views_sql.table_of(connection, "missions", missions.missions)
    views_sql.table_of(connection, "mission_units", missions.units)
    views_sql.table_of(connection, "scored_statuses", pl.DataFrame({"status": list(SCORED)}))
    for name in ("04_mission_deaths.sql", "05_mission_contact.sql", "06_mission_outcomes.sql"):
        run(connection, name)
    return connection.sql("select * from mission_outcomes order by team, mission").pl()


def mission_deaths(connection: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Every death counted in a mission `score_missions` scored, once per mission."""
    return connection.sql(
        "select * from mission_deaths order by team, mission, frame, unit_id"
    ).pl()


def mission_state(connection: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """The situation at the start of each mission `score_missions` scored."""
    run(connection, "08_mission_state.sql")
    return connection.sql("select * from mission_state order by team, mission").pl()


def deaths_at_threats(
    connection: duckdb.DuckDBPyConnection,
    threat_events: pl.DataFrame,
    deaths: pl.DataFrame,
) -> pl.DataFrame:
    """The metal and value lost and killed at each threat of `threat_events` (team, threat,
    frame, x, z) with `deaths` (`DEATH_SCHEMA`), as `threat_outcomes.threat_rows` counts
    them, in the loaded game."""
    views_sql.table_of(connection, "threat_events", threat_events)
    views_sql.table_of(
        connection,
        "threat_deaths",
        deaths.select(
            "unit_id", "frame", "team", "ally", "killer_ally", "metal", "value", "x", "z"
        ),
    )
    run(connection, "07_threat_check.sql")
    return connection.sql("select * from threat_check order by team, threat").pl()


def run(connection: duckdb.DuckDBPyConnection, name: str) -> None:
    path = SQL / name
    try:
        connection.execute(path.read_text())
    except duckdb.Error as error:
        raise RuntimeError(f"{path.name}: {error}") from error


def _starts(lives: pl.DataFrame, kinds: pl.DataFrame) -> pl.DataFrame:
    commanders = kinds.filter(pl.col("commander")).select("unit_def")
    return (
        lives.filter(pl.col("kind") == "created")
        .join(commanders, on="unit_def")
        .sort("frame", "unit_id")
        .group_by("team", maintain_order=True)
        .first()
        .select(
            pl.col("team").cast(pl.Int32),
            pl.col("x").cast(pl.Float64),
            pl.col("z").cast(pl.Float64),
        )
    )
