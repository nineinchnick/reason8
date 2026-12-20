"""What a team remembers and what its builders do at many moments, for the policy samples.

The team's views (`reason8.context.team_views_sql`) hold what it has and sees now. The
samples of `reason8.policy.samples` add, from the same connection and moments:

remembered enemy structures
    the enemy's structures the team saw and does not see now, until it sees that they are
    gone, with the type it saw and how long ago (``army_views/remembered.sql``, the army's
    query, run unchanged);
lost structures
    the team's own finished structures destroyed in the `LOST_FRAMES` before the moment,
    with their type and place (``memories.sql``);
extractor levels
    the highest level of the ally team's extractors on each metal spot (``memories.sql``);
idle builders
    the stretches the game's mobile builders stood idle (``idle_builders.sql``) and, for
    each sample, the idle ones of its team without its own builder (``idle_scalars.sql``);
own losses
    for each sample, the metal its player lost to the enemy in the last minute and the
    last three by the role of the unit lost, and in the last three by the role of what
    destroyed it when the player saw that (``own_losses.sql``).

    connection = views_sql.connect(threads=4, memory_limit="3GB")
    team_views_sql.load_games(connection, ...)
    load_memory_tables(connection, policy_directory, split, match_ids, destroyed, hits, ...)
    team_views_sql.run_queries(connection, observed=OBSERVED_QUERIES)
    run_memory_queries(connection)
    memories = MemoryViews(connection, match_id)
    memories.at(frame, team)
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from reason8.analysis import unit_classes
from reason8.context import builders
from reason8.context.army_loader import RADAR_ERROR, RADAR_ERROR_FRAMES, REMEMBER_MOBILE
from reason8.context.army_views_sql import SQL_DIRECTORY as ARMY_VIEWS
from reason8.context.factory_state import IdleCheckpoint
from reason8.context.views_sql import MomentRows, table_of
from reason8.headless import tables as state_tables
from reason8.replays import tables as replay_tables

SQL_DIRECTORY = Path(__file__).parent / "sql"
#: Queries that run once the units' observations are made (`team_views_sql.run_queries`).
OBSERVED_QUERIES = (ARMY_VIEWS / "radar_error.sql", ARMY_VIEWS / "remembered.sql")
#: How long a lost structure is kept: five minutes. Its age is an input, so the network
#: weighs how recent it is; the window only bounds the rows.
LOST_FRAMES = 300 * 30
#: Extractors that upgrade one on a spot (the second tier) and their level.
UPGRADE_MARKS = ("moho", "mexp", "shockwave")
LEVEL_FIRST, LEVEL_UPGRADED = 1, 2
#: The kinds of mobile builders counted when idle: rezbots are the builders without
#: build options that can resurrect (`builders.OTHER_BUILDER`).
RESURRECTOR = "resurrector"
IDLE_KINDS = (builders.COMMANDER, builders.CONSTRUCTION, RESURRECTOR)
#: How many frames before a queue line the command that caused it may be: the queue of
#: a player's command comes in the command's frame (5,227 of 5,229 lines with a command
#: within 30 frames, in five saved games), and the queue of an AI's command in the next
#: one in the bot's own games. No line without a command had one 1 to 3 frames before
#: it in 20 saved games.
COMMAND_FRAMES = 1
#: How many frames after a unit's finished or given event the orders a factory gives it
#: may arrive without a command of the replay: in five saved games 882 came in the frame
#: of the event and 370 in the next one, none later.
ARRIVAL_FRAMES = 1
CMD_MOVE = 10
IDLE_SCALARS = (
    "idle_commanders",
    "idle_constructors",
    "idle_resurrectors",
    "idle_power_commanders",
    "idle_power_constructors",
    "idle_power_resurrectors",
    "builder_idle",
    "builder_idle_seconds",
)
STRUCTURE_FIELDS = ("unit_id", "type", "x", "z", "age")
#: The roles of the units a player loses and of what destroyed them: the classes of
#: `reason8.analysis.unit_classes`, with builders split into rezbots and the others, air
#: by what it does and anti-air towers apart. Of the facts by role a team knew at
#: players' factory orders, only its own losses and what destroyed them told more about
#: the role a player orders next than the network knew (200 validation games).
LOSS_ROLES = (
    "commander",
    "constructor",
    "rezbot",
    "factory",
    "tower",
    "antiair_tower",
    "structure",
    "air_fighter",
    "air_bomber",
    "air_gunship",
    "air_scout",
    "naval",
    "scout",
    "support",
    "antiair",
    "artillery",
    "raider",
    "assault",
    "other",
)
#: What destroyed a unit when the player did not see it in the `ATTACKER_SEEN_FRAMES`
#: before: artillery out of sight, or a unit that was gone.
UNSEEN_ROLE = "unseen"
LOSS_SHORT_FRAMES = 60 * 30
LOSS_LONG_FRAMES = 180 * 30
ATTACKER_SEEN_FRAMES = 10 * 30
#: How long before its end a hit by an enemy makes that enemy the destroyer of a unit the
#: game names none for, as the army's samples count losses.
HIT_BEFORE = 30 * 30
_LOSS_NAMES = {
    "lost_short": [(role, f"lost_{role}_1_min") for role in LOSS_ROLES],
    "lost_long": [(role, f"lost_{role}_3_min") for role in LOSS_ROLES],
    "lost_to_long": [(role, f"lost_to_{role}_3_min") for role in (*LOSS_ROLES, UNSEEN_ROLE)],
}
LOSS_NUMERIC = tuple(name for names in _LOSS_NAMES.values() for _, name in names)


def extractor_level(unit_def: str) -> int:
    return LEVEL_UPGRADED if any(mark in unit_def for mark in UPGRADE_MARKS) else LEVEL_FIRST


def load_memory_tables(
    connection: duckdb.DuckDBPyConnection,
    policy_dir: Path,
    split: str,
    match_ids: Sequence[int],
    destroyed: pl.DataFrame,
    hits: pl.DataFrame,
    vocabulary: Sequence[str],
    extractors: Sequence[str],
) -> None:
    """What the memory queries read besides the team views' tables: the games' coverage
    of sight, their `destroyed` units (``match_id``, ``unit_id``, ``frame``,
    ``reclaimed``, ``attacker``, ``by_team``), the `hits` on units (``match_id``,
    ``unit_id``, ``frame``, ``by``, ``by_team``, in the order of the games' tables), the
    levels of the extractor types and the settings."""
    variables = {
        "remember_mobile_frames": REMEMBER_MOBILE,
        "radar_error_frames": RADAR_ERROR_FRAMES,
        "lost_frames": LOST_FRAMES,
    }
    for name, value in variables.items():
        connection.execute(f"set variable {name} = {int(value)}::integer")
    connection.execute(f"set variable radar_error = {float(RADAR_ERROR)}::double")
    games = ", ".join(str(int(match_id)) for match_id in match_ids)
    coverage = policy_dir / "timelines" / "coverage" / f"{split}.parquet"
    connection.execute(
        "create or replace temp table coverage as select * "
        f"from read_parquet('{coverage}') where match_id in ({games})"
    )
    table_of(
        connection,
        "destroyed_units",
        destroyed.select(
            pl.col("match_id").cast(pl.Int64),
            pl.col("unit_id").cast(pl.Int32),
            pl.col("frame").cast(pl.Int32),
            pl.col("reclaimed").fill_null(False),
            pl.col("attacker").cast(pl.Int32),
            pl.col("by_team").cast(pl.Int32),
        ),
    )
    table_of(
        connection,
        "unit_hits",
        hits.select(
            pl.col("match_id").cast(pl.Int64),
            pl.col("unit_id").cast(pl.Int32),
            pl.col("frame").cast(pl.Int32),
            pl.col("by").cast(pl.Int32),
            pl.col("by_team").cast(pl.Int32),
        ).with_row_index("hit_order"),
    )
    extracting = set(extractors)
    levels = [
        (index, extractor_level(name))
        for index, name in enumerate(vocabulary)
        if name in extracting
    ]
    table_of(
        connection,
        "extractor_levels",
        pl.DataFrame(levels, schema={"type": pl.Int32, "level": pl.Int8}, orient="row"),
    )


def run_memory_queries(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute((SQL_DIRECTORY / "memories.sql").read_text())


@dataclass
class Memories:
    """What a team remembers at one moment: enemy structures and its own lost ones (each
    `STRUCTURE_FIELDS`), and the extractor level of every metal spot by its place."""

    remembered: dict[str, np.ndarray]
    lost: dict[str, np.ndarray]
    spot_levels: np.ndarray


class MemoryViews:
    """The memories of one game's moments from the tables `run_memory_queries` made."""

    def __init__(self, connection: duckdb.DuckDBPyConnection, match_id: int, spots: int) -> None:
        self.remembered = MomentRows(
            connection, "view_remembered_structures", STRUCTURE_FIELDS, "unit_id", match_id
        )
        self.lost = MomentRows(connection, "view_lost", STRUCTURE_FIELDS, "unit_id", match_id)
        self.levels = MomentRows(
            connection, "view_spot_levels", ("spot_index", "level"), "spot_index", match_id
        )
        self.spots = spots

    def at(self, frame: int, team: int) -> Memories:
        levels = np.zeros(self.spots, np.int8)
        found = self.levels.at(frame, team)
        levels[found["spot_index"]] = found["level"]
        return Memories(self.remembered.at(frame, team), self.lost.at(frame, team), levels)


def idle_builder_kinds(builder_types: pl.DataFrame, game: str) -> pl.DataFrame:
    """The mobile builder types of `game` counted when idle, by both their names, with
    their kind (`IDLE_KINDS`) and build power."""
    types = builder_types.filter(pl.col("game") == game).with_columns(
        pl.when(pl.col("builder_kind") == builders.OTHER_BUILDER)
        .then(pl.when(pl.col("can_resurrect")).then(pl.lit(RESURRECTOR)))
        .otherwise(pl.col("builder_kind"))
        .alias("kind")
    )
    types = types.filter(pl.col("kind").is_in(IDLE_KINDS))
    return (
        pl.concat(
            [
                types.select(pl.col(name).alias("unit_def"), "kind", "build_power")
                for name in ("unit_def", "builder_unit")
            ]
        )
        .unique("unit_def")
        .select("unit_def", "kind", pl.col("build_power").cast(pl.Float64))
    )


def idle_builders(
    connection: duckdb.DuckDBPyConnection,
    events: pl.DataFrame,
    queues: pl.DataFrame,
    commands: pl.DataFrame,
    kinds: pl.DataFrame,
    last_frame: int,
) -> pl.DataFrame:
    """The idle stretches (``idle_builders.sql``) of one game's mobile builders of
    `kinds` (`idle_builder_kinds`), from its state's `events` and `queues` in table order
    and the replay's `commands` to them (`builder_commands`), up to `last_frame`.
    ``ended_by_order`` says whether a command filling its queue ended it."""
    connection.execute(f"set variable last_frame = {int(last_frame)}::integer")
    connection.execute(f"set variable command_frames = {COMMAND_FRAMES}::integer")
    connection.execute(f"set variable arrival_frames = {ARRIVAL_FRAMES}::integer")
    table_of(
        connection,
        "game_events",
        events.select(
            pl.col("frame").cast(pl.Int32),
            pl.col("kind").cast(pl.String),
            pl.col("unit_id").cast(pl.Int32),
            pl.col("unit_def").cast(pl.String),
            pl.col("team").cast(pl.Int32),
        ).with_row_index("event_order"),
    )
    table_of(connection, "game_queues", _idle_queue_changes(queues))
    table_of(
        connection,
        "game_commands",
        commands.select(
            pl.col("frame").cast(pl.Int32), pl.col("unit_id").cast(pl.Int32), "has_move"
        ),
    )
    table_of(connection, "idle_builder_kinds", kinds)
    connection.execute((SQL_DIRECTORY / "idle_builders.sql").read_text())
    return (
        connection.sql("select * from idle_builders order by unit_id, from_frame")
        .pl()
        .cast(
            {"unit_id": pl.Int32, "team": pl.Int32, "from_frame": pl.Int32, "until_frame": pl.Int32}
        )
    )


def _idle_queue_changes(queues: pl.DataFrame) -> pl.DataFrame:
    # A drop lists only the orders it adds. A move left behind when the first
    # order finishes belongs to the old queue, even when it is now the only order.
    lengths = state_tables.queue_lengths(queues)
    first_added = pl.col("orders").list.first().struct.field("command")
    return queues.select(
        pl.col("frame").cast(pl.Int32),
        pl.col("unit_id").cast(pl.Int32),
        (lengths == 0).alias("empty"),
        ((first_added == CMD_MOVE).fill_null(False) & (lengths == 1)).alias("new_lone_move"),
    ).with_row_index("queue_order")


def builder_commands(
    source: replay_tables.Source, replay: str, builder_ids: pl.Series
) -> pl.DataFrame:
    """The frames (``frame``, ``unit_id``) at which the commands of `replay` in `source`
    (``COMMAND``, ``AICOMMAND`` and ``AICOMMANDS``, `builders.command_units`) reached
    each unit of `builder_ids`, with ``has_move`` true if any command that frame was a move.
    A missing replay would leave out every player command, so it is an error."""
    if replay not in source.stored:
        raise LookupError(f"{replay}: not in the replay tables, its builders' commands unknown")
    return (
        builders.command_units(
            source.scan(replay_tables.COMMANDS, [replay])
            .filter(pl.col("frame").is_not_null())
            .select(builders.COMMAND_COLUMNS),
            source.scan(replay_tables.SELECTIONS, [replay]),
        )
        .select("frame", pl.col("targets").alias("unit_id"), "command")
        .explode("unit_id")
        .filter(pl.col("unit_id").is_in(builder_ids.implode()))
        .group_by("frame", "unit_id")
        .agg((pl.col("command") == "MOVE").any().alias("has_move"))
        .sort("unit_id", "frame")
        .collect()
    )


def idle_scalars(connection: duckdb.DuckDBPyConnection, stretches: pl.DataFrame) -> pl.DataFrame:
    """`IDLE_SCALARS` of each row of the connection's ``sample_rows`` (with
    ``sample_index``) from a game's idle `stretches` (`idle_builders`), after the
    factories' tables of `reason8.policy.sample_scalars_sql`."""
    table_of(connection, "idle_builders", stretches)
    return connection.sql((SQL_DIRECTORY / "idle_scalars.sql").read_text()).pl()


def unit_roles(
    classes: pl.DataFrame,
    resurrectors: set[str],
    unit_types: Sequence[str],
    enemy_types: np.ndarray,
) -> pl.DataFrame:
    """The `LOSS_ROLES` of the `unit_types` (today's names) from their `classes`
    (`unit_classes.class_rows`: ``unit_def``, ``class``, ``detail``), as a player sees
    its own units and, through their disguises (`enemy_types`), the enemy's."""
    lookup = {
        name: _loss_role(kind, detail, name in resurrectors)
        for name, kind, detail in classes.select("unit_def", "class", "detail").iter_rows()
    }
    own = [lookup.get(name, "other") for name in unit_types]
    types = np.arange(len(unit_types), dtype=np.int32)
    return pl.DataFrame(
        {
            "type": np.concatenate([types, types]),
            "enemy": [False] * len(types) + [True] * len(types),
            "role": own + [own[apparent] for apparent in enemy_types.tolist()],
        }
    )


def _loss_role(kind: str, detail: str | None, resurrects: bool) -> str:
    match kind, detail:
        case unit_classes.BUILDER, _:
            return "rezbot" if resurrects else "constructor"
        case unit_classes.DEFENCE, "aa":
            return "antiair_tower"
        case unit_classes.DEFENCE, _:
            return "tower"
        case unit_classes.AIR, "fighter" | "bomber" | "gunship":
            return f"air_{detail}"
        case unit_classes.AIR, _:
            return "air_scout"
        case _ if kind in LOSS_ROLES:
            return kind
        case _:
            return "other"


def own_losses(connection: duckdb.DuckDBPyConnection, roles: pl.DataFrame) -> pl.DataFrame:
    """`LOSS_NUMERIC` of each row of the connection's ``sample_rows``, in their order,
    from the `unit_roles` of the game, after `reason8.policy.sample_scalars_sql`."""
    variables = {
        "short_frames": LOSS_SHORT_FRAMES,
        "long_frames": LOSS_LONG_FRAMES,
        "attacker_seen_frames": ATTACKER_SEEN_FRAMES,
        "hit_before_frames": HIT_BEFORE,
    }
    for name, value in variables.items():
        connection.execute(f"set variable {name} = {int(value)}::integer")
    connection.execute("set variable unseen_role = ?", [UNSEEN_ROLE])
    table_of(connection, "unit_roles", roles)
    found = connection.sql((SQL_DIRECTORY / "own_losses.sql").read_text()).pl()
    ((samples,),) = connection.execute("select count(*) from sample_rows").fetchall()
    losses = np.zeros((samples, len(LOSS_NUMERIC)), np.float32)
    column = {
        (kind, role): position
        for position, (kind, role) in enumerate(
            (kind, role) for kind, names in _LOSS_NAMES.items() for role, _ in names
        )
    }
    positions = np.array(
        [column[key] for key in zip(found["kind"], found["role"], strict=True)], np.int64
    )
    losses[found["sample_index"].to_numpy(), positions] = found["metal"].to_numpy()
    return pl.DataFrame(losses, schema=list(LOSS_NUMERIC))


def stay_checkpoints(
    stretches: pl.DataFrame,
    replay: str,
    builder_units: Mapping[str, str],
    *,
    start: int,
    interval: int,
    keep_one_in: int,
) -> list[IdleCheckpoint]:
    """The ``stay_idle`` checkpoints of a game's idle mobile builders (`idle_builders`):
    `start` frames after a builder goes idle and every `interval` frames after, while the
    player gives it no command in the next `interval` frames; one in `keep_one_in` of
    them, by a hash of the game, the unit and the frame. Their place is the builder's at
    the checkpoint, which the samples look up."""
    found = []
    for unit_id, team, unit_def, kind, from_frame, until_frame in stretches.select(
        "unit_id", "team", "unit_def", "builder_kind", "from_frame", "until_frame"
    ).iter_rows():
        frame = from_frame + start
        while frame + interval <= until_frame:
            if _kept(replay, unit_id, frame, keep_one_in):
                found.append(
                    IdleCheckpoint(
                        team=int(team),
                        unit_id=int(unit_id),
                        unit_def=str(unit_def),
                        builder_unit=builder_units.get(str(unit_def), str(unit_def)),
                        frame=int(frame),
                        x=0.0,
                        z=0.0,
                        builder_kind=str(kind),
                    )
                )
            frame += interval
    return found


def _kept(replay: str, unit_id: int, frame: int, keep_one_in: int) -> bool:
    digest = hashlib.blake2b(f"mobile|{replay}|{unit_id}|{frame}".encode(), digest_size=8)
    return int.from_bytes(digest.digest(), "little") % keep_one_in == 0
