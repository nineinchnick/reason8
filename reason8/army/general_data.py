"""Queries shared by general training and live input checks."""

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from reason8.analysis import unit_classes as classes
from reason8.analysis.army import NEAR_BASE
from reason8.context import views_sql
from reason8.context.army_views_sql import SQL_DIRECTORY as ARMY_VIEWS
from reason8.context.team_views_sql import SQL_DIRECTORY as TEAM_VIEWS
from reason8.game import maps, models, package, terrain, unitdefs
from reason8.game.unitdefs import build_task, game_unit_defs
from reason8.game.versions import current_unit_name
from reason8.replays.replay import GAME_SPEED

SQL = Path(__file__).parent / "sql" / "general"
SECOND = GAME_SPEED
#: Map units per cell: divides all three maps of the games (6144, 8192, 10240, 12288),
#: about one fight's area (threats within 800 units are one threat).
CELL = 1024
HORIZONS = (0, 30 * SECOND, 60 * SECOND, 120 * SECOND)
TICK = 30 * SECOND
LAST_MOMENT = 18 * 60 * SECOND
END = LAST_MOMENT + HORIZONS[-1]
MOMENT_KINDS = ("ping", "help", "threat", "big", "loss", "sighting", "arrival")
SETTINGS = {
    "cell": CELL,
    "tick_frames": TICK,
    "last_frame": LAST_MOMENT,
    "end_frame": END,
    "horizon_frames": HORIZONS[-1],
    "debounce_frames": 5 * SECOND,
    "snapshot_frames": 5 * SECOND,
    "arrival_frames": 15 * SECOND,
    "arrival_share": 0.15,
    "arrival_metal": 300,
    "big_metal": 2000,
    "loss_frames": 60 * SECOND,
    "damage_frames": 30 * SECOND,
    "event_frames": 90 * SECOND,
    "event_half_life_frames": 30 * SECOND,
}
#: The settings of the queries of `KNOWLEDGE_FILES` and `BIRTH_FILES`.
KNOWLEDGE_SETTINGS = {
    # a cell unseen this long or never is as unknown as it gets
    "unseen_frames": 5 * 60 * SECOND,
    # the enemy army "a moment ago": inside the 15-30 s it takes an army to cross a cell
    "past_frames": 20 * SECOND,
    "birth_frames": 60 * SECOND,
    # players' widgets and factory rally points set the queue within a second of birth
    "sent_frames": SECOND,
    # a point closer than this is the step out of the factory, not a destination
    "exit_distance": 500,
    # an enemy start is cleared as the throwaway finishing rule of the bot cleared it
    "clear_frames": 60 * SECOND,
    "clear_coverage": 0.9,
    "clear_reach": 350,
    "commander_reach": 1000,
}
FILES = (
    "01_timelines.sql",
    views_sql.SHARED_SQL / "lives.sql",
    "02_army.sql",
    "03_snapshots.sql",
    "04_events.sql",
    "05_moments.sql",
    views_sql.SHARED_SQL / "lives.sql",
    views_sql.SHARED_SQL / "enemy_sightings.sql",
    ARMY_VIEWS / "radar_error.sql",
    "06_cells.sql",
    "07_targets.sql",
)
#: What else the team knew (`08_knowledge.sql`), run after `FILES` over the tables
#: ``places``, ``coverage``, ``features``, ``reclaim``, ``queue_ends`` and ``resources``.
KNOWLEDGE_FILES = (
    views_sql.SHARED_SQL / "moving_states.sql",
    ARMY_VIEWS / "remembered.sql",
    TEAM_VIEWS / "features.sql",
    "08_knowledge.sql",
)
#: Where new units are sent at birth (`09_births.sql`), over ``queue_ends``.
BIRTH_FILES = ("09_births.sql",)
#: What the player answered at each moment (`10_answers.sql`), over ``queue_ends``.
ANSWER_FILES = ("10_answers.sql",)
#: The player's step and its answers: every 5 s, the human-like floor of our design.
STEP_FRAMES = 5 * SECOND
#: Settings of the steps and answers; the exported general reads none of them, so they
#: stay out of its manifest's `SETTINGS`.
ANSWER_SETTINGS = {
    # zero: ticks and events; `STEP_FRAMES`: the player decides at every step
    "step_frames": 0,
    # a unit at most this far from the last place of its queue is where it was sent; the
    # library reads the answer with the same distance (`ARRIVED_DISTANCE` in
    # ai/native/GeneralInputs.h), and tests/models/army_destinations.json holds both
    "arrived_distance": 300,
    # the bots' measure of a group order: the queue's last place moved this far
    "sent_distance": 150,
    # a send is the player's when a command of the replay reached the unit this many
    # frames before it or less (as many as 30 find the same sends), or when it is the
    # factory's order within `factory_frames` of the unit being finished; the engine
    # cycling a patrol, repeat or fight queue sends units with neither behind them
    "command_frames": 3,
    "factory_frames": 3 * SECOND,
    # a threat's size at a step: the enemy army in sight this near, as the army table's
    "threat_reach": NEAR_BASE,
}
#: The kinds of buildings told apart (`building_kind`).
BUILDING_KINDS = ("energy", "extractors", "production", "towers", "antiair")
#: A unit's class in the general: an aircraft that only fights aircraft is a fighter.
FIGHTER = "fighter"


def run_files(connection: duckdb.DuckDBPyConnection, files: Iterable[str | Path]) -> None:
    """Run the queries of `files` in order: names in `SQL`, or paths."""
    for file in files:
        path = file if isinstance(file, Path) else SQL / file
        try:
            connection.execute(path.read_text())
        except duckdb.Error as error:
            raise RuntimeError(f"{path.name}: {error}") from error


def start_spots(
    map_name: str, teams: pl.DataFrame, match_id: int, *, map_list: Path | None = None
) -> pl.DataFrame:
    """The map's recommended start spots for the game's two sides (ADR 0014), numbered
    over both sides: where a player knows the enemy may have started before seeing which
    spot each enemy took. `teams` holds the game's ``team`` and ``ally_team``."""
    team_size = int(teams.group_by("ally_team").len()["len"].max())
    metadata = maps.load_map_list(map_list).get(map_name)
    layout = (
        metadata.start_positions.layout_for(2, team_size)
        if metadata is not None and metadata.start_positions is not None
        else None
    )
    if layout is None:
        raise ValueError(
            f"{map_name}: the map list has no start spots for two sides of {team_size}; "
            "run reason8 maps fetch"
        )
    points = [(side, point) for side, found in enumerate(layout.sides) for point in found]
    return pl.DataFrame(
        {
            "match_id": [match_id] * len(points),
            "side": [side for side, _ in points],
            "spot": list(range(len(points))),
            "x": [point.x for _, point in points],
            "z": [point.z for _, point in points],
        },
        schema={
            "match_id": pl.Int64,
            "side": pl.Int16,
            "spot": pl.Int16,
            "x": pl.Float32,
            "z": pl.Float32,
        },
    )


def load_sight_entries(connection: duckdb.DuckDBPyConnection, visibility: pl.DataFrame) -> None:
    entries = visibility.filter("entered").select(
        "unit_id", "ally_team", (pl.col("sense") == "los").alias("in_sight"), "frame", "x", "z"
    )
    views_sql.table_of(connection, "sight_entries", entries)


def load_knowledge(
    connection: duckdb.DuckDBPyConnection,
    variables: dict,
    match_id: int,
    end_frame: int,
    army_queues: pl.DataFrame,
    resources: pl.DataFrame,
    submerged: pl.DataFrame,
) -> None:
    """The tables `KNOWLEDGE_FILES` read besides those of `FILES`: the timelines' places,
    coverage (its sight, and its radar as ``coverage_sonar`` where it has one: without,
    a structure under water is never seen gone), features and reclaiming
    (the files `variables` names), each unit's queue (`queue_ends` of the state table
    ``army_queues``), the teams' income (of the state table ``resources``) and the
    structures under water (`submerged_structures`)."""
    for table in ("places", "coverage"):
        connection.execute(
            f"create or replace temp table {table} as select * from read_parquet(?) "
            "where match_id = ? and frame <= ?",
            [variables[f"{table}_file"], match_id, end_frame],
        )
    columns = {row[0] for row in connection.execute("describe coverage").fetchall()}
    if "radar" in columns:
        connection.execute(
            "create or replace temp table coverage_sonar as "
            "select match_id, ally_team, frame, radar from coverage"
        )
    views_sql.table_of(connection, "submerged_structures", submerged)
    for table, order in (("features", "feature_order"), ("reclaim", "reclaim_order")):
        connection.execute(
            f"create or replace temp table {table} as "
            f"select * exclude (file_row_number), file_row_number as {order} "
            "from read_parquet(?, file_row_number = true) where match_id = ?",
            [variables[f"{table}_file"], match_id],
        )
    views_sql.table_of(connection, "queue_ends", queue_ends(army_queues))
    views_sql.table_of(
        connection,
        "resources",
        resources.select("frame", "team", "metal_income", "energy_income").filter(
            pl.col("frame") <= end_frame
        ),
    )


def general_kinds(
    unit_classes: pl.DataFrame, content_dir: Path, games: Iterable[str]
) -> pl.DataFrame:
    """What the general counts each unit type as (`unit_classes`: the army table's unit
    classes): its class, with fighters (`FIGHTER`) apart from other aircraft, its metal,
    whether it is an extractor, its kind of building (`building_kind`), its tech level,
    its weapons' reach and whether it is a tower whose weapon strikes the whole map
    (`classes.reaches_whole_map`), from the unit files of `games` (newest first, an
    older version only for the types the newer ones lack)."""
    names = unit_classes["unit_def"].to_list()
    found: dict[str, tuple[str | None, int, bool]] = {}
    for game in sorted(set(games), reverse=True):
        for name, unit in game_unit_defs(content_dir, game).items():
            building = building_kind(unit)
            map_weapon = building == "towers" and classes.reaches_whole_map(unit)
            found.setdefault(current_unit_name(name), (building, tech_level(unit), map_weapon))
        if set(names) <= found.keys():
            break
    missing = (None, 1, False)
    return unit_classes.select(
        "unit_def",
        pl.when((pl.col("class") == classes.AIR) & (pl.col("detail") == FIGHTER))
        .then(pl.lit(FIGHTER))
        .otherwise(pl.col("class"))
        .alias("class"),
        "metal",
        "extractor",
        pl.Series("building", [found.get(name, missing)[0] for name in names], pl.String),
        pl.Series("tech", [found.get(name, missing)[1] for name in names], pl.Int8),
        pl.col("range").fill_null(0.0),
        pl.Series("map_weapon", [found.get(name, missing)[2] for name in names], pl.Boolean),
    )


def structure_shapes(content_dir: Path, games: Iterable[str], names: Iterable[str]) -> pl.DataFrame:
    """The shapes (`models.Shape`) of the structures `names` from the models of `games`
    (newest first, an older version only for the types the newer ones lack): what tells
    whether one stands under water (`submerged_structures`)."""
    wanted = set(names)
    found: dict[str, models.Shape] = {}
    for game in sorted(set(games), reverse=True):
        units = {
            current_unit_name(name): unit
            for name, unit in game_unit_defs(content_dir, game).items()
        }
        # a type that moves in this version is no structure to look for in older ones
        wanted -= {name for name, unit in units.items() if not unit.is_static}
        missing = [units[name] for name in sorted(wanted & units.keys() - found.keys())]
        if missing:
            shapes = models.unit_shapes(content_dir, game, missing)
            found |= {current_unit_name(name): shape for name, shape in shapes.items()}
        # a structure of this version without an s3o model has no shape in older ones
        wanted -= {current_unit_name(unit.name) for unit in missing}
        if not wanted - found.keys():
            break
    names = sorted(found)
    return pl.DataFrame(
        {
            "unit_def": names,
            "radius": [found[name].radius for name in names],
            "middle": [found[name].middle for name in names],
            "waterline": [found[name].waterline for name in names],
        },
        schema={
            "unit_def": pl.String,
            "radius": pl.Float32,
            "middle": pl.Float32,
            "waterline": pl.Float32,
        },
    )


def submerged_structures(
    units: pl.DataFrame, shapes: pl.DataFrame, heights: np.ndarray
) -> pl.DataFrame:
    """The lives of the structures of `units` (the game's ``units`` timeline) that stand
    under water (`models.under_water`) on the map's `heights` (`terrain.map_heights`),
    by ``match_id``, ``unit_id`` and ``from_frame``. The engine shows such a structure
    only where the team's sonar covers it too, so it is seen gone only there."""
    structures = units.filter(~pl.col("moves")).join(shapes, on="unit_def")
    ground = _ground_height(heights, structures["x"].to_numpy(), structures["z"].to_numpy())
    rows = structures.select("match_id", "unit_id", "from_frame", "radius", "middle", "waterline")
    submerged = [
        models.under_water(models.Shape(radius, middle, waterline), float(height))
        for (radius, middle, waterline), height in zip(
            rows.select("radius", "middle", "waterline").iter_rows(), ground, strict=True
        )
    ]
    return rows.filter(pl.Series(submerged, dtype=pl.Boolean)).select(
        "match_id", "unit_id", "from_frame"
    )


def _ground_height(heights: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The ground's height at each place, as the engine reads the ground under a unit
    (`CGround::GetHeightReal`): each square of the height map is two triangles split
    along the diagonal from its corner on the right at the top to the one on the left at
    the bottom, and the height lies on the plane of the triangle holding the place. These
    are the map's heights as made, where the engine reads the ground as building has
    levelled it."""
    rows, columns = heights.shape
    column = np.clip(np.asarray(x, np.float64) / terrain.HEIGHT_SQUARE, 0, columns - 1)
    row = np.clip(np.asarray(z, np.float64) / terrain.HEIGHT_SQUARE, 0, rows - 1)
    left = np.minimum(column.astype(int), columns - 2)
    top = np.minimum(row.astype(int), rows - 2)
    across, down = column - left, row - top
    top_left, top_right = heights[top, left], heights[top, left + 1]
    bottom_left, bottom_right = heights[top + 1, left], heights[top + 1, left + 1]
    near_top_left = top_left + (top_right - top_left) * across + (bottom_left - top_left) * down
    near_bottom_right = (
        bottom_right
        + (bottom_left - bottom_right) * (1 - across)
        + (top_right - bottom_right) * (1 - down)
    )
    return np.where(across + down < 1, near_top_left, near_bottom_right)


def tech_level(unit) -> int:
    """The unit's tech level (``customparams.techlevel``), 1 when not given."""
    try:
        return int(float(unit.custom.get("techlevel", 1)))
    except TypeError, ValueError:
        return 1


def building_kind(unit) -> str | None:
    """`BUILDING_KINDS` by the task that builds the structure (`build_task`): energy,
    converters and storage; extractors; factories and construction turrets; weapons,
    as towers or anti-air. Players' raids hit fusions and factories more than
    extractors, so the three kinds of economy are apart. Radar, walls and mobile units
    have none."""
    task = build_task(unit)
    if task in ("energy", "convert", "store"):
        return "energy"
    if task == "mex":
        return "extractors"
    if task in ("factory", "nano"):
        return "production"
    if task == "defence" and classes.unit_class(unit)[0] == classes.DEFENCE:
        group = str(unit.custom.get("unitgroup") or "")
        return "antiair" if group == "aa" else "towers"
    return None


def unit_classes_json(kinds: pl.DataFrame) -> str:
    extra = [name for name in ("building", "tech", "range", "map_weapon") if name in kinds.columns]
    classes = {
        row["unit_def"]: {
            "class": row["class"],
            "metal": float(row["metal"] or 0.0),
            "extractor": bool(row["extractor"]),
            **{name: row[name] for name in extra},
        }
        for row in kinds.sort("unit_def").iter_rows(named=True)
    }
    return json.dumps(classes, indent=1) + "\n"


def unit_classes_sha256(kinds: pl.DataFrame) -> str:
    return hashlib.sha256(unit_classes_json(kinds).encode()).hexdigest()


#: Orders that put a place at the end of a unit's queue, and those that send a new unit
#: somewhere (MOVE, PATROL, FIGHT; ATTACK and AREA_ATTACK on the ground).
PLACE_COMMANDS = frozenset((10, 15, 16, 20, 21))
SEND_COMMANDS = frozenset((10, 15, 16))


def queue_ends(army_queues: pl.DataFrame) -> pl.DataFrame:
    """Each unit's order queue after every change of the state table ``army_queues``
    (``set`` replaces it, ``head`` replaces its first order, ``drop`` takes ``dropped``
    from its front and adds ``orders``), as the last place in it (``end_x``,
    ``end_z``) and the last place of a MOVE, PATROL or FIGHT (``sent_x``, ``sent_z``):
    null where the queue has none. One row per unit and frame, the last change of it."""
    rows = army_queues.with_row_index("row").sort("unit_id", "frame", "row")
    queues: dict[int, list] = {}
    found = {name: [] for name in ("end_x", "end_z", "sent_x", "sent_z")}
    for unit_id, change, dropped, orders in rows.select(
        "unit_id", pl.col("change").cast(pl.String), "dropped", "orders"
    ).iter_rows():
        before = queues.get(unit_id, [])
        if change == "set":
            queue = list(orders)
        elif change == "head":
            queue = list(orders) + before[1:]
        else:
            queue = before[dropped or 0 :] + list(orders)
        queues[unit_id] = queue
        end = _last_place(queue, PLACE_COMMANDS)
        sent = _last_place(queue, SEND_COMMANDS)
        found["end_x"].append(end[0])
        found["end_z"].append(end[1])
        found["sent_x"].append(sent[0])
        found["sent_z"].append(sent[1])
    return (
        rows.select("unit_id", "frame")
        .with_columns(pl.Series(name, values, pl.Float32) for name, values in found.items())
        .unique(["unit_id", "frame"], keep="last", maintain_order=True)
    )


def _last_place(queue: list, commands: frozenset) -> tuple[float | None, float | None]:
    for order in reversed(queue):
        params = order["params"] or []
        if order["command"] in commands and len(params) >= 3:
            return float(params[0]), float(params[2])
    return None, None


def cached_structure_shapes(
    path: Path, names: Iterable[str], *, content: Path, games: Iterable[str]
) -> pl.DataFrame:
    """`structure_shapes`, kept in `path` for the other builds of the same samples:
    reading the models of many game versions takes minutes."""
    versions = sorted(set(games))
    wanted = sorted(set(names))
    # the code that reads the shapes and the unit files, and each version's package index,
    # which names the content of the files read
    digest = hashlib.sha256()
    for module in (__file__, models.__file__, unitdefs.__file__, package.__file__):
        digest.update(Path(module).read_bytes())
    digest.update(json.dumps([versions, wanted]).encode())
    for version, index in sorted(package.game_packages(content, set(versions)).items()):
        digest.update(f"{version} {index.name} {index.stat().st_size}\n".encode())
    signature = digest.hexdigest()
    if path.exists():
        if pl.read_parquet_metadata(path).get("reason8.shapes") != signature:
            raise ValueError(f"{path}: structure shapes changed or unknown, use a fresh directory")
        return pl.read_parquet(path)
    shapes = structure_shapes(content, versions, wanted)
    path.parent.mkdir(parents=True, exist_ok=True)
    # builds of other games may write it at the same time: each writes all of it
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    shapes.write_parquet(temporary, metadata={"reason8.shapes": signature})
    temporary.replace(path)
    return shapes


def cached_general_kinds(
    path: Path, unit_classes: pl.DataFrame, *, content: Path, games: Iterable[str]
) -> pl.DataFrame:
    versions = sorted(set(games))
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(classes.__file__).read_bytes())  # the weapons' flags
    digest.update(json.dumps(versions).encode())
    digest.update(unit_classes.sort("unit_def").write_json().encode())
    signature = digest.hexdigest()
    if path.exists():
        if pl.read_parquet_metadata(path).get("reason8.kinds") != signature:
            raise ValueError(f"{path}: unit kinds changed or unknown, use a fresh directory")
        return pl.read_parquet(path)
    kinds = general_kinds(unit_classes, content, versions)
    path.parent.mkdir(parents=True, exist_ok=True)
    kinds.write_parquet(path, metadata={"reason8.kinds": signature})
    return kinds
