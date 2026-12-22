"""One reviewed assignment snapshot per decision frame. No lookahead to the next click."""

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import polars as pl

from reason8.analysis.unit_classes import AIR, NAVAL
from reason8.army import general_data, orders
from reason8.context import army, army_views_sql, table, views_sql
from reason8.context.army_loader import CLASS_INDEX, ArmyDataset
from reason8.headless.tables import expand_queues
from reason8.openings.dataset import split_of
from reason8.paths import data_dir, partitioned_path
from reason8.replays.codes import ENGINE_COMMANDS

HERE = Path(__file__).parent
PRIORITY = "UNIT_SET_TARGET"
QUEUE_COMMANDS = ("MOVE", "FIGHT", "PATROL", "ATTACK")
TARGET_COMMANDS = ("ATTACK", PRIORITY)
COMMANDS = (*QUEUE_COMMANDS, PRIORITY)
type Point = tuple[float, float]


@dataclass(frozen=True, kw_only=True)
class Assignment:
    match: int
    team: int
    frame: int
    objective: str | None
    area: Point | None
    members: tuple[str, ...]
    known_frame: int | None = None

    def __post_init__(self):
        if self.known_frame is None:
            return
        if type(self.known_frame) is not int or not 0 <= self.known_frame < self.frame:
            raise ValueError(
                f"Expected assignment evidence before frame {self.frame} in match {self.match}"
            )


@dataclass(frozen=True, kw_only=True)
class Unit:
    key: str
    role: int
    point: Point
    health: float
    queue: tuple[tuple[str, Point | None], ...] | None

    @property
    def id(self):
        return int(self.key.split("@")[0])


@dataclass(frozen=True, kw_only=True)
class Contact:
    id: int
    role: int
    point: Point
    sense: str
    age: int
    reach: float
    extractor: bool


@dataclass(frozen=True, kw_only=True)
class Scene:
    assignment: Assignment
    size: Point
    army: tuple[Unit, ...]
    contacts: tuple[Contact, ...]

    def __post_init__(self):
        a = self.assignment
        if not a.members or len(self.members) != len(a.members):
            raise ValueError(
                f"Expected distinct, ready owned lives at {a.match}/{a.team}/{a.frame}"
            )
        if any(
            u.role in (CLASS_INDEX[AIR], CLASS_INDEX[NAVAL]) and u.key in a.members
            for u in self.army
        ):
            raise ValueError(f"Expected ground members at {a.match}/{a.team}/{a.frame}")
        if a.area is not None and not _on_map(a.area, self.size):
            raise ValueError(f"Invalid assignment area at {a.match}/{a.team}/{a.frame}")

    @property
    def members(self):
        return {unit.id for unit in self.army if unit.key in self.assignment.members}


@dataclass(frozen=True, kw_only=True)
class Gesture:
    command: str
    shift: bool
    destinations: dict[int, Point | int]


@dataclass(frozen=True)
class Example:
    scene: Scene
    gestures: tuple[Gesture, ...]
    excluded: str | None = None


def read_game(assignments: list[Assignment]) -> list[Example]:
    scenes, packets = _read_game(assignments, with_orders=True)
    return [label(scene, packets[scene.assignment.frame]) for scene in scenes]


def read_scenes(assignments: list[Assignment]) -> list[Scene]:
    scenes, _ = _read_game(assignments, with_orders=False)
    return scenes


def _read_game(assignments: list[Assignment], *, with_orders: bool):
    first = assignments[0]
    match, team = first.match, first.team
    frames = [a.frame for a in assignments]
    if (
        any((a.match, a.team) != (match, team) for a in assignments)
        or frames != sorted(set(frames))
        or min(frames) < 1
    ):
        raise ValueError("Expected increasing decision frames for one player in one game")
    directory = army.dataset_dir()
    game = pl.read_parquet(directory / "games.parquet").filter(pl.col("match_id") == match)
    if len(game) != 1:
        raise ValueError(f"Expected one saved game for match {match}")
    replay, split, end = game.select("replay", "split", "until_frame").row(0)
    if split != split_of(match) or frames[-1] > end:
        raise ValueError(f"Bad split or frame outside match {match}")

    def state(name):
        return partitioned_path(data_dir() / table.STATE_AREA, f"{replay}.{name}.parquet")

    size = pl.read_parquet(state("game"), columns=["map_x", "map_z"]).row(0)
    dataset = ArmyDataset(directory, split, match_ids=[match])
    classes = pl.read_parquet(directory / "unit_classes.parquet")
    own = defaultdict(list)
    contacts = defaultdict(list)
    with views_sql.temporary_database(threads=2, memory_limit="2GB") as db:
        army_views_sql.load_games(db, dataset, [match])
        views_sql.table_of(
            db,
            "game_moments",
            pl.DataFrame(
                {
                    "match_id": [match] * len(frames),
                    "team": [team] * len(frames),
                    "state_frame": [f - 1 for f in frames],
                }
            ),
        )
        army_views_sql.run_queries(db)
        db.execute(general_data.MASK_REMEMBERED.read_text())
        db.register("classes", classes.to_arrow())
        db.read_parquet(str(state("army_queues"))).create_view("raw_queues")
        db.execute("set variable last_frame = ?", [frames[-1]])
        queues = expand_queues(db.sql((HERE / "queues.sql").read_text()).pl())
        db.register("queues", queues.to_arrow())
        for frame, key, role, x, z, health, queue in db.sql(
            (HERE / "inputs.sql").read_text()
        ).fetchall():
            own[frame].append(
                Unit(
                    key=key,
                    role=role,
                    point=(x, z),
                    health=health,
                    queue=None if queue is None else tuple(map(_queue_entry, queue)),
                )
            )
        for frame, uid, role, x, z, sense, age, reach, extractor in db.sql(
            (HERE / "contacts.sql").read_text()
        ).fetchall():
            contacts[frame].append(
                Contact(
                    id=uid,
                    role=role,
                    point=(x, z),
                    sense=sense,
                    age=age,
                    reach=reach,
                    extractor=extractor,
                )
            )
        packets = _orders(db, match, team, replay, frames[-1], classes) if with_orders else None
    scenes = [
        Scene(assignment=a, size=size, army=tuple(own[a.frame]), contacts=tuple(contacts[a.frame]))
        for a in assignments
    ]
    return scenes, packets


def _orders(db, match, team, replay, last_frame, classes):
    raw = orders.replay_commands(data_dir() / "tables", replay, last_frame)
    packets = defaultdict(list)
    # Keep non-army recipients too so a mixed gesture cannot look like a raid order.
    issued = orders.player_orders(raw, db.sql("from units").pl(), classes["unit_def"].to_list())
    issued = issued.filter(pl.col("player_slot") == team).with_columns(match_id=pl.lit(match))
    moves = orders.move_targets(issued).select("seq", "x", "z").unique()
    issued = (
        issued.join(raw.select("seq", "targets"), on="seq")
        .join(moves, on="seq", how="left")
        .sort("gesture_seq", "seq")
    )
    for p in issued.iter_rows(named=True):
        packets[p["frame"]].append(p)
    return packets


def label(scene: Scene, packets: list[dict]) -> Example:
    gestures = []
    visible = {c.id for c in scene.contacts if c.sense == "sight"}
    for _, group in groupby(packets, key=lambda p: p["gesture_seq"]):
        rows = list(group)
        selected = {uid for p in rows for uid in p["targets"]}
        if selected.isdisjoint(scene.members):
            continue
        if not selected <= scene.members:
            return Example(scene, (), "mixed selection")
        destinations = {}
        for p in rows:
            command = p["command"]
            params = p["params"]
            if p["inserted"] or command not in COMMANDS:
                return Example(scene, (), "unsupported command")
            if command in TARGET_COMMANDS:
                if len(params) != 1 or params[0] not in visible:
                    return Example(scene, (), "no visible target")
                destination = int(params[0])
            else:
                if command == "MOVE" and p["x"] is not None:
                    destination = (p["x"], p["z"])
                elif command != "MOVE" and len(params) == 3:
                    destination = (params[0], params[2])
                else:
                    return Example(scene, (), "ambiguous destination")
                if not _on_map(destination, scene.size):
                    return Example(scene, (), "outside map")
            for uid in p["targets"]:
                if uid in destinations:
                    return Example(scene, (), "repeated recipient")
                destinations[uid] = destination
        gestures.append(
            Gesture(command=rows[0]["command"], shift=rows[0]["shift"], destinations=destinations)
        )
    return Example(scene, tuple(gestures))


def _on_map(point, size):
    return len(point) == 2 and all(0 <= p <= s for p, s in zip(point, size, strict=True))


def _queue_entry(entry):
    command = ENGINE_COMMANDS.get(entry["command"], "other")
    params = entry["params"]
    if command in QUEUE_COMMANDS and len(params) >= 3 and all(map(math.isfinite, params[:3])):
        return command, (params[0], params[2])
    return command, None
