"""Pack a replay without padding groups or splitting a selection across batches."""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import torch

from reason8.army.officer import CELL, COMMANDS, State, Targets, Timing
from reason8.army.officer_data import SQL


@dataclass(frozen=True, kw_only=True)
class Replay:
    starts: np.ndarray
    inputs: dict
    labels: dict

    def batches(self, device, decisions=2048):
        for start in range(0, len(self.starts) - 1, decisions):
            end = min(start + decisions, len(self.starts) - 1)
            rows = slice(self.starts[start], self.starts[end])
            groups = slice(start, end)
            inputs = {
                k: torch.as_tensor(v[rows if k in ("units", "group") else groups], device=device)
                for k, v in self.inputs.items()
            }
            inputs["group"] = inputs["group"] - start
            labels = {
                k: torch.as_tensor(
                    v[groups if k in ("timing", "command", "shift", "point") else rows],
                    device=device,
                )
                for k, v in self.labels.items()
            }
            yield State(**inputs), Targets(**labels)


def read_replay(path: Path, terrain, *, training=False) -> Replay:
    rows, columns = terrain["ground"].shape
    grid = pa.table(
        dict(
            idx=np.arange(rows * columns),
            ground=terrain["ground"].ravel(),
            region=terrain["regions"].ravel(),
        )
    )
    with duckdb.connect(config={"threads": 1, "memory_limit": "1GB"}) as db:
        db.register("terrain", grid)
        db.execute("set variable rows=?", [rows])
        db.execute("set variable columns=?", [columns])
        db.execute("set variable sample=?", [str(path)])
        db.execute("set variable ownership=?", [str(path.parent.parent / "ownership" / path.name)])
        table = db.sql((SQL / "routes.sql").read_text()).to_arrow_table()
    columns = {name: table[name].to_numpy() for name in table.column_names}
    return pack(columns, training=training)


def pack(c, *, training=False):
    frame = c["frame"]
    gesture = np.nan_to_num(c["gesture"], nan=-1)
    first = np.flatnonzero(
        np.r_[True, (np.diff(frame) != 0) | (np.diff(c["task"]) != 0) | (np.diff(gesture) != 0)]
    )
    starts = np.r_[first, len(frame)]
    count = np.diff(starts)
    group = np.repeat(np.arange(len(first)), count)

    def pair(x, z):
        return np.column_stack((c[x], c[z])).astype(np.float32)

    def mean(points):
        return np.add.reduceat(points, first, axis=0) / count[:, None].astype(np.float32)

    xy = pair("x", "z")
    center = mean(xy)
    goal = pair("gx", "gz")[first]
    hp = c["health_pct"].astype(np.float32)
    # Human replay packets carry no bot governor timestamps. Distinguish
    # unavailable delay from immediate dispatch when execution logs supply it.
    delay = c.get("governor_delay_frames", np.full(len(frame), np.nan))
    features = np.column_stack(
        (
            (xy - center[group]) / CELL,
            pair("dx", "dz") / 100,
            hp / 100,
            c["loss"] / 100,
            c["speed"] / 100,
            c["range"] / CELL,
            (pair("order_x", "order_z") - xy) / CELL,
            np.isfinite(c["order_x"]),
            _age(c["queue_age"]),
            (pair("fx", "fz") - xy) / CELL,
            c["friendly"] / 1000,
            c["hostile"] / 1000,
            c["reach"] / CELL,
            _age(c["sight_age"]),
            _age(c["radar_age"]),
            (pair("rx", "rz") - xy) / CELL,
            c["power"] / 100,
            c["connected"],
            c["ground"],
            c["route"],
            c["commander"] / 1000,
            c["factory"] / 1000,
            c["extractor_damage"] / 1000,
            _age(np.maximum(frame - c["issued"], 0)),
            np.nan_to_num(delay) / 30,
            np.isfinite(delay),
        )
    ).astype(np.float32)
    # Alternate point availability by assignment, never by its outcome.
    precise = ((c["task"][first] % 2 == 0) & training)[:, None]
    inputs = dict(
        units=np.nan_to_num(features),
        group=group,
        center=center / CELL,
        goal=goal / CELL,
        precise=precise,
    )

    issued = gesture[first] >= 0
    command = np.full(len(first), COMMANDS.index("OTHER"), dtype=np.int64)
    for index, name in enumerate(COMMANDS):
        command[c["command"][first] == name] = index
    command[~issued] = -1
    selected = c["selected"]
    points = pair("tx", "tz")
    known = np.isfinite(points).all(1) & selected
    n = np.add.reduceat(known.astype(np.int64), first)
    destination = np.add.reduceat(np.where(known[:, None], points, 0), first, axis=0) / np.maximum(
        n, 1
    )[:, None].astype(np.float32)
    destination[n == 0] = np.nan
    # Replays have no explicit release flag. A non-movement handoff is a
    # proxy for yield. A return to the assigned area is a resume.
    timing = np.full(len(first), Timing.KEEP, dtype=np.int64)
    timing[issued] = Timing.YIELD
    moving = issued & (command <= COMMANDS.index("FIGHT"))
    timing[moving] = Timing.REDIRECT
    closer = np.linalg.norm(destination - goal, axis=1) < np.linalg.norm(center - goal, axis=1)
    timing[moving & ((n < count) | ~closer)] = Timing.STEP
    timing[moving & (destination // CELL == goal // CELL).all(1)] = Timing.RESUME
    timing[moving & (n == 0)] = -1
    death = c["death"].astype(np.float32)
    timing[~issued & np.logical_or.reduceat(death > 0, first)] = -1
    labels = dict(
        timing=timing,
        command=command,
        shift=c["shift"][first].astype(bool),
        selected=selected,
        available=c["available"],
        point=(destination - center) / CELL,
        correction=(points - destination[group]) / CELL,
        movement=(pair("nx", "nz") - xy) / 100,
        damage=(hp - c["next_hp"]).astype(np.float32) / 100,
        death=death,
    )
    return Replay(starts=starts, inputs=inputs, labels=labels)


def _age(frames):
    return np.nan_to_num(np.log1p(frames / 30), nan=-1)
