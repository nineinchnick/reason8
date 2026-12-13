"""Pack previous-frame views and selected units for offline map training."""

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch

from tools.army_selection import KEY

GRID = 32
SCALE = 256  # Unit used for distances by the formation model.
CHANNELS = 11


def pair(table, prefix=""):
    return table.select(prefix + "x", prefix + "z").to_numpy().astype(np.float32)


def cells(points, scale):
    return np.floor(points / scale).clip(0, GRID - 1).astype(int)


def add_starts(grid, decisions, starts, scale):
    """Use only the friendly and public rows available before each MOVE."""
    home = np.zeros((len(decisions), 2), dtype=np.float32)
    teams = decisions["player_slot"].to_numpy()
    frames = decisions["frame"].to_numpy()
    for (team,), subset in starts.group_by("player_slot"):
        indices = np.flatnonzero(teams == team)
        if not len(indices):
            continue
        for kind, x, z, frame in subset.select("kind", "x", "z", "frame").iter_rows():
            active = indices[frames[indices] > frame]
            channel = {"own": 8, "ally": 9, "public": 10}[kind]
            column, row = cells(np.array([x, z]), scale)
            grid[active, channel, row, column] = 1
            if kind == "own":
                home[active] = [x, z]
    return home


def pack(table, visible, starts, dimensions):
    sizes = table["recipients"].to_numpy()
    first = np.flatnonzero(table.select(pl.struct(KEY).is_first_distinct()).to_series().to_numpy())
    decisions = table[first]
    counts = sizes[first]
    if not np.array_equal(np.diff(np.r_[first, len(table)]), counts):
        raise ValueError("Non-contiguous MOVE recipients")
    index = np.repeat(np.arange(len(first)), counts)
    scale = np.array(dimensions, dtype=np.float32) / GRID
    shapes = np.broadcast_to(scale, (len(first), 2)).copy()
    moments = ["player_slot", "frame"]
    views = pl.DataFrame({name: visible[name] for name in moments}).with_row_index()
    lookup = decisions.select(moments).join(
        views, on=moments, how="left", validate="m:1", maintain_order="left"
    )["index"]
    if lookup.null_count():
        raise ValueError("Missing battlefield view")
    grid = np.zeros((len(first), CHANNELS, GRID, GRID), dtype=np.uint8)
    grid[:, :6] = visible["grid"][lookup.to_numpy()]
    home = add_starts(grid, decisions, starts, scale)
    position = pair(table)
    history = pair(table, "history_")
    for channel, points in ((6, position), (7, history)):
        x, z = cells(points, scale).T
        histogram = np.bincount((index * GRID + z) * GRID + x, minlength=len(first) * GRID * GRID)
        grid[:, channel] = histogram.reshape(-1, GRID, GRID).clip(max=255)

    current = pair(table, "mean_")
    anchor = pair(table, "anchor_")
    movement = np.nan_to_num(pair(table, "movement_"))
    previous = pair(table, "center_")
    previous = np.where(np.isnan(previous), current, previous)

    def value(name):
        return table[name].cast(pl.Float32).fill_null(0).to_numpy()

    scalars = np.column_stack(
        [
            value("frame") / 36000,
            np.log1p(value("gap")) / 6,
            np.log1p(value("recipients")) / 4,
            np.log1p(value("previous_size")) / 4,
            value("shift"),
            value("formation"),
            np.log1p(value("orders")) / 5,
            value("repeat"),
            value("health") / 100,
            np.log1p(value("finished_age")) / 9,
            value("speed") / 100,
            value("range") / 500,
            np.log1p(value("metal")) / 7,
            np.log1p(value("elapsed")) / 6,
            table["elapsed"].is_null().to_numpy(),
        ]
    )
    relative = np.column_stack(
        [position - current, history - anchor, movement, history - position, previous - current]
    )
    features = np.column_stack([scalars, np.arcsinh(relative / SCALE)]).astype(np.float32)
    # The target and scores are separate from all observation channels.
    group = np.column_stack([shapes, anchor[first], current[first], home, previous[first]])
    target = pair(table, "target_")
    destination = np.add.reduceat(target.astype(np.float64), first, axis=0) / counts[:, None]
    return dict(
        grid=grid,
        group=group,
        counts=counts,
        features=features,
        offset=(history - anchor) / SCALE,
        destination=destination.astype(np.float32),
        target=target,
        history=history,
    )


@dataclass
class Dataset:
    arrays: dict
    counts: np.ndarray
    keys: pl.DataFrame

    def batches(self, size, rng=None):
        # Keep every recipient. Pad within a batch of similarly sized orders.
        sequence = np.arange(len(self.counts))
        if rng is not None:
            rng.shuffle(sequence)
        sequence = sequence[np.argsort(self.counts[sequence], kind="stable")]
        batches = [sequence[start : start + size] for start in range(0, len(sequence), size)]
        if rng is not None:
            rng.shuffle(batches)
        for indices in batches:
            device = self.arrays["grid"].device
            width = int(self.counts[indices].max())
            rows = torch.as_tensor(indices, device=device)
            slot = torch.arange(width, device=device)
            valid = slot[None, :] < self.arrays["counts"][rows, None]
            units = self.arrays["first"][rows, None] + slot[None, :]
            units = units.masked_fill(~valid, 0)
            batch = {key: self.arrays[key][rows] for key in ("grid", "group", "destination")}
            batch.update(
                {
                    key: self.arrays[key][units]
                    for key in ("features", "offset", "target", "history")
                }
            )
            yield batch, valid, units


def dataset(directory, root, split, device, pilot=False):
    games = (
        pl.read_parquet(directory / "games.parquet")
        .filter(pl.col("split") == split)
        .sort("match_id")
    )
    teams = pl.read_parquet(directory / "teams.parquet")
    starts = pl.read_parquet(root / "starts.parquet")
    chunks = []
    keys = []
    for match in games["match_id"][: 1 if pilot else None]:
        table = pl.read_parquet(root / "points" / f"{match}.parquet")
        sizes = teams.filter(pl.col("match_id") == match).select("map_x", "map_z").unique()
        if len(sizes) != 1:
            raise ValueError(f"Unknown dimensions for {match}")
        with np.load(root / "visibility" / f"{match}.npz") as visible:
            chunks.append(
                pack(table, visible, starts.filter(pl.col("match_id") == match), sizes.row(0))
            )
        keys.append(table.select(*KEY, "frame", "unit_id", "first", "changed", "disjoint", "gap"))
    counts = np.concatenate([chunk["counts"] for chunk in chunks])
    arrays = {
        name: torch.from_numpy(np.concatenate([chunk[name] for chunk in chunks])).to(device)
        for name in chunks[0]
    }
    arrays["first"] = arrays["counts"].cumsum(0) - arrays["counts"]
    return Dataset(arrays, counts, pl.concat(keys))
