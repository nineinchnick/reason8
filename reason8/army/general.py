"""The army's general: a slow network that says how much of a player's army each area of
the map should hold, above the networks that give single orders.

Its examples come from ``tools/army_general_data.py`` (one directory per game: moments,
cells, targets, starts, enemy starts). `pack` turns a split's games into arrays: every
moment's cells as a sparse list of (channel, cell, value), the player's map (`STATIC`)
once per player, and for each placed class its metal and the shares of that metal per
cell then (`HORIZONS` 0) and later, as a sparse list too. Maps are placed on a `SIDE` x
`SIDE` grid of cells, flipped so that the player's start is in the low corner; cells off
the map are masked.

`General` reads the cells and answers, for each class, a share per cell for each later
horizon: where that class's metal stands. A class the player has none of at a moment is
left out of the loss. It is scored by the earth mover's distance (`earth_movers`): how
far, in map units, the predicted metal has to move on average to stand where it stood;
the whole army's shares are the classes' weighed by their metal (`army_shares`).
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from polars import col
from scipy.optimize import linear_sum_assignment
from torch import nn

from reason8.army.general_data import BUILDING_KINDS, STEP_FRAMES
from reason8.game import terrain

CELL = 1024
SIDE = 12
CELLS = SIDE * SIDE
SECOND = 30
#: Horizons of the targets in frames; the first is the army where it stands.
HORIZONS = (0, 30 * SECOND, 60 * SECOND, 120 * SECOND)
MOMENT_KINDS = ("ping", "help", "threat", "big", "loss", "sighting", "arrival")
#: What the general's learned pings predict per cell (`11_ping_targets.sql`).
PING_KINDS = ("need_help", "enemy_weak", "enemy_coming")
#: The label of each kind on the map, which the library compares with its own.
PING_LABELS = ("Bot: Need help", "Bot: Enemy weak here", "Bot: Enemy coming")
EVENT_CHANNELS = tuple(
    f"event_{kind}"
    for kind in ("ping", "help", "threat", "ally_threat", "big", "loss", "sighting", "arrival")
)
#: The classes counted in army inputs and aggregate scores: every class of
#: `reason8.analysis.unit_classes.ARMY` but scouts, which are kept apart.
CLASSES = ("raider", "assault", "artillery", "antiair", "support", "air", "fighter", "naval")
PLACED_CLASSES = (*CLASSES, "scout")
#: The player's, its allies' and the enemy's army per class (the enemy's in sight).
OWN_CLASSES = tuple(f"own_{name}" for name in CLASSES)
ALLY_CLASSES = tuple(f"ally_{name}" for name in CLASSES)
ENEMY_CLASSES = tuple(f"enemy_{name}" for name in CLASSES)
CLASS_CHANNELS = (*OWN_CLASSES, *ALLY_CLASSES, *ENEMY_CLASSES)
METAL_CHANNELS = (
    "own_army",
    "own_scouts",
    "ally_army",
    "ally_structures",
    "enemy_army",
    "enemy_structures",
    "lost_metal",
    "own_structures",
)
COUNT_CHANNELS = (
    "ally_extractors",
    "damaged",
    "enemy_radar",
    "enemy_players",
    "own_builders",
    "own_commander",
    "own_extractors",
)
#: What else the team knew (`reason8/army/sql/general/08_knowledge.sql`), in groups that
#: training can leave out (`INPUT_GROUPS`).
STRUCTURE_CHANNELS = (
    *(
        f"{side}_buildings_{kind}"
        for side in ("own", "ally", "enemy_seen", "enemy_remembered")
        for kind in BUILDING_KINDS
    ),
    "enemy_remembered_blips",
)
SIGHT_CHANNELS = ("in_sight", "unseen_age")
MEMORY_CHANNELS = (
    "enemy_remembered_army",
    "enemy_remembered_age",
    "enemy_army_before",
    "enemy_commanders",
)
HEADING_CHANNELS = ("own_heading",)
HEALTH_CHANNELS = (
    "own_army_damage",
    "enemy_army_damage",
    "own_army_tech2",
    "enemy_army_tech2",
    "enemy_tower_reach",
    "enemy_antiair_reach",
)
WRECK_CHANNELS = ("wreck_metal",)
STARTS_CHANNELS = ("enemy_starts_uncleared",)
#: The reach of enemy towers apart from Juno and strategic missiles, which strike the
#: whole map, and of those: `enemy_tower_reach` holds both, as generals trained
#: before read it.
REACH_CHANNELS = ("enemy_local_tower_reach", "enemy_map_weapon_reach")
ECONOMY = (
    "own_metal_income",
    "own_energy_income",
    "team_metal_income",
    "team_energy_income",
    "largest_enemy_army",
)
#: The map's ground per cell (`reason8.game.terrain`).
TERRAIN = ("height", "water", "passable")
INPUT_GROUPS = {
    "structures": STRUCTURE_CHANNELS,
    "sight": SIGHT_CHANNELS,
    "memory": MEMORY_CHANNELS,
    "heading": HEADING_CHANNELS,
    "health": HEALTH_CHANNELS,
    "wrecks": WRECK_CHANNELS,
    "starts": STARTS_CHANNELS,
    "reach": REACH_CHANNELS,
    "tower_reach": ("enemy_tower_reach",),
    "economy": ECONOMY,
    "terrain": TERRAIN,
}
KNOWLEDGE_CHANNELS = (
    *STRUCTURE_CHANNELS,
    *SIGHT_CHANNELS,
    *MEMORY_CHANNELS,
    *HEADING_CHANNELS,
    *HEALTH_CHANNELS,
    *WRECK_CHANNELS,
    *STARTS_CHANNELS,
    *REACH_CHANNELS,
)
#: The player's own army where it stands now, and what tells where it is: hidden in part
#: of the training examples.
OWN_ARMY = (
    "own_army",
    "own_share",
    *OWN_CLASSES,
    "own_heading",
    "own_army_damage",
    "own_army_tech2",
)
CELL_CHANNELS = (
    *METAL_CHANNELS,
    *COUNT_CHANNELS,
    "own_share",
    *EVENT_CHANNELS,
    *CLASS_CHANNELS,
    *KNOWLEDGE_CHANNELS,
)
#: The cell channels of metal, read as the logarithm of hundreds of metal; those of
#: counts as the logarithm of the count; the others as they are.
LOG_METAL_CHANNELS = (
    *METAL_CHANNELS,
    *CLASS_CHANNELS,
    *(name for name in STRUCTURE_CHANNELS if name != "enemy_remembered_blips"),
    "enemy_remembered_army",
    "enemy_army_before",
    "own_heading",
    "own_army_tech2",
    "enemy_army_tech2",
    "enemy_tower_reach",
    "enemy_antiair_reach",
    *REACH_CHANNELS,
    "wreck_metal",
)
LOG_COUNT_CHANNELS = (*COUNT_CHANNELS, "enemy_remembered_blips")
STATIC = (
    "on_map",
    "x",
    "z",
    "front",
    "own_start",
    "ally_starts",
    "across_start",
    "enemy_starts",
    "metal_spots",
    *TERRAIN,
)
GLOBAL = (
    "minute",
    "army_metal",
    "army_units",
    "scout_metal",
    "tick",
    *MOMENT_KINDS,
    "hidden",
    *ECONOMY,
)
CHANNELS = (*CELL_CHANNELS, *STATIC, *GLOBAL)
#: The inputs of the general before `KNOWLEDGE_CHANNELS`, `TERRAIN` and `ECONOMY`.
BASE_CHANNELS = tuple(
    name for name in CHANNELS if not any(name in group for group in INPUT_GROUPS.values())
)
#: The slot of a class's births that have no destination, after the cells.
UNSENT = CELLS
#: The cell of a target the player did not have.
NO_PLAN = -1
#: The share of its army a player sends anew in a step that counts as new orders.
REORDER = 0.05
#: A player's army moved when this share of its metal stands elsewhere later.
MOVED = 0.10


def mirrored(map_name: str, x: np.ndarray, z: np.ndarray, size: tuple[int, int]):
    """A start's counterpart across the front: the maps' layouts match after a reflection
    over their midline (z on All That Glitters, x on Rosetta, the diagonal on Isthmus)."""
    width, height = size
    if map_name.startswith("All That Glitters"):
        return x, height - z
    if map_name.startswith("Rosetta"):
        return width - x, z
    if map_name.startswith("Supreme Isthmus"):
        return z, x
    raise ValueError(f"No front known for {map_name}")


def across_front(
    map_name: str, starts: pl.DataFrame, enemy_starts: pl.DataFrame, size: tuple[int, int]
) -> dict[int, int]:
    """Each team's opponent across the front: of its ally team's enemy starts (the map's
    spots on the other side, `enemy_starts`), the one nearest to the team's mirrored
    start, paired one to one within the ally team. A team gets the spot's number."""
    pairs = {}
    for (ally_team,), own in starts.partition_by("ally_team", as_dict=True).items():
        spots = enemy_starts.filter(col("ally_team") == ally_team)
        if spots.is_empty():
            continue
        mirror_x, mirror_z = mirrored(map_name, own["x"].to_numpy(), own["z"].to_numpy(), size)
        cost = (mirror_x[:, None] - spots["x"].to_numpy()[None]) ** 2 + (
            mirror_z[:, None] - spots["z"].to_numpy()[None]
        ) ** 2
        rows, columns = linear_sum_assignment(cost)
        for row, column in zip(rows, columns, strict=True):
            pairs[int(own["team"][int(row)])] = int(spots["spot"][int(column)])
    return pairs


def army_shares(class_shares: torch.Tensor, class_metal: torch.Tensor) -> torch.Tensor:
    """The whole army's shares per cell from its classes' (batch x classes x ... x cells),
    each weighed by the class's metal (batch x classes)."""
    class_metal = class_metal[:, : len(CLASSES)]
    class_shares = class_shares[:, : len(CLASSES)]
    weights = class_metal / class_metal.sum(1, keepdim=True).clamp_min(1e-6)
    return (class_shares * weights.view(*weights.shape, *([1] * (class_shares.dim() - 2)))).sum(1)


@dataclass(kw_only=True)
class Packed:
    """A split's moments as arrays (module docs). `offsets` index the sparse cells of each
    moment; `player` gives each moment's row of `static`. `class_metal` holds each
    class's metal at the moment and `target_offsets` index the sparse shares of it per
    class, horizon and cell (`target_class`, `target_horizon`, `target_cell`,
    `target_value`). `birth_metal` holds each class's metal born in the minute after the
    moment, and `birth_offsets` index the sparse shares of it per class and cell where
    it was sent at birth (`UNSENT` for none: `birth_class`, `birth_cell`,
    `birth_value`).

    Where the moments are the player's steps (``--steps``), they hold what the player
    ordered in the step after each, from what it knew at the moment: `answer_sent` the
    share of the army's metal it sent anew (NaN for none: packed from ticks, a player's
    last step, or no army), `answer_plans` the cells of the main and the second target
    at the step's end (`NO_PLAN` for none) and `answer_plan_shares` their shares of the
    army, `answer_plan_point` the main target's place in map units, flipped as the cells
    are, and `destination_offsets` index the shares of each class's metal per cell it
    is headed for then (`destination_class`, `destination_cell`,
    `destination_value`)."""

    moments: pl.DataFrame
    offsets: np.ndarray
    channel: np.ndarray
    cell: np.ndarray
    value: np.ndarray
    static: np.ndarray
    player: np.ndarray
    globals: np.ndarray
    class_metal: np.ndarray
    target_offsets: np.ndarray
    target_class: np.ndarray
    target_horizon: np.ndarray
    target_cell: np.ndarray
    target_value: np.ndarray
    birth_metal: np.ndarray
    birth_offsets: np.ndarray
    birth_class: np.ndarray
    birth_cell: np.ndarray
    birth_value: np.ndarray
    answer_sent: np.ndarray
    answer_plans: np.ndarray
    answer_plan_shares: np.ndarray
    answer_plan_point: np.ndarray
    destination_offsets: np.ndarray
    destination_class: np.ndarray
    destination_cell: np.ndarray
    destination_value: np.ndarray
    ping_offsets: np.ndarray
    ping_kind: np.ndarray
    ping_cell: np.ndarray
    unit_classes_sha256: str = ""

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.moments.write_parquet(path / "moments.parquet")
        arrays = {name: getattr(self, name) for name in self.__dataclass_fields__}
        del arrays["moments"]
        # one file an array, which `load` maps instead of reading: a split of a few
        # thousand whole games is larger than the memory left beside other jobs
        (path / "arrays").mkdir(exist_ok=True)
        for name, values in arrays.items():
            np.save(path / "arrays" / f"{name}.npy", values)

    @classmethod
    def load(cls, path: Path) -> Packed:
        """A packed split; its arrays mapped from their files (read-only) where it has one
        file an array, read whole from ``arrays.npz`` where it was packed before."""
        names = [name for name in cls.__dataclass_fields__ if name != "moments"]
        if (path / "arrays").is_dir():
            files = {name: path / "arrays" / f"{name}.npy" for name in names}
            loaded = {
                name: np.load(file, mmap_mode="r") for name, file in files.items() if file.exists()
            }
        else:
            with np.load(path / "arrays.npz") as found:
                loaded = {name: found[name] for name in names if name in found}
        if (
            loaded["static"].shape[1:] != (len(STATIC), CELLS)
            or loaded["globals"].shape[1:] != (len(GLOBAL),)
            or loaded["class_metal"].shape[1:] not in ((len(CLASSES),), (len(PLACED_CLASSES),))
        ):
            raise ValueError(f"{path}: incompatible inputs or army classes, repack the split")
        found_hash = loaded.get("unit_classes_sha256")
        loaded["unit_classes_sha256"] = (
            "" if found_hash is None else str(np.asarray(found_hash).item())
        )
        if "birth_metal" not in loaded:
            # packed before births were kept
            loaded["birth_metal"] = np.zeros_like(loaded["class_metal"])
            loaded["birth_offsets"] = np.zeros(len(loaded["offsets"]), np.int64)
            loaded["birth_class"] = np.zeros(0, np.int8)
            loaded["birth_cell"] = np.zeros(0, np.int16)
            loaded["birth_value"] = np.zeros(0, np.float16)
        if "answer_sent" not in loaded:
            # packed before the player's steps were kept
            loaded.update(_no_answers(len(loaded["class_metal"])))
            loaded["destination_offsets"] = np.zeros(len(loaded["offsets"]), np.int64)
            del loaded["destination_counts"]
        if "ping_offsets" not in loaded:
            # packed before learned ping targets were kept
            loaded["ping_offsets"] = np.zeros(len(loaded["offsets"]), np.int64)
            loaded["ping_kind"] = np.zeros(0, np.int8)
            loaded["ping_cell"] = np.zeros(0, np.int16)
        return cls(moments=pl.read_parquet(path / "moments.parquet"), **loaded)


def pack(
    directory: Path,
    matches: list[int],
    metal_spots: pl.DataFrame,
    *,
    placed_classes: int = len(CLASSES),
    unit_classes_sha256: str = "",
    last_losing_minute: float | None = None,
) -> Packed:
    """The games `matches` of a split's directory of examples as one `Packed`. With
    `last_losing_minute`, the moments of sides that did not win end at that minute."""
    if placed_classes not in (len(CLASSES), len(PLACED_CLASSES)):
        raise ValueError(f"Expected {len(CLASSES)} or {len(PLACED_CLASSES)} placed classes")
    parts = [
        part
        for match in matches
        if (
            part := _pack_game(
                directory / str(match), metal_spots, placed_classes, last_losing_minute
            )
        )
        is not None
    ]
    moments = pl.concat([part.pop("moments") for part in parts])
    player_base = np.cumsum([0] + [len(part["static"]) for part in parts])[:-1]

    def joined(name: str) -> np.ndarray:
        """The games' arrays of `name` as one, each game's let go as it is copied, so
        that the split is held about once and not twice."""
        return np.concatenate([part.pop(name) for part in parts])

    return Packed(
        moments=moments,
        unit_classes_sha256=unit_classes_sha256,
        offsets=_offsets(joined("counts")),
        channel=joined("channel"),
        cell=joined("cell"),
        value=joined("value"),
        static=joined("static"),
        player=np.concatenate(
            [part.pop("player") + base for part, base in zip(parts, player_base, strict=True)]
        ),
        globals=joined("globals"),
        class_metal=joined("class_metal"),
        target_offsets=_offsets(joined("target_counts")),
        target_class=joined("target_class"),
        target_horizon=joined("target_horizon"),
        target_cell=joined("target_cell"),
        target_value=joined("target_value"),
        birth_metal=joined("birth_metal"),
        birth_offsets=_offsets(joined("birth_counts")),
        birth_class=joined("birth_class"),
        birth_cell=joined("birth_cell"),
        birth_value=joined("birth_value"),
        answer_sent=joined("answer_sent"),
        answer_plans=joined("answer_plans"),
        answer_plan_shares=joined("answer_plan_shares"),
        answer_plan_point=joined("answer_plan_point"),
        destination_offsets=_offsets(joined("destination_counts")),
        destination_class=joined("destination_class"),
        destination_cell=joined("destination_cell"),
        destination_value=joined("destination_value"),
        ping_offsets=_offsets(joined("ping_counts")),
        ping_kind=joined("ping_kind"),
        ping_cell=joined("ping_cell"),
    )


#: The arrays of `Packed` made from each game's counts of entries.
_COUNTED = {
    "offsets": "counts",
    "target_offsets": "target_counts",
    "birth_offsets": "birth_counts",
    "destination_offsets": "destination_counts",
    "ping_offsets": "ping_counts",
}


def pack_to(
    path: Path,
    directory: Path,
    matches: list[int],
    metal_spots: pl.DataFrame,
    *,
    placed_classes: int = len(CLASSES),
    unit_classes_sha256: str = "",
    last_losing_minute: float | None = None,
) -> int:
    """`pack` written straight to `path` as `Packed.save` writes it, holding one game at
    a time in memory: each game is packed into a file of its own, then the games' files
    fill each array in turn. Returns the number of games packed."""
    if placed_classes not in (len(CLASSES), len(PLACED_CLASSES)):
        raise ValueError(f"Expected {len(CLASSES)} or {len(PLACED_CLASSES)} placed classes")
    pieces = path / "pieces"
    pieces.mkdir(parents=True, exist_ok=True)
    moments, lengths = [], []
    for match in matches:
        part = _pack_game(directory / str(match), metal_spots, placed_classes, last_losing_minute)
        if part is None:
            continue
        moments.append(part.pop("moments"))
        lengths.append({name: len(values) for name, values in part.items()})
        np.savez_compressed(pieces / f"{len(lengths) - 1}.npz", **part)
    if not lengths:
        raise ValueError(f"No moments in the games of {directory}")
    pl.concat(moments).write_parquet(path / "moments.parquet")
    (path / "arrays").mkdir(exist_ok=True)
    np.save(path / "arrays" / "unit_classes_sha256.npy", np.array(unit_classes_sha256))
    with np.load(pieces / "0.npz") as first:
        kinds = {name: (first[name].dtype, first[name].shape[1:]) for name in first.files}
    player_base = np.cumsum([0] + [length["static"] for length in lengths])[:-1]
    for field in Packed.__dataclass_fields__:
        if field in ("moments", "unit_classes_sha256"):
            continue
        name = _COUNTED.get(field, field)
        if field in _COUNTED:
            counts = np.concatenate(
                [_piece(pieces / f"{index}.npz", name) for index in range(len(lengths))]
            )
            np.save(path / "arrays" / f"{field}.npy", _offsets(counts))
            continue
        dtype, shape = kinds[name]
        if field == "player":
            dtype = np.dtype(np.int64)
        total = sum(length[name] for length in lengths)
        filled = np.lib.format.open_memmap(
            path / "arrays" / f"{field}.npy", mode="w+", dtype=dtype, shape=(total, *shape)
        )
        start = 0
        for index, length in enumerate(lengths):
            values = _piece(pieces / f"{index}.npz", name)
            if field == "player":
                values = values.astype(np.int64) + player_base[index]
            filled[start : start + length[name]] = values
            start += length[name]
        filled.flush()
        del filled
    for piece in pieces.glob("*.npz"):
        piece.unlink()
    pieces.rmdir()
    return len(lengths)


def _piece(path: Path, name: str) -> np.ndarray:
    with np.load(path) as piece:
        return piece[name]


def _offsets(counts: np.ndarray) -> np.ndarray:
    offsets = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=offsets[1:])
    return offsets


def _pack_game(
    directory: Path,
    metal_spots: pl.DataFrame,
    placed_classes: int,
    last_losing_minute: float | None = None,
) -> dict | None:
    moments = pl.read_parquet(directory / "moments.parquet").sort("team", "frame")
    if last_losing_minute is not None:
        moments = moments.filter(col("won") | (col("frame") <= last_losing_minute * 60 * SECOND))
    if moments.is_empty():
        return None
    starts = pl.read_parquet(directory / "starts.parquet")
    enemy_starts = pl.read_parquet(directory / "enemy_starts.parquet")
    map_name = moments["map"][0]
    columns, rows = int(moments["columns"][0]), int(moments["rows"][0])
    size = (columns * CELL, rows * CELL)
    across = across_front(map_name, starts, enemy_starts, size)
    teams = sorted(moments["team"].unique().to_list())
    team_row = {team: index for index, team in enumerate(teams)}
    spots = metal_spots.filter(col("map") == map_name)
    flips = {}
    static = np.zeros((len(teams), len(STATIC), CELLS), np.float16)
    ground = terrain.cell_terrain(map_name, CELL)
    by_team = {row["team"]: row for row in starts.iter_rows(named=True)}
    for team in teams:
        own = by_team.get(team)
        flip_x = own is not None and own["x"] > size[0] / 2
        flip_z = own is not None and own["z"] > size[1] / 2
        flips[team] = (flip_x, flip_z)
        static[team_row[team]] = _static(
            own,
            starts,
            enemy_starts,
            across.get(team),
            spots,
            columns,
            rows,
            flips[team],
            ground,
        )
    moments = moments.with_row_index("moment")
    index = moments.select("moment", "team", "frame")

    def canonical(frame: pl.DataFrame) -> np.ndarray:
        flip = frame["team"].map_elements(lambda team: flips[team][0], pl.Boolean).to_numpy()
        flip_z = frame["team"].map_elements(lambda team: flips[team][1], pl.Boolean).to_numpy()
        cx = frame["cx"].to_numpy()
        cz = frame["cz"].to_numpy()
        cx = np.where(flip, columns - 1 - cx, cx)
        cz = np.where(flip_z, rows - 1 - cz, cz)
        return (cz * SIDE + cx).astype(np.int16)

    cells = pl.read_parquet(directory / "cells.parquet")
    if (directory / "knowledge.parquet").exists():
        cells = pl.concat([cells, pl.read_parquet(directory / "knowledge.parquet")])
    cells = cells.join(index, on=["team", "frame"])
    cells = cells.join(moments.select("moment", col("metal").alias("army")), on="moment")
    share = cells.filter(col("name") == "own_army").with_columns(
        name=pl.lit("own_share"), value=(col("value") / col("army")).cast(pl.Float32)
    )
    cells = pl.concat([cells, share]).with_columns(
        value=pl.when(col("name").is_in(LOG_METAL_CHANNELS))
        .then((col("value") / 100).log1p())
        .when(col("name").is_in(LOG_COUNT_CHANNELS))
        .then(col("value").log1p())
        .otherwise(col("value"))
    )
    channel_index = {name: index for index, name in enumerate(CELL_CHANNELS)}
    cells = cells.with_columns(
        channel=col("name").replace_strict(channel_index, return_dtype=pl.Int8)
    ).sort("moment")
    counts = np.bincount(cells["moment"].to_numpy(), minlength=len(moments))

    placed = pl.read_parquet(directory / "targets.parquet").join(index, on=["team", "frame"])
    horizon_of = {frame: index for index, frame in enumerate(HORIZONS)}
    class_of = {name: index for index, name in enumerate(PLACED_CLASSES[:placed_classes])}
    soldiers = placed if placed_classes == len(PLACED_CLASSES) else placed.filter(~col("is_scout"))
    army = (
        soldiers.with_columns(
            cell=pl.Series(canonical(soldiers)),
            class_index=col("class").replace_strict(class_of, return_dtype=pl.Int8),
            horizon_index=col("horizon").replace_strict(horizon_of, return_dtype=pl.Int8),
        )
        .group_by("moment", "class_index", "horizon_index", "cell")
        .agg(col("metal").sum())
        .with_columns(
            share=col("metal") / col("metal").sum().over("moment", "class_index", "horizon_index")
        )
        .sort("moment", "class_index", "horizon_index", "cell")
    )
    class_metal = np.zeros((len(moments), placed_classes), np.float32)
    now = army.filter(col("horizon_index") == 0)
    np.add.at(
        class_metal,
        (now["moment"].to_numpy(), now["class_index"].to_numpy()),
        now["metal"].to_numpy(),
    )
    scouting = placed.filter(col("is_scout") & (col("horizon") == 0))
    scout_metal = np.zeros(len(moments), np.float32)
    np.add.at(scout_metal, scouting["moment"].to_numpy(), scouting["metal"].to_numpy())

    kinds = moments["kinds"].to_list()
    globals_ = np.zeros((len(moments), len(GLOBAL)), np.float32)
    globals_[:, 0] = moments["frame"].to_numpy() / (20 * 60 * SECOND)
    globals_[:, 1] = np.log1p(moments["metal"].to_numpy() / 1000)
    globals_[:, 2] = np.log1p(moments["units"].to_numpy()) / 5
    globals_[:, 3] = np.log1p(scout_metal / 100)
    globals_[:, 4] = moments["tick"].to_numpy()
    for offset, kind in enumerate(MOMENT_KINDS):
        globals_[:, 5 + offset] = [kind in listed for listed in kinds]
    if (directory / "globals.parquet").exists():
        economy = (
            pl.read_parquet(directory / "globals.parquet")
            .join(index, on=["team", "frame"])
            .with_columns(
                value=pl.when(col("name").str.contains("metal_income"))
                .then((col("value") / 10).log1p())
                .when(col("name").str.contains("energy_income"))
                .then((col("value") / 100).log1p())
                .otherwise((col("value") / 1000).log1p())
            )
        )
        for name in ECONOMY:
            found = economy.filter(col("name") == name)
            globals_[found["moment"].to_numpy(), GLOBAL.index(name)] = found["value"].to_numpy()
    births = _births(directory, index, canonical, placed_classes, len(moments), columns, rows)
    answers = _answers(directory, index, canonical, flips, size, placed_classes, len(moments))
    pings = _pings(directory, moments, index, starts, canonical, len(moments))
    flipped = moments["team"].map_elements(
        lambda team: flips[team][0] * 1 + flips[team][1] * 2, pl.Int8
    )
    return {
        "moments": moments.drop("moment").with_columns(flips=flipped),
        "counts": counts,
        "channel": cells["channel"].to_numpy(),
        "cell": canonical(cells),
        "value": cells["value"].to_numpy().astype(np.float16),
        "static": static,
        "player": moments["team"].replace_strict(team_row).to_numpy().astype(np.int32),
        "globals": globals_.astype(np.float16),
        "class_metal": class_metal,
        "target_counts": np.bincount(army["moment"].to_numpy(), minlength=len(moments)),
        "target_class": army["class_index"].to_numpy(),
        "target_horizon": army["horizon_index"].to_numpy(),
        "target_cell": army["cell"].to_numpy().astype(np.int16),
        "target_value": army["share"].to_numpy().astype(np.float16),
        **births,
        **answers,
        **pings,
    }


def _pings(directory, moments_frame, index, starts, canonical, moments) -> dict:
    """Cells where each kind of `PING_KINDS` would come true at each moment."""
    path = directory / "ping_targets.parquet"
    targets = pl.read_parquet(path) if path.exists() else None
    if targets is None or targets.is_empty():
        return {
            "ping_counts": np.zeros(moments, np.int64),
            "ping_kind": np.zeros(0, np.int8),
            "ping_cell": np.zeros(0, np.int16),
        }
    kind_of = {name: kind for kind, name in enumerate(PING_KINDS)}
    if "ally_team" in moments_frame.columns:
        with_side = moments_frame.select("moment", "team", "ally_team", "frame")
    else:
        known = starts.select(col("team"), col("ally_team")).unique()
        with_side = index.join(known, on="team", how="left")
        if with_side["ally_team"].is_null().any():
            missing = sorted(
                with_side.filter(col("ally_team").is_null())["team"].unique().to_list()
            )
            raise ValueError(f"{directory}: moments for teams without starts: {missing}")
    joined = targets.filter(col("name").is_in(list(kind_of))).join(
        with_side, on=["ally_team", "frame"], how="inner"
    )
    if joined.is_empty():
        return {
            "ping_counts": np.zeros(moments, np.int64),
            "ping_kind": np.zeros(0, np.int8),
            "ping_cell": np.zeros(0, np.int16),
        }
    placed = (
        joined.with_columns(
            cell=pl.Series(canonical(joined), dtype=pl.Int16),
            kind=col("name").replace_strict(kind_of, return_dtype=pl.Int8),
        )
        .select("moment", "kind", "cell")
        .unique()
        .sort("moment", "kind", "cell")
    )
    return {
        "ping_counts": np.bincount(placed["moment"].to_numpy(), minlength=moments),
        "ping_kind": placed["kind"].to_numpy(),
        "ping_cell": placed["cell"].to_numpy(),
    }


def _births(directory, index, canonical, placed_classes, moments, columns, rows) -> dict:
    """The births of the minute after each moment (`Packed`): each class's metal, and its
    shares per cell where it was sent, `UNSENT` for the share sent nowhere."""
    class_of = {name: index for index, name in enumerate(PLACED_CLASSES[:placed_classes])}
    path = directory / "births.parquet"
    births = pl.read_parquet(path) if path.exists() else None
    if births is None or births.is_empty():
        return {
            "birth_metal": np.zeros((moments, placed_classes), np.float32),
            "birth_counts": np.zeros(moments, np.int64),
            "birth_class": np.zeros(0, np.int8),
            "birth_cell": np.zeros(0, np.int16),
            "birth_value": np.zeros(0, np.float16),
        }
    births = (
        births.filter(col("class").is_in(list(class_of)))
        .join(index, on=["team", "frame"])
        .with_columns(
            cx=(col("x") // CELL).fill_null(0).clip(0, columns - 1).cast(pl.Int32),
            cz=(col("z") // CELL).fill_null(0).clip(0, rows - 1).cast(pl.Int32),
        )
    )
    cells = np.where(births["sent"].to_numpy(), canonical(births), UNSENT)
    placed = births.with_columns(
        cell=pl.Series(cells, dtype=pl.Int16),
        class_index=col("class").replace_strict(class_of, return_dtype=pl.Int8),
    )
    shares = (
        placed.group_by("moment", "class_index", "cell")
        .agg(col("metal").sum())
        .with_columns(share=col("metal") / col("metal").sum().over("moment", "class_index"))
        .sort("moment", "class_index", "cell")
    )
    metal = np.zeros((moments, placed_classes), np.float32)
    np.add.at(
        metal,
        (shares["moment"].to_numpy(), shares["class_index"].to_numpy()),
        shares["metal"].to_numpy(),
    )
    return {
        "birth_metal": metal,
        "birth_counts": np.bincount(shares["moment"].to_numpy(), minlength=moments),
        "birth_class": shares["class_index"].to_numpy(),
        "birth_cell": shares["cell"].to_numpy(),
        "birth_value": shares["share"].to_numpy().astype(np.float16),
    }


def _answers(directory, index, canonical, flips, size, placed_classes, moments) -> dict:
    """What the player ordered in the step after each moment (`Packed`): the share of the
    army sent anew, the main and the second target, and each class's shares per cell it
    is headed for. The answers are paired with the step before them, so that the inputs
    hold nothing of the orders: a moment's own queues and places already show them."""
    answers_path = directory / "answers.parquet"
    if not answers_path.exists():
        return _no_answers(moments)
    index = index.with_columns(frame=col("frame") + STEP_FRAMES)
    answers = pl.read_parquet(answers_path).join(index, on=["team", "frame"])
    sent = np.full(moments, np.nan, np.float32)
    sent[answers["moment"].to_numpy()] = answers["sent_share"].to_numpy()
    plans = np.full((moments, 2), NO_PLAN, np.int16)
    plan_shares = np.zeros((moments, 2), np.float32)
    for rank, prefix in enumerate(("plan", "second")):
        share = answers[f"{prefix}_share"].to_numpy()
        cells = canonical(
            answers.select("team", col(f"{prefix}_cx").alias("cx"), col(f"{prefix}_cz").alias("cz"))
        )
        chosen = share > 0
        plans[answers["moment"].to_numpy()[chosen], rank] = cells[chosen]
        plan_shares[answers["moment"].to_numpy(), rank] = share
    flip_x = answers["team"].map_elements(lambda team: flips[team][0], pl.Boolean).to_numpy()
    flip_z = answers["team"].map_elements(lambda team: flips[team][1], pl.Boolean).to_numpy()
    plan_x, plan_z = answers["plan_x"].to_numpy(), answers["plan_z"].to_numpy()
    points = np.full((moments, 2), np.nan, np.float32)
    points[answers["moment"].to_numpy()] = np.stack(
        [
            np.where(flip_x, size[0] - plan_x, plan_x),
            np.where(flip_z, size[1] - plan_z, plan_z),
        ],
        axis=1,
    )
    class_of = {name: index for index, name in enumerate(PLACED_CLASSES[:placed_classes])}
    destinations = (
        pl.read_parquet(directory / "destinations.parquet")
        .filter(col("class").is_in(list(class_of)))
        .join(index, on=["team", "frame"])
    )
    destinations = (
        destinations.with_columns(
            cell=pl.Series(canonical(destinations), dtype=pl.Int16),
            class_index=col("class").replace_strict(class_of, return_dtype=pl.Int8),
        )
        .group_by("moment", "class_index", "cell")
        .agg(col("metal").sum())
        .with_columns(share=col("metal") / col("metal").sum().over("moment", "class_index"))
        .sort("moment", "class_index", "cell")
    )
    return {
        "answer_sent": sent.astype(np.float32),
        "answer_plans": plans,
        "answer_plan_shares": plan_shares.astype(np.float16),
        "answer_plan_point": points,
        "destination_counts": np.bincount(destinations["moment"].to_numpy(), minlength=moments),
        "destination_class": destinations["class_index"].to_numpy(),
        "destination_cell": destinations["cell"].to_numpy(),
        "destination_value": destinations["share"].to_numpy().astype(np.float16),
    }


def _no_answers(moments: int) -> dict:
    """`_answers` of moments that are no player's steps."""
    return {
        "answer_sent": np.full(moments, np.nan, np.float32),
        "answer_plans": np.full((moments, 2), NO_PLAN, np.int16),
        "answer_plan_shares": np.zeros((moments, 2), np.float16),
        "answer_plan_point": np.full((moments, 2), np.nan, np.float32),
        "destination_counts": np.zeros(moments, np.int64),
        "destination_class": np.zeros(0, np.int8),
        "destination_cell": np.zeros(0, np.int16),
        "destination_value": np.zeros(0, np.float16),
    }


def _static(own, starts, enemy_starts, across, spots, columns, rows, flips, ground) -> np.ndarray:
    """A player's map: which cells are on it, where they are, how far towards the enemy,
    the starts (its team's, and the map's spots on the enemy's side), the metal spots and
    the ground (`ground`, rows x columns x `TERRAIN`)."""
    flip_x, flip_z = flips
    planes = np.zeros((len(STATIC), SIDE, SIDE), np.float32)
    cx, cz = np.meshgrid(np.arange(columns), np.arange(rows))
    centre_x, centre_z = (cx + 0.5) * CELL, (cz + 0.5) * CELL

    def place(plane: int, map_x: np.ndarray, map_z: np.ndarray) -> None:
        column = np.clip((np.asarray(map_x) // CELL).astype(int), 0, columns - 1)
        row = np.clip((np.asarray(map_z) // CELL).astype(int), 0, rows - 1)
        column = columns - 1 - column if flip_x else column
        row = rows - 1 - row if flip_z else row
        np.add.at(planes[plane], (row, column), 1)

    def grid(plane: int, values: np.ndarray) -> None:
        values = values[:, ::-1] if flip_x else values
        values = values[::-1, :] if flip_z else values
        planes[plane, :rows, :columns] = values

    grid(STATIC.index("on_map"), np.ones((rows, columns)))
    planes[STATIC.index("x"), :rows, :columns] = cx / SIDE
    planes[STATIC.index("z"), :rows, :columns] = cz / SIDE
    if own is not None:
        friends = starts.filter(col("ally_team") == own["ally_team"])
        enemies = enemy_starts.filter(col("ally_team") == own["ally_team"])

        def nearest(group: pl.DataFrame) -> np.ndarray:
            return np.sqrt(
                (centre_x[..., None] - group["x"].to_numpy()) ** 2
                + (centre_z[..., None] - group["z"].to_numpy()) ** 2
            ).min(axis=-1)

        if len(enemies):
            to_own, to_enemy = nearest(friends), nearest(enemies)
            grid(STATIC.index("front"), to_own / np.maximum(to_own + to_enemy, 1))
        place(STATIC.index("own_start"), [own["x"]], [own["z"]])
        others = friends.filter(col("team") != own["team"])
        place(STATIC.index("ally_starts"), others["x"].to_numpy(), others["z"].to_numpy())
        opponent = enemies.filter(col("spot") == across) if across is not None else enemies.head(0)
        place(STATIC.index("across_start"), opponent["x"].to_numpy(), opponent["z"].to_numpy())
        rest = enemies.filter(col("spot") != across) if across is not None else enemies
        place(STATIC.index("enemy_starts"), rest["x"].to_numpy(), rest["z"].to_numpy())
    for offset, name in enumerate(TERRAIN):
        grid(STATIC.index(name), ground[:rows, :columns, offset])
    metal_spots = STATIC.index("metal_spots")
    place(metal_spots, spots["x"].to_numpy(), spots["z"].to_numpy())
    planes[metal_spots] = np.log1p(planes[metal_spots])
    return planes.reshape(len(STATIC), CELLS).astype(np.float16)


class OnDevice:
    """A `Packed` split held on a device, giving dense batches of inputs.

    With `sparse_device` (e.g. CPU for a 16 GB GPU), the large sparse cell arrays
    (`offsets`, `slot`, `value`) stay on `sparse_device` and only each batch's entries
    are copied to `device`. With `sparse_folder` too, `slot` and `value` are mapped from
    files on its disk: the system can take their pages back when other work needs them."""

    def __init__(
        self,
        packed: Packed,
        device: torch.device,
        *,
        sparse_device: torch.device | None = None,
        sparse_folder: Path | None = None,
    ) -> None:
        if sparse_folder is not None:
            if sparse_device != torch.device("cpu"):
                raise ValueError("Only inputs held on the CPU can be files")
            sparse_folder.mkdir(parents=True, exist_ok=True)
        self.device = device
        input_device = sparse_device or device
        self.size = len(packed.moments)
        self.unit_classes_sha256 = packed.unit_classes_sha256
        self.offsets = torch.from_numpy(packed.offsets).to(input_device)
        # kept small on the device and widened a batch at a time: an entry's channel and
        # cell as one place in a moment's cells, made a piece at a time on the device so
        # that a large split is never held whole in memory
        self.slot = _slots(packed.channel, packed.cell, input_device, sparse_folder)
        self.value = _on_device(packed.value, input_device, sparse_folder)
        self.static = torch.from_numpy(packed.static).to(device)
        self.player = torch.from_numpy(packed.player.astype(np.int64)).to(device)
        self.globals = torch.from_numpy(packed.globals).to(device)
        self.class_metal = torch.from_numpy(packed.class_metal).to(device)
        self.target_offsets = torch.from_numpy(packed.target_offsets).to(device)
        self.target_class = torch.from_numpy(packed.target_class).to(device)
        self.target_horizon = torch.from_numpy(packed.target_horizon).to(device)
        self.target_cell = torch.from_numpy(packed.target_cell).to(device)
        self.target_value = torch.from_numpy(packed.target_value).to(device)
        self.frame = torch.from_numpy(packed.moments["frame"].to_numpy().copy()).to(device)
        self.match_id = packed.moments["match_id"].to_numpy()
        won = packed.moments["won"] if "won" in packed.moments.columns else None
        self.won = torch.from_numpy(
            won.to_numpy() if won is not None else np.zeros(self.size, bool)
        ).to(device)
        self.birth_metal = torch.from_numpy(packed.birth_metal).to(device)
        self.birth_offsets = torch.from_numpy(packed.birth_offsets).to(device)
        self.birth_class = torch.from_numpy(packed.birth_class).to(device)
        self.birth_cell = torch.from_numpy(packed.birth_cell).to(device)
        self.birth_value = torch.from_numpy(packed.birth_value).to(device)
        self.answer_sent = torch.from_numpy(packed.answer_sent.astype(np.float32)).to(device)
        self.answer_plans = torch.from_numpy(packed.answer_plans.astype(np.int64)).to(device)
        self.answer_plan_shares = torch.from_numpy(packed.answer_plan_shares.astype(np.float32)).to(
            device
        )
        self.answer_plan_point = torch.from_numpy(np.array(packed.answer_plan_point)).to(device)
        self.destination_offsets = torch.from_numpy(packed.destination_offsets).to(device)
        self.destination_class = torch.from_numpy(packed.destination_class).to(device)
        self.destination_cell = torch.from_numpy(packed.destination_cell).to(device)
        self.destination_value = torch.from_numpy(packed.destination_value).to(device)
        self.ping_offsets = torch.from_numpy(packed.ping_offsets).to(device)
        self.ping_kind = torch.from_numpy(packed.ping_kind).to(device)
        self.ping_cell = torch.from_numpy(packed.ping_cell).to(device)
        self.previous = self._previous_steps()

    def _previous_steps(self) -> torch.Tensor:
        """Each moment's previous step of the same player, -1 for its first."""
        previous = torch.full((self.size,), -1, dtype=torch.long, device=self.device)
        if self.size < 2:
            return previous
        follows = (self.player[1:] == self.player[:-1]) & (
            self.frame[1:] - self.frame[:-1] == STEP_FRAMES
        )
        previous[1:] = torch.where(
            follows, torch.arange(self.size - 1, device=self.device), previous[1:]
        )
        return previous

    def steps(self, moments: torch.Tensor) -> torch.Tensor:
        """Those of `moments` that are the player's steps with an army."""
        return moments[~torch.isnan(self.answer_sent[moments])]

    def reordered(self, moments: torch.Tensor) -> torch.Tensor:
        """Whether the player sent at least `REORDER` of its army anew in each step."""
        return self.answer_sent[moments] >= REORDER

    def standing(self, moments: torch.Tensor) -> torch.Tensor:
        """The main target the orders of the step before each of `moments` left the army
        with, `NO_PLAN` for none: the orders it follows at the moment."""
        previous = self.previous[moments]
        plans = self.answer_plans[previous.clamp_min(0), 0]
        return torch.where(previous >= 0, plans, torch.full_like(plans, NO_PLAN))

    def destination_targets(self, moments: torch.Tensor) -> torch.Tensor:
        """The shares of each class's metal per cell it is headed for at `moments`
        (moments x classes x cells)."""
        rows, entries = _entries(self.destination_offsets, moments)
        dense = torch.zeros(len(moments), self.class_metal.shape[1], CELLS, device=self.device)
        dense[
            rows,
            self.destination_class[entries].long(),
            self.destination_cell[entries].long(),
        ] = self.destination_value[entries].float()
        return dense

    def of_first_games(self, count: int) -> torch.Tensor:
        """Whether each moment is of the first `count` games in the packing's order."""
        first = pl.Series(self.match_id).unique(maintain_order=True).head(count)
        chosen = np.isin(self.match_id, first.to_numpy())
        return torch.from_numpy(chosen).to(self.device)

    def within(self, last_minute: float, first_minute: float = 0) -> torch.Tensor:
        """The moments after `first_minute` and up to `last_minute` of their games (0:
        to the end)."""
        frames = self.frame
        chosen = frames > first_minute * 60 * SECOND if first_minute else frames >= 0
        if last_minute:
            chosen &= frames <= last_minute * 60 * SECOND
        return torch.nonzero(chosen).flatten()

    def birth_targets(self, moments: torch.Tensor) -> torch.Tensor:
        """The shares of each class's metal born in the minute after `moments` per cell
        it was sent to, and `UNSENT` (moments x classes x cells and one)."""
        rows, entries = _entries(self.birth_offsets, moments)
        dense = torch.zeros(len(moments), self.birth_metal.shape[1], CELLS + 1, device=self.device)
        dense[rows, self.birth_class[entries].long(), self.birth_cell[entries].long()] = (
            self.birth_value[entries].float()
        )
        return dense

    def class_targets(self, moments: torch.Tensor) -> torch.Tensor:
        """The shares of each class's metal per cell at `moments` (moments x classes x
        horizons x cells)."""
        rows, entries = _entries(self.target_offsets, moments)
        dense = torch.zeros(
            len(moments), self.class_metal.shape[1], len(HORIZONS), CELLS, device=self.device
        )
        dense[
            rows,
            self.target_class[entries].long(),
            self.target_horizon[entries].long(),
            self.target_cell[entries].long(),
        ] = self.target_value[entries].float()
        return dense

    def army_targets(self, moments: torch.Tensor) -> torch.Tensor:
        """The shares of the whole army's metal per cell at `moments` (moments x horizons
        x cells)."""
        return army_shares(self.class_targets(moments), self.class_metal[moments])

    def ping_targets(self, moments: torch.Tensor) -> torch.Tensor:
        """Whether each kind of `PING_KINDS` would come true per cell at `moments`
        (moments x `len(PING_KINDS)` x `CELLS`)."""
        rows, entries = _entries(self.ping_offsets, moments)
        dense = torch.zeros(len(moments), len(PING_KINDS), CELLS, device=self.device)
        dense[rows, self.ping_kind[entries].long(), self.ping_cell[entries].long()] = 1.0
        return dense

    def inputs(
        self,
        moments: torch.Tensor,
        hidden: torch.Tensor | None = None,
        home: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dense inputs of `moments` (`CHANNELS` x `CELLS`); where `hidden`, without the
        player's army where it stands. Where `home`, the player's and the allies' army stand at
        their starts (`at_home`)."""
        batch = len(moments)
        cells = torch.zeros(batch, len(CELL_CHANNELS), CELLS, device=self.device)
        if self.offsets.device == self.device:
            rows, entries = _entries(self.offsets, moments)
            cells.view(batch, -1)[rows, self.slot[entries].long()] = self.value[entries].float()
        else:
            rows, entries = _entries(self.offsets, moments.to(self.offsets.device))
            slots = self.slot[entries].to(self.device, non_blocking=True).long()
            values = self.value[entries].to(self.device, non_blocking=True).float()
            cells.view(batch, -1)[rows.to(self.device, non_blocking=True), slots] = values
        globals_ = self.globals[moments].float().clone()
        static = self.static[self.player[moments]].float()
        if home is not None:
            at_home(cells, static, globals_, home)
        if hidden is not None:
            for name in OWN_ARMY:
                cells[:, CELL_CHANNELS.index(name)] *= (~hidden)[:, None]
            globals_[:, GLOBAL.index("hidden")] = hidden.float()
        broadcast = globals_[:, :, None].expand(-1, -1, CELLS)
        return torch.cat([cells, static, broadcast], dim=1).view(batch, len(CHANNELS), SIDE, SIDE)

    def on_map(self, moments: torch.Tensor) -> torch.Tensor:
        return self.static[self.player[moments], STATIC.index("on_map")] > 0


#: Entries moved to the device at once when a split is put there.
PIECE = 1 << 26


def _on_device(
    values: np.ndarray, device: torch.device, folder: Path | None = None
) -> torch.Tensor:
    """`values` on `device`, copied a piece at a time from an array that may be mapped
    from its file."""
    dtype = torch.from_numpy(values[:0].copy()).dtype
    placed = _unfilled(len(values), dtype, device, folder)
    for start in range(0, len(values), PIECE):
        placed[start : start + PIECE] = torch.from_numpy(
            np.ascontiguousarray(values[start : start + PIECE])
        ).to(device)
    return placed


def _slots(
    channels: np.ndarray, cells: np.ndarray, device: torch.device, folder: Path | None = None
) -> torch.Tensor:
    """Each entry's place among a moment's `CELL_CHANNELS` x `CELLS` cells, as 16 bits."""
    if len(CELL_CHANNELS) * CELLS > torch.iinfo(torch.int16).max:
        raise ValueError(f"{len(CELL_CHANNELS)} channels of {CELLS} cells do not fit 16 bits")
    slots = _unfilled(len(channels), torch.int16, device, folder)
    for start in range(0, len(channels), PIECE):
        channel = torch.from_numpy(np.ascontiguousarray(channels[start : start + PIECE]))
        cell = torch.from_numpy(np.ascontiguousarray(cells[start : start + PIECE]))
        slots[start : start + PIECE] = (
            channel.to(device).to(torch.int32) * CELLS + cell.to(device).to(torch.int32)
        ).to(torch.int16)
    return slots


def _unfilled(
    size: int, dtype: torch.dtype, device: torch.device, folder: Path | None
) -> torch.Tensor:
    """A tensor to fill, on `device` or, with `folder`, mapped from a file of its own there."""
    if folder is None or size == 0:
        return torch.empty(size, dtype=dtype, device=device)
    # The file is deleted once mapped. Its space lasts as long as the tensor, so even a killed
    # job leaves nothing behind, and jobs that share the folder cannot touch each other's.
    with tempfile.TemporaryDirectory(prefix="inputs-", dir=folder) as private:
        return torch.from_file(
            str(Path(private) / "entries.bin"), shared=True, size=size, dtype=dtype
        )


def _entries(offsets: torch.Tensor, moments: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The batch row and the index of every sparse entry of `moments`."""
    starts = offsets[moments]
    counts = offsets[moments + 1] - starts
    rows = torch.repeat_interleave(torch.arange(len(moments), device=moments.device), counts)
    first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    entries = torch.repeat_interleave(starts, counts) + (
        torch.arange(len(rows), device=moments.device) - first
    )
    return rows, entries


def at_home(cells: torch.Tensor, static: torch.Tensor, globals_: torch.Tensor, home) -> None:
    """The state a team of bots that never leaves its base shows: where `home`, the
    player's army, all of it, at the player's start, and the allies' army, as much as
    there is, shared out over the allies' starts."""
    own_start = static[:, STATIC.index("own_start")]
    ally_starts = static[:, STATIC.index("ally_starts")]
    replace_army(cells, globals_, home, own_start, ally_starts)
    # where an army that never left is heading, how hurt it is and of which tech is not
    # shown by its place: unknown
    for name in ("own_heading", "own_army_damage", "own_army_tech2"):
        cells[:, CELL_CHANNELS.index(name)] *= (~home)[:, None]


def replace_army(cells, globals_, chosen, own_layout, ally_layout) -> None:
    """Where `chosen`, the player's army stands as `own_layout` and the allies' as
    `ally_layout` (shares or weights per cell), each as much army as there is; each class
    of it too, as much of the class as there is."""
    own_army = CELL_CHANNELS.index("own_army")
    own_share = CELL_CHANNELS.index("own_share")
    ally_army = CELL_CHANNELS.index("ally_army")
    own_layout = own_layout / own_layout.sum(1, keepdim=True).clamp_min(1e-6)
    ally_layout = ally_layout / ally_layout.sum(1, keepdim=True).clamp_min(1e-6)
    metal = torch.expm1(globals_[:, GLOBAL.index("army_metal")]) * 1000
    allies = (torch.expm1(cells[:, ally_army]) * 100).sum(1)
    chosen = chosen[:, None]
    cells[:, own_share] = torch.where(chosen, own_layout, cells[:, own_share])
    cells[:, own_army] = torch.where(
        chosen, torch.log1p(own_layout * metal[:, None] / 100), cells[:, own_army]
    )
    cells[:, ally_army] = torch.where(
        chosen, torch.log1p(ally_layout * allies[:, None] / 100), cells[:, ally_army]
    )
    for names, layout in ((OWN_CLASSES, own_layout), (ALLY_CLASSES, ally_layout)):
        for name in names:
            channel = CELL_CHANNELS.index(name)
            metal = (torch.expm1(cells[:, channel]) * 100).sum(1, keepdim=True)
            cells[:, channel] = torch.where(
                chosen, torch.log1p(layout * metal / 100), cells[:, channel]
            )


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.first = nn.Conv2d(width, width, 3, padding=1)
        self.second = nn.Conv2d(width, width, 3, padding=1)
        self.context = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # the mean over the map lets a cell see the whole map in one block
        context = self.context(x.mean(dim=(2, 3)))[:, :, None, None]
        return x + self.second(torch.relu(self.first(torch.relu(x)) + context))


class CellNorm(nn.Module):
    """Layer norm of each cell's numbers on their own, so that how a cell reads does not
    depend on the other cells or on the other examples of a batch."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class BottleneckBlock(nn.Module):
    """`Block` with neighbouring cells mixed on `inner` numbers a cell instead of
    `width`: nearly all of a `Block`'s arithmetic is in mixing them on `width`."""

    def __init__(self, width: int, inner: int, dropout: float) -> None:
        super().__init__()
        self.norm = CellNorm(width)
        self.narrow = nn.Conv2d(width, inner, 1)
        self.context = nn.Linear(width, inner)
        self.mix = nn.Conv2d(inner, inner, 3, padding=1)
        self.widen = nn.Conv2d(inner, width, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cells = self.norm(x)
        context = self.context(cells.mean(dim=(2, 3)))[:, :, None, None]
        mixed = self.mix(torch.relu(self.narrow(torch.relu(cells)) + context))
        return x + self.dropout(self.widen(torch.relu(mixed)))


class MapAttention(nn.Module):
    """Self-attention between the cells of the map, then a two-layer network on each cell
    (a pre-norm transformer encoder layer). What a cell takes from another also depends
    on a learned bias per head and offset between the two."""

    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.query_key_value = nn.Linear(width, 3 * width)
        self.attended = nn.Linear(width, width)
        self.feedforward_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, width)
        )
        self.dropout = nn.Dropout(dropout)
        offsets = 2 * SIDE - 1
        self.offset_bias = nn.Parameter(torch.zeros(heads, offsets * offsets))
        rows = torch.arange(CELLS) // SIDE
        columns = torch.arange(CELLS) % SIDE
        self.register_buffer(
            "offset_index",
            (rows[:, None] - rows + SIDE - 1) * offsets + columns[:, None] - columns + SIDE - 1,
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, width = x.shape[:2]
        cells = x.flatten(2).transpose(1, 2)
        mixed = self.query_key_value(self.attention_norm(cells))
        query, key, value = mixed.view(batch, CELLS, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        # written out: the ONNX exporter fails on scaled_dot_product_attention with a bias here
        matches = query @ key.transpose(2, 3) / math.sqrt(width // self.heads)
        weights = torch.softmax(matches + self.offset_bias[:, self.offset_index], dim=3)
        attended = (weights @ value).transpose(1, 2).reshape(batch, CELLS, width)
        cells = cells + self.dropout(self.attended(attended))
        cells = cells + self.dropout(self.feedforward(self.feedforward_norm(cells)))
        return cells.transpose(1, 2).reshape(batch, width, SIDE, SIDE)


def _bottleneck_layers(
    width: int, blocks: int, *, inner: int, attention_layers: int, heads: int, dropout: float
) -> list[nn.Module]:
    """`blocks` bottleneck blocks with the attention layers spread evenly between them,
    the last one after the last block, and the norm the heads read through."""
    attention_after = {
        blocks * layer // attention_layers for layer in range(1, attention_layers + 1)
    }
    layers = []
    for block in range(1, blocks + 1):
        layers.append(BottleneckBlock(width, inner, dropout))
        if block in attention_after:
            layers.append(MapAttention(width, heads, dropout))
    return [*layers, CellNorm(width)]


def check_layers(
    width: int,
    blocks: int,
    *,
    bottleneck: int,
    attention_layers: int,
    attention_heads: int,
    dropout: float,
) -> None:
    """Raise ``ValueError`` for settings no `General` can be built with, which a training
    asks before it loads its examples."""
    if width < 1 or blocks < 1:
        raise ValueError(f"Width and blocks must be positive, got {width} and {blocks}")
    if not 0 <= bottleneck <= width:
        raise ValueError(f"A bottleneck of {bottleneck} is not between 0 and the width {width}")
    if not 0 <= attention_layers <= blocks:
        raise ValueError(f"{attention_layers} attention layers do not fit {blocks} blocks")
    if attention_heads < 1:
        raise ValueError(f"Attention heads must be positive, got {attention_heads}")
    if attention_layers and width % attention_heads:
        raise ValueError(f"A width of {width} does not split into {attention_heads} heads")
    if not 0 <= dropout < 1:
        raise ValueError(f"Dropout must be at least 0 and below 1, got {dropout}")
    if not bottleneck and (attention_layers or dropout):
        raise ValueError("Attention and dropout need bottleneck blocks")


class General(nn.Module):
    """Convolutions over the map, each block with the map's mean added, and for each
    class a share per cell for each later horizon. The blocks are dense (`Block`) or,
    with `bottleneck`, mix neighbours on that many numbers a cell, with
    `attention_layers` between them (`_bottleneck_layers`); `dropout` is that share of
    what each of those layers adds, left out in training. It reads the `channels` of the
    inputs (`CHANNELS`) it is given. With `births`, it also answers where each class's
    new units are sent at birth (`forward_births`). With `pings`, it also answers
    per-cell logits for `PING_KINDS` (`forward_all`)."""

    def __init__(
        self,
        width: int = 32,
        blocks: int = 4,
        *,
        placed_classes: int = len(CLASSES),
        channels: tuple[str, ...] = CHANNELS,
        births: bool = False,
        pings: bool = False,
        bottleneck: int = 0,
        attention_layers: int = 0,
        attention_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        check_layers(
            width,
            blocks,
            bottleneck=bottleneck,
            attention_layers=attention_layers,
            attention_heads=attention_heads,
            dropout=dropout,
        )
        if placed_classes not in (len(CLASSES), len(PLACED_CLASSES)):
            raise ValueError(f"Expected {len(CLASSES)} or {len(PLACED_CLASSES)} placed classes")
        unknown = set(channels) - set(CHANNELS)
        if unknown:
            raise ValueError(f"Unknown input channels: {sorted(unknown)}")
        self.placed_classes = placed_classes
        self.channels = tuple(channels)
        self.register_buffer(
            "channel_index",
            torch.tensor([CHANNELS.index(name) for name in channels], dtype=torch.long),
            persistent=False,
        )
        self.stem = nn.Conv2d(len(channels), width, 3, padding=1)
        self.blocks = nn.Sequential(
            *(
                _bottleneck_layers(
                    width,
                    blocks,
                    inner=bottleneck,
                    attention_layers=attention_layers,
                    heads=attention_heads,
                    dropout=dropout,
                )
                if bottleneck
                else [Block(width) for _ in range(blocks)]
            )
        )
        self.head = nn.Conv2d(width, placed_classes * (len(HORIZONS) - 1), 1)
        self.births = births
        if births:
            self.birth_head = nn.Conv2d(width, placed_classes, 1)
            self.unsent = nn.Linear(width, placed_classes)
        self.pings = pings
        if pings:
            self.ping_head = nn.Conv2d(width, len(PING_KINDS), 1)

    def forward(self, inputs: torch.Tensor, on_map: torch.Tensor) -> torch.Tensor:
        """Log-shares, batch x placed classes x later horizons x `CELLS`."""
        return self.forward_all(inputs, on_map)[0]

    def forward_births(
        self, inputs: torch.Tensor, on_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The log-shares of `forward` and, with `births`, those of where each class's
        new units are sent: batch x placed classes x `CELLS` and `UNSENT`."""
        placed, births, _ = self.forward_all(inputs, on_map)
        return placed, births

    def forward_all(
        self, inputs: torch.Tensor, on_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Placement log-shares, optional birth log-shares, and optional ping logits
        (batch x `len(PING_KINDS)` x `CELLS`)."""
        if len(self.channels) != len(CHANNELS):
            inputs = inputs.index_select(1, self.channel_index)
        return self.forward_read_all(inputs, on_map)

    def forward_read(
        self, inputs: torch.Tensor, on_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`forward_births` of inputs that hold only the network's `channels`, in their
        order, as the library gives them."""
        placed, births, _ = self.forward_read_all(inputs, on_map)
        return placed, births

    def forward_read_all(
        self, inputs: torch.Tensor, on_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """`forward_all` of inputs that hold only the network's `channels`, in their
        order, as the library gives them."""
        features = torch.relu(self.blocks(self.stem(inputs)))
        logits = self.head(features)
        logits = logits.view(len(inputs), self.placed_classes, len(HORIZONS) - 1, CELLS)
        logits = logits.masked_fill(~on_map[:, None, None, :], float("-inf"))
        placed = torch.log_softmax(logits, dim=3)
        births = None
        if self.births:
            cells = self.birth_head(features).view(len(inputs), self.placed_classes, CELLS)
            cells = cells.masked_fill(~on_map[:, None, :], float("-inf"))
            unsent = self.unsent(features.mean(dim=(2, 3)))[:, :, None]
            births = torch.log_softmax(torch.cat([cells, unsent], dim=2), dim=2)
        pings = (
            self.ping_head(features).view(len(inputs), len(PING_KINDS), CELLS)
            if self.pings
            else None
        )
        return placed, births, pings


class ArmyOrders(nn.Module):
    """The network that decides the player's orders to the army at each step: whether
    to give new orders (`when`, a logit), the cell of the main target (`plan`, log-shares
    over `CELLS`) and, given that target, the cell each class heads for
    (`destinations`, log-shares per class over `CELLS`). With `standing`, it also reads
    the main target of the orders the army follows, as an input plane. Without `target`
    it has no answer for the main target: the destinations come from the body alone, and
    `plan` is where they put the most of the classes' shares."""

    def __init__(
        self,
        width: int = 32,
        blocks: int = 4,
        *,
        placed_classes: int = len(PLACED_CLASSES),
        channels: tuple[str, ...] = CHANNELS,
        standing: bool = False,
        target: bool = True,
    ) -> None:
        super().__init__()
        unknown = set(channels) - set(CHANNELS)
        if unknown:
            raise ValueError(f"Unknown input channels: {sorted(unknown)}")
        self.placed_classes = placed_classes
        self.channels = tuple(channels)
        self.standing = standing
        self.target = target
        self.register_buffer(
            "channel_index",
            torch.tensor([CHANNELS.index(name) for name in channels], dtype=torch.long),
            persistent=False,
        )
        self.stem = nn.Conv2d(len(channels) + 2 * standing, width, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(blocks)])
        self.when_head = nn.Linear(2 * width, 1)
        if target:
            self.plan_head = nn.Conv2d(width, 1, 1)
            self.plan_embedding = nn.Conv2d(1, width, 1)
        self.destination_block = Block(width)
        self.destination_head = nn.Conv2d(width, placed_classes, 1)

    def forward(
        self,
        inputs: torch.Tensor,
        on_map: torch.Tensor,
        standing: torch.Tensor | None = None,
        plan: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`when` (batch), `plan` (batch x `CELLS`) and `destinations` (batch x placed
        classes x `CELLS`). The destinations follow `plan`, the cells of the main
        target, or the most likely cell of the network's own `plan` without it."""
        if len(self.channels) != len(CHANNELS):
            inputs = inputs.index_select(1, self.channel_index)
        if self.standing:
            if standing is None:
                raise ValueError("This network reads the standing orders' target")
            inputs = torch.cat([inputs, _standing_planes(standing, inputs.dtype)], dim=1)
        features = self.read(inputs)
        if not self.target:
            when = self.when(features)
            destinations = self._destinations(features, on_map)
            plans = torch.logsumexp(destinations, dim=1) - math.log(self.placed_classes)
            return when, plans, destinations
        when, plans = self.when_and_plan(features, on_map)
        chosen = plans.argmax(1) if plan is None else plan
        return when, plans, self.destinations_at(features, chosen, on_map)

    def read(self, inputs: torch.Tensor) -> torch.Tensor:
        """The body's features of inputs that hold only the network's `channels`, in their
        order, as the library gives them, and the standing planes after them."""
        return torch.relu(self.blocks(self.stem(inputs)))

    def when(self, features: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat([features.mean(dim=(2, 3)), features.amax(dim=(2, 3))], dim=1)
        return self.when_head(pooled).squeeze(1)

    def when_and_plan(
        self, features: torch.Tensor, on_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`when` and the log-shares of the main target's cell, of a network with `target`."""
        # `when` first, as training always ran it: the order its gradients add up in
        when = self.when(features)
        plans = self.plan_head(features).view(len(features), CELLS)
        return when, torch.log_softmax(plans.masked_fill(~on_map, float("-inf")), dim=1)

    def destinations_at(
        self, features: torch.Tensor, plan: torch.Tensor, on_map: torch.Tensor
    ) -> torch.Tensor:
        """Each class's log-shares per cell given the main target's cell `plan`, of a
        network with `target`."""
        batch = len(features)
        target = torch.zeros(batch, 1, CELLS, device=features.device, dtype=features.dtype)
        target[torch.arange(batch, device=features.device), 0, plan] = 1
        given = features + self.plan_embedding(target.view(batch, 1, SIDE, SIDE))
        return self._destinations(given, on_map)

    def _destinations(self, features: torch.Tensor, on_map: torch.Tensor) -> torch.Tensor:
        heads = self.destination_head(torch.relu(self.destination_block(features)))
        heads = heads.view(len(features), self.placed_classes, CELLS)
        return torch.log_softmax(heads.masked_fill(~on_map[:, None, :], float("-inf")), dim=2)


def _standing_planes(standing: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The standing orders' target as a one-hot plane, and a plane that says the army
    has standing orders at all."""
    batch = len(standing)
    planes = torch.zeros(batch, 2, CELLS, device=standing.device, dtype=dtype)
    has = standing >= 0
    rows = torch.arange(batch, device=standing.device)[has]
    planes[rows, 0, standing[has]] = 1
    planes[:, 1] = has[:, None].to(dtype)
    return planes.view(batch, 2, SIDE, SIDE)


def cell_distances(device: torch.device) -> torch.Tensor:
    """Map units between the centres of every two cells of the grid."""
    cz, cx = torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij")
    points = torch.stack([cx.flatten(), cz.flatten()], 1).float() * CELL
    return torch.cdist(points, points).to(device)


def earth_movers(
    predicted: torch.Tensor,
    actual: torch.Tensor,
    distances: torch.Tensor,
    epsilon: float = 50.0,
    iterations: int = 400,
) -> torch.Tensor:
    """The earth mover's distance between two batches of shares per cell, in map units,
    by Sinkhorn's iterations with a small entropy (`epsilon` map units): the average
    distance the predicted metal has to move to stand as the actual does."""
    predicted = predicted.float().clamp_min(0)
    actual = actual.float().clamp_min(0)
    predicted = predicted / predicted.sum(1, keepdim=True)
    actual = actual / actual.sum(1, keepdim=True)
    kernel = -distances.float() / epsilon
    log_p = predicted.clamp_min(1e-30).log()
    log_q = actual.clamp_min(1e-30).log()
    f = torch.zeros_like(log_p)
    g = torch.zeros_like(log_q)
    for _ in range(iterations):
        f = log_p - torch.logsumexp(kernel[None] + g[:, None, :], dim=2)
        g = log_q - torch.logsumexp(kernel[None] + f[:, :, None], dim=1)
    plan = torch.exp(f[:, :, None] + kernel[None] + g[:, None, :])
    plan = plan * (predicted > 0)[:, :, None] * (actual > 0)[:, None, :]
    return (plan * distances.float()[None]).sum((1, 2))


@torch.no_grad()
def transport_potentials(
    predicted: torch.Tensor,
    actual: torch.Tensor,
    distances: torch.Tensor,
    epsilon: float = 200.0,
    iterations: int = 100,
) -> torch.Tensor:
    """How much the earth mover's distance grows per unit of predicted share in each
    cell: the first potential of Sinkhorn's iterations, centred. Its product with the
    predicted shares has the distance's gradient, without differentiating the
    iterations. The iterations scale rather than take logarithms, which is fast; the
    entropy `epsilon` is large enough (map units) for the kernel to stay above zero
    across the whole grid in single precision."""
    kernel = torch.exp(-distances.float() / epsilon)
    p = predicted.float().clamp_min(1e-12)
    q = actual.float()
    v = torch.ones_like(q)
    for _ in range(iterations):
        u = p / (v @ kernel.T).clamp_min(1e-30)
        v = q / (u @ kernel).clamp_min(1e-30)
    potential = epsilon * torch.log(u)
    potential = torch.nan_to_num(potential, nan=0.0, posinf=0.0, neginf=0.0)
    return potential - (potential * predicted).sum(1, keepdim=True)
