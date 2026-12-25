"""The focus of an army general: whether the player pushes, and at which cell of the map.

A general places each class of army by itself and spreads it over the map. The focus is a
small network next to it that reads the same inputs every 30 s, and the cell the player
pushed at until now, and gives each cell, and no push at all, a chance (`Focus`). The
player pushes at the likeliest cell when the cells' chances add up to the bundle's `cut`
or more. `Placement` then moves each class's shares towards that cell; without a push the
general's own shares stand. `ai/native/GeneralFocus.h` plays it.

`add_to_bundle` writes both as one ONNX file next to a general's own, which stays as it
is, and names it in the manifest's `focus`. `Bundled` runs that file again to check what
the library did in a game (`reason8.bot.general_focus`).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from reason8.army import general
from reason8.onnx_export import serialize_without_debug_info

NO_PUSH = -1
FILE = "focus.onnx"
VECTORS_FILE = "focus_vectors.json"
INPUTS = ("inputs", "on_map", "last_target")
OUTPUTS = ("log_chances", "shifts")
OPSET = 18
#: ONNX has to give PyTorch's answers within this much, relative to values above one.
TOLERANCE = 1e-4
#: The armies whose distance from each cell the network can read.
ARMIES = ("own_army", "ally_army", "enemy_army", "enemy_remembered_army")


@dataclass(frozen=True, kw_only=True)
class Shape:
    """The parts of a focus network."""

    #: Inputs it reads as one number for the whole map.
    whole_map: tuple[str, ...]
    #: Armies whose distance from each cell it reads.
    armies: tuple[str, ...] = ARMIES
    #: Learned curves of how much an army counts by its distance.
    curves: int
    curve_width: int = 8
    #: Widths of the layers that read the whole map, and of the one that scores a cell.
    whole_layers: tuple[int, ...]
    cell_width: int


class Focus(nn.Module):
    """The log-chances of no push and of a push at each cell."""

    def __init__(self, shape: Shape, channels: Sequence[str], *, dropout: float = 0.1) -> None:
        super().__init__()
        self.shape = shape
        self.sums = WholeMap(shape.whole_map, channels)
        self.norm = nn.BatchNorm1d(len(shape.whole_map), affine=False)
        layers: list[nn.Module] = [nn.Dropout(dropout)]
        width = len(shape.whole_map) + 1  # and whether a push is on
        for wider in shape.whole_layers:
            layers += [nn.Linear(width, wider), nn.ReLU()]
            width = wider
        self.whole = nn.Sequential(*layers)
        self.none = nn.Linear(width, 1)
        self.mix = nn.Parameter(torch.randn(shape.curves, len(shape.armies)) * 0.5)
        self.curve = nn.Sequential(
            nn.Linear(1, shape.curve_width),
            nn.ReLU(),
            nn.Linear(shape.curve_width, shape.curves),
        )
        self.score = nn.Sequential(
            nn.Conv1d(width + 1 + shape.curves + 1, shape.cell_width, 1),
            nn.ReLU(),
            nn.Conv1d(shape.cell_width, 1, 1),
        )
        self.register_buffer("armies", _indices(shape.armies, channels), persistent=False)
        self.register_buffer(
            "starts", _indices(["enemy_starts_uncleared"], channels), persistent=False
        )
        self.register_buffer("distances", _distances(), persistent=False)

    def forward(
        self, inputs: torch.Tensor, on_map: torch.Tensor, last_target: torch.Tensor
    ) -> torch.Tensor:
        cells = inputs.flatten(2)
        pushing = last_target.sum(1, keepdim=True)
        whole = self.whole(torch.cat([self.norm(self.sums(cells)), pushing], 1))
        metal = torch.expm1(cells.index_select(1, self.armies))
        mass = torch.einsum("jm,bmc->bjc", nn.functional.softplus(self.mix), metal)
        mass = mass / (mass.sum(2, keepdim=True) + 1)
        near = torch.einsum("bjc,cdj->bjd", mass, self.curve(self.distances))
        scores = self.score(
            torch.cat(
                [
                    whole[:, :, None].expand(-1, -1, general.CELLS),
                    cells.index_select(1, self.starts),
                    near,
                    last_target[:, None],
                ],
                1,
            )
        )[:, 0]
        scores = scores.masked_fill(~on_map, -torch.inf)
        return torch.log_softmax(torch.cat([self.none(whole), scores], 1), 1)


class WholeMap(nn.Module):
    """Named inputs as one number each for the whole map: metal and counts summed over the
    cells, on a logarithm's scale again, and the game-wide inputs as they are."""

    def __init__(self, names: Sequence[str], channels: Sequence[str]) -> None:
        super().__init__()
        metal = [name for name in names if name in general.LOG_METAL_CHANNELS]
        counts = [name for name in names if name in general.LOG_COUNT_CHANNELS]
        same = [name for name in names if name in general.GLOBAL]
        grouped = [*metal, *counts, *same]
        if sorted(grouped) != sorted(names):
            raise ValueError(f"no sum over the map for {sorted(set(names) - set(grouped))}")
        self.register_buffer("metal", _indices(metal, channels), persistent=False)
        self.register_buffer("counts", _indices(counts, channels), persistent=False)
        self.register_buffer("same", _indices(same, channels), persistent=False)
        self.register_buffer("order", _indices(names, grouped), persistent=False)

    def forward(self, cells: torch.Tensor) -> torch.Tensor:
        metal = torch.log1p(torch.expm1(cells.index_select(1, self.metal)).sum(2) / 10)
        counts = torch.log1p(torch.expm1(cells.index_select(1, self.counts)).sum(2))
        same = cells.index_select(1, self.same)[:, :, 0]
        return torch.cat([metal, counts, same], 1).index_select(1, self.order)


class Placement(nn.Module):
    """How far a push at a cell moves each class's log-share in every cell."""

    def __init__(self, classes: int, *, width: int = 8) -> None:
        super().__init__()
        self.near = nn.Conv2d(1, width, 3, padding=1, bias=False)
        self.classes = nn.Conv2d(width, classes, 1, bias=False)
        nn.init.zeros_(self.classes.weight)

    def forward(self, target: torch.Tensor) -> torch.Tensor:
        planes = target.reshape(-1, 1, general.SIDE, general.SIDE)
        return self.classes(torch.tanh(self.near(planes))).flatten(2)


class Exported(nn.Module):
    """What the file answers: the chances, and the shifts at the likeliest cell."""

    def __init__(self, focus: Focus, placement: Placement) -> None:
        super().__init__()
        self.focus = focus
        self.placement = placement
        self.register_buffer("cells", torch.arange(general.CELLS), persistent=False)

    def forward(
        self, inputs: torch.Tensor, on_map: torch.Tensor, last_target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_chances = self.focus(inputs, on_map, last_target)
        likeliest = log_chances[:, 1:].argmax(1, keepdim=True)
        return log_chances, self.placement((self.cells == likeliest).float())


@dataclass(frozen=True, kw_only=True)
class Game:
    """One player's 30 s ticks in order: the inputs the general reads and its map."""

    inputs: np.ndarray
    on_map: np.ndarray

    def __post_init__(self) -> None:
        if self.inputs.ndim != 4 or self.inputs.shape[2:] != (general.SIDE, general.SIDE):
            raise ValueError(f"inputs of shape {self.inputs.shape}, not ticks x channels x map")
        if not len(self.inputs):
            raise ValueError("a game without a tick")
        if self.on_map.shape != (general.CELLS,):
            raise ValueError(f"a map of shape {self.on_map.shape}, not {general.CELLS} cells")


def add_to_bundle(
    bundle: Path,
    network: Exported,
    games: Sequence[Game],
    *,
    cut: float,
    record: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write `network` into a general's folder and name it in the manifest, with `games`
    played by PyTorch as test vectors. `record` says where the network comes from, and goes
    under the entry's `provenance`."""
    if not 0 < cut < 1:
        raise ValueError(f"cut {cut} is not between 0 and 1")
    if not games:
        raise ValueError("no game to make test vectors of")
    if _names_a_file(record or {}):
        raise ValueError("the record has a file and its sha256: the bot's build would install it")
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    network = network.eval()
    _write_graph(bundle / FILE, network, games[0])
    vectors = [_played(network, game, cut) for game in games]
    (bundle / VECTORS_FILE).write_text(
        json.dumps({"games": vectors}, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    manifest["focus"] = {
        "file": FILE,
        "sha256": _sha256(bundle / FILE),
        "inputs": list(INPUTS),
        "outputs": list(OUTPUTS),
        "cut": cut,
        "vectors": {
            "file": VECTORS_FILE,
            "sha256": _sha256(bundle / VECTORS_FILE),
            "tolerance": TOLERANCE,
        },
        "provenance": dict(record or {}),
    }
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    check(bundle)
    return manifest["focus"]


def in_bundle(bundle: Path) -> bool:
    return "focus" in json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))


def check(bundle: Path) -> float:
    """Play the test vectors again from the files alone; the largest difference. Raises
    when one is beyond the manifest's tolerance or a decision differs."""
    network = Bundled(bundle)
    entry = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))["focus"]["vectors"]
    if _sha256(bundle / entry["file"]) != entry["sha256"]:
        raise ValueError(f"{entry['file']}: SHA-256 differs from the manifest")
    worst = 0.0
    for game in json.loads((bundle / entry["file"]).read_text(encoding="utf-8"))["games"]:
        inputs = np.array(game["inputs"], np.float32).reshape(game["shape"])
        on_map = np.array(game["on_map"], bool)
        last = NO_PUSH
        for tick, expected in zip(inputs, game["ticks"], strict=True):
            answer = network.answer_channels(tick, on_map, last)
            last = answer.likeliest if answer.chance >= network.cut else NO_PUSH
            if last != expected["target"]:
                raise ValueError(f"focus: target {last}, not PyTorch's {expected['target']}")
            log_chances = np.array(
                [-np.inf if value is None else value for value in expected["log_chances"]]
            )
            shifts = np.array(expected["shifts"], np.float64)
            _require_numbers("PyTorch", log_chances, shifts, on_map)
            _require_numbers("ONNX", answer.log_chances, answer.shifts, on_map)
            possible = np.r_[True, on_map]
            worst = max(
                worst,
                _difference(answer.log_chances[possible], log_chances[possible]),
                _difference(answer.shifts.ravel(), shifts),
            )
    if not worst <= entry["tolerance"]:
        raise ValueError(f"focus: ONNX differs from PyTorch by {worst}")
    return worst


@dataclass(frozen=True, kw_only=True)
class Answer:
    log_chances: np.ndarray
    shifts: np.ndarray
    chances: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "chances", np.exp(self.log_chances[1:]))

    @property
    def chance(self) -> float:
        return float(self.chances.sum())

    @property
    def likeliest(self) -> int:
        return int(self.chances.argmax())


class Bundled:
    """The focus of a general's folder, run from its file by ONNX's reference evaluator."""

    def __init__(self, bundle: Path) -> None:
        from onnx.reference import ReferenceEvaluator

        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        entry = manifest["focus"]
        self.sha256 = _sha256(bundle / entry["file"])
        if self.sha256 != entry["sha256"]:
            raise ValueError(f"{bundle / entry['file']}: SHA-256 differs from the manifest")
        self.cut = float(entry["cut"])
        self.manifest_sha256 = _sha256(bundle / "manifest.json")
        self.classes = tuple(manifest["classes"])
        # by group, as the library stacks them: the order of a JSON object's keys means nothing
        self.channels = [
            general.CHANNELS.index(name)
            for group in ("cells", "static", "global")
            for name in manifest["channels"][group]
        ]
        self._network = ReferenceEvaluator(str(bundle / entry["file"]))

    def answer(self, grid: np.ndarray, last: int) -> Answer:
        """At a tick, from every channel the library makes (channels x cells)."""
        on_map = grid[general.CHANNELS.index("on_map")] > 0
        return self.answer_channels(grid[self.channels], on_map, last)

    def answer_channels(self, inputs: np.ndarray, on_map: np.ndarray, last: int) -> Answer:
        """At a tick, from the channels the network reads."""
        log_chances, shifts = self._network.run(
            None,
            {
                "inputs": inputs.reshape(1, -1, general.SIDE, general.SIDE).astype(np.float32),
                "on_map": on_map[None],
                "last_target": target_map([last]),
            },
        )
        return Answer(log_chances=log_chances[0], shifts=shifts[0])

    def shifts_at(self, target: int) -> np.ndarray:
        """Each class's shifts for a push at `target`, whichever cell is the likeliest."""
        # they depend on the target alone, and on a map of one cell that cell is the likeliest
        inputs = np.zeros((len(self.channels), general.CELLS), np.float32)
        only = np.arange(general.CELLS) == target
        return self.answer_channels(inputs, only, NO_PUSH).shifts


def target_map(targets: Sequence[int]) -> np.ndarray:
    """One row per target: 1 in its cell, zeros for no push."""
    rows = np.asarray(targets)[:, None]
    return (np.arange(general.CELLS) == rows).astype(np.float32)


def _names_a_file(record: Mapping[str, Any]) -> bool:
    return {"file", "sha256"} <= record.keys() or any(
        _names_a_file(value) for value in record.values() if isinstance(value, Mapping)
    )


def _write_graph(path: Path, network: Exported, game: Game) -> None:
    import onnx

    batch = torch.export.Dim.DYNAMIC
    # two rows: the exporter takes a batch of one for a fixed size
    inputs = np.repeat(game.inputs[:1], 2, axis=0)
    program = torch.onnx.export(
        network,
        (
            torch.from_numpy(inputs),
            torch.from_numpy(np.stack([game.on_map] * 2)),
            torch.from_numpy(target_map([NO_PUSH, int(game.on_map.argmax())])),
        ),
        input_names=list(INPUTS),
        output_names=list(OUTPUTS),
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
        dynamic_shapes=({0: batch}, {0: batch}, {0: batch}),
    )
    onnx.checker.check_model(program.model_proto)
    path.write_bytes(serialize_without_debug_info(program.model_proto))


def _played(network: Exported, game: Game, cut: float) -> dict[str, Any]:
    ticks = []
    last = NO_PUSH
    on_map = torch.from_numpy(game.on_map)[None]
    for tick in torch.from_numpy(game.inputs):
        with torch.no_grad():
            log_chances, shifts = network(tick[None], on_map, torch.from_numpy(target_map([last])))
        chance = float(log_chances[0, 1:].exp().sum())
        last = int(log_chances[0, 1:].argmax()) if chance >= cut else NO_PUSH
        ticks.append(
            {
                "chance": chance,
                "target": last,
                "log_chances": [
                    value if np.isfinite(value) else None for value in log_chances[0].tolist()
                ],
                "shifts": shifts.flatten().tolist(),
            }
        )
    return {
        "shape": list(game.inputs.shape),
        "inputs": game.inputs.ravel().tolist(),
        "on_map": game.on_map.astype(int).tolist(),
        "ticks": ticks,
    }


def _indices(names: Sequence[str], among: Sequence[str]) -> torch.Tensor:
    return torch.tensor([list(among).index(name) for name in names], dtype=torch.long)


def _distances() -> torch.Tensor:
    """Between every two cells, as a share of the map's side (cells x cells x 1)."""
    row, column = np.divmod(np.arange(general.CELLS), general.SIDE)
    apart = np.hypot(row[:, None] - row, column[:, None] - column) / general.SIDE
    return torch.from_numpy(apart.astype(np.float32))[:, :, None]


def _require_numbers(
    source: str, log_chances: np.ndarray, shifts: np.ndarray, on_map: np.ndarray
) -> None:
    """A comparison with NaN is neither near nor far, so it has to stop before one."""
    if not np.isfinite(shifts).all():
        raise ValueError(f"focus: {source} shifts a share by a non-finite number")
    if not np.isfinite(log_chances[np.r_[True, on_map]]).all():
        raise ValueError(f"focus: {source} gives a cell on the map, or no push, no finite chance")
    if not np.isneginf(log_chances[np.r_[False, ~on_map]]).all():
        raise ValueError(f"focus: {source} gives a cell off the map a chance")


def _difference(actual: np.ndarray, expected: np.ndarray) -> float:
    return float((np.abs(actual - expected) / np.maximum(1, np.abs(expected))).max())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
