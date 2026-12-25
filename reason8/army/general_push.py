"""What a pushing general answers, checked as the bot's library checks it.

A pushing general is one network that places the army and decides whether the player pushes
and at which enemy start (``push`` in its manifest, docs/reference/army-general-file.md).
It reads one moment: every input of `reason8.army.general.CHANNELS`, the map, and the start
the player pushed at its last tick. The shares it gives are already those of the push.

`check_bundle` compares a general's manifest with its file, and `answer` and `read_answer`
refuse what is no answer. Everything refused raises ValueError, whatever is wrong.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reason8.army import general

OPEN_STARTS = "enemy_starts_uncleared"
#: The target of a player who holds, and what the network is told before the first tick.
NO_TARGET = -1
#: How far from one a class's shares over the map may add up.
SHARE_SUM_TOLERANCE = 1e-3
HORIZONS = len(general.HORIZONS[1:])
#: The library's limits on a general's pings (ai/native/GeneralPings.h).
LARGEST_PING_CAP = 1000
LONGEST_PING_REFILL = 20 * 60 * general.SECOND
PING_LIMITS = {
    "bot_cap_20m": LARGEST_PING_CAP,
    "bot_bucket_cap": LARGEST_PING_CAP,
    "bot_refill_frames": LONGEST_PING_REFILL,
    "team_bucket_cap": LARGEST_PING_CAP,
    "team_refill_frames": LONGEST_PING_REFILL,
}


@dataclass(frozen=True, kw_only=True)
class Tensor:
    dtype: type[np.generic]
    shape: tuple[int, ...]


#: What the network reads and gives, in the manifest's order.
INPUTS = {
    "inputs": Tensor(
        dtype=np.float32, shape=(1, len(general.CHANNELS), general.SIDE, general.SIDE)
    ),
    "on_map": Tensor(dtype=np.float32, shape=(1, general.CELLS)),
    "last_target": Tensor(dtype=np.int64, shape=(1,)),
}
OUTPUTS = {
    "shares": Tensor(
        dtype=np.float32, shape=(1, len(general.PLACED_CLASSES), HORIZONS, general.CELLS)
    ),
    "push_chance": Tensor(dtype=np.float32, shape=(1,)),
    "push_target": Tensor(dtype=np.int64, shape=(1,)),
    "ping_logits": Tensor(dtype=np.float32, shape=(1, len(general.PING_KINDS), general.CELLS)),
}


@dataclass(frozen=True, kw_only=True)
class Answer:
    shares: np.ndarray  # classes x horizons x cells
    chance: float
    target: int
    ping_logits: np.ndarray  # kinds x cells


def load_network(path: Path) -> Any:
    """ONNX's reference evaluator of the network's file."""
    from onnx.reference import ReferenceEvaluator

    try:
        return ReferenceEvaluator(str(path))
    except Exception as error:  # what a damaged graph raises depends on the node it meets
        raise ValueError(f"{path}: cannot be run: {type(error).__name__}: {error}") from error


def answer(
    network: Any, inputs: np.ndarray, on_map: np.ndarray, last_target: int, *, cut: float
) -> Answer:
    """What `network`, an evaluator with ONNX's ``run``, answers for one moment."""
    if not NO_TARGET <= last_target < general.CELLS:
        raise ValueError(f"general: the last target {last_target} is no cell of the grid")
    given = {
        "inputs": np.asarray(inputs, np.float32).reshape(INPUTS["inputs"].shape),
        "on_map": np.asarray(on_map, np.float32).reshape(INPUTS["on_map"].shape),
        "last_target": np.array([last_target], np.int64),
    }
    try:
        outputs = network.run(list(OUTPUTS), given)
    except Exception as error:  # as in `load_network`: some nodes fail only on their inputs
        raise ValueError(
            f"general: the network does not run: {type(error).__name__}: {error}"
        ) from error
    return read_answer(dict(zip(OUTPUTS, outputs, strict=True)), given, cut=cut)


def read_answer(
    outputs: Mapping[str, Any], given: Mapping[str, np.ndarray], *, cut: float
) -> Answer:
    """The outputs of one moment, checked against the inputs they answer."""
    for name, wanted in OUTPUTS.items():
        require_tensor(name, outputs[name], wanted)
    found = Answer(
        shares=outputs["shares"][0],
        chance=float(outputs["push_chance"][0]),
        target=int(outputs["push_target"][0]),
        ping_logits=outputs["ping_logits"][0],
    )
    on_map = given["on_map"][0] > 0
    check_shares(found.shares, on_map)
    starts = given["inputs"][0, general.CHANNELS.index(OPEN_STARTS)].ravel()
    check_push(found, (starts > 0) & on_map, cut)
    if not np.isfinite(found.ping_logits[:, on_map]).all():
        raise ValueError("general: non-finite ping logit on the map")
    return found


def require_tensor(name: str, value: Any, wanted: Tensor) -> None:
    dtype, shape = getattr(value, "dtype", None), getattr(value, "shape", None)
    if dtype != wanted.dtype or shape != wanted.shape:
        raise ValueError(
            f"general: {name} is {dtype} {shape}, not {np.dtype(wanted.dtype)} {wanted.shape}"
        )


def check_shares(shares: np.ndarray, on_map: np.ndarray) -> None:
    if not np.isfinite(shares).all() or (shares < 0).any():
        raise ValueError("general: a share that is no share")
    if (shares[..., ~on_map] != 0).any():
        raise ValueError("general: a cell off the map has a share")
    if (np.abs(shares.sum(axis=-1) - 1) > SHARE_SUM_TOLERANCE).any():
        raise ValueError("general: a class's shares do not add up to one")


def check_push(found: Answer, open_starts: np.ndarray, cut: float) -> None:
    if not 0 <= found.chance <= 1:
        raise ValueError(f"general: the push chance is {found.chance}")
    pushes = bool(found.chance >= np.float32(cut) and open_starts.any())
    if (found.target != NO_TARGET) != pushes:
        raise ValueError("general: the push does not follow from its chance and the cut")
    if pushes and not (0 <= found.target < general.CELLS and open_starts[found.target]):
        raise ValueError(f"general: a push at cell {found.target}, no enemy start uncleared")


def check_bundle(directory: Path) -> float | None:
    """The chance from which the general in `directory` pushes, None for a plain general.
    The network's file has to hold the cut its manifest gives, since the library learns of
    another one only from an answer that gives it away, in the middle of a game."""
    path = directory / "manifest.json"
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: cannot be read: {error}") from error
    cut = cut_of(manifest)
    if cut is not None:
        check_graph(directory / manifest["general"]["file"], cut)
    return cut


def cut_of(manifest: Any) -> float | None:
    """The chance from which the general of `manifest` pushes, None for a plain general."""
    if not isinstance(manifest, Mapping):
        raise ValueError("the manifest is not an object")
    if "push" not in manifest:
        return None
    push = manifest["push"]
    cut = push.get("cut") if isinstance(push, Mapping) else None
    if not _number(cut) or not 0 < cut < 1 or not 0 < np.float32(cut) < 1:
        raise ValueError(f"the manifest's push has the cut {cut!r}, not a chance between 0 and 1")
    entry = manifest.get("general")
    if (
        not isinstance(entry, Mapping)
        or entry.get("inputs") != list(INPUTS)
        or entry.get("outputs") != list(OUTPUTS)
    ):
        raise ValueError("the manifest names other inputs or outputs than a pushing general's")
    if not isinstance(entry.get("file"), str):
        raise ValueError("the manifest names no file of the general")
    if manifest.get("classes") != list(general.PLACED_CLASSES):
        raise ValueError("the manifest's classes are not the ones a pushing general places")
    groups = manifest.get("channels")
    channels = {
        "cells": list(general.CELL_CHANNELS),
        "static": list(general.STATIC),
        "global": list(general.GLOBAL),
    }
    if groups != channels:
        raise ValueError("a pushing general reads every channel the library makes")
    _check_ping_settings(manifest.get("pings"))
    return float(cut)


def check_graph(path: Path, cut: float) -> None:
    """The network's file has the inputs and outputs of a pushing general and `cut` in it."""
    graph = _read_graph(path)
    initialized = {value.name for value in graph.initializer}
    inputs = [port for port in graph.input if port.name not in initialized]
    for role, ports, contract in (("input", inputs, INPUTS), ("output", graph.output, OUTPUTS)):
        if sorted(port.name for port in ports) != sorted(contract):
            raise ValueError(f"{path}: has other {role}s than a pushing general's")
        for port in ports:
            _check_port(path, port, contract[port.name])
    held = _cut_in(path, graph)
    if held != np.float32(cut):
        raise ValueError(f"{path}: pushes from the chance {held!s}, its manifest says {cut}")


def graph_cut(path: Path) -> float:
    """The cut inside the network's file, as a decimal that reads back as the same single."""
    return float(str(_cut_in(path, _read_graph(path))))


def _read_graph(path: Path) -> Any:
    import onnx
    from google.protobuf.message import DecodeError

    try:
        return onnx.load(path).graph
    except (OSError, ValueError, DecodeError, onnx.checker.ValidationError) as error:
        raise ValueError(f"{path}: cannot be read as a network: {error}") from error


def _cut_in(path: Path, graph: Any) -> np.float32:
    import onnx

    named = [value for value in graph.initializer if value.name.rpartition(".")[2] == "cut"]
    try:
        found = [onnx.numpy_helper.to_array(value) for value in named]
    except Exception as error:  # what a damaged tensor raises depends on its type and data
        raise ValueError(
            f"{path}: its cut cannot be read: {type(error).__name__}: {error}"
        ) from error
    if len(found) != 1 or found[0].size != 1 or found[0].dtype != np.float32:
        raise ValueError(f"{path}: holds {len(found)} cuts, not one single-precision number")
    return found[0].reshape(-1)[0]


def _check_port(path: Path, port: Any, wanted: Tensor) -> None:
    """A dimension the graph leaves open fits any size, as it does in the library."""
    import onnx

    tensor = port.type.tensor_type
    kind = onnx.helper.np_dtype_to_tensor_dtype(np.dtype(wanted.dtype))
    sizes = [size.dim_value if size.HasField("dim_value") else None for size in tensor.shape.dim]
    fits = len(sizes) == len(wanted.shape) and all(
        size in (None, expected) for size, expected in zip(sizes, wanted.shape, strict=True)
    )
    if tensor.elem_type != kind or not fits:
        raise ValueError(
            f"{path}: {port.name} is not a tensor of {np.dtype(wanted.dtype)} {wanted.shape}"
        )


def _check_ping_settings(pings: Any) -> None:
    if not isinstance(pings, Mapping):
        raise ValueError("the manifest has no pings, which a pushing general answers")
    if pings.get("kinds") != list(general.PING_KINDS):
        raise ValueError("the manifest's ping kinds are not the library's")
    if pings.get("labels") != list(general.PING_LABELS):
        raise ValueError("the manifest's ping labels are not the library's")
    thresholds = pings.get("thresholds")
    if (
        not isinstance(thresholds, Sequence)
        or len(thresholds) != len(general.PING_KINDS)
        or not all(
            _number(value) and 0.5 <= value < 1 and np.float32(value) < 1 for value in thresholds
        )
    ):
        raise ValueError(f"the manifest's ping thresholds are {thresholds}, not one per kind")
    for name, largest in PING_LIMITS.items():
        limit = pings.get(name)
        if not isinstance(limit, int) or isinstance(limit, bool) or not 0 < limit <= largest:
            raise ValueError(f"the manifest's ping limit {name} is {limit!r}, not 1 to {largest}")


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
