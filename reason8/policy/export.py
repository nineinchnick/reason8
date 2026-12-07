"""The policy's file for the bot's library, and the test vectors the library is checked with.

The library evaluates the network in plain C++ (``ai/native/Policy.h``), without PyTorch.
`export` writes a trained network (`reason8.policy.training`) to a file it reads itself,
format ``reason8.neural-policy/1``:

- the magic bytes ``R8POLICY``, then the length of the header as a little-endian 32-bit
  number;
- the header, JSON: the network's shape, what its inputs are (the answers, the vector's
  numbers and categories by name, the unit types of the entities, the extractors, the
  work tasks), for a network with the factory queue's heads the units each quantity
  bucket queues (``factory_queue.units``), for one with the factory visits' heads how
  often a busy factory is asked, how many slots of its queue the network sees and the
  units each ``remove`` class takes off (``factory_visits``), the samples' sizes and the
  state format of their entities
  (``state_format``, `reason8.context.entities.state_format`: the library gives the model
  the entities of that format; a file without it is of format 7), the skill quantiles of
  training, and for every tensor its name, shape and where its numbers start;
- the numbers of every tensor, little-endian 32-bit floats, row-major.

`write_vectors` writes test vectors: decisions with their inputs, encoded as
`reason8.policy.samples` stores a sample, and every head's logits as the network computes
them in PyTorch. Without a model it makes a small network with random weights and random
inputs, written to ``tests/models/`` and checked by every build of the library
(``ai/native/test_policy.cpp``); with a model, steps of the validation samples, written
next to the model file.
"""

from __future__ import annotations

import json
import struct
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reason8.context import inputs_and_answers
from reason8.context.entities import RADAR_BLIP, state_format
from reason8.headless.tables import WORK_TASKS
from reason8.paths import data_dir
from reason8.policy import factory_queue, factory_visits, network, samples, training

FORMAT = "reason8.neural-policy/1"
MAGIC = b"R8POLICY"
SUFFIX = ".r8policy"
VECTORS = Path(__file__).resolve().parents[2] / "tests" / "models" / "policy_vectors.json"
#: Logits are written with this many significant digits, and compared within this much.
DIGITS = 7
TOLERANCE = 2e-4


def table_state_format(table: str) -> int:
    """The state format of the entities of the policy table named `table` in the data
    directory, which says what the library must give a model trained on it."""
    directory = data_dir() / "datasets" / table
    if not (directory / "manifest.json").is_file():
        raise SystemExit(
            f"no policy table at {directory}: the model's file names the state format of the "
            "entities it was trained on, which the table's timelines tell"
        )
    return state_format(directory)


def _header(
    model: network.Policy,
    inputs: Mapping[str, Any],
    extra: Mapping[str, Any],
    entities_format: int | None = None,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    tensors, arrays, offset = [], [], 0
    for name, tensor in model.state_dict().items():
        array = np.ascontiguousarray(tensor.detach().cpu().float().numpy(), dtype="<f4")
        tensors.append({"name": name, "shape": list(array.shape), "offset": offset})
        arrays.append(array)
        offset += array.size
    header = {
        "format": FORMAT,
        "shape": model.shape.to_json(),
        "inputs": {
            "answers": list(inputs["answers"]),
            "numeric": list(inputs["numeric"]),
            "categorical": [[name, list(values)] for name, values in inputs["categorical"].items()],
            "unit_types": list(inputs["unit_types"]),
            "extractors": list(inputs["extractors"]),
            "radar_blip": RADAR_BLIP,
            "work_tasks": list(WORK_TASKS),
        },
        "settings": {
            "max_units": samples.MAX_UNITS,
            "max_features": samples.MAX_FEATURES,
            "max_spots": samples.MAX_SPOTS,
            "sequence": samples.SEQUENCE,
            "grid": samples.GRID,
            "cell": samples.CELL,
            "distance_scale": network.DISTANCE_SCALE,
        },
        **extra,
        "tensors": tensors,
        "floats": offset,
    }
    if entities_format is not None:
        header["settings"]["state_format"] = entities_format
    if model.shape.quantities > 0:
        units = list(inputs.get("queue_units", []))
        if len(units) != model.shape.quantities:
            raise ValueError(
                f"the network has {model.shape.quantities} quantity buckets, the samples "
                f"{len(units)}"
            )
        header["factory_queue"] = {"units": units}
    if model.shape.queue_slots > 0:
        header["factory_visits"] = visits_header(model.shape)
    return header, arrays


def visits_header(shape: network.Shape) -> dict[str, Any]:
    """What the library needs to play the factory visits' heads: how often it asks a busy
    factory, the slots of the queue the network sees, and the units each ``remove`` class
    takes off a slot (0 none, -1 every unit of it)."""
    if shape.remove_classes != factory_visits.REMOVE_CLASSES:
        raise ValueError(
            f"the network has {shape.remove_classes} remove classes, the library's samples "
            f"{factory_visits.REMOVE_CLASSES}"
        )
    return {
        "poll_frames": factory_visits.POLL_FRAMES,
        "queue_slots": shape.queue_slots,
        "remove_units": [0, *factory_queue.UNITS, -1],
    }


def write_file(
    path: Path,
    model: network.Policy,
    inputs: Mapping[str, Any],
    extra: Mapping[str, Any],
    entities_format: int | None = None,
) -> int:
    """Write `model` with its `inputs` (``Inputs`` of the samples' manifest) to `path`,
    its entities of the state format `entities_format` (not said: format 7); the bytes
    written."""
    header, arrays = _header(model, inputs, extra, entities_format)
    text = json.dumps(header, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(MAGIC)
        file.write(struct.pack("<I", len(text)))
        file.write(text)
        for array in arrays:
            file.write(array.tobytes())
    return path.stat().st_size


def skill_quantiles(inputs_file: Path | None = None) -> dict[str, float]:
    """The skill quantiles of the definition of the policy's inputs and answers
    (`reason8.context.inputs_and_answers`; the bot plays with the 0.9 quantile by
    default)."""
    return dict(inputs_and_answers.load(inputs_file).skill_quantiles)


def export(
    model_path: Path, samples_dir: Path, out: Path, inputs_file: Path | None = None
) -> dict[str, Any]:
    """Write the policy `model_path` (with the inputs of the samples in `samples_dir` and
    the skill quantiles of `inputs_file`, by default the one the models share) to `out`;
    what was written."""
    model, document = training.load(model_path, torch.device("cpu"))
    manifest = json.loads((samples_dir / "manifest.json").read_text())
    extra = {
        "name": document["name"],
        "skill_quantiles": skill_quantiles(inputs_file),
        "training": {
            "trained_at": document["training"]["trained_at"],
            "code": document["training"]["code"],
            "samples": document["samples"]["directory"],
            "weights": document["training"]["weights"],
            "multiply_adds": document["training"]["multiply_adds"],
        },
    }
    entities_format = table_state_format(manifest["policy_table"])
    inputs = {**manifest["inputs"], "queue_units": training.queue_units(manifest)}
    size = write_file(out, model, inputs, extra, entities_format)
    return {
        "file": str(out),
        "bytes": size,
        "weights": network.weights(model),
        "state_format": entities_format,
    }


# --- test vectors


#: The factory's queue, in the samples of a network with the factory visits' heads.
QUEUE_ARRAYS = ("queue_what", "queue_units", "factory_repeat", "factory_since")
SAMPLE_ARRAYS = (
    "numeric",
    "categorical",
    "units_type",
    "units_side",
    "units_task",
    "units_dx",
    "units_dz",
    "units_health",
    "units_build",
    "units_age",
    "units_flags",
    "features_dx",
    "features_dz",
    "features_metal",
    "features_energy",
    "features_wreck",
    "features_present",
    "spots_dx",
    "spots_dz",
    "spots_metal",
    "spots_state",
)


def _rounded(values: np.ndarray) -> list[float]:
    return [float(f"{value:.{DIGITS}g}") for value in values.astype(np.float64).ravel()]


def _counts(sample: Mapping[str, np.ndarray]) -> tuple[int, int, int]:
    units = int(((sample["units_flags"] & samples.UNIT_PRESENT) > 0).sum())
    features = int((sample["features_present"] > 0).sum())
    spots = int((sample["spots_state"] >= 0).sum())
    return units, features, spots


def decision_vectors(
    model: network.Policy, batch: Mapping[str, np.ndarray], orders: int
) -> list[dict[str, Any]]:
    """The vectors of every sample of `batch` (arrays of `reason8.policy.samples`, with
    ``orders_what``, ``orders_dx``, ``orders_dz`` and ``orders_has_place``): its inputs and,
    for each of its first `orders` orders given the orders before it, every head's logits,
    the cell's around the anchor the network finds most likely."""
    tensors = {name: torch.from_numpy(np.ascontiguousarray(array)) for name, array in batch.items()}
    with torch.no_grad():
        out = model(tensors)
        anchors = out["anchor"].argmax(-1)
        cells = model.cell_logits(out["given"], out["anchor_entities"], anchors)
    found = []
    for sample in range(batch["numeric"].shape[0]):
        row = {name: batch[name][sample] for name in batch}
        units, features, spots = _counts(row)
        inputs: dict[str, Any] = {
            "numeric": _rounded(row["numeric"].astype(np.float32)),
            "categorical": row["categorical"].tolist(),
        }
        for name in SAMPLE_ARRAYS[2:]:
            count = {"units": units, "features": features, "spots": spots}[name.split("_")[0]]
            values = row[name][:count]
            inputs[name] = (
                _rounded(values.astype(np.float32)) if values.dtype.kind == "f" else values.tolist()
            )
        visits: dict[str, Any] = {}
        if model.shape.queue_slots > 0:
            slots = int((row["queue_what"] >= 0).sum())
            inputs["queue_what"] = row["queue_what"][:slots].tolist()
            inputs["queue_units"] = row["queue_units"][:slots].tolist()
            inputs["factory_repeat"] = int(row["factory_repeat"])
            inputs["factory_since"] = float(row["factory_since"])
            visits = {
                "act": _rounded(out["act"][sample].numpy()),
                "adds": _rounded(out["adds"][sample].numpy()),
                "visit_repeat": _rounded(out["visit_repeat"][sample].numpy()),
                "remove": _rounded(out["remove"][sample, :slots].numpy()),
            }
        decisions = []
        for order in range(orders):
            if row["orders_what"][order] < 0:
                break
            decisions.append(
                {
                    "answer": int(row["orders_what"][order]),
                    "dx": int(row["orders_dx"][order]),
                    "dz": int(row["orders_dz"][order]),
                    "has_place": int(row["orders_has_place"][order]),
                    "anchor": int(anchors[sample, order]),
                    "what": _rounded(out["what"][sample, order].numpy()),
                    "stop": _rounded(out["stop"][sample, order].numpy()),
                    "facing": _rounded(out["facing"][sample, order].numpy()),
                    "target": _rounded(out["target"][sample, order].numpy()),
                    "spot": _rounded(out["spot"][sample, order].numpy()),
                    "anchors": _rounded(out["anchor"][sample, order].numpy()),
                    "cell": _rounded(cells[sample, order].numpy()),
                    **(
                        {
                            "quantity": _rounded(out["quantity"][sample, order].numpy()),
                            "repeat": _rounded(out["repeat"][sample, order].numpy()),
                        }
                        if model.shape.quantities > 0
                        else {}
                    ),
                }
            )
        found.append({"inputs": inputs, **visits, "orders": decisions})
    return found


def synthetic_model(seed: int = 1) -> tuple[network.Policy, dict[str, Any]]:
    """A small network with random weights, and inputs named to go with it."""
    generator = torch.Generator().manual_seed(seed)
    categorical = {"faction": ["Armada", "Cortex"], "builder_kind": ["commander", "factory"]}
    inputs = {
        "answers": ["armmex", "armsolar", "armwin", "armlab", "armck", "assist", "reclaim"],
        "numeric": ["time_s", "metal", "energy", "own_done_mex", "skill"],
        "categorical": categorical,
        "unit_types": ["armcom", "armmex", "armsolar", "corak", RADAR_BLIP, "armck"],
        "extractors": ["armmex"],
        "queue_units": [1, 5, 20],
    }
    shape = network.Shape(
        answers=len(inputs["answers"]),
        unit_types=len(inputs["unit_types"]),
        roles=3,
        numeric=len(inputs["numeric"]),
        categories=tuple(len(values) + 1 for values in categorical.values()),
        entity=8,
        entity_hidden=6,
        type_embedding=4,
        answer_embedding=5,
        vector=7,
        strategy=4,
        torso=12,
        query=4,
        cell_hidden=6,
        use_strategy=False,
        quantities=3,
        queue_slots=factory_visits.QUEUE_SLOTS,
        remove_classes=factory_visits.REMOVE_CLASSES,
    )
    torch.manual_seed(seed)
    model = network.Policy(shape)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
        model.set_normalisation(
            torch.randn(shape.numeric, generator=generator),
            torch.rand(shape.numeric, generator=generator) + 0.5,
        )
    return model.eval(), inputs


def synthetic_batch(inputs: Mapping[str, Any], count: int, seed: int = 2) -> dict[str, np.ndarray]:
    """`count` samples of random inputs: a few dozen units, features and spots each, some
    of every kind (radar blips, unknown health, wrecks, orders with and without places),
    factory queues of 0 to `factory_visits.QUEUE_SLOTS` slots, the last sample's empty."""
    random = np.random.default_rng(seed)
    arrays = samples._empty(count)
    arrays["numeric"] = samples.signed_log(
        random.normal(0, 200, (count, len(inputs["numeric"]))).astype(np.float32)
    ).astype(np.float16)
    arrays["categorical"] = np.stack(
        [random.integers(0, len(values) + 1, count) for values in inputs["categorical"].values()],
        axis=1,
    ).astype(np.int16)
    types = len(inputs["unit_types"])
    for sample in range(count):
        units = int(random.integers(0, 40))
        features = int(random.integers(0, 60))
        spots = int(random.integers(1, 30))
        arrays["units_type"][sample, :units] = random.integers(0, types, units)
        arrays["units_side"][sample, :units] = random.integers(0, 3, units)
        arrays["units_task"][sample, :units] = random.integers(-1, len(WORK_TASKS), units)
        arrays["units_dx"][sample, :units] = random.integers(-3000, 3000, units)
        arrays["units_dz"][sample, :units] = random.integers(-3000, 3000, units)
        health = random.integers(0, 101, units)
        health[random.random(units) < 0.3] = samples.HEALTH_UNKNOWN
        arrays["units_health"][sample, :units] = health
        arrays["units_build"][sample, :units] = random.integers(0, 101, units)
        arrays["units_age"][sample, :units] = random.integers(0, 80, units)
        arrays["units_flags"][sample, :units] = samples.UNIT_PRESENT | random.integers(0, 16, units)
        arrays["features_dx"][sample, :features] = random.integers(-2000, 2000, features)
        arrays["features_dz"][sample, :features] = random.integers(-2000, 2000, features)
        arrays["features_metal"][sample, :features] = random.exponential(50, features)
        arrays["features_energy"][sample, :features] = random.exponential(100, features)
        wreck = random.integers(0, types, features)
        wreck[random.random(features) < 0.6] = -1
        arrays["features_wreck"][sample, :features] = wreck
        arrays["features_present"][sample, :features] = 1
        arrays["spots_dx"][sample, :spots] = random.integers(-5000, 5000, spots)
        arrays["spots_dz"][sample, :spots] = random.integers(-5000, 5000, spots)
        arrays["spots_metal"][sample, :spots] = random.uniform(1, 20, spots)
        arrays["spots_state"][sample, :spots] = random.integers(0, 4, spots)
        orders = int(random.integers(1, 4))
        arrays["orders_what"][sample, :orders] = random.integers(0, len(inputs["answers"]), orders)
        has = random.random(orders) < 0.7
        arrays["orders_has_place"][sample, :orders] = has
        arrays["orders_dx"][sample, :orders] = np.where(has, random.integers(-800, 800, orders), 0)
        arrays["orders_dz"][sample, :orders] = np.where(has, random.integers(-800, 800, orders), 0)
        slots = int(random.integers(0, factory_visits.QUEUE_SLOTS + 1))
        if sample == count - 1:
            slots = 0  # one sample of another builder than a factory: no queue, no last order
        answers = len(inputs["answers"])
        arrays["queue_what"][sample, :slots] = random.integers(0, answers, slots)
        arrays["queue_units"][sample, :slots] = random.integers(1, 120, slots)
        arrays["factory_repeat"][sample] = random.integers(0, 2)
        arrays["factory_since"][sample] = -1.0 if slots == 0 else random.uniform(0, 300)
    return arrays


def validation_batch(samples_dir: Path, count: int) -> dict[str, np.ndarray]:
    """The first `count` steps of the first validation chunk of the samples."""
    part = sorted((samples_dir / "validation").iterdir())[0]
    names = [*SAMPLE_ARRAYS, "orders_what", "orders_dx", "orders_dz", "orders_has_place"]
    if (part / "queue_what.npy").is_file():
        names += QUEUE_ARRAYS
    return {name: np.load(part / f"{name}.npy", mmap_mode="r")[:count].copy() for name in names}


def write_vectors(
    out: Path,
    model_path: Path | None = None,
    samples_dir: Path | None = None,
    inputs_file: Path | None = None,
    count: int | None = None,
) -> dict[str, Any]:
    """Test vectors at `out`: with `model_path`, its decisions on the first steps of the
    validation samples, the model exported next to it (`export`); without, a small random
    network on random inputs, its file next to the vectors."""
    started = time.monotonic()
    if model_path is None:
        model, inputs = synthetic_model()
        batch = synthetic_batch(inputs, count or 4)
        model_file = out.with_suffix(SUFFIX)
        write_file(model_file, model, inputs, {"name": "synthetic", "skill_quantiles": {}})
    else:
        assert samples_dir is not None
        model_file = model_path.with_suffix(SUFFIX)
        export(model_path, samples_dir, model_file, inputs_file)
        model, _ = training.load(model_path, torch.device("cpu"))
        batch = validation_batch(samples_dir, count or 64)
    document = {
        "model_file": model_file.name,
        "tolerance": TOLERANCE,
        "decisions": decision_vectors(model, batch, orders=2),
    }
    out.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    return {
        "vectors": str(out),
        "model_file": str(model_file),
        "decisions": len(document["decisions"]),
        "seconds": time.monotonic() - started,
    }


def check_vectors(path: Path) -> bool:
    """Whether the vectors at `path` still hold for the network they were written with:
    the exported file read back gives the same logits (for `reason8 policy vectors`)."""
    document = json.loads(path.read_text())
    model = read_file(path.parent / document["model_file"])
    batch = batch_of(document["decisions"])
    found = decision_vectors(model, batch, orders=2)
    for written, now in zip(document["decisions"], found, strict=True):
        for head in ("act", "adds", "remove", "visit_repeat"):
            if head in written and not np.allclose(written[head], now[head], rtol=1e-3, atol=1e-3):
                return False
        for first, second in zip(written["orders"], now["orders"], strict=True):
            heads = ["what", "stop", "facing", "target", "spot", "anchors", "cell"]
            heads += [head for head in ("quantity", "repeat") if head in first]
            for head in heads:
                # Loose enough for another processor's arithmetic: the same file gives
                # logits that differ in the fifth digit between machines.
                if not np.allclose(first[head], second[head], rtol=1e-3, atol=1e-3):
                    return False
    return True


def read_header(path: Path) -> dict[str, Any]:
    """The header of a policy file written by `write_file`."""
    with path.open("rb") as file:
        data = file.read(len(MAGIC) + 4)
        if data[: len(MAGIC)] != MAGIC:
            raise ValueError(f"{path}: not a policy file")
        (length,) = struct.unpack_from("<I", data, len(MAGIC))
        return json.loads(file.read(length))


def read_file(path: Path) -> network.Policy:
    """The network of a policy file written by `write_file`."""
    data = path.read_bytes()
    if data[: len(MAGIC)] != MAGIC:
        raise ValueError(f"{path}: not a policy file")
    (length,) = struct.unpack_from("<I", data, len(MAGIC))
    start = len(MAGIC) + 4
    header = json.loads(data[start : start + length])
    numbers = np.frombuffer(data, dtype="<f4", offset=start + length)
    shape = network.Shape.from_json(header["shape"])
    model = network.Policy(shape)
    state = {}
    for tensor in header["tensors"]:
        size = int(np.prod(tensor["shape"])) if tensor["shape"] else 1
        values = numbers[tensor["offset"] : tensor["offset"] + size]
        state[tensor["name"]] = torch.from_numpy(values.reshape(tensor["shape"]).copy())
    model.load_state_dict(state)
    return model.eval()


def batch_of(decisions: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """The sample arrays of vectors' decisions (their inputs and orders)."""
    arrays = samples._empty(len(decisions))
    arrays["numeric"] = np.array([d["inputs"]["numeric"] for d in decisions], np.float16)
    arrays["categorical"] = np.array([d["inputs"]["categorical"] for d in decisions], np.int16)
    for sample, decision in enumerate(decisions):
        for name in SAMPLE_ARRAYS[2:]:
            values = decision["inputs"][name]
            arrays[name][sample, : len(values)] = values
        if "queue_what" in decision["inputs"]:
            slots = len(decision["inputs"]["queue_what"])
            for name in ("queue_what", "queue_units"):
                arrays[name][sample, :slots] = decision["inputs"][name]
            arrays["factory_repeat"][sample] = decision["inputs"]["factory_repeat"]
            arrays["factory_since"][sample] = decision["inputs"]["factory_since"]
        for order, given in enumerate(decision["orders"]):
            arrays["orders_what"][sample, order] = given["answer"]
            arrays["orders_dx"][sample, order] = given["dx"]
            arrays["orders_dz"][sample, order] = given["dz"]
            arrays["orders_has_place"][sample, order] = given["has_place"]
    return arrays
