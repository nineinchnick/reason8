"""The army model's file for the bot's library, and the test vectors the library is checked
with.

The library evaluates the army model in plain C++ (``ai/native/ArmyModel.h``) with the
building blocks of the builders' policy (``ai/native/Network.h``), without PyTorch.
`export` writes a trained model (`reason8.army.training`) to a file it reads itself, format
``reason8.army-model/1``, a sibling of the policy's (`reason8.policy.export`):

- the magic bytes ``R8ARMYMD``, then the length of the header as a little-endian 32-bit
  number;
- the header, JSON: the network's shape, what its inputs are (the answers and commands, the
  threat's features, the vector's numbers and categories by name, the unit types of the
  entities and the class of each, the radar blip's type, the current orders' commands),
  the samples' sizes and the state format of their entities (``state_format``, as in the
  policy's file), the skill quantiles of training, and for every tensor its name, shape
  and where its numbers start;
- the numbers of every tensor, little-endian 32-bit floats, row-major (the class of each
  unit type, an integer buffer, as floats too).

`write_vectors` writes test vectors: decisions with their inputs, encoded as
`reason8.army.samples` stores a sample, and every head's logits as the network computes
them in PyTorch. Without a model it makes a small network with random weights and random
inputs, written to ``tests/models/`` and checked by every build of the library
(``ai/native/test_army.cpp``); with a model, the first points of the validation samples,
written next to the model file.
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

from reason8.army import network, samples, training
from reason8.context.army_loader import CLASS_INDEX, ORDER_COMMANDS, THREAT_KINDS
from reason8.paths import data_dir
from reason8.policy.export import skill_quantiles, table_state_format

FORMAT = "reason8.army-model/2"
MAGIC = b"R8ARMYMD"
SUFFIX = ".r8army"
VECTORS = Path(__file__).resolve().parents[2] / "tests" / "models" / "army_vectors.json"
#: Logits are written with this many significant digits, and compared within this much.
DIGITS = 7
TOLERANCE = 2e-4
#: The fixed arrays of a sample the network reads, besides the entities.
SAMPLE_FIXED = ("threat", "frame", "base_dx", "base_dz", "vector_index", "vector_age")


def _header(
    model: network.ArmyModel,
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
            "answers": list(samples.ANSWERS),
            "commands": list(samples.COMMANDS),
            # the moment's features
            "threat_features": list(samples.MOMENT_FEATURES),
            "threat_numbers": list(network.THREAT_NUMBERS),
            "threat_kinds": list(THREAT_KINDS),
            "numeric": list(inputs["numeric"]),
            "categorical": [[name, list(values)] for name, values in inputs["categorical"].items()],
            "unit_types": list(inputs["unit_types"]),
            "type_class": [int(value) for value in inputs["type_class"]],
            "radar_type": int(inputs["radar_type"]),
            "classes": list(CLASS_INDEX),
            "order_commands": list(ORDER_COMMANDS),
        },
        "settings": {
            "limits": dict(samples.LIMITS),
            "grid": network.GRID,
            "cell": network.CELL,
            "distance_scale": network.DISTANCE_SCALE,
            "max_kept_groups": samples.MAX_KEPT_GROUPS,
            "remembered_age_unit": samples.REMEMBERED_AGE_UNIT,
            "health_unknown": samples.HEALTH_UNKNOWN,
            "special_anchors": network.SPECIAL_ANCHORS,
            "anchor_groups": list(model.shape.anchor_groups()),
            "max_gestures": samples.MAX_GESTURES,
        },
        **extra,
        "tensors": tensors,
        "floats": offset,
    }
    if entities_format is not None:
        header["settings"]["state_format"] = entities_format
    return header, arrays


def write_file(
    path: Path,
    model: network.ArmyModel,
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


def export(
    model_path: Path, samples_dir: Path, out: Path, inputs_file: Path | None = None
) -> dict[str, Any]:
    """Write the army model `model_path` (with the inputs of the samples in `samples_dir`
    and the skill quantiles of `inputs_file`, by default the definition of the inputs and
    answers whose vector it shares) to `out`; what was written."""
    model, document = training.load(model_path, torch.device("cpu"))
    inputs = json.loads((samples_dir / "inputs.json").read_text())
    extra = {
        "name": document["name"],
        "skill_quantiles": skill_quantiles(inputs_file),
        "training": {
            "trained_at": document["training"]["trained_at"],
            "code": document["training"]["code"],
            "samples": document["samples"]["directory"],
            "weights": network.weights(model),
            "multiply_adds": network.multiply_adds(model.shape),
        },
    }
    # the army table's entities are those of the policy table it was built on
    army_table = json.loads((samples_dir / "manifest.json").read_text())["army_table"]
    army_manifest = data_dir() / "datasets" / army_table / "manifest.json"
    if not army_manifest.is_file():
        raise SystemExit(f"no army table at {army_manifest.parent}: it names its policy table")
    entities_format = table_state_format(
        json.loads(army_manifest.read_text())["policy_table"]["name"]
    )
    size = write_file(out, model, inputs, extra, entities_format)
    return {
        "file": str(out),
        "bytes": size,
        "weights": network.weights(model),
        "state_format": entities_format,
    }


def read_header(path: Path) -> dict[str, Any]:
    """The header of an army model file written by `write_file`."""
    with path.open("rb") as file:
        data = file.read(len(MAGIC) + 4)
        if data[: len(MAGIC)] != MAGIC:
            raise ValueError(f"{path}: not an army model file")
        (length,) = struct.unpack_from("<I", data, len(MAGIC))
        return json.loads(file.read(length))


def read_file(path: Path) -> network.ArmyModel:
    """The network of an army model file written by `write_file`."""
    data = path.read_bytes()
    if data[: len(MAGIC)] != MAGIC:
        raise ValueError(f"{path}: not an army model file")
    (length,) = struct.unpack_from("<I", data, len(MAGIC))
    start = len(MAGIC) + 4
    header = json.loads(data[start : start + length])
    numbers = np.frombuffer(data, dtype="<f4", offset=start + length)
    model = network.ArmyModel(network.Shape.from_json(header["shape"]))
    state = {}
    for tensor in header["tensors"]:
        size = int(np.prod(tensor["shape"])) if tensor["shape"] else 1
        values = numbers[tensor["offset"] : tensor["offset"] + size].reshape(tensor["shape"])
        if tensor["name"].endswith("type_class"):
            state[tensor["name"]] = torch.from_numpy(values.astype(np.int64))
        else:
            state[tensor["name"]] = torch.from_numpy(values.copy())
    model.load_state_dict(state)
    return model.eval()


# --- test vectors


def _rounded(values: np.ndarray | torch.Tensor) -> list[float]:
    if isinstance(values, torch.Tensor):
        values = values.detach().numpy()
    return [float(f"{value:.{DIGITS}g}") for value in np.asarray(values, np.float64).ravel()]


def _fields(group: str) -> list[str]:
    return list(samples.FIELDS[group])


def decision_vectors(
    model: network.ArmyModel, batch: Mapping[str, np.ndarray]
) -> list[dict[str, Any]]:
    """The vectors of every sample of `batch` (padded arrays of `reason8.army.training`): its
    inputs and the logits of every head. The heads after ``what`` are given an answer that
    moves units (the sample's, else a send) and units (the sample's, else those the network
    gives more than an even chance, at least the most likely); the cell's are around the
    anchor the network finds most likely."""
    tensors = training.to_tensors(batch, pin=False)
    with torch.no_grad():
        torso, entities = model.encode(tensors)
        what = model.what(torso)
        answer = torch.where(
            torch.isin(tensors["answer"].long(), torch.tensor(samples.MOVING)),
            tensors["answer"].long(),
            samples.SEND,
        )
        given = model.given_answer(torso, answer)
        threats = model.threats(given, entities, tensors)
        label = tensors["threat_label"].long()
        threat = torch.where(label >= 0, label, threats.argmax(-1))
        threat_place = model.threat_place(tensors, threat)
        given = model.given_threat_state(given, entities, threat)
        units = model.units(given, entities, tensors, threat_place)
        mask = tensors["army_mask"] & (tensors["army_given"] == 0)
        player = tensors["army_chosen"].bool() & mask
        own = (units > 0) & mask
        best = torch.nn.functional.one_hot(units.argmax(-1), units.shape[-1]).bool() & mask
        own = torch.where(own.any(-1, keepdim=True), own, best)
        chosen = torch.where(player.any(-1, keepdim=True), player, own)
        where = model.where(given, tensors, entities, chosen, threat_place)
        anchor = where["anchor"].argmax(-1)
        cell = model.cell_logits(where["placed"], where["anchor_encodings"], anchor)
        command = model.command(where["placed"])
    found = []
    for sample in range(torso.shape[0]):
        inputs: dict[str, Any] = {
            "threat": _rounded(batch["threat"][sample].astype(np.float32)),
            "frame": int(batch["frame"][sample]),
            "base_dx": int(batch["base_dx"][sample]),
            "base_dz": int(batch["base_dz"][sample]),
            "vector_index": int(batch["vector_index"][sample]),
            "vector_age": _rounded(np.float32(batch["vector_age"][sample]))[0],
            "numeric": _rounded(batch["numeric"][sample].astype(np.float32)),
            "categorical": batch["categorical"][sample].astype(int).tolist(),
        }
        for group in samples.GROUPS:
            count = int(batch[f"{group}_mask"][sample].sum())
            for field in _fields(group):
                values = batch[f"{group}_{field}"][sample, :count]
                inputs[f"{group}_{field}"] = (
                    _rounded(values.astype(np.float32))
                    if values.dtype == np.float16
                    else values.tolist()
                )
        count = int(tensors["army_mask"][sample].sum())
        threat_count = int(tensors["threats_mask"][sample].sum())
        found.append(
            {
                "inputs": inputs,
                "threats": _rounded(threats[sample, :threat_count]),
                "threat": int(threat[sample]),
                "what": _rounded(what[sample]),
                "answer": int(answer[sample]),
                "units": _rounded(units[sample, :count]),
                "chosen": chosen[sample, :count].int().tolist(),
                "anchors": _rounded(where["anchor"][sample]),
                "anchor": int(anchor[sample]),
                "cell": _rounded(cell[sample]),
                "command": _rounded(command[sample]),
            }
        )
    return found


def synthetic_model(seed: int = 1) -> tuple[network.ArmyModel, dict[str, Any]]:
    """A small network with random weights, and inputs named to go with it."""
    generator = torch.Generator().manual_seed(seed)
    categorical = {"faction": ["Armada", "Cortex"], "role": ["front", "air", "sea"]}
    unit_types = ["armcom", "armpw", "armmex", "corak", "corllt", "armflash", "<radar>"]
    type_class = [
        CLASS_INDEX["commander"],
        CLASS_INDEX["raider"],
        CLASS_INDEX["structure"],
        CLASS_INDEX["assault"],
        CLASS_INDEX["defence"],
        CLASS_INDEX["raider"],
        CLASS_INDEX["other"],
    ]
    inputs = {
        "numeric": ["time_s", "metal", "energy", "own_done_mex", "skill"],
        "categorical": categorical,
        "unit_types": unit_types,
        "type_class": type_class,
        "radar_type": len(unit_types) - 1,
    }
    shape = network.Shape(
        unit_types=len(unit_types),
        numeric=len(inputs["numeric"]),
        categories=tuple(len(values) + 1 for values in categorical.values()),
        threat=len(samples.MOMENT_FEATURES),
        entity=8,
        entity_hidden=6,
        type_embedding=4,
        class_embedding=3,
        vector=7,
        threat_hidden=5,
        torso=12,
        query=4,
        answer_embedding=5,
        cell_hidden=6,
    )
    torch.manual_seed(seed)
    model = network.ArmyModel(shape, training.type_classes(inputs))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
        model.set_normalisation(
            torch.randn(shape.numeric, generator=generator),
            torch.rand(shape.numeric, generator=generator) + 0.5,
        )
    return model.eval(), inputs


def _empty(count: int, numeric: int, categorical: int, threat: int) -> dict[str, np.ndarray]:
    found: dict[str, np.ndarray] = {
        "threat": np.zeros((count, threat), np.float16),
        "threat_label": np.full(count, -1, np.int8),
        "frame": np.zeros(count, np.int32),
        "base_dx": np.zeros(count, np.int16),
        "base_dz": np.zeros(count, np.int16),
        "vector_index": np.zeros(count, np.int32),
        "vector_age": np.zeros(count, np.float16),
        "answer": np.zeros(count, np.int8),
        "numeric": np.zeros((count, numeric), np.float16),
        "categorical": np.zeros((count, categorical), np.int16),
    }
    for group, limit in samples.LIMITS.items():
        found[f"{group}_mask"] = np.zeros((count, limit), bool)
        for field, kind in samples.FIELDS[group].items():
            found[f"{group}_{field}"] = np.zeros((count, limit), kind)
    found["army_chosen"] = np.zeros((count, samples.MAX_ARMY), np.uint8)
    return found


def synthetic_batch(inputs: Mapping[str, Any], count: int, seed: int = 2) -> dict[str, np.ndarray]:
    """`count` samples of random inputs: entities of every group, some of every kind (radar
    blips, unknown types and health, orders with and without places, kept groups, a point
    without a team vector, open threats, units and threats an earlier gesture took, a
    threat named and not)."""
    random = np.random.default_rng(seed)
    width = len(samples.MOMENT_FEATURES)
    arrays = _empty(count, len(inputs["numeric"]), len(inputs["categorical"]), width)
    types = len(inputs["unit_types"])
    for sample in range(count):
        threat = np.array(
            [sample % 3, 1 + sample % 4, 1 + sample % 5, (1 + sample) * 3.5], np.float32
        )
        arrays["threat"][sample] = samples.signed_log(threat).astype(np.float16)
        arrays["frame"][sample] = int(random.integers(0, 36000))
        arrays["base_dx"][sample] = int(random.integers(-4000, 4000))
        arrays["base_dz"][sample] = int(random.integers(-4000, 4000))
        arrays["vector_index"][sample] = -1 if sample == 1 else sample
        arrays["vector_age"][sample] = random.exponential(6)
        arrays["answer"][sample] = int(random.integers(0, len(samples.ANSWERS)))
        arrays["numeric"][sample] = samples.signed_log(
            random.normal(0, 200, len(inputs["numeric"])).astype(np.float32)
        ).astype(np.float16)
        arrays["categorical"][sample] = [
            random.integers(0, len(values) + 1) for values in inputs["categorical"].values()
        ]
        if sample == 1:
            arrays["categorical"][sample] = np.iinfo(np.int16).max  # no vector
        counts = {
            "army": int(random.integers(1, 30)),
            "enemies": int(random.integers(0, 20)),
            "hurt": int(random.integers(0, 12)),
            "remembered": int(random.integers(0, 15)),
            "allies": int(random.integers(0, 10)),
        }
        for group, number in counts.items():
            arrays[f"{group}_mask"][sample, :number] = True
            arrays[f"{group}_dx"][sample, :number] = random.integers(-3000, 3000, number)
            arrays[f"{group}_dz"][sample, :number] = random.integers(-3000, 3000, number)
            if "type" in samples.FIELDS[group]:
                arrays[f"{group}_type"][sample, :number] = random.integers(-1, types + 1, number)
            if "health" in samples.FIELDS[group]:
                health = random.integers(0, 101, number)
                health[random.random(number) < 0.3] = samples.HEALTH_UNKNOWN
                arrays[f"{group}_health"][sample, :number] = health
            if "flags" in samples.FIELDS[group]:
                arrays[f"{group}_flags"][sample, :number] = random.integers(0, 8, number)
            if "age" in samples.FIELDS[group]:
                arrays[f"{group}_age"][sample, :number] = random.integers(0, 256, number)
        number = counts["army"]
        order = random.integers(-1, len(ORDER_COMMANDS) + 1, number)
        arrays["army_order"][sample, :number] = order
        placed = (order >= 0) & (random.random(number) < 0.7)
        arrays["army_order_dx"][sample, :number] = np.where(
            placed, random.integers(-2000, 2000, number), 0
        )
        arrays["army_order_dz"][sample, :number] = np.where(
            placed, random.integers(-2000, 2000, number), 0
        )
        arrays["army_order_age"][sample, :number] = np.where(
            order >= 0, random.integers(0, 255, number), 255
        )
        arrays["army_group"][sample, :number] = random.integers(-1, 5, number)
        arrays["hurt_class"][sample, :number] = 0
        hurt = counts["hurt"]
        arrays["hurt_class"][sample, :hurt] = random.integers(-1, len(CLASS_INDEX), hurt)
        arrays["army_given"][sample, :number] = random.random(number) < 0.2
        threats = 1 + sample % 4
        arrays["threats_mask"][sample, :threats] = True
        arrays["threats_dx"][sample, :threats] = random.integers(-3000, 3000, threats)
        arrays["threats_dz"][sample, :threats] = random.integers(-3000, 3000, threats)
        arrays["threats_kinds"][sample, :threats] = random.integers(1, 64, threats)
        arrays["threats_answered"][sample, :threats] = random.random(threats) < 0.3
        for name in network.THREAT_NUMBERS:
            arrays[f"threats_{name}"][sample, :threats] = samples.signed_log(
                random.exponential(20, threats).astype(np.float32)
            ).astype(np.float16)
        arrays["threat_label"][sample] = -1 if sample % 3 == 0 else sample % threats
        if sample % 2 == 0:
            chosen = random.random(number) < 0.4
            chosen &= arrays["army_given"][sample, :number] == 0
            arrays["army_chosen"][sample, :number] = chosen
    return arrays


def validation_batch(samples_dir: Path, count: int) -> dict[str, np.ndarray]:
    """The first `count` points of the first validation chunk of the samples, padded."""
    part = sorted(path for path in (samples_dir / "validation").iterdir() if path.is_dir())[0]
    arrays = training.load_parts([part])
    return training.padded(arrays, np.arange(min(count, arrays["answer"].shape[0])))


def write_vectors(
    out: Path,
    model_path: Path | None = None,
    samples_dir: Path | None = None,
    inputs_file: Path | None = None,
    count: int | None = None,
) -> dict[str, Any]:
    """Test vectors at `out`: with `model_path`, its decisions on the first points of the
    validation samples, the model exported next to it (`export`); without, a small random
    network on random inputs, its file next to the vectors."""
    started = time.monotonic()
    if model_path is None:
        model, inputs = synthetic_model()
        batch = synthetic_batch(inputs, count or 5)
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
        "decisions": decision_vectors(model, batch),
    }
    out.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    return {
        "vectors": str(out),
        "model_file": str(model_file),
        "decisions": len(document["decisions"]),
        "seconds": time.monotonic() - started,
    }


def batch_of(decisions: Sequence[Mapping[str, Any]], header: Mapping[str, Any]) -> dict:
    """The padded sample arrays of vectors' decisions (their inputs, answers and units)."""
    inputs = header["inputs"]
    arrays = _empty(
        len(decisions),
        len(inputs["numeric"]),
        len(inputs["categorical"]),
        len(inputs["threat_features"]),
    )
    for sample, decision in enumerate(decisions):
        given = decision["inputs"]
        for name in SAMPLE_FIXED + ("numeric", "categorical"):
            arrays[name][sample] = given[name]
        arrays["answer"][sample] = decision["answer"]
        arrays["threat_label"][sample] = decision.get("threat", -1)
        for group in samples.GROUPS:
            count = len(given[f"{group}_dx"])
            arrays[f"{group}_mask"][sample, :count] = True
            for field in _fields(group):
                arrays[f"{group}_{field}"][sample, :count] = given[f"{group}_{field}"]
        chosen = decision["chosen"]
        arrays["army_chosen"][sample, : len(chosen)] = chosen
    return arrays


def check_vectors(path: Path) -> bool:
    """Whether the vectors at `path` still hold for the network they were written with: the
    exported file read back gives the same logits (for `reason8 army vectors`)."""
    document = json.loads(path.read_text())
    model_file = path.parent / document["model_file"]
    model = read_file(model_file)
    batch = batch_of(document["decisions"], read_header(model_file))
    found = decision_vectors(model, batch)
    for written, now in zip(document["decisions"], found, strict=True):
        for head in ("what", "threats", "units", "anchors", "cell", "command"):
            if head not in written:
                continue
            # Loose enough for another processor's arithmetic.
            if not np.allclose(written[head], now[head], rtol=1e-3, atol=1e-3):
                return False
        if written["chosen"] != now["chosen"] or written["anchor"] != now["anchor"]:
            return False
    return True
