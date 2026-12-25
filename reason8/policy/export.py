"""The policy's file for the bot's library, and the test vectors the library is checked with.

The library evaluates the network via ONNX Runtime (``ai/native/Policy.h``), without PyTorch.
`export` writes a trained network (`reason8.policy.training`) to a single ``.r8onnx`` bundle
(format ``reason8.neural-policy-onnx/1``, ``docs/reference/policy-file.md``; ``/2`` for a
policy with answers about a factory's queue, which a library that cannot carry them out must
refuse):

- the magic bytes ``R8ONNX01``, then the length of the header as a little-endian 32-bit
  number;
- the header, JSON: the network's shape, what its inputs are (the answers, the vector's
  numbers and categories by name, the unit types of the entities, the extractors, the
  work tasks), the samples' sizes and the state format of their entities
  (``state_format``, `reason8.context.entities.state_format`: the library gives the model
  the entities of that format; a file without it is of format 7), the skill quantiles of
  training, the weight count, and for each of the four ONNX subgraphs (``encode``,
  ``order``, ``heads``, ``cell``) its byte offset and size;
- the concatenated serialized ONNX subgraph bytes.

`write_vectors` writes test vectors: decisions with their inputs, encoded as
`reason8.policy.samples` stores a sample, and every head's logits as the network computes
them in PyTorch. Without a model it makes a small network with random weights and random
inputs, written to ``tests/models/`` and checked by every build of the library
(``ai/native/test_policy.cpp``): one without attention, one whose nearest entities attend to
each other, some of them metal spots, and one with the answers about a factory's queue; with
a model, steps of the validation samples, written next to the model file.
"""

from __future__ import annotations

import json
import struct
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from reason8.context import inputs_and_answers
from reason8.context.entities import RADAR_BLIP, state_format
from reason8.headless.tables import WORK_TASKS
from reason8.onnx_export import serialize_without_debug_info
from reason8.paths import data_dir
from reason8.policy import network, samples, training

FORMAT = "reason8.neural-policy-onnx/1"
#: The format of a policy that also answers whether to change the queue of a factory on repeat,
#: whether to replace it and whether to leave the factory on repeat.
FACTORY_FORMAT = "reason8.neural-policy-onnx/2"
MAGIC = b"R8ONNX01"
SUFFIX = ".r8onnx"
ONNX_OPSET = 18
SAMPLE_ARRAYS = samples.ENCODER_INPUTS
VECTORS = Path(__file__).resolve().parents[2] / "tests" / "models" / "policy_vectors.json"
#: The same for a small network whose entities attend to each other.
ATTENTION_VECTORS = VECTORS.with_name("policy_attention_vectors.json")
#: The same for a small network that answers about a factory's queue as well.
FACTORY_VECTORS = VECTORS.with_name("policy_factory_vectors.json")
#: The weights of that network. The random weights of seed 1 nearly cancel in some anchor logits:
#: the rounding of a 32-bit number moves those by as much as `TOLERANCE`, which would test the
#: processor and not the library. This seed's logits move a tenth of that.
FACTORY_SEED = 5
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


def _factory_order_heads(shape: network.Shape) -> tuple[str, ...]:
    """The heads about a factory's queue that a policy reads from the last order of a look."""
    return tuple(
        name
        for name, answered in (("repeat", shape.factory_repeat), ("replace", shape.factory_replace))
        if answered
    )


def file_format(shape: network.Shape) -> str:
    """The format of the file of a policy of `shape`."""
    return FACTORY_FORMAT if shape.factory_change or _factory_order_heads(shape) else FORMAT


def _header(
    model: network.Policy,
    inputs: Mapping[str, Any],
    extra: Mapping[str, Any],
    entities_format: int | None = None,
) -> dict[str, Any]:
    shape = model.shape.to_json()
    _check_repeat_is_revisited(shape)
    header: dict[str, Any] = {
        "format": file_format(model.shape),
        "shape": shape,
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
    }
    if entities_format is not None:
        header["settings"]["state_format"] = entities_format
    return header


class _EncodeGraph(nn.Module):
    """Subgraph 1: encode one decision's inputs once for every order of its batch."""

    def __init__(self, policy: network.Policy) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        batch = dict(zip(SAMPLE_ARRAYS, args, strict=True))
        torso, entities = self.policy.encode(batch)
        units_key = self.policy.unit_key(entities["units"])
        features_key = self.policy.feature_key(entities["features"])
        spots_key = self.policy.spot_key(entities["spots"])
        target_keys = torch.cat([units_key, features_key], dim=1)
        target_present = torch.cat([entities["units_present"], entities["features_present"]], dim=1)
        target_offsets = torch.cat(
            [
                torch.stack([batch["units_dx"], batch["units_dz"]], dim=-1),
                torch.stack([batch["features_dx"], batch["features_dz"]], dim=-1),
            ],
            dim=1,
        ).float()
        special = self.policy.special_anchors.unsqueeze(0).expand(torso.shape[0], -1, -1)
        anchor_entities = torch.cat([special, entities["units"], entities["spots"]], dim=1)
        anchor_keys = torch.cat([self.policy.special_key(special), units_key, spots_key], dim=1)
        friendly = entities["units_present"] & (batch["units_side"] <= 1)
        anchor_static_valid = torch.cat(
            [
                torch.ones_like(friendly[:, :1]),
                torch.zeros_like(friendly[:, :1]),
                friendly,
                entities["spots_present"],
            ],
            dim=1,
        )
        encoded = (
            torso,
            anchor_entities,
            target_keys,
            spots_key,
            anchor_keys,
            target_present,
            entities["spots_present"],
            anchor_static_valid,
            target_offsets,
        )
        if not self.policy.shape.factory_change:
            return encoded
        return (*encoded, self.policy.change(torso).squeeze(-1))


class _OrderGraph(nn.Module):
    """Subgraph 2: compute the state and answer logits for one order of a batch."""

    def __init__(self, policy: network.Policy) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self,
        torso: torch.Tensor,
        previous_answer: torch.Tensor,
        previous_dx: torch.Tensor,
        previous_dz: torch.Tensor,
        previous_has_place: torch.Tensor,
        position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        previous_what = previous_answer.clamp(0, self.policy.shape.answers)
        pos = position.clamp(0, samples.SEQUENCE - 1)
        dx = previous_dx / network.DISTANCE_SCALE * previous_has_place
        dz = previous_dz / network.DISTANCE_SCALE * previous_has_place
        previous_place = torch.stack([dx, dz, previous_has_place], dim=-1)
        state = torso + self.policy.previous(
            torch.cat(
                [self.policy.answer(previous_what), previous_place, self.policy.position(pos)],
                dim=-1,
            )
        )
        state = functional.relu(self.policy.order(functional.relu(state)))
        return state, self.policy.what(state)


class _HeadsGraph(nn.Module):
    """Subgraph 3: compute given state and stop/facing/target/spot/anchor logits for one answer,
    and the logits about a factory's queue if this is the last order of the look at it."""

    def __init__(self, policy: network.Policy) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self,
        state: torch.Tensor,
        answer: torch.Tensor,
        target_keys: torch.Tensor,
        target_present: torch.Tensor,
        target_offsets: torch.Tensor,
        spot_keys: torch.Tensor,
        spot_present: torch.Tensor,
        anchor_keys: torch.Tensor,
        anchor_static_valid: torch.Tensor,
        previous_dx: torch.Tensor,
        previous_dz: torch.Tensor,
        previous_has_place: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        given = functional.relu(
            self.policy.given(torch.cat([state, self.policy.answer(answer.clamp(min=0))], dim=-1))
        )
        stop = self.policy.stop(given).squeeze(-1)
        facing = self.policy.facing(given)
        target = torch.einsum("bq,beq->be", self.policy.target_query(given), target_keys)
        previous = torch.stack([previous_dx, previous_dz], dim=-1).unsqueeze(1)
        apart = torch.linalg.vector_norm(target_offsets - previous, dim=-1)
        near = torch.stack(
            [torch.log1p(apart / 100.0), previous_has_place.unsqueeze(-1).expand_as(apart)],
            dim=-1,
        )
        target = target + self.policy.near_previous(near).squeeze(
            -1
        ) * previous_has_place.unsqueeze(-1)
        target = target.masked_fill(~target_present, network.NEGATIVE)
        spot = torch.einsum("bq,beq->be", self.policy.spot_query(given), spot_keys)
        spot = spot.masked_fill(~spot_present, network.NEGATIVE)
        anchor = torch.einsum("bq,beq->be", self.policy.anchor_query(given), anchor_keys)
        anchor_valid = torch.cat(
            [
                anchor_static_valid[:, :1],
                (previous_has_place > 0).unsqueeze(1),
                anchor_static_valid[:, 2:],
            ],
            dim=1,
        )
        anchor = anchor.masked_fill(~anchor_valid, network.NEGATIVE)
        factory = tuple(
            getattr(self.policy, head)(given).squeeze(-1)
            for head in _factory_order_heads(self.policy.shape)
        )
        return given, stop, facing, target, spot, anchor, *factory


class _CellGraph(nn.Module):
    """Subgraph 4: compute cell logits around one chosen anchor."""

    def __init__(self, policy: network.Policy) -> None:
        super().__init__()
        self.policy = policy

    def forward(
        self,
        given: torch.Tensor,
        anchor_entities: torch.Tensor,
        anchor: torch.Tensor,
    ) -> torch.Tensor:
        index = anchor.clamp(min=0).view(-1, 1, 1).expand(-1, 1, anchor_entities.shape[-1])
        chosen = torch.gather(anchor_entities, 1, index).squeeze(1)
        return self.policy.cell(torch.cat([given, chosen], dim=-1))


def _export_subgraph(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    input_names: Sequence[str],
    output_names: Sequence[str],
) -> bytes:
    import onnx

    program = torch.onnx.export(
        module.eval(),
        args,
        input_names=list(input_names),
        output_names=list(output_names),
        opset_version=ONNX_OPSET,
        dynamo=True,
        external_data=False,
    )
    assert program is not None
    proto = program.model_proto
    onnx.checker.check_model(proto)
    return serialize_without_debug_info(proto)


def _onnx_subgraphs(model: network.Policy) -> dict[str, bytes]:
    """Export `model` into the four ONNX subgraphs evaluated by the native library."""
    shape = model.shape
    if shape.use_strategy or not shape.use_entities:
        raise ValueError("ONNX export supports policies with entities and without strategy only")
    model = model.cpu().eval()
    empty = samples._empty(1)
    example = {name: torch.from_numpy(empty[name].copy()) for name in samples.ENTITY_ARRAYS}
    example["numeric"] = torch.zeros((1, shape.numeric), dtype=torch.float32)
    example["categorical"] = torch.zeros((1, len(shape.categories)), dtype=torch.int32)
    for name in ("features_metal", "features_energy", "spots_metal"):
        example[name] = example[name].float()
    encode_args = tuple(example[name] for name in SAMPLE_ARRAYS)
    encode_outputs = (
        "torso",
        "anchor_entities",
        "target_keys",
        "spot_keys",
        "anchor_keys",
        "target_present",
        "spot_present",
        "anchor_static_valid",
        "target_offsets",
        *(("change",) if shape.factory_change else ()),
    )
    targets = samples.MAX_UNITS + samples.MAX_FEATURES
    anchors = 2 + samples.MAX_UNITS + samples.MAX_SPOTS
    torso = torch.zeros((1, shape.torso), dtype=torch.float32)

    encode_bytes = _export_subgraph(_EncodeGraph(model), encode_args, SAMPLE_ARRAYS, encode_outputs)
    order_bytes = _export_subgraph(
        _OrderGraph(model),
        (
            torso,
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int64),
        ),
        (
            "torso",
            "previous_answer",
            "previous_dx",
            "previous_dz",
            "previous_has_place",
            "position",
        ),
        ("state", "what"),
    )
    heads_bytes = _export_subgraph(
        _HeadsGraph(model),
        (
            torch.zeros((1, shape.torso), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int64),
            torch.zeros((1, targets, shape.query), dtype=torch.float32),
            torch.zeros((1, targets), dtype=torch.bool),
            torch.zeros((1, targets, 2), dtype=torch.float32),
            torch.zeros((1, samples.MAX_SPOTS, shape.query), dtype=torch.float32),
            torch.zeros((1, samples.MAX_SPOTS), dtype=torch.bool),
            torch.zeros((1, anchors, shape.query), dtype=torch.float32),
            torch.zeros((1, anchors), dtype=torch.bool),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.float32),
        ),
        (
            "state",
            "answer",
            "target_keys",
            "target_present",
            "target_offsets",
            "spot_keys",
            "spot_present",
            "anchor_keys",
            "anchor_static_valid",
            "previous_dx",
            "previous_dz",
            "previous_has_place",
        ),
        ("given", "stop", "facing", "target", "spot", "anchor", *_factory_order_heads(shape)),
    )
    cell_bytes = _export_subgraph(
        _CellGraph(model),
        (
            torch.zeros((1, shape.torso), dtype=torch.float32),
            torch.zeros((1, anchors, shape.entity), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int64),
        ),
        ("given", "anchor_entities", "anchor"),
        ("cell",),
    )
    return {
        "encode": encode_bytes,
        "order": order_bytes,
        "heads": heads_bytes,
        "cell": cell_bytes,
    }


def validate_inputs(shape: network.Shape, inputs: Mapping[str, Any]) -> None:
    """Ensure every vocabulary and input dimension in `inputs` matches `shape`.

    Raises `ValueError` naming every mismatched field so a policy cannot be exported with
    shifted unit-type, answer, role, numeric or categorical tables.
    """
    mismatches: list[str] = []
    for field in ("unit_types", "answers", "numeric"):
        expected = getattr(shape, field)
        actual = len(inputs[field])
        if actual != expected:
            mismatches.append(f"{field}: model expects {expected}, samples have {actual}")
    if "roles" in inputs:
        actual_roles = len(inputs["roles"])
        if actual_roles != shape.roles:
            mismatches.append(f"roles: model expects {shape.roles}, samples have {actual_roles}")
    elif shape.use_strategy:
        mismatches.append(f"roles: model expects {shape.roles}, samples have none")
    categorical_items = list(inputs["categorical"].items())
    actual_categories = tuple(len(values) + 1 for _, values in categorical_items)
    expected_categories = tuple(shape.categories)
    if actual_categories != expected_categories:
        if len(actual_categories) == len(expected_categories):
            details = ", ".join(
                f"{name} (model expects {expected}, samples have {actual})"
                for (name, _), expected, actual in zip(
                    categorical_items, expected_categories, actual_categories, strict=True
                )
                if expected != actual
            )
            mismatches.append(f"categorical: {details}")
        else:
            mismatches.append(
                f"categorical: model expects {expected_categories}, "
                f"samples have {actual_categories}"
            )
    if mismatches:
        joined = "; ".join(mismatches)
        raise ValueError(
            f"policy inputs do not match model shape ({joined}); "
            "pass the matching --samples directory"
        )


def resolve_samples_dir(
    document: Mapping[str, Any],
    samples_dir: Path | None = None,
    *,
    model_path: Path | None = None,
) -> Path:
    """Resolve the samples directory for a loaded policy checkpoint.

    Uses `samples_dir` when given explicitly; otherwise resolves
    ``document["samples"]["directory"]`` under the data cache, under the data directory,
    or as a path, falling back to `samples.cache_dir()` only when the checkpoint records
    no samples directory. Raises `FileNotFoundError` when a recorded directory does not
    exist on disk, or holds samples built at another time than the checkpoint records:
    `policy retrain --rebuild-samples` replaces them under the same name, and unit types or
    answers in another order would pass `validate_inputs`, which compares only their counts.
    """
    if samples_dir is not None:
        return samples_dir
    trained_on = document.get("samples") or {}
    recorded = trained_on.get("directory")
    if not recorded:
        return samples.cache_dir()
    recorded_path = Path(recorded)
    if recorded_path.is_absolute():
        candidates = [recorded_path]
    else:
        candidates = [
            samples.cache_dir(recorded),
            data_dir() / recorded_path,
            recorded_path,
        ]
    source = f"checkpoint {model_path}" if model_path is not None else "checkpoint"
    for candidate in candidates:
        manifest = candidate / "manifest.json"
        if not manifest.is_file():
            continue
        built_at = trained_on.get("built_at")
        found = json.loads(manifest.read_text()).get("built_at")
        if built_at is not None and found != built_at:
            raise FileNotFoundError(
                f"{source} was trained on samples built at {built_at}, but those at "
                f"{candidate} were built at {found}; when their inputs and answers are the "
                "same, pass --samples explicitly"
            )
        return candidate
    raise FileNotFoundError(
        f"{source} recorded samples directory {recorded!r}, "
        f"but no manifest.json was found at {candidates[0]}; "
        "pass --samples explicitly"
    )


def write_file(
    path: Path,
    model: network.Policy,
    inputs: Mapping[str, Any],
    extra: Mapping[str, Any],
    entities_format: int | None = None,
) -> int:
    """Write `model` with its `inputs` (``Inputs`` of the samples' manifest) as an ONNX
    Runtime bundle (``.r8onnx``) to `path`, its entities of the state format
    `entities_format` (not said: format 7); returns bytes written."""
    validate_inputs(model.shape, inputs)
    subgraphs = _onnx_subgraphs(model)
    models_meta: dict[str, dict[str, int]] = {}
    payload = bytearray()
    for name, raw in subgraphs.items():
        models_meta[name] = {"offset": len(payload), "size": len(raw)}
        payload.extend(raw)
    header = _header(model, inputs, extra, entities_format)
    header["weights"] = network.weights(model)
    header["models"] = models_meta
    header["model_bytes"] = len(payload)
    text = json.dumps(header, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    # `bot build` installs whatever has the name, so a file cut short must not get it
    writing = path.with_name(f"{path.name}.tmp")
    with writing.open("wb") as file:
        file.write(MAGIC)
        file.write(struct.pack("<I", len(text)))
        file.write(text)
        file.write(payload)
    writing.replace(path)
    return path.stat().st_size


def skill_quantiles(inputs_file: Path | None = None) -> dict[str, float]:
    """The skill quantiles of the definition of the policy's inputs and answers
    (`reason8.context.inputs_and_answers`; the bot plays with the 0.9 quantile by
    default)."""
    return dict(inputs_and_answers.load(inputs_file).skill_quantiles)


def export(
    model_path: Path,
    samples_dir: Path | None,
    out: Path,
    inputs_file: Path | None = None,
) -> dict[str, Any]:
    """Write the policy `model_path` (with the inputs of the samples in `samples_dir`,
    defaulting to the directory recorded in the checkpoint, and the skill quantiles of
    `inputs_file`, by default the one the models share) to `out`; what was written."""
    model, document = training.load(model_path, torch.device("cpu"))
    resolved_samples = resolve_samples_dir(document, samples_dir, model_path=model_path)
    manifest = json.loads((resolved_samples / "manifest.json").read_text())
    validate_inputs(model.shape, manifest["inputs"])
    recorded_samples = (document.get("samples") or {}).get("directory") or resolved_samples
    extra = {
        "name": document["name"],
        "skill_quantiles": skill_quantiles(inputs_file),
        "training": {
            "trained_at": document["training"]["trained_at"],
            "code": document["training"]["code"],
            "samples": Path(recorded_samples).name,
            "weights": document["training"]["weights"],
            "multiply_adds": document["training"]["multiply_adds"],
        },
    }
    entities_format = table_state_format(manifest["policy_table"])
    size = write_file(out, model, manifest["inputs"], extra, entities_format)
    return {
        "file": str(out),
        "bytes": size,
        "weights": network.weights(model),
        "state_format": entities_format,
    }


# --- test vectors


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
        for name in samples.ENTITY_ARRAYS:
            count = {"units": units, "features": features, "spots": spots}[name.split("_")[0]]
            values = row[name][:count]
            inputs[name] = (
                _rounded(values.astype(np.float32)) if values.dtype.kind == "f" else values.tolist()
            )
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
                    **{
                        head: _rounded(out[head][sample, order].numpy())
                        for head in _factory_order_heads(model.shape)
                    },
                }
            )
        decision = {"inputs": inputs, "orders": decisions}
        if model.shape.factory_change:
            decision["change"] = _rounded(out["change"][sample].numpy())
        found.append(decision)
    return found


def synthetic_model(
    seed: int = 1, attention: bool = False, factory: bool = False
) -> tuple[network.Policy, dict[str, Any]]:
    """A small network with random weights, and inputs named to go with it; with
    `attention`, two layers of it between the 24 entities nearest to the builder, the 6
    nearest metal spots among them (fewer than the random inputs have of each kind); with
    `factory`, the answers about a factory's queue."""
    generator = torch.Generator().manual_seed(seed)
    categorical = {"faction": ["Armada", "Cortex"], "builder_kind": ["commander", "factory"]}
    inputs = {
        "answers": ["armmex", "armsolar", "armwin", "armlab", "armck", "assist", "reclaim"],
        "numeric": ["time_s", "metal", "energy", "own_done_mex", "skill"],
        "categorical": categorical,
        "roles": ["economy", "combat", "support"],
        "unit_types": ["armcom", "armmex", "armsolar", "corak", RADAR_BLIP, "armck"],
        "extractors": ["armmex"],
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
    )
    if attention:
        shape = replace(
            shape, attention_layers=2, attention_heads=2, attention_nearest=24, attention_spots=6
        )
    if factory:
        shape = replace(shape, factory_repeat=True, factory_change=True, factory_replace=True)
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
    of every kind (radar blips, unknown health, wrecks, orders with and without places)."""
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
    return arrays


def synthetic_edge_batch(inputs: Mapping[str, Any], seed: int = 5) -> dict[str, np.ndarray]:
    """Three samples of random inputs where the choice of the entities that attend is hard:
    every entity on a few places a hundred map units apart (ties at the cut), only three
    units, three features and two spots (fewer than attend, fewer spots than go first),
    and every entity on the builder."""
    arrays = synthetic_batch(inputs, 3, seed)
    empty = samples._empty(1)
    random = np.random.default_rng(seed)
    for name in samples.ENTITY_ARRAYS:
        group = name.split("_")[0]
        if group in ("units", "features", "spots"):
            keep = {"units": 3, "features": 3, "spots": 2}[group]
            arrays[name][1, keep:] = empty[name][0, keep:]
        if name.endswith(("_dx", "_dz")):
            arrays[name][0] = random.integers(-2, 3, arrays[name].shape[1]) * 100
            arrays[name][2] = 0
    counts = [_counts({name: arrays[name][1] for name in arrays})]
    assert counts == [(3, 3, 2)], counts
    return arrays


def validation_batch(samples_dir: Path, count: int) -> dict[str, np.ndarray]:
    """The first `count` steps of the first validation chunk of the samples."""
    part = sorted((samples_dir / "validation").iterdir())[0]
    names = [*SAMPLE_ARRAYS, "orders_what", "orders_dx", "orders_dz", "orders_has_place"]
    return {name: np.load(part / f"{name}.npy", mmap_mode="r")[:count].copy() for name in names}


def write_vectors(
    out: Path,
    model_path: Path | None = None,
    samples_dir: Path | None = None,
    inputs_file: Path | None = None,
    count: int | None = None,
    attention: bool = False,
    factory: bool = False,
) -> dict[str, Any]:
    """Test vectors at `out`: with `model_path`, its decisions on the first steps of the
    validation samples, the model exported next to it (`export`); without, a small random
    network on random inputs (with `attention`, one whose entities attend; with `factory`,
    one that answers about a factory's queue), its file next to the vectors."""
    started = time.monotonic()
    if model_path is None:
        model, inputs = synthetic_model(
            FACTORY_SEED if factory else 1, attention=attention, factory=factory
        )
        batch = synthetic_batch(inputs, count or 4)
        if attention:
            edges = synthetic_edge_batch(inputs)
            batch = {name: np.concatenate([batch[name], edges[name]]) for name in batch}
        model_file = out.with_suffix(SUFFIX)
        name = "synthetic with attention" if attention else "synthetic"
        if factory:
            name += " with a factory's queue"
        write_file(model_file, model, inputs, {"name": name, "skill_quantiles": {}})
    else:
        model, document = training.load(model_path, torch.device("cpu"))
        resolved_samples = resolve_samples_dir(document, samples_dir, model_path=model_path)
        model_file = model_path.with_suffix(SUFFIX)
        export(model_path, resolved_samples, model_file, inputs_file)
        batch = validation_batch(resolved_samples, count or 64)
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
    """Whether the vectors at `path` still hold for the exported `.r8onnx` bundle:
    evaluating the ONNX subgraphs gives the same logits (for `reason8 policy vectors`)."""
    document = json.loads(path.read_text())
    policy = OnnxPolicy.load(path.parent / document["model_file"])
    batch = batch_of(document["decisions"])
    for sample, written in enumerate(document["decisions"]):
        inputs = {name: batch[name][sample : sample + 1] for name in SAMPLE_ARRAYS}
        change = policy.encode(inputs).get("change")
        if (change is None) != ("change" not in written):
            return False
        if change is not None and not np.allclose(written["change"], change, rtol=1e-3, atol=1e-3):
            return False
        found = policy.evaluate_decision(inputs, written["orders"])
        for first, second in zip(written["orders"], found, strict=True):
            # besides its logits an order holds its answer and place; a missing logit shows
            if not second.keys() <= first.keys() or not (first.keys() - second.keys()).isdisjoint(
                ("repeat", "replace")
            ):
                return False
            for head in second:
                # Loose enough for another processor's arithmetic: the same file gives
                # logits that differ in the fifth digit between machines.
                if not np.allclose(first[head], second[head], rtol=1e-3, atol=1e-3):
                    return False
    return True


def check_factory_answers(
    header: Mapping[str, Any], encode_outputs: Collection[str], heads_outputs: Collection[str]
) -> None:
    """Raise unless a file's format, its shape and its graphs agree on the answers about a
    factory's queue. The library refuses such a file as well: a lost answer would look like a
    bad policy."""
    answers = {
        "change": encode_outputs,
        "replace": heads_outputs,
        "repeat": heads_outputs,
    }
    named = {answer for answer in answers if header["shape"].get(f"factory_{answer}", False)}
    given = {answer for answer, outputs in answers.items() if answer in outputs}
    if named != given:
        raise ValueError(
            f"the policy file's shape has the factory answers {sorted(named)}, "
            f"its graphs give {sorted(given)}"
        )
    _check_repeat_is_revisited(header["shape"])
    expected = FACTORY_FORMAT if named else FORMAT
    if header["format"] != expected:
        raise ValueError(
            f"a policy file with the factory answers {sorted(named)} has the format "
            f"{expected}, not {header['format']}"
        )


def _check_repeat_is_revisited(shape: Mapping[str, Any]) -> None:
    if shape.get("factory_repeat", False) and not shape.get("factory_change", False):
        raise ValueError(
            "the policy leaves factories on repeat but does not say when to change their queue "
            "(factory_repeat without factory_change): the bot would never look at them again"
        )


def read_header(path: Path) -> dict[str, Any]:
    """The header of an ONNX policy bundle written by `write_file`."""
    with path.open("rb") as file:
        data = file.read(len(MAGIC) + 4)
        if data[: len(MAGIC)] != MAGIC:
            raise ValueError(f"{path}: not an ONNX policy file")
        if len(data) < len(MAGIC) + 4:
            raise ValueError(f"{path}: the ONNX policy file is cut short")
        (length,) = struct.unpack_from("<I", data, len(MAGIC))
        text = file.read(length)
        if len(text) < length:
            raise ValueError(f"{path}: the ONNX policy file is cut short")
        return json.loads(text)


class OnnxPolicy:
    """Reference Python evaluator for an exported `.r8onnx` bundle (for test vector
    verification and `reason8 bot check --policy`)."""

    def __init__(
        self,
        header: dict[str, Any],
        evaluators: dict[str, Any],
        input_dtypes: dict[str, dict[str, np.dtype[Any]]],
    ) -> None:
        self.header = header
        self._evaluators = evaluators
        self._input_dtypes = input_dtypes

    @classmethod
    def load(cls, path: Path) -> OnnxPolicy:
        import onnx
        from onnx import helper
        from onnx.reference import ReferenceEvaluator
        from onnx.reference.op_run import OpRun

        class GatherElements(OpRun):
            """Avoids NumPy's 64-array limit in onnx.reference's default np.choose."""

            def _run(self, data: np.ndarray, indices: np.ndarray, axis: int = 0) -> tuple[Any]:
                return (np.take_along_axis(data, indices, axis=axis),)

        data = path.read_bytes()
        if data[: len(MAGIC)] != MAGIC:
            raise ValueError(f"{path}: not an ONNX policy file")
        (length,) = struct.unpack_from("<I", data, len(MAGIC))
        start = len(MAGIC) + 4
        header = json.loads(data[start : start + length])
        payload = data[start + length :]
        evaluators: dict[str, Any] = {}
        input_dtypes: dict[str, dict[str, np.dtype[Any]]] = {}
        for name, info in header["models"].items():
            raw = payload[info["offset"] : info["offset"] + info["size"]]
            proto = onnx.load_from_string(raw)
            input_dtypes[name] = {
                inp.name: helper.tensor_dtype_to_np_dtype(inp.type.tensor_type.elem_type)
                for inp in proto.graph.input
            }
            evaluators[name] = ReferenceEvaluator(proto, new_ops=[GatherElements])
        check_factory_answers(
            header, evaluators["encode"].output_names, evaluators["heads"].output_names
        )
        return cls(header, evaluators, input_dtypes)

    def _run(self, subgraph: str, feeds: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        evaluator = self._evaluators[subgraph]
        dtypes = self._input_dtypes[subgraph]
        typed = {name: np.asarray(feeds[name], dtype=dtype) for name, dtype in dtypes.items()}
        outputs = evaluator.run(None, typed)
        return dict(zip(evaluator.output_names, outputs, strict=True))

    def encode(self, batch: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return self._run("encode", {name: batch[name] for name in SAMPLE_ARRAYS})

    def evaluate_decision(
        self, batch: Mapping[str, np.ndarray], orders: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, np.ndarray]]:
        """Evaluate every head of `orders` for a single-sample `batch`."""
        encoded = self.encode(batch)
        no_previous = int(self.header["shape"]["answers"])
        previous_answer, previous_dx, previous_dz, previous_has_place = no_previous, 0.0, 0.0, 0.0
        results: list[dict[str, np.ndarray]] = []
        for position, order in enumerate(orders):
            order_out = self._run(
                "order",
                {
                    "torso": encoded["torso"],
                    "previous_answer": np.array([previous_answer]),
                    "previous_dx": np.array([previous_dx]),
                    "previous_dz": np.array([previous_dz]),
                    "previous_has_place": np.array([previous_has_place]),
                    "position": np.array([position]),
                },
            )
            answer = int(order["answer"])
            heads_out = self._run(
                "heads",
                {
                    "state": order_out["state"],
                    "answer": np.array([answer]),
                    "target_keys": encoded["target_keys"],
                    "target_present": encoded["target_present"],
                    "target_offsets": encoded["target_offsets"],
                    "spot_keys": encoded["spot_keys"],
                    "spot_present": encoded["spot_present"],
                    "anchor_keys": encoded["anchor_keys"],
                    "anchor_static_valid": encoded["anchor_static_valid"],
                    "previous_dx": np.array([previous_dx]),
                    "previous_dz": np.array([previous_dz]),
                    "previous_has_place": np.array([previous_has_place]),
                },
            )
            anchor = (
                int(order["anchor"]) if "anchor" in order else int(heads_out["anchor"][0].argmax())
            )
            cell_out = self._run(
                "cell",
                {
                    "given": heads_out["given"],
                    "anchor_entities": encoded["anchor_entities"],
                    "anchor": np.array([anchor]),
                },
            )
            results.append(
                {
                    "what": order_out["what"][0],
                    "stop": heads_out["stop"][0],
                    "facing": heads_out["facing"][0],
                    "target": heads_out["target"][0],
                    "spot": heads_out["spot"][0],
                    "anchors": heads_out["anchor"][0],
                    "cell": cell_out["cell"][0],
                    **{
                        head: heads_out[head][0]
                        for head in ("repeat", "replace")
                        if head in heads_out
                    },
                }
            )
            previous_answer = answer
            previous_dx = float(order["dx"])
            previous_dz = float(order["dz"])
            previous_has_place = 1.0 if order["has_place"] else 0.0
        return results

    def stop_logits(self, arrays: Mapping[str, np.ndarray]) -> np.ndarray:
        """Stop logits for a single-sample batch carrying `orders_what/dx/dz/has_place`."""
        encoded = self.encode(arrays)
        no_previous = int(self.header["shape"]["answers"])
        previous_answer, previous_dx, previous_dz, previous_has_place = no_previous, 0.0, 0.0, 0.0
        count = int(arrays["orders_what"].shape[1])
        stops = np.zeros(count, dtype=np.float32)
        for position in range(count):
            answer = int(arrays["orders_what"][0, position])
            order_out = self._run(
                "order",
                {
                    "torso": encoded["torso"],
                    "previous_answer": np.array([previous_answer]),
                    "previous_dx": np.array([previous_dx]),
                    "previous_dz": np.array([previous_dz]),
                    "previous_has_place": np.array([previous_has_place]),
                    "position": np.array([position]),
                },
            )
            heads_out = self._run(
                "heads",
                {
                    "state": order_out["state"],
                    "answer": np.array([max(answer, 0)]),
                    "target_keys": encoded["target_keys"],
                    "target_present": encoded["target_present"],
                    "target_offsets": encoded["target_offsets"],
                    "spot_keys": encoded["spot_keys"],
                    "spot_present": encoded["spot_present"],
                    "anchor_keys": encoded["anchor_keys"],
                    "anchor_static_valid": encoded["anchor_static_valid"],
                    "previous_dx": np.array([previous_dx]),
                    "previous_dz": np.array([previous_dz]),
                    "previous_has_place": np.array([previous_has_place]),
                },
            )
            stops[position] = float(np.asarray(heads_out["stop"]).reshape(-1)[0])
            if answer >= 0:
                previous_answer = answer
                previous_dx = float(arrays["orders_dx"][0, position])
                previous_dz = float(arrays["orders_dz"][0, position])
                previous_has_place = 1.0 if arrays["orders_has_place"][0, position] else 0.0
            else:
                previous_answer, previous_dx, previous_dz, previous_has_place = (
                    no_previous,
                    0.0,
                    0.0,
                    0.0,
                )
        return stops


def batch_of(decisions: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """The sample arrays of vectors' decisions (their inputs and orders)."""
    arrays = samples._empty(len(decisions))
    arrays["numeric"] = np.array([d["inputs"]["numeric"] for d in decisions], np.float16)
    arrays["categorical"] = np.array([d["inputs"]["categorical"] for d in decisions], np.int16)
    for sample, decision in enumerate(decisions):
        for name in samples.ENTITY_ARRAYS:
            values = decision["inputs"][name]
            arrays[name][sample, : len(values)] = values
        for order, given in enumerate(decision["orders"]):
            arrays["orders_what"][sample, order] = given["answer"]
            arrays["orders_dx"][sample, order] = given["dx"]
            arrays["orders_dz"][sample, order] = given["dz"]
            arrays["orders_has_place"][sample, order] = given["has_place"]
    return arrays
