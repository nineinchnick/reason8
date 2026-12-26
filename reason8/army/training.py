"""Train the army model by imitation: the players' answers, units, places and commands.

The samples (`reason8.army.samples`) are read a few chunks of games at a time, shuffled
together, padded and fed to the GPU from a thread. Each head is trained where it applies
(`losses`): the answer at every sample; the threat, the units (none an earlier gesture of
the moment took), the anchor and cell and the command at gestures that sent army, pulled
it back or moved it in place. The heads after the answer are given the player's answer,
threat and units, and the cell the anchor the place is labelled with among the anchors
the model has (`network.place_labels`).

The weights at the end of the learning-rate schedule are kept, as for the builders'
policy; the losses on a fixed part of the validation split are recorded on the way. With
`Config.patience`, training stops early once the answer's validation loss has not fallen
for that many evaluations, and the weights with the lowest are kept.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reason8.army import command, network, samples
from reason8.context import sample_lock
from reason8.openings.dataset import _code_version
from reason8.policy.training import (
    PREFETCH_DEPTH,
    HeadLoss,
    PinnedBatchPool,
    _binary_cross_entropy,
    _cross_entropy,
    append_run_ledger,
    autocast,
    combine_losses,
    prefetched,
    to_device,
)

FORMAT = "reason8.army-model/2"
#: The arrays of one sample, besides the entities and the team vector.
FIXED = (
    "threat",
    "frame",
    "base_dx",
    "base_dz",
    "vector_index",
    "vector_age",
    "answer",
    "command",
    "has_place",
    "place_dx",
    "place_dz",
    "true_units",
    "threat_label",
)
HEADS = ("what", "threat", "units", "anchor", "cell", "command")


@dataclass
class Config(command.GroupOptions):
    name: str = command.NAME
    epochs: float = 4.0
    batch: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 1000
    training_games: int | None = None  # None: every training game
    parts_at_once: int = 4  # chunks of games shuffled together
    validation_parts: int = 2  # chunks of the validation split the loss is watched on
    evaluations_per_epoch: int = 2
    #: Evaluations without a lower validation loss of the answer before training stops,
    #: keeping the weights with the lowest; None: train to the end of the schedule.
    patience: int | None = None
    seed: int = 0

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


#: Settings that older checkpoints record and this code no longer has, with the value it
#: always trains with.
DROPPED_SETTINGS = {
    "scaled_pointers": False,
    "loss_weighting": "uniform",
    "compile": False,
    "cache_validation": True,
}


def saved_settings(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """The settings a checkpoint was trained with, as `Config.to_json` gives them now. A
    dropped setting with another value stays, so that the training is not resumed."""
    return {
        name: value
        for name, value in checkpoint["config"].items()
        if name not in DROPPED_SETTINGS or value != DROPPED_SETTINGS[name]
    }


# --- reading the samples


def load_parts(parts: Sequence[Path], extra: Sequence[str] = ()) -> dict[str, np.ndarray]:
    """The samples of `parts` as one set of arrays: the fixed ones and `extra` concatenated,
    the ragged ones with their offsets and the team vectors with their indices shifted."""
    found: dict[str, list[np.ndarray]] = {}
    shift = {group: 0 for group in samples.GROUPS}
    vectors = 0
    for part in parts:
        for name in (*FIXED, *extra):
            found.setdefault(name, []).append(np.load(part / f"{name}.npy"))
        index = found["vector_index"][-1]
        found["vector_index"][-1] = np.where(index >= 0, index + vectors, -1).astype(np.int32)
        for name in ("vectors_numeric", "vectors_categorical"):
            found.setdefault(name, []).append(np.load(part / f"{name}.npy"))
        vectors += found["vectors_numeric"][-1].shape[0]
        for group in samples.GROUPS:
            offset = np.load(part / f"{group}_offset.npy").astype(np.int64)
            found.setdefault(f"{group}_offset", []).append(offset[:-1] + shift[group])
            for field in (*samples.FIELDS[group], *(["chosen"] if group == "army" else [])):
                found.setdefault(f"{group}_{field}", []).append(
                    np.load(part / f"{group}_{field}.npy")
                )
            shift[group] += int(offset[-1])
    arrays = {name: np.concatenate(values) for name, values in found.items()}
    for group in samples.GROUPS:
        arrays[f"{group}_offset"] = np.append(arrays[f"{group}_offset"], shift[group])
    return arrays


def padded(arrays: Mapping[str, np.ndarray], rows: np.ndarray) -> dict[str, np.ndarray]:
    """The samples `rows` of `arrays` (`load_parts`) with every group padded to its limit
    and a ``<group>_mask``, and the team vector of each."""
    found = {name: arrays[name][rows] for name in (*FIXED, *extra_names(arrays))}
    index = arrays["vector_index"][rows]
    safe = np.maximum(index, 0)
    found["numeric"] = arrays["vectors_numeric"][safe]
    # a point without a team vector gets categories of their own (the embeddings' last row)
    found["categorical"] = np.where(
        (index >= 0)[:, None], arrays["vectors_categorical"][safe], np.iinfo(np.int16).max
    ).astype(np.int16)
    for group, limit in samples.LIMITS.items():
        offset = arrays[f"{group}_offset"]
        start = offset[rows]
        count = np.minimum(offset[rows + 1] - start, limit)
        slots = np.arange(limit)
        mask = slots[None, :] < count[:, None]
        position = np.where(mask, start[:, None] + slots[None, :], 0)
        found[f"{group}_mask"] = mask
        fields = [*samples.FIELDS[group], *(["chosen"] if group == "army" else [])]
        for field in fields:
            flat = arrays[f"{group}_{field}"]
            if flat.size == 0:
                found[f"{group}_{field}"] = np.zeros(mask.shape, flat.dtype)
                continue
            values = flat[np.minimum(position, flat.size - 1)]
            found[f"{group}_{field}"] = np.where(mask, values, 0).astype(flat.dtype)
    return found


def extra_names(arrays: Mapping[str, np.ndarray]) -> list[str]:
    """The extra per-sample arrays loaded besides `FIXED` (for scoring)."""
    known = set(FIXED) | {"vectors_numeric", "vectors_categorical", "army_chosen"}
    for group in samples.GROUPS:
        known |= {f"{group}_offset", *(f"{group}_{field}" for field in samples.FIELDS[group])}
    return [name for name in arrays if name not in known]


def to_tensors(found: Mapping[str, np.ndarray], pin: bool) -> dict[str, torch.Tensor]:
    tensors = {}
    for name, array in found.items():
        if array.dtype == np.uint16:
            array = array.astype(np.int32)
        tensor = torch.from_numpy(np.ascontiguousarray(array))
        tensors[name] = tensor.pin_memory() if pin else tensor
    return tensors


def batches(
    parts: Sequence[Path],
    size: int,
    generator: np.random.Generator,
    parts_at_once: int,
    shuffle: bool = True,
    extra: Sequence[str] = (),
    pool: PinnedBatchPool | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Batches of `size` samples of `parts`, read `parts_at_once` at a time and shuffled
    together (`shuffle`), padded, as CPU tensors (or pre-allocated pinned buffers when `pool`
    is given)."""
    order = generator.permutation(len(parts)) if shuffle else np.arange(len(parts))
    for start in range(0, len(order), parts_at_once):
        arrays = load_parts([parts[k] for k in order[start : start + parts_at_once]], extra)
        count = arrays["answer"].shape[0]
        rows = generator.permutation(count) if shuffle else np.arange(count)
        for first in range(0, count, size):
            chosen = rows[first : first + size]
            if shuffle:
                chosen = np.sort(chosen)
            if pool is not None:
                yield pool.copy(padded(arrays, chosen), size)
            else:
                yield to_tensors(padded(arrays, chosen), pin=False)
        del arrays


# --- the model and its losses


def type_classes(inputs: Mapping[str, Any]) -> torch.Tensor:
    """The class of every unit type, with radar blips and unknown types (the last row)
    of no class (-1)."""
    classes = list(inputs["type_class"]) + [-1]
    radar = inputs["radar_type"]
    if 0 <= radar < len(classes):
        classes[radar] = -1
    return torch.tensor(classes, dtype=torch.long)


def make_model(manifest: Mapping[str, Any], config: Config) -> network.ArmyModel:
    """A model for the samples of `manifest`."""
    inputs = manifest["inputs"]
    shape = network.Shape(
        unit_types=len(inputs["unit_types"]),
        numeric=len(inputs["numeric"]),
        categories=tuple(len(values) + 1 for values in inputs["categorical"].values()),
        threat=len(manifest["settings"]["moment_features"]),
        **config.group_flags(),
    )
    return network.ArmyModel(shape, type_classes(inputs))


def moving(batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    answer = batch["answer"].long()
    found = torch.zeros_like(answer, dtype=torch.bool)
    for value in samples.MOVING:
        found |= answer == value
    return found


def losses(model: network.ArmyModel, batch: Mapping[str, torch.Tensor]) -> dict[str, HeadLoss]:
    """The mean loss of each head over the samples it applies to, and their number."""
    out = model(batch)
    is_moving = moving(batch)
    found = {"what": _cross_entropy(out["what"], batch["answer"], torch.ones_like(is_moving))}
    found["threat"] = _cross_entropy(
        out["threat"], batch["threat_label"], is_moving & (batch["threat_label"] >= 0)
    )
    moved = is_moving & (batch["true_units"] > 0)
    present = batch["army_mask"] & moved.unsqueeze(-1)
    present &= batch["army_given"] == 0
    units_loss, present_count, _ = _binary_cross_entropy(
        out["units"], batch["army_chosen"], present
    )
    units_count = torch.where(present_count > 0, moved.sum(), torch.zeros_like(present_count))
    found["units"] = HeadLoss(units_loss, units_count, units_count.float())
    place = torch.stack([batch["place_dx"], batch["place_dz"]], dim=-1).float()
    anchor, cell = network.place_labels(out["anchor_places"], out["anchor_valid"], place)
    placed = is_moving & (batch["has_place"] > 0) & (anchor >= 0)
    found["anchor"] = _cross_entropy(out["anchor"], anchor, placed)
    logits = model.cell_logits(out["placed"], out["anchor_encodings"], anchor)
    found["cell"] = _cross_entropy(logits, cell, placed)
    command = batch["command"].long()
    found["command"] = _cross_entropy(out["command"], command, is_moving & (command >= 0))
    return found


def numeric_normalisation(parts: Sequence[Path], count: int = 4) -> tuple[np.ndarray, np.ndarray]:
    numeric = np.concatenate(
        [np.load(part / "vectors_numeric.npy").astype(np.float32) for part in parts[:count]]
    )
    mean = numeric.mean(axis=0)
    scale = numeric.std(axis=0)
    return mean, np.where(scale > 1e-3, scale, 1.0)


def evaluate_losses(
    model: network.ArmyModel,
    parts: Sequence[Path],
    device: torch.device,
    batch: int = 4096,
    cached_batches: Sequence[Mapping[str, torch.Tensor]] | None = None,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, torch.Tensor] = {}
    generator = np.random.default_rng(0)
    source = (
        cached_batches
        if cached_batches is not None
        else batches(parts, batch, generator, len(parts), shuffle=False)
    )
    with torch.no_grad(), autocast(device):
        for cpu in source:
            for head, (value, count, _) in losses(model, to_device(cpu, device)).items():
                weighted = value.detach() * count
                sums[head] = sums[head] + weighted if head in sums else weighted
                counts[head] = counts[head] + count if head in counts else count.clone()
    model.train()
    per_head = {head: sums[head].item() / max(int(counts[head].item()), 1) for head in sums}
    per_head["total"] = sum(per_head.values())
    return per_head


def train(
    directory: Path,
    out: Path,
    config: Config,
    log=lambda message: print(message, file=sys.stderr, flush=True),
    overwrite: bool = False,
) -> Path:
    """Train an army model on the samples in `directory`; write it to ``out/<name>.pt``.
    A run that stopped goes on from its checkpoint."""
    with sample_lock.reading(directory):
        return _train(directory, out, config, log, overwrite=overwrite)


def _train(directory: Path, out: Path, config: Config, log, *, overwrite: bool) -> Path:
    path = out / f"{config.name}.pt"
    checkpoint = out / f"{config.name}.checkpoint.pt"
    if path.exists() and not checkpoint.is_file() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
    started = time.monotonic()
    torch.manual_seed(config.seed)
    generator = np.random.default_rng(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    manifest = json.loads((directory / "manifest.json").read_text())
    train_parts = samples.parts_of(directory, "train")
    if config.training_games is not None:
        chosen = generator.permutation(len(train_parts))
        wanted = math.ceil(config.training_games / samples.GAMES_PER_CHUNK)
        train_parts = [train_parts[k] for k in sorted(chosen[:wanted])]
    validation_parts = samples.parts_of(directory, "validation")
    validation_parts = validation_parts[:: max(1, len(validation_parts) // config.validation_parts)]
    validation_parts = validation_parts[: config.validation_parts]
    train_samples = sum(
        np.load(part / "answer.npy", mmap_mode="r").shape[0] for part in train_parts
    )
    steps_per_epoch = math.ceil(train_samples / config.batch)
    total_steps = int(steps_per_epoch * config.epochs)
    log(
        f"{config.name}: {len(train_parts)} training parts, {train_samples} samples, "
        f"{total_steps} steps of {config.batch}"
    )
    model = make_model(manifest, config)
    mean, scale = numeric_normalisation(train_parts)
    model.set_normalisation(torch.from_numpy(mean), torch.from_numpy(scale))
    model.to(device)
    adam_kwargs: dict[str, Any] = {
        "lr": config.learning_rate,
        "weight_decay": config.weight_decay,
    }
    if device.type == "cuda":
        adam_kwargs["fused"] = True
    optimiser = torch.optim.AdamW(model.parameters(), **adam_kwargs)

    def learning_rate(step: int) -> float:
        if step < config.warmup_steps:
            return (step + 1) / config.warmup_steps
        progress = (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, learning_rate)
    evaluate_every = max(1, steps_per_epoch // config.evaluations_per_epoch)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] = {"loss": math.inf, "step": None, "state": None, "since": 0}
    step = 0
    earlier_minutes = 0.0
    out.mkdir(parents=True, exist_ok=True)
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved_settings(saved) != config.to_json():
            raise RuntimeError(f"{checkpoint} was trained with another config: remove it first")
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        scheduler.load_state_dict(saved["scheduler"])
        step, history, earlier_minutes = saved["step"], saved["history"], saved["minutes"]
        best = saved.get("best", best)
        generator = np.random.default_rng([config.seed, step])
        log(f"{config.name}: resumed from {checkpoint} at step {step}")
    validation_batches = (
        list(
            batches(
                validation_parts,
                4096,
                np.random.default_rng(0),
                len(validation_parts),
                shuffle=False,
            )
        )
        if validation_parts
        else None
    )
    pool = PinnedBatchPool(slots=PREFETCH_DEPTH + 4, pin=device.type == "cuda")
    running: dict[str, torch.Tensor] = {}
    window_steps = 0
    window_started = time.monotonic()

    def minutes() -> float:
        return earlier_minutes + (time.monotonic() - started) / 60

    def stream() -> Iterator[dict[str, torch.Tensor]]:
        while True:
            yield from batches(
                train_parts, config.batch, generator, config.parts_at_once, pool=pool
            )

    model.train()
    for cpu in prefetched(stream(), depth=PREFETCH_DEPTH):
        if step >= total_steps or (
            config.patience is not None and best["since"] >= config.patience
        ):
            break
        batch = to_device(cpu, device)
        with autocast(device):
            found = losses(model, batch)
        loss = combine_losses(found)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        scheduler.step()
        step += 1
        window_steps += 1
        for head, (value, _, _) in found.items():
            detached = value.detach()
            if head in running:
                running[head].add_(detached)
            else:
                running[head] = detached.clone()
        if step % evaluate_every == 0 or step == total_steps:
            seconds = time.monotonic() - window_started
            validation = evaluate_losses(
                model, validation_parts, device, cached_batches=validation_batches
            )
            record = {
                "step": step,
                "epoch": round(step / steps_per_epoch, 3),
                "train": {head: value.item() / window_steps for head, value in running.items()},
                "validation": validation,
                "samples_per_second": window_steps * config.batch / max(seconds, 1e-9),
                "minutes": minutes(),
            }
            history.append(record)
            if validation["what"] < best["loss"]:
                best = {
                    "loss": validation["what"],
                    "step": step,
                    "state": {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.state_dict().items()
                    },
                    "since": 0,
                }
            else:
                best["since"] += 1
            log(
                f"step {step}/{total_steps} epoch {record['epoch']}: validation "
                + ", ".join(f"{head} {value:.4f}" for head, value in validation.items())
                + f"; {record['samples_per_second']:.0f} samples/s"
            )
            torch.save(
                {
                    "config": config.to_json(),
                    "model": {
                        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                    },
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": step,
                    "history": history,
                    "best": best,
                    "minutes": minutes(),
                },
                checkpoint.with_suffix(".tmp"),
            )
            checkpoint.with_suffix(".tmp").replace(checkpoint)
            running = {}
            window_steps = 0
            window_started = time.monotonic()

    kept_step = step
    if config.patience is not None and best["state"] is not None:
        model.load_state_dict(best["state"])
        kept_step = best["step"]
        log(f"{config.name}: keeping the weights of step {kept_step} (answer {best['loss']:.4f})")
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    code_version = _code_version()
    total_minutes = minutes()
    weight_count = network.weights(model)
    torch.save(
        {
            "format": FORMAT,
            "name": config.name,
            "shape": model.shape.to_json(),
            "state": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
            "config": config.to_json(),
            "samples": {
                "directory": directory.name,
                "built_at": manifest["built_at"],
                "train_samples": train_samples,
                "train_parts": [part.name for part in train_parts],
            },
            "training": {
                "trained_at": trained_at,
                "code": code_version,
                "torch": torch.__version__,
                "minutes": total_minutes,
                "steps": step,
                "kept_step": kept_step,
                "history": history,
                "weights": weight_count,
                "multiply_adds": network.multiply_adds(model.shape),
            },
        },
        path,
    )
    checkpoint.unlink(missing_ok=True)
    append_run_ledger(
        out,
        {
            "trained_at": trained_at,
            "kind": "army",
            "name": config.name,
            "path": str(path),
            "code": code_version,
            "config": config.to_json(),
            "samples": {
                "directory": directory.name,
                "built_at": manifest["built_at"],
                "train_samples": train_samples,
            },
            "steps": step,
            "kept_step": kept_step,
            "minutes": round(total_minutes, 3),
            "weights": weight_count,
            "final_validation": history[-1]["validation"] if history else None,
            "best_validation_what": best["loss"] if best["step"] is not None else None,
            "best_validation_step": best["step"],
        },
    )
    log(f"{path}: {step} steps, {total_minutes:.0f} min")
    return path


def load(path: Path, device: torch.device) -> tuple[network.ArmyModel, dict[str, Any]]:
    document = torch.load(path, map_location="cpu", weights_only=False)
    model = network.ArmyModel(network.Shape.from_json(document["shape"]))
    model.load_state_dict(document["state"])
    return model.to(device).eval(), document
