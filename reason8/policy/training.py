"""Train the policy by imitation: the players' orders with their targets and places.

The samples (`reason8.policy.samples`) are read a few chunks of games at a time, shuffled
together and fed to the GPU from a thread, so that the network never waits on the disk.
Each head is trained only where it applies (`losses`): the answer and the stop answer for
every order of a batch, the target for jobs whose target is among the entities, the spot
for extractors, the anchor, cell and facing for other structures. The heads after the
answer are given the player's answer, and the cell the anchor the place is labelled with.

The strategy is dropped at random, as in AlphaStar's training: the opening and factories
are kept with probability `Config.keep_opening`, the roles at minutes 10 and 20 with
`Config.keep_counts`, so that the policy also plays without one. The weights at the end
of the learning-rate schedule are kept; the losses on a fixed part of the validation split
are recorded on the way. Choosing the weights by the lowest sum of the losses picked
early ones: the facing's validation loss swings by half a nat between evaluations while
the answer's still falls.
"""

from __future__ import annotations

import dataclasses
import json
import math
import queue
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from reason8.openings.dataset import _code_version
from reason8.policy import network, samples

VECTOR = ["numeric", "categorical", "mask"]
STRATEGY = ["strategy_opening", "strategy_factories", "strategy_roles", "strategy_known"]
ENTITIES = [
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
]
ORDERS = [
    "orders_what",
    "orders_kind",
    "orders_target",
    "orders_spot",
    "orders_anchor",
    "orders_cell",
    "orders_facing",
    "orders_dx",
    "orders_dz",
    "orders_has_place",
    "orders_stop",
]
#: The kinds of orders whose target is a unit, a feature, or either.
UNIT_TARGETS = (samples.ASSIST_BUILD, samples.GUARD, samples.REPAIR)
FEATURE_TARGETS = (samples.RESURRECT,)
EITHER_TARGETS = (samples.RECLAIM_FEATURE, samples.RECLAIM_UNIT)
HEADS = ("what", "stop", "facing", "target", "spot", "anchor", "cell")
LOSS_WEIGHTINGS = ("uniform", "frequency", "sqrt")


@dataclass
class Config:
    name: str = "neural_policy_v2"
    epochs: float = 6.0
    batch: int = 1024
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 1000
    keep_opening: float = 0.8
    keep_counts: float = 0.5
    use_entities: bool = True
    use_strategy: bool = True
    scaled_pointers: bool = False
    loss_weighting: str = "uniform"
    width: float = 1.0  # every hidden size of the network, times this
    entity: int | None = None  # the size of an entity's encoding, after the width
    attention_layers: int = 0  # layers of attention between the entities
    attention_heads: int = 4
    attention_nearest: int = 0  # entities nearest to the builder that attend (0: all)
    attention_spots: int = 0  # of those, the metal spots nearest to the builder at least
    training_games: int | None = None  # None: every training game
    parts_at_once: int = 4  # chunks of games shuffled together
    validation_parts: int = 4  # chunks of the validation split the loss is watched on
    evaluations_per_epoch: int = 2
    #: Evaluations without a lower validation loss of the answer before training stops,
    #: keeping the weights with the lowest; None: train to the end of the schedule.
    patience: int | None = None
    compile: bool = False
    cache_validation: bool = True
    seed: int = 0

    def to_json(self) -> dict[str, Any]:
        document = dataclasses.asdict(self)
        # configs that leave these at their defaults are written as before them, so that
        # earlier files and checkpoints compare equal
        if self.entity is None:
            del document["entity"]
        if self.attention_layers == 0:
            del document["attention_layers"], document["attention_heads"]
        if self.attention_nearest == 0:
            del document["attention_nearest"]
        if self.attention_spots == 0:
            del document["attention_spots"]
        return document


def array_names(use_entities: bool, use_strategy: bool) -> list[str]:
    return [
        *VECTOR,
        *(STRATEGY if use_strategy else []),
        *(ENTITIES if use_entities else []),
        *ORDERS,
    ]


def parts_of(directory: Path, split: str) -> list[Path]:
    return sorted(path for path in (directory / split).iterdir() if path.is_dir())


PREFETCH_DEPTH = 8


class PinnedBatchPool:
    """Ring buffer of pre-allocated CPU tensors (pinned on CUDA) to avoid per-batch
    ``pin_memory()`` (``cudaHostAlloc``) calls during prefetched training."""

    def __init__(self, slots: int, pin: bool) -> None:
        self._slots = max(1, slots)
        self._pin = pin
        self._buffers: list[dict[str, torch.Tensor]] = []
        self._capacity = 0
        self._cursor = 0

    def _ensure(
        self, spec: Mapping[str, tuple[tuple[int, ...], torch.dtype]], capacity: int
    ) -> None:
        if self._buffers and self._capacity >= capacity:
            return
        self._capacity = capacity
        self._buffers = [
            {
                name: torch.empty((capacity, *tail), dtype=dtype, pin_memory=self._pin)
                for name, (tail, dtype) in spec.items()
            }
            for _ in range(self._slots)
        ]

    def gather(
        self, group: Mapping[str, np.ndarray], chosen: np.ndarray, capacity: int
    ) -> dict[str, torch.Tensor]:
        """Gather `chosen` rows of every array in `group` into the next buffer slot."""
        if not self._buffers or self._capacity < capacity:
            spec = {
                name: (array.shape[1:], torch.from_numpy(array[:0]).dtype)
                for name, array in group.items()
            }
            self._ensure(spec, capacity)
        slot = self._buffers[self._cursor]
        self._cursor = (self._cursor + 1) % self._slots
        count = len(chosen)
        out: dict[str, torch.Tensor] = {}
        for name, array in group.items():
            target = slot[name][:count]
            np.take(array, chosen, axis=0, out=target.numpy())
            out[name] = target
        return out

    def copy(self, arrays: Mapping[str, np.ndarray], capacity: int) -> dict[str, torch.Tensor]:
        """Copy already-sliced `arrays` into the next buffer slot (converting uint16)."""
        converted = {
            name: (array.astype(np.int32) if array.dtype == np.uint16 else array)
            for name, array in arrays.items()
        }
        if not self._buffers or self._capacity < capacity:
            spec = {
                name: (array.shape[1:], torch.from_numpy(array[:0]).dtype)
                for name, array in converted.items()
            }
            self._ensure(spec, capacity)
        slot = self._buffers[self._cursor]
        self._cursor = (self._cursor + 1) % self._slots
        count = next(iter(converted.values())).shape[0]
        out: dict[str, torch.Tensor] = {}
        for name, array in converted.items():
            target = slot[name][:count]
            target.copy_(torch.from_numpy(np.ascontiguousarray(array)))
            out[name] = target
        return out


def load_parts(parts: Sequence[Path], names: Sequence[str]) -> dict[str, np.ndarray]:
    def load_one(part: Path) -> dict[str, np.ndarray]:
        return {name: np.load(part / f"{name}.npy") for name in names}

    if len(parts) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(parts))) as executor:
            loaded = list(executor.map(load_one, parts))
    else:
        loaded = [load_one(part) for part in parts]
    return {name: np.concatenate([part[name] for part in loaded]) for name in names}


def batches(
    parts: Sequence[Path],
    names: Sequence[str],
    size: int,
    generator: np.random.Generator,
    parts_at_once: int,
    shuffle: bool = True,
    pool: PinnedBatchPool | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Batches of `size` samples of `parts`, read `parts_at_once` at a time and shuffled
    together (`shuffle`), as CPU tensors (or pre-allocated pinned buffers when `pool` is
    given); the last batch of a group may be smaller."""
    order = generator.permutation(len(parts)) if shuffle else np.arange(len(parts))
    for start in range(0, len(order), parts_at_once):
        group = load_parts([parts[k] for k in order[start : start + parts_at_once]], names)
        count = len(group[names[0]])
        rows = generator.permutation(count) if shuffle else np.arange(count)
        for first in range(0, count, size):
            chosen = rows[first : first + size]
            if shuffle:
                chosen = np.sort(chosen)  # faster gathers
            if pool is not None:
                yield pool.gather(group, chosen, size)
            else:
                yield {
                    name: torch.from_numpy(np.ascontiguousarray(array[chosen]))
                    for name, array in group.items()
                }
        del group


def prefetched(iterator: Iterator, depth: int = 8) -> Iterator:
    """`iterator` run in a thread, `depth` items ahead."""
    items: queue.Queue = queue.Queue(depth)
    done = object()

    def work() -> None:
        try:
            for item in iterator:
                items.put(item)
        finally:
            items.put(done)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    while (item := items.get()) is not done:
        yield item


def to_device(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()}


def autocast(device: torch.device):
    """Mixed precision on the GPU (bfloat16); none on the CPU."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def with_strategy_kept(
    batch: dict[str, torch.Tensor],
    keep_opening: float,
    keep_counts: float,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """`batch` with ``keep_opening`` and ``keep_counts``: whether each sample's strategy
    parts are shown, drawn with the given probabilities (1.0: always, 0.0: never)."""
    count = batch["orders_what"].shape[0]
    device = batch["orders_what"].device
    for name, probability in (("keep_opening", keep_opening), ("keep_counts", keep_counts)):
        if probability >= 1.0:
            batch[name] = torch.ones(count, device=device)
        elif probability <= 0.0:
            batch[name] = torch.zeros(count, device=device)
        else:
            drawn = torch.rand(count, device=device, generator=generator)
            batch[name] = (drawn < probability).float()
    return batch


def masked_what(logits: torch.Tensor, batch: Mapping[str, torch.Tensor], masks: torch.Tensor):
    """The answer logits with the answers the builder cannot give removed (ADR 0007)."""
    allowed = masks[batch["mask"].long()].unsqueeze(1)
    return logits.masked_fill(~allowed, network.NEGATIVE)


def target_groups(kind: torch.Tensor, units: int, total: int) -> torch.Tensor:
    """Which entities (units first, then features) an order of each kind can target."""
    is_unit = torch.zeros(total, dtype=torch.bool, device=kind.device)
    is_unit[:units] = True
    unit_kind = torch.zeros_like(kind, dtype=torch.bool)
    for value in UNIT_TARGETS:
        unit_kind |= kind == value
    feature_kind = torch.zeros_like(kind, dtype=torch.bool)
    for value in FEATURE_TARGETS:
        feature_kind |= kind == value
    return torch.where(
        unit_kind.unsqueeze(-1),
        is_unit,
        torch.where(feature_kind.unsqueeze(-1), ~is_unit, torch.ones_like(is_unit)),
    )


def _cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, where: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    count = where.sum()
    masked_labels = torch.where(where, labels.long(), -100)
    total = functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        masked_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    return total / count.clamp(min=1), count


def _binary_cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, where: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    count = where.sum()
    safe_logits = torch.where(where, logits.float(), torch.zeros_like(logits, dtype=torch.float32))
    safe_labels = torch.where(where, labels.float(), torch.zeros_like(labels, dtype=torch.float32))
    per_item = functional.binary_cross_entropy_with_logits(
        safe_logits, safe_labels, reduction="none"
    )
    return (per_item * where.float()).sum() / count.clamp(min=1), count


def losses(
    model: network.Policy, batch: Mapping[str, torch.Tensor], masks: torch.Tensor
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """The mean loss of each head over the orders it applies to, and their number."""
    out = model(batch)
    what = batch["orders_what"].long()
    valid = what >= 0
    kind = batch["orders_kind"].long()
    allowed = masks[batch["mask"].long()].unsqueeze(1).expand(-1, what.shape[1], -1).clone()
    allowed.scatter_(2, what.clamp(min=0).unsqueeze(-1), True)  # the player's answer counts
    found = {
        "what": _cross_entropy(out["what"].masked_fill(~allowed, network.NEGATIVE), what, valid)
    }
    stop = batch["orders_stop"].float()
    found["stop"] = _binary_cross_entropy(out["stop"], stop, valid)
    facing = batch["orders_facing"].long()
    found["facing"] = _cross_entropy(out["facing"], facing, valid & (facing >= 0))
    if not model.shape.use_entities:
        return found
    target = batch["orders_target"].long()
    groups = target_groups(kind, samples.MAX_UNITS, out["target"].shape[-1])
    target_logits = out["target"].masked_fill(~groups, network.NEGATIVE)
    found["target"] = _cross_entropy(target_logits, target, valid & (target >= 0))
    spot = batch["orders_spot"].long()
    found["spot"] = _cross_entropy(out["spot"], spot, valid & (spot >= 0))
    anchor = batch["orders_anchor"].long()
    placed = valid & (anchor >= 0) & (batch["orders_cell"] >= 0)
    found["anchor"] = _cross_entropy(out["anchor"], anchor, placed)
    cell = model.cell_logits(out["given"], out["anchor_entities"], anchor)
    found["cell"] = _cross_entropy(cell, batch["orders_cell"].long(), placed)
    return found


def combine_losses(
    found: Mapping[str, tuple[torch.Tensor, torch.Tensor]], weighting: str = "uniform"
) -> torch.Tensor:
    """Combine per-head mean losses into one scalar training loss.

    ``"uniform"`` sums every head with weight 1 (the historical default).
    ``"frequency"`` weights each head by ``count / what_count`` so sparse heads
    with only a few examples in a batch do not inject gradient spikes equal to
    a full batch of ``what`` orders. ``"sqrt"`` weights by ``sqrt(count / what_count)``
    as an intermediate compromise.
    """
    if weighting == "uniform":
        return sum(value for value, _ in found.values())
    base = found["what"][1].clamp(min=1).float()
    if weighting == "frequency":
        return sum(value * (count.float() / base) for value, count in found.values())
    if weighting == "sqrt":
        return sum(value * torch.sqrt(count.float() / base) for value, count in found.values())
    raise ValueError(f"unknown loss_weighting {weighting!r}; expected one of {LOSS_WEIGHTINGS}")


def numeric_normalisation(parts: Sequence[Path], count: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """The mean and spread of the vector's numbers over the first `count` training parts."""
    numeric = np.concatenate(
        [np.load(part / "numeric.npy").astype(np.float32) for part in parts[:count]]
    )
    mean = numeric.mean(axis=0)
    scale = numeric.std(axis=0)
    return mean, np.where(scale > 1e-3, scale, 1.0)


def make_model(manifest: Mapping[str, Any], config: Config) -> network.Policy:
    inputs = manifest["inputs"]
    shape = network.Shape(
        answers=len(inputs["answers"]),
        unit_types=len(inputs["unit_types"]),
        roles=len(inputs["roles"]),
        numeric=len(inputs["numeric"]),
        categories=tuple(len(values) + 1 for values in inputs["categorical"].values()),
        use_entities=config.use_entities,
        use_strategy=config.use_strategy,
        attention_layers=config.attention_layers,
        attention_heads=config.attention_heads,
        attention_nearest=config.attention_nearest,
        attention_spots=config.attention_spots,
        scaled_pointers=config.scaled_pointers,
    )
    shape = shape.widened(config.width)
    if config.entity is not None:
        shape = dataclasses.replace(shape, entity=config.entity)
    return network.Policy(shape)


def mask_table(manifest: Mapping[str, Any], device: torch.device) -> torch.Tensor:
    inputs = manifest["inputs"]
    table = torch.zeros(len(inputs["masks"]), len(inputs["answers"]), dtype=torch.bool)
    for row, allowed in enumerate(inputs["masks"]):
        table[row, allowed] = True
    return table.to(device)


def evaluate_losses(
    model: network.Policy,
    parts: Sequence[Path],
    names: Sequence[str],
    masks: torch.Tensor,
    device: torch.device,
    batch: int = 4096,
    cached_batches: Sequence[Mapping[str, torch.Tensor]] | None = None,
) -> dict[str, float]:
    """The mean loss of each head on `parts`, with the whole strategy shown."""
    model.eval()
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, torch.Tensor] = {}
    generator = np.random.default_rng(0)
    source = (
        cached_batches
        if cached_batches is not None
        else batches(parts, names, batch, generator, len(parts), shuffle=False)
    )
    with torch.no_grad(), autocast(device):
        for cpu in source:
            found = losses(model, with_strategy_kept(to_device(cpu, device), 1.0, 1.0), masks)
            for head, (value, count) in found.items():
                weighted = value.detach() * count
                sums[head] = sums[head] + weighted if head in sums else weighted
                counts[head] = counts[head] + count if head in counts else count.clone()
    model.train()
    per_head = {head: sums[head].item() / max(int(counts[head].item()), 1) for head in sums}
    per_head["total"] = sum(per_head.values())
    return per_head


def append_run_ledger(out: Path, entry: Mapping[str, Any]) -> Path:
    """Append one JSON record of a finished training run to ``out/runs.jsonl``."""
    ledger = out / "runs.jsonl"
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(entry)) + "\n")
    return ledger


def train(
    directory: Path,
    out: Path,
    config: Config,
    log=lambda message: print(message, file=sys.stderr, flush=True),
    overwrite: bool = False,
) -> Path:
    """Train a policy on the samples in `directory`; write it to ``out/<name>.pt``."""
    if config.loss_weighting not in LOSS_WEIGHTINGS:
        raise ValueError(
            f"unknown loss_weighting {config.loss_weighting!r}; expected one of {LOSS_WEIGHTINGS}"
        )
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
    train_parts = parts_of(directory, "train")
    if config.training_games is not None:
        chosen = generator.permutation(len(train_parts))
        wanted = math.ceil(config.training_games / samples.GAMES_PER_CHUNK)
        train_parts = [train_parts[k] for k in sorted(chosen[:wanted])]
    all_validation_parts = parts_of(directory, "validation")
    validation_parts = all_validation_parts[
        :: max(1, len(all_validation_parts) // config.validation_parts)
    ][: config.validation_parts]
    names = array_names(config.use_entities, config.use_strategy)
    train_samples = sum(
        np.load(part / "orders_what.npy", mmap_mode="r").shape[0] for part in train_parts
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
    masks = mask_table(manifest, device)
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
    best: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_what: dict[str, Any] = {"loss": math.inf, "step": None, "state": None, "since": 0}
    step = 0
    earlier_minutes = 0.0
    out.mkdir(parents=True, exist_ok=True)
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["config"] != config.to_json():
            raise RuntimeError(f"{checkpoint} was trained with another config: remove it first")
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        scheduler.load_state_dict(saved["scheduler"])
        step, history, best, best_state = (
            saved["step"],
            saved["history"],
            saved["best"],
            saved["best_state"],
        )
        best_what = saved.get("best_what", best_what)
        earlier_minutes = saved["minutes"]
        # the batches after a resumption are drawn anew
        generator = np.random.default_rng([config.seed, step])
        log(f"{config.name}: resumed from {checkpoint} at step {step}")
    active_model: Any = torch.compile(model) if config.compile else model
    validation_batches = (
        list(
            batches(
                validation_parts,
                names,
                4096,
                np.random.default_rng(0),
                len(validation_parts),
                shuffle=False,
            )
        )
        if config.cache_validation and validation_parts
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
                train_parts, names, config.batch, generator, config.parts_at_once, pool=pool
            )

    model.train()
    for cpu in prefetched(stream(), depth=PREFETCH_DEPTH):
        if step >= total_steps or (
            config.patience is not None and best_what["since"] >= config.patience
        ):
            break
        batch = with_strategy_kept(to_device(cpu, device), config.keep_opening, config.keep_counts)
        with autocast(device):
            found = losses(active_model, batch, masks)
        loss = combine_losses(found, config.loss_weighting)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        scheduler.step()
        step += 1
        window_steps += 1
        for head, (value, _) in found.items():
            detached = value.detach()
            if head in running:
                running[head].add_(detached)
            else:
                running[head] = detached.clone()
        if step % evaluate_every == 0 or step == total_steps:
            seconds = time.monotonic() - window_started
            train_losses = {head: value.item() / window_steps for head, value in running.items()}
            validation = evaluate_losses(
                model, validation_parts, names, masks, device, cached_batches=validation_batches
            )
            record = {
                "step": step,
                "epoch": round(step / steps_per_epoch, 3),
                "train": train_losses,
                "validation": validation,
                "samples_per_second": window_steps * config.batch / max(seconds, 1e-9),
                "minutes": minutes(),
            }
            history.append(record)
            log(
                f"step {step}/{total_steps} epoch {record['epoch']}: validation "
                + ", ".join(f"{head} {value:.4f}" for head, value in validation.items())
                + f"; {record['samples_per_second']:.0f} samples/s"
            )
            if best is None or validation["total"] < best["validation"]["total"]:
                best = record
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
            if validation["what"] < best_what["loss"]:
                best_what = {
                    "loss": validation["what"],
                    "step": step,
                    "state": {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.state_dict().items()
                    },
                    "since": 0,
                }
            else:
                best_what["since"] += 1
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
                    "best_state": best_state,
                    "best_what": best_what,
                    "minutes": minutes(),
                },
                checkpoint.with_suffix(".tmp"),
            )
            checkpoint.with_suffix(".tmp").replace(checkpoint)
            running = {}
            window_steps = 0
            window_started = time.monotonic()

    kept_step = step
    if config.patience is not None and best_what["state"] is not None:
        model.load_state_dict(best_what["state"])
        kept_step = best_what["step"]
        log(
            f"{config.name}: keeping the weights of step {kept_step} "
            f"(answer {best_what['loss']:.4f})"
        )
    assert best is not None
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    code_version = _code_version()
    total_minutes = minutes()
    weight_count = network.weights(model)
    torch.save(
        {
            "format": "reason8.neural-policy/2",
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
                "lowest_validation_loss": best,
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
            "kind": "policy",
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
            "best_validation_what": best_what["loss"] if best_what["step"] is not None else None,
            "best_validation_step": best_what["step"],
        },
    )
    log(f"{path}: {step} steps, {total_minutes:.0f} min")
    return path


def load(path: Path, device: torch.device) -> tuple[network.Policy, dict[str, Any]]:
    document = torch.load(path, map_location="cpu", weights_only=False)
    model = network.Policy(network.Shape.from_json(document["shape"]))
    model.load_state_dict(document["state"])
    return model.to(device).eval(), document
