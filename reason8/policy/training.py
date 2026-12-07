"""Train the policy by imitation: the players' orders with their targets and places.

The samples (`reason8.policy.samples`) are read a few chunks of games at a time, shuffled
together and fed to the GPU from a thread, so that the network never waits on the disk.
Each head is trained only where it applies (`losses`): the answer and the stop answer for
every order of a batch, the target for jobs whose target is among the entities, the spot
for extractors, the anchor, cell and facing for other structures, and for a factory's order
how many units it queued and whether repeat was on, where the samples have them
(`reason8.policy.factory_queue`). The heads after the answer are given the player's answer,
and the cell the anchor the place is labelled with. Every head's loss is the mean over the
orders it applies to, and the losses are added with the same weight.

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
#: The heads and arrays of a factory's queue, of a network with `network.Shape.quantities`.
QUEUE_HEADS = ("quantity", "repeat")
QUEUE = ["orders_quantity", "orders_repeat"]
#: The heads, inputs and targets of the factory visits (`reason8.policy.factory_visits`), of
#: a network with `network.Shape.queue_slots`.
VISIT_HEADS = ("act", "adds", "remove", "visit_repeat")
VISITS = [
    "queue_what",
    "queue_units",
    "factory_repeat",
    "factory_since",
    "act",
    "act_weight",
    "adds",
    "remove",
    "visit_repeat",
]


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
    #: Whether the network learns the factory queue (`QUEUE_HEADS`) where the samples have
    #: its targets.
    factory_queue: bool = True
    #: Whether the network sees the factory's queue and learns when players come back to a
    #: busy factory and what they do there (`VISIT_HEADS`), where the samples have them.
    factory_visits: bool = True
    width: float = 1.0  # every hidden size of the network, times this
    training_games: int | None = None  # None: every training game
    parts_at_once: int = 4  # chunks of games shuffled together
    validation_parts: int = 4  # chunks of the validation split the loss is watched on
    evaluations_per_epoch: int = 2
    seed: int = 0

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def array_names(
    use_entities: bool,
    use_strategy: bool,
    factory_queue: bool = False,
    factory_visits: bool = False,
) -> list[str]:
    return [
        *VECTOR,
        *(STRATEGY if use_strategy else []),
        *(ENTITIES if use_entities else []),
        *ORDERS,
        *(QUEUE if factory_queue else []),
        *(VISITS if factory_visits else []),
    ]


def visit_settings(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of the samples' factory visits; none for samples without them."""
    return dict(manifest["settings"].get("factory_visits", {}))


def queue_units(manifest: Mapping[str, Any]) -> list[int]:
    """The units of each quantity bucket of the samples' factory queue; none for samples
    without it."""
    return list(manifest["settings"].get("factory_queue", {}).get("units", []))


def parts_of(directory: Path, split: str) -> list[Path]:
    return sorted(path for path in (directory / split).iterdir() if path.is_dir())


def load_parts(parts: Sequence[Path], names: Sequence[str]) -> dict[str, np.ndarray]:
    loaded = [{name: np.load(part / f"{name}.npy") for name in names} for part in parts]
    return {name: np.concatenate([part[name] for part in loaded]) for name in names}


def batches(
    parts: Sequence[Path],
    names: Sequence[str],
    size: int,
    generator: np.random.Generator,
    parts_at_once: int,
    shuffle: bool = True,
) -> Iterator[dict[str, torch.Tensor]]:
    """Batches of `size` samples of `parts`, read `parts_at_once` at a time and shuffled
    together (`shuffle`), as pinned CPU tensors; the last batch of a group may be smaller."""
    order = generator.permutation(len(parts)) if shuffle else np.arange(len(parts))
    for start in range(0, len(order), parts_at_once):
        group = load_parts([parts[k] for k in order[start : start + parts_at_once]], names)
        count = len(group[names[0]])
        rows = generator.permutation(count) if shuffle else np.arange(count)
        for first in range(0, count, size):
            chosen = rows[first : first + size]
            if shuffle:
                chosen = np.sort(chosen)  # faster gathers
            tensors = {
                name: torch.from_numpy(np.ascontiguousarray(array[chosen]))
                for name, array in group.items()
            }
            if torch.cuda.is_available():
                tensors = {name: tensor.pin_memory() for name, tensor in tensors.items()}
            yield tensors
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


def _cross_entropy(logits: torch.Tensor, labels: torch.Tensor, where: torch.Tensor):
    if not where.any():
        return logits.sum() * 0.0, 0
    return functional.cross_entropy(logits[where].float(), labels[where].long()), int(where.sum())


def losses(
    model: network.Policy, batch: Mapping[str, torch.Tensor], masks: torch.Tensor
) -> dict[str, tuple[torch.Tensor, int]]:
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
    found["stop"] = (
        functional.binary_cross_entropy_with_logits(out["stop"][valid].float(), stop[valid])
        if valid.any()  # a batch of polls only has no orders
        else out["stop"].sum() * 0.0,
        int(valid.sum()),
    )
    facing = batch["orders_facing"].long()
    found["facing"] = _cross_entropy(out["facing"], facing, valid & (facing >= 0))
    if model.shape.quantities > 0:
        quantity = batch["orders_quantity"].long()
        found["quantity"] = _cross_entropy(out["quantity"], quantity, valid & (quantity >= 0))
        repeat = batch["orders_repeat"]
        has_repeat = valid & (repeat >= 0)
        found["repeat"] = (
            functional.binary_cross_entropy_with_logits(
                out["repeat"][has_repeat].float(), repeat[has_repeat].float()
            )
            if has_repeat.any()
            else (out["repeat"].sum() * 0.0),
            int(has_repeat.sum()),
        )
    if model.shape.queue_slots > 0:
        found |= visit_losses(out, batch)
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
    if placed.any():
        cell = model.cell_logits(out["given"], out["anchor_entities"], anchor)
        found["cell"] = _cross_entropy(cell, batch["orders_cell"].long(), placed)
    else:
        found["cell"] = (out["anchor"].sum() * 0.0, 0)
    return found


def visit_losses(
    out: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor]
) -> dict[str, tuple[torch.Tensor, int]]:
    """The losses of the factory visits' heads: ``act`` weighted by each moment's weight
    (a kept poll stands for `factory_visits.KEEP_ONE_IN`), so that its mean is that over
    every poll; ``adds`` and ``remove`` over the visits that have them."""
    found = {}
    act = batch["act"].long()
    has_act = act >= 0
    if has_act.any():
        weight = batch["act_weight"][has_act].float()
        each = functional.binary_cross_entropy_with_logits(
            out["act"][has_act].float(), act[has_act].float(), reduction="none"
        )
        found["act"] = ((each * weight).sum() / weight.sum(), int(has_act.sum()))
    else:
        found["act"] = (out["act"].sum() * 0.0, 0)
    adds = batch["adds"].long()
    has_adds = adds >= 0
    found["adds"] = (
        functional.binary_cross_entropy_with_logits(
            out["adds"][has_adds].float(), adds[has_adds].float()
        )
        if has_adds.any()
        else out["adds"].sum() * 0.0,
        int(has_adds.sum()),
    )
    remove = batch["remove"].long()
    found["remove"] = _cross_entropy(out["remove"], remove, remove >= 0)
    repeat = batch["visit_repeat"].long()
    has_repeat = repeat >= 0
    found["visit_repeat"] = (
        functional.binary_cross_entropy_with_logits(
            out["visit_repeat"][has_repeat].float(), repeat[has_repeat].float()
        )
        if has_repeat.any()
        else out["visit_repeat"].sum() * 0.0,
        int(has_repeat.sum()),
    )
    return found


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
        quantities=len(queue_units(manifest)) if config.factory_queue else 0,
        **(
            {
                "queue_slots": visits["queue_slots"],
                "remove_classes": visits["remove_classes"],
            }
            if config.factory_visits and (visits := visit_settings(manifest))
            else {}
        ),
    )
    return network.Policy(shape.widened(config.width))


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
) -> dict[str, float]:
    """The mean loss of each head on `parts`, with the whole strategy shown."""
    model.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    generator = np.random.default_rng(0)
    with torch.no_grad(), autocast(device):
        for cpu in batches(parts, names, batch, generator, len(parts), shuffle=False):
            found = losses(model, with_strategy_kept(to_device(cpu, device), 1.0, 1.0), masks)
            for head, (value, count) in found.items():
                sums[head] = sums.get(head, 0.0) + float(value) * count
                counts[head] = counts.get(head, 0) + count
    model.train()
    per_head = {head: sums[head] / max(counts[head], 1) for head in sums}
    per_head["total"] = sum(per_head.values())
    return per_head


def train(
    directory: Path,
    out: Path,
    config: Config,
    log=lambda message: print(message, file=sys.stderr, flush=True),
) -> Path:
    """Train a policy on the samples in `directory`; write it to ``out/<name>.pt``."""
    started = time.monotonic()
    torch.manual_seed(config.seed)
    generator = np.random.default_rng(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((directory / "manifest.json").read_text())
    train_parts = parts_of(directory, "train")
    if config.training_games is not None:
        chosen = generator.permutation(len(train_parts))
        wanted = math.ceil(config.training_games / samples.GAMES_PER_CHUNK)
        train_parts = [train_parts[k] for k in sorted(chosen[:wanted])]
    validation_parts = parts_of(directory, "validation")[:: max(1, 12 // config.validation_parts)]
    validation_parts = validation_parts[: config.validation_parts]
    names = array_names(
        config.use_entities,
        config.use_strategy,
        config.factory_queue and bool(queue_units(manifest)),
        config.factory_visits and bool(visit_settings(manifest)),
    )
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
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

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
    step = 0
    earlier_minutes = 0.0
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / f"{config.name}.checkpoint.pt"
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
        earlier_minutes = saved["minutes"]
        # the batches after a resumption are drawn anew
        generator = np.random.default_rng([config.seed, step])
        log(f"{config.name}: resumed from {checkpoint} at step {step}")
    running: dict[str, float] = {}
    window_started = time.monotonic()

    def minutes() -> float:
        return earlier_minutes + (time.monotonic() - started) / 60

    def stream() -> Iterator[dict[str, torch.Tensor]]:
        while True:
            yield from batches(train_parts, names, config.batch, generator, config.parts_at_once)

    model.train()
    for cpu in prefetched(stream()):
        if step >= total_steps:
            break
        batch = with_strategy_kept(to_device(cpu, device), config.keep_opening, config.keep_counts)
        with autocast(device):
            found = losses(model, batch, masks)
        loss = sum(value for value, _ in found.values())
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        scheduler.step()
        step += 1
        for head, (value, _) in found.items():
            running[head] = running.get(head, 0.0) + float(value.detach())
        if step % evaluate_every == 0 or step == total_steps:
            seconds = time.monotonic() - window_started
            train_losses = {head: value / evaluate_every for head, value in running.items()}
            validation = evaluate_losses(model, validation_parts, names, masks, device)
            record = {
                "step": step,
                "epoch": round(step / steps_per_epoch, 3),
                "train": train_losses,
                "validation": validation,
                "samples_per_second": evaluate_every * config.batch / max(seconds, 1e-9),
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
            torch.save(
                {
                    "config": config.to_json(),
                    "model": model.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": step,
                    "history": history,
                    "best": best,
                    "best_state": best_state,
                    "minutes": minutes(),
                },
                checkpoint.with_suffix(".tmp"),
            )
            checkpoint.with_suffix(".tmp").replace(checkpoint)
            running = {}
            window_started = time.monotonic()

    assert best is not None
    path = out / f"{config.name}.pt"
    torch.save(
        {
            "format": "reason8.neural-policy/1",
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
                "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "code": _code_version(),
                "torch": torch.__version__,
                "minutes": minutes(),
                "steps": step,
                "lowest_validation_loss": best,
                "history": history,
                "weights": network.weights(model),
                "multiply_adds": network.multiply_adds(model.shape),
            },
        },
        path,
    )
    checkpoint.unlink()
    log(f"{path}: {step} steps, {minutes():.0f} min")
    return path


def load(path: Path, device: torch.device) -> tuple[network.Policy, dict[str, Any]]:
    document = torch.load(path, map_location="cpu", weights_only=False)
    model = network.Policy(network.Shape.from_json(document["shape"]))
    model.load_state_dict(document["state"])
    return model.to(device).eval(), document
