"""Train the policy by imitation: the players' orders with their targets and places.

The samples (`reason8.policy.samples`) are read a few chunks of games at a time, shuffled
together and fed to the GPU from a thread, so that the network never waits on the disk.
Each head is trained only where it applies (`losses`): the answer and the stop answer for
every order of a batch, the target for jobs whose target is among the entities, the spot
for extractors, the anchor, cell and facing for other structures. The heads after the
answer are given the player's answer, and the cell the anchor the place is labelled with.

The strategy is dropped at random, as in AlphaStar's training: the opening and factories
are kept with probability `Config.keep_opening`, the roles at minutes 10 and 20 with
`Config.keep_counts`, so that the policy also plays without one.

By default training keeps the final weights. With early stopping it keeps the weights
with the lowest answer loss on a fixed part of the validation split. Choosing the
weights by the lowest sum of the losses picked early ones: the facing's validation
loss swings by half a nat between evaluations while the answer's still falls.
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
from typing import Any, NamedTuple

import numpy as np
import torch
from torch.nn import functional

from reason8.openings.dataset import _code_version
from reason8.policy import network, outcomes, samples
from reason8.policy.sample_set import check_model_numbering, numbering_hash, open_set, rows_of

VECTOR = [*samples.VECTOR_ARRAYS, "mask"]
STRATEGY = ["strategy_opening", "strategy_factories", "strategy_roles", "strategy_known"]
ENTITIES = list(samples.ENTITY_ARRAYS)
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
MEMORIES = [name for name in samples.MEMORY_ARRAYS if name != "spots_level"]
AREAS = ["orders_area", "orders_radius"]
#: What the samples of `samples.NAME` add to those the shipped policy learned from
#: (`policy_samples_v4`), by group, each of which a training can leave out (`Config`).
SHIPPED = "shipped"
ANSWERS = "answers"
NEW = "new"
#: `ANSWERS` with "leave it" decided apart from the order (`network.Shape.leave_answer`).
LEAVE_APART = "leave-apart"
ARMS = (SHIPPED, ANSWERS, NEW, LEAVE_APART)
#: The numbers `ANSWERS` keeps of the new inputs: how long the asked builder has stood
#: idle, which "leave it" needs and the live library knows of every builder it looks at.
ASKED_IDLE = ("builder_idle", "builder_idle_seconds")
#: The kinds of orders whose target is a unit or a feature.
UNIT_TARGETS = (samples.ASSIST_BUILD, samples.GUARD, samples.REPAIR, samples.RECLAIM_UNIT)
FEATURE_TARGETS = (samples.RESURRECT, samples.RECLAIM_FEATURE)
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
    init_from: str | None = None
    kl_weight: float = 0.0
    outcome_weights: bool = False
    action_weights: bool = False
    objectives_dir: str | None = None
    #: The inputs and answers of the samples it learns from (see `arm_settings`):
    #: `SHIPPED` those the shipped policy had, `NEW` those and what `samples.NAME` adds;
    #: by default `default_arm` of the samples.
    arm: str | None = None
    #: What training hides at random (`network.Regularisation`).
    dropout: float = 0.0
    attention_dropout: float = 0.0
    entity_dropout: float = 0.0
    group_dropout: float = 0.0
    #: How much the facing of buildings counts in the loss, against 1 for each other
    #: answer: at 1 the shared layers learn the training games' facings by heart.
    facing_weight: float = 1.0

    def regularisation(self) -> network.Regularisation:
        return network.Regularisation(
            dropout=self.dropout,
            attention_dropout=self.attention_dropout,
            entity_dropout=self.entity_dropout,
            group_dropout=self.group_dropout,
        )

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
        if self.init_from is None:
            del document["init_from"]
        if self.kl_weight == 0.0:
            del document["kl_weight"]
        if not self.outcome_weights:
            del document["outcome_weights"]
        if not self.action_weights:
            del document["action_weights"]
        if self.objectives_dir is None:
            del document["objectives_dir"]
        if self.arm is None:
            del document["arm"]
        for name in ("dropout", "attention_dropout", "entity_dropout", "group_dropout"):
            if document[name] == 0.0:
                del document[name]
        if self.facing_weight == 1.0:
            del document["facing_weight"]
        return document


@dataclass(frozen=True, kw_only=True)
class ArmSettings:
    """What a training takes of the samples: the vector's numbers it drops, whether it
    keeps the ``stay_idle`` checkpoints and the ``reclaim_unit`` answer, and the groups
    the network reads and answers."""

    numeric_dropped: tuple[str, ...] = ()
    stay: bool = True
    reclaim_unit: bool = True
    memories: bool = False
    spot_levels: bool = False
    area_heads: bool = False
    leave_apart: bool = False


def default_arm(manifest: Mapping[str, Any]) -> str | None:
    """The arm a training of the samples of `manifest` takes when given none:
    `LEAVE_APART`, the arm of the full training, for samples of `samples.FORMAT`; for
    older samples none, which learns from everything in them."""
    return LEAVE_APART if manifest.get("format") == samples.FORMAT else None


def checkpoint_arm(document: Mapping[str, Any], manifest: Mapping[str, Any]) -> ArmSettings:
    """`ArmSettings` of the training that wrote the checkpoint `document`: the arm of its
    config or, without one, everything of the samples, as trainings without an arm read
    them."""
    arm = document.get("config", {}).get("arm")
    return arm_settings(arm, manifest) if arm else ArmSettings()


def arm_settings(arm: str | None, manifest: Mapping[str, Any]) -> ArmSettings:
    """`ArmSettings` of an `arm`. `SHIPPED` drops every number, answer and group the
    samples added after ``policy_samples_v4``. `ANSWERS` keeps the inputs of `SHIPPED`,
    with `ASKED_IDLE`, and learns every new answer: "leave it", reclaiming an own
    building and jobs on an area with their radius. `NEW` keeps them all, except the
    numbers of unfinished work and of the map the v5 samples added, which did not ship
    (they drifted from the live game's), and keeps the factories' busy and idle counts
    as idle builders. Without an arm, `default_arm`."""
    arm = arm or default_arm(manifest)
    if arm is None:
        return ArmSettings()
    settings = manifest["settings"]
    unfinished = [name for name in settings.get("v5_numeric", []) if "factories" not in name]
    added = [
        *settings.get("v5_numeric", []),
        *settings.get("global_awareness_numeric", []),
        *settings.get("idle_numeric", []),
        *settings.get("wreck_numeric", []),
        *settings.get("loss_numeric", []),
    ]
    if arm == SHIPPED:
        return ArmSettings(numeric_dropped=tuple(added), stay=False, reclaim_unit=False)
    if arm in (ANSWERS, LEAVE_APART):
        return ArmSettings(
            numeric_dropped=tuple(name for name in added if name not in ASKED_IDLE),
            area_heads=True,
            leave_apart=arm == LEAVE_APART,
        )
    if arm == NEW:
        return ArmSettings(
            numeric_dropped=(*unfinished, *settings.get("global_awareness_numeric", [])),
            memories=True,
            spot_levels=True,
            area_heads=True,
        )
    raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")


def array_names(
    use_entities: bool, use_strategy: bool, arm: ArmSettings | None = None
) -> list[str]:
    arm = arm or ArmSettings()
    return [
        *VECTOR,
        *(STRATEGY if use_strategy else []),
        *(ENTITIES if use_entities else []),
        *(MEMORIES if use_entities and arm.memories else []),
        *(["spots_level"] if use_entities and arm.spot_levels else []),
        *ORDERS,
        *(AREAS if arm.area_heads else []),
    ]


class ArmRows:
    """What an arm changes in the samples it reads (`ArmSettings`): without ``stay_idle``
    the checkpoints are left out, without ``reclaim_unit`` it is answered as ``reclaim``.
    Beside looks at idle units (`looks`) the checkpoints are left out too: the looks teach
    "leave it" in their place."""

    def __init__(
        self, arm: ArmSettings, manifest: Mapping[str, Any], *, looks: bool = False
    ) -> None:
        answers = manifest["inputs"]["answers"]
        if looks and not arm.leave_apart:
            raise ValueError("looks at idle units teach a policy that leaves units apart only")
        self.arm = arm
        self.looks = looks
        self.stay = answers.index("stay_idle") if "stay_idle" in answers else None
        self.reclaim_unit = (
            answers.index(samples.RECLAIM_UNIT_ANSWER)
            if samples.RECLAIM_UNIT_ANSWER in answers
            else None
        )
        self.reclaim = answers.index("reclaim") if "reclaim" in answers else None

    def kept(self, orders_what: np.ndarray) -> np.ndarray:
        """Which samples, by their orders' answers, the arm learns from."""
        if (self.arm.stay and not self.looks) or self.stay is None:
            return np.ones(orders_what.shape[0], bool)
        return np.asarray(orders_what[:, 0]) != self.stay

    def __call__(self, group: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if not self.arm.reclaim_unit and self.reclaim_unit is not None:
            # "what" is the first order's answer, which scoring reads
            for name in ("orders_what", "what"):
                if name in group:
                    group[name][group[name] == self.reclaim_unit] = self.reclaim
        kept = self.kept(group["orders_what"])
        if kept.all():
            return group
        return {name: array[kept] for name, array in group.items()}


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


#: Arrays a part may lack, and what fills them then: a sample weighs one, and a part of
#: every step holds no look at an idle unit.
FILLED = {
    "sample_weight": (1.0, np.float32),
    samples.LOOK_LEFT: (samples.NOT_A_LOOK, np.int8),
}


def load_parts(
    parts: Sequence[Path],
    names: Sequence[str],
    *,
    selected_rows: Mapping[Path, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    def load_one(part: Path) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        for name in names:
            path = part / f"{name}.npy"
            if name in FILLED and not path.is_file():
                continue
            array = np.load(path)
            if selected_rows and part in selected_rows:
                array = array[selected_rows[part]]
            arrays[name] = array.astype(np.int32) if array.dtype == np.uint16 else array
        count = len(next(iter(arrays.values())))
        for name, (value, dtype) in FILLED.items():
            if name in names and name not in arrays:
                arrays[name] = np.full(count, value, dtype=dtype)
        return arrays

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
    weighter: outcomes.SampleWeighter | None = None,
    arm_rows: ArmRows | None = None,
    *,
    selected_rows: Mapping[Path, np.ndarray] | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Batches of `size` samples of `parts`, read `parts_at_once` at a time and shuffled
    together (`shuffle`), as CPU tensors (or pre-allocated pinned buffers when `pool` is
    given); the last batch of a group may be smaller."""
    use_weights = weighter is not None and weighter.enabled
    extra_names = (
        [name for name in weighter.required_arrays() if name not in names] if use_weights else []
    )
    has_sample_weight = any((part / "sample_weight.npy").is_file() for part in parts)
    sample_weight_names = (
        ["sample_weight"]
        if has_sample_weight and "sample_weight" not in names and "sample_weight" not in extra_names
        else []
    )
    load_names = [*names, *extra_names, *sample_weight_names]
    order = generator.permutation(len(parts)) if shuffle else np.arange(len(parts))
    for start in range(0, len(order), parts_at_once):
        group = load_parts(
            [parts[k] for k in order[start : start + parts_at_once]],
            load_names,
            selected_rows=selected_rows,
        )
        if arm_rows is not None:
            group = arm_rows(group)
        if use_weights and weighter is not None:
            order_weights = weighter(group)
            leave_weights = weighter.leave_weights(group)
            for extra in extra_names:
                del group[extra]
            group["order_weights"] = order_weights
            group["leave_weights"] = leave_weights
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


class HeadLoss(NamedTuple):
    """A head's loss on a batch: its `mean` over the orders it applies to, weighted, their
    `count`, and the `weight` the mean is taken over (the count when unweighted), by which
    the means of several batches are averaged."""

    mean: torch.Tensor
    count: torch.Tensor
    weight: torch.Tensor


def _cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    where: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> HeadLoss:
    count = where.sum()
    masked_labels = torch.where(where, labels.long(), -100)
    if weights is None:
        total = functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            masked_labels.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        return HeadLoss(total / count.clamp(min=1), count, count.float())
    per_item = functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        masked_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(where.shape)
    return _weighted(per_item, where, weights, count)


def _weighted(
    per_item: torch.Tensor, where: torch.Tensor, weights: torch.Tensor, count: torch.Tensor
) -> HeadLoss:
    effective = torch.where(where, weights.float(), torch.zeros_like(weights, dtype=torch.float32))
    total = effective.sum()
    return HeadLoss((per_item * effective).sum() / total.clamp(min=1e-8), count, total)


def _binary_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    where: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> HeadLoss:
    count = where.sum()
    safe_logits = torch.where(where, logits.float(), torch.zeros_like(logits, dtype=torch.float32))
    safe_labels = torch.where(where, labels.float(), torch.zeros_like(labels, dtype=torch.float32))
    per_item = functional.binary_cross_entropy_with_logits(
        safe_logits, safe_labels, reduction="none"
    )
    if weights is None:
        return HeadLoss((per_item * where.float()).sum() / count.clamp(min=1), count, count.float())
    return _weighted(per_item, where, weights, count)


def _kl_divergence(
    current_logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    allowed: torch.Tensor,
    where: torch.Tensor,
) -> HeadLoss:
    """Forward KL(p_anchor || p_current) on masked ``what`` logits, uniformly over valid orders."""
    count = where.sum()
    masked_current = current_logits.float().masked_fill(~allowed, network.NEGATIVE)
    masked_anchor = anchor_logits.float().masked_fill(~allowed, network.NEGATIVE)
    log_p_current = functional.log_softmax(masked_current, dim=-1)
    log_p_anchor = functional.log_softmax(masked_anchor, dim=-1)
    p_anchor = torch.where(allowed, log_p_anchor.exp(), torch.zeros_like(log_p_anchor))
    diff = torch.where(allowed, log_p_anchor - log_p_current, torch.zeros_like(log_p_anchor))
    per_order = (p_anchor * diff).sum(dim=-1)
    return HeadLoss((per_order * where.float()).sum() / count.clamp(min=1), count, count.float())


def losses(
    model: network.Policy,
    batch: Mapping[str, torch.Tensor],
    masks: torch.Tensor,
    anchor_model: network.Policy | None = None,
) -> dict[str, HeadLoss]:
    """The mean loss of each head over the orders it applies to, and their number."""
    out = model(batch)
    order_weights = batch.get("order_weights")
    sample_weight = batch.get("sample_weight")
    if sample_weight is not None:
        expanded = sample_weight.float().unsqueeze(1).expand_as(batch["orders_what"])
        order_weights = expanded if order_weights is None else order_weights * expanded
    what = batch["orders_what"].long()
    valid = what >= 0
    found = {}
    leave_answer = model.shape.leave_answer
    if leave_answer is not None:
        # The player leaving the builder teaches only the yes or no; every other head
        # learns from the orders players gave, as if the builder was not left at all.
        # The yes or no takes the sample's and the outcome's weight but not the action
        # weights: those rank what is ordered, and would move when a builder is left.
        left = what[:, 0] == leave_answer
        leave_weights = batch.get("leave_weights")
        if sample_weight is not None:
            leave_weights = (
                sample_weight.float() if leave_weights is None else leave_weights * sample_weight
            )
        look_left = batch.get(samples.LOOK_LEFT)
        if look_left is None:
            found["leave"] = _binary_cross_entropy(
                out["leave"], left.float(), valid[:, 0], leave_weights
            )
        else:
            # beside looks at idle units only they teach it: a look asks whether the
            # player leaves the unit until the next look (reason8.policy.looks)
            found["leave"] = _binary_cross_entropy(
                out["leave"], (look_left == 1).float(), look_left >= 0, leave_weights
            )
        valid = valid & ~left.unsqueeze(1)
    kind = batch["orders_kind"].long()
    allowed = masks[batch["mask"].long()].unsqueeze(1).expand(-1, what.shape[1], -1).clone()
    allowed.scatter_(2, what.clamp(min=0).unsqueeze(-1), True)  # the player's answer counts
    found |= {
        "what": _cross_entropy(
            out["what"].masked_fill(~allowed, network.NEGATIVE), what, valid, order_weights
        )
    }
    stop = batch["orders_stop"].float()
    found["stop"] = _binary_cross_entropy(out["stop"], stop, valid, order_weights)
    facing = batch["orders_facing"].long()
    found["facing"] = _cross_entropy(out["facing"], facing, valid & (facing >= 0), order_weights)
    if model.shape.area_heads:
        area = batch["orders_area"].long()
        found["area"] = _binary_cross_entropy(
            out["area"], area.float(), valid & (area >= 0), order_weights
        )
        radius = batch["orders_radius"].long()
        found["radius"] = _cross_entropy(
            out["radius"], radius, valid & (radius >= 0), order_weights
        )
    if anchor_model is not None:
        with torch.no_grad():
            anchor_out = anchor_model(batch)
        found["kl"] = _kl_divergence(out["what"], anchor_out["what"], allowed, valid)
    if not model.shape.use_entities:
        return found
    target = batch["orders_target"].long()
    groups = target_groups(kind, samples.MAX_UNITS, out["target"].shape[-1])
    target_logits = out["target"].masked_fill(~groups, network.NEGATIVE)
    found["target"] = _cross_entropy(target_logits, target, valid & (target >= 0), order_weights)
    spot = batch["orders_spot"].long()
    found["spot"] = _cross_entropy(out["spot"], spot, valid & (spot >= 0), order_weights)
    anchor = batch["orders_anchor"].long()
    placed = valid & (anchor >= 0) & (batch["orders_cell"] >= 0)
    if not model.shape.area_heads:
        placed = placed & (kind != samples.AREA_JOB)
    found["anchor"] = _cross_entropy(out["anchor"], anchor, placed, order_weights)
    cell = model.cell_logits(out["given"], out["anchor_entities"], anchor)
    found["cell"] = _cross_entropy(cell, batch["orders_cell"].long(), placed, order_weights)
    return found


def combine_losses(
    found: Mapping[str, HeadLoss],
    weighting: str = "uniform",
    kl_weight: float = 0.0,
    facing_weight: float = 1.0,
) -> torch.Tensor:
    """Combine per-head mean losses into one scalar training loss.

    ``"uniform"`` sums every head with weight 1 (the historical default).
    ``"frequency"`` weights each head by ``count / what_count`` so sparse heads
    with only a few examples in a batch do not inject gradient spikes equal to
    a full batch of ``what`` orders. ``"sqrt"`` weights by ``sqrt(count / what_count)``
    as an intermediate compromise. If ``"kl"`` is present and ``kl_weight > 0``,
    adds ``kl_weight * kl`` on top of the combined prediction loss. The facing's loss
    counts `facing_weight` times on top of the weighting.
    """
    head_items = [
        (head, (loss.mean * facing_weight if head == "facing" else loss.mean, loss.count))
        for head, loss in found.items()
        if head != "kl"
    ]
    if weighting == "uniform":
        total = sum(value for _, (value, _) in head_items)
    elif weighting in ("frequency", "sqrt"):
        base = found["what"].count
        if "leave" in found:
            # A batch of looks alone has no orders to take the frequency over.
            base = torch.where(base > 0, base, found["leave"].count)
        base = base.clamp(min=1).float()
        if weighting == "frequency":
            total = sum(value * (count.float() / base) for _, (value, count) in head_items)
        else:
            total = sum(
                value * torch.sqrt(count.float() / base) for _, (value, count) in head_items
            )
    else:
        raise ValueError(f"unknown loss_weighting {weighting!r}; expected one of {LOSS_WEIGHTINGS}")
    if "kl" in found and kl_weight > 0.0:
        total = total + kl_weight * found["kl"].mean
    return total


def numeric_normalisation(
    parts: Sequence[Path], count: int = 4, *, selected_rows: Mapping[Path, np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The mean and spread of the vector's numbers over the first `count` training parts."""
    numeric = load_parts(parts[:count], ["numeric"], selected_rows=selected_rows)["numeric"]
    numeric = numeric.astype(np.float32)
    mean = numeric.mean(axis=0)
    scale = numeric.std(axis=0)
    return mean, np.where(scale > 1e-3, scale, 1.0)


def make_model(manifest: Mapping[str, Any], config: Config) -> network.Policy:
    inputs = manifest["inputs"]
    arm = arm_settings(config.arm, manifest)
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
        memories=arm.memories,
        spot_levels=arm.spot_levels,
        area_heads=arm.area_heads,
        leave_answer=inputs["answers"].index(samples.STAY_IDLE) if arm.leave_apart else None,
        numeric_dropped=tuple(inputs["numeric"].index(name) for name in arm.numeric_dropped),
    )
    shape = shape.widened(config.width)
    if config.entity is not None:
        shape = dataclasses.replace(shape, entity=config.entity)
    return network.Policy(shape, config.regularisation())


def mask_table(
    manifest: Mapping[str, Any], device: torch.device, arm: ArmSettings | None = None
) -> torch.Tensor:
    """Which answers each builder can give; an arm without ``stay_idle`` or
    ``reclaim_unit`` cannot give them."""
    inputs = manifest["inputs"]
    table = torch.zeros(len(inputs["masks"]), len(inputs["answers"]), dtype=torch.bool)
    for row, allowed in enumerate(inputs["masks"]):
        table[row, allowed] = True
    arm = arm or ArmSettings()
    answers = inputs["answers"]
    if (not arm.stay or arm.leave_apart) and "stay_idle" in answers:
        table[:, answers.index("stay_idle")] = False
    if not arm.reclaim_unit and samples.RECLAIM_UNIT_ANSWER in answers:
        table[:, answers.index(samples.RECLAIM_UNIT_ANSWER)] = False
    return table.to(device)


def evaluate_losses(
    model: network.Policy,
    parts: Sequence[Path],
    names: Sequence[str],
    masks: torch.Tensor,
    device: torch.device,
    batch: int = 4096,
    cached_batches: Sequence[Mapping[str, torch.Tensor]] | None = None,
    anchor_model: network.Policy | None = None,
    arm_rows: ArmRows | None = None,
) -> dict[str, float]:
    """The mean loss of each head on `parts` as the arm reads them (`arm_rows`, which
    `cached_batches` must have been read with), with the whole strategy shown: each
    batch's mean counts by the weight it is taken over (`HeadLoss`), so that the result
    does not depend on how the samples are split into batches."""
    model.eval()
    totals = _LossTotals()
    generator = np.random.default_rng(0)
    source = (
        cached_batches
        if cached_batches is not None
        else batches(parts, names, batch, generator, len(parts), shuffle=False, arm_rows=arm_rows)
    )
    with torch.no_grad(), autocast(device):
        for cpu in source:
            found = losses(
                model,
                with_strategy_kept(to_device(cpu, device), 1.0, 1.0),
                masks,
                anchor_model=anchor_model,
            )
            totals.add(found)
    model.train()
    per_head = totals.means()
    per_head["total"] = sum(value for head, value in per_head.items() if head != "kl")
    return per_head


class _LossTotals:
    def __init__(self) -> None:
        self.sums: dict[str, torch.Tensor] = {}
        self.weights: dict[str, torch.Tensor] = {}

    def add(self, found: Mapping[str, HeadLoss]) -> None:
        for head, loss in found.items():
            weighted = loss.mean.detach().float() * loss.weight
            if head in self.sums:
                self.sums[head].add_(weighted)
                self.weights[head].add_(loss.weight)
                continue
            self.sums[head] = weighted
            self.weights[head] = loss.weight.clone()

    def means(self) -> dict[str, float]:
        return {
            head: total.item() / max(self.weights[head].item(), 1e-8)
            for head, total in self.sums.items()
        }


def load_initial_weights(
    path: Path, model: network.Policy, inputs: Mapping[str, Any]
) -> dict[str, torch.Tensor]:
    """Load and validate weights from an existing policy checkpoint into ``model``, which
    reads samples with `inputs`."""
    document = torch.load(path, map_location="cpu", weights_only=False)
    if "shape" not in document or "state" not in document:
        raise ValueError(f"{path} is not a policy checkpoint (missing 'shape' or 'state')")
    check_model_numbering(path, document, inputs)
    init_shape = network.Shape.from_json(document["shape"])
    if init_shape != model.shape:
        diffs = [
            f"{field.name}: checkpoint={getattr(init_shape, field.name)!r} "
            f"!= target={getattr(model.shape, field.name)!r}"
            for field in dataclasses.fields(network.Shape)
            if getattr(init_shape, field.name) != getattr(model.shape, field.name)
        ]
        raise ValueError(f"{path} shape does not match target model ({'; '.join(diffs)})")
    model.load_state_dict(document["state"])
    return document["state"]


def append_run_ledger(out: Path, entry: Mapping[str, Any]) -> Path:
    """Append one JSON record of a finished training run to ``out/runs.jsonl``."""
    ledger = out / "runs.jsonl"
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(entry)) + "\n")
    return ledger


def train(
    folders: Path | Sequence[Path],
    out: Path,
    config: Config,
    log=lambda message: print(message, file=sys.stderr, flush=True),
    overwrite: bool = False,
) -> Path:
    """Train a policy on the samples in `folders`; write it to ``out/<name>.pt``."""
    if config.loss_weighting not in LOSS_WEIGHTINGS:
        raise ValueError(
            f"unknown loss_weighting {config.loss_weighting!r}; expected one of {LOSS_WEIGHTINGS}"
        )
    if config.kl_weight < 0.0:
        raise ValueError(f"kl_weight must be non-negative, got {config.kl_weight}")
    if config.kl_weight > 0.0 and config.init_from is None:
        raise ValueError("kl_weight > 0 requires init_from")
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
    sample_set = open_set(folders)
    # what the training opened: a manifest rewritten while it runs changes neither
    samples_read = sample_set.identity()
    manifest = sample_set.manifest
    config = dataclasses.replace(config, arm=config.arm or default_arm(manifest))
    train_parts = sample_set.parts("train")
    selected_rows = {}
    if config.training_games is not None:
        train_parts, selected_rows = _limit_games(
            train_parts, config.training_games, generator, looks=sample_set.has_looks
        )
    all_validation_parts = sample_set.parts("validation")
    # as many parts of each kind of rows, so that the looks' leave is validated too
    validation_parts = [
        part
        for parts in _by_rows(all_validation_parts)
        for part in parts[:: max(1, len(parts) // config.validation_parts)][
            : config.validation_parts
        ]
    ]
    arm = arm_settings(config.arm, manifest)
    arm_rows = ArmRows(arm, manifest, looks=sample_set.has_looks)
    names = array_names(config.use_entities, config.use_strategy, arm)
    if sample_set.has_looks:
        names = [*names, samples.LOOK_LEFT]
    train_samples = sum(
        int(selected_rows[part].sum())
        if part in selected_rows
        else int(arm_rows.kept(np.load(part / "orders_what.npy", mmap_mode="r")).sum())
        for part in train_parts
    )
    steps_per_epoch = math.ceil(train_samples / config.batch)
    total_steps = int(steps_per_epoch * config.epochs)
    log(
        f"{config.name}: {len(train_parts)} training parts, {train_samples} samples, "
        f"{total_steps} steps of {config.batch}"
    )

    model = make_model(manifest, config)
    anchor_model: network.Policy | None = None
    if config.init_from is not None:
        init_path = Path(config.init_from)
        init_state = load_initial_weights(init_path, model, manifest["inputs"])
        log(f"{config.name}: initialised weights from {init_path}")
        if config.kl_weight > 0.0:
            anchor_model = make_model(manifest, config)
            anchor_model.load_state_dict(init_state)
            anchor_model.to(device).eval()
            for parameter in anchor_model.parameters():
                parameter.requires_grad_(False)
            log(f"{config.name}: KL anchor enabled (weight {config.kl_weight})")
    else:
        mean, scale = numeric_normalisation(train_parts, selected_rows=selected_rows)
        model.set_normalisation(torch.from_numpy(mean), torch.from_numpy(scale))
    model.to(device)
    weighter: outcomes.SampleWeighter | None = None
    if config.outcome_weights or config.action_weights:
        objectives_path = Path(config.objectives_dir) if config.objectives_dir else None
        weighter = outcomes.SampleWeighter(
            manifest,
            use_outcome_weights=config.outcome_weights,
            use_action_weights=config.action_weights,
            objectives_path=objectives_path,
            train_parts=train_parts,
            leave_from_looks=sample_set.has_looks,
        )
        log(
            f"{config.name}: sample weighting enabled "
            f"(outcome={config.outcome_weights}, action={config.action_weights}, "
            f"scale={weighter.combined_scale:.4f})"
        )
    masks = mask_table(manifest, device, arm)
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
    best_total_validation: dict[str, Any] | None = None
    best_total_validation_state: dict[str, torch.Tensor] | None = None
    best_answer_validation: dict[str, Any] = {
        "loss": math.inf,
        "step": None,
        "state": None,
        "since": 0,
    }
    step = 0
    earlier_minutes = 0.0
    out.mkdir(parents=True, exist_ok=True)
    if checkpoint.is_file():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["config"] != config.to_json():
            raise RuntimeError(f"{checkpoint} was trained with another config: remove it first")
        # Checkpoints written before trainings read several folders do not say; they read
        # one folder.
        stopped_on = saved.get("samples", samples_read if len(sample_set.folders) == 1 else None)
        if stopped_on != samples_read:
            raise RuntimeError(
                f"{checkpoint} was trained on other samples ({stopped_on}): remove it first"
            )
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        scheduler.load_state_dict(saved["scheduler"])
        step = saved["step"]
        history = saved["history"]
        best_total_validation = saved["best"]
        best_total_validation_state = saved["best_state"]
        best_answer_validation = saved.get("best_what", best_answer_validation)
        earlier_minutes = saved["minutes"]
        # the batches after a resumption are drawn anew
        generator = np.random.default_rng([config.seed, step])
        log(f"{config.name}: resumed from {checkpoint} at step {step}")
    active_model: Any = torch.compile(model) if config.compile else model
    active_anchor: Any = (
        torch.compile(anchor_model)
        if (config.compile and anchor_model is not None)
        else anchor_model
    )
    validation_batches = (
        list(
            batches(
                validation_parts,
                names,
                4096,
                np.random.default_rng(0),
                len(validation_parts),
                shuffle=False,
                arm_rows=arm_rows,
            )
        )
        if config.cache_validation and validation_parts
        else None
    )
    pool = PinnedBatchPool(slots=PREFETCH_DEPTH + 4, pin=device.type == "cuda")
    running = _LossTotals()
    window_steps = 0
    window_started = time.monotonic()

    def minutes() -> float:
        return earlier_minutes + (time.monotonic() - started) / 60

    def stream() -> Iterator[dict[str, torch.Tensor]]:
        while True:
            yield from batches(
                train_parts,
                names,
                config.batch,
                generator,
                config.parts_at_once,
                pool=pool,
                weighter=weighter,
                arm_rows=arm_rows,
                selected_rows=selected_rows,
            )

    model.train()
    for cpu in prefetched(stream(), depth=PREFETCH_DEPTH):
        if step >= total_steps or (
            config.patience is not None and best_answer_validation["since"] >= config.patience
        ):
            break
        batch = with_strategy_kept(to_device(cpu, device), config.keep_opening, config.keep_counts)
        with autocast(device):
            found = losses(active_model, batch, masks, anchor_model=active_anchor)
        loss = combine_losses(
            found,
            config.loss_weighting,
            kl_weight=config.kl_weight,
            facing_weight=config.facing_weight,
        )
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        scheduler.step()
        step += 1
        window_steps += 1
        running.add(found)
        if step % evaluate_every == 0 or step == total_steps:
            seconds = time.monotonic() - window_started
            train_losses = running.means()
            validation = evaluate_losses(
                model,
                validation_parts,
                names,
                masks,
                device,
                cached_batches=validation_batches,
                anchor_model=anchor_model,
                arm_rows=arm_rows,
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
                + "; training "
                + ", ".join(f"{head} {value:.4f}" for head, value in train_losses.items())
                + f"; {record['samples_per_second']:.0f} samples/s"
            )
            if (
                best_total_validation is None
                or validation["total"] < best_total_validation["validation"]["total"]
            ):
                best_total_validation = record
                best_total_validation_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
            if validation["what"] < best_answer_validation["loss"]:
                best_answer_validation = {
                    "loss": validation["what"],
                    "step": step,
                    "state": {
                        name: tensor.detach().cpu().clone()
                        for name, tensor in model.state_dict().items()
                    },
                    "since": 0,
                }
            else:
                best_answer_validation["since"] += 1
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
                    "best": best_total_validation,
                    "best_state": best_total_validation_state,
                    "best_what": best_answer_validation,
                    "minutes": minutes(),
                    "samples": samples_read,
                },
                checkpoint.with_suffix(".tmp"),
            )
            checkpoint.with_suffix(".tmp").replace(checkpoint)
            running = _LossTotals()
            window_steps = 0
            window_started = time.monotonic()

    kept_step = step
    if config.patience is not None and best_answer_validation["state"] is not None:
        model.load_state_dict(best_answer_validation["state"])
        kept_step = best_answer_validation["step"]
        log(
            f"{config.name}: keeping the weights of step {kept_step} "
            f"(answer {best_answer_validation['loss']:.4f})"
        )
    assert best_total_validation is not None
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
                "directory": sample_set.numbered_by.name,
                "path": str(sample_set.numbered_by.resolve()),
                "folders": [folder.name for folder in sample_set.folders],
                # where they were, to find the looks the policy file takes its timing from
                "folder_paths": [str(folder.resolve()) for folder in sample_set.folders],
                "numbering": numbering_hash(manifest["inputs"], model.shape),
                "built_at": manifest["built_at"],
                "has_looks": sample_set.has_looks,
                "train_samples": train_samples,
                "train_parts": [f"{part.parent.parent.name}/{part.name}" for part in train_parts],
            },
            "training": {
                "trained_at": trained_at,
                "code": code_version,
                "torch": torch.__version__,
                "minutes": total_minutes,
                "steps": step,
                "kept_step": kept_step,
                "lowest_validation_loss": best_total_validation,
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
                "directory": sample_set.numbered_by.name,
                "folders": [str(folder.resolve()) for folder in sample_set.folders],
                "built_at": manifest["built_at"],
                "train_samples": train_samples,
            },
            "steps": step,
            "kept_step": kept_step,
            "minutes": round(total_minutes, 3),
            "weights": weight_count,
            "final_validation": history[-1]["validation"] if history else None,
            "best_validation_what": best_answer_validation["loss"]
            if best_answer_validation["step"] is not None
            else None,
            "best_validation_step": best_answer_validation["step"],
        },
    )
    log(f"{path}: {step} steps, {total_minutes:.0f} min")
    return path


def load(path: Path, device: torch.device) -> tuple[network.Policy, dict[str, Any]]:
    document = torch.load(path, map_location="cpu", weights_only=False)
    model = network.Policy(network.Shape.from_json(document["shape"]))
    model.load_state_dict(document["state"])
    return model.to(device).eval(), document


def _limit_games(
    parts: list[Path], games: int, generator: np.random.Generator, *, looks: bool
) -> tuple[list[Path], dict[Path, np.ndarray]]:
    if games < 1:
        raise ValueError(f"--training-games must be positive, got {games}")
    groups = _by_rows(parts)
    if looks and len(groups) != 2:
        raise ValueError("--training-games needs both steps and looks in the training split")
    steps = groups[0]
    chosen = generator.permutation(len(steps))
    wanted = math.ceil(games / samples.GAMES_PER_CHUNK)
    selected = [steps[k] for k in sorted(chosen[:wanted])]
    if not looks:
        return selected, {}

    # Looks can be chunked differently, even across several folders of steps.
    match_ids = np.concatenate([np.unique(np.load(part / "match_id.npy")) for part in selected])
    kept = set(selected)
    selected_rows = {}
    for part in groups[1]:
        mask = np.isin(np.load(part / "match_id.npy"), match_ids)
        if not mask.any():
            continue
        kept.add(part)
        if not mask.all():
            selected_rows[part] = mask
    # open_set checked that each game missing from the looks was recorded
    # as having none. Do not substitute looks from a different game.
    return [part for part in parts if part in kept], selected_rows


def _by_rows(parts: Sequence[Path]) -> list[list[Path]]:
    """`parts` by what their folders hold (`reason8.policy.samples.ROWS`), every step
    first, each in its order."""
    kinds = {folder: rows_of(folder) for folder in {part.parent.parent for part in parts}}
    return [
        found
        for rows in samples.ROWS
        if (found := [part for part in parts if kinds[part.parent.parent] == rows])
    ]
