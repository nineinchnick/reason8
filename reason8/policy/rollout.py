"""The orders of a batch as the policy decides them in the game, on held-out steps.

In training and scoring the later orders of a batch are predicted with the player's earlier
orders of that batch given (teacher forcing). In the game the library feeds the policy its
own: the answer it drew, and the place or target it chose for it
(``ai/native/NextOrder.cpp``). `rollout` does the same on the steps of a split: for each
order it draws the answer as the library does (the builder's mask, rescaled, among those
of at least 5%), takes the target, metal spot or
anchor and cell the policy finds most likely (the library takes the most likely one the
game allows), gives that place to the next order, and draws the stop answer with the
policy's probability, up to `SEQUENCE` orders.
Nothing else changes between the orders of a batch, in training and in the game: they are
decided from the state at the step.

`compare` sets the batches it gives beside the players' and beside the stop answer under
teacher forcing: how long they are, how often an order repeats the one before it, what the
stop head gives at each order of the batch, and which answers fill the later orders.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from reason8.policy import network, samples, training

#: The library's choice threshold (``Choice.h``).
THRESHOLD = 0.05
ARRAYS = (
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
    "mask",
    "builder_kind",
    "orders_what",
    "orders_stop",
    "orders_dx",
    "orders_dz",
    "orders_has_place",
    "orders_kind",
)
FACTORY_KIND = samples.BUILDER_KINDS.index("factory")


def load_steps(
    samples_dir: Path, split: str, parts: int, limit: int | None
) -> dict[str, np.ndarray]:
    """The arrays of the first `parts` chunks of `split`, at most `limit` steps."""
    chunks = sorted((samples_dir / split).iterdir())[:parts]
    loaded = [{name: np.load(chunk / f"{name}.npy") for name in ARRAYS} for chunk in chunks]
    arrays = {name: np.concatenate([part[name] for part in loaded]) for name in ARRAYS}
    orders = arrays["orders_what"][:, 0] >= 0
    if not orders.all():
        arrays = {name: values[orders] for name, values in arrays.items()}
    if limit is not None:
        arrays = {name: array[:limit] for name, array in arrays.items()}
    return arrays


def draw_answer(probabilities: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """The answer the library draws from masked probabilities (rows sum to one): among those
    of at least `THRESHOLD`, in proportion to them; the most likely when none reaches it."""
    kept = torch.where(probabilities >= THRESHOLD, probabilities, torch.zeros_like(probabilities))
    none = kept.sum(1) <= 0
    kept[none] = probabilities[none]
    return torch.multinomial(kept / kept.sum(1, keepdim=True), 1, generator=generator).squeeze(1)


def _place(
    model: network.Policy,
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    order: int,
    answers: torch.Tensor,
    extractor: torch.Tensor,
    job_units: torch.Tensor,
    job_features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Where order `order` goes as the library places it: (dx, dz, has place)."""
    count = answers.shape[0]
    device = answers.device
    rows = torch.arange(count, device=device)
    is_extractor = extractor[answers]
    is_unit_job = job_units[answers]
    is_feature_job = job_features[answers]
    factory = batch["builder_kind"].long() == FACTORY_KIND
    units = torch.stack([batch["units_dx"], batch["units_dz"]], -1).float()
    features = torch.stack([batch["features_dx"], batch["features_dz"]], -1).float()
    spots = torch.stack([batch["spots_dx"], batch["spots_dz"]], -1).float()
    # a job: the target it scores highest in its group
    target = out["target"][:, order].clone()
    target[:, samples.MAX_UNITS :] = target[:, samples.MAX_UNITS :].masked_fill(
        is_unit_job.unsqueeze(1), network.NEGATIVE
    )
    target[:, : samples.MAX_UNITS] = target[:, : samples.MAX_UNITS].masked_fill(
        is_feature_job.unsqueeze(1), network.NEGATIVE
    )
    chosen_target = target.argmax(-1)
    entities = torch.cat([units, features], 1)
    target_place = entities[rows, chosen_target]
    # an extractor: the spot it scores highest
    spot_place = spots[rows, out["spot"][:, order].argmax(-1)]
    # any other structure: its most likely anchor, then cell
    anchor = out["anchor"][:, order].argmax(-1)
    previous = torch.stack([batch["orders_dx"], batch["orders_dz"]], -1).float()
    previous = previous[:, order - 1] if order else torch.zeros(count, 2, device=device)
    anchors = torch.cat(
        [torch.zeros(count, 1, 2, device=device), previous.unsqueeze(1), units, spots], 1
    )
    cell = model.cell_logits(
        out["given"][:, order : order + 1], out["anchor_entities"], anchor.unsqueeze(1)
    )[:, 0].argmax(-1)
    column = torch.div(cell, samples.GRID, rounding_mode="floor").float()
    row = (cell % samples.GRID).float()
    centre = torch.stack(
        [
            (column + 0.5) * samples.CELL - samples.HALF_GRID,
            (row + 0.5) * samples.CELL - samples.HALF_GRID,
        ],
        -1,
    )
    structure_place = anchors[rows, anchor] + centre
    place = torch.where(
        is_extractor.unsqueeze(1),
        spot_place,
        torch.where((is_unit_job | is_feature_job).unsqueeze(1), target_place, structure_place),
    )
    has = ~factory
    place = torch.where(has.unsqueeze(1), place, torch.zeros_like(place))
    rounded = place.round().clamp(-32000, 32000)
    return rounded[:, 0].short(), rounded[:, 1].short(), has.to(torch.uint8)


def rollout(
    model: network.Policy,
    arrays: Mapping[str, np.ndarray],
    inputs: Mapping[str, Any],
    seed: int = 0,
    batch_size: int = 2048,
    device: torch.device | str | None = None,
) -> dict[str, np.ndarray]:
    """For every step: the answers the policy gives its batch in the game (-1 after the
    stop), the stop probability of each, and the stop probability of each of the player's
    orders under teacher forcing."""
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    model = model.to(target_device).eval()
    answers = list(inputs["answers"])
    masks = torch.zeros(len(inputs["masks"]), len(answers), dtype=torch.bool, device=target_device)
    for row, allowed in enumerate(inputs["masks"]):
        masks[row, allowed] = True
    masks[:, answers.index(samples.UNKNOWN)] = False  # the library cannot give it
    extractor = torch.tensor(
        [name in set(inputs["extractors"]) for name in answers], device=target_device
    )
    job_units = torch.tensor(
        [name in ("assist", "repair") for name in answers], device=target_device
    )
    job_features = torch.tensor(
        [name in ("reclaim", "resurrect") for name in answers], device=target_device
    )
    generator = torch.Generator(device=target_device).manual_seed(seed)
    count = arrays["numeric"].shape[0]
    found = {
        "what": np.full((count, samples.SEQUENCE), -1, np.int16),
        "stop": np.full((count, samples.SEQUENCE), np.nan, np.float32),
        "forced_stop": np.full((count, samples.SEQUENCE), np.nan, np.float32),
    }
    with torch.no_grad():
        for first in range(0, count, batch_size):
            part = {
                name: torch.from_numpy(np.ascontiguousarray(array[first : first + batch_size])).to(
                    target_device
                )
                for name, array in arrays.items()
            }
            rows = part["numeric"].shape[0]
            allowed = masks[part["mask"].long()]
            # encode entities and torso once per batch instead of repeating on every order
            torso, entities = model.encode(part)
            # teacher forcing, as scoring does
            forced = model.decode(torso, entities, part)
            found["forced_stop"][first : first + rows] = torch.sigmoid(forced["stop"]).cpu().numpy()
            # the policy's own orders
            own = dict(part)
            own["orders_what"] = torch.full_like(part["orders_what"], -1)
            own["orders_dx"] = torch.zeros_like(part["orders_dx"])
            own["orders_dz"] = torch.zeros_like(part["orders_dz"])
            own["orders_has_place"] = torch.zeros_like(part["orders_has_place"])
            alive = torch.ones(rows, dtype=torch.bool, device=target_device)
            for order in range(samples.SEQUENCE):
                state, _ = model.orders(torso, own)
                logits = model.what(state[:, order]).masked_fill(~allowed, network.NEGATIVE)
                chosen = draw_answer(torch.softmax(logits, -1), generator)
                own["orders_what"][:, order] = chosen.short()
                out = model.decode(torso, entities, own)
                dx, dz, has = _place(
                    model, out, own, order, chosen, extractor, job_units, job_features
                )
                own["orders_dx"][:, order] = dx
                own["orders_dz"][:, order] = dz
                own["orders_has_place"][:, order] = has
                stop = torch.sigmoid(out["stop"][:, order])
                ends = torch.rand(rows, generator=generator, device=target_device) < stop
                alive_cpu = alive.cpu().numpy()
                found["what"][first : first + rows, order] = np.where(
                    alive_cpu, chosen.cpu().numpy(), -1
                )
                found["stop"][first : first + rows, order] = np.where(
                    alive_cpu, stop.cpu().numpy(), np.nan
                )
                alive &= ~ends
                if not alive.any():
                    break
    return found


def batch_lengths(stops: np.ndarray, what: np.ndarray) -> np.ndarray:
    """The players' batch lengths from the samples' stop answers (at most `SEQUENCE`)."""
    valid = (what >= 0).sum(1)
    last = np.where((stops == 1).any(1), (stops == 1).argmax(1) + 1, valid)
    return np.minimum(last, valid)


def compare(
    arrays: Mapping[str, np.ndarray], found: Mapping[str, np.ndarray], answers: Sequence[str]
) -> dict:
    """The policy's batches in the game against the players'."""
    players = batch_lengths(arrays["orders_stop"], arrays["orders_what"])
    own = (found["what"] >= 0).sum(1)
    reach = [1, 2, 3, 4, 8, 16]

    def shares(lengths: np.ndarray) -> dict[str, float]:
        return {f">={k}": round(float((lengths >= k).mean()), 4) for k in reach}

    def given_two(lengths: np.ndarray) -> dict[str, float]:
        longer = lengths[lengths >= 2]
        return {
            "reach 8": round(float((longer >= 8).mean()), 3),
            "median": float(np.median(longer)) if longer.size else None,
            "mean orders a step": round(float(np.minimum(lengths, 16).mean()), 3),
        }

    player_what = arrays["orders_what"]
    position_stop = {}
    for order in range(samples.SEQUENCE):
        in_player = (player_what[:, order] >= 0) & (players > order)
        in_own = found["what"][:, order] >= 0
        position_stop[order + 1] = {
            "players_last": round(float((players[in_player] == order + 1).mean()), 3)
            if in_player.any()
            else None,
            "forced_stop": round(float(np.nanmean(found["forced_stop"][in_player, order])), 3)
            if in_player.any()
            else None,
            "own_stop": round(float(np.nanmean(found["stop"][in_own, order])), 3)
            if in_own.any()
            else None,
            "players": int(in_player.sum()),
            "own": int(in_own.sum()),
        }

    def repeats(what: np.ndarray, lengths: np.ndarray) -> float:
        later = 0
        same = 0
        for order in range(1, samples.SEQUENCE):
            alive = lengths > order
            later += int(alive.sum())
            same += int((alive & (what[:, order] == what[:, order - 1])).sum())
        return round(same / later, 3) if later else None

    def later_answers(what: np.ndarray, lengths: np.ndarray) -> list:
        counted: Counter = Counter()
        for order in range(1, samples.SEQUENCE):
            alive = lengths > order
            counted.update(answers[int(answer)] for answer in what[alive, order])
        total = sum(counted.values())
        return [(name, round(value / total, 3)) for name, value in counted.most_common(10)]

    return {
        "steps": int(players.size),
        "players": {**shares(players), **given_two(players)},
        "policy_in_game": {**shares(own), **given_two(own)},
        "repeat_previous": {
            "players": repeats(player_what, players),
            "policy": repeats(found["what"], own),
        },
        "stop_by_order": position_stop,
        "later_orders": {
            "players": later_answers(player_what, players),
            "policy": later_answers(found["what"], own),
        },
        "later_orders_count": {
            "players": int(np.maximum(players - 1, 0).sum()),
            "policy": int(np.maximum(own - 1, 0).sum()),
        },
    }


def run(
    model_path: Path,
    samples_dir: Path,
    split: str,
    parts: int,
    limit: int | None,
    seed: int,
    device: torch.device | str | None = None,
) -> dict:
    resolved = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    manifest = json.loads((samples_dir / "manifest.json").read_text())
    model, _ = training.load(model_path, resolved)
    arrays = load_steps(samples_dir, split, parts, limit)
    found = rollout(model, arrays, manifest["inputs"], seed, device=resolved)
    return compare(arrays, found, manifest["inputs"]["answers"])
