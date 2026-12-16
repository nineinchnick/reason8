"""Pack and train the army's general (`reason8.army.general`).

uv run python -m tools.army_general_train pack GAMES PACKED
uv run python -m tools.army_general_train fit PACKED RUN --width 32 --blocks 4 --epochs 8

"""

import argparse
import json
import time
from pathlib import Path

import polars as pl
import torch

from reason8 import paths
from reason8.army import general, general_memory
from tools.general_belief_data import load_labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("pack")
    packing.add_argument("games", type=Path)
    packing.add_argument("packed", type=Path)
    fitting = commands.add_parser("fit")
    fitting.add_argument("packed", type=Path)
    fitting.add_argument("run", type=Path)
    fitting.add_argument("--belief-labels", type=Path)
    fitting.add_argument(
        "--freeze-belief-at",
        type=int,
        help="copy the commander predictor after this many updates, then train only placement",
    )
    fitting.add_argument("--memory", type=Path)
    fitting.add_argument("--family", choices=general_memory.FAMILIES)
    fitting.add_argument("--width", type=int, default=32)
    fitting.add_argument("--blocks", type=int, default=4)
    fitting.add_argument("--epochs", type=int, default=8)
    fitting.add_argument(
        "--steps", type=int, help="gradient steps in all, in place of --epochs passes"
    )
    fitting.add_argument("--checks", type=int, default=8, help="held-out checks with --steps")
    fitting.add_argument("--batch", type=int, default=1024)
    fitting.add_argument("--rate", type=float, default=2e-3)
    fitting.add_argument("--hide", type=float, default=0.5)
    fitting.add_argument(
        "--emd", type=float, default=0.0, help="weight of the earth mover's distance in the loss"
    )
    fitting.add_argument(
        "--home", type=float, default=0.0, help="share of examples shown with the army at home"
    )
    fitting.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args(argv)
    if arguments.command == "pack":
        pack(arguments.games, arguments.packed)
    elif arguments.command == "fit":
        fit(arguments)


def pack(games: Path, packed: Path) -> None:
    spots = pl.read_parquet(paths.data_dir() / "datasets" / "policy_v2" / "metal_spots.parquet")

    def done(split: str) -> list[int]:
        return sorted(
            int(path.name) for path in (games / split).iterdir() if (path / "done.json").exists()
        )

    for name, source in (("train", "train"), ("heldout", "validation")):
        matches = done(source)
        if not matches:
            raise ValueError(f"No completed games in {games / source}")
        started = time.monotonic()
        general.pack(games / source, matches, spots).save(packed / name)
        print(name, len(matches), "games", f"{time.monotonic() - started:.0f} s", flush=True)


def fit(arguments) -> None:
    torch.manual_seed(arguments.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def split(name):
        packed = general.Packed.load(arguments.packed / name)
        memory = general_memory.load(arguments.memory, packed.moments, arguments.family)
        labels = None
        if arguments.belief_labels:
            labels = load_labels(arguments.belief_labels, packed.moments).to(device)
        return general.OnDevice(packed, device, memory=memory), labels

    train, train_labels = split("train")
    heldout, heldout_labels = split("heldout")
    extras = general_memory.FAMILIES.get(arguments.family, ())
    model = general.General(
        arguments.width,
        arguments.blocks,
        extra_channels=len(extras),
        belief=train_labels is not None,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.rate, weight_decay=1e-4)
    per_pass = (train.size + arguments.batch - 1) // arguments.batch
    steps = arguments.steps or arguments.epochs * per_pass
    checks = arguments.checks if arguments.steps else arguments.epochs
    freeze_at = arguments.freeze_belief_at
    if freeze_at is not None and (train_labels is None or not 0 < freeze_at < steps):
        raise ValueError("Freezing needs commander labels and a step inside the training run")
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, arguments.rate, total_steps=steps)
    history = []
    batches = _batches(train.size, arguments.batch, device)
    for check in range(checks):
        started = time.monotonic()
        model.train()
        total, count = 0.0, 0
        for step in range(steps * check // checks, steps * (check + 1) // checks):
            if step == freeze_at:
                model.freeze_belief()
            moments = next(batches)
            hidden = torch.rand(len(moments), device=device) < arguments.hide
            home = torch.rand(len(moments), device=device) < arguments.home
            labels = train_labels if model.belief_features is None else None
            loss = _loss(model, train, moments, hidden, home, arguments.emd, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            weight = int((train.class_metal[moments] > 0).sum().item())
            total += loss.item() * weight
            count += weight
        model.eval()
        record = {
            "epoch": check + 1,
            "steps": steps * (check + 1) // checks,
            "passes": steps * (check + 1) / checks / per_pass,
            "train": total / count,
            **{
                f"heldout_{name}": _mean_loss(model, heldout, hide)
                for name, hide in (("visible", False), ("hidden", True))
            },
            **{
                f"train_{name}": _mean_loss(model, train, hide, limit=heldout.size)
                for name, hide in (("visible", False), ("hidden", True))
            },
            **_sample_distances(model, heldout),
            "seconds": time.monotonic() - started,
        }
        if train_labels is not None:
            record["train_belief"] = _belief_loss(model, train, train_labels, heldout.size)
            record["heldout_belief"] = _belief_loss(model, heldout, heldout_labels, heldout.size)
        history.append(record)
        print(json.dumps(record), flush=True)
    arguments.run.mkdir(parents=True, exist_ok=True)
    settings = {
        "family": arguments.family,
        "belief": train_labels is not None,
        "freeze_belief_at": freeze_at,
        "trainable_at_end": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "width": arguments.width,
        "blocks": arguments.blocks,
        "epochs": arguments.epochs,
        "steps": steps,
        "batch": arguments.batch,
        "rate": arguments.rate,
        "hide": arguments.hide,
        "home": arguments.home,
        "emd": arguments.emd,
        "seed": arguments.seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_moments": train.size,
        "heldout_moments": heldout.size,
    }
    torch.save({"settings": settings, "state": model.state_dict()}, arguments.run / "model.pt")
    (arguments.run / "history.json").write_text(
        json.dumps({"settings": settings, "history": history}, indent=2) + "\n"
    )


def _batches(size, batch, device):
    """Batches of moments, pass after pass, each pass in a new order."""
    while True:
        order = torch.randperm(size, device=device)
        for begin in range(0, size, batch):
            yield order[begin : begin + batch]


def _loss(model, data, moments, hidden, home=None, emd=0.0, labels=None):
    """Cross-entropy of each class's predicted shares against where its metal stood,
    summed over the horizons, averaged over the classes the player had at the moments;
    with `emd`, that weight of the earth mover's distance (in cells) instead. Each class
    counts the same, so that the small ones are learned too."""
    predicted, belief = model.predict(
        data.inputs(moments, hidden, home), data.on_map(moments), include_belief=labels is not None
    )
    present = data.class_metal[moments] > 0
    predicted = predicted[present]
    actual = data.class_targets(moments)[:, :, 1:][present]
    placement = _distribution_loss(predicted, actual, emd)
    if labels is None:
        return placement
    targets = labels[moments]
    living = targets.sum(1) > 0
    if not living.any():
        return placement
    # Give the current distribution the same weight as one placement horizon.
    current = _distribution_loss(belief[living, None], targets[living, None], emd)
    return placement + current


def _distribution_loss(predicted, actual, emd):
    cross_entropy = -(actual * predicted.clamp_min(-1e4)).sum(2).sum(1).mean()
    if emd == 0:
        return cross_entropy
    shares = predicted.exp().flatten(0, 1)
    potentials = general.transport_potentials(
        shares, actual.flatten(0, 1), _distances_on(predicted.device)
    )
    moved = (potentials * shares).sum(1).view(len(predicted), -1).sum(1).mean() / general.CELL
    return (1 - emd) * cross_entropy + emd * moved


_DISTANCES = {}


def _distances_on(device):
    if device not in _DISTANCES:
        _DISTANCES[device] = general.cell_distances(device)
    return _DISTANCES[device]


@torch.no_grad()
def _belief_loss(model, data, labels, limit):
    generator = torch.Generator(device="cpu").manual_seed(0)
    indices = torch.randperm(data.size, generator=generator)[:limit].to(data.device)
    living = indices[labels[indices].sum(1) > 0]
    total = 0.0
    for chunk in living.split(4096):
        _, belief = model.predict(data.inputs(chunk), data.on_map(chunk))
        total -= (labels[chunk] * belief.clamp_min(-1e4)).sum().item()
    return total / len(living)


@torch.no_grad()
def _mean_loss(model, data, hide, limit=None, batch=4096):
    moments = torch.arange(data.size, device=data.device)
    if limit is not None and limit < data.size:
        generator = torch.Generator(device="cpu").manual_seed(0)
        moments = torch.randperm(data.size, generator=generator)[:limit].to(data.device)
    total, count = 0.0, 0
    for begin in range(0, len(moments), batch):
        chunk = moments[begin : begin + batch]
        hidden = torch.full((len(chunk),), hide, device=data.device)
        weight = int((data.class_metal[chunk] > 0).sum().item())
        total += _loss(model, data, chunk, hidden).item() * weight
        count += weight
    return total / count


@torch.no_grad()
def _sample_distances(model, data, size=4096):
    """The 60 s earth mover's distance of the network and of "stay" on a fixed sample
    of held-out moments where the army moved: of the whole army, and of each class on
    those of the sample where it moved."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    moments = torch.randperm(data.size, generator=generator)[: size * 2].to(data.device)
    targets = data.army_targets(moments)
    moved = 0.5 * (targets[:, 2] - targets[:, 0]).abs().sum(1) > general.MOVED
    moments = moments[moved][:size]
    hidden = torch.zeros(len(moments), dtype=torch.bool, device=data.device)
    predicted = model(data.inputs(moments, hidden), data.on_map(moments)).exp()
    class_metal = data.class_metal[moments]
    targets = data.class_targets(moments)
    distances = _distances_on(data.device)
    army = general.army_shares(targets, class_metal)
    found = {
        "heldout_emd_60s": general.earth_movers(
            general.army_shares(predicted, class_metal)[:, 1], army[:, 2], distances
        )
        .mean()
        .item(),
        "heldout_stay_60s": general.earth_movers(army[:, 0], army[:, 2], distances).mean().item(),
    }
    for index, name in enumerate(general.CLASSES):
        current, later = targets[:, index, 0], targets[:, index, 2]
        chosen = (class_metal[:, index] > 0) & (
            0.5 * (later - current).abs().sum(1) > general.MOVED
        )
        if not chosen.any():
            continue
        found[f"heldout_emd_60s_{name}"] = (
            general.earth_movers(predicted[chosen, index, 1], later[chosen], distances)
            .mean()
            .item()
        )
        found[f"heldout_stay_60s_{name}"] = (
            general.earth_movers(current[chosen], later[chosen], distances).mean().item()
        )
    return found


if __name__ == "__main__":
    main()
