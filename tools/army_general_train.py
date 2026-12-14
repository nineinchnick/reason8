"""Pack, train and score the army's general (`reason8.army.general`).

    uv run python -m tools.army_general_train pack GAMES PACKED --first ARMY_SELECT
    uv run python -m tools.army_general_train fit PACKED RUN --width 32 --blocks 4 --epochs 8
    uv run python -m tools.army_general_train score PACKED RUN

``pack`` writes ``train``, ``heldout`` (the army models' 24 validation games) and
``validation`` (the other validation games). ``fit`` hides the player's army where it
stands in `--hide` of the training examples, and with ``--no-events`` leaves the events
out. ``score`` writes ``RUN/scores.json``: for each horizon the earth mover's distance of
the network, of the network without the army where it stands, and of "the army stays
where it is", on all moments and on those where the army moved, by kind of moment.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from polars import col

from reason8 import paths
from reason8.army import general

HORIZON_NAMES = {1: "30s", 2: "60s", 3: "120s"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("pack")
    packing.add_argument("games", type=Path)
    packing.add_argument("packed", type=Path)
    packing.add_argument("--first", type=Path, required=True)
    fitting = commands.add_parser("fit")
    fitting.add_argument("packed", type=Path)
    fitting.add_argument("run", type=Path)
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
    fitting.add_argument("--no-events", action="store_true")
    fitting.add_argument(
        "--emd", type=float, default=0.0, help="weight of the earth mover's distance in the loss"
    )
    fitting.add_argument(
        "--home", type=float, default=0.0, help="share of examples shown with the army at home"
    )
    fitting.add_argument("--seed", type=int, default=0)
    scoring = commands.add_parser("score")
    scoring.add_argument("packed", type=Path)
    scoring.add_argument("run", type=Path)
    scoring.add_argument("--splits", nargs="*", default=["heldout"])
    arguments = parser.parse_args(argv)
    if arguments.command == "pack":
        pack(arguments.games, arguments.packed, arguments.first)
    elif arguments.command == "fit":
        fit(arguments)
    else:
        for split in arguments.splits:
            score(arguments.packed, arguments.run, split)


def pack(games: Path, packed: Path, first: Path) -> None:
    spots = pl.read_parquet(paths.data_dir() / "datasets" / "policy_v2" / "metal_spots.parquet")
    chosen = {
        split: sorted(int(path.name.split(".")[0]) for path in (first / split).glob("*.steps"))
        for split in ("train", "validation")
    }

    def done(split: str) -> list[int]:
        return sorted(
            int(path.name) for path in (games / split).iterdir() if (path / "done.json").exists()
        )

    validation = done("validation")
    missing = set(chosen["validation"]) - set(validation)
    if missing or not set(chosen["train"]) <= set(done("train")):
        raise ValueError(f"The army models' games are not all built: {sorted(missing)}")
    splits = {
        "train": ("train", done("train")),
        "heldout": ("validation", chosen["validation"]),
        "validation": ("validation", [m for m in validation if m not in set(chosen["validation"])]),
    }
    for name, (source, matches) in splits.items():
        started = time.monotonic()
        general.pack(games / source, matches, spots).save(packed / name)
        print(name, len(matches), "games", f"{time.monotonic() - started:.0f} s", flush=True)


def fit(arguments) -> None:
    torch.manual_seed(arguments.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = general.OnDevice(general.Packed.load(arguments.packed / "train", ("scouts",)), device)
    heldout = general.OnDevice(general.Packed.load(arguments.packed / "heldout"), device)
    model = general.General(arguments.width, arguments.blocks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.rate, weight_decay=1e-4)
    per_pass = (train.size + arguments.batch - 1) // arguments.batch
    steps = arguments.steps or arguments.epochs * per_pass
    checks = arguments.checks if arguments.steps else arguments.epochs
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, arguments.rate, total_steps=steps)
    events = not arguments.no_events
    history = []
    batches = _batches(train.size, arguments.batch, device)
    for check in range(checks):
        started = time.monotonic()
        model.train()
        total, count = 0.0, 0
        for _ in range(steps * (check + 1) // checks - steps * check // checks):
            moments = next(batches)
            hidden = torch.rand(len(moments), device=device) < arguments.hide
            home = torch.rand(len(moments), device=device) < arguments.home
            loss = _loss(model, train, moments, hidden, events, home, arguments.emd)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(moments)
            count += len(moments)
        model.eval()
        record = {
            "epoch": check + 1,
            "steps": steps * (check + 1) // checks,
            "passes": steps * (check + 1) / checks / per_pass,
            "train": total / count,
            **{
                f"heldout_{name}": _mean_loss(model, heldout, hide, events)
                for name, hide in (("visible", False), ("hidden", True))
            },
            **{
                f"train_{name}": _mean_loss(model, train, hide, events, limit=heldout.size)
                for name, hide in (("visible", False), ("hidden", True))
            },
            **_sample_distances(model, heldout, events),
            "seconds": time.monotonic() - started,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
    arguments.run.mkdir(parents=True, exist_ok=True)
    settings = {
        "width": arguments.width,
        "blocks": arguments.blocks,
        "epochs": arguments.epochs,
        "steps": steps,
        "batch": arguments.batch,
        "rate": arguments.rate,
        "hide": arguments.hide,
        "home": arguments.home,
        "emd": arguments.emd,
        "events": events,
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


def _loss(model, data, moments, hidden, events, home=None, emd=0.0):
    """Cross-entropy of the predicted shares against where the army stood, summed over
    the horizons; with `emd`, that weight of the earth mover's distance (in cells) instead."""
    predicted = model(data.inputs(moments, hidden, events, home), data.on_map(moments))
    actual = data.targets[moments, 1:].float()
    cross_entropy = -(actual * predicted.clamp_min(-1e4)).sum(2).sum(1).mean()
    if emd == 0:
        return cross_entropy
    shares = predicted.exp().flatten(0, 1)
    potentials = general.transport_potentials(shares, actual.flatten(0, 1), _distances_on(data))
    moved = (potentials * shares).sum(1).view(len(moments), -1).sum(1).mean() / general.CELL
    return (1 - emd) * cross_entropy + emd * moved


_DISTANCES = {}


def _distances_on(data):
    if data.device not in _DISTANCES:
        _DISTANCES[data.device] = general.cell_distances(data.device)
    return _DISTANCES[data.device]


@torch.no_grad()
def _mean_loss(model, data, hide, events, limit=None, batch=4096):
    moments = torch.arange(data.size, device=data.device)
    if limit is not None and limit < data.size:
        moments = torch.randperm(data.size, device=data.device, generator=None)[:limit]
    total = 0.0
    for begin in range(0, len(moments), batch):
        chunk = moments[begin : begin + batch]
        hidden = torch.full((len(chunk),), hide, device=data.device)
        total += _loss(model, data, chunk, hidden, events).item() * len(chunk)
    return total / len(moments)


@torch.no_grad()
def _sample_distances(model, data, events, size=4096):
    """The 60 s earth mover's distance of the network and of "stay" on a fixed sample
    of held-out moments where the army moved."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    moments = torch.randperm(data.size, generator=generator)[: size * 2].to(data.device)
    current, later = data.targets[moments, 0].float(), data.targets[moments, 2].float()
    moments = moments[0.5 * (later - current).abs().sum(1) > general.MOVED][:size]
    hidden = torch.zeros(len(moments), dtype=torch.bool, device=data.device)
    predicted = model(data.inputs(moments, hidden, events), data.on_map(moments)).exp()
    distances = _distances_on(data)
    actual = data.targets[moments, 2].float()
    return {
        "heldout_emd_60s": general.earth_movers(predicted[:, 1], actual, distances).mean().item(),
        "heldout_stay_60s": general.earth_movers(
            data.targets[moments, 0].float(), actual, distances
        )
        .mean()
        .item(),
    }


@torch.no_grad()
def predictions(model, data, hide, events, home=False, layout=None, batch=2048):
    out = []
    for begin in range(0, data.size, batch):
        moments = torch.arange(begin, min(begin + batch, data.size), device=data.device)
        hidden = torch.full((len(moments),), hide, device=data.device)
        at_home = torch.full((len(moments),), home, device=data.device)
        chosen = None if layout is None else tuple(part[moments] for part in layout)
        inputs = data.inputs(moments, hidden, events, at_home, chosen)
        out.append(model(inputs, data.on_map(moments)).exp())
    return torch.cat(out)


@torch.no_grad()
def score(packed_directory: Path, run: Path, split: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(run / "model.pt", map_location=device)
    settings = saved["settings"]
    model = general.General(settings["width"], settings["blocks"]).to(device)
    model.load_state_dict(saved["state"])
    model.eval()
    packed = general.Packed.load(packed_directory / split)
    data = general.OnDevice(packed, device)
    distances = general.cell_distances(device)
    front = data.static[data.player, general.STATIC.index("front")].float()
    enemy_half = front > general.ENEMY_HALF
    current = data.targets[:, 0].float()
    rows = {
        "moment": np.arange(data.size),
        "frame": packed.moments["frame"].to_numpy(),
        "tick": packed.moments["tick"].to_numpy(),
    }
    shown = {"visible": (False, False), "hidden": (True, False), "home": (False, True)}
    for name, (hide, home) in shown.items():
        predicted = predictions(model, data, hide, settings["events"], home)
        for index, horizon in HORIZON_NAMES.items():
            rows[f"emd_{name}_{horizon}"] = _distances(
                predicted[:, index - 1], data.targets[:, index], distances
            )
            rows[f"enemy_{name}_{horizon}"] = (
                (predicted[:, index - 1] * enemy_half).sum(1).cpu().numpy()
            )
        if name == "visible":
            np.save(run / f"{split}_predicted.npy", predicted.half().cpu().numpy())
    live_file = packed_directory / split / "live_v2.npz"
    if live_file.exists():
        live = np.load(live_file)
        chosen = torch.from_numpy(live["chosen"]).to(device)
        own, allies = (torch.from_numpy(live[name]).to(device) for name in ("own", "allies"))
        predicted = predictions(
            model, data, False, settings["events"], layout=(chosen, own, allies)
        )
        rows["live"] = live["chosen"]
        rows["enemy_live_now"] = (
            ((own / own.sum(1, keepdim=True).clamp_min(1e-6)) * enemy_half).sum(1).cpu().numpy()
        )
        for index, horizon in HORIZON_NAMES.items():
            rows[f"enemy_live_{horizon}"] = (
                (predicted[:, index - 1] * enemy_half).sum(1).cpu().numpy()
            )
    for index, horizon in HORIZON_NAMES.items():
        actual = data.targets[:, index].float()
        rows[f"emd_stay_{horizon}"] = _distances(current, actual, distances)
        rows[f"moved_{horizon}"] = (
            (0.5 * (actual - current).abs().sum(1) > general.MOVED).cpu().numpy()
        )
        rows[f"enemy_actual_{horizon}"] = (actual * enemy_half).sum(1).cpu().numpy()
    rows["enemy_now"] = (current * enemy_half).sum(1).cpu().numpy()
    scouts = torch.from_numpy(packed.scouts).to(device).float()
    rows["scouted"] = (scouts[:, 0].sum(1) > 0).cpu().numpy()
    rows["scouts_enemy_now"] = (scouts[:, 0] * enemy_half).sum(1).cpu().numpy()
    rows["scouts_enemy_60s"] = (scouts[:, 1] * enemy_half).sum(1).cpu().numpy()
    table = pl.DataFrame(rows).with_columns(kinds=packed.moments["kinds"])
    table.write_parquet(run / f"{split}_scores.parquet")
    summary = summarize(table)
    summary["settings"] = settings
    scores = run / "scores.json"
    existing = json.loads(scores.read_text()) if scores.exists() else {}
    existing[split] = summary
    scores.write_text(json.dumps(existing, indent=2) + "\n")
    print(json.dumps({split: summary["moved"]}, indent=2))


def _distances(predicted, actual, distances, batch=1024):
    out = []
    for begin in range(0, len(predicted), batch):
        out.append(
            general.earth_movers(
                predicted[begin : begin + batch].float(),
                actual[begin : begin + batch].float(),
                distances,
            )
        )
    return torch.cat(out).cpu().numpy()


def summarize(table: pl.DataFrame) -> dict:
    """Mean distances and enemy-half shares on each group of moments, per horizon."""
    groups = {"all": pl.lit(True), "tick": col("tick"), "event": ~col("tick")}
    for kind in general.MOMENT_KINDS:
        groups[f"event_{kind}"] = col("kinds").list.contains(kind)
    scouted = table.filter(col("scouted"))
    summary = {
        "moved": {},
        "all": {},
        "scouts": {
            "moments": len(scouted),
            "enemy_now": scouted["scouts_enemy_now"].mean(),
            "enemy_60s": scouted["scouts_enemy_60s"].mean(),
        },
    }
    for horizon in HORIZON_NAMES.values():
        for scope, moved in (("moved", col(f"moved_{horizon}")), ("all", pl.lit(True))):
            summary[scope][horizon] = {}
            for name, group in groups.items():
                chosen = table.filter(group & moved)
                if chosen.is_empty():
                    continue
                stay = chosen[f"emd_stay_{horizon}"].mean()
                entry = {
                    "moments": len(chosen),
                    "stay": stay,
                    "visible": chosen[f"emd_visible_{horizon}"].mean(),
                    "hidden": chosen[f"emd_hidden_{horizon}"].mean(),
                    "enemy_actual": chosen[f"enemy_actual_{horizon}"].mean(),
                    "enemy_now": chosen["enemy_now"].mean(),
                    "enemy_visible": chosen[f"enemy_visible_{horizon}"].mean(),
                    "enemy_hidden": chosen[f"enemy_hidden_{horizon}"].mean(),
                    "enemy_home": chosen[f"enemy_home_{horizon}"].mean(),
                    "home": chosen[f"emd_home_{horizon}"].mean(),
                }
                entry["visible_vs_stay"] = 1 - entry["visible"] / stay
                entry["hidden_vs_stay"] = 1 - entry["hidden"] / stay
                summary[scope][horizon][name] = entry
    summary["by_minute"] = _by_minute(table)
    return summary


def _by_minute(table: pl.DataFrame) -> list[dict]:
    """Shares of the army's metal on the enemy half 60 s later, by game minute: where
    players' army stood, and where the network sends it from the true state, with the
    army at home, and (on the minutes the live games cover) with the army as the live
    controller left it."""
    minute = (col("frame") / 1800).floor().cast(pl.Int32).alias("minute")
    shares = [
        col("enemy_now").mean().alias("players_now"),
        col("enemy_actual_60s").mean().alias("players_60s"),
        col("enemy_visible_60s").mean().alias("network"),
        col("enemy_home_60s").mean().alias("network_home"),
        pl.len().alias("moments"),
    ]
    rows = table.group_by(minute).agg(shares).sort("minute")
    if "live" in table.columns:
        live = (
            table.filter(col("live"))
            .group_by(minute)
            .agg(
                col("enemy_live_now").mean().alias("live_now"),
                col("enemy_live_60s").mean().alias("network_live"),
                col("enemy_actual_60s").mean().alias("players_60s_live_moments"),
                pl.len().alias("live_moments"),
            )
        )
        rows = rows.join(live, on="minute", how="left")
    return rows.to_dicts()


if __name__ == "__main__":
    main()
