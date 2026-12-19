"""Train and score the network that decides the player's orders to the army at each step
(`reason8.army.general.ArmyOrders`): whether to give new orders, the main target, and
the cell each class heads for given that target.

uv run python -m tools.army_general_train pack GAMES PACKED --placed-classes 9
uv run python -m tools.army_orders_train fit PACKED RUN --width 128 --blocks 10 --epochs 3
uv run python -m tools.army_orders_train fit PACKED RUN --standing --own-share 0.5
uv run python -m tools.army_orders_train score PACKED RUN [--draw]

GAMES are built with ``tools.army_general_data --steps``. ``--standing`` lets the
network read the main target of the orders the army follows; ``score`` then feeds it
its own last choice, step after step, as the game would; with ``--draw`` that choice is
drawn from its plan, as the player of the library draws it. ``--own-share`` feeds the
network, in that share of the steps after its first epoch, the target it drew itself at
the step before instead of the player's, so that it learns to play on from its own
targets and not to copy the player's. The inputs leave out where the
army is heading (``--without heading``, the default): the queues of a step's end show
the orders the answers are made of.
"""

import argparse
import itertools
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional

from reason8.army import general
from tools.army_general_train import _batches, input_channels

#: A main target that moves farther than this, in map units, is a new target.
CHANGED_DISTANCE = 1500
#: A target guessed within this distance of the player's, in map units, is a hit.
HIT_DISTANCE = 1500
#: A second plan that counts holds at least this share of the army.
SECOND_SHARE = 0.20
#: The bands of army metal the spread of destinations is reported in.
ARMY_BANDS = (0, 1000, 3000, 6000, 12000, 25000)
#: The smallest share of a class's metal sent to a cell that the replay of the network's
#: orders keeps.
SENT_SHARE = 0.02
STEPS_A_MINUTE = 60 * general.SECOND // general.STEP_FRAMES
#: How many batches go between two lines of progress, so that a slow host shows in
#: minutes, not at an epoch's end.
PROGRESS_BATCHES = 500


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fitting = commands.add_parser("fit")
    fitting.add_argument("packed", type=Path)
    fitting.add_argument("run", type=Path)
    fitting.add_argument("--width", type=int, default=32)
    fitting.add_argument("--blocks", type=int, default=4)
    fitting.add_argument("--epochs", type=int, default=3)
    fitting.add_argument("--batch", type=int, default=1024)
    fitting.add_argument("--rate", type=float, default=2e-3)
    fitting.add_argument("--seed", type=int, default=0)
    fitting.add_argument(
        "--without",
        nargs="+",
        default=["heading"],
        choices=(*general.INPUT_GROUPS, "base"),
        help="groups of inputs to leave out; base: all of them",
    )
    fitting.add_argument(
        "--standing", action="store_true", help="read the main target the army follows"
    )
    fitting.add_argument(
        "--headed",
        action="store_true",
        help="read where the army's orders send each class (its standing destinations)",
    )
    fitting.add_argument(
        "--redirect-weight",
        type=float,
        default=0.0,
        help="weigh each class's destinations loss by 1 + this times the share of its "
        "metal the player sent elsewhere than its standing orders",
    )
    fitting.add_argument(
        "--own-share",
        type=float,
        default=0.0,
        help="share of steps after the first epoch that read the network's own last target",
    )
    fitting.add_argument(
        "--without-target",
        action="store_true",
        help="no answer for the main target: when to give new orders and the shares only",
    )
    fitting.add_argument(
        "--train-games", type=int, help="learn from the first this many training games"
    )
    fitting.add_argument("--checkpoint", type=Path)
    fitting.add_argument(
        "--stop-after-rise",
        action="store_true",
        help="end once an epoch's held-out loss is above the lowest of those before it",
    )
    scoring = commands.add_parser("score")
    scoring.add_argument("packed", type=Path)
    scoring.add_argument("run", type=Path)
    scoring.add_argument("--split", default="heldout")
    scoring.add_argument(
        "--draw", action="store_true", help="draw the main target from the plan, as the library"
    )
    arguments = parser.parse_args(argv)
    if arguments.command == "fit":
        fit(arguments)
    elif arguments.command == "score":
        score(arguments.packed, arguments.run, arguments.split, draw=arguments.draw)


def fit(arguments) -> None:
    if arguments.own_share and not arguments.standing:
        raise ValueError("--own-share feeds the standing target: it needs --standing")
    torch.manual_seed(arguments.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shards = training_shards(arguments.packed)
    heldout = general.OnDevice(general.Packed.load(arguments.packed / "heldout"), device)
    if len(shards) == 1:
        train = general.OnDevice(general.Packed.load(shards[0]), device)
        _fit(arguments, device, [train], heldout)
        return
    if arguments.train_games:
        raise ValueError(f"{arguments.packed}: --train-games needs one training split")
    if arguments.own_share:
        raise ValueError(f"{arguments.packed}: --own-share needs one training split")
    _fit(arguments, device, shards, heldout)


def training_shards(packed: Path) -> list[Path]:
    """The training split of `packed`: ``train``, or the shards ``train-0``, ``train-1``
    and on, packed apart when the games do not fit the device together."""
    if (packed / "train").is_dir():
        return [packed / "train"]
    shards = sorted(packed.glob("train-*"), key=lambda path: int(path.name.split("-")[1]))
    if not shards:
        raise ValueError(f"{packed}: no training split")
    return shards


class _Shards:
    """Training shards held on the device one at a time: each pass visits them in a new
    order and takes each one's steps in a new order, so that every step is seen once a
    pass, though a batch holds the steps of one shard's games only."""

    def __init__(self, shards: Sequence[Path], device: torch.device, seed: int) -> None:
        self.paths = list(shards)
        self.device = device
        self.seed = seed
        self.loaded: tuple[int, general.OnDevice] | None = None
        self.sizes = []
        hashes = set()
        for path in self.paths:
            packed = general.Packed.load(path)
            self.sizes.append(int((~np.isnan(np.asarray(packed.answer_sent))).sum()))
            hashes.add(packed.unit_classes_sha256)
        if len(hashes) != 1:
            raise ValueError(f"{self.paths[0].parent}: unit classes differ between shards")

    def on_device(self, index: int) -> general.OnDevice:
        if self.loaded is not None and self.loaded[0] == index:
            return self.loaded[1]
        self.loaded = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        data = general.OnDevice(general.Packed.load(self.paths[index]), self.device)
        self.loaded = (index, data)
        return data

    def batches_per_pass(self, batch: int) -> int:
        return sum((size + batch - 1) // batch for size in self.sizes)

    def one_pass(self, epoch: int, batch: int):
        """(the shard on the device, a batch of its moments), for one pass."""
        generator = torch.Generator().manual_seed(self.seed * 1000 + epoch)
        for index in torch.randperm(len(self.paths), generator=generator).tolist():
            data = self.on_device(index)
            pool = data.steps(torch.arange(data.size, device=self.device))
            order = pool[torch.randperm(len(pool), device=self.device)]
            for begin in range(0, len(order), batch):
                yield data, order[begin : begin + batch]
            del data, pool, order


def _fit(arguments, device, train_splits, heldout) -> None:
    """Fit on one training split held whole on the device (an `OnDevice` in
    `train_splits`), or on shards loaded one at a time (paths)."""
    sharded = not isinstance(train_splits[0], general.OnDevice)
    if sharded:
        shards = _Shards(train_splits, device, arguments.seed)
        first = shards.on_device(0)
        train_steps = sum(shards.sizes)
        per_pass = shards.batches_per_pass(arguments.batch)
    else:
        first = train_splits[0]
        train_pool = first.steps(torch.arange(first.size, device=device))
        if arguments.train_games:
            train_pool = train_pool[first.of_first_games(arguments.train_games)[train_pool]]
        train_steps = len(train_pool)
        per_pass = (len(train_pool) + arguments.batch - 1) // arguments.batch
    if first.unit_classes_sha256 != heldout.unit_classes_sha256:
        raise ValueError("Training and held-out unit classes differ")
    unit_classes_sha256 = first.unit_classes_sha256
    placed_classes = first.class_metal.shape[1]
    if sharded:
        # a shard held here would stay on the device beside the one being learned from
        del first
    channels = input_channels(arguments.without)
    model = general.ArmyOrders(
        arguments.width,
        arguments.blocks,
        placed_classes=placed_classes,
        channels=channels,
        standing=arguments.standing,
        target=not arguments.without_target,
        headed=arguments.headed,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.rate, weight_decay=1e-4)
    heldout_pool = heldout.steps(torch.arange(heldout.size, device=device))
    if not train_steps or not len(heldout_pool):
        raise ValueError(f"{arguments.packed}: no player's steps; build with --steps")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, arguments.rate, total_steps=arguments.epochs * per_pass
    )
    history, first_epoch = [], 0
    if arguments.checkpoint is not None and arguments.checkpoint.exists():
        saved = torch.load(arguments.checkpoint, map_location=device)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        history, first_epoch = saved["history"], saved["epochs"]
        torch.manual_seed(arguments.seed * 1000 + first_epoch)
    own = None
    if arguments.own_share and first_epoch > 0:
        own = _own_targets(model, first, train_pool, arguments.seed * 1000 + first_epoch)
    if not sharded:
        batches = _batches(train_pool, arguments.batch)
    for epoch in range(first_epoch, arguments.epochs):
        if arguments.stop_after_rise and _rose(history):
            break
        started = time.monotonic()
        model.train()
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        if sharded:
            passing = shards.one_pass(epoch, arguments.batch)
        else:
            passing = ((first, next(batches)) for _ in range(per_pass))
        for done, (data, moments) in enumerate(passing, start=1):
            parts = losses(
                model, data, moments, own, arguments.own_share, arguments.redirect_weight
            )
            loss = parts.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            totals += parts.detach().double()
            if done % PROGRESS_BATCHES == 0:
                _report_progress(epoch, done, arguments.batch, started)
            # let the shard go before the pass loads the next, so two never share the device
            del data, moments, parts, loss
        model.eval()
        # sharded, the training games scored are those of the shard last on the device
        sampled = shards.loaded[1] if sharded else first
        sample_pool = sampled.steps(torch.arange(sampled.size, device=device))
        if not sharded:
            sample_pool = train_pool
        record = {
            "epoch": epoch + 1,
            **_named("train", totals / per_pass),
            **_named("train_sample", _mean_losses(model, sampled, sample_pool, len(heldout_pool))),
            **_named("heldout", _mean_losses(model, heldout, heldout_pool)),
            "seconds": time.monotonic() - started,
        }
        if device.type == "cuda":
            record["device_peak_gb"] = torch.cuda.max_memory_reserved(device) / 1e9
        history.append(record)
        print(json.dumps(record), flush=True)
        if arguments.own_share:
            own = _own_targets(model, first, train_pool, arguments.seed * 1000 + epoch + 1)
        if arguments.checkpoint is not None:
            state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "history": history,
                "epochs": epoch + 1,
            }
            torch.save(state, arguments.checkpoint.with_suffix(".tmp"))
            arguments.checkpoint.with_suffix(".tmp").replace(arguments.checkpoint)
        # every epoch's weights, so that the best one on held-out games can be scored
        arguments.run.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "settings": run_settings(
                    arguments, unit_classes_sha256, model, placed_classes, channels, epoch + 1
                )
                | {"train_steps": train_steps, "heldout_steps": len(heldout_pool)},
                "state": model.state_dict(),
            },
            arguments.run / f"model-epoch{epoch + 1}.pt",
        )
    arguments.run.mkdir(parents=True, exist_ok=True)
    settings = run_settings(
        arguments, unit_classes_sha256, model, placed_classes, channels, len(history)
    )
    settings |= {"train_steps": train_steps, "heldout_steps": len(heldout_pool)}
    torch.save({"settings": settings, "state": model.state_dict()}, arguments.run / "model.pt")
    (arguments.run / "history.json").write_text(
        json.dumps({"settings": settings, "history": history}, indent=2) + "\n"
    )


def _report_progress(epoch, batches, batch, started) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.monotonic() - started
    progress = {
        "epoch": epoch + 1,
        "batches": batches,
        "steps_per_second": batches * batch / seconds,
    }
    print(json.dumps(progress), flush=True)


def _rose(history: Sequence[dict]) -> bool:
    """Whether the last epoch's held-out loss, the three answers summed, is above the
    lowest of the epochs before it."""
    if len(history) < 2:
        return False
    total = [r["heldout_when"] + r["heldout_plan"] + r["heldout_destinations"] for r in history]
    return total[-1] > min(total[:-1])


def run_settings(arguments, unit_classes_sha256, model, placed_classes, channels, epochs) -> dict:
    return {
        "placed_classes": placed_classes,
        "unit_classes_sha256": unit_classes_sha256,
        "width": arguments.width,
        "blocks": arguments.blocks,
        "epochs": epochs,
        "batch": arguments.batch,
        "rate": arguments.rate,
        "seed": arguments.seed,
        "without": arguments.without,
        "channels": list(channels),
        "standing": arguments.standing,
        "own_share": arguments.own_share,
        "headed": arguments.headed,
        "redirect_weight": arguments.redirect_weight,
        "target": not arguments.without_target,
        "train_games": arguments.train_games,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def losses(model, data, moments, own=None, own_share=0.0, redirect_weight=0.0) -> torch.Tensor:
    """The three answers' mean losses at `moments` (`loss_sums`), reading in `own_share`
    of them the network's own last target (`_fed_standing`)."""
    standing = _fed_standing(data, moments, own, own_share)
    sums, counts = loss_sums(model, data, moments, standing, redirect_weight=redirect_weight)
    return sums / counts.clamp_min(1)


def _fed_standing(data, moments, own, share) -> torch.Tensor:
    """The main target each of `moments` reads as the orders the army follows: the
    player's (`Data.standing`), or in `share` of the moments after a step of the same
    player the target the network left the army with at that step (`own`)."""
    standing = data.standing(moments)
    if own is None or share <= 0:
        return standing
    previous = data.previous[moments]
    fed = (previous >= 0) & (torch.rand(len(moments), device=moments.device) < share)
    return torch.where(fed, own[previous.clamp_min(0)], standing)


@torch.no_grad()
def _own_targets(model, data, pool, seed, batch=4096) -> torch.Tensor:
    """The main target the army follows after each step of `pool` had the network given
    the orders there: one drawn from its plan where it reorders, the one it followed
    before where it does not. Each reads the player's history up to the step, so it is
    one step of the network's own play; a rollout over many is `_play`'s."""
    model.eval()
    draws = torch.Generator(device=data.device).manual_seed(seed)
    own = torch.full((data.size,), general.NO_PLAN, dtype=torch.long, device=data.device)
    for chunk in pool.split(batch):
        standing = data.standing(chunk)
        when, plans, _ = model(
            data.inputs(chunk), data.on_map(chunk), standing, headed=_headed(model, data, chunk)
        )
        drawn = torch.multinomial(plans.exp(), 1, generator=draws).squeeze(1)
        own[chunk] = torch.where(when > 0, drawn, standing)
    return own


def _headed(model, data, moments) -> torch.Tensor | None:
    """Where the player's standing orders send each class, for a network that reads it."""
    return data.headed(moments) if model.headed else None


def redirected_shares(headed: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    """The share of each class's metal (steps x classes) that `actual` sends elsewhere
    than `headed`, its standing orders: half their total difference, all of it for a class
    with no standing orders."""
    moved = 0.5 * (actual - headed).abs().sum(2)
    return torch.where(headed.sum(2) > 0, moved, torch.ones_like(moved))


def loss_sums(
    model, data, moments, standing=None, *, redirect_weight=0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """The three answers' summed losses at `moments` and how many terms each sums,
    teacher-forced on the player's main target: whether the player gave new orders
    (binary cross-entropy, every step), the main target's cell (cross-entropy, steps with
    new orders) and where each class heads (cross-entropy per class the player still has
    at the step's end, steps with new orders). Means over a pool divide the sums of all
    its batches by their counts, so batch boundaries do not weigh them. With
    `redirect_weight`, each class's destinations term weighs 1 + that times the share of
    its metal the player sent elsewhere than its standing orders (`redirected_shares`), so
    that the steps where the player redirects the army are not drowned by those where it
    repeats them."""
    reordered = data.reordered(moments)
    plan = data.answer_plans[moments, 0].clamp_min(0)
    if standing is None:
        standing = data.standing(moments)
    headed = _headed(model, data, moments)
    when, plans, destinations = model(
        data.inputs(moments), data.on_map(moments), standing, plan, headed=headed
    )
    when_loss = functional.binary_cross_entropy_with_logits(when, reordered.float())
    answered = reordered & (data.answer_plans[moments, 0] >= 0)
    zero = when_loss * 0
    steps = torch.tensor(float(len(moments)), device=when.device)
    if not answered.any():
        return torch.stack([when_loss * steps, zero, zero]), torch.stack([steps, zero, zero])
    # a network without the target answer is scored on its plan but not taught by it
    plan_loss = -plans[answered, plan[answered]].clamp_min(-1e4).sum()
    if not model.target:
        plan_loss = plan_loss.detach()
    actual = data.destination_targets(moments[answered])
    # the classes the player had at the step's end, where its destinations are taken
    present = actual.sum(2) > 0
    heads = -(actual * destinations[answered].clamp_min(-1e4)).sum(2)
    weights = torch.ones_like(heads)
    if redirect_weight:
        before = data.headed(moments[answered])
        weights = 1 + redirect_weight * redirected_shares(before, actual)
    sums = torch.stack([when_loss * steps, plan_loss, (weights * heads)[present].sum()])
    counts = torch.stack([steps, answered.sum().float(), weights[present].sum()])
    return sums, counts


def _named(prefix, parts):
    return {
        f"{prefix}_{name}": value
        for name, value in zip(("when", "plan", "destinations"), parts.tolist(), strict=True)
    }


@torch.no_grad()
def _mean_losses(model, data, pool, limit=None, batch=4096):
    moments = pool
    if limit is not None and limit < len(pool):
        generator = torch.Generator(device="cpu").manual_seed(0)
        moments = pool[torch.randperm(len(pool), generator=generator)[:limit].to(data.device)]
    totals = torch.zeros(3, dtype=torch.float64, device=data.device)
    counts = torch.zeros(3, dtype=torch.float64, device=data.device)
    for chunk in moments.split(batch):
        sums, chunk_counts = loss_sums(model, data, chunk)
        totals += sums.double()
        counts += chunk_counts.double()
    return totals / counts.clamp_min(1)


def load_model(run, device):
    saved = torch.load(run / "model.pt", map_location="cpu")
    settings = saved["settings"]
    model = general.ArmyOrders(
        settings["width"],
        settings["blocks"],
        placed_classes=settings["placed_classes"],
        channels=tuple(settings["channels"]),
        standing=settings["standing"],
        target=settings.get("target", True),
        headed=settings.get("headed", False),
    )
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), settings


@torch.no_grad()
def score(packed: Path, run: Path, split: str, *, draw: bool = False) -> None:
    """The held-out measures of the first training's stop rule: the main target at the
    steps where the player changed it, against simple baselines; how often the network
    gives new orders and changes its target, against players; and the spread of its
    destinations by army size. The network plays its steps in order, with its own last
    target as the orders the army follows."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, settings = load_model(run, device)
    heldout = general.Packed.load(packed / split)
    data = general.OnDevice(heldout, device)
    if data.unit_classes_sha256 != settings["unit_classes_sha256"]:
        raise ValueError(f"{split}: unit classes differ from training")
    usual = _usual_targets(general.Packed.load(packed / "train"))
    draws = torch.Generator(device=device).manual_seed(1) if draw else None
    played, sent = _play(model, data, draws=draws)
    steps = played["moment"]
    table = pl.DataFrame(
        {name: values.cpu().numpy() for name, values in played.items()}
    ).with_columns(
        match_id=pl.Series(data.match_id[steps.cpu().numpy()]),
        player=pl.Series(data.player[steps].cpu().numpy()),
    )
    maps = heldout.moments["map"].to_numpy()
    table = table.with_columns(_baselines(data, steps, maps, usual))
    scores = {
        "target_at_changes": _target_scores(table),
        "reorders": {
            "network": float(table["network_reorders"].mean()),
            "players": float(table["reordered"].mean()),
        },
        "target_changes_a_minute": {
            "network": float(table["network_changed"].mean() * STEPS_A_MINUTE),
            "players": float(table["changed"].mean() * STEPS_A_MINUTE),
        },
        "target_moves_at_reorders": _moves_at_reorders(table),
        "own_cell_share_at_reorders": _own_cell_shares(table),
        "redirects_across_a_minute": _redirect_rates(table),
        "following_at_redirects": _following_scores(_following_at_redirects(model, data, steps)),
        "drawn": draw,
        "spread": _spread(table),
        "steps": len(table),
        "games": table["match_id"].n_unique(),
    }
    print(json.dumps(scores, indent=2))
    (run / f"scores-{split}.json").write_text(json.dumps(scores, indent=2) + "\n")
    table.write_parquet(run / f"steps-{split}.parquet")
    flips = heldout.moments["flips"].to_numpy()
    (
        pl.DataFrame({name: values.cpu().numpy() for name, values in sent.items()})
        .with_columns(
            match_id=pl.Series(data.match_id[sent["moment"].cpu().numpy()]),
            team=pl.Series(heldout.moments["team"].to_numpy()[sent["moment"].cpu().numpy()]),
            frame=pl.Series(data.frame[sent["moment"]].cpu().numpy()),
            flips=pl.Series(flips[sent["moment"].cpu().numpy()]),
        )
        .write_parquet(run / f"destinations-{split}.parquet")
    )


def _play(
    model, data, batch=2048, draws=None
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Every player's steps in order, all players' k-th step together. The orders the
    army follows are the network's own: its target where it gave new orders, the one
    before where it did not, the player's at a player's first step and at the first after
    a gap, a step without an army, as training reads them (`Data.standing`). Also the network's
    destinations where it gave new orders: each class's share per cell, from
    `SENT_SHARE` up. With `draws`, a generator, the network's target is drawn from its
    plan instead of its likeliest cell."""
    steps = data.steps(torch.arange(data.size, device=data.device))
    player = data.player[steps]
    first = torch.ones(len(steps), dtype=torch.bool, device=data.device)
    frame = data.frame[steps]
    first[1:] = (player[1:] != player[:-1]) | (frame[1:] - frame[:-1] != general.STEP_FRAMES)
    group = torch.cumsum(first.long(), 0) - 1
    starts = torch.nonzero(first).flatten()
    rank = torch.arange(len(steps), device=data.device) - starts[group]
    own_target = torch.full((int(group.max()) + 1,), general.NO_PLAN, device=data.device)
    own_point = torch.full((len(own_target), 2), float("nan"), device=data.device)
    placed_classes = data.destination_targets(steps[:1]).shape[1]
    own_headed = torch.zeros((len(own_target), placed_classes, general.CELLS), device=data.device)
    found = {
        name: torch.empty(len(steps), dtype=dtype, device=data.device)
        for name, dtype in (
            ("network_reorders", torch.bool),
            ("network_cell", torch.long),
            ("network_changed", torch.bool),
            ("network_cells_effective", torch.float32),
            ("network_own_share", torch.float32),
            ("players_own_share", torch.float32),
            ("network_redirected", torch.float32),
            ("network_headed_across", torch.float32),
            ("players_redirected", torch.float32),
            ("players_headed_across", torch.float32),
        )
    }
    sent = []
    for k in range(int(rank.max()) + 1):
        at = torch.nonzero(rank == k).flatten()
        for chunk in at.split(batch):
            moments = steps[chunk]
            players = group[chunk]
            standing = data.standing(moments) if k == 0 else own_target[players]
            headed = data.headed(moments) if k == 0 else own_headed[players]
            read = headed if model.headed else None
            inputs, on_map = data.inputs(moments), data.on_map(moments)
            when, plans, destinations = model(inputs, on_map, standing, headed=read)
            reorders = when > 0
            cell = plans.argmax(1)
            if draws is not None:
                cell = torch.multinomial(plans.exp(), 1, generator=draws).squeeze(1)
                _, _, destinations = model(inputs, on_map, standing, cell, headed=read)
            point = _cell_centres(cell)
            moved = (point - own_point[players]).norm(dim=1) > CHANGED_DISTANCE
            found["network_reorders"][chunk] = reorders
            found["network_cell"][chunk] = cell
            found["network_changed"][chunk] = reorders & moved & (k > 0)
            metal = data.class_metal[moments]
            army = general.army_shares(destinations.exp()[:, :, None], metal)[:, 0]
            found["network_cells_effective"][chunk] = 1 / (army**2).sum(1).clamp_min(1e-12)
            # weighed by the classes the player still had at the step's end, as its own share
            actual = data.destination_targets(moments)
            remaining = metal * (actual.sum(2) > 0)
            found["network_own_share"][chunk] = _own_cell_share(
                inputs, destinations.exp(), remaining
            )
            found["players_own_share"][chunk] = _own_cell_share(inputs, actual, remaining)
            present = data.class_metal[moments] > 0
            row, placed, cell_index = torch.nonzero(
                (destinations.exp() >= SENT_SHARE) & (reorders[:, None] & present)[:, :, None],
                as_tuple=True,
            )
            sent.append(
                {
                    "moment": moments[row],
                    "class_index": placed,
                    "cell": cell_index,
                    "share": destinations[row, placed, cell_index].exp(),
                }
            )
            # the network's orders send each class it has where its destinations say; the
            # classes it does not have are headed nowhere
            present_classes = data.class_metal[moments, :placed_classes] > 0
            ordered = destinations.exp() * present_classes[:, :, None]
            after = torch.where(reorders[:, None, None], ordered, headed)
            across = _across_cells(data, moments)
            placed_metal = data.class_metal[moments, :placed_classes]
            (
                found["network_redirected"][chunk],
                found["network_headed_across"][chunk],
            ) = _redirected_across(headed, after, placed_metal, across)
            # the player's orders count where the player gave new ones, as the network's do
            players_before = data.headed(moments)
            players_after = torch.where(
                data.reordered(moments)[:, None, None], actual, players_before
            )
            (
                found["players_redirected"][chunk],
                found["players_headed_across"][chunk],
            ) = _redirected_across(players_before, players_after, placed_metal, across)
            own_headed[players] = after
            own_target[players] = torch.where(reorders, cell, own_target[players])
            own_point[players] = torch.where(reorders[:, None], point, own_point[players])
    previous = data.previous[steps]
    point = data.answer_plan_point[steps]
    before = data.answer_plan_point[previous.clamp_min(0)]
    actual = data.destination_targets(steps)
    # the player's destinations are those of the units it still had at the step's end
    remaining = data.class_metal[steps] * (actual.sum(2) > 0)
    army = general.army_shares(actual[:, :, None], remaining)[:, 0]
    sent = {name: torch.cat([part[name] for part in sent]) for name in sent[0]}
    return {
        "moment": steps,
        **found,
        "reordered": data.reordered(steps),
        "changed": (previous >= 0) & ((point - before).norm(dim=1) > CHANGED_DISTANCE),
        "target_x": point[:, 0],
        "target_z": point[:, 1],
        "army_metal": data.class_metal[steps, : len(general.CLASSES)].sum(1),
        "minute": data.frame[steps].float() / (60 * general.SECOND),
        "players_cells_effective": 1 / (army**2).sum(1).clamp_min(1e-12),
        "second_share": data.answer_plan_shares[steps, 1],
    }, sent


def _across_cells(data, moments) -> torch.Tensor:
    """The map's cells on the enemy's side of the front for each of `moments`' players
    (moments x cells)."""
    static = data.static[data.player[moments]]
    front = static[:, general.STATIC.index("front")] > 0.5
    on_map = static[:, general.STATIC.index("on_map")] > 0
    return (front & on_map).flatten(1)


def _redirected_across(before, after, metal, across) -> tuple[torch.Tensor, torch.Tensor]:
    """The metal headed across the front by the orders `before` (steps x classes x cells
    of shares) that the orders `after` send elsewhere, and all the metal `before` heads
    across, each class weighed by its `metal`. A share sent to the same cell or a cell
    next to it is not redirected: a re-click a cell over is the same order."""
    side = general.SIDE
    pooled = functional.max_pool2d(
        after.reshape(-1, 1, side, side), 3, stride=1, padding=1
    ).reshape(after.shape)
    inside = across[:, None, :]
    moved = ((before - pooled).clamp_min(0) * inside).sum(2)
    headed = (before * inside).sum(2)
    return (moved * metal).sum(1), (headed * metal).sum(1)


def _redirect_rates(table: pl.DataFrame) -> dict:
    """The share of the metal headed across the front that new orders send elsewhere, a
    minute, the network's in its own play and the players', over all steps and over
    minutes 8 to 22, with a 95% interval over games."""
    rates = {}
    for window, rows in (
        ("all", table),
        ("minutes_8_22", table.filter(pl.col("minute").is_between(8, 22))),
    ):
        games = rows.group_by("match_id").agg(
            [
                (pl.col(f"{who}_redirected").sum() / pl.col(f"{who}_headed_across").sum()).alias(
                    who
                )
                for who in ("network", "players")
            ]
        )
        rates[window] = {
            who: _with_interval(games[who].fill_nan(None).drop_nulls().to_numpy() * STEPS_A_MINUTE)
            for who in ("network", "players")
        }
        ratio = games.select(pl.col("network") / pl.col("players"))["network"]
        rates[window]["network_over_players"] = _with_interval(
            ratio.fill_nan(None).drop_nulls().to_numpy()
        )
    return rates


def _with_interval(values: np.ndarray, draws: int = 2000) -> dict:
    """The mean of per-game `values` with a 95% interval from resampling the games."""
    if len(values) == 0:
        return {"mean": None, "low": None, "high": None, "games": 0}
    generator = np.random.default_rng(0)
    means = generator.choice(values, (draws, len(values))).mean(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "low": float(low),
        "high": float(high),
        "games": len(values),
    }


@torch.no_grad()
def _following_at_redirects(model, data, steps, batch=2048) -> pl.DataFrame:
    """At the players' steps that send at least half the army's metal elsewhere than its
    standing orders, how much of the destinations the network gives, teacher-forced on
    the player's standing orders and main target, overlaps the player's, against
    repeating the standing orders. Classes weigh by their metal at the step's end."""
    chosen = steps[data.reordered(steps) & (data.previous[steps] >= 0)]
    chosen = chosen[data.answer_plans[chosen, 0] >= 0]
    rows = []
    for moments in chosen.split(batch):
        actual = data.destination_targets(moments)
        before = data.headed(moments)
        weights = data.class_metal[moments, : actual.shape[1]] * (actual.sum(2) > 0)
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
        redirected = (weights * redirected_shares(before, actual)).sum(1)
        keep = redirected > 0.5
        if not keep.any():
            continue
        moments, actual, before, weights = (
            moments[keep],
            actual[keep],
            before[keep],
            weights[keep],
        )
        plan = data.answer_plans[moments, 0]
        _, _, destinations = model(
            data.inputs(moments),
            data.on_map(moments),
            data.standing(moments),
            plan,
            headed=_headed(model, data, moments),
        )
        network = (weights * torch.minimum(destinations.exp(), actual).sum(2)).sum(1)
        repeat = (weights * torch.minimum(before, actual).sum(2)).sum(1)
        rows.append({"moment": moments, "network": network, "repeat": repeat})
    if not rows:
        return pl.DataFrame({"match_id": [], "network": [], "repeat": []})
    joined = {name: torch.cat([part[name] for part in rows]).cpu().numpy() for name in rows[0]}
    return pl.DataFrame(
        {
            "match_id": data.match_id[joined["moment"]],
            "network": joined["network"],
            "repeat": joined["repeat"],
        }
    )


def _following_scores(following: pl.DataFrame) -> dict:
    games = following.group_by("match_id").agg(pl.col("network").mean(), pl.col("repeat").mean())
    return {
        "steps": len(following),
        "network": _with_interval(games["network"].to_numpy()),
        "repeat": _with_interval(games["repeat"].to_numpy()),
        "network_less_repeat": _with_interval((games["network"] - games["repeat"]).to_numpy()),
    }


#: The inputs that say where each placed class of the player's army stands.
OWN_CLASS_CHANNELS = tuple(
    general.CHANNELS.index("own_scouts" if name == "scout" else f"own_{name}")
    for name in general.PLACED_CLASSES
)


def _own_cell_share(inputs, shares, metal) -> torch.Tensor:
    """The share of the army's metal that `shares` (steps x classes x cells) leave on
    cells where each class already stands, each class weighed by its `metal`."""
    placed = shares.shape[1]
    stands = (inputs[:, list(OWN_CLASS_CHANNELS[:placed])] > 0).flatten(2)
    per_class = (shares * stands).sum(2) / shares.sum(2).clamp_min(1e-12)
    return (per_class * metal).sum(1) / metal.sum(1).clamp_min(1e-12)


def _moves_at_reorders(table: pl.DataFrame) -> dict:
    """The share of the reorders that moved the main target over `CHANGED_DISTANCE`
    from the one the army followed, the network's in its own play and the players'."""
    return {
        "network": float(table.filter("network_reorders")["network_changed"].mean()),
        "players": float(table.filter("reordered")["changed"].mean()),
    }


def _own_cell_shares(table: pl.DataFrame) -> dict:
    """The army's metal left where it stands at reorders, weighed by the army's metal."""

    def weighed(rows: pl.DataFrame, share: str) -> float:
        return float((rows[share] * rows["army_metal"]).sum() / rows["army_metal"].sum())

    return {
        "network": weighed(table.filter("network_reorders"), "network_own_share"),
        "players": weighed(table.filter("reordered"), "players_own_share"),
    }


def _cell_centres(cells: torch.Tensor) -> torch.Tensor:
    cells = cells.clamp_min(0)
    return torch.stack(
        [(cells % general.SIDE + 0.5) * general.CELL, (cells // general.SIDE + 0.5) * general.CELL],
        dim=1,
    ).float()


def _usual_targets(train: general.Packed) -> pl.DataFrame:
    """The training players' most frequent main target per map, start cell and minute."""
    start = train.static[:, general.STATIC.index("own_start")].argmax(1)
    chosen = ~np.isnan(train.answer_sent.astype(np.float32)) & (train.answer_plans[:, 0] >= 0)
    return (
        pl.DataFrame(
            {
                "map": train.moments["map"].to_numpy()[chosen],
                "start": start[train.player[chosen]],
                "minute": train.moments["frame"].to_numpy()[chosen] // (60 * general.SECOND),
                "usual_cell": train.answer_plans[chosen, 0].astype(np.int64),
            }
        )
        .group_by("map", "start", "minute", "usual_cell")
        .len()
        .sort("len", "usual_cell", descending=[True, False])
        .unique(["map", "start", "minute"], keep="first")
        .drop("len")
    )


def _baselines(data, steps, maps, usual, batch=4096) -> list[pl.Series]:
    """The cells of the simple guesses at each step: the largest and the second largest
    group of the army where it stands (3 x 3 cells), the enemy army or threat in sight
    nearest to the largest group, and the usual target at the start and minute."""
    standing = data.class_targets(steps)[:, : len(general.CLASSES), 0]
    army = general.army_shares(
        standing[:, :, None], data.class_metal[steps, : len(general.CLASSES)]
    )
    blocks = functional.avg_pool2d(
        army.view(-1, 1, general.SIDE, general.SIDE), 3, stride=1, padding=1
    ).view(-1, general.CELLS)
    # a block outside the map is no group, which a smaller map's padding would give
    blocks = blocks.masked_fill(~data.on_map(steps), -1)
    largest = blocks.argmax(1)
    centres = _cell_centres(torch.arange(general.CELLS, device=data.device))
    largest_point = centres[largest]
    gaps = (centres[None, :, :] - largest_point[:, None, :]).abs().amax(2)
    apart = blocks.masked_fill(gaps < 3 * general.CELL, -1)
    # no army apart from the largest group: no second group, which hits nothing
    second = torch.where(apart.amax(1) > 0, apart.argmax(1), general.NO_PLAN)
    enemy = torch.cat([_enemy_cells(data, chunk) for chunk in steps.split(batch)])
    distance = (centres[None] - largest_point[:, None]).norm(dim=2)
    nearest_enemy = torch.where(
        (enemy > 0).any(1), distance.masked_fill(enemy <= 0, float("inf")).argmin(1), largest
    )
    start = data.static[:, general.STATIC.index("own_start")].float().argmax(1)
    keys = pl.DataFrame(
        {
            "map": maps[steps.cpu().numpy()],
            "start": start[data.player[steps]].cpu().numpy(),
            "minute": (data.frame[steps] // (60 * general.SECOND)).cpu().numpy(),
        }
    ).join(usual, on=["map", "start", "minute"], how="left", maintain_order="left")
    # a start and minute no training player had: the largest group stands in
    usual_cell = np.where(
        keys["usual_cell"].is_null().to_numpy(),
        largest.cpu().numpy(),
        keys["usual_cell"].fill_null(0).to_numpy(),
    )
    return [
        pl.Series("largest_group", largest.cpu().numpy()),
        pl.Series("second_group", second.cpu().numpy()),
        pl.Series("nearest_enemy", nearest_enemy.cpu().numpy()),
        pl.Series("usual", usual_cell),
    ]


def _enemy_cells(data, moments) -> torch.Tensor:
    """The enemy army and the threats in sight by cell at `moments`."""
    inputs = data.inputs(moments).view(len(moments), len(general.CHANNELS), general.CELLS)
    return sum(
        inputs[:, general.CHANNELS.index(name)]
        for name in ("enemy_army", "event_threat", "event_ally_threat")
    )


def _target_scores(table: pl.DataFrame) -> dict:
    """At the steps where the player changed the main target: how often each guess lies
    within `HIT_DISTANCE` of it, with a 95% interval that resamples whole games."""
    changes = table.filter(pl.col("changed"))
    guesses = ("network_cell", "largest_group", "second_group", "nearest_enemy", "usual")
    hits = changes.select(
        "match_id",
        *[
            (
                (pl.col(name) >= 0)
                & (
                    (
                        ((pl.col(name) % general.SIDE + 0.5) * general.CELL - pl.col("target_x"))
                        ** 2
                        + ((pl.col(name) // general.SIDE + 0.5) * general.CELL - pl.col("target_z"))
                        ** 2
                    ).sqrt()
                    <= HIT_DISTANCE
                )
            ).alias(name)
            for name in guesses
        ],
    )
    # signed counts: the margin's draws subtract them
    # in game order, so that the seed alone fixes the draws
    per_game = (
        hits.group_by("match_id")
        .agg(pl.len().cast(pl.Int64), *[pl.col(name).sum().cast(pl.Int64) for name in guesses])
        .sort("match_id")
    )
    counts = per_game["len"].to_numpy()
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(per_game), (1000, len(per_game)))
    found = {"changes": int(counts.sum())}
    best_baseline = max(guesses[1:], key=lambda name: per_game[name].sum())
    for name in guesses:
        values = per_game[name].to_numpy()
        resampled = values[draws].sum(1) / counts[draws].sum(1)
        found[name] = {
            "hits": float(values.sum() / counts.sum()),
            "low": float(np.quantile(resampled, 0.025)),
            "high": float(np.quantile(resampled, 0.975)),
        }
    margin = (
        per_game["network_cell"].to_numpy()[draws].sum(1)
        - per_game[best_baseline].to_numpy()[draws].sum(1)
    ) / counts[draws].sum(1)
    found["best_baseline"] = best_baseline
    found["margin"] = {
        "points": 100 * (found["network_cell"]["hits"] - found[best_baseline]["hits"]),
        "low": 100 * float(np.quantile(margin, 0.025)),
        "high": 100 * float(np.quantile(margin, 0.975)),
    }
    return found


def _spread(table: pl.DataFrame) -> list[dict]:
    """The effective cells of the destinations at steps with new orders, players' and
    the network's, by army metal."""
    labels = [f"{low}-{high}" for low, high in itertools.pairwise(ARMY_BANDS)]
    labels.append(f">{ARMY_BANDS[-1]}")
    return (
        table.filter(pl.col("reordered"))
        .with_columns(band=pl.col("army_metal").cut(list(ARMY_BANDS[1:]), labels=labels))
        .group_by("band")
        .agg(
            pl.len().alias("steps"),
            pl.col("players_cells_effective").median().alias("players"),
            pl.col("network_cells_effective").median().alias("network"),
        )
        .sort("band")
        .with_columns(pl.col("band").cast(pl.String))
        .to_dicts()
    )


if __name__ == "__main__":
    main()
