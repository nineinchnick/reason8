"""Pack and train the army's general (`reason8.army.general`).

uv run python -m tools.army_general_train pack GAMES PACKED
uv run python -m tools.army_general_train fit PACKED RUN --width 32 --blocks 4 --epochs 8
uv run python -m tools.army_general_train fit PACKED RUN --without heading --births 0.5

``--without`` leaves groups of inputs out (`general.INPUT_GROUPS`, ``base`` for all of
them), so that one packing serves every comparison. ``--births`` trains the answer of
where new units are sent at birth too, with that weight in the loss.

``--bottleneck 48 --attention-layers 2 --dropout 0.1`` with ``--width 128 --blocks 8`` trains
a network of a quarter of the arithmetic of ``--width 128 --blocks 10`` alone, with the same
inputs and answers.

``RUN/history.json`` holds the command of ``fit`` that started the training and its commit,
without paths of the machine, for the provenance of the exported general
(`reason8.bot.provenance`).
"""

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import torch
import torch.nn.functional as F

from reason8 import paths
from reason8.army import general
from reason8.bot import provenance
from tools import army_general_data

#: Moments a check runs through the network at once: attention between the cells takes
#: more memory than the rest of the network, and a 16 GB GPU also holds the examples.
SCORED_AT_ONCE = 1024

#: The layers' settings of the dense networks trained before runs and checkpoints recorded them.
DENSE_LAYERS = {"bottleneck": 0, "attention_layers": 0, "attention_heads": 4, "dropout": 0.0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    packing = commands.add_parser("pack")
    packing.add_argument("games", type=Path)
    packing.add_argument("packed", type=Path)
    packing.add_argument(
        "--placed-classes",
        type=int,
        choices=(len(general.CLASSES), len(general.PLACED_CLASSES)),
        default=len(general.CLASSES),
    )
    packing.add_argument("--first", type=Path)
    packing.add_argument("--policy", type=Path, help="policy table supplying the metal spots")
    packing.add_argument(
        "--last-losing-minute",
        type=float,
        help="train on the moments of sides that did not win only up to this game minute",
    )
    fitting = commands.add_parser("fit")
    fitting.add_argument("packed", type=Path)
    fitting.add_argument("run", type=Path)
    fitting.add_argument("--width", type=int, default=32)
    fitting.add_argument("--blocks", type=int, default=4)
    fitting.add_argument(
        "--bottleneck",
        type=int,
        default=0,
        help="numbers a cell on which each block mixes neighbouring cells; 0: all of --width",
    )
    fitting.add_argument(
        "--attention-layers",
        type=int,
        default=0,
        help="layers of attention between the cells, spread over the --bottleneck blocks",
    )
    fitting.add_argument("--attention-heads", type=int, default=4)
    fitting.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="share of what each --bottleneck block and attention layer adds left out in training",
    )
    fitting.add_argument("--epochs", type=int, default=8)
    fitting.add_argument(
        "--steps", type=int, help="gradient steps in all, in place of --epochs passes"
    )
    fitting.add_argument("--checks", type=int, default=8, help="held-out checks with --steps")
    fitting.add_argument("--batch", type=int, default=1024)
    fitting.add_argument("--rate", type=float, default=2e-3)
    fitting.add_argument("--hide", type=float, default=0.5)
    fitting.add_argument(
        "--hide-heading",
        type=float,
        default=0.0,
        help="share of examples shown without where the player's army is heading",
    )
    fitting.add_argument(
        "--emd", type=float, default=0.0, help="weight of the earth mover's distance in the loss"
    )
    fitting.add_argument(
        "--home", type=float, default=0.0, help="share of examples shown with the army at home"
    )
    fitting.add_argument("--seed", type=int, default=0)
    fitting.add_argument(
        "--without",
        nargs="+",
        default=[],
        choices=(*general.INPUT_GROUPS, "base"),
        help="groups of inputs to leave out; base: all of them",
    )
    fitting.add_argument(
        "--births", type=float, default=0.0, help="weight of where units are sent at birth"
    )
    fitting.add_argument(
        "--pings", type=float, default=0.0, help="weight of learned team ping predictions"
    )
    fitting.add_argument(
        "--cpu-inputs",
        action="store_true",
        help="keep training split sparse cell inputs in CPU RAM instead of GPU VRAM",
    )
    fitting.add_argument(
        "--inputs-folder",
        type=Path,
        help="with --cpu-inputs, keep them on this folder's disk so that the system can drop "
        "them from RAM",
    )
    fitting.add_argument(
        "--late-share",
        type=float,
        help="also train on the winning side's moments after --last-minute, as this share "
        "of the examples",
    )
    fitting.add_argument(
        "--checkpoint",
        type=Path,
        help="save the training here after every check and go on from it when it exists",
    )
    fitting.add_argument(
        "--train-games", type=int, help="train on the first this many games of the packing"
    )
    fitting.add_argument(
        "--last-minute",
        type=float,
        default=18,
        help="train and check on moments up to this game minute; 0: all of them",
    )
    scoring = commands.add_parser("score")
    scoring.add_argument("packed", type=Path)
    scoring.add_argument("run", type=Path)
    scoring.add_argument("--splits", nargs="+", default=["heldout"])
    arguments = parser.parse_args(argv)
    if arguments.command == "pack":
        pack(
            arguments.games,
            arguments.packed,
            placed_classes=arguments.placed_classes,
            first=arguments.first,
            policy=arguments.policy,
            last_losing_minute=arguments.last_losing_minute,
        )
    elif arguments.command == "fit":
        options = sys.argv[1:] if argv is None else argv
        fit(arguments, ["python", "-m", "tools.army_general_train", *options])
    elif arguments.command == "score":
        score(arguments.packed, arguments.run, arguments.splits)


def pack(
    games: Path,
    packed: Path,
    *,
    placed_classes: int,
    first: Path | None,
    policy: Path | None = None,
    last_losing_minute: float | None = None,
) -> None:
    recipes = {steps: army_general_data.extraction_sha256(steps=steps) for steps in (False, True)}
    provenance = hashlib.sha256()
    stale = []
    hashes = set()
    windows = set()
    step_builds = set()

    def completed(split: str) -> list[int]:
        matches = []
        for directory in sorted((games / split).iterdir()):
            if not directory.is_dir():
                continue
            marker = directory / "done.json"
            if not marker.is_file():
                raise ValueError(f"{directory}: incomplete extraction")
            matches.append(int(marker.parent.name))
            metadata = json.loads(marker.read_text())
            provenance.update(f"{split}/{directory.name}".encode())
            provenance.update(metadata.get("inputs_sha256", "").encode())
            steps = metadata.get("steps", False)
            step_builds.add(steps)
            if (
                metadata.get("extraction_sha256") != recipes[steps]
                or not metadata.get("inputs_sha256")
                or metadata.get("outputs") != army_general_data.output_sizes(marker.parent)
            ):
                stale.append(marker)
            hashes.add(metadata.get("unit_classes_sha256", ""))
            windows.add(metadata.get("whole_games"))
        return sorted(matches)

    validation = completed("validation")
    splits = {"train": completed("train"), "heldout": validation}
    if first is not None:
        heldout = {int(path.stem) for path in (first / "validation").glob("*.steps")}
        if not heldout.issubset(validation):
            raise ValueError("Missing held-out games")
        splits["heldout"] = sorted(heldout)
        splits["validation"] = sorted(set(validation) - heldout)
    elif (packed / "validation").exists():
        raise ValueError(f"{packed} already has a validation split, use --first or a new directory")

    for name, matches in splits.items():
        if not matches:
            raise ValueError(f"No games for {name} in {games}")
    if len(hashes) != 1:
        raise ValueError(f"{games}: unit classes differ between games")
    if len(windows) != 1 or None in windows:
        raise ValueError(f"{games}: mixed or unknown extraction windows, rebuild the examples")
    if len(step_builds) != 1:
        raise ValueError(f"{games}: step and tick moments mixed, rebuild the examples")
    if set(splits["train"]).intersection(validation):
        raise ValueError(f"{games}: training and validation games overlap")
    if stale:
        raise ValueError(f"{stale[0]}: stale or incomplete examples, rebuild before packing")
    classes_hash = hashes.pop()
    if not classes_hash and placed_classes == len(general.PLACED_CLASSES):
        raise ValueError(
            f"{games}: rebuild examples with recorded unit classes before placing scouts"
        )

    policy = policy or paths.data_dir() / "datasets" / "policy_v2"
    spots = pl.read_parquet(policy / "metal_spots.parquet")
    manifest = packed / "pack.json"
    manifest.unlink(missing_ok=True)
    for name, matches in splits.items():
        source = "train" if name == "train" else "validation"
        started = time.monotonic()
        general.pack_to(
            packed / name,
            games / source,
            matches,
            spots,
            placed_classes=placed_classes,
            unit_classes_sha256=classes_hash,
            # held-out moments stay whole: the scores after the minute judge both sides
            last_losing_minute=last_losing_minute if name == "train" else None,
        )
        print(name, len(matches), "games", f"{time.monotonic() - started:.0f} s", flush=True)

    description = {
        "extraction_sha256": recipes[next(iter(step_builds))],
        "steps": next(iter(step_builds)),
        "examples_sha256": provenance.hexdigest(),
        "whole_games": windows.pop(),
        "unit_classes_sha256": classes_hash,
        "placed_classes": placed_classes,
        "last_losing_minute": last_losing_minute,
        "starts": start_rule(
            games / ("train" if name == "train" else "validation") / str(match)
            for name, matches in splits.items()
            for match in matches
        ),
        "splits": splits,
    }
    manifest.write_text(json.dumps(description, indent=2) + "\n")


def start_rule(folders) -> str:
    """Where the examples in the game `folders` place the enemy starts: ``map_spots``, the
    map's start spots on the other side, when every folder holds them
    (``enemy_starts.parquet``, which examples made before the rule lack), ``script``, the
    enemy teams' starts, when none does."""
    held = {(folder / "enemy_starts.parquet").is_file() for folder in folders}
    if held == {True}:
        return "map_spots"
    if held == {False}:
        return "script"
    raise ValueError("Examples of both rules of enemy starts, rebuild them")


def training_arguments(arguments) -> dict:
    """The arguments of `fit` that decide what it trains: all but where it keeps its
    checkpoint and its inputs in the host's memory, which a resumed job can change."""
    return {
        name: str(value) if isinstance(value, Path) else value
        for name, value in sorted(vars(arguments).items())
        if name not in ("checkpoint", "command", "cpu_inputs", "inputs_folder")
    }


def fit(arguments, command: Sequence[str] | None = None) -> None:
    # read as the training starts: the checkout can move on before it ends
    made_by = {
        # sanitized here: the host that exports the run has other folders
        "command": provenance.sanitize_command(command) if command else None,
        "code": provenance.code_version(),
    }
    if not math.isfinite(arguments.births) or arguments.births < 0:
        raise ValueError(f"--births must be finite and >= 0, got {arguments.births}")
    if not math.isfinite(arguments.pings) or arguments.pings < 0:
        raise ValueError(f"--pings must be finite and >= 0, got {arguments.pings}")
    if arguments.pings > 0 and not (arguments.hide < 1.0 and arguments.home < 1.0):
        raise ValueError(
            "--pings > 0 requires --hide < 1 and --home < 1 so unmasked examples exist"
        )
    if arguments.late_share and late_examples(arguments.late_share, arguments.batch) < 1:
        raise ValueError(
            f"--late-share {arguments.late_share} puts no example in a batch of {arguments.batch}"
        )
    if arguments.inputs_folder and not arguments.cpu_inputs:
        raise ValueError("--inputs-folder needs --cpu-inputs")
    layers = {name: getattr(arguments, name) for name in DENSE_LAYERS}
    general.check_layers(arguments.width, arguments.blocks, **layers)
    manifest = arguments.packed / "pack.json"
    if (
        not manifest.is_file()
        or json.loads(manifest.read_text()).get("extraction_sha256")
        != army_general_data.extraction_sha256()
    ):
        raise ValueError(f"{arguments.packed}: incomplete or obsolete pack, rebuild the examples")
    pack_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    torch.manual_seed(arguments.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sparse_device = torch.device("cpu") if arguments.cpu_inputs else None
    train = general.OnDevice(
        general.Packed.load(arguments.packed / "train"),
        device,
        sparse_device=sparse_device,
        sparse_folder=arguments.inputs_folder,
    )
    heldout = general.OnDevice(general.Packed.load(arguments.packed / "heldout"), device)
    placed_classes = train.class_metal.shape[1]
    if heldout.class_metal.shape[1] != placed_classes:
        raise ValueError("Training and held-out classes differ")
    if train.unit_classes_sha256 != heldout.unit_classes_sha256:
        raise ValueError("Training and held-out unit classes differ")
    if not train.unit_classes_sha256 and placed_classes == len(general.PLACED_CLASSES):
        raise ValueError("Repack scout training data with recorded unit classes")
    channels = input_channels(arguments.without)
    model = general.General(
        arguments.width,
        arguments.blocks,
        placed_classes=placed_classes,
        channels=channels,
        births=arguments.births > 0,
        pings=arguments.pings > 0,
        **layers,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.rate, weight_decay=1e-4)
    train_pool = train.within(arguments.last_minute)
    late_pool = None
    if arguments.late_share:
        late_pool = train.within(0, first_minute=arguments.last_minute)
        late_pool = late_pool[train.won[late_pool]]
    if arguments.train_games:
        first = train.of_first_games(arguments.train_games)
        train_pool = train_pool[first[train_pool]]
        late_pool = late_pool[first[late_pool]] if late_pool is not None else None
    if not len(train_pool):
        raise ValueError("No training moments in the selected games and time window")
    if late_pool is not None and not len(late_pool):
        raise ValueError("No winning side's moments after --last-minute to train on")
    heldout_pool = heldout.within(arguments.last_minute)
    per_pass = (len(train_pool) + arguments.batch - 1) // arguments.batch
    steps = arguments.steps or arguments.epochs * per_pass
    checks = arguments.checks if arguments.steps else arguments.epochs
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, arguments.rate, total_steps=steps)
    history = []
    first_check = 0
    resumed = []
    training = training_arguments(arguments)
    if arguments.checkpoint is not None and arguments.checkpoint.exists():
        saved = torch.load(arguments.checkpoint, map_location=device)
        saved_training = DENSE_LAYERS | saved.get("arguments", {})
        if saved_training != training:
            raise ValueError(
                f"{arguments.checkpoint} is of a training with other arguments: "
                f"{saved_training}, not {training}"
            )
        if (
            not train.unit_classes_sha256
            or saved.get("unit_classes_sha256") != train.unit_classes_sha256
        ):
            raise ValueError(
                f"{arguments.checkpoint}: checkpoint unit classes differ or are unknown"
            )
        if saved.get("pack_sha256") != pack_hash:
            raise ValueError(f"{arguments.checkpoint}: packed examples changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        history, first_check = saved["history"], saved["checks"]
        # not this command, which did not train what is in the checkpoint; older ones do not
        # say which did
        made_by = saved.get("made_by", {})
        resumed = [*saved.get("resumed", []), first_check]
        # the batches after a resume are drawn anew: same distribution, not the same order
        torch.manual_seed(arguments.seed * 1000 + first_check)
    batches = (
        _batches(train_pool, arguments.batch)
        if late_pool is None
        else _mixed_batches(train_pool, late_pool, arguments.late_share, arguments.batch)
    )
    for check in range(first_check, checks):
        started = time.monotonic()
        model.train()
        total, count, ping_batches = 0.0, 0, 0
        for _ in range(steps * (check + 1) // checks - steps * check // checks):
            moments = next(batches)
            hidden = torch.rand(len(moments), device=device) < arguments.hide
            home = torch.rand(len(moments), device=device) < arguments.home
            unheaded = torch.rand(len(moments), device=device) < arguments.hide_heading
            if arguments.pings > 0 and ((~hidden) & (~home)).any():
                ping_batches += 1
            loss = _loss(
                model,
                train,
                moments,
                hidden,
                home,
                arguments.emd,
                arguments.births,
                arguments.pings,
                unheaded=unheaded,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            weight = int((train.class_metal[moments] > 0).sum().item())
            total += loss.item() * weight
            count += weight
        if arguments.pings > 0 and ping_batches == 0:
            raise RuntimeError("No unmasked (~hidden & ~home) examples trained the ping heads")
        model.eval()
        record = {
            "epoch": check + 1,
            "steps": steps * (check + 1) // checks,
            "passes": steps * (check + 1) / checks / per_pass,
            "train": total / count,
            **{
                f"heldout_{name}": _mean_loss(model, heldout, hide, heldout_pool)
                for name, hide in (("visible", False), ("hidden", True))
            },
            **{
                f"train_{name}": _mean_loss(model, train, hide, train_pool, limit=len(heldout_pool))
                for name, hide in (("visible", False), ("hidden", True))
            },
            **_sample_distances(model, heldout, heldout_pool),
            **(
                {
                    "train_ping_bce": _mean_ping_loss(
                        model, train, train_pool, limit=len(heldout_pool)
                    ),
                    "heldout_ping_bce": _mean_ping_loss(model, heldout, heldout_pool),
                }
                if arguments.pings > 0
                else {}
            ),
            "seconds": time.monotonic() - started,
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if arguments.checkpoint is not None:
            state = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "history": history,
                "checks": check + 1,
                "resumed": resumed,
                "made_by": made_by,
                "arguments": training,
                "unit_classes_sha256": train.unit_classes_sha256,
                "pack_sha256": pack_hash,
            }
            torch.save(state, arguments.checkpoint.with_suffix(".tmp"))
            arguments.checkpoint.with_suffix(".tmp").replace(arguments.checkpoint)
    arguments.run.mkdir(parents=True, exist_ok=True)
    settings = {
        "placed_classes": placed_classes,
        "pack_sha256": pack_hash,
        # packs made before the record have none: their examples read the script's starts
        "starts": json.loads(manifest.read_text()).get("starts"),
        "unit_classes_sha256": train.unit_classes_sha256,
        "width": arguments.width,
        "blocks": arguments.blocks,
        **layers,
        "epochs": arguments.epochs,
        "steps": steps,
        "batch": arguments.batch,
        "rate": arguments.rate,
        "hide": arguments.hide,
        "hide_heading": arguments.hide_heading,
        "home": arguments.home,
        "emd": arguments.emd,
        "seed": arguments.seed,
        "without": arguments.without,
        "channels": list(channels),
        "births": arguments.births,
        "pings": arguments.pings,
        "last_minute": arguments.last_minute,
        "train_games": arguments.train_games,
        "late_share": arguments.late_share,
        "late_moments": 0 if late_pool is None else len(late_pool),
        "parameters": sum(p.numel() for p in model.parameters()),
        "resumed_at_checks": resumed,
        "train_moments": len(train_pool),
        "heldout_moments": len(heldout_pool),
    }
    torch.save({"settings": settings, "state": model.state_dict()}, arguments.run / "model.pt")
    record = {**made_by, "settings": settings, "history": history}
    (arguments.run / "history.json").write_text(json.dumps(record, indent=2) + "\n")


def input_channels(without):
    """The inputs a network reads when the groups `without` are left out."""
    if "base" in without:
        return general.BASE_CHANNELS
    left_out = {name for group in without for name in general.INPUT_GROUPS[group]}
    return tuple(name for name in general.CHANNELS if name not in left_out)


def load_model(run, device):
    saved = torch.load(run / "model.pt", map_location="cpu")
    settings = saved["settings"]
    model = general.General(
        settings["width"],
        settings["blocks"],
        placed_classes=settings.get("placed_classes", len(general.CLASSES)),
        channels=tuple(settings.get("channels", general.CHANNELS)),
        births=settings.get("births", 0) > 0,
        pings=settings.get("pings", 0) > 0,
        **{name: settings.get(name, dense) for name, dense in DENSE_LAYERS.items()},
    )
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), settings


def _batches(pool, batch):
    """Batches of the moments `pool`, pass after pass, each pass in a new order."""
    while True:
        order = pool[torch.randperm(len(pool), device=pool.device)]
        for begin in range(0, len(pool), batch):
            yield order[begin : begin + batch]


def _loss(
    model,
    data,
    moments,
    hidden,
    home=None,
    emd=0.0,
    births=0.0,
    pings=0.0,
    *,
    unheaded=None,
):
    """Cross-entropy of each class's predicted shares against where its metal stood,
    summed over the horizons, averaged over the classes the player had at the moments;
    with `emd`, that weight of the earth mover's distance (in cells) instead. Each class
    counts the same, so that the small ones are learned too. With `births`, that weight
    of the cross-entropy of where each class's new units are sent, averaged over the
    classes born in the minute after the moments. With `pings`, that weight of the
    per-cell binary cross-entropy of `PING_KINDS` summed over heads on unmasked
    (`~hidden & ~home`) moments. Where `unheaded`, the example is shown without where
    the player's army is heading."""
    inputs = data.inputs(moments, hidden, home)
    if unheaded is not None:
        # the player's queues are a hint the network must not lean on: without them in
        # part of the examples it learns to place the army from the rest as well
        inputs[:, general.CHANNELS.index("own_heading")] *= (~unheaded)[:, None, None]
    on_map = data.on_map(moments)
    predicted, sent, ping_logits = model.forward_all(inputs, on_map)
    loss = _placement_loss(data, moments, predicted, emd)
    if births > 0:
        born = data.birth_metal[moments] > 0
        if born.any():
            actual = data.birth_targets(moments)[born]
            loss = loss + births * -(actual * sent[born].clamp_min(-1e4)).sum(1).mean()
    if pings > 0:
        clean = torch.ones(len(moments), dtype=torch.bool, device=on_map.device)
        if hidden is not None:
            clean &= ~hidden
        if home is not None:
            clean &= ~home
        if clean.any():
            targets = data.ping_targets(moments[clean])
            bce = F.binary_cross_entropy_with_logits(ping_logits[clean], targets, reduction="none")
            mask = on_map[clean][:, None, :].float()
            per_head = (bce * mask).sum(dim=(0, 2)) / mask.sum(dim=(0, 2)).clamp_min(1.0)
            loss = loss + pings * per_head.sum()
    return loss


@torch.no_grad()
def _mean_ping_loss(model, data, pool, limit=None, batch=SCORED_AT_ONCE):
    moments = pool
    if limit is not None and limit < len(pool):
        generator = torch.Generator(device="cpu").manual_seed(0)
        moments = pool[torch.randperm(len(pool), generator=generator)[:limit].to(data.device)]
    total = torch.zeros(len(general.PING_KINDS), dtype=torch.float64, device=data.device)
    cells = 0.0
    for begin in range(0, len(moments), batch):
        chunk = moments[begin : begin + batch]
        hidden = torch.zeros(len(chunk), dtype=torch.bool, device=data.device)
        on_map = data.on_map(chunk)
        _, _, ping_logits = model.forward_all(data.inputs(chunk, hidden), on_map)
        targets = data.ping_targets(chunk)
        bce = F.binary_cross_entropy_with_logits(ping_logits, targets, reduction="none")
        mask = on_map[:, None, :].float()
        total += (bce * mask).sum(dim=(0, 2)).double()
        cells += float(mask.sum().item())
    per = (total / max(cells, 1.0)).tolist()
    return {name: value for name, value in zip(general.PING_KINDS, per, strict=True)}


def _placement_loss(data, moments, predicted, emd):
    present = data.class_metal[moments] > 0
    predicted = predicted[present]
    actual = data.class_targets(moments)[:, :, 1:][present]
    cross_entropy = -(actual * predicted.clamp_min(-1e4)).sum(2).sum(1).mean()
    if emd == 0:
        return cross_entropy
    shares = predicted.exp().flatten(0, 1)
    potentials = general.transport_potentials(
        shares, actual.flatten(0, 1), _distances_on(data.device)
    )
    moved = (potentials * shares).sum(1).view(len(predicted), -1).sum(1).mean() / general.CELL
    return (1 - emd) * cross_entropy + emd * moved


_DISTANCES = {}


def _distances_on(device):
    if device not in _DISTANCES:
        _DISTANCES[device] = general.cell_distances(device)
    return _DISTANCES[device]


def late_examples(late_share: float | None, batch: int) -> int:
    """How many moments after ``--last-minute`` each batch holds."""
    return round(batch * (late_share or 0))


def _mixed_batches(pool, late_pool, late_share, batch):
    """Batches of `pool` and `late_pool`, the late moments as `late_share` of each batch,
    each drawn at random."""
    late = late_examples(late_share, batch)
    while True:
        early = pool[torch.randint(len(pool), (batch - late,), device=pool.device)]
        chosen = late_pool[torch.randint(len(late_pool), (late,), device=pool.device)]
        yield torch.cat([early, chosen])


@torch.no_grad()
def _mean_loss(model, data, hide, pool, limit=None, batch=SCORED_AT_ONCE):
    moments = pool
    if limit is not None and limit < len(pool):
        generator = torch.Generator(device="cpu").manual_seed(0)
        moments = pool[torch.randperm(len(pool), generator=generator)[:limit].to(data.device)]
    total, count = 0.0, 0
    for begin in range(0, len(moments), batch):
        chunk = moments[begin : begin + batch]
        hidden = torch.full((len(chunk),), hide, device=data.device)
        weight = int((data.class_metal[chunk] > 0).sum().item())
        total += _loss(model, data, chunk, hidden).item() * weight
        count += weight
    return total / count


@torch.no_grad()
def score(packed: Path, run: Path, splits: list[str]) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, settings = load_model(run, device)
    scores = {}
    for split in splits:
        data = general.OnDevice(general.Packed.load(packed / split), device)
        if data.unit_classes_sha256 != settings.get("unit_classes_sha256", ""):
            raise ValueError(f"{split}: unit classes differ from training")
        scores[split] = _score_split(model, data)
        print(json.dumps({split: scores[split]}), flush=True)
    (run / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")


def _score_split(model, data, pool=None):
    if data.class_metal.shape[1] != model.placed_classes:
        raise ValueError("Packed classes differ from the network")
    if pool is None:
        pool = torch.arange(data.size, device=data.device)
    distances = _distances_on(data.device)
    names = ("army", *general.PLACED_CLASSES[: model.placed_classes])
    totals = {name: torch.zeros(3, dtype=torch.float64, device=data.device) for name in names}
    for moments in pool.split(1024):
        metal = data.class_metal[moments]
        targets = data.class_targets(moments)
        predicted = model(data.inputs(moments), data.on_map(moments))[:, :, 1].exp()
        army = general.army_shares(targets, metal)
        forecast = general.army_shares(predicted, metal)
        totals["army"] += _moved_distances(army, forecast, distances)
        for index, name in enumerate(names[1:]):
            totals[name] += _moved_distances(targets[:, index], predicted[:, index], distances)
    scores = {}
    for name, total in totals.items():
        count, stay, visible = total.tolist()
        if count:
            scores[name] = {
                "moments": int(count),
                "stay": stay / count,
                "visible": visible / count,
                "visible_vs_stay": 1 - visible / stay,
            }
    return scores


def _moved_distances(targets, predicted, distances):
    current, later = targets[:, 0], targets[:, 2]
    moved = 0.5 * (later - current).abs().sum(1) > general.MOVED
    if not moved.any():
        return torch.zeros(3, device=targets.device)
    stay = general.earth_movers(current[moved], later[moved], distances)
    visible = general.earth_movers(predicted[moved], later[moved], distances)
    return torch.stack((moved.sum(), stay.double().sum(), visible.double().sum()))


@torch.no_grad()
def _sample_distances(model, data, pool, size=4096):
    """The 60 s earth mover's distance of the network and of "stay" on a fixed sample
    of held-out moments where the army moved: of the whole army, and of each class on
    those of the sample where it moved."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    moments = pool[torch.randperm(len(pool), generator=generator)[: size * 2].to(data.device)]
    targets = data.army_targets(moments)
    moved = 0.5 * (targets[:, 2] - targets[:, 0]).abs().sum(1) > general.MOVED
    moments = moments[moved][:size]
    predicted = torch.cat(
        [
            model(data.inputs(chunk, torch.zeros_like(chunk, dtype=torch.bool)), data.on_map(chunk))
            for chunk in moments.split(SCORED_AT_ONCE)
        ]
    ).exp()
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
    for index, name in enumerate(general.PLACED_CLASSES[: model.placed_classes]):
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
