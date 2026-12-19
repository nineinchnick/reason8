"""Export the network that decides the player's orders to the army
(`reason8.army.general.ArmyOrders`) for the bot's library.

    uv run python -m tools.export_army_orders shares OUT --run RUN --packed PACKED \\
        --games GAMES [--retreat FOLDER]

``shares`` writes it as the share network today's library plays (format
``reason8.army-general/3``, `tools.export_army_general`), to screen its main target and
destinations in games before the library plays its own answers. It is a screen, never
the shipped reading:

- the network's ``destinations``, averaged over its `TARGETS` likeliest main targets
  weighted by their probabilities, take the place of the shares 60 s ahead, in every
  horizon, so the library's matching places the units by them. The destinations at the
  single likeliest target alone hold the army where it stands: that target is often
  where it already is;
- the ``when`` answer is ignored: the library decides at its ticks and events, as it
  does for a share network;
- the ``tick`` channel's weights are zeroed. The network trained on steps, at which
  ``tick`` is always zero (``05_moments.sql``), and the library sets it at every tick.
  With its weights zeroed the network gives the answer it gives with ``tick`` at zero,
  whatever the library sets.

RUN is a run of ``tools.army_orders_train fit``; PACKED a pack with the held-out moments
of its training, which give the test vectors; GAMES the examples it was packed from,
whose ``unit_kinds.parquet`` are the classes and whose enemy starts give the rule of
starts.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from reason8 import paths
from reason8.army import general
from tools import army_general_train
from tools import export_army_general as shares_export

VECTOR_MOMENTS = 6
#: The main targets whose destinations are averaged: on held-out steps the eight likeliest
#: hold 93% of the target's probability.
TARGETS = 8


class DestinationsAsShares(nn.Module):
    """An `ArmyOrders` network's destinations averaged over its `TARGETS` likeliest main
    targets, weighted by their probabilities among them, in the layout of a share
    network's log-shares: batch x classes x later horizons x `general.CELLS`, the same
    destinations in every horizon."""

    def __init__(self, model: general.ArmyOrders) -> None:
        super().__init__()
        if model.standing:
            raise ValueError("A network that reads the standing orders' target has no share layout")
        if not model.target:
            raise ValueError("A network without a main target answer has no destinations at one")
        self.model = model
        self.placed_classes = model.placed_classes

    def forward_read(self, inputs: torch.Tensor, on_map: torch.Tensor) -> tuple[torch.Tensor, None]:
        features = self.model.read(inputs)
        _, plans = self.model.when_and_plan(features, on_map)
        likeliest = plans.topk(TARGETS, dim=1)
        weights = torch.softmax(likeliest.values, dim=1)
        shares = sum(
            weights[:, target, None, None]
            * self.model.destinations_at(features, likeliest.indices[:, target], on_map).exp()
            for target in range(TARGETS)
        )
        # summed as shares, not log-shares: a log-sum of cells off the map, minus infinity
        # in every term, is not a number in the exported graph
        destinations = torch.where(
            on_map[:, None, :],
            shares.clamp_min(torch.finfo(shares.dtype).tiny).log(),
            torch.tensor(float("-inf"), dtype=shares.dtype),
        )
        return destinations[:, :, None, :].repeat(1, 1, len(general.HORIZONS) - 1, 1), None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    shares = commands.add_parser("shares", help="as a share network, to screen its answers")
    shares.add_argument("out", type=Path, help="a new directory for the files")
    shares.add_argument("--run", type=Path, required=True)
    shares.add_argument("--packed", type=Path, required=True)
    shares.add_argument("--games", type=Path, required=True)
    shares.add_argument(
        "--retreat", type=Path, help="a general's folder whose learned retreat to carry over"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    export_shares(args.out, args.run, args.packed, args.games)
    if args.retreat:
        shares_export.carry_retreat(args.out, args.retreat)
    print(json.dumps(shares_export.check(args.out), indent=1))


def export_shares(out: Path, run: Path, packed: Path, games: Path) -> None:
    saved = torch.load(run / "model.pt", map_location="cpu")
    settings = saved["settings"]
    model = load_orders(saved)
    heldout = general.OnDevice(general.Packed.load(packed / "heldout"), torch.device("cpu"))
    if heldout.unit_classes_sha256 != settings["unit_classes_sha256"]:
        raise ValueError(f"{packed}: held-out unit classes differ from training")
    pack = json.loads((packed / "pack.json").read_text())
    starts = start_rule(games, pack)
    shares_export.write_tables(
        out,
        paths.data_dir() / "datasets",
        settings,
        unit_classes=games / "unit_kinds.parquet",
        start_spots=starts == "map_spots",
    )
    module = DestinationsAsShares(model).eval()
    moments = torch.linspace(0, heldout.size - 1, VECTOR_MOMENTS).long()
    cases = [
        {
            "inputs": heldout.inputs(moments[index : index + 2])
            .index_select(1, model.channel_index)
            .numpy(),
            "on_map": heldout.on_map(moments[index : index + 2]).numpy(),
        }
        for index in range(0, VECTOR_MOMENTS, 2)
    ]
    history = json.loads((run / "history.json").read_text())
    manifest = {
        **shares_export.base_manifest(
            model.placed_classes,
            model.channels,
            whole_games=True,
            starts=starts,
        ),
        "general": {
            **shares_export.write_network(out, module, cases),
            "source": {
                "name": f"{run.name}/model.pt",
                "sha256": shares_export.file_sha256(run / "model.pt"),
            },
            "screen": {
                "of": "army orders",
                "reading": f"destinations averaged over the {TARGETS} likeliest main targets",
                "ignored": ["when"],
                "zeroed_channels": ["tick"] if "tick" in model.channels else [],
            },
            "health": health(history),
        },
    }
    shares_export.write_manifest(out, manifest)


def load_orders(saved: dict) -> general.ArmyOrders:
    """The network of a checkpoint of `tools.army_orders_train`, with the ``tick``
    channel's weights zeroed: the network never saw it set."""
    settings = saved["settings"]
    model = general.ArmyOrders(
        settings["width"],
        settings["blocks"],
        placed_classes=settings["placed_classes"],
        channels=tuple(settings["channels"]),
        standing=settings["standing"],
        target=settings.get("target", True),
    )
    model.load_state_dict(saved["state"])
    zero_channel(model, "tick")
    return model.eval()


def zero_channel(model: general.ArmyOrders, name: str) -> None:
    if name not in model.channels:
        return
    with torch.no_grad():
        model.stem.weight[:, model.channels.index(name)] = 0


def start_rule(games: Path, pack: dict) -> str:
    """The rule of enemy starts of the examples in `games` that the pack's held-out games
    come from (`tools.army_general_train.start_rule`). The checkpoint records neither its
    pack nor its examples, so the pack is held to what the network trained on: steps of
    whole games, the held-out games all among the examples."""
    if not pack.get("steps") or not pack.get("whole_games"):
        raise ValueError("The pack is not made of steps of whole games, as orders networks train")
    folders = [games / "validation" / str(match) for match in pack["splits"]["heldout"]]
    missing = [folder.name for folder in folders if not folder.is_dir()]
    if not folders or missing:
        raise ValueError(f"{games}: lacks held-out games of the pack: {missing[:5]}")
    return army_general_train.start_rule(folders)


def health(history: dict) -> dict:
    passes = history["history"]
    return {
        # the channels are the manifest's
        "settings": {
            name: value for name, value in history["settings"].items() if name != "channels"
        },
        **{
            f"{split}_{answer}_by_pass": [round(entry[f"{split}_{answer}"], 4) for entry in passes]
            for split in ("train", "heldout")
            for answer in ("when", "plan", "destinations")
        },
    }


if __name__ == "__main__":
    main()
