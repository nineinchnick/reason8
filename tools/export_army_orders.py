"""Export the network that decides the player's orders to the army
(`reason8.army.general.ArmyOrders`) for the bot's library, with test vectors.

    uv run python -m tools.export_army_orders OUT --run RUN --packed PACKED \\
        --games GAMES [--retreat FOLDER]

RUN is a run of ``tools.army_orders_train fit``; PACKED a pack with the held-out moments
of its training, which give the test vectors; GAMES the examples it was packed from,
whose ``unit_kinds.parquet`` are the classes and whose enemy starts give the rule of
starts. OUT gets, format ``reason8.army-general/4`` (docs/reference/army-general-file.md):

- ``orders_body.onnx``: ``inputs`` (batch x channels x 12 x 12, the channels the
  manifest names, then, with ``"headed": true``, one plane per class of the shares of its
  metal per cell where the player's orders send it, `general.OnDevice.headed`) and
  ``on_map`` (batch x 144) in; ``when`` (batch, the logit that the
  player gives the army new orders now), ``plan`` (batch x 144, the main target's
  log-probability per cell) and ``features`` (batch x width x 12 x 12) out. The player
  runs it at every step;
- ``orders_destinations.onnx``: ``features``, ``plan_cell`` (batch, the main target's
  cell the player chose) and ``on_map`` in; ``destinations`` (batch x classes x 144, each
  class's log-share per cell) out. The player runs it only when it reorders, at the
  target it chose, which need not be the plan's first choice;
- ``unit_classes.json`` and ``maps.json``, as in format 3 (`tools.export_army_general`);
- ``vectors.json``: held-out moments' inputs and the answers PyTorch gives for them. The
  destinations come at the plan's first choice and at the likeliest cell at least
  `DISTANT_TARGET` map units from it, so a library that ignores ``plan_cell`` fails;
- ``manifest.json``: the files with their SHA-256, the classes and the channels in order,
  the settings of the moments and the inputs, ``"answers": "orders"`` and how the
  network trained.

The ``tick`` channel's weights are zeroed: the network trained on steps, at which
``tick`` is always zero (``05_moments.sql``), so with its weights zeroed it gives the
answers it trained for whatever a library sets there.

`write_synthetic` writes the same files for a small random network to
``tests/models/army_orders``, which every build of the library checks.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reason8 import paths
from reason8.army import general
from reason8.army.general_data import STEP_FRAMES
from tools import army_general_train
from tools import export_army_general as shares_export

FORMAT = "reason8.army-general/4"
SYNTHETIC = Path(__file__).resolve().parents[1] / "tests" / "models" / "army_orders"
BODY = {
    "file": "orders_body.onnx",
    "inputs": ["inputs", "on_map"],
    "outputs": ["when", "plan", "features"],
}
DESTINATIONS = {
    "file": "orders_destinations.onnx",
    "inputs": ["features", "plan_cell", "on_map"],
    "outputs": ["destinations"],
}
#: The second main target of the vectors lies this far from the plan's first choice or
#: more: the distance at which the missions contract counts a target change.
DISTANT_TARGET = 1500
VECTOR_MOMENTS = 6


class Body(nn.Module):
    def __init__(self, model: general.ArmyOrders) -> None:
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor, on_map: torch.Tensor):
        features = self.model.read(inputs)
        when, plan = self.model.when_and_plan(features, on_map)
        return when, plan, features


class Destinations(nn.Module):
    def __init__(self, model: general.ArmyOrders) -> None:
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor, plan_cell: torch.Tensor, on_map: torch.Tensor):
        return self.model.destinations_at(features, plan_cell, on_map)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="a new directory for the files")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--games", type=Path, required=True)
    parser.add_argument(
        "--retreat", type=Path, help="a general's folder whose learned retreat to carry over"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    export(args.out, args.run, args.packed, args.games)
    if args.retreat:
        shares_export.carry_retreat(args.out, args.retreat)
    print(json.dumps(check(args.out), indent=1))


def export(out: Path, run: Path, packed: Path, games: Path) -> None:
    saved = torch.load(run / "model.pt", map_location="cpu")
    settings = saved["settings"]
    model = load_orders(saved)
    heldout = general.OnDevice(general.Packed.load(packed / "heldout"), torch.device("cpu"))
    if heldout.unit_classes_sha256 != settings["unit_classes_sha256"]:
        raise ValueError(f"{packed}: held-out unit classes differ from training")
    pack = json.loads((packed / "pack.json").read_text())
    starts = start_rule(games, pack)
    layout = base_manifest(model, starts=starts)
    shares_export.write_tables(
        out,
        paths.data_dir() / "datasets",
        settings,
        unit_classes=games / "unit_kinds.parquet",
        start_spots=starts == "map_spots",
    )
    moments = vector_moments(heldout, model.headed)
    cases = [
        {
            "inputs": body_inputs(model, heldout, moments[index : index + 2]).numpy(),
            "on_map": heldout.on_map(moments[index : index + 2]).numpy(),
        }
        for index in range(0, VECTOR_MOMENTS, 2)
    ]
    history = json.loads((run / "history.json").read_text())
    write_networks(out, model, cases)
    manifest = {
        **layout,
        "training": {
            "source": {
                "name": f"{run.name}/model.pt",
                "sha256": shares_export.file_sha256(run / "model.pt"),
            },
            "health": health(history),
        },
    }
    write_manifest(out, manifest)


def vector_moments(heldout: general.OnDevice, headed: bool) -> torch.Tensor:
    """`VECTOR_MOMENTS` held-out moments spread over the split; for a network that reads
    where the army is headed, steps with a step before them, whose army is headed
    somewhere."""
    pool = torch.arange(heldout.size)
    if headed:
        pool = pool[heldout.previous[pool] >= 0]
    return pool[torch.linspace(0, len(pool) - 1, VECTOR_MOMENTS).long()]


def body_inputs(
    model: general.ArmyOrders, data: general.OnDevice, moments: torch.Tensor
) -> torch.Tensor:
    """The body's ``inputs`` at `moments`: the channels the network reads, and, for one
    that reads where the army is headed, a plane per class after them."""
    inputs = data.inputs(moments).index_select(1, model.channel_index)
    if not model.headed:
        return inputs
    headed = data.headed(moments)[:, : model.placed_classes]
    return torch.cat([inputs, headed.reshape(len(moments), -1, general.SIDE, general.SIDE)], 1)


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
        headed=settings.get("headed", False),
    )
    model.load_state_dict(saved["state"])
    zero_channel(model, "tick")
    return model.eval()


def zero_channel(model: general.ArmyOrders, name: str) -> None:
    if name not in model.channels:
        return
    with torch.no_grad():
        model.stem.weight[:, model.channels.index(name)] = 0


def base_manifest(model: general.ArmyOrders, *, starts: str | None = None) -> dict:
    """Format 3's layout of the classes, channels and settings, without the horizons of
    a share network, and the two networks in their place."""
    if model.standing:
        raise ValueError("A network that reads the standing orders' target needs more inputs")
    if not model.target:
        raise ValueError("A network without a main target answer has no destinations at one")
    layout = shares_export.base_manifest(
        model.placed_classes, model.channels, whole_games=True, starts=starts
    )
    del layout["horizons"], layout["played_horizon"]
    return {
        **layout,
        # the player reads the state and runs the body at every step, as training's steps
        "settings": {**layout["settings"], "step_frames": STEP_FRAMES},
        "format": FORMAT,
        "answers": "orders",
        "headed": model.headed,
        "zeroed_channels": ["tick"] if "tick" in model.channels else [],
        "networks": {"body": dict(BODY), "destinations": dict(DESTINATIONS)},
    }


def write_networks(directory: Path, model: general.ArmyOrders, cases: list[dict]) -> None:
    body, destinations = Body(model).eval(), Destinations(model).eval()
    first = cases[0]
    with torch.no_grad():
        _, _, features = body(*(torch.from_numpy(first[name]) for name in BODY["inputs"]))
    shares_export.export_onnx(
        body,
        (torch.from_numpy(first["inputs"]), torch.from_numpy(first["on_map"])),
        directory / BODY["file"],
        BODY["inputs"],
        BODY["outputs"],
        {"inputs": {0: "batch"}, "on_map": {0: "batch"}},
    )
    shares_export.export_onnx(
        destinations,
        (features, torch.zeros(len(features), dtype=torch.long), torch.from_numpy(first["on_map"])),
        directory / DESTINATIONS["file"],
        DESTINATIONS["inputs"],
        DESTINATIONS["outputs"],
        {"features": {0: "batch"}, "plan_cell": {0: "batch"}, "on_map": {0: "batch"}},
    )
    vectors = {"body": [], "destinations": []}
    for case in cases:
        on_map = torch.from_numpy(case["on_map"])
        with torch.no_grad():
            when, plan, features = body(torch.from_numpy(case["inputs"]), on_map)
        validate_plan(plan.numpy(), case["on_map"])
        vectors["body"].append(
            {
                "inputs": shares_export.as_tensor(case["inputs"].astype(np.float32)),
                "on_map": shares_export.as_tensor(case["on_map"]),
                "when": shares_export.as_tensor(when.numpy()),
                "plan": shares_export.as_tensor(written(plan.numpy())),
                "features": shares_export.as_tensor(features.numpy()),
            }
        )
        first_choice = plan.argmax(1)
        for reading, cell in (
            ("first_choice", first_choice),
            ("distant", distant_targets(plan, first_choice)),
        ):
            with torch.no_grad():
                answer = destinations(features, cell, on_map).numpy()
            validate_destinations(answer, case["on_map"])
            vectors["destinations"].append(
                {
                    "reading": reading,
                    "features": shares_export.as_tensor(features.numpy()),
                    "plan_cell": shares_export.as_tensor(cell.numpy().astype(np.int64)),
                    "on_map": shares_export.as_tensor(case["on_map"]),
                    "destinations": shares_export.as_tensor(written(answer)),
                }
            )
    (directory / "vectors.json").write_text(json.dumps(vectors, separators=(",", ":")) + "\n")


def distant_targets(plan: torch.Tensor, first_choice: torch.Tensor) -> torch.Tensor:
    """Each row's likeliest cell on the map whose centre lies at least `DISTANT_TARGET` map
    units from the centre of its first choice."""
    apart = general.cell_distances(plan.device)[first_choice] >= DISTANT_TARGET
    candidates = plan.masked_fill(~apart, float("-inf"))
    if not torch.isfinite(candidates.amax(1)).all():
        raise ValueError(f"A vector's map has no cell {DISTANT_TARGET} from the first choice")
    return candidates.argmax(1)


def written(log_probabilities: np.ndarray) -> np.ndarray:
    # cells off the map are -inf, which JSON cannot hold: written as missing
    return np.where(np.isfinite(log_probabilities), log_probabilities, np.nan)


def write_manifest(directory: Path, manifest: dict) -> None:
    for network in manifest["networks"].values():
        network["sha256"] = shares_export.file_sha256(directory / network["file"])
    for key, name in (("unit_classes", "unit_classes.json"), ("maps", "maps.json")):
        manifest[key] = {"file": name, "sha256": shares_export.file_sha256(directory / name)}
    manifest["vectors"] = {
        "file": "vectors.json",
        "sha256": shares_export.file_sha256(directory / "vectors.json"),
        "tolerance": shares_export.TOLERANCE,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


def check(directory: Path) -> dict:
    """Recompute every vector from the files alone, with ONNX's reference evaluator. Raises
    when one differs, or when the destinations at the two targets of a moment are too
    alike to tell a library that ignores ``plan_cell``."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("format") != FORMAT or manifest.get("answers") != "orders":
        raise ValueError(f"{directory}: not an army orders export of format {FORMAT}")
    networks = manifest["networks"]
    for name, contract in (("body", BODY), ("destinations", DESTINATIONS)):
        declared = {key: networks[name][key] for key in ("inputs", "outputs")}
        if declared != {key: contract[key] for key in ("inputs", "outputs")}:
            raise ValueError(f"orders: the {name} network's inputs or outputs are not {FORMAT}'s")
    if manifest["vectors"]["tolerance"] != shares_export.TOLERANCE:
        raise ValueError(f"orders: the vectors' tolerance is not {shares_export.TOLERANCE}")
    for entry in [
        *networks.values(),
        manifest["unit_classes"],
        manifest["maps"],
        manifest["vectors"],
    ]:
        if shares_export.file_sha256(directory / entry["file"]) != entry["sha256"]:
            raise ValueError(f"{entry['file']}: SHA-256 differs from the manifest")
    classes = tuple(manifest["classes"])
    if classes != general.PLACED_CLASSES[: len(classes)]:
        raise ValueError("orders: classes are not the placed classes in order")
    vectors = json.loads((directory / "vectors.json").read_text())
    if len(vectors["destinations"]) != 2 * len(vectors["body"]):
        raise ValueError("orders: destination vectors are not two per moment of the body's")
    body = shares_export.evaluator(directory / networks["body"]["file"])
    destinations = shares_export.evaluator(directory / networks["destinations"]["file"])
    worst = {"when": 0.0, "plan": 0.0, "features": 0.0, "destinations": 0.0}
    for index, case in enumerate(vectors["body"]):
        on_map = shares_export.tensor(case["on_map"])
        expected = {name: shares_export.tensor(case[name]) for name in BODY["outputs"]}
        answers = dict(
            zip(
                BODY["outputs"],
                body.run(None, {"inputs": shares_export.tensor(case["inputs"]), "on_map": on_map}),
                strict=True,
            )
        )
        validate_plan(answers["plan"], on_map)
        validate_written(expected["plan"], on_map, "plan")
        for name in ("when", "features"):
            worst[name] = max(worst[name], compared(answers[name], expected[name], name))
        worst["plan"] = max(
            worst["plan"], compared(answers["plan"][on_map], expected["plan"][on_map], "plan")
        )
        plan = torch.from_numpy(np.where(on_map, expected["plan"], -np.inf))
        first_choice = plan.argmax(1)
        targets = {"first_choice": first_choice, "distant": distant_targets(plan, first_choice)}
        at = {}
        for reading, pair in zip(
            targets, vectors["destinations"][2 * index : 2 * index + 2], strict=True
        ):
            if pair["reading"] != reading:
                raise ValueError("orders: destination vectors are not pairs of the two targets")
            if not np.array_equal(
                shares_export.tensor(pair["plan_cell"]), targets[reading].numpy()
            ):
                raise ValueError(f"orders: the {reading} target is not the body plan's")
            if not (
                np.array_equal(shares_export.tensor(pair["on_map"]), on_map)
                and np.array_equal(shares_export.tensor(pair["features"]), expected["features"])
            ):
                raise ValueError("orders: destination vectors are not of their body's moment")
            (answer,) = destinations.run(
                None, {name: shares_export.tensor(pair[name]) for name in DESTINATIONS["inputs"]}
            )
            if answer.shape[1] != len(classes):
                raise ValueError("orders: classes do not match the destinations")
            mask = validate_destinations(answer, on_map)
            at[reading] = shares_export.tensor(pair["destinations"])
            validate_written(at[reading], on_map[:, None, :], "destinations")
            worst["destinations"] = max(
                worst["destinations"],
                compared(answer[mask], at[reading][mask], "destinations"),
            )
        for row, row_on_map in enumerate(on_map):
            apart = shares_export.difference(
                at["distant"][row][:, row_on_map], at["first_choice"][row][:, row_on_map]
            )
            if apart <= 10 * shares_export.TOLERANCE:
                raise ValueError("orders: the destinations at two targets cannot tell them apart")
    return {name: shares_export.require(value, name) for name, value in worst.items()}


def compared(answer: np.ndarray, expected: np.ndarray, name: str) -> float:
    # a missing value would make the difference NaN, which `max` passes over
    if not (np.isfinite(answer).all() and np.isfinite(expected).all()):
        raise ValueError(f"orders: {name} has a missing or non-finite value")
    return shares_export.difference(answer, expected)


def validate_written(expected: np.ndarray, on_map: np.ndarray, name: str) -> None:
    """Written vectors hold every cell on the map and leave every cell off it missing."""
    mask = np.broadcast_to(on_map, expected.shape)
    if not np.isfinite(expected[mask]).all() or not np.isnan(expected[~mask]).all():
        raise ValueError(f"orders: invalid reference {name}")


def validate_plan(plan: np.ndarray, on_map: np.ndarray) -> None:
    if not np.isfinite(plan[on_map]).all():
        raise ValueError("orders: a cell on the map has no main target's probability")
    if not np.isneginf(plan[~on_map]).all():
        raise ValueError("orders: a cell off the map can be the main target")


def validate_destinations(destinations: np.ndarray, on_map: np.ndarray) -> np.ndarray:
    mask = np.broadcast_to(on_map[:, None, :], destinations.shape)
    if not np.isfinite(destinations[mask]).all():
        raise ValueError("orders: non-finite destination on the map")
    if not np.isneginf(destinations[~mask]).all():
        raise ValueError("orders: a cell off the map has a destination")
    return mask


def write_synthetic(directory: Path = SYNTHETIC, seed: int = 378) -> None:
    """A small random network that reads where the army is headed, with random inputs, for
    the library's tests, with format 3's synthetic unit classes and maps."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    model = general.ArmyOrders(width=4, blocks=1, headed=True).eval()
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=0.2)
    zero_channel(model, "tick")
    planes = len(general.CHANNELS) + model.placed_classes
    cases = []
    for batch in (2, 1):
        inputs = rng.normal(size=(batch, planes, general.SIDE, general.SIDE))
        on_map = np.zeros((batch, general.CELLS), bool)
        on_map.reshape(batch, general.SIDE, general.SIDE)[:, :8, :10] = True
        cases.append({"inputs": inputs.astype(np.float32), "on_map": on_map})
    write_networks(directory, model, cases)
    for name in ("unit_classes.json", "maps.json"):
        (directory / name).write_bytes((shares_export.SYNTHETIC / name).read_bytes())
    write_manifest(directory, base_manifest(model, starts="map_spots"))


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
    rule = army_general_train.start_rule(folders)
    if pack.get("starts") not in (None, rule):
        raise ValueError(f"{games}: enemy starts {rule!r}, the pack recorded {pack['starts']!r}")
    return rule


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
