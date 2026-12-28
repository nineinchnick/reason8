"""Export the army's general for the bot's library, with test vectors.

    uv run python -m tools.export_army_general OUT --run RUN --packed PACKED \\
        --unit-classes GAMES/unit_kinds.parquet

RUN is a run of ``tools.army_general_train fit`` (``model.pt``, ``history.json``), PACKED
its packed examples, whose held-out moments give the test vectors. OUT gets, format
``reason8.army-general/3`` (docs/reference/army-general-file.md):

- ``general.onnx``: the network (`reason8.army.general.General`), one moment per batch
  row: ``inputs`` (batch x channels x 12 x 12, the channels the manifest names) and
  ``on_map`` (batch x 144) in, ``log_shares`` (batch x classes x 3 horizons x 144) out;
  a births head the network may have is not exported;
- ``unit_classes.json``: the class, metal and extractor flag of every unit def, as the
  training's SQL counted them, with its kind of building, tech level and weapons' reach
  when the training's kinds have them (``--unit-classes``, the kinds the examples were
  built with);
- ``maps.json``: the metal spots of every map of the policy table, the ground of each
  cell of those maps (`reason8.game.terrain`), which the network sees as channels, and,
  for a network trained on them, their recommended start spots for two sides from the
  map list (ADR 0014), of which the network sees the enemy's side as its enemy starts;
- ``vectors.json``: held-out moments' inputs and the outputs PyTorch gives for them,
  checked here and by ``ai/native/test_army_general.cpp``;
- with ``--retreat FOLDER``, the learned retreat of another general's folder
  (``retreat_trees.json``, ``retreat_units.json`` and the manifest's ``retreat``): its
  trees read the units hit and the armies' metal, not the general's inputs, so they serve
  any general;
- ``manifest.json``: the files with their SHA-256, the classes and the channels in order,
  ``"starts": "map_spots"`` when the checkpoint or its pack recorded that the network
  trained on the map's spots (`tools.army_general_train.start_rule`; no key, the
  script's starts, otherwise), the settings
  of the moments and the inputs (`reason8.army.general_data.SETTINGS`, with
  ``last_frame`` null, and `reason8.army.general_data.KNOWLEDGE_SETTINGS`), the horizon
  the library plays and how the network trained.

A network trained only up to a minute, or on a pack whose games stop at one, is refused: a
game goes on after it.

`write_synthetic` writes the same files for a small random network to
``tests/models/army_general``, which every build of the library checks.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from reason8 import paths
from reason8.army import general, general_push
from reason8.army.general_data import (
    KNOWLEDGE_SETTINGS,
    MOMENT_KINDS,
    SETTINGS,
    unit_classes_json,
)
from reason8.context import army
from reason8.game import maps as map_list
from reason8.game import terrain
from reason8.onnx_export import serialize_without_debug_info
from tools import army_general_data, army_general_train

ONNX_OPSET = 18
FORMAT = "reason8.army-general/3"
SYNTHETIC = Path(__file__).resolve().parents[1] / "tests" / "models" / "army_general"
INPUTS = ("inputs", "on_map")
OUTPUTS = ("log_shares",)
OUTPUTS_WITH_PINGS = ("log_shares", "ping_logits")
DEFAULT_PING_THRESHOLDS = (0.5, 0.65, 0.9)
DEFAULT_PING_LIMITER = {
    "bot_cap_20m": 12,
    "bot_bucket_cap": 3,
    "bot_refill_frames": 100 * general.SECOND,
    "team_bucket_cap": 6,
    "team_refill_frames": 15 * general.SECOND,
}
#: The horizon the library plays: the one the stop rule judged (60 s).
PLAYED_HORIZON = 2
#: ONNX Runtime must give PyTorch's log-shares within this much, relative to values above one.
TOLERANCE = 1e-4
VECTOR_MOMENTS = 6
DEFAULT_POLICY = army.POLICY_TABLE
DEFAULT_UNIT_CLASSES = Path(army.NAME) / "unit_classes.parquet"


class Exported(nn.Module):
    def __init__(self, model: general.General) -> None:
        super().__init__()
        self.model = model

    def forward(
        self, inputs: torch.Tensor, on_map: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        placed, _, ping_logits = self.model.forward_read_all(inputs, on_map)
        if self.model.pings:
            return placed, ping_logits
        return placed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="a new directory for the files")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument(
        "--policy",
        type=Path,
        help=f"policy table supplying the metal spots (default: datasets/{DEFAULT_POLICY})",
    )
    parser.add_argument(
        "--unit-classes",
        type=Path,
        help="GAMES/unit_kinds.parquet written when building the training examples "
        f"(default: datasets/{DEFAULT_UNIT_CLASSES})",
    )
    parser.add_argument(
        "--retreat", type=Path, help="a general's folder whose learned retreat to carry over"
    )
    parser.add_argument(
        "--games",
        type=Path,
        help="the examples PACKED was made of, for the start rule of a pack without its record",
    )
    parser.add_argument(
        "--ping-thresholds",
        type=float,
        nargs=len(general.PING_KINDS),
        default=list(DEFAULT_PING_THRESHOLDS),
        help="per-head firing probabilities for need_help, enemy_weak, enemy_coming",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    export(
        args.out,
        args.run,
        args.packed,
        unit_classes=args.unit_classes,
        games=args.games,
        policy=args.policy,
        ping_thresholds=tuple(args.ping_thresholds),
    )
    if args.retreat:
        carry_retreat(args.out, args.retreat)
    print(json.dumps(check(args.out), indent=1))


def carry_retreat(out: Path, folder: Path) -> None:
    """The learned retreat of the general in `folder`, its files checked against its
    manifest, added to the general in `out`."""
    retreat = json.loads((folder / "manifest.json").read_text())["retreat"]
    for key in ("trees", "units"):
        name = retreat[key]["file"]
        content = (folder / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != retreat[key]["sha256"]:
            raise ValueError(f"{folder / name}: not the SHA-256 its manifest gives")
        (out / name).write_bytes(content)
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["retreat"] = retreat
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


def export(
    out: Path,
    run: Path,
    packed: Path,
    *,
    policy: Path | None = None,
    unit_classes: Path | None = None,
    games: Path | None = None,
    ping_thresholds: tuple[float, ...] = DEFAULT_PING_THRESHOLDS,
) -> None:
    model, settings = army_general_train.load_model(run, torch.device("cpu"))
    require_whole_games(run, settings, packed)
    heldout = general.OnDevice(general.Packed.load(packed / "heldout"), torch.device("cpu"))
    if heldout.unit_classes_sha256 != settings.get("unit_classes_sha256", ""):
        raise ValueError("Held-out unit classes differ from training")
    starts = recorded_start_rule(settings, packed, games)
    write_tables(
        out,
        paths.data_dir() / "datasets",
        settings,
        policy=policy,
        unit_classes=unit_classes,
        start_spots=starts == "map_spots",
    )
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
        **base_manifest(
            model.placed_classes,
            model.channels,
            starts=starts,
            pings=model.pings,
            ping_thresholds=ping_thresholds,
        ),
        "general": {
            **write_network(out, model, cases),
            "source": {"name": f"{run.name}/model.pt", "sha256": file_sha256(run / "model.pt")},
            "health": health(history),
        },
    }
    write_manifest(out, manifest)


def recorded_start_rule(settings: dict, packed: Path, games: Path | None = None) -> str | None:
    """The rule of enemy starts the network trained on, from what its training recorded:
    the checkpoint's, else the pack's when the checkpoint trained on that pack, else its
    examples' (`games`, `tools.army_general_train.start_rule`). None, the script's starts,
    for a network whose pack predates the examples' map spots: every general trained
    before the record. A pack made by the examples' current recipe, which writes the
    spots, must have a record."""
    manifest = packed / "pack.json"
    pack = json.loads(manifest.read_text()) if manifest.is_file() else {}
    trained_on_pack = manifest.is_file() and settings.get("pack_sha256") == file_sha256(manifest)
    recorded = {settings.get("starts"), pack.get("starts") if trained_on_pack else None}
    if games is not None and trained_on_pack:
        recorded.add(
            army_general_train.start_rule(
                games / ("train" if name == "train" else "validation") / str(match)
                for name, matches in pack["splits"].items()
                for match in matches
            )
        )
    recorded -= {None}
    if len(recorded) > 1:
        raise ValueError(f"{packed}: the checkpoint, pack and examples record other enemy starts")
    rule = recorded.pop() if recorded else None
    if rule not in (None, "script", "map_spots"):
        raise ValueError(f"{packed}: unknown rule of enemy starts {rule!r}")
    if rule is None and pack.get("extraction_sha256") == army_general_data.extraction_sha256(
        steps=bool(pack.get("steps"))
    ):
        raise ValueError(
            f"{packed}: made by the current examples, which place the map's spots, but records "
            "no rule of enemy starts: pass --games"
        )
    return rule


def require_whole_games(run: Path, settings: dict, packed: Path) -> None:
    """Refuse a network that never saw the end of a game: the examples of its pack stop at
    18:00, or its training left out the later ones."""
    manifest = packed / "pack.json"
    if not manifest.is_file() or settings.get("pack_sha256") != file_sha256(manifest):
        raise ValueError(f"{packed}: not the pack {run} trained on, which says how long games were")
    if json.loads(manifest.read_text()).get("whole_games") is not True:
        raise ValueError(
            f"{packed}: its examples stop at 18:00; make them with "
            "tools.army_general_data --whole-games"
        )
    late = army_general_train.late_examples(settings.get("late_share"), settings["batch"])
    if settings.get("last_minute") != 0 and late < 1:
        raise ValueError(
            f"{run}: trained up to minute {settings.get('last_minute')} only; train on whole games "
            "with --late-share or --last-minute 0"
        )


def base_manifest(
    placed_classes: int = len(general.PLACED_CLASSES),
    channels: tuple[str, ...] = general.CHANNELS,
    *,
    starts: str | None = None,
    pings: bool = False,
    ping_thresholds: tuple[float, ...] = DEFAULT_PING_THRESHOLDS,
) -> dict:
    """The manifest's layout: the classes, the channels the network reads in its order
    (cells, then the map's, then the moment's), the settings. The library plays only a
    network trained on whole games, whose ``last_frame`` is null."""
    if channels != tuple(
        name
        for group in (general.CELL_CHANNELS, general.STATIC, general.GLOBAL)
        for name in group
        if name in channels
    ):
        raise ValueError("The network's channels are not in the order cells, map, moment")
    if pings and (
        len(ping_thresholds) != len(general.PING_KINDS)
        or any(
            not (0.5 <= threshold < 1.0 and 0.5 <= float(np.float32(threshold)) < 1.0)
            for threshold in ping_thresholds
        )
    ):
        raise ValueError("Ping thresholds must have one value in [0.5, 1.0) per ping kind")
    return {
        "format": FORMAT,
        # a general without the key reads the script's starts, the rule it trained on
        **({"starts": starts} if starts == "map_spots" else {}),
        "cell": general.CELL,
        "side": general.SIDE,
        "classes": list(general.PLACED_CLASSES[:placed_classes]),
        "horizons": list(general.HORIZONS[1:]),
        "played_horizon": general.HORIZONS[PLAYED_HORIZON],
        "settings": {**SETTINGS, "last_frame": None},
        "knowledge": KNOWLEDGE_SETTINGS,
        "moment_kinds": list(MOMENT_KINDS),
        **(
            {
                "pings": {
                    "kinds": list(general.PING_KINDS),
                    "labels": list(general.PING_LABELS),
                    "thresholds": [float(t) for t in ping_thresholds],
                    **DEFAULT_PING_LIMITER,
                }
            }
            if pings
            else {}
        ),
        "channels": {
            "cells": [name for name in general.CELL_CHANNELS if name in channels],
            "static": [name for name in general.STATIC if name in channels],
            "global": [name for name in general.GLOBAL if name in channels],
        },
    }


def write_network(directory: Path, model: general.General, cases: list[dict]) -> dict:
    module = Exported(model).eval()
    outputs = OUTPUTS_WITH_PINGS if model.pings else OUTPUTS
    sample = tuple(torch.from_numpy(cases[0][name]) for name in INPUTS)
    export_onnx(
        module,
        sample,
        directory / "general.onnx",
        list(INPUTS),
        list(outputs),
        {"inputs": {0: "batch"}, "on_map": {0: "batch"}},
    )
    vectors = []
    for case in cases:
        with torch.no_grad():
            found = module(*(torch.from_numpy(case[name]) for name in INPUTS))
        if model.pings:
            log_shares, ping_logits = (part.numpy() for part in found)
            validate_ping_logits(ping_logits, case["on_map"])
        else:
            log_shares, ping_logits = found.numpy(), None
        validate_predictions(log_shares, case["on_map"])
        # cells off the map are -inf, which JSON cannot hold: written as missing
        log_shares = np.where(np.isfinite(log_shares), log_shares, np.nan)
        entry = (
            {"inputs": as_tensor(case["inputs"].astype(np.float32))}
            | {"on_map": as_tensor(case["on_map"])}
            | {"log_shares": as_tensor(log_shares)}
        )
        if ping_logits is not None:
            entry["ping_logits"] = as_tensor(ping_logits.astype(np.float32))
        vectors.append(entry)
    (directory / "vectors.json").write_text(
        json.dumps({"general": vectors}, separators=(",", ":")) + "\n"
    )
    return {"file": "general.onnx", "inputs": list(INPUTS), "outputs": list(outputs)}


def write_tables(
    directory: Path,
    datasets: Path,
    settings: dict,
    *,
    policy: Path | None = None,
    unit_classes: Path | None = None,
    start_spots: bool = False,
) -> None:
    expected = settings.get("unit_classes_sha256")
    if not expected and (
        unit_classes is not None or settings.get("placed_classes") == len(general.PLACED_CLASSES)
    ):
        raise ValueError("Training did not record unit classes, cannot verify this export")
    table = unit_classes or datasets / DEFAULT_UNIT_CLASSES
    classes = unit_classes_json(pl.read_parquet(table)).encode()
    if expected and hashlib.sha256(classes).hexdigest() != expected:
        raise ValueError(f"{table}: unit classes differ from training")
    (directory / "unit_classes.json").write_bytes(classes)
    policy = policy or datasets / DEFAULT_POLICY
    spots = pl.read_parquet(policy / "metal_spots.parquet").sort("map", "spot")
    maps = {
        name: [[float(x), float(z)] for x, z in part.select("x", "z").iter_rows()]
        for (name,), part in spots.group_by("map", maintain_order=True)
    }
    (directory / "maps.json").write_text(
        json.dumps(
            {
                "metal_spots": maps,
                "terrain": map_terrain(maps),
                **({"start_spots": map_start_spots(maps)} if start_spots else {}),
            },
            indent=1,
        )
        + "\n"
    )


def map_start_spots(maps) -> dict:
    """Each map's recommended start spots for games of two sides, one entry per team
    size: the spots of each side as `reason8.army.general_data.start_spots` numbers
    them, side by side."""
    known = map_list.load_map_list()
    spots = {}
    for name in maps:
        metadata = known.get(name)
        layouts = metadata.start_positions.layouts if metadata and metadata.start_positions else ()
        spots[name] = [
            {
                "players_per_side": layout.players_per_team,
                "sides": [[[point.x, point.z] for point in side] for side in layout.sides],
            }
            for layout in layouts
            if layout.team_count == 2
        ]
        if not spots[name]:
            # the general would stop on this map in every game
            raise ValueError(
                f"{name}: the map list has no start spots for two sides; run reason8 maps fetch"
            )
    return spots


def map_terrain(maps) -> dict:
    """Each map's ground per cell of `general.CELL` (`reason8.game.terrain`): rows of
    columns of `general.TERRAIN`, rounded to half precision as the packed examples hold
    them."""
    return {
        name: np.float16(terrain.cell_terrain(name, general.CELL)).astype(float).round(5).tolist()
        for name in maps
    }


def write_manifest(directory: Path, manifest: dict) -> None:
    manifest["general"]["sha256"] = file_sha256(directory / "general.onnx")
    for key, name in (("unit_classes", "unit_classes.json"), ("maps", "maps.json")):
        manifest[key] = {"file": name, "sha256": file_sha256(directory / name)}
    manifest["vectors"] = {
        "file": "vectors.json",
        "sha256": file_sha256(directory / "vectors.json"),
        "tolerance": TOLERANCE,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


def check(directory: Path) -> dict:
    """Recompute every vector from the files alone, with ONNX's reference evaluator. Raises
    when one differs."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["format"] != FORMAT:
        raise ValueError(f"{directory}: not an army general export")
    for entry in (
        manifest["general"],
        manifest["unit_classes"],
        manifest["maps"],
        manifest["vectors"],
    ):
        if file_sha256(directory / entry["file"]) != entry["sha256"]:
            raise ValueError(f"{entry['file']}: SHA-256 differs from the manifest")
    vectors = json.loads((directory / "vectors.json").read_text())
    network = evaluator(directory / manifest["general"]["file"])
    if not vectors["general"]:
        raise ValueError("general: no vectors to check")
    cut = general_push.check_bundle(directory)
    if cut is not None:
        return {"general": check_pushing(network, vectors["general"], cut)}
    has_pings = "ping_logits" in manifest["general"]["outputs"]
    worst = 0.0
    for case in vectors["general"]:
        raw_outputs = network.run(
            None, {"inputs": tensor(case["inputs"]), "on_map": tensor(case["on_map"])}
        )
        log_shares = raw_outputs[0]
        expected = tensor(case["log_shares"])
        classes = tuple(manifest["classes"])
        if classes != general.PLACED_CLASSES[: len(classes)] or log_shares.shape[1] != len(classes):
            raise ValueError("general: classes do not match the output")
        on_map_tensor = tensor(case["on_map"])
        on_map = validate_predictions(log_shares, on_map_tensor)
        if not np.isfinite(expected[on_map]).all() or not np.isnan(expected[~on_map]).all():
            raise ValueError("general: invalid reference shares")
        worst = max(worst, difference(log_shares[on_map], expected[on_map]))
        if has_pings:
            ping_logits = raw_outputs[1]
            expected_pings = tensor(case["ping_logits"])
            ping_kinds = tuple(manifest["pings"]["kinds"])
            if ping_kinds != general.PING_KINDS or ping_logits.shape[1] != len(ping_kinds):
                raise ValueError("general: ping kinds do not match the output")
            ping_mask = validate_ping_logits(ping_logits, on_map_tensor)
            if not np.isfinite(expected_pings[ping_mask]).all():
                raise ValueError("general: invalid reference ping logits")
            worst = max(worst, difference(ping_logits[ping_mask], expected_pings[ping_mask]))
    return {"general": require(worst, "general", TOLERANCE)}


def check_pushing(network, vectors: list[dict], cut: float) -> float:
    """`check` for a general that also decides pushes (`tools.export_army_general_push`)."""
    worst = 0.0
    for case in vectors:
        contract = general_push.INPUTS | general_push.OUTPUTS
        if missing := contract.keys() - case.keys():
            raise ValueError(f"general: a vector without {sorted(missing)}")
        saved = {name: tensor(case[name]) for name in contract}
        given = {name: saved[name] for name in general_push.INPUTS}
        for name, wanted in general_push.INPUTS.items():
            general_push.require_tensor(name, given[name], wanted)
        # the reference has to be an answer too: a number that is none compares as equal
        expected = general_push.read_answer(saved, given, cut=cut)
        found = general_push.answer(
            network, given["inputs"], given["on_map"], int(given["last_target"][0]), cut=cut
        )
        if found.target != expected.target:
            raise ValueError("general: ONNX pushes at another start than PyTorch")
        on_map = given["on_map"][0] > 0
        worst = max(
            worst,
            difference(found.shares, expected.shares),
            difference(found.chance, expected.chance),
            difference(found.ping_logits[:, on_map], expected.ping_logits[:, on_map]),
        )
    return require(worst, "general", TOLERANCE)


def validate_predictions(log_shares: np.ndarray, on_map: np.ndarray) -> np.ndarray:
    mask = np.broadcast_to(on_map[:, None, None, :], log_shares.shape)
    if not np.isfinite(log_shares[mask]).all():
        raise ValueError("general: non-finite share on the map")
    if not np.isneginf(log_shares[~mask]).all():
        raise ValueError("general: a cell off the map has a share")
    return mask


def validate_ping_logits(ping_logits: np.ndarray, on_map: np.ndarray) -> np.ndarray:
    mask = np.broadcast_to(on_map[:, None, :], ping_logits.shape)
    if not np.isfinite(ping_logits[mask]).all():
        raise ValueError("general: non-finite ping logit on the map")
    return mask


def write_synthetic(
    directory: Path = SYNTHETIC,
    seed: int = 378,
    *,
    placed_classes: int = len(general.PLACED_CLASSES),
    pings: bool = True,
) -> None:
    """A small random network with random inputs, for the library's tests."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    model = general.General(width=4, blocks=1, placed_classes=placed_classes, pings=pings).eval()
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=0.2)
    cases = []
    for batch in (2, 1):
        inputs = rng.normal(size=(batch, len(general.CHANNELS), general.SIDE, general.SIDE))
        on_map = np.zeros((batch, general.CELLS), bool)
        on_map.reshape(batch, general.SIDE, general.SIDE)[:, :8, :10] = True
        cases.append({"inputs": inputs.astype(np.float32), "on_map": on_map})
    manifest = {
        **base_manifest(model.placed_classes, starts="map_spots", pings=pings),
        "general": write_network(directory, model, cases),
    }
    (directory / "unit_classes.json").write_text(
        json.dumps(
            {
                "armpw": {
                    "class": "raider",
                    "metal": 54.0,
                    "extractor": False,
                    "building": None,
                    "tech": 1,
                    "range": 180.0,
                },
                "armmex": {
                    "class": "structure",
                    "metal": 50.0,
                    "extractor": True,
                    "building": "extractors",
                    "tech": 1,
                    "range": 0.0,
                },
                "armllt": {
                    "class": "defence",
                    "metal": 85.0,
                    "extractor": False,
                    "building": "towers",
                    "tech": 1,
                    "range": 430.0,
                },
            },
            indent=1,
        )
        + "\n"
    )
    ground = rng.uniform(0, 1, size=(4, 3, len(general.TERRAIN))).round(3).tolist()
    (directory / "maps.json").write_text(
        json.dumps(
            {
                "metal_spots": {"Test Map": [[100.0, 200.0]]},
                "terrain": {"Test Map": ground},
                "start_spots": {
                    "Test Map": [
                        {
                            "players_per_side": 2,
                            "sides": [
                                [[500.0, 600.0], [900.0, 700.0]],
                                [[2500.0, 3400.0], [2100.0, 3300.0]],
                            ],
                        }
                    ]
                },
            },
            indent=1,
        )
        + "\n"
    )
    write_manifest(directory, manifest)


def health(history: dict) -> dict:
    passes = history["history"]
    return {
        "settings": history["settings"],
        "heldout_emd_60s_by_pass": [round(entry["heldout_emd_60s"], 1) for entry in passes],
        "heldout_stay_60s": round(passes[-1]["heldout_stay_60s"], 1),
        "train_cross_entropy_by_pass": [round(entry["train_visible"], 4) for entry in passes],
        "heldout_cross_entropy_by_pass": [round(entry["heldout_visible"], 4) for entry in passes],
    }


def export_onnx(module, args, path, input_names, output_names, dynamic):
    import onnx

    program = torch.onnx.export(
        module.eval(),
        args,
        input_names=input_names,
        output_names=output_names,
        opset_version=ONNX_OPSET,
        dynamo=True,
        external_data=False,
        dynamic_shapes=tuple(dynamic.get(name) for name in input_names),
    )
    proto = program.model_proto
    onnx.checker.check_model(proto)
    path.write_bytes(serialize_without_debug_info(proto))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_tensor(values) -> dict:
    values = np.asarray(values)
    if values.dtype == np.bool_:
        flat = values.astype(int).ravel().tolist()
    elif np.issubdtype(values.dtype, np.integer):
        flat = values.ravel().tolist()
    else:
        flat = [None if math.isnan(value) else single(value) for value in values.ravel()]
    return {"dtype": dtype_name(values.dtype), "shape": list(values.shape), "values": flat}


def tensor(document: dict) -> np.ndarray:
    values = [math.nan if value is None else value for value in document["values"]]
    return np.array(values, dtype=document["dtype"]).reshape(document["shape"])


def dtype_name(dtype) -> str:
    names = {"bool": "bool", "uint8": "uint8", "int64": "int64", "float32": "float32"}
    return names[np.dtype(dtype).name]


def single(value) -> float:
    """A single-precision number as the double that holds it exactly, which JSON keeps."""
    return float(np.float32(value))


def evaluator(path: Path):
    from onnx.reference import ReferenceEvaluator

    return ReferenceEvaluator(str(path))


def difference(actual, expected) -> float:
    """The largest error, relative to the expected value where that is above one: map
    coordinates in the thousands carry single precision's relative rounding."""
    expected = np.asarray(expected, dtype=np.float64)
    error = np.abs(np.asarray(actual, dtype=np.float64) - expected)
    return float((error / np.maximum(1, np.abs(expected))).max())


def require(worst: float, name: str, tolerance: float = TOLERANCE) -> float:
    if not worst <= tolerance:
        raise ValueError(f"{name}: ONNX differs from PyTorch by {worst}")
    return worst


if __name__ == "__main__":
    main()
