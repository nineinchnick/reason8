"""Export the army's general for the bot's library, with test vectors.

    uv run python -m tools.export_army_general OUT --run RUN --packed PACKED

RUN is a run of ``tools.army_general_train fit`` (``model.pt``, ``history.json``), PACKED
its packed examples, whose held-out moments give the test vectors. OUT gets, format
``reason8.army-general/2`` (docs/reference/army-general-model.md):

- ``general.onnx``: the network (`reason8.army.general.General`), one moment per batch
  row: ``inputs`` (batch x channels x 12 x 12) and ``on_map`` (batch x 144) in,
  ``log_shares`` (batch x 7 classes x 3 horizons x 144) out;
- ``unit_classes.json``: the class, metal and extractor flag of every unit def, as the
  training's SQL counted them (the army table's ``unit_classes.parquet``);
- ``maps.json``: the metal spots of every map of the policy table, which the network
  sees as a channel;
- ``vectors.json``: held-out moments' inputs and the outputs PyTorch gives for them,
  checked here and by ``ai/native/test_army_general.cpp``;
- ``manifest.json``: the files with their SHA-256, the classes and the channels in order,
  the settings
  of the moments and the inputs (`tools.army_general_data.SETTINGS`), the horizon the
  library plays, the tilt's scale and how the network trained.

`write_synthetic` writes the same files for a small random network to
``tests/models/army_general``, which every build of the library checks.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from reason8 import paths
from reason8.army import general
from tools.army_general_data import MOMENT_KINDS, SETTINGS
from tools.export_army_control import (
    as_tensor,
    difference,
    evaluator,
    export_onnx,
    file_sha256,
    require,
    tensor,
)

FORMAT = "reason8.army-general/2"
SYNTHETIC = Path(__file__).resolve().parents[1] / "tests" / "models" / "army_general"
INPUTS = ("inputs", "on_map")
OUTPUTS = ("log_shares",)
#: The horizon the library plays: the one the stop rule judged (60 s).
PLAYED_HORIZON = 2
#: The tilt's scale: β=2 then puts players' share of the army's metal on the enemy's half
#: from the at-home states (docs/research/army-tilt.md).
TILT_SCALE = 2.40
#: ONNX Runtime must give PyTorch's log-shares within this much, relative to values above one.
TOLERANCE = 1e-4
VECTOR_MOMENTS = 6


class Exported(nn.Module):
    def __init__(self, model: general.General) -> None:
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor, on_map: torch.Tensor) -> torch.Tensor:
        return self.model(inputs, on_map)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="a new directory for the files")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--tilt-scale", type=float, default=TILT_SCALE)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    export(args.out, args.run, args.packed, args.tilt_scale)
    print(json.dumps(check(args.out), indent=1))


def export(out: Path, run: Path, packed: Path, tilt_scale: float) -> None:
    saved = torch.load(run / "model.pt", map_location="cpu")
    settings = saved["settings"]
    model = general.General(settings["width"], settings["blocks"])
    model.load_state_dict(saved["state"])
    heldout = general.OnDevice(general.Packed.load(packed / "heldout"), torch.device("cpu"))
    moments = torch.linspace(0, heldout.size - 1, VECTOR_MOMENTS).long()
    cases = [
        {
            "inputs": heldout.inputs(moments[index : index + 2]).numpy(),
            "on_map": heldout.on_map(moments[index : index + 2]).numpy(),
        }
        for index in range(0, VECTOR_MOMENTS, 2)
    ]
    history = json.loads((run / "history.json").read_text())
    manifest = {
        **base_manifest(tilt_scale),
        "general": {
            **write_network(out, model, cases),
            "source": {"name": f"{run.name}/model.pt", "sha256": file_sha256(run / "model.pt")},
            "health": health(history),
        },
    }
    write_tables(out, paths.data_dir() / "datasets")
    write_manifest(out, manifest)


def base_manifest(tilt_scale: float) -> dict:
    return {
        "format": FORMAT,
        "cell": general.CELL,
        "side": general.SIDE,
        "classes": list(general.CLASSES),
        "horizons": list(general.HORIZONS[1:]),
        "played_horizon": general.HORIZONS[PLAYED_HORIZON],
        "tilt_scale": tilt_scale,
        "settings": SETTINGS,
        "moment_kinds": list(MOMENT_KINDS),
        "channels": {
            "cells": list(general.CELL_CHANNELS),
            "static": list(general.STATIC),
            "global": list(general.GLOBAL),
        },
    }


def write_network(directory: Path, model: general.General, cases: list[dict]) -> dict:
    module = Exported(model).eval()
    sample = tuple(torch.from_numpy(cases[0][name]) for name in INPUTS)
    export_onnx(
        module,
        sample,
        directory / "general.onnx",
        list(INPUTS),
        list(OUTPUTS),
        {"inputs": {0: "batch"}, "on_map": {0: "batch"}},
    )
    vectors = []
    for case in cases:
        with torch.no_grad():
            log_shares = module(*(torch.from_numpy(case[name]) for name in INPUTS)).numpy()
        # cells off the map are -inf, which JSON cannot hold: written as missing
        log_shares = np.where(np.isfinite(log_shares), log_shares, np.nan)
        vectors.append(
            {"inputs": as_tensor(case["inputs"].astype(np.float32))}
            | {"on_map": as_tensor(case["on_map"])}
            | {"log_shares": as_tensor(log_shares)}
        )
    (directory / "vectors.json").write_text(
        json.dumps({"general": vectors}, separators=(",", ":")) + "\n"
    )
    return {"file": "general.onnx", "inputs": list(INPUTS), "outputs": list(OUTPUTS)}


def write_tables(directory: Path, datasets: Path) -> None:
    kinds = pl.read_parquet(datasets / "army_v5" / "unit_classes.parquet")
    classes = {
        row["unit_def"]: {
            "class": row["class"],
            "metal": float(row["metal"] or 0.0),
            "extractor": bool(row["extractor"]),
        }
        for row in kinds.sort("unit_def").iter_rows(named=True)
    }
    (directory / "unit_classes.json").write_text(json.dumps(classes, indent=1) + "\n")
    spots = pl.read_parquet(datasets / "policy_v2" / "metal_spots.parquet").sort("map", "spot")
    maps = {
        name: [[float(x), float(z)] for x, z in part.select("x", "z").iter_rows()]
        for (name,), part in spots.group_by("map", maintain_order=True)
    }
    (directory / "maps.json").write_text(json.dumps({"metal_spots": maps}, indent=1) + "\n")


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
    for entry in (manifest["general"], manifest["unit_classes"], manifest["maps"]):
        if file_sha256(directory / entry["file"]) != entry["sha256"]:
            raise ValueError(f"{entry['file']}: SHA-256 differs from the manifest")
    vectors = json.loads((directory / "vectors.json").read_text())
    network = evaluator(directory / manifest["general"]["file"])
    worst = 0.0
    for case in vectors["general"]:
        (log_shares,) = network.run(
            None, {"inputs": tensor(case["inputs"]), "on_map": tensor(case["on_map"])}
        )
        expected = tensor(case["log_shares"])
        on_map = np.isfinite(expected)
        if np.isfinite(log_shares[~on_map]).any():
            raise ValueError("general: a cell off the map has a share")
        worst = max(worst, difference(log_shares[on_map], expected[on_map]))
    return {"general": require(worst, "general", TOLERANCE)}


def write_synthetic(directory: Path = SYNTHETIC, seed: int = 378) -> None:
    """A small random network with random inputs, for the library's tests."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    model = general.General(width=4, blocks=1).eval()
    for parameter in model.parameters():
        nn.init.normal_(parameter, std=0.2)
    cases = []
    for batch in (2, 1):
        inputs = rng.normal(size=(batch, len(general.CHANNELS), general.SIDE, general.SIDE))
        on_map = np.zeros((batch, general.CELLS), bool)
        on_map.reshape(batch, general.SIDE, general.SIDE)[:, :8, :10] = True
        cases.append({"inputs": inputs.astype(np.float32), "on_map": on_map})
    manifest = {**base_manifest(TILT_SCALE), "general": write_network(directory, model, cases)}
    (directory / "unit_classes.json").write_text(
        json.dumps(
            {
                "armpw": {"class": "raider", "metal": 54.0, "extractor": False},
                "armmex": {"class": "structure", "metal": 50.0, "extractor": True},
            },
            indent=1,
        )
        + "\n"
    )
    (directory / "maps.json").write_text(
        json.dumps({"metal_spots": {"Test Map": [[100.0, 200.0]]}}, indent=1) + "\n"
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


if __name__ == "__main__":
    main()
