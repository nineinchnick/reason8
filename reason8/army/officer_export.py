"""Export a single assignment with a dynamic roster for the native officer."""

import argparse
import hashlib
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import onnx
import pyarrow.parquet as pq
import torch
from torch import nn

from reason8.army.officer import CELL, COMMANDS, FEATURES, Officer, Prediction, State, Timing

INPUTS = ("units", "center", "goal", "precise", "draw")
OUTPUTS = tuple(field.name for field in fields(Prediction))


class Assignment(nn.Module):
    def __init__(self, officer: Officer):
        super().__init__()
        self.officer = officer

    def forward(self, units, center, goal, precise, draw):
        state = State(
            units=units,
            center=center,
            goal=goal,
            precise=precise,
            group=torch.zeros_like(units[:, 0], dtype=torch.long),
        )
        prediction = self.officer(state, draw=draw)
        return tuple(getattr(prediction, name) for name in OUTPUTS)


def export(
    checkpoint: Path,
    directory: Path,
    *,
    bundle: Path | None = None,
    unit_classes: Path | None = None,
):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Officer(width=weights["encode.0.weight"].shape[0])
    model.load_state_dict(weights)
    write_model(model, directory)
    if bundle is not None and unit_classes is not None:
        write_observations(directory, bundle, unit_classes)


@torch.no_grad()
def write_model(model: Officer, directory: Path):
    graph = Assignment(model).eval()
    examples = list(examples_for_export())
    program = torch.onnx.export(
        graph,
        examples[0],
        input_names=INPUTS,
        output_names=OUTPUTS,
        opset_version=18,
        dynamo=True,
        external_data=False,
        dynamic_shapes=({0: torch.export.Dim("members", min=1)}, None, None, None, None),
    )
    proto = program.model_proto
    onnx.checker.check_model(proto)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "officer.onnx").write_bytes(proto.SerializeToString())
    manifest = dict(
        format="reason8.officer/2",
        file="officer.onnx",
        sha256=hashlib.sha256((directory / "officer.onnx").read_bytes()).hexdigest(),
        width=model.encode[0].out_features,
        cell=CELL,
        features=FEATURES,
        commands=COMMANDS,
        timing=[kind.name.lower() for kind in Timing],
        outputs=OUTPUTS,
    )
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    vectors = []
    for args in examples:
        outputs = graph(*args)
        if not all(torch.isfinite(value).all() for value in outputs):
            raise ValueError("Nonfinite officer test vector")
        vectors.append(
            {
                name: value.tolist()
                for name, value in zip(INPUTS + OUTPUTS, args + outputs, strict=True)
            }
        )
    (directory / "vectors.json").write_text(json.dumps(vectors, indent=2, allow_nan=False) + "\n")


def write_observations(directory: Path, bundle: Path, unit_classes: Path):
    maps = {}
    for path in sorted(bundle.glob("*.npz")):
        with np.load(path) as data:
            ground = data["ground"]
            maps[path.stem] = dict(
                columns=ground.shape[1],
                rows=ground.shape[0],
                ground=ground.ravel().tolist(),
                regions=data["regions"].ravel().tolist(),
            )
    units = {
        row["unit_def"]: row
        for row in pq.read_table(
            unit_classes,
            columns=["unit_def", "class", "metal", "range", "speed", "extractor", "moves"],
        ).to_pylist()
    }
    (directory / "observations.json").write_text(
        json.dumps(dict(maps=maps, units=units), allow_nan=False) + "\n"
    )


def examples_for_export():
    generator = torch.Generator().manual_seed(0)
    units = torch.randn(3, len(FEATURES), generator=generator)
    goal = torch.tensor([[3111.25, 2120.5]]) / CELL
    center = torch.tensor([[1024.0, 1536.0]]) / CELL
    for roster, precise, draw in (
        (units, False, 0.1),
        (units, True, 0.3),
        (units[:1], True, 0.5),
        (units, True, 0.7),
        (units, True, 0.9),
    ):
        yield roster, center, goal, torch.tensor([[precise]]), torch.tensor([draw])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--unit-classes", type=Path)
    args = parser.parse_args()
    if (args.bundle is None) != (args.unit_classes is None):
        parser.error("Supply both --bundle and --unit-classes for live play")
    export(**vars(args))
