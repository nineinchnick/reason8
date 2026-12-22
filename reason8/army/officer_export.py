"""Export a single assignment with a dynamic roster for the native officer."""

import argparse
import json
from dataclasses import fields
from pathlib import Path

import onnx
import torch
from torch import nn

from reason8.army.officer import CELL, FEATURES, Officer, Prediction, State

INPUTS = ("units", "center", "goal", "precise")
OUTPUTS = tuple(field.name for field in fields(Prediction))


class Assignment(nn.Module):
    def __init__(self, officer: Officer):
        super().__init__()
        self.officer = officer

    def forward(self, units, center, goal, precise):
        state = State(
            units=units,
            center=center,
            goal=goal,
            precise=precise,
            group=torch.zeros_like(units[:, 0], dtype=torch.long),
        )
        prediction = self.officer(state)
        return tuple(getattr(prediction, name) for name in OUTPUTS)


def export(checkpoint: Path, directory: Path):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Officer(width=weights["encode.0.weight"].shape[0])
    model.load_state_dict(weights)
    write_model(model, directory)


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
        dynamic_shapes=({0: torch.export.Dim("members", min=1)}, None, None, None),
    )
    proto = program.model_proto
    onnx.checker.check_model(proto)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "officer.onnx").write_bytes(proto.SerializeToString())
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


def examples_for_export():
    generator = torch.Generator().manual_seed(0)
    units = torch.randn(3, len(FEATURES), generator=generator)
    goal = torch.tensor([[3111.25, 2120.5]]) / CELL
    center = torch.tensor([[1024.0, 1536.0]]) / CELL
    for roster, precise in ((units, False), (units, True), (units[:1], True)):
        yield roster, center, goal, torch.tensor([[precise]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    export(**vars(parser.parse_args()))
