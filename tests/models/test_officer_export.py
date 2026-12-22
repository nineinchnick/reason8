import json
from pathlib import Path

import numpy as np
import pytest
import torch
from onnx.reference import ReferenceEvaluator

from reason8.army.officer import FEATURES, Officer, State
from reason8.army.officer_export import INPUTS, OUTPUTS, export


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    directory = tmp_path_factory.mktemp("officer")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        officer = Officer(width=16).eval()
    checkpoint = directory / "officer.pt"
    torch.save(officer.state_dict(), checkpoint)
    export(checkpoint, directory)
    return officer, ReferenceEvaluator(str(directory / "officer.onnx"))


@pytest.mark.parametrize(("size", "precise"), [(1, False), (2, True), (7, False), (17, True)])
def test_dynamic_roster_matches_the_training_network(exported, size, precise):
    model, graph = exported
    state = State(
        units=torch.randn(size, len(FEATURES), generator=torch.Generator().manual_seed(size)),
        group=torch.zeros(size, dtype=torch.long),
        center=torch.tensor([[1.25, 2.25]]),
        goal=torch.tensor([[2.1, 3.8]]),
        precise=torch.tensor([[precise]]),
    )
    with torch.no_grad():
        draw = torch.tensor([0.75])
        expected = model(state, draw=draw)
    inputs = {key: getattr(state, key).numpy() for key in INPUTS if key != "draw"}
    outputs = graph.run(None, dict(inputs, draw=draw.numpy()))
    for key, actual in zip(OUTPUTS, outputs, strict=True):
        np.testing.assert_allclose(
            actual, getattr(expected, key).numpy(), atol=1e-5, rtol=1e-5, err_msg=key
        )


def test_native_fixture_uses_the_exported_contract():
    directory = Path(__file__).parent / "officer"
    graph = ReferenceEvaluator(str(directory / "officer.onnx"))
    for vector in json.loads((directory / "vectors.json").read_text()):
        inputs = {
            name: np.asarray(vector[name], dtype=bool if name == "precise" else np.float32)
            for name in INPUTS
        }
        for key, actual in zip(OUTPUTS, graph.run(None, inputs), strict=True):
            np.testing.assert_allclose(actual, vector[key], atol=1e-5, rtol=1e-5, err_msg=key)
