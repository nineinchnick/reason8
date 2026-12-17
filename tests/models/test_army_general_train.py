from argparse import Namespace
from pathlib import Path

import torch

from reason8.army import general
from tools import army_general_train as train

HEADING = general.CHANNELS.index("own_heading")


class Inputs:
    """A split whose every moment's inputs are ones."""

    def inputs(self, moments, hidden, home):
        return torch.ones(len(moments), len(general.CHANNELS), general.SIDE, general.SIDE)

    def on_map(self, moments):
        return torch.ones(len(moments), general.CELLS, dtype=torch.bool)


class Seen:
    """A network that keeps the inputs it was given."""

    births = False

    def forward_births(self, inputs, on_map):
        self.inputs = inputs
        return inputs, None


def test_examples_without_heading_lose_only_that_channel(monkeypatch):
    monkeypatch.setattr(train, "_placement_loss", lambda data, moments, predicted, emd: 0.0)
    model = Seen()
    unheaded = torch.tensor([True, False, True])

    train._loss(model, Inputs(), torch.arange(3), hidden=None, unheaded=unheaded)

    torch.testing.assert_close(
        model.inputs[:, HEADING].sum((1, 2)), torch.tensor([0.0, 144.0, 0.0])
    )
    others = torch.cat([model.inputs[:, :HEADING], model.inputs[:, HEADING + 1 :]], dim=1)
    torch.testing.assert_close(others, torch.ones_like(others))


def fitting(**changed) -> Namespace:
    arguments = {
        "command": "fit",
        "packed": Path("packed"),
        "run": Path("run"),
        "width": 128,
        "blocks": 10,
        "checkpoint": Path("job/state.pt"),
    }
    return Namespace(**(arguments | changed))


def test_a_resumed_training_may_keep_its_checkpoint_elsewhere():
    moved = fitting(checkpoint=Path("other-job/state.pt"))
    assert train.training_arguments(moved) == train.training_arguments(fitting())


def test_a_training_with_other_arguments_is_told_apart():
    wider = fitting(width=256)
    assert train.training_arguments(wider) != train.training_arguments(fitting())
    assert train.training_arguments(fitting())["packed"] == "packed"
