from argparse import Namespace
from pathlib import Path

from tools import army_general_train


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
    assert army_general_train.training_arguments(moved) == army_general_train.training_arguments(
        fitting()
    )


def test_a_training_with_other_arguments_is_told_apart():
    wider = fitting(width=256)
    assert army_general_train.training_arguments(wider) != army_general_train.training_arguments(
        fitting()
    )
    assert army_general_train.training_arguments(fitting())["packed"] == "packed"
