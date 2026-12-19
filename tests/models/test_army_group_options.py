import argparse
from unittest.mock import Mock

import pytest

from reason8.army import command, export, network, samples, training


@pytest.mark.parametrize(
    "excluded", [(), ("enemies",), ("remembered",), ("hurt",), ("hurt", "enemies")]
)
def test_train_excludes_only_requested_groups_from_saved_settings_and_network(
    monkeypatch, excluded
):
    parser = argparse.ArgumentParser()
    command.add_arguments(parser)
    args = parser.parse_args(
        ["train", *(arg for group in excluded for arg in ("--without", group))]
    )
    train = Mock(return_value=args.out / "model.pt")
    monkeypatch.setattr(training, "train", train)
    assert command.run(args) == 0
    train.assert_called_once()
    config = train.call_args.args[2]

    _, inputs = export.synthetic_model()
    manifest = {"inputs": inputs, "settings": {"moment_features": samples.MOMENT_FEATURES}}

    model = training.make_model(manifest, config)
    expected = {
        "use_enemies": "enemies" not in excluded,
        "use_remembered": "remembered" not in excluded,
        "use_hurt": "hurt" not in excluded,
    }
    for settings in (config.to_json(), model.shape.to_json()):
        assert {key: value for key, value in settings.items() if key.startswith("use_")} == expected
    groups = tuple(group for group in samples.GROUPS if group not in excluded)
    assert tuple(model.encoders.networks) == groups
    assert tuple(model.anchor_keys) == (
        "special",
        *(group for group in network.ANCHOR_GROUPS if group not in excluded),
    )
    assert network.Shape.from_json(model.shape.to_json()).groups() == groups
