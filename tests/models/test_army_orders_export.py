import json

import numpy as np
import pytest
import torch

from reason8.army import general
from tools import export_army_general as shares_export
from tools import export_army_orders as export


def small_orders(**options) -> general.ArmyOrders:
    torch.manual_seed(428)
    model = general.ArmyOrders(width=4, blocks=1, **options).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    return model


def random_moments(batch=3):
    rng = np.random.default_rng(378)
    inputs = torch.from_numpy(
        rng.normal(size=(batch, len(general.CHANNELS), general.SIDE, general.SIDE)).astype(
            np.float32
        )
    )
    on_map = torch.zeros(batch, general.CELLS, dtype=torch.bool)
    on_map.view(batch, general.SIDE, general.SIDE)[:, :9, :11] = True
    return inputs, on_map


def test_every_horizon_holds_the_destinations_at_the_most_likely_target():
    model = small_orders()
    inputs, on_map = random_moments()
    with torch.no_grad():
        shares, _ = export.DestinationsAsShares(model).forward_read(inputs, on_map)
        _, plans, destinations = model(inputs, on_map)
        # a target other than the most likely one, on the map, gives other destinations
        other_cells = torch.stack(
            [
                cells[cells != plans[row].argmax()][0]
                for row, cells in enumerate(on_map.nonzero()[:, 1].split(on_map.sum(1).tolist()))
            ]
        )
        other = model.destinations_at(model.read(inputs), other_cells, on_map)
    assert shares.shape == (3, model.placed_classes, len(general.HORIZONS) - 1, general.CELLS)
    for horizon in range(shares.shape[2]):
        torch.testing.assert_close(shares[:, :, horizon], destinations, rtol=0, atol=0)
    assert not torch.allclose(
        destinations[on_map[:, None].expand_as(destinations)],
        other[on_map[:, None].expand_as(other)],
    )


def test_a_zeroed_tick_gives_the_answer_without_a_tick_whatever_the_library_sets():
    model = small_orders()
    inputs, on_map = random_moments()
    tick = model.channels.index("tick")
    without, with_tick = inputs.clone(), inputs.clone()
    without[:, tick] = 0
    with_tick[:, tick] = 1
    with torch.no_grad():
        trained = model(without, on_map)
        changed = model(with_tick, on_map)[0]
        export.zero_channel(model, "tick")
        zeroed = model(with_tick, on_map)
    assert not torch.allclose(changed, trained[0])
    for answer, expected in zip(zeroed, trained, strict=True):
        torch.testing.assert_close(answer, expected)


@pytest.mark.parametrize(
    ("options", "message"),
    [({"standing": True}, "standing orders"), ({"target": False}, "without a main target")],
)
def test_a_network_without_destinations_at_its_target_is_refused(options, message):
    with pytest.raises(ValueError, match=message):
        export.DestinationsAsShares(small_orders(**options))


def test_the_exported_graph_gives_the_networks_destinations(tmp_path):
    model = small_orders()
    inputs, on_map = random_moments(2)
    module = export.DestinationsAsShares(model).eval()
    cases = [{"inputs": inputs.numpy(), "on_map": on_map.numpy()}]
    written = shares_export.write_network(tmp_path, module, cases)
    assert written == {
        "file": "general.onnx",
        "inputs": ["inputs", "on_map"],
        "outputs": ["log_shares"],
    }
    (log_shares,) = shares_export.evaluator(tmp_path / "general.onnx").run(
        None, {"inputs": inputs.numpy(), "on_map": on_map.numpy()}
    )
    vectors = json.loads((tmp_path / "vectors.json").read_text())["general"]
    expected = shares_export.tensor(vectors[0]["log_shares"])
    mask = np.broadcast_to(on_map.numpy()[:, None, None, :], log_shares.shape)
    assert shares_export.difference(log_shares[mask], expected[mask]) <= shares_export.TOLERANCE
    assert np.isneginf(log_shares[~mask]).all()


def test_health_reports_every_answers_loss_by_pass():
    history = {
        "settings": {"width": 4, "channels": ["minute"]},
        "history": [
            {
                f"{split}_{answer}": 1.0 + epoch
                for split in ("train", "heldout")
                for answer in ("when", "plan", "destinations")
            }
            for epoch in range(2)
        ],
    }
    health = export.health(history)
    assert health["settings"] == {"width": 4}
    assert health["heldout_plan_by_pass"] == [1.0, 2.0]


def test_a_saved_network_without_heading_plays_its_tick_free_answer_from_the_manifests_channels(
    tmp_path,
):
    channels = tuple(name for name in general.CHANNELS if name != "own_heading")
    trained = small_orders(channels=channels)
    settings = {
        "width": 4,
        "blocks": 1,
        "placed_classes": trained.placed_classes,
        "channels": list(channels),
        "standing": False,
        "target": True,
    }
    torch.save({"settings": settings, "state": trained.state_dict()}, tmp_path / "model.pt")
    loaded = export.load_orders(torch.load(tmp_path / "model.pt"))
    inputs, on_map = random_moments(1)
    manifest = shares_export.base_manifest(loaded.placed_classes, loaded.channels)
    named = [
        *manifest["channels"]["cells"],
        *manifest["channels"]["static"],
        *manifest["channels"]["global"],
    ]
    # as the library gives them: the manifest's channels by name, tick set at a tick
    library = inputs[:, [general.CHANNELS.index(name) for name in named]].clone()
    library[:, named.index("tick")] = 1
    shares_export.write_network(
        tmp_path,
        export.DestinationsAsShares(loaded),
        [{"inputs": library.numpy(), "on_map": on_map.numpy()}],
    )
    (log_shares,) = shares_export.evaluator(tmp_path / "general.onnx").run(
        None, {"inputs": library.numpy(), "on_map": on_map.numpy()}
    )
    without_tick = inputs.clone()
    without_tick[:, general.CHANNELS.index("tick")] = 0
    with torch.no_grad():
        _, _, expected = trained(without_tick, on_map)
    mask = on_map.numpy()[:, None, :].repeat(trained.placed_classes, 1)
    for horizon in range(log_shares.shape[2]):
        assert shares_export.difference(
            log_shares[:, :, horizon][mask], expected.numpy()[mask]
        ) <= (shares_export.TOLERANCE)


def test_the_start_rule_comes_from_the_held_out_games_of_a_step_pack(tmp_path):
    for match in (1, 2):
        (tmp_path / "validation" / str(match)).mkdir(parents=True)
        (tmp_path / "validation" / str(match) / "enemy_starts.parquet").write_bytes(b"")
    # a stray file and a game the pack does not hold do not count
    (tmp_path / "validation" / ".DS_Store").write_bytes(b"")
    (tmp_path / "validation" / "3").mkdir()
    pack = {"steps": True, "whole_games": True, "splits": {"heldout": [1, 2]}}
    assert export.start_rule(tmp_path, pack) == "map_spots"


@pytest.mark.parametrize(
    ("pack", "message"),
    [
        ({"steps": False, "whole_games": True, "splits": {"heldout": [1]}}, "not made of steps"),
        ({"steps": True, "whole_games": False, "splits": {"heldout": [1]}}, "not made of steps"),
        (
            {"steps": True, "whole_games": True, "splits": {"heldout": [1, 9]}},
            "lacks held-out games",
        ),
    ],
)
def test_a_pack_that_is_not_the_networks_is_refused(tmp_path, pack, message):
    (tmp_path / "validation" / "1").mkdir(parents=True)
    with pytest.raises(ValueError, match=message):
        export.start_rule(tmp_path, pack)
