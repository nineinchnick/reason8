import json
import shutil

import numpy as np
import pytest
import torch

from reason8.army import general
from tests.portable import assert_no_local_paths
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
    shape = (batch, len(general.CHANNELS), general.SIDE, general.SIDE)
    inputs = rng.normal(size=shape).astype(np.float32)
    on_map = np.zeros((batch, general.CELLS), bool)
    on_map.reshape(batch, general.SIDE, general.SIDE)[:, :9, :11] = True
    return {"inputs": inputs, "on_map": on_map}


def test_vectors_hold_for_their_files():
    worst = export.check(export.SYNTHETIC)
    assert set(worst) == {"when", "plan", "features", "destinations"}
    assert max(worst.values()) <= shares_export.TOLERANCE


def test_the_onnx_networks_give_pytorchs_answers_at_any_main_target(tmp_path):
    model = small_orders()
    moments = random_moments(2)
    export.write_networks(tmp_path, model, [moments])
    for path in tmp_path.iterdir():
        assert_no_local_paths(path)
    inputs, on_map = torch.from_numpy(moments["inputs"]), torch.from_numpy(moments["on_map"])
    # any cell the player may choose, not only those the vectors hold
    cells = torch.tensor([5, 97])
    with torch.no_grad():
        # training's forward, not the steps the export runs
        when, plan, expected = model(inputs, on_map, plan=cells)
    expected = expected.numpy()
    body = shares_export.evaluator(tmp_path / export.BODY["file"])
    onnx_when, onnx_plan, onnx_features = body.run(None, moments)
    np.testing.assert_allclose(onnx_when, when.numpy(), atol=1e-5)
    np.testing.assert_allclose(
        onnx_plan[moments["on_map"]], plan.numpy()[moments["on_map"]], atol=1e-5
    )
    assert np.isneginf(onnx_plan[~moments["on_map"]]).all()
    destinations = shares_export.evaluator(tmp_path / export.DESTINATIONS["file"])
    (answer,) = destinations.run(
        None, {"features": onnx_features, "plan_cell": cells.numpy(), "on_map": moments["on_map"]}
    )
    mask = np.broadcast_to(moments["on_map"][:, None, :], answer.shape)
    # within the vectors' tolerance, relative to log-shares below minus one
    assert shares_export.difference(answer[mask], expected[mask]) <= shares_export.TOLERANCE
    assert np.isneginf(answer[~mask]).all()


def test_committed_files_name_nothing_of_the_exporting_machine():
    for path in export.SYNTHETIC.iterdir():
        assert_no_local_paths(path)


def test_a_library_that_ignores_the_main_target_fails_the_vectors():
    vectors = json.loads((export.SYNTHETIC / "vectors.json").read_text())["destinations"]
    network = shares_export.evaluator(export.SYNTHETIC / export.DESTINATIONS["file"])
    for first, distant in zip(vectors[::2], vectors[1::2], strict=True):
        # the destinations at the first choice, given where the distant target was asked
        (ignoring,) = network.run(
            None,
            {
                "features": shares_export.tensor(distant["features"]),
                "plan_cell": shares_export.tensor(first["plan_cell"]),
                "on_map": shares_export.tensor(distant["on_map"]),
            },
        )
        expected = shares_export.tensor(distant["destinations"])
        on_map = np.isfinite(expected)
        assert shares_export.difference(ignoring[on_map], expected[on_map]) > (
            shares_export.TOLERANCE
        )


def test_the_distant_target_is_the_likeliest_cell_far_enough_from_the_first_choice():
    plan = torch.full((1, general.CELLS), -10.0)
    first = 3 * general.SIDE + 3
    neighbour = 3 * general.SIDE + 4  # 1,024 map units away
    diagonal = 4 * general.SIDE + 4  # 1,448
    far = 3 * general.SIDE + 5  # 2,048
    plan[0, [first, neighbour, diagonal, far]] = torch.tensor([-0.1, -0.2, -0.3, -2.0])
    assert export.distant_targets(plan, torch.tensor([first])).tolist() == [far]


def test_a_map_without_a_distant_target_is_refused():
    plan = torch.full((1, general.CELLS), float("-inf"))
    plan[0, [0, 1]] = torch.tensor([-0.1, -2.4])
    with pytest.raises(ValueError, match="no cell 1500"):
        export.distant_targets(plan, torch.tensor([0]))


def test_the_manifest_names_the_two_networks_in_place_of_horizons():
    manifest = json.loads((export.SYNTHETIC / "manifest.json").read_text())
    assert manifest["format"] == "reason8.army-general/4"
    assert manifest["answers"] == "orders"
    assert manifest["networks"]["body"]["outputs"] == ["when", "plan", "features"]
    assert manifest["networks"]["destinations"]["inputs"] == ["features", "plan_cell", "on_map"]
    assert manifest["zeroed_channels"] == ["tick"]
    # the player steps as training's steps did, every 5 s
    assert manifest["settings"]["step_frames"] == 150
    assert "horizons" not in manifest and "played_horizon" not in manifest


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda manifest: manifest.update(format="reason8.army-general/3"), "not an army orders"),
        (lambda manifest: manifest.pop("answers"), "not an army orders"),
        (
            lambda manifest: manifest["networks"]["body"].update(sha256="0" * 64),
            "orders_body.onnx: SHA-256",
        ),
        (lambda manifest: manifest.update(classes=["fighter", "raider"]), "placed classes"),
        (
            lambda manifest: manifest["networks"]["body"].update(
                outputs=["plan", "when", "features"]
            ),
            "body network's inputs or outputs",
        ),
        (
            lambda manifest: manifest["networks"]["destinations"].update(
                inputs=["features", "on_map", "plan_cell"]
            ),
            "destinations network's inputs or outputs",
        ),
        (lambda manifest: manifest["vectors"].update(tolerance=1e-6), "tolerance"),
    ],
)
def test_check_refuses_a_wrong_manifest(tmp_path, change, message):
    folder = tmp_path / "orders"
    shutil.copytree(export.SYNTHETIC, folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    change(manifest)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=message):
        export.check(folder)


def test_check_refuses_a_share_network():
    with pytest.raises(ValueError, match="not an army orders"):
        export.check(shares_export.SYNTHETIC)


def edited_copy(tmp_path, edit):
    """The synthetic export with its vectors edited and their SHA-256 in the manifest."""
    folder = tmp_path / "orders"
    shutil.copytree(export.SYNTHETIC, folder)
    vectors = json.loads((folder / "vectors.json").read_text())
    edit(vectors)
    (folder / "vectors.json").write_text(json.dumps(vectors))
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["vectors"]["sha256"] = shares_export.file_sha256(folder / "vectors.json")
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


def first_value_missing(case, name):
    case[name]["values"][0] = None


def first_on_map_value_missing(case, name):
    on_map = shares_export.tensor(case["on_map"])
    case[name]["values"][int(np.flatnonzero(on_map.ravel())[0])] = None


def destinations_like_the_first_choice_in_row(vectors, row):
    for first, distant in zip(
        vectors["destinations"][::2], vectors["destinations"][1::2], strict=True
    ):
        alike, at_first = (shares_export.tensor(pair["destinations"]) for pair in (distant, first))
        if len(alike) <= row:
            continue
        alike[row] = at_first[row]
        distant["destinations"] = shares_export.as_tensor(alike)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda vectors: first_value_missing(vectors["body"][0], "when"), "when has a missing"),
        (
            lambda vectors: first_value_missing(vectors["body"][0], "features"),
            "features has a missing",
        ),
        (
            lambda vectors: first_on_map_value_missing(vectors["body"][0], "plan"),
            "invalid reference plan",
        ),
        (
            lambda vectors: vectors["destinations"].pop(),
            "not two per moment",
        ),
        (
            lambda vectors: vectors["destinations"].__setitem__(1, vectors["destinations"][3]),
            "not the body plan's",
        ),
        # the second row's target ignored, though the first row's answer moves with it
        (
            lambda vectors: destinations_like_the_first_choice_in_row(vectors, 1),
            "cannot tell them apart",
        ),
    ],
)
def test_check_refuses_vectors_that_cannot_judge_a_library(tmp_path, edit, message):
    with pytest.raises(ValueError, match=message):
        export.check(edited_copy(tmp_path, edit))


def test_check_refuses_destinations_of_another_moment(tmp_path):
    def swap_rows(vectors):
        for distant in vectors["destinations"][1::2]:
            for name in ("features", "on_map", "destinations"):
                rows = shares_export.tensor(distant[name])
                distant[name] = shares_export.as_tensor(rows[::-1].copy())

    # the synthetic body's first case holds two moments with the same map
    folder = edited_copy(tmp_path, swap_rows)
    with pytest.raises(ValueError, match="not of their body's moment|not the body plan's"):
        export.check(folder)


def test_a_zeroed_tick_gives_the_answer_without_a_tick_whatever_the_library_sets():
    model = small_orders()
    moments = random_moments()
    inputs, on_map = torch.from_numpy(moments["inputs"]), torch.from_numpy(moments["on_map"])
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
        export.base_manifest(small_orders(**options))


def test_a_saved_network_without_heading_reads_the_manifests_channels(tmp_path):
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
    manifest = export.base_manifest(loaded)
    named = [
        *manifest["channels"]["cells"],
        *manifest["channels"]["static"],
        *manifest["channels"]["global"],
    ]
    assert "own_heading" not in named
    moments = random_moments(1)
    # as the library gives them: the manifest's channels by name, tick set
    library = moments["inputs"][:, [general.CHANNELS.index(name) for name in named]].copy()
    library[:, named.index("tick")] = 1
    export.write_networks(tmp_path, loaded, [{"inputs": library, "on_map": moments["on_map"]}])
    (when, plan, _) = shares_export.evaluator(tmp_path / export.BODY["file"]).run(
        None, {"inputs": library, "on_map": moments["on_map"]}
    )
    without_tick = torch.from_numpy(moments["inputs"]).clone()
    without_tick[:, general.CHANNELS.index("tick")] = 0
    with torch.no_grad():
        features = trained.read(without_tick.index_select(1, trained.channel_index))
        expected_when, expected_plan = trained.when_and_plan(
            features, torch.from_numpy(moments["on_map"])
        )
    on_map = moments["on_map"]
    np.testing.assert_allclose(when, expected_when.numpy(), atol=1e-5)
    np.testing.assert_allclose(plan[on_map], expected_plan.numpy()[on_map], atol=1e-5)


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


def test_the_start_rule_comes_from_the_held_out_games_of_a_step_pack(tmp_path):
    for match in (1, 2):
        (tmp_path / "validation" / str(match)).mkdir(parents=True)
        (tmp_path / "validation" / str(match) / "enemy_starts.parquet").write_bytes(b"")
    # a stray file and a game the pack does not hold do not count
    (tmp_path / "validation" / ".DS_Store").write_bytes(b"")
    (tmp_path / "validation" / "3").mkdir()
    pack = {"steps": True, "whole_games": True, "splits": {"heldout": [1, 2]}}
    assert export.start_rule(tmp_path, pack) == "map_spots"


def test_examples_whose_starts_differ_from_the_packs_record_are_refused(tmp_path):
    (tmp_path / "validation" / "1").mkdir(parents=True)
    (tmp_path / "validation" / "1" / "enemy_starts.parquet").write_bytes(b"")
    pack = {"steps": True, "whole_games": True, "starts": "script", "splits": {"heldout": [1]}}
    with pytest.raises(ValueError, match="the pack recorded 'script'"):
        export.start_rule(tmp_path, pack)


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
