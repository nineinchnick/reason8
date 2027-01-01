"""The graph ``ai/native/test_unified_controller.cpp`` plays: it has the inputs and answers of
the player network, and its test says what it answers through the game's numbers."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from tests.portable import assert_no_local_paths

FOLDER = Path(__file__).with_name("unified_player")
GRAPH = FOLDER / "scripted.onnx"

ACTIONS = 28
WIND = 11  # its share of 25 names the action
METAL_SHARE = 2  # of the storage: over a half the camera jumps
METAL_EXCESS = 5  # 0: sharp action logits (deterministic); ~1.0: soft logits for retry sampling
ENERGY_SHARE = 7  # over a half the last selection is kept
ENERGY_EXCESS = 10  # over a half the place is in the viewport, and not off the screen
OFF_SCREEN = 256
PRESENT_OWN = 22
PRESENT_TARGET = 14
INPUTS = {
    "global_x": (TensorProto.FLOAT, [1, 50]),
    "minimap": (TensorProto.FLOAT, [1, 12, 12, 15]),
    "vp_grid": (TensorProto.FLOAT, [1, 16, 16, 6]),
    "mem": (TensorProto.FLOAT, [1, 16, 21]),
    "own_feat": (TensorProto.FLOAT, [1, 64, 23]),
    "own_def": (TensorProto.INT64, [1, 64]),
    "tgt_feat": (TensorProto.FLOAT, [1, 64, 15]),
    "tgt_def": (TensorProto.INT64, [1, 64]),
    "chosen_seed": (TensorProto.INT64, [1]),
    "chosen_sel": (TensorProto.FLOAT, [1, 64]),
    "chosen_act": (TensorProto.INT64, [1]),
    "chosen_built": (TensorProto.INT64, [1]),
}


def scripted_graph(unit_defs: int, delays: int, distances: int) -> onnx.ModelProto:
    """Always the shortest pause, every slotted unit and target in the order of the slots, and
    the buildable type with the lowest id."""
    nodes = []
    constants = []

    def constant(name: str, values: np.ndarray | list) -> str:
        array = np.asarray(values, dtype=np.int64 if name.endswith("_at") else np.float32)
        constants.append(numpy_helper.from_array(array, name))
        return name

    def answer(name: str, values: np.ndarray | list) -> None:
        nodes.append(helper.make_node("Identity", [constant(f"{name}_value", values)], [name]))

    def column(source: str, name: str, index: int) -> str:
        nodes.append(
            helper.make_node("Gather", [source, constant(f"{name}_at", index)], [name], axis=-1)
        )
        return name

    def first(size: int, chosen: int) -> np.ndarray:
        return 50.0 * np.eye(1, size, chosen)

    def over_a_half(name: str, index: int) -> None:
        share = column("global_x", f"{name}_share", index)
        nodes.append(
            helper.make_node("Sub", [share, constant(f"{name}_half", 0.5)], [f"{name}_over"])
        )
        nodes.append(
            helper.make_node("Mul", [f"{name}_over", constant(f"{name}_scale", 1000.0)], [name])
        )

    def by_slot(
        name: str, source: str, present: int, slots: int, absent: float, step: float = 0.01
    ) -> None:
        there = column(source, f"{name}_there", present)
        falling = constant(f"{name}_falling", (absent - np.arange(slots) * step)[None])
        nodes.append(
            helper.make_node(
                "Mul", [there, constant(f"{name}_worth", 1 - absent)], [f"{name}_raised"]
            )
        )
        nodes.append(helper.make_node("Add", [f"{name}_raised", falling], [name]))

    answer("delay_logits", first(delays, 0))
    over_a_half("cam_jump_logit", METAL_SHARE)
    answer("cam_cell_logits", first(144, 13))
    answer("cam_dist_logits", first(distances, 2))
    over_a_half("keep_sel_logit", ENERGY_SHARE)
    by_slot("seed_logits", "own_feat", PRESENT_OWN, 64, -10000.0, step=50.0)
    by_slot("sel_logits", "own_feat", PRESENT_OWN, 64, -1.0)
    wind = column("global_x", "wind", WIND)
    nodes.append(helper.make_node("Mul", [wind, constant("wind_scale", 25.0)], ["asked"]))
    nodes.append(
        helper.make_node("Sub", ["asked", constant("actions", np.arange(ACTIONS)[None])], ["off"])
    )
    nodes.append(helper.make_node("Abs", ["off"], ["distance"]))
    excess = column("global_x", "excess", METAL_EXCESS)
    nodes.append(helper.make_node("Mul", [excess, constant("excess_drop", 49.0)], ["drop"]))
    nodes.append(helper.make_node("Sub", [constant("sharp_base", 50.0), "drop"], ["sharpness"]))
    nodes.append(helper.make_node("Mul", ["distance", "sharpness"], ["scaled_distance"]))
    nodes.append(helper.make_node("Neg", ["scaled_distance"], ["act_logits"]))
    answer("shift_logit", [-100.0])
    answer("built_logits", -25.0 * np.arange(unit_defs)[None])
    answer("tbldg_logits", first(unit_defs, 3))
    answer("pt1", [[0.5, 0.5]])
    answer("pt2", [[0.6, 0.5]])
    answer("log_r", [0.0])
    by_slot("tgt_logits", "tgt_feat", PRESENT_TARGET, 64, -10000.0)
    over_a_half("in_viewport", ENERGY_EXCESS)
    liked = np.zeros((1, 257))
    liked[0, [136, 137]] = [1.0, 0.9]  # right below the middle of the screen, and beside it
    nodes.append(
        helper.make_node("Mul", ["in_viewport", constant("liked_cells", liked)], ["cell_scores"])
    )
    nodes.append(
        helper.make_node(
            "Add",
            ["cell_scores", constant("off_screen", first(257, OFF_SCREEN))],
            ["pt1_grid_logits"],
        )
    )
    answer("pt1_cell_off", np.full((1, 256, 2), 0.5, dtype=np.float32))

    outputs = {
        "delay_logits": [1, delays],
        "cam_jump_logit": [1],
        "cam_cell_logits": [1, 144],
        "cam_dist_logits": [1, distances],
        "keep_sel_logit": [1],
        "seed_logits": [1, 64],
        "sel_logits": [1, 64],
        "act_logits": [1, ACTIONS],
        "shift_logit": [1],
        "built_logits": [1, unit_defs],
        "tbldg_logits": [1, unit_defs],
        "pt1": [1, 2],
        "pt2": [1, 2],
        "log_r": [1],
        "tgt_logits": [1, 64],
        "pt1_grid_logits": [1, 257],
        "pt1_cell_off": [1, 256, 2],
    }
    graph = helper.make_graph(
        nodes,
        "scripted_player",
        [
            helper.make_tensor_value_info(name, kind, shape)
            for name, (kind, shape) in INPUTS.items()
        ],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in outputs.items()
        ],
        constants,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)


def graph_of(manifest: dict) -> onnx.ModelProto:
    return scripted_graph(
        len(manifest["unit_defs"]),
        len(manifest["delay_edges_frames"]) + 1,
        len(manifest["dist_edges_elmos"]) + 1,
    )


def test_the_committed_graph_is_the_one_made_here():
    graph = graph_of(json.loads((FOLDER / "scripted.json").read_text()))
    onnx.checker.check_model(graph)
    assert onnx.load(GRAPH) == graph


def test_each_manifest_names_the_bytes_of_its_graph():
    for name in ("scripted", "small"):
        manifest = json.loads((FOLDER / f"{name}.json").read_text())
        graph = FOLDER / manifest["onnx_file"]
        assert hashlib.sha256(graph.read_bytes()).hexdigest() == manifest["onnx_sha256"]


def test_the_files_name_no_local_path():
    files = sorted(FOLDER.iterdir())
    assert len(files) == 5
    for path in files:
        assert_no_local_paths(path)
