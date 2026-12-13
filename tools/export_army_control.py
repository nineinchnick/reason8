"""Export the player army models for the bot's library, with test vectors.

Run `uv run python -m tools.export_army_control OUT --clock ... --map ...` (the
options name each trained model). The live army controller runs four models: when
the player first moves an army (`tools.first_army_move`), when the player acts
later and with which group (`tools.forecast_army_clock`), which units are
selected (`tools.forecast_army`) and where they go (`tools.army_map_model`). OUT
gets, format ``reason8.army-control/1`` (docs/reference/army-control-models.md):

- ``clock.onnx`` and ``first_move.onnx``, one six-frame interval per call, and
  ``destination.onnx``, one MOVE per batch row, for ONNX Runtime;
- ``selection_state.json`` and ``selection_replacement.json``, the selection
  trees in a JSON form that ``ai/native/ArmyTrees.h`` reads;
- ``vectors.json``, inputs from validation games and the outputs PyTorch and
  XGBoost give for them, checked here and by ``ai/native/test_army_models.cpp``;
- ``manifest.json``, which names the files with their SHA-256, the inputs of
  each model in order, the cutoffs and how each model trained.

The selection trees were never saved, so they are trained again here with the
recipe of `tools.forecast_army`, which is deterministic on the same rows.
`write_synthetic` writes the same files for small random models to
``tests/models/army_control``, which every build of the library checks.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import torch
import xgboost as xgb
from polars import col
from torch import nn

from tools.army_clock import END, WIDTH
from tools.army_map_data import CHANNELS, GRID, SCALE, dataset
from tools.army_map_model import ArmyMap, geometric_median
from tools.army_selection import HISTORY, KEY, STATE
from tools.army_selection import load as load_selection
from tools.first_army_move import design
from tools.forecast_army import train_selection
from tools.forecast_army_clock import HIDDEN, ROSTER, Clock, RosterClock
from tools.forecast_army_clock import load as load_windows

FORMAT = "reason8.army-control/1"
TREES_FORMAT = "reason8.army-trees/1"
ONNX_OPSET = 18
#: ONNX Runtime must give PyTorch's outputs within this much, relative to values above one.
TOLERANCE = 1e-5
#: The same for the shared center and the points around it: sixteen reweightings of a
#: thousand candidate points add up single precision's rounding (1e-4 of a 6,000-unit map
#: is under a map unit, against the 256 units of a close hit).
CENTER_TOLERANCE = 1e-4
CENTERED = ("center", "points")
SYNTHETIC = Path(__file__).resolve().parents[1] / "tests" / "models" / "army_control"
#: The clock's inputs, in the order of `tools.forecast_army_clock.features`.
CLOCK_INPUTS = [
    "start",
    "moved",
    "fought",
    "attacked",
    "formation",
    "queued",
    "same",
    "shared",
    "updates",
    "orders",
    "size",
    "spacing",
    "last_size",
    "last_frame",
    "last_move_frame",
    "dx",
    "dz",
    "no_command",
    "no_move",
    *ROSTER,
]
CLOCK_CLASSES = ["nothing", "other_command", "move_same_group", "move_new_group"]
SELECTION_INPUTS = HISTORY + STATE
#: The battlefield channels of `tools.army_map_data.pack`, in order.
MAP_CHANNELS = [
    "own_mobile",
    "own_static",
    "allied_mobile",
    "allied_static",
    "enemy_mobile",
    "enemy_static",
    "selected_positions",
    "selected_earlier_points",
    "own_start",
    "allied_starts",
    "public_starts",
]
MAP_GROUP = [
    "cell_width",
    "cell_depth",
    "anchor_x",
    "anchor_z",
    "current_x",
    "current_z",
    "home_x",
    "home_z",
    "previous_x",
    "previous_z",
]
MAP_UNIT_INPUTS = [
    "frame",
    "gap",
    "recipients",
    "previous_size",
    "shift",
    "formation",
    "orders",
    "repeat",
    "health",
    "finished_age",
    "speed",
    "range",
    "metal",
    "elapsed",
    "no_elapsed",
    "position_from_current_x",
    "position_from_current_z",
    "earlier_point_from_anchor_x",
    "earlier_point_from_anchor_z",
    "movement_x",
    "movement_z",
    "earlier_point_from_position_x",
    "earlier_point_from_position_z",
    "previous_from_current_x",
    "previous_from_current_z",
]
SELECTION_CUTOFF = 0.5
DESTINATION_INPUTS = ["grid", "group", "features", "offset", "valid"]
DESTINATION_OUTPUTS = ["logits", "correction", "layout", "center", "points"]
KEYS_FIRST = ("mean", "scale", "weights")


class ClockStep(nn.Module):
    """One interval of `RosterClock`: its memory as a GRU cell, so the caller keeps the state."""

    def __init__(self, clock: RosterClock):
        super().__init__()
        self.clock = clock

    def forward(self, history, state):
        base = self.clock.base
        commands, roster = history[:, : -len(ROSTER)], history[:, -len(ROSTER) :]
        state = gru_cell(base.memory, base.encode(commands), state)
        logits = base.decode(state)
        change = self.clock.adjust(torch.cat([roster, logits], dim=-1))
        logits = torch.cat([logits[:, :2], logits[:, 2:] + change], dim=-1)
        return logits, logits.softmax(-1), state


class FirstMove(nn.Module):
    """`tools.first_army_move.predict` on the clock's inputs, in single precision."""

    def __init__(self, mean, scale, weights):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.register_buffer("weights", torch.tensor(weights[1:], dtype=torch.float32))
        self.register_buffer("bias", torch.tensor(weights[0], dtype=torch.float32))

    def forward(self, history):
        values, available = design(history)
        logits = ((values - self.mean) / self.scale) @ self.weights + self.bias
        return logits.sigmoid() * available


class Destination(nn.Module):
    """`ArmyMap` with the shared center and every unit's point, as the scorers place them."""

    def __init__(self, model: ArmyMap):
        super().__init__()
        self.model = model

    def forward(self, grid, group, features, offset, valid):
        outputs = self.model(grid, group, features, offset, valid)
        center = geometric_median(outputs, group, self.model.cells)
        logits, correction, layout = outputs
        return logits, correction, layout, center, center[:, None] + layout * SCALE


def gru_cell(memory: nn.GRU, values, state):
    weights = values @ memory.weight_ih_l0.T + memory.bias_ih_l0
    recurrent = state @ memory.weight_hh_l0.T + memory.bias_hh_l0
    reset_in, update_in, new_in = weights.chunk(3, -1)
    reset_state, update_state, new_state = recurrent.chunk(3, -1)
    reset = torch.sigmoid(reset_in + reset_state)
    update = torch.sigmoid(update_in + update_state)
    candidate = torch.tanh(new_in + reset * new_state)
    return (1 - update) * candidate + update * state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="a new directory for the files")
    parser.add_argument("--clock", type=Path, required=True, help="RosterClock memory.pt")
    parser.add_argument("--clock-report", type=Path, required=True, help="its memory.json")
    parser.add_argument(
        "--first-move", type=Path, required=True, help="tools.first_army_move result JSON"
    )
    parser.add_argument(
        "--windows", type=Path, required=True, help="tools.army_clock_roster output"
    )
    parser.add_argument(
        "--selection-orders", type=Path, required=True, help="orders the trees learn from"
    )
    parser.add_argument("--map", type=Path, required=True, help="ArmyMap(True, True) weights")
    parser.add_argument("--map-report", type=Path, required=True, help="its training JSON")
    parser.add_argument("--map-orders", type=Path, required=True, help="orders of the map fit")
    parser.add_argument(
        "--map-inputs", type=Path, required=True, help="starts.parquet, points/, visibility/"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    export(args)
    print(json.dumps(check(args.out), indent=1))


def export(args):
    manifest = {"format": FORMAT, "interval_frames": WIDTH, "end_frame": END}
    clock = load_clock(args.clock)
    rows, inputs, _ = load_windows(args.windows, "validation", "cpu", roster=True)
    sequences = clock_sequences(inputs, rows, players=2, steps=1800)
    manifest["clock"] = {
        **write_clock(args.out, clock, sequences),
        "source": source(args.clock),
        "cutoffs": json.loads(args.clock_report.read_text())["cutoffs"],
        "health": clock_health(json.loads(args.clock_report.read_text())),
    }
    first = json.loads(args.first_move.read_text())
    first_model = FirstMove(first["mean"], first["scale"], first["weights"])
    first_rows = inputs[:4, :1800].reshape(-1, inputs.shape[-1])
    manifest["first_move"] = {
        **write_first_move(args.out, first_model, first_rows, first),
        "source": source(args.first_move),
        "health": {
            "values": len(first["weights"]),
            "eligible_intervals": first["train"]["eligible_intervals"],
            "train_interval_loss": first["train"]["interval_loss"],
            "validation_interval_loss": first["first"]["interval_loss"],
        },
    }
    splits = load_selection(args.selection_orders)
    manifest["selection"] = write_selection(args.out, splits)
    model = load_map(args.map)
    data = dataset(args.map_orders, args.map_inputs, "validation", "cpu", pilot=True)
    manifest["destination"] = {
        **write_destination(args.out, model, destination_cases(data)),
        "source": source(args.map),
        "health": map_health(json.loads(args.map_report.read_text()), model),
    }
    write_manifest(args.out, manifest)


def check(directory: Path) -> dict:
    """Recompute every vector from the files alone: the ONNX graphs with ONNX's reference
    evaluator, the trees with `tree_margins`. Raises when one differs."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["format"] != FORMAT:
        raise ValueError(f"{directory}: not an army control export")
    for entry in [*model_entries(manifest), manifest["vectors"]]:
        if file_sha256(directory / entry["file"]) != entry["sha256"]:
            raise ValueError(f"{entry['file']}: SHA-256 differs from the manifest")
    vectors = json.loads((directory / manifest["vectors"]["file"]).read_text())
    report = {}
    clock = evaluator(directory / manifest["clock"]["file"])
    worst = 0.0
    for sequence in vectors["clock"]:
        history = tensor(sequence["history"])
        state = np.zeros((history.shape[0], HIDDEN), dtype=np.float32)
        for step in range(history.shape[1]):
            logits, probabilities, state = clock.run(
                None, {"history": history[:, step], "state": state}
            )
            worst = max(
                worst,
                difference(logits, tensor(sequence["logits"])[:, step]),
                difference(probabilities, tensor(sequence["probabilities"])[:, step]),
            )
    report["clock"] = require(worst, "clock")
    first = evaluator(directory / manifest["first_move"]["file"])
    (probability,) = first.run(None, {"history": tensor(vectors["first_move"]["history"])})
    report["first_move"] = require(
        difference(probability, tensor(vectors["first_move"]["probability"])), "first_move"
    )
    for name in ("state", "replacement"):
        document = json.loads((directory / manifest["selection"][name]["file"]).read_text())
        case = vectors["selection"][name]
        margin, probability = tree_margins(document, tensor(case["rows"]))
        if not np.array_equal(margin, tensor(case["margin"])):
            raise ValueError(f"selection {name}: margins differ from XGBoost's")
        report[f"selection_{name}"] = float(np.abs(probability - tensor(case["probability"])).max())
    destination = evaluator(directory / manifest["destination"]["file"])
    worst = {"network": 0.0, "center": 0.0}
    for case in vectors["destination"]:
        outputs = destination.run(None, {name: tensor(case[name]) for name in DESTINATION_INPUTS})
        for name, value in zip(DESTINATION_OUTPUTS, outputs, strict=True):
            part = "center" if name in CENTERED else "network"
            worst[part] = max(worst[part], difference(value, tensor(case[name])))
    report["destination"] = require(worst["network"], "destination")
    report["destination_center"] = require(worst["center"], "destination center", CENTER_TOLERANCE)
    return report


def write_synthetic(directory: Path = SYNTHETIC, seed: int = 378) -> None:
    """Small random models of every kind with random inputs, for the library's tests."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"format": FORMAT, "interval_frames": WIDTH, "end_frame": END}
    clock = RosterClock(Clock(len(CLOCK_INPUTS) - len(ROSTER), True))
    for parameter in clock.adjust.parameters():
        nn.init.normal_(parameter, std=0.3)
    clock.eval()
    history = synthetic_history(rng, 2, 40)
    manifest["clock"] = {
        **write_clock(directory, clock, history),
        "cutoffs": {"move": 0.25, "switch": 0.2},
    }
    weights = rng.normal(size=13).tolist()
    first = FirstMove(rng.normal(size=12).tolist(), rng.uniform(0.5, 2, 12).tolist(), weights)
    rows = torch.from_numpy(synthetic_history(rng, 1, 24)[0])
    manifest["first_move"] = write_first_move(directory, first, rows, None)
    splits = synthetic_selection(rng)
    manifest["selection"] = write_selection(directory, splits, rounds=6, leaves=7)
    model = ArmyMap(True, True)
    nn.init.normal_(model.last_group.weight, std=0.3)
    model.eval()
    manifest["destination"] = write_destination(
        directory, model, [synthetic_destination(rng, 2, 3), synthetic_destination(rng, 1, 1)]
    )
    write_manifest(directory, manifest)


def load_clock(path: Path) -> RosterClock:
    clock = RosterClock(Clock(len(CLOCK_INPUTS) - len(ROSTER), True))
    clock.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return clock.eval()


def load_map(path: Path) -> ArmyMap:
    model = ArmyMap(True, True)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def clock_sequences(inputs, rows, players, steps):
    """The first `steps` intervals of the validation players with the most MOVEs in them,
    counting a change of group twice."""
    labels = rows["label"].to_numpy().reshape(inputs.shape[0], -1)[:, :steps]
    moves = (labels >= 2).sum(1) + (labels == 3).sum(1)
    chosen = np.argsort(-moves, kind="stable")[:players]
    return inputs[chosen, :steps].numpy()


def write_clock(directory, clock: RosterClock, history: np.ndarray) -> dict:
    if history.shape[-1] != len(CLOCK_INPUTS):
        raise ValueError("Unexpected clock input width")
    step = ClockStep(clock)
    sample = torch.from_numpy(history[:, 0])
    state = torch.zeros(history.shape[0], HIDDEN)
    export_onnx(
        step,
        (sample, state),
        directory / "clock.onnx",
        ["history", "state"],
        ["logits", "probabilities", "next_state"],
        {"history": {0: "batch"}, "state": {0: "batch"}},
    )
    with torch.no_grad():
        logits, _ = clock(torch.from_numpy(history))
    vectors = [
        {
            "history": as_tensor(history),
            "logits": as_tensor(logits.numpy()),
            "probabilities": as_tensor(logits.softmax(-1).numpy()),
        }
    ]
    write_vectors(directory, "clock", vectors)
    return {
        "file": "clock.onnx",
        "inputs": {"history": CLOCK_INPUTS, "state": HIDDEN},
        "outputs": {
            "logits": CLOCK_CLASSES,
            "probabilities": CLOCK_CLASSES,
            "next_state": HIDDEN,
        },
    }


def write_first_move(directory, model: FirstMove, history: torch.Tensor, fitted) -> dict:
    export_onnx(
        model,
        (history,),
        directory / "first_move.onnx",
        ["history"],
        ["probability"],
        {"history": {0: "batch"}},
    )
    if fitted is None:
        with torch.no_grad():
            expected = model(history).numpy()
    else:
        # The fit's own double-precision formula, not the exported module.
        values, available = design(history)
        mean, scale, weights = (torch.tensor(fitted[name]).double() for name in KEYS_FIRST)
        logits = ((values.double() - mean) / scale) @ weights[1:] + weights[0]
        expected = (logits.sigmoid() * available).float().numpy()
    write_vectors(
        directory,
        "first_move",
        {"history": as_tensor(history.numpy()), "probability": as_tensor(expected)},
    )
    return {
        "file": "first_move.onnx",
        "inputs": {"history": CLOCK_INPUTS},
        "outputs": {"probability": "chance of the first MOVE in this interval"},
    }


def write_selection(directory, splits, rounds=60, leaves=15) -> dict:
    """Train the state and replacement trees as `tools.forecast_army.predict` does."""
    (train_steps, train_rows), (validation_steps, validation_rows) = (
        splits["train"],
        splits["validation"],
    )

    def switches(steps, rows):
        return rows.join(
            steps.filter(col("disjoint")).select(KEY), on=KEY, how="semi", maintain_order="left"
        )

    result = {"inputs": SELECTION_INPUTS, "cutoff": SELECTION_CUTOFF}
    fits = {
        "state": (train_rows, validation_rows),
        "replacement": (
            switches(train_steps, train_rows),
            switches(validation_steps, validation_rows),
        ),
    }
    for name, (train, validation) in fits.items():
        model, _, losses = train_selection(
            name, train, validation, SELECTION_INPUTS, rounds=rounds, leaves=leaves
        )
        document = tree_document(model, name)
        path = directory / f"selection_{name}.json"
        path.write_text(json.dumps(document, separators=(",", ":")) + "\n")
        check_trees(document, model, validation_rows)
        rows = selection_vectors(validation_rows)
        margin, probability = xgboost_outputs(model, rows)
        write_vectors(
            directory,
            ("selection", name),
            {
                "rows": as_tensor(rows),
                "margin": as_tensor(margin),
                "probability": as_tensor(probability),
            },
        )
        result[name] = {
            "file": path.name,
            "health": {
                "training_rows": len(train),
                "training_moves": train.select(pl.struct(KEY).n_unique()).item(),
                "leaves": sum(
                    feature == -1 for tree in document["trees"] for feature in tree["feature"]
                ),
                "train_loss_at": selected_rounds(losses["train"]["logloss"]),
                "validation_loss_at": selected_rounds(losses["validation"]["logloss"]),
            },
        }
    return result


def tree_document(model: xgb.Booster, name: str) -> dict:
    """Every tree as arrays of its nodes: a split goes left when the input is below its
    threshold, or is missing and its default is left; a leaf holds its value."""
    saved = json.loads(model.save_raw("json"))
    learner = saved["learner"]
    parameters = learner["learner_model_param"]
    if (
        learner["objective"]["name"] != "binary:logistic"
        or parameters["num_class"] != "0"
        or parameters["num_target"] != "1"
        or learner["gradient_booster"]["model"]["gbtree_model_param"]["num_parallel_tree"] != "1"
    ):
        raise ValueError("Only single binary logistic tree ensembles are exported")
    if int(parameters["num_feature"]) != len(SELECTION_INPUTS):
        raise ValueError("Unexpected selection input width")
    trees = []
    for tree in learner["gradient_booster"]["model"]["trees"]:
        if any(tree["split_type"]) or tree["categories"]:
            raise ValueError("Categorical splits are not exported")
        left = np.array(tree["left_children"])
        leaf = left == -1
        conditions = np.array(tree["split_conditions"], dtype=np.float32)
        trees.append(
            {
                "feature": np.where(leaf, -1, tree["split_indices"]).tolist(),
                "threshold": [single(value) for value in np.where(leaf, 0, conditions)],
                "left": left.tolist(),
                "right": tree["right_children"],
                "default_left": [bool(value) for value in tree["default_left"]],
                "leaf": [single(value) for value in np.where(leaf, conditions, 0)],
            }
        )
    return {
        "format": TREES_FORMAT,
        "name": name,
        "inputs": SELECTION_INPUTS,
        "objective": "binary:logistic",
        "base_margin": single(base_margin(saved)),
        "trees": trees,
    }


def base_margin(saved: dict) -> np.float32:
    """The margin XGBoost starts every sum from. The saved base score is a rounded decimal
    of a probability, so ask XGBoost itself: the same model with every leaf zero."""
    zeroed = json.loads(json.dumps(saved))
    for tree in zeroed["learner"]["gradient_booster"]["model"]["trees"]:
        tree["split_conditions"] = [
            0.0 if left == -1 else condition
            for left, condition in zip(tree["left_children"], tree["split_conditions"], strict=True)
        ]
    model = xgb.Booster()
    model.load_model(bytearray(json.dumps(zeroed).encode()))
    width = int(saved["learner"]["learner_model_param"]["num_feature"])
    (margin,) = model.inplace_predict(
        np.full((1, width), np.nan, dtype=np.float32), predict_type="margin"
    )
    return np.float32(margin)


def tree_margins(document: dict, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The trees' sum and its probability as XGBoost computes them, in single precision:
    the base margin first, then each tree's leaf in order."""
    rows = np.asarray(rows, dtype=np.float32)
    margin = np.full(len(rows), np.float32(document["base_margin"]), dtype=np.float32)
    everyone = np.arange(len(rows))
    for tree in document["trees"]:
        feature = np.array(tree["feature"])
        threshold = np.array(tree["threshold"], dtype=np.float32)
        left, right = np.array(tree["left"]), np.array(tree["right"])
        default_left = np.array(tree["default_left"])
        leaf = np.array(tree["leaf"], dtype=np.float32)
        node = np.zeros(len(rows), dtype=np.int64)
        while (split := feature[node] >= 0).any():
            value = rows[everyone, np.maximum(feature[node], 0)]
            lower = np.where(np.isnan(value), default_left[node], value < threshold[node])
            node = np.where(split, np.where(lower, left[node], right[node]), node)
        margin = (margin + leaf[node]).astype(np.float32)
    probability = (np.float32(1) / (np.float32(1) + np.exp(-margin))).astype(np.float32)
    return margin, probability


def check_trees(document: dict, model: xgb.Booster, rows: pl.DataFrame) -> None:
    inputs = rows.select(SELECTION_INPUTS).to_numpy().astype(np.float32)
    margin, _ = tree_margins(document, inputs)
    expected, _ = xgboost_outputs(model, inputs)
    if not np.array_equal(margin, expected):
        raise ValueError(f"{document['name']}: exported trees differ from XGBoost")


def xgboost_outputs(model: xgb.Booster, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    margin = model.inplace_predict(rows, predict_type="margin").astype(np.float32)
    return margin, model.inplace_predict(rows).astype(np.float32)


def selection_vectors(rows: pl.DataFrame, decisions=40) -> np.ndarray:
    """Every candidate of the first decisions, and some rows with missing inputs."""
    keys = rows.select(KEY).unique(maintain_order=True).head(decisions)
    first = rows.join(keys, on=KEY, how="semi", maintain_order="left")
    missing = rows.filter(pl.any_horizontal(col(SELECTION_INPUTS).is_null())).head(64)
    return pl.concat([first, missing]).select(SELECTION_INPUTS).to_numpy().astype(np.float32)


def selected_rounds(losses):
    return {
        str(round_): losses[round_ - 1]
        for round_ in (len(losses) // 3, 2 * len(losses) // 3, len(losses))
    }


def destination_cases(data, size=4):
    """Batches of validation MOVEs as `Dataset.batches` pads them, from the smallest groups
    to the largest."""
    batches = list(data.batches(size))
    chosen = sorted({0, len(batches) // 2, 9 * len(batches) // 10, len(batches) - 1})
    return [
        {
            "grid": batches[index][0]["grid"].numpy(),
            "group": batches[index][0]["group"].numpy(),
            "features": batches[index][0]["features"].numpy(),
            "offset": batches[index][0]["offset"].numpy(),
            "valid": batches[index][1].numpy(),
        }
        for index in chosen
    ]


def write_destination(directory, model: ArmyMap, cases) -> dict:
    module = Destination(model).eval()
    sample = tuple(torch.from_numpy(cases[0][name]) for name in DESTINATION_INPUTS)
    batch, units = "batch", "units"
    export_onnx(
        module,
        sample,
        directory / "destination.onnx",
        DESTINATION_INPUTS,
        DESTINATION_OUTPUTS,
        {
            "grid": {0: batch},
            "group": {0: batch},
            "features": {0: batch, 1: units},
            "offset": {0: batch, 1: units},
            "valid": {0: batch, 1: units},
        },
    )
    vectors = []
    for case in cases:
        with torch.no_grad():
            outputs = module(*(torch.from_numpy(case[name]) for name in DESTINATION_INPUTS))
        vectors.append(
            {name: as_tensor(case[name]) for name in DESTINATION_INPUTS}
            | {
                name: as_tensor(value.numpy())
                for name, value in zip(DESTINATION_OUTPUTS, outputs, strict=True)
            }
        )
    write_vectors(directory, "destination", vectors)
    return {
        "file": "destination.onnx",
        "grid": GRID,
        "scale": SCALE,
        "inputs": {
            "grid": MAP_CHANNELS,
            "group": MAP_GROUP,
            "features": MAP_UNIT_INPUTS,
            "offset": ["earlier_point_from_anchor_x", "earlier_point_from_anchor_z"],
            "valid": "unit slot holds a selected unit",
        },
        "outputs": {
            "logits": GRID * GRID,
            "correction": ["cell_x", "cell_z"],
            "layout": ["x", "z"],
            "center": ["x", "z"],
            "points": ["x", "z"],
        },
    }


def export_onnx(module, args, path, input_names, output_names, dynamic):
    import onnx

    program = torch.onnx.export(
        module.eval(),
        args,
        input_names=input_names,
        output_names=output_names,
        opset_version=ONNX_OPSET,
        dynamo=True,
        external_data=False,
        dynamic_shapes=tuple(dynamic.get(name) for name in input_names),
    )
    proto = program.model_proto
    onnx.checker.check_model(proto)
    path.write_bytes(proto.SerializeToString())


def write_vectors(directory, key, value):
    path = directory / "vectors.json"
    vectors = json.loads(path.read_text()) if path.exists() else {}
    if isinstance(key, tuple):
        vectors.setdefault(key[0], {})[key[1]] = value
    else:
        vectors[key] = value
    path.write_text(json.dumps(vectors, separators=(",", ":")) + "\n")


def write_manifest(directory, manifest):
    for entry in model_entries(manifest):
        entry["sha256"] = file_sha256(directory / entry["file"])
    manifest["vectors"] = {
        "file": "vectors.json",
        "sha256": file_sha256(directory / "vectors.json"),
        "tolerance": TOLERANCE,
        "center_tolerance": CENTER_TOLERANCE,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


def model_entries(manifest):
    return [
        manifest["clock"],
        manifest["first_move"],
        manifest["selection"]["state"],
        manifest["selection"]["replacement"],
        manifest["destination"],
    ]


def clock_health(report):
    passes = report["passes"]
    return {
        "trained_values": report["parameters"],
        "passes": len(passes),
        "train_loss_by_pass": [round(entry["training"], 5) for entry in passes],
        "validation_loss_by_pass": [round(entry["validation"], 5) for entry in passes],
        "final_train_loss": report["final_train"],
    }


def map_health(report, model):
    history = report["history"]
    return {
        "values": sum(parameter.numel() for parameter in model.parameters()),
        "passes": len(history),
        "train_cell_loss_by_pass": [round(entry["learning"]["cell"], 4) for entry in history],
        "validation_cell_loss_by_pass": [
            round(entry["validation"]["cell"], 4) for entry in history
        ],
    }


def source(path: Path) -> dict:
    return {"name": path.name, "sha256": file_sha256(path)}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_tensor(values) -> dict:
    values = np.asarray(values)
    if values.dtype == np.bool_:
        flat = values.astype(int).ravel().tolist()
    elif np.issubdtype(values.dtype, np.integer):
        flat = values.ravel().tolist()
    else:
        flat = [None if math.isnan(value) else single(value) for value in values.ravel()]
    return {"dtype": dtype_name(values.dtype), "shape": list(values.shape), "values": flat}


def tensor(document: dict) -> np.ndarray:
    values = [math.nan if value is None else value for value in document["values"]]
    return np.array(values, dtype=document["dtype"]).reshape(document["shape"])


def dtype_name(dtype) -> str:
    return {"bool": "bool", "uint8": "uint8", "float32": "float32"}[np.dtype(dtype).name]


def single(value) -> float:
    """A single-precision number as the double that holds it exactly, which JSON keeps."""
    return float(np.float32(value))


def evaluator(path: Path):
    from onnx.reference import ReferenceEvaluator

    return ReferenceEvaluator(str(path))


def difference(actual, expected) -> float:
    """The largest error, relative to the expected value where that is above one: map
    coordinates in the thousands carry single precision's relative rounding."""
    expected = np.asarray(expected, dtype=np.float64)
    error = np.abs(np.asarray(actual, dtype=np.float64) - expected)
    return float((error / np.maximum(1, np.abs(expected))).max())


def require(worst: float, name: str, tolerance: float = TOLERANCE) -> float:
    if not worst <= tolerance:
        raise ValueError(f"{name}: ONNX differs from PyTorch by {worst}")
    return worst


def synthetic_history(rng, players, steps) -> np.ndarray:
    commands = len(CLOCK_INPUTS) - len(ROSTER)
    values = np.zeros((players, steps, len(CLOCK_INPUTS)), dtype=np.float32)
    values[..., 0] = np.arange(steps) * WIDTH / END
    values[..., 1:commands] = rng.uniform(0, 2, (players, steps, commands - 1))
    values[..., commands:] = rng.uniform(0, 4, (players, steps, len(ROSTER)))
    # One interval with no units: the first move cannot happen there.
    values[0, 1, commands : commands + 2] = 0
    return values


def synthetic_selection(rng):
    def split(decisions):
        rows = []
        for decision in range(decisions):
            units = int(rng.integers(1, 6))
            for unit in range(units):
                rows.append((0, 0, decision, unit, *rng.normal(size=len(SELECTION_INPUTS))))
        frame = pl.DataFrame(
            rows, schema=[*KEY, "unit_id", *SELECTION_INPUTS], orient="row"
        ).with_columns(col(SELECTION_INPUTS).cast(pl.Float32))
        frame = frame.with_columns(
            (col("frame") + col("x") > 0).alias("selected"),
            pl.len().over(KEY).alias("roster"),
            pl.when(col("gap") > 1).then(None).otherwise(col("gap")).alias("gap"),
        )
        steps = (
            frame.select(KEY)
            .unique(maintain_order=True)
            .with_columns((col("step_index") % 2 == 0).alias("disjoint"))
        )
        return steps, frame

    return {"train": split(300), "validation": split(20)}


def synthetic_destination(rng, batch, units) -> dict:
    valid = np.zeros((batch, units), dtype=bool)
    for row in range(batch):
        valid[row, : rng.integers(1, units + 1)] = True
    return {
        "grid": rng.integers(0, 4, (batch, CHANNELS, GRID, GRID)).astype(np.uint8),
        "group": np.column_stack(
            [np.full((batch, 2), 200.0), rng.uniform(0, 6400, (batch, 8))]
        ).astype(np.float32),
        "features": rng.normal(size=(batch, units, len(MAP_UNIT_INPUTS))).astype(np.float32),
        "offset": rng.normal(size=(batch, units, 2)).astype(np.float32),
        "valid": valid,
    }


if __name__ == "__main__":
    main()
