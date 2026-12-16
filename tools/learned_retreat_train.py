"""Train the learned retreat's death-risk trees and export them for the bot's general.

    uv run python -m tools.learned_retreat_train data/scratch/learned-retreat \\
        --players players-all --general data/models/army_general_v2_clean \\
        --out data/models/army_general_v2_clean_retreat

The trees predict death 2-20 s after damage or exposure. They train on units that stayed (neither
moved back nor received an order to move back within 10 s), split by game (the clean games'
`train` split for fitting, `validation` for selection and `test` for final scoring).
The inputs are only what the library rebuilds in the game (`ai/native/RetreatInputs.h`): see INPUTS.
We fit depths 3 and 6. The one with the lower validation
loss is exported, depth 3 when they are within `SAME_LOSS`.

The export is the general's folder with the trees (`retreat_trees.json`, the
`reason8.army-trees/1` format `ai/native/ArmyTrees.h` evaluates) and the unit table the
inputs read (`retreat_units.json`) added to its manifest under `retreat`, with the cut
the library uses when the AI option gives none. The trees' margins are checked against
XGBoost's on held-out rows before anything is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import xgboost
from sklearn.metrics import log_loss, roc_auc_score

from reason8 import paths

CLASSES = ("raider", "assault", "artillery", "antiair", "support", "naval")
RISK_SECONDS = 20


SQL = Path(__file__).parent / "sql" / "learned_retreat"
TREES_FORMAT = "reason8.army-trees/1"
#: What the trees read, in the order of `ai/native/RetreatInputs.h`'s INPUT_NAMES.
INPUTS = (
    "health_pct",
    "health_pct_5s_before",
    "damage_1s_share",
    "damage_5s_share",
    "metal",
    "max_health",
    "speed",
    "range",
    "minute",
    "frames_into_episode",
    "side_army_metal",
    "own_army_metal",
    "side_army_units",
    "seen_enemy_army_metal",
    "seen_enemy_army_units",
    "enemy_defence_metal",
    "home_distance",
    "front",
    "seen_balance",
    "class_index",
    "enemy_in_range_metal",
    "enemy_near_range_metal",
    "outranged_enemy_metal",
    "nearest_enemy_clearance",
    "own_commander_distance",
)
LEGACY_INPUTS = INPUTS[:20]
#: Unit classes counted around a hit unit (02_seconds.sql's `is_army`) and defences.
COUNTED_CLASSES = ("raider", "assault", "artillery", "antiair", "support", "air", "naval")
DEPTHS = (3, 6)
#: Held-out log-losses closer than this count as the same: the smaller trees win.
SAME_LOSS = 0.002
DEFAULT_CUT = 0.80
#: Single precision sums of a few hundred leaves agree with XGBoost's to about this.
MARGIN_TOLERANCE = 1e-4
KEPT = (
    "game",
    "frame",
    "unit_id",
    "map",
    "split",
    "commander_screen",
    "position_10s",
    "order_10s",
    "risk",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--players", default="players-all")
    parser.add_argument("--general", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    folder = args.folder / args.players
    games = pl.read_parquet(folder / "games.parquet")
    if games["match_id"].n_unique() != len(games) or set(games["split"]) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("Expected distinct games in three splits")
    train = moments(folder, split="train")
    validation = moments(folder, split="validation")
    report = {
        "games": games_by_map(games),
        "training_rows": len(train),
        "validation_rows": len(validation),
    }
    models = {}
    for name, inputs in (("baseline", LEGACY_INPUTS), ("candidate", INPUTS)):
        models[name], report[name] = select_model(train, validation, inputs, args.device)
    del train
    report["cuts"] = validation_cuts(models["candidate"], validation)
    args.cut = report["cuts"]["overall"]["chosen"]
    report["export"] = export(models["candidate"], validation, args)
    del validation
    test = moments(folder, split="test")
    for name, model in models.items():
        report[name]["test"] = scores(model, test)
    (args.out / "retreat_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def select_model(train, validation, inputs, device):
    models = {}
    report = {}
    losses = {}
    training = matrix(train, inputs, weighted=True)
    held = matrix(validation, inputs, reference=training)
    for depth in DEPTHS:
        started = time.time()
        model, curve = fit(training, held, depth, device)
        summary = health(model, curve, train)
        models[depth] = model[: summary["best_round"]]
        losses[depth] = min(curve["held_out"]["logloss"])
        report[f"depth {depth}"] = {
            "seconds": round(time.time() - started),
            **summary,
            "best_loss": losses[depth],
            "train_loss_at_best": curve["train"]["logloss"][summary["best_round"] - 1],
        }
        print(len(inputs), depth, report[f"depth {depth}"], flush=True)
    chosen = DEPTHS[-1] if losses[DEPTHS[0]] - losses[DEPTHS[-1]] > SAME_LOSS else DEPTHS[0]
    report["chosen_depth"] = chosen
    return models[chosen], report


def validation_cuts(model, validation):
    predicted = model.inplace_predict(validation.select(INPUTS).to_numpy())
    actual = validation["risk"].to_numpy()
    near = validation["commander_screen"].to_numpy()
    report = {}
    for name, mask in (("overall", np.ones(len(actual), dtype=bool)), ("screen", near)):
        results = {}
        for cut in (0.50, 0.65, DEFAULT_CUT):
            flagged = mask & (predicted >= cut)
            correct = int((flagged & actual).sum())
            total = int(flagged.sum())
            deaths = int((mask & actual).sum())
            results[cut] = {
                "flagged": total,
                "deaths": deaths,
                "correct": correct,
                "f1": 2 * correct / max(1, total + deaths),
            }
        report[name] = {
            "rows": int(mask.sum()),
            "results": results,
            "chosen": max(results, key=lambda cut: results[cut]["f1"]),
        }
    return report


def moments(
    folder: Path, role: str | None = None, alive_2s: bool = True, *, split=None
) -> pl.DataFrame:
    """The ground and naval seconds the trees are fitted and read on, with only the
    columns they need: the full table does not fit in memory for every game. Units that
    die within 2 s are left out unless `alive_2s` is off."""
    connection = duckdb.connect(config={"memory_limit": "6GB", "threads": 4})
    connection.execute(
        "set variable seconds_glob = $glob", {"glob": str(folder / "seconds-*.parquet")}
    )
    connection.execute("set variable games_file = $f", {"f": str(folder / "games.parquet")})
    connection.execute("set variable teams_file = $f", {"f": str(folder / "teams.parquet")})
    connection.execute("set variable classes = ?", [list(CLASSES)])
    connection.execute("set variable risk_frames = ?", [RISK_SECONDS * 30])
    connection.execute("set variable require_survival = ?", [alive_2s])
    connection.execute("set variable team_role = ?", [role])
    connection.execute("set variable fit_split = ?", [split])
    connection.execute((SQL / "03_moments.sql").read_text())
    inputs = ", ".join(f"{name}::float as {name}" for name in INPUTS)
    return pl.from_arrow(
        connection.sql(f"select {', '.join(KEPT)}, {inputs} from fit_moments").to_arrow_table()
    )


def games_by_map(frame: pl.DataFrame) -> list[dict]:
    return (
        frame.group_by("map", "split")
        .agg(pl.col("game").n_unique().alias("games"))
        .sort("map", "split")
        .to_dicts()
    )


def stayed(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(~pl.col("position_10s") & ~pl.col("order_10s"))


def matrix(frame, inputs, *, weighted=False, reference=None):
    weights = None
    if weighted:
        weights = np.where(frame["damage_1s_share"].to_numpy() > 0, 1, 8).astype(np.float32)
    return xgboost.QuantileDMatrix(
        frame.select(inputs).to_numpy(),
        label=frame["risk"].cast(pl.Float32).to_numpy(),
        weight=weights,
        feature_names=list(inputs),
        ref=reference,
        nthread=4,
    )


def fit(training, held, depth: int, device: str):
    curve = {}
    model = xgboost.train(
        {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "max_depth": depth,
            "eta": 0.1,
            "subsample": 0.8,
            "min_child_weight": 50,
            "tree_method": "hist",
            "device": device,
            "nthread": 4,
        },
        training,
        num_boost_round=600,
        evals=[(training, "train"), (held, "held_out")],
        evals_result=curve,
        verbose_eval=50,
    )
    return model, curve


def scores(model, test: pl.DataFrame) -> dict:
    predicted = model.inplace_predict(test.select(model.feature_names).to_numpy())
    actual = test["risk"].to_numpy()
    hit = test["damage_1s_share"].to_numpy() > 0
    groups = {"overall": np.ones(len(test), dtype=bool), "pre_hit": ~hit, "post_hit": hit}
    for name in test["map"].unique().sort():
        groups[name] = (test["map"] == name).to_numpy()
    return {
        name: {
            "rows": int(mask.sum()),
            "logloss": float(log_loss(actual[mask], predicted[mask], labels=[False, True])),
            "auc": float(roc_auc_score(actual[mask], predicted[mask])),
            "observed": float(actual[mask].mean()),
            "predicted": float(predicted[mask].mean()),
        }
        for name, mask in groups.items()
    }


def export(model: xgboost.Booster, check_rows: pl.DataFrame, args) -> dict:
    """The general's folder with the retreat added (module docs)."""
    document = tree_document(model)
    sample = check_rows.sample(min(len(check_rows), 20000), seed=378).select(INPUTS).to_numpy()
    margins = tree_margins(document, sample)
    expected = model.inplace_predict(sample, predict_type="margin")
    worst = float(np.max(np.abs(margins - expected)))
    if not (worst <= MARGIN_TOLERANCE):
        raise ValueError(f"the exported trees' margins are off XGBoost's by {worst}")
    out = args.out
    if out.resolve() == args.general.resolve():
        raise ValueError("the export goes to a folder of its own")
    shutil.copytree(args.general, out)
    files = {
        "trees": ("retreat_trees.json", document),
        "units": ("retreat_units.json", unit_table()),
    }
    manifest = json.loads((out / "manifest.json").read_text())
    entry = {"cut": args.cut, "inputs": list(INPUTS), "risk_seconds": RISK_SECONDS}
    for key, (name, content) in files.items():
        text = json.dumps(content, indent=1, allow_nan=False) + "\n"
        (out / name).write_text(text)
        entry[key] = {"file": name, "sha256": hashlib.sha256(text.encode()).hexdigest()}
    manifest["retreat"] = entry
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "folder": str(out),
        "trees": len(document["trees"]),
        "worst_margin_difference": worst,
        "cut": args.cut,
    }


def unit_table() -> dict:
    """Every unit def the inputs count, with the class and stats the training's queries
    read (`tools.learned_retreat_data.kinds_table`)."""
    kinds = pl.read_parquet(
        paths.data_dir() / "datasets" / "army_v5" / "unit_classes.parquet"
    ).filter(pl.col("class").is_in([*COUNTED_CLASSES, "defence"]))
    return {
        "classes": list(CLASSES),
        "units": {
            row["unit_def"]: {
                "class": row["class"],
                "metal": single(row["metal"] or 0),
                "health": single(row["health"] or 0),
                "speed": single(row["speed"] or 0),
                "range": single(row["range"] or 0),
            }
            for row in kinds.sort("unit_def").iter_rows(named=True)
        },
    }


def tree_document(model: xgboost.Booster) -> dict:
    """Each tree is an array of nodes. A split goes left when the input is below its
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
    width = int(parameters["num_feature"])
    if width not in (len(LEGACY_INPUTS), len(INPUTS)):
        raise ValueError("Unexpected input width")
    trees = []
    for tree in learner["gradient_booster"]["model"]["trees"]:
        if any(tree["split_type"]) or tree["categories"]:
            raise ValueError("Categorical splits are not exported")
        left = np.array(tree["left_children"])
        leaf = left == -1
        # A split at -inf (every value goes right) or inf holds no number JSON can write;
        # the largest single-precision value sends every finite input the same way.
        conditions = np.nan_to_num(
            np.array(tree["split_conditions"], dtype=np.float32),
            posinf=np.finfo(np.float32).max,
            neginf=-np.finfo(np.float32).max,
        )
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
        "name": "retreat_risk",
        "inputs": list(INPUTS[:width]),
        "objective": "binary:logistic",
        "base_margin": single(base_margin(saved)),
        "trees": trees,
    }


def base_margin(saved: dict) -> np.float32:
    """The margin XGBoost starts every sum from: the same model with every leaf zero."""
    zeroed = json.loads(json.dumps(saved))
    for tree in zeroed["learner"]["gradient_booster"]["model"]["trees"]:
        tree["split_conditions"] = [
            0.0 if left == -1 else condition
            for left, condition in zip(tree["left_children"], tree["split_conditions"], strict=True)
        ]
    model = xgboost.Booster()
    model.load_model(bytearray(json.dumps(zeroed).encode()))
    (margin,) = model.inplace_predict(
        np.full((1, model.num_features()), np.nan, dtype=np.float32), predict_type="margin"
    )
    return np.float32(margin)


def tree_margins(document: dict, rows: np.ndarray) -> np.ndarray:
    """The trees' sums as `ai/native/ArmyTrees.h` computes them, in single precision."""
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
            at = everyone[split]
            value = rows[at, feature[node[at]]]
            lower = np.where(np.isnan(value), default_left[node[at]], value < threshold[node[at]])
            node[at] = np.where(lower, left[node[at]], right[node[at]])
        margin = margin + leaf[node]
    return margin


def single(value) -> float:
    """A single-precision number as the double that holds it exactly, which JSON keeps."""
    return float(np.float32(value))


def health(model, curve: dict, train: pl.DataFrame, metric: str = "logloss") -> dict:
    train_loss = curve["train"][metric]
    test_loss = curve["held_out"][metric]
    best = int(np.argmin(test_loss))
    parameters = sum(tree.count("\n") for tree in model.get_dump())
    return {
        "rounds": len(test_loss),
        "best_round": best + 1,
        "held_out_loss_at_100_300_600": [
            round(test_loss[min(index, len(test_loss) - 1)], 4)
            for index in (99, 299, len(test_loss) - 1)
        ],
        "held_out_gain_last_100_rounds": round(
            test_loss[max(0, len(test_loss) - 101)] - test_loss[-1], 5
        ),
        "train_loss_end": round(train_loss[-1], 4),
        "held_out_loss_end": round(test_loss[-1], 4),
        "nodes": parameters,
        "examples_per_node": round(len(train) / parameters),
    }


if __name__ == "__main__":
    main()
