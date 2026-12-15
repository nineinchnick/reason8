"""Train the learned retreat's death-risk trees and export them for the bot's general.

    uv run python -m tools.learned_retreat_train data/scratch/learned-retreat \\
        --players players-all --general data/models/army_general_v2_clean \\
        --out data/models/army_general_v2_clean_retreat

The label is the screen's (`tools/learned_retreat_screen.py`): the unit dies 2-20 s
after a hit second, fitted on the players' moments where it stayed (neither moved back
nor was ordered back within 10 s), split by game (the clean games' `train` split
against `validation` and `test`). The inputs are only what the library rebuilds in the
game (`ai/native/RetreatInputs.h`): the screen's without the damage the unit dealt and
the radar blips. Depth 3 and 6 are fitted and compared; the one with the lower held-out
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
from tools.learned_retreat_screen import CLASSES, RISK_SECONDS, deciles, health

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
)
#: Unit classes counted around a hit unit (02_seconds.sql's `is_army`) and defences.
COUNTED_CLASSES = ("raider", "assault", "artillery", "antiair", "support", "air", "naval")
DEPTHS = (3, 6)
#: Held-out log-losses closer than this count as the same: the smaller trees win.
SAME_LOSS = 0.002
DEFAULT_CUT = 0.85
THRESHOLDS = (0.5, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
#: Single precision sums of a few hundred leaves agree with XGBoost's to about this.
MARGIN_TOLERANCE = 1e-4
KEPT = (
    "game",
    "frame",
    "unit_id",
    "episode",
    "map",
    "split",
    "under_threshold",
    "crosses_threshold",
    "position_10s",
    "order_10s",
    "died_30s",
    "risk",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--players", default="players-all")
    parser.add_argument("--arms", nargs="*", default=["bot-arm0", "bot-retreat"])
    parser.add_argument("--general", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cut", type=float, default=DEFAULT_CUT)
    args = parser.parse_args(argv)

    players = moments(args.folder / args.players)
    held_out = players["split"] != "train"
    train, test = players.filter(~held_out), players.filter(held_out)
    report = {"games": games_by_map(players)}
    print(json.dumps(report["games"], indent=1))
    fit_train, fit_test = stayed(train), stayed(test)
    report["rows"] = {
        "train_moments": len(train),
        "train_stayed": len(fit_train),
        "held_out_stayed": len(fit_test),
        "held_out_rate": round(float(fit_test["risk"].mean()), 4),
    }
    arms = {name: moments(args.folder / name, role="Reason8") for name in args.arms}
    models = {}
    for depth in DEPTHS:
        started = time.time()
        model, curve = fit(fit_train, fit_test, depth, args.device)
        models[depth] = model
        report[f"depth {depth}"] = {
            "seconds": round(time.time() - started),
            **health(model, curve, fit_train),
            **scores(model, fit_test),
            "bot": {name: bot_scores(model, frame) for name, frame in arms.items()},
        }
        print(depth, json.dumps(report[f"depth {depth}"], indent=1))
    losses = {depth: report[f"depth {depth}"]["held_out_logloss"] for depth in DEPTHS}
    chosen = DEPTHS[-1] if losses[DEPTHS[0]] - losses[DEPTHS[-1]] > SAME_LOSS else DEPTHS[0]
    report["chosen_depth"] = chosen
    report["export"] = export(models[chosen], fit_test, args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "retreat_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"chosen_depth": chosen, "export": report["export"]}, indent=1))


def moments(folder: Path, role: str | None = None, alive_2s: bool = True) -> pl.DataFrame:
    """The ground and naval hit seconds the trees are fitted and read on, with only the
    columns they need: the full table does not fit in memory for every game. Units that
    die within 2 s are left out unless `alive_2s` is off."""
    connection = duckdb.connect(config={"memory_limit": "6GB", "threads": 4})
    connection.execute(
        "set variable seconds_glob = $glob", {"glob": str(folder / "seconds-*.parquet")}
    )
    connection.execute("set variable games_file = $f", {"f": str(folder / "games.parquet")})
    connection.execute("set variable teams_file = $f", {"f": str(folder / "teams.parquet")})
    connection.execute((SQL / "03_moments.sql").read_text())
    classes = ", ".join(f"'{name}'" for name in CLASSES)
    role_filter = f"and role = '{role}'" if role else ""
    alive_filter = "and not died_2s" if alive_2s else ""
    columns = ", ".join(
        f"{name}::float as {name}" if name in INPUTS else name
        for name in (*KEPT, "health_pct")
        if name not in ("risk",)
    )
    derived = {
        "front": "home_distance / nullif(home_distance + enemy_home_distance, 0)",
        "seen_balance": "with_unit_metal / (with_unit_metal + seen_enemy_metal)",
        "class_index": f"list_position([{classes}], class)",
    }
    inputs = ", ".join(
        f"({derived.get(name, name)})::float as {name}" for name in INPUTS if name != "health_pct"
    )
    return pl.from_arrow(
        connection.sql(
            f"""
            select {columns}, {inputs},
                coalesce(death_frame > frame + 60 and death_frame <= frame + {RISK_SECONDS * 30},
                    false) as risk
            from hit_seconds
            where class in ({classes}) {alive_filter} {role_filter}
            """
        ).arrow()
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


def matrix(frame: pl.DataFrame) -> xgboost.DMatrix:
    return xgboost.DMatrix(
        frame.select(INPUTS).to_numpy(),
        label=frame["risk"].cast(pl.Float32).to_numpy(),
        feature_names=list(INPUTS),
    )


def fit(train: pl.DataFrame, test: pl.DataFrame, depth: int, device: str):
    """The screen's settings (`tools.learned_retreat_screen.fit`)."""
    curve = {}
    training, held = matrix(train), matrix(test)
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
        },
        training,
        num_boost_round=600,
        evals=[(training, "train"), (held, "held_out")],
        evals_result=curve,
        verbose_eval=False,
    )
    return model, curve


def scores(model, test: pl.DataFrame) -> dict:
    predicted = model.predict(matrix(test))
    actual = test["risk"].to_numpy()
    rate = actual.mean()
    rule = test["under_threshold"].to_numpy()
    by_map = {}
    for (map_name,), part in test.with_columns(pl.Series("predicted", predicted)).group_by("map"):
        by_map[map_name] = {
            "rows": len(part),
            "auc": round(roc_auc_score(part["risk"].to_numpy(), part["predicted"].to_numpy()), 4),
        }
    return {
        "held_out_logloss": round(log_loss(actual, predicted), 4),
        "held_out_auc": round(roc_auc_score(actual, predicted), 4),
        "held_out_mean_prediction": round(float(predicted.mean()), 4),
        "base_rate_logloss": round(log_loss(actual, np.full(len(actual), rate)), 4),
        "rule_auc": round(roc_auc_score(actual, rule), 4),
        "health_auc": round(roc_auc_score(actual, -test["health_pct"].to_numpy()), 4),
        "held_out_auc_by_map": dict(sorted(by_map.items())),
    }


def bot_scores(model, frame: pl.DataFrame) -> dict:
    """The trees on the bot's own fights: how well they rate where the label can be
    measured, and how many retreats per game each cut would start (the first moment of
    a fight at or over it; in play a unit sent back is out until repaired)."""
    predicted = model.predict(matrix(frame))
    frame = frame.with_columns(pl.Series("predicted", predicted))
    games = frame["game"].n_unique()
    measured = stayed(frame)
    result = {
        "games": games,
        "moments": len(frame),
        "auc": round(
            roc_auc_score(measured["risk"].to_numpy(), measured["predicted"].to_numpy()), 4
        ),
        "rate": round(float(measured["risk"].mean()), 4),
        "mean_prediction_measured": round(float(measured["predicted"].mean()), 4),
        "calibration": deciles(measured, "predicted", "risk"),
        "retreats": {},
    }
    for threshold in THRESHOLDS:
        first = (
            frame.filter(pl.col("predicted") >= threshold)
            .sort("frame")
            .group_by("game", "unit_id", "episode")
            .first()
        )
        result["retreats"][str(threshold)] = {
            "per_game": round(len(first) / games, 1),
            "median_health": float(first["health_pct"].median() or 0),
            "rule_also_fires": round(float(first["under_threshold"].mean() or 0), 3),
            "share_of_moments_at_or_over": round(float((predicted >= threshold).mean()), 4),
        }
    return result


def export(model: xgboost.Booster, check_rows: pl.DataFrame, args) -> dict:
    """The general's folder with the retreat added (module docs)."""
    document = tree_document(model)
    sample = check_rows.sample(min(len(check_rows), 20000), seed=378).select(INPUTS).to_numpy()
    margins = tree_margins(document, sample)
    expected = model.inplace_predict(sample, predict_type="margin")
    worst = float(np.max(np.abs(margins - expected)))
    if worst > MARGIN_TOLERANCE:
        raise ValueError(f"the exported trees' margins are off XGBoost's by {worst}")
    out = args.out
    if out.resolve() == args.general.resolve():
        raise ValueError("the export goes to a folder of its own")
    if out.exists():
        shutil.rmtree(out)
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
    """Every tree as arrays of its nodes, as `tools/export_army_control.py` writes the
    player army's selection trees: a split goes left when the input is below its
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
    if int(parameters["num_feature"]) != len(INPUTS):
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
        "inputs": list(INPUTS),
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
        np.full((1, len(INPUTS)), np.nan, dtype=np.float32), predict_type="margin"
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


if __name__ == "__main__":
    main()
