"""Train the learned retreat's death-risk trees and export them for the bot's general.

    uv run python -m tools.learned_retreat_train data/scratch/learned-retreat \\
        --players players-all --general data/models/army_general_v2_clean \\
        --out data/models/army_general_v2_clean_retreat

The trees predict death 2-20 s after a hit. They train on units that stayed (neither
moved back nor received an order to move back within 10 s), split by game (the clean games'
`train` split
against `validation` and `test`). The inputs are only what the library rebuilds in the
game (`ai/native/RetreatInputs.h`): see INPUTS.
We fit depths 3 and 6. The one with the lower held-out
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

from reason8.army import general_export, retreat_trees
from reason8.army.retreat_trees import INPUTS, TREES_FORMAT, tree_margins
from reason8.bot import provenance
from tools import learned_retreat_data, learned_retreat_fights

CLASSES = ("raider", "assault", "artillery", "antiair", "support", "naval")
RISK_SECONDS = 20

SQL = Path(__file__).parent / "sql" / "learned_retreat"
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
    parser.add_argument("--policy", type=Path, help="policy table for unit classes")
    parser.add_argument(
        "--published", type=Path, help="final model folder to name in the report after moving it"
    )
    parser.add_argument("--spill", type=Path, help="temporary directory for the query")
    parser.add_argument("--device", default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--workers", action="store_true", help="extend an existing army retreat")
    parser.add_argument("--bot", type=Path, help="also check a worker extract of bot games")
    mode.add_argument("--cut", type=float, default=DEFAULT_CUT)
    args = parser.parse_args(argv)

    if args.bot and not args.workers:
        parser.error("--bot requires --workers")
    kinds = learned_retreat_data.training_kinds(
        args.folder / args.players, policy=args.policy, workers=args.workers
    )
    if args.workers:
        export_workers(args, kinds)
        return
    units = unit_table(kinds)
    verify_general(args.general, units)
    players = moments(args.folder / args.players, spill=args.spill)
    model, fit_test, report = choose_model(players, args.device)
    report["export"] = export(model, fit_test, args, units=units)
    (args.out / "retreat_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({"chosen_depth": report["chosen_depth"], "export": report["export"]}, indent=1)
    )


def export_workers(args, kinds: pl.DataFrame) -> None:
    if args.out.exists():
        raise FileExistsError(f"{args.out}: export directory already exists")
    entry = general_export.verify_retreat_bundle(args.general)
    document, units = (
        json.loads((args.general / entry[key]["file"]).read_text()) for key in ("trees", "units")
    )
    if not isinstance(units, dict):
        raise ValueError(f"{args.general}: invalid retreat unit table")
    worker_kinds = kinds.drop_nulls("worker_role").sort("unit_def")
    units["workers"] = {
        row["unit_def"]: {
            "role": row["worker_role"],
            **{key: single(row[key] or 0) for key in ("metal", "health", "speed", "range")},
        }
        for row in worker_kinds.iter_rows(named=True)
    }
    classes = general_export.read_worker_classes(args.general)
    retreat_trees.check_worker_inputs(entry, document, units, classes)
    models = retreat_trees.WORKER_MODELS
    cuts = {}
    entry["workers"] = {"format": retreat_trees.WORKERS_FORMAT, "models": models, "cuts": cuts}
    document["workers"] = {}
    players = moments(args.folder / args.players, workers=True, alive_2s=False, spill=args.spill)
    held = players.filter(pl.col("split").is_in(["validation", "test"]))
    if args.bot:
        learned_retreat_data.training_kinds(
            args.bot, policy=args.policy, workers=True, source="bot"
        )
        bot = moments(args.bot, role="Reason8", workers=True, alive_2s=False, spill=args.spill)
        if bot.is_empty():
            raise ValueError(f"{args.bot}: no Reason8 worker hits")
        held = pl.concat([held, bot.with_columns(split=pl.lit("bot"))], how="vertical_relaxed")
    report = {}
    for name in dict.fromkeys(models.values()):
        selected = pl.col("class").is_in([role for role, model in models.items() if model == name])
        model, _, summary = choose_model(
            players.filter(selected & ~pl.col("died_2s")), args.device, workers=True
        )
        checks = held.filter(selected)
        trees, worst = checked_document(model, checks)
        trees["name"] = name
        document["workers"][name] = trees
        enabled, fights = learned_retreat_fights.evaluate(
            trees, checks, risk_frames=RISK_SECONDS * 30
        )
        cuts.update(enabled)
        report[name] = dict(
            summary,
            inputs=trees["inputs"],
            trees=len(trees["trees"]),
            worst_margin_difference=worst,
            fights=fights,
            cuts=enabled,
        )
    general_export.verify_workers(args.general, entry, document, units)
    write_export(args, entry, document, units)
    (args.out / "worker_retreat_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(entry["workers"], indent=1))


def choose_model(players: pl.DataFrame, device: str, *, workers: bool = False):
    train = players.filter(pl.col("split") == "train")
    validation = players.filter(pl.col("split") == "validation")
    test = players.filter(pl.col("split") == "test")
    report = {"games": games_by_map(players)}
    print(json.dumps(report["games"], indent=1))
    fit_train, fit_val, fit_test = stayed(train), stayed(validation), stayed(test)
    report["rows"] = {
        "train_moments": len(train),
        "train_stayed": len(fit_train),
        "validation_stayed": len(fit_val),
        "test_stayed": len(fit_test),
        "validation_rate": round(float(fit_val["risk"].mean()), 4),
        "test_rate": round(float(fit_test["risk"].mean()), 4),
    }
    models = {}
    for depth in DEPTHS:
        started = time.time()
        model, curve = fit(fit_train, fit_val, depth, device, rounds=300 if workers else 600)
        if workers:
            model = model[: int(np.argmin(curve["held_out"]["logloss"])) + 1]
        models[depth] = model
        report[f"depth {depth}"] = {
            "seconds": round(time.time() - started),
            **health(model, curve, fit_train),
            "validation": scores(model, fit_val),
            **scores(model, fit_test),
        }
        print(depth, json.dumps(report[f"depth {depth}"], indent=1))
    losses = {depth: report[f"depth {depth}"]["validation"]["held_out_logloss"] for depth in DEPTHS}
    chosen = DEPTHS[-1] if losses[DEPTHS[0]] - losses[DEPTHS[-1]] > SAME_LOSS else DEPTHS[0]
    report["chosen_depth"] = chosen
    return models[chosen], fit_test, report


def moments(
    folder: Path,
    role: str | None = None,
    alive_2s: bool = True,
    *,
    spill: Path | None = None,
    workers: bool = False,
) -> pl.DataFrame:
    """The selected hit seconds the trees are fitted and read on, with only the
    columns they need: the full table does not fit in memory for every game. Units that
    die within 2 s are left out unless `alive_2s` is off."""
    config = (
        {"memory_limit": "1GB", "threads": 2} if workers else {"memory_limit": "6GB", "threads": 4}
    )
    with duckdb.connect(config=config) as connection:
        if spill is not None:
            connection.execute("set temp_directory = ?", [str(spill)])
        connection.execute(
            "set variable seconds_glob = $glob", {"glob": str(folder / "seconds-*.parquet")}
        )
        connection.execute("set variable games_file = $f", {"f": str(folder / "games.parquet")})
        connection.execute("set variable teams_file = $f", {"f": str(folder / "teams.parquet")})
        classes = retreat_trees.WORKER_ROLES if workers else CLASSES
        connection.execute("set variable classes = ?", [list(classes)])
        connection.execute("set variable class_offset = ?", [len(CLASSES) if workers else 0])
        connection.execute("set variable risk_frames = ?", [RISK_SECONDS * 30])
        connection.execute("set variable require_survival = ?", [alive_2s])
        connection.execute("set variable team_role = ?", [role])
        connection.execute((SQL / "03_moments.sql").read_text())
        kept = (
            (*KEPT, "class", "from_frame", "episode", "death_frame", "died_2s") if workers else KEPT
        )
        inputs = ", ".join(f"{name}::float as {name}" for name in INPUTS)
        return pl.from_arrow(
            connection.sql(f"select {', '.join(kept)}, {inputs} from moments").to_arrow_table()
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


def fit(train: pl.DataFrame, test: pl.DataFrame, depth: int, device: str, *, rounds: int = 600):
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
        num_boost_round=rounds,
        evals=[(training, "train"), (held, "held_out")],
        evals_result=curve,
        verbose_eval=False,
    )
    return model, curve


def scores(model, test: pl.DataFrame) -> dict:
    predicted = model.predict(matrix(test))
    actual = test["risk"].to_numpy()
    rate = actual.mean()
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
        "health_auc": round(roc_auc_score(actual, -test["health_pct"].to_numpy()), 4),
        "held_out_auc_by_map": dict(sorted(by_map.items())),
    }


def export(model: xgboost.Booster, check_rows: pl.DataFrame, args, *, units: dict) -> dict:
    """The general's folder with the retreat added (module docs)."""
    document, worst = checked_document(model, check_rows)
    entry = {"cut": args.cut, "inputs": list(INPUTS), "risk_seconds": RISK_SECONDS}
    write_export(args, entry, document, units)
    return {
        "folder": str(args.published or args.out),
        "trees": len(document["trees"]),
        "worst_margin_difference": worst,
        "cut": args.cut,
    }


def checked_document(model: xgboost.Booster, check_rows: pl.DataFrame) -> tuple[dict, float]:
    document = tree_document(model)
    sample = check_rows.sample(min(len(check_rows), 20000), seed=378).select(INPUTS).to_numpy()
    sample = np.vstack([sample, np.full((1, len(INPUTS)), np.nan, dtype=np.float32)])
    margins = tree_margins(document, sample)
    expected = model.inplace_predict(sample, predict_type="margin")
    worst = float(np.max(np.abs(margins - expected)))
    if not (worst <= MARGIN_TOLERANCE):
        raise ValueError(f"the exported trees' margins are off XGBoost's by {worst}")
    return document, worst


def write_export(args, entry: dict, document: dict, units: dict) -> None:
    out = args.out
    if out.resolve() == args.general.resolve():
        raise ValueError("the export goes to a folder of its own")
    shutil.copytree(args.general, out, ignore=shutil.ignore_patterns(provenance.FILE_NAME))
    files = {
        "trees": ("retreat_trees.json", document),
        "units": ("retreat_units.json", units),
    }
    manifest = json.loads((out / "manifest.json").read_text())
    for key, (name, content) in files.items():
        text = json.dumps(content, indent=1, allow_nan=False) + "\n"
        (out / name).write_text(text)
        entry[key] = {"file": name, "sha256": hashlib.sha256(text.encode()).hexdigest()}
    manifest["retreat"] = entry
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify_general(folder: Path, units: dict) -> None:
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / manifest["unit_classes"]["file"]
    classes = json.loads(path.read_text())
    counted = {*COUNTED_CLASSES, "fighter", "defence"}
    expected = {name for name, row in classes.items() if row["class"] in counted}
    if expected != set(units["units"]):
        raise ValueError(f"{path}: general and retreat count different units")
    for name, row in units["units"].items():
        general = classes.get(name, {})
        kind = general.get("class")
        if kind == "fighter":
            kind = "air"
        if (
            kind != row["class"]
            or general.get("range") != row["range"]
            or general.get("metal") != row["metal"]
        ):
            raise ValueError(f"{path}: general and retreat disagree on {name}")


def unit_table(kinds: pl.DataFrame) -> dict:
    kinds = kinds.filter(pl.col("class").is_in([*COUNTED_CLASSES, "defence"]))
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
    if int(parameters["num_feature"]) != len(INPUTS):
        raise ValueError("Unexpected input width")
    if model.feature_names != list(INPUTS):
        raise ValueError("Unexpected retreat input names or order")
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
