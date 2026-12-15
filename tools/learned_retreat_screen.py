"""Screen the labels of a learned retreat on hit seconds of `tools/learned_retreat_data.py`.

    uv run python -m tools.learned_retreat_screen data/scratch/learned-retreat

Fits gradient-boosted trees (XGBoost, binary logistic, as `ai/native/ArmyTrees.h`
evaluates) for two labels on the players' games, split by game, and replays them on the
bot's own hit seconds from the diagnostic arms:

- **risk**: the unit dies 2-20 s after the moment, fitted on moments where it stayed
  (it neither moved back nor was ordered back within 10 s);
- **imitation**: the player pulled it back (it moved back within 10 s);
- **outcome**: the unit's net metal over the next 30 s per metal it costs (metal it
  destroyed, less its own metal if it died), fitted once on moments where it stayed
  and once where it moved back within 3 s; the retreat is taken where leaving is
  predicted better.

Ground and naval units only; moments where the unit dies within 2 s are left out.
"""

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import xgboost
from sklearn.metrics import log_loss, roc_auc_score

SQL = Path(__file__).parent / "sql" / "learned_retreat"
CLASSES = ("raider", "assault", "artillery", "antiair", "support", "naval")
#: What the unit's team knew at the moment; no `true_*`, nothing after the moment.
INPUTS = (
    "health_pct",
    "health_pct_5s_before",
    "damage_1s_share",
    "damage_5s_share",
    "dealt_5s",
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
    "radar_enemy_blips",
    "enemy_defence_metal",
    "home_distance",
    "front",
    "seen_balance",
    "class_index",
)
RISK_SECONDS = 20
#: The net metal per own metal is clipped: a few units destroy many times their cost.
NET_CLIP = (-1.0, 3.0)
MARGINS = (0.0, 0.1, 0.25, 0.5)
THRESHOLDS = (0.3, 0.5, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    out = args.out or args.folder / "screen"
    out.mkdir(parents=True, exist_ok=True)

    players = moments(args.folder / "players")
    held_out = players["split"] != "train"
    train, test = players.filter(~held_out), players.filter(held_out)
    print(
        f"players: {train['game'].n_unique()} training games, {len(train):,} moments; "
        f"{test['game'].n_unique()} held-out games, {len(test):,} moments"
    )
    report = {"games": {"train": train["game"].n_unique(), "held_out": test["game"].n_unique()}}
    arms = {
        name: moments(args.folder / folder, role="Reason8")
        for name, folder in (("arm 0", "bot-arm0"), ("retreat arm", "bot-retreat"))
    }

    for label, rows in (("risk", stayed), ("imitation", lambda frame: frame)):
        report[label] = {}
        fit_train, fit_test = rows(train), rows(test)
        for depth in (3, 6):
            started = time.time()
            model, curve = fit(fit_train, fit_test, label, depth, args.device)
            report[label][f"depth {depth}"] = {
                "seconds": round(time.time() - started),
                **health(model, curve, fit_train),
                **scores(model, fit_test, label),
                "bot": {name: bot_scores(model, frame, label) for name, frame in arms.items()},
            }
            print(label, depth, json.dumps(report[label][f"depth {depth}"], indent=1))
        report[label]["baselines"] = baselines(fit_test, label)
    report["outcome"] = outcome_models(train, test, arms, args.device)
    report["rule"] = {name: rule_counts(frame) for name, frame in arms.items()}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def moments(folder: Path, role: str | None = None) -> pl.DataFrame:
    connection = duckdb.connect(config={"memory_limit": "4GB", "threads": 4})
    connection.execute(
        "set variable seconds_glob = $glob", {"glob": str(folder / "seconds-*.parquet")}
    )
    connection.execute("set variable games_file = $f", {"f": str(folder / "games.parquet")})
    connection.execute("set variable teams_file = $f", {"f": str(folder / "teams.parquet")})
    connection.execute((SQL / "03_moments.sql").read_text())
    classes = ", ".join(f"'{name}'" for name in CLASSES)
    role_filter = f"and role = '{role}'" if role else ""
    frame = pl.from_arrow(
        connection.sql(
            f"""
            select *,
                home_distance / nullif(home_distance + enemy_home_distance, 0) as front,
                with_unit_metal / (with_unit_metal + seen_enemy_metal) as seen_balance,
                list_position([{classes}], class) as class_index,
                coalesce(death_frame > frame + 60 and death_frame <= frame + {RISK_SECONDS * 30},
                    false) as risk,
                position_10s as imitation,
                least(greatest(
                    (dealt_next_30s - metal * died_30s::integer) / metal,
                    {NET_CLIP[0]}), {NET_CLIP[1]}) as net
            from hit_seconds
            where class in ({classes}) and not died_2s {role_filter}
            """
        ).arrow()
    )
    return frame


def outcome_models(train, test, arms, device) -> dict:
    """Two regressions of `net`, on stayed and on moved-back moments, and the retreats
    they imply: leave where the leaving one predicts more than the staying one plus a
    margin."""
    report = {}
    models = {}
    for choice, rows in (("stay", stayed), ("leave", left)):
        fit_train, fit_test = rows(train), rows(test)
        report[choice] = {}
        for depth in (3, 6):
            model, curve = fit(
                fit_train, fit_test, "net", depth, device, objective="reg:squarederror"
            )
            predicted = model.predict(matrix(fit_test, "net"))
            actual = fit_test["net"].to_numpy()
            report[choice][f"depth {depth}"] = {
                **health(model, curve, fit_train, metric="rmse"),
                "held_out_rows": len(fit_test),
                "held_out_mean": round(float(actual.mean()), 4),
                "held_out_rmse_of_mean": round(
                    float(np.sqrt(((actual - actual.mean()) ** 2).mean())), 4
                ),
                "held_out_r2": round(
                    float(1 - ((actual - predicted) ** 2).mean() / actual.var()), 4
                ),
            }
            models[(choice, depth)] = model
        print(choice, json.dumps(report[choice], indent=1))
    for depth in (3, 6):
        stay_model, leave_model = models[("stay", depth)], models[("leave", depth)]
        held = test.with_columns(
            pl.Series(
                "advantage",
                leave_model.predict(matrix(test, "net")) - stay_model.predict(matrix(test, "net")),
            )
        )
        report[f"depth {depth}"] = {
            "players_held_out": advantage_summary(held),
            "bot": {},
        }
        for name, frame in arms.items():
            stay_prediction = stay_model.predict(matrix(frame, "net"))
            leave_prediction = leave_model.predict(matrix(frame, "net"))
            frame = frame.with_columns(
                pl.Series("stay_prediction", stay_prediction),
                pl.Series("leave_prediction", leave_prediction),
                pl.Series("advantage", leave_prediction - stay_prediction),
            )
            report[f"depth {depth}"]["bot"][name] = {
                **advantage_summary(frame),
                **calibration(frame),
            }
        print("advantage", depth, json.dumps(report[f"depth {depth}"], indent=1))
    return report


def advantage_summary(frame: pl.DataFrame) -> dict:
    games = frame["game"].n_unique()
    result = {
        "mean_advantage": round(float(frame["advantage"].mean()), 4),
        "share_leave_better": round(float((frame["advantage"] > 0).mean()), 4),
        "mean_advantage_at_rule_crossings": round(
            float(frame.filter(pl.col("crosses_threshold"))["advantage"].mean()), 4
        ),
        "share_leave_better_at_rule_crossings": round(
            float((frame.filter(pl.col("crosses_threshold"))["advantage"] > 0).mean()), 4
        ),
        "retreats": {},
    }
    for margin in MARGINS:
        first = (
            frame.filter(pl.col("advantage") > margin)
            .sort("frame")
            .group_by("game", "unit_id", "episode")
            .first()
        )
        result["retreats"][str(margin)] = {
            "per_game": round(len(first) / games, 1),
            "median_health": float(first["health_pct"].median() or 0),
            "rule_also_fires": round(float(first["under_threshold"].mean() or 0), 3),
            "median_seen_balance": round(float(first["seen_balance"].median() or 0), 3),
        }
    return result


def calibration(frame: pl.DataFrame) -> dict:
    """Predicted against measured net metal where the bot's units did each thing: stayed
    (in arm 0 nothing pulls a unit back) and moved back."""
    result = {}
    for choice, rows, column in (
        ("stayed", stayed, "stay_prediction"),
        ("moved_back", left, "leave_prediction"),
    ):
        part = rows(frame)
        if not len(part):
            continue
        actual = part["net"].to_numpy()
        predicted = part[column].to_numpy()
        result[choice] = {
            "rows": len(part),
            "measured_mean": round(float(actual.mean()), 4),
            "predicted_mean": round(float(predicted.mean()), 4),
            "r2": round(float(1 - ((actual - predicted) ** 2).mean() / actual.var()), 4),
            "correlation": round(float(np.corrcoef(actual, predicted)[0, 1]), 4),
        }
    return result


def left(frame: pl.DataFrame) -> pl.DataFrame:
    """Moved back within 3 s: a longer window keeps only units that lived through it."""
    return frame.filter(pl.col("position_3s"))


def stayed(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(~pl.col("position_10s") & ~pl.col("order_10s"))


def matrix(frame: pl.DataFrame, label: str) -> xgboost.DMatrix:
    return xgboost.DMatrix(
        frame.select(INPUTS).cast(pl.Float32).to_numpy(),
        label=frame[label].cast(pl.Float32).to_numpy(),
        feature_names=list(INPUTS),
    )


def fit(
    train: pl.DataFrame,
    test: pl.DataFrame,
    label: str,
    depth: int,
    device: str,
    objective: str = "binary:logistic",
):
    curve = {}
    model = xgboost.train(
        {
            "objective": objective,
            "eval_metric": "logloss" if objective == "binary:logistic" else "rmse",
            "max_depth": depth,
            "eta": 0.1,
            "subsample": 0.8,
            "min_child_weight": 50,
            "tree_method": "hist",
            "device": device,
        },
        matrix(train, label),
        num_boost_round=600,
        evals=[(matrix(train, label), "train"), (matrix(test, label), "held_out")],
        evals_result=curve,
        verbose_eval=False,
    )
    return model, curve


def health(model, curve: dict, train: pl.DataFrame, metric: str = "logloss") -> dict:
    train_loss = curve["train"][metric]
    test_loss = curve["held_out"][metric]
    best = int(np.argmin(test_loss))
    parameters = sum(tree.count("\n") for tree in model.get_dump())
    return {
        "rounds": len(test_loss),
        "best_round": best + 1,
        "held_out_loss_at_100_300_600": [
            round(test_loss[index], 4) for index in (99, 299, len(test_loss) - 1)
        ],
        "held_out_gain_last_100_rounds": round(test_loss[-101] - test_loss[-1], 5),
        "train_loss_end": round(train_loss[-1], 4),
        "held_out_loss_end": round(test_loss[-1], 4),
        "nodes": parameters,
        "examples_per_node": round(len(train) / parameters),
    }


def scores(model, test: pl.DataFrame, label: str) -> dict:
    predicted = model.predict(matrix(test, label))
    actual = test[label].to_numpy()
    return {
        "held_out_rate": round(float(actual.mean()), 4),
        "held_out_logloss": round(log_loss(actual, predicted), 4),
        "held_out_auc": round(roc_auc_score(actual, predicted), 4),
        "held_out_mean_prediction": round(float(predicted.mean()), 4),
    }


def baselines(test: pl.DataFrame, label: str) -> dict:
    actual = test[label].to_numpy()
    rate = actual.mean()
    rule = test["under_threshold"].to_numpy()
    rule_rate = [actual[rule].mean(), actual[~rule].mean()]
    return {
        "base_rate_logloss": round(log_loss(actual, np.full(len(actual), rate)), 4),
        "rule_logloss": round(log_loss(actual, np.where(rule, *rule_rate)), 4),
        "rule_auc": round(roc_auc_score(actual, rule), 4),
        "health_auc": round(roc_auc_score(actual, -test["health_pct"].to_numpy()), 4),
        "rate_when_rule_fires": round(float(rule_rate[0]), 4),
        "rate_when_rule_does_not": round(float(rule_rate[1]), 4),
    }


def bot_scores(model, frame: pl.DataFrame, label: str) -> dict:
    """How the model reads the bot's own fights: its score where the label can be
    measured, and how many retreats per game it would start at a few thresholds (the
    first moment of a fight whose prediction reaches it)."""
    predicted = model.predict(matrix(frame, label))
    frame = frame.with_columns(pl.Series("predicted", predicted))
    games = frame["game"].n_unique()
    result = {"moments": len(frame), "mean_prediction": round(float(predicted.mean()), 4)}
    measured = stayed(frame) if label == "risk" else frame
    if measured[label].n_unique() == 2:
        result["auc"] = round(
            roc_auc_score(measured[label].to_numpy(), measured["predicted"].to_numpy()), 4
        )
        result["rate"] = round(float(measured[label].mean()), 4)
        result["mean_prediction_measured"] = round(float(measured["predicted"].mean()), 4)
    thresholds = {}
    for threshold in THRESHOLDS:
        firing = frame.filter(pl.col("predicted") >= threshold)
        first = firing.sort("frame").group_by("game", "unit_id", "episode").first()
        thresholds[str(threshold)] = {
            "retreats_per_game": round(len(first) / games, 1),
            "median_health": float(first["health_pct"].median() or 0),
            "rule_also_fires": round(float(first["under_threshold"].mean() or 0), 3),
        }
    result["retreats"] = thresholds
    if label == "risk":
        result["calibration"] = deciles(stayed(frame), "predicted", label)
        result["rule_retreats"] = rule_retreat_reading(frame)
    return result


def deciles(frame: pl.DataFrame, column: str, label: str) -> list:
    """Predicted against measured rate in tenths of the prediction."""
    return (
        frame.with_columns((pl.col(column) * 10).floor().clip(0, 9).alias("tenth"))
        .group_by("tenth")
        .agg(
            pl.len().alias("rows"),
            pl.col(column).mean().round(3).alias("predicted"),
            pl.col(label).cast(pl.Float64).mean().round(3).alias("measured"),
        )
        .sort("tenth")
        .to_dicts()
    )


def rule_retreat_reading(frame: pl.DataFrame) -> dict:
    """At the rule's triggers: whether the risk tells apart units that then died within
    30 s from those that lived, and how much earlier in the fight the risk first reached
    a few thresholds, with the health then."""
    crossings = frame.filter(pl.col("crosses_threshold"))
    result = {
        "crossings": len(crossings),
        "died_30s": round(float(crossings["died_30s"].mean()), 3),
    }
    if crossings["died_30s"].n_unique() == 2:
        result["auc_died_30s"] = round(
            roc_auc_score(crossings["died_30s"].to_numpy(), crossings["predicted"].to_numpy()),
            4,
        )
    for threshold in (0.7, 0.8, 0.9):
        first = (
            frame.filter(pl.col("predicted") >= threshold)
            .group_by("game", "unit_id", "episode")
            .agg(
                pl.col("frame").min().alias("risk_frame"),
                pl.col("health_pct").sort_by("frame").first().alias("risk_health"),
            )
        )
        joined = crossings.join(first, on=["game", "unit_id", "episode"], how="left")
        reached = joined.filter(pl.col("risk_frame").is_not_null())
        result[str(threshold)] = {
            "share_of_crossings_reached": round(len(reached) / max(len(joined), 1), 3),
            "median_seconds_before_rule": float(
                ((reached["frame"] - reached["risk_frame"]) / 30).median() or 0
            ),
            "median_health_then": float(reached["risk_health"].median() or 0),
            "died_30s_reached": round(float(reached["died_30s"].mean() or 0), 3),
            "died_30s_not_reached": round(
                float(joined.filter(pl.col("risk_frame").is_null())["died_30s"].mean() or 0), 3
            ),
        }
    return result


def rule_counts(frame: pl.DataFrame) -> dict:
    games = frame["game"].n_unique()
    return {
        "crossings_per_game_alive_2s": round(
            frame.filter(pl.col("crosses_threshold")).height / games, 1
        ),
    }


if __name__ == "__main__":
    main()
