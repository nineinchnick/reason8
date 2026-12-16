"""Compare the learned retreat's inputs as the library built them in a game with the ones
its training's queries build from the same game's state export.

    uv run python -m tools.learned_retreat_data bot EXTRACT \\
        --results RESULTS
    uv run python -m tools.learned_retreat_parity EXTRACT --trees MODEL/retreat_trees.json

RESULTS is a folder whose `games` holds games of `reason8 eval games` played with
`general_retreat=learned` and `log_inputs=on`: the general then logs the row and risk of
every unit it rated (`general_retreat_inputs`). The rows at whole seconds are matched
with the queries' hit seconds of the same unit; for each input, the matched rows that
differ and the largest difference are reported, and the rows either side has alone. The
library rates no unit that is going back and does rate one that dies within 2 s, which
the training leaves out; the queries see a hit a moment late or early when the engine's
event and the export's sum fall on different frames.

The risks are checked twice: the library's against the trees evaluated here on the
library's own rows (the evaluator), and against the trees on the queries' rows (the
inputs' differences as the risk feels them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from reason8.bot import events
from tools.learned_retreat_train import DEFAULT_CUT, INPUTS, moments, tree_margins

#: Differences smaller than this, relative to values above one, count as the same.
TOLERANCE = 1e-4


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("extract", type=Path, help="the bot extract of the games")
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cut", type=float, default=DEFAULT_CUT)
    args = parser.parse_args(argv)
    document = json.loads(args.trees.read_text())
    queried = moments(args.extract, role="Reason8", alive_2s=False)
    logged = library_rows(args.extract, document["inputs"])
    report = compare(logged, queried, document, args.cut)
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


def library_rows(extract: Path, inputs=INPUTS) -> pl.DataFrame:
    """Every row the Reason8 teams' generals logged, by game of the extract."""
    games = pl.read_parquet(extract / "games.parquet")
    teams = pl.read_parquet(extract / "teams.parquet").filter(pl.col("role") == "Reason8")
    rows = []
    for game in games.iter_rows(named=True):
        folder = Path(game["prefix"]).parent
        own = set(teams.filter(pl.col("game") == game["game"])["team"].to_list())
        for path in sorted((folder / "run" / "reason8" / "events").glob("*_Reason8.jsonl")):
            for event in events.read_file(path).events:
                if event.kind != "general_retreat_inputs" or event.team not in own:
                    continue
                rows.append(
                    {
                        "game": game["game"],
                        "frame": int(event.moment),
                        "unit_id": int(event.unit),
                        "risk": np.nan if event.risk is None else float(event.risk),
                        **{
                            name: np.nan if value is None else float(value)
                            for name, value in zip(inputs, event.inputs, strict=True)
                        },
                    }
                )
    if not rows:
        raise SystemExit("No general_retreat_inputs logged for Reason8 teams")
    return pl.DataFrame(rows).with_columns(pl.col(inputs).cast(pl.Float32))


def compare(logged: pl.DataFrame, queried: pl.DataFrame, document: dict, cut=DEFAULT_CUT) -> dict:
    inputs = document.get("inputs", INPUTS)
    seconds = logged.filter(pl.col("frame") % 30 == 0)
    joined = seconds.join(
        queried.select("game", "frame", "unit_id", *inputs),
        on=("game", "frame", "unit_id"),
        how="inner",
        suffix="_queried",
    )
    if joined.is_empty():
        raise SystemExit("No whole-second retreat inputs matched the extracted games")
    risks = logged["risk"].to_numpy()
    evaluated = 1 / (1 + np.exp(-tree_margins(document, logged.select(inputs).to_numpy())))
    queried_risk = 1 / (
        1
        + np.exp(
            -tree_margins(document, joined.select(f"{name}_queried" for name in inputs).to_numpy())
        )
    )
    library_risk = joined["risk"].to_numpy()
    eval_diff = np.abs(risks - evaluated)
    eval_diff = np.where(np.isnan(eval_diff), np.inf, eval_diff)
    risk_diff = np.abs(library_risk - queried_risk)
    nan_risks = int(np.isnan(risk_diff).sum())
    risk_diff = np.where(np.isnan(risk_diff), np.inf, risk_diff)
    report = {
        "library_rows": len(logged),
        "library_rows_at_whole_seconds": len(seconds),
        "queried_rows": len(queried),
        "matched": len(joined),
        "library_only": len(seconds) - len(joined),
        "queried_only": len(queried) - len(joined),
        "evaluator_worst_risk_difference": float(np.max(eval_diff)),
        "risk_from_queried_inputs": {
            "worst_difference": float(np.max(risk_diff)),
            "mean_difference": float(np.mean(risk_diff)),
            "nan_risks": nan_risks,
            "share_over_0.01": round(float((risk_diff > 0.01).mean()), 4),
            f"cut_disagreements_at_{cut:.2f}": int(
                ((library_risk >= cut) != (queried_risk >= cut)).sum()
            ),
        },
        "inputs": {},
    }
    mismatches = np.zeros(len(joined), dtype=np.int32)
    for name in inputs:
        library = joined[name].to_numpy().astype(np.float64)
        built = joined[f"{name}_queried"].to_numpy().astype(np.float64)
        both_missing = np.isnan(library) & np.isnan(built)
        difference = np.where(both_missing, 0.0, np.abs(library - built))
        difference = np.where(np.isnan(difference), np.inf, difference)
        differs = np.isinf(difference) | (difference > TOLERANCE * np.maximum(1.0, np.abs(built)))
        mismatches += differs
        worst = int(np.argmax(difference))
        report["inputs"][name] = {
            "differ": int(differs.sum()),
            "share_differ": round(float(differs.mean()), 4) if len(differs) else 0.0,
            "worst": float(difference[worst]) if len(difference) else 0.0,
            "worst_library": float(library[worst]) if len(difference) else None,
            "worst_queried": float(built[worst]) if len(difference) else None,
        }
    report["input_values_mismatched"] = int(mismatches.sum())
    report["input_mismatch_rate"] = float(mismatches.mean() / len(inputs))
    report["rows_with_input_mismatch"] = int((mismatches > 0).sum())
    report["row_mismatch_rate"] = float((mismatches > 0).mean())
    return report


if __name__ == "__main__":
    main()
