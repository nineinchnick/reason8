"""Compare the learned retreat's inputs as the library built them in a game with the ones
its training's queries build from the same game's state export.

    uv run python -m tools.learned_retreat_data bot EXTRACT \\
        --results RESULTS
    uv run python -m tools.learned_retreat_parity EXTRACT --trees MODEL/retreat_trees.json

RESULTS is a folder whose `games` holds games of `reason8 eval games` played with
`general_retreat=learned` and `log_inputs=on`: the general then logs the row and risk of
every unit it rated (`general_retreat_inputs`). It rates twice a second. The export has
places and damage by the second, so only the rows at whole seconds are matched
with the queries' hit seconds of the same unit; for each input, the matched rows that
differ and the largest difference are reported, and the rows either side has alone. The
library skips army units going back but keeps rating retreating workers. It includes a unit
that dies within 2 s, which training leaves out. When the engine's event and the export's
sum fall on different frames, the queries can see a hit a moment late or early.

The risks are checked twice: the library's against the trees evaluated here on the
library's own rows (the evaluator, for whole and half seconds apart), and against the trees
on the queries' rows (the inputs' differences as the risk feels them). `--cut` is the cut
the games played with: the shares sent back and the disagreements are counted at it. A log
that names another, or that was not read whole, is refused. So is a game or a team of the
extract that has none, and rows `reason8 bot check` would not take.

For a worker extract add `--workers` and use the installed general's trees file.
Each enabled role uses its manifest cut and ignores `--cut`. A half-second-only
start is a warning with no warning on either adjacent whole second of that life.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from reason8.army.retreat_trees import INPUTS, WORKER_MODELS, risks
from reason8.bot import events, general_retreat
from tools.learned_retreat_train import moments

#: Differences smaller than this, relative to values above one, count as the same.
TOLERANCE = 1e-4
#: The cut the bot plays with in its evaluation games (`eval benchmark`).
PLAYED_CUT = 0.50
SECOND = 30


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("extract", type=Path, help="the bot extract of the games")
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument(
        "--cut",
        type=retreat_cut,
        default=PLAYED_CUT,
        help="army extracts only (default: %(default)s)",
    )
    parser.add_argument(
        "--workers", action="store_true", help="compare live or shadow worker scores by role"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.workers:
        folder = general_retreat.load_folder(args.trees.parent)
        if folder.problem or not folder.worker_cuts:
            parser.error(folder.problem or "no enabled worker retreat cuts")
        if json.loads(args.trees.read_text()) != folder.trees:
            parser.error("worker trees differ from the installed general")
        logged = library_rows(args.extract, workers=folder)
        queried = moments(args.extract, role="Reason8", alive_2s=False, workers=True)
        report = compare_workers(logged, queried, folder)
    else:
        document = json.loads(args.trees.read_text())
        queried = moments(args.extract, role="Reason8", alive_2s=False)
        logged = library_rows(args.extract, cut=args.cut)
        report = compare(logged, queried, document, cut=args.cut)
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


def retreat_cut(text: str) -> float:
    cut = float(text)
    if not general_retreat.is_cut(cut):
        raise argparse.ArgumentTypeError(f"{text} is not above 0 and at most 1")
    return cut


def library_rows(
    extract: Path, *, cut: float = PLAYED_CUT, workers: general_retreat.Folder | None = None
) -> pl.DataFrame:
    """Every row the Reason8 teams' generals logged, by game of the extract. Refuses a team
    whose log is missing, not whole or not sound. Check army extracts against `cut`
    and worker extracts against the installed general."""
    games = pl.read_parquet(extract / "games.parquet")
    teams = pl.read_parquet(extract / "teams.parquet").filter(pl.col("role") == "Reason8")
    rows = []
    modes = set()
    for game in games.iter_rows(named=True):
        run = Path(game["prefix"]).parent / "run"
        found = _read_logs(run)
        active = sorted(teams.filter(pl.col("game") == game["game"])["team"])
        if workers and not active:
            raise SystemExit(f"{run}: no Reason8 team to check for worker retreat")
        for team in active:
            lines = [event for event in found if event.team == team]
            report, pairs = general_retreat.compare_team_with_worker_rows(lines, workers)
            if problem := _team_problem(lines, report, None if workers else cut):
                raise SystemExit(f"{run}: team {team} {problem}")
            if workers:
                modes.add(report["worker_retreat_mode"])
                if len(modes) > 1:
                    raise SystemExit(f"{run}: mixed live and shadow worker retreats")
            else:
                pairs = [(row, row) for row in lines if row.kind == "general_retreat_inputs"]
            for event, score in pairs:
                row = {
                    "game": game["game"],
                    "frame": event.moment,
                    "unit_id": event.unit,
                    "risk": float(score.risk),
                    **{
                        name: np.nan if value is None else float(value)
                        for name, value in zip(INPUTS, event.inputs, strict=True)
                    },
                }
                if workers:
                    row["mode"] = report["worker_retreat_mode"]
                    row["from_frame"] = event.life
                    row["class"] = event.role
                    row["would_retreat"] = score.would_retreat
                rows.append(row)
    if workers and not rows:
        return pl.DataFrame(
            schema={
                "game": pl.Int64,
                "unit_id": pl.Int64,
                "mode": pl.String,
                "from_frame": pl.Int64,
                "frame": pl.Int64,
                "class": pl.String,
                "risk": pl.Float64,
                "would_retreat": pl.Boolean,
                **dict.fromkeys(INPUTS, pl.Float32),
            }
        )
    if not rows:
        raise SystemExit("No general_retreat_inputs logged for Reason8 teams")
    return pl.DataFrame(rows).with_columns(pl.col(INPUTS).cast(pl.Float32))


def _read_logs(run: Path) -> list[events.Event]:
    found = []
    for path in events.event_files(run):
        file = events.read_file(path)
        problems = events.unread(file) + ["it reached its size cap"] * file.capped
        if problems:
            raise SystemExit(f"{path}: not read whole: {'; '.join(problems)}")
        found += file.events
    return found


def _team_problem(lines: list[events.Event], report: dict, cut: float | None) -> str | None:
    """Why the rows of a team cannot be taken as all it rated. One that rated no
    unit says so in its totals."""
    if not lines:
        return "has no event file"
    if report["problems"]:
        return f"cannot be used: {report['problems'][0]}"
    if cut is None:
        played = next(line for line in lines if line.kind == "general_models")
        if played.log_inputs is not True or report["cut_source"] == "off":
            return "has no worker retreat logging"
        return None
    if report["cut_source"] == "off":
        return None
    if not events.same_value(report["cut"], cut):
        return f"played the retreat cut {report['cut']}, not {cut}"
    counted = next(line.rated for line in lines if line.kind == "general_retreats")
    if counted != report["rated"]:
        return f"logged {report['rated']} of the {counted} units it rated: play with log_inputs=on"
    return None


def compare_workers(
    logged: pl.DataFrame, queried: pl.DataFrame, folder: general_retreat.Folder
) -> dict:
    report = {}
    for role, cut in folder.worker_cuts.items():
        selected = pl.col("class") == role
        rows = logged.filter(selected)
        model = WORKER_MODELS[role]
        document = folder.trees["workers"][model]
        result = compare(rows, queried.filter(selected), document, cut=cut)
        warnings = set(
            rows.filter(pl.col("would_retreat"))
            .select("game", "unit_id", "from_frame", "frame")
            .iter_rows()
        )
        result["half_second_only_starts"] = [
            [game, unit, life, frame]
            for game, unit, life, frame in sorted(warnings)
            if frame % SECOND
            and all((game, unit, life, frame + step) not in warnings for step in (-15, 15))
        ]
        report[role] = {
            "mode": logged["mode"][0] if len(logged) else None,
            "model": model,
            "cut": cut,
            **result,
        }
    return report


def compare(
    logged: pl.DataFrame, queried: pl.DataFrame, document: dict, *, cut: float = PLAYED_CUT
) -> dict:
    at_second = pl.col("frame") % SECOND == 0
    seconds = logged.filter(at_second)
    keys = ["game", "frame", "unit_id"]
    workers = "from_frame" in logged
    if workers:
        keys.append("from_frame")
    joined = seconds.join(
        queried.select(*keys, *INPUTS),
        on=keys,
        validate="1:1",
        how="inner",
        suffix="_queried",
    )
    if joined.is_empty() and not workers:
        raise SystemExit("No whole-second retreat inputs matched the extracted games")
    report = {
        "library_rows": len(logged),
        "queried_rows": len(queried),
        "matched": len(joined),
        "library_only": len(seconds) - len(joined),
        "queried_only": len(queried) - len(joined),
        "evaluator": {
            "whole_seconds": evaluator(seconds, document, cut),
            "half_seconds": evaluator(logged.filter(~at_second), document, cut),
        },
        "inputs": {},
    }
    if workers:
        for name, source in (("library", seconds), ("queried", queried)):
            report[f"{name}_only_rows"] = (
                source.select(keys)
                .join(joined.select(keys), on=keys, how="anti")
                .sort(keys)
                .to_dicts()
            )
    if joined.is_empty():
        return report
    queried_risk = risks(document, joined.select(f"{name}_queried" for name in INPUTS).to_numpy())
    library_risk = joined["risk"].to_numpy()
    risk_diff = np.abs(library_risk - queried_risk)
    nan_risks = int(np.isnan(risk_diff).sum())
    risk_diff = np.where(np.isnan(risk_diff), np.inf, risk_diff)
    disagreements = _cut_disagreements(joined, queried_risk, cut)
    report["risk_from_queried_inputs"] = {
        "worst_difference": float(np.max(risk_diff)),
        "mean_difference": float(np.mean(risk_diff)),
        "nan_risks": nan_risks,
        "share_over_0.01": round(float((risk_diff > 0.01).mean()), 4),
        f"cut_disagreements_at_{cut:.2f}": len(disagreements),
        "cut_disagreements": disagreements,
    }
    for name in INPUTS:
        library = joined[name].to_numpy().astype(np.float64)
        built = joined[f"{name}_queried"].to_numpy().astype(np.float64)
        both_missing = np.isnan(library) & np.isnan(built)
        difference = np.where(both_missing, 0.0, np.abs(library - built))
        difference = np.where(np.isnan(difference), np.inf, difference)
        differs = np.isinf(difference) | (difference > TOLERANCE * np.maximum(1.0, np.abs(built)))
        worst = int(np.argmax(difference))
        report["inputs"][name] = {
            "differ": int(differs.sum()),
            "share_differ": round(float(differs.mean()), 4) if len(differs) else 0.0,
            "worst": float(difference[worst]) if len(difference) else 0.0,
            "worst_library": float(library[worst]) if len(difference) else None,
            "worst_queried": float(built[worst]) if len(difference) else None,
        }
    return report


def evaluator(rows: pl.DataFrame, document: dict, cut: float) -> dict:
    """The library's risks against the trees on its own rows. A risk that is no number is
    infinitely far off."""
    if rows.is_empty():
        return {
            "rows": 0,
            "worst_risk_difference": None,
            "at_or_above_the_cut": 0,
            "cut_disagreements": [],
        }
    risk = rows["risk"].to_numpy()
    evaluated = risks(document, rows.select(INPUTS).to_numpy())
    difference = np.abs(risk - evaluated)
    return {
        "rows": len(rows),
        "worst_risk_difference": float(np.where(np.isnan(difference), np.inf, difference).max()),
        "at_or_above_the_cut": int(_warnings(rows, cut).sum()),
        "cut_disagreements": _cut_disagreements(rows, evaluated, cut),
    }


def _warnings(rows: pl.DataFrame, cut: float) -> np.ndarray:
    if "would_retreat" in rows:
        return rows["would_retreat"].to_numpy()
    return rows["risk"].to_numpy() >= cut


def _cut_disagreements(rows: pl.DataFrame, evaluated: np.ndarray, cut: float) -> list:
    replayed = evaluated >= cut
    keys = ["game", "unit_id", "frame", "risk"]
    if "from_frame" in rows:
        replayed = evaluated.astype(np.float32) >= np.float32(cut)
        keys.extend(["from_frame", "would_retreat"])
    return (
        rows.select(keys)
        .with_columns(replayed_risk=evaluated)
        .filter(_warnings(rows, cut) != replayed)
        .to_dicts()
    )


if __name__ == "__main__":
    main()
