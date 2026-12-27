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
library rates no unit that is going back and does rate one that dies within 2 s, which
the training leaves out; the queries see a hit a moment late or early when the engine's
event and the export's sum fall on different frames.

The risks are checked twice: the library's against the trees evaluated here on the
library's own rows (the evaluator, for whole and half seconds apart), and against the trees
on the queries' rows (the inputs' differences as the risk feels them). `--cut` is the cut
the games played with: the shares sent back and the disagreements are counted at it. A log
that names another, or that was not read whole, is refused. So is a game or a team of the
extract that has none, and rows `reason8 bot check` would not take.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from reason8.army.retreat_trees import INPUTS, risks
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
        "--cut", type=retreat_cut, default=PLAYED_CUT, help="the cut played (default: %(default)s)"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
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


def library_rows(extract: Path, *, cut: float = PLAYED_CUT) -> pl.DataFrame:
    """Every row the Reason8 teams' generals logged, by game of the extract. Refuses a team
    whose log is missing, not whole or not sound, or of another cut than `cut`."""
    games = pl.read_parquet(extract / "games.parquet")
    teams = pl.read_parquet(extract / "teams.parquet").filter(pl.col("role") == "Reason8")
    rows = []
    for game in games.iter_rows(named=True):
        run = Path(game["prefix"]).parent / "run"
        found = _read_logs(run)
        for team in sorted(teams.filter(pl.col("game") == game["game"])["team"]):
            lines = [event for event in found if event.team == team]
            if problem := _team_problem(lines, cut):
                raise SystemExit(f"{run}: team {team} {problem}")
            rows += [
                {
                    "game": game["game"],
                    "frame": event.moment,
                    "unit_id": event.unit,
                    "risk": float(event.risk),
                    **{
                        name: np.nan if value is None else float(value)
                        for name, value in zip(INPUTS, event.inputs, strict=True)
                    },
                }
                for event in lines
                if event.kind == "general_retreat_inputs"
            ]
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


def _team_problem(lines: list[events.Event], cut: float) -> str | None:
    """Why the rows of a team cannot be taken as all it rated at `cut`. One that rated no
    unit says so in its totals."""
    if not lines:
        return "has no event file"
    report = general_retreat.compare_team(lines)
    if report["problems"]:
        return f"cannot be used: {report['problems'][0]}"
    if report["cut_source"] == "off":
        return None
    if not events.same_value(report["cut"], cut):
        return f"played the retreat cut {report['cut']}, not {cut}"
    counted = next(line.rated for line in lines if line.kind == "general_retreats")
    if counted != report["rated"]:
        return f"logged {report['rated']} of the {counted} units it rated: play with log_inputs=on"
    return None


def compare(
    logged: pl.DataFrame, queried: pl.DataFrame, document: dict, *, cut: float = PLAYED_CUT
) -> dict:
    at_second = pl.col("frame") % SECOND == 0
    seconds = logged.filter(at_second)
    joined = seconds.join(
        queried.select("game", "frame", "unit_id", *INPUTS),
        on=("game", "frame", "unit_id"),
        how="inner",
        suffix="_queried",
    )
    if joined.is_empty():
        raise SystemExit("No whole-second retreat inputs matched the extracted games")
    queried_risk = risks(document, joined.select(f"{name}_queried" for name in INPUTS).to_numpy())
    library_risk = joined["risk"].to_numpy()
    risk_diff = np.abs(library_risk - queried_risk)
    nan_risks = int(np.isnan(risk_diff).sum())
    risk_diff = np.where(np.isnan(risk_diff), np.inf, risk_diff)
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
        return {"rows": 0, "worst_risk_difference": None, "at_or_above_the_cut": 0}
    risk = rows["risk"].to_numpy()
    difference = np.abs(risk - risks(document, rows.select(INPUTS).to_numpy()))
    return {
        "rows": len(rows),
        "worst_risk_difference": float(np.where(np.isnan(difference), np.inf, difference).max()),
        "at_or_above_the_cut": int((risk >= cut).sum()),
    }


if __name__ == "__main__":
    main()
