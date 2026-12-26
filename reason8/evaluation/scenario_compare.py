"""Compare two builds by the scenario games each played, measure by measure.

Usage::

    # two folders of one scenario
    uv run reason8 eval scenario-compare data/eval/scenarios/raid-army-off \\
        data/eval/scenarios/raid-army-on
    # two folders of `reason8 eval scenario all`: every scenario both played
    uv run reason8 eval scenario-compare data/eval/scenarios/before data/eval/scenarios/after

Games of one scenario and one build differ, whatever their seeds
(`docs/reference/evaluation.md`), so two builds are compared like two runs of games
(`reason8 eval fights`): every measure's difference, the second folder's mean minus the
first's, gets a 95% interval (Welch's, the games of each folder independent), and the
builds differ in a measure when the interval leaves out no difference. Each measure also
gets the smallest true difference that folders of `--games` games each (10, the games of a
comparison) would find 95% of the time with 80% power, from the spread of its values in
both folders. A measure with a value in fewer than two games of a folder (a time of
something that did not happen) is not compared; the table says in how many games it has one.

With many measures one may differ by chance (1 in 20 each): a difference that matters shows
in the measures that belong together.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from reason8.evaluation import fights
from reason8.evaluation.scenario import MEASURES, RESULT_NAME, SELECTION_NAME, collect
from reason8.markdown import table

#: The games a build plays of a scenario in a comparison.
COMPARISON_GAMES = 10


def games_table(results: Sequence[Mapping]) -> pl.DataFrame:
    """The measures of the games that went through, a row per game."""
    rows = [result["measures"] for result in results if result.get("ok")]
    return pl.DataFrame(
        [{name: row.get(name) for name in MEASURES} for row in rows],
        schema=dict.fromkeys(MEASURES, pl.Float64),
    )


def _number(value: float) -> str:
    return "" if math.isnan(value) else f"{value:.3g}" if abs(value) < 100 else f"{value:.0f}"


def compare(
    first: pl.DataFrame,
    second: pl.DataFrame,
    names: tuple[str, str],
    games: int = COMPARISON_GAMES,
) -> list[str]:
    """Every measure of two folders of games: the means, the difference with its 95%
    interval, whether the folders differ in it, and the smallest difference `games` games
    each would find. Markdown lines."""
    rows, differ = [], []
    for name in MEASURES:
        values_a, values_b = first[name].drop_nulls(), second[name].drop_nulls()
        change, low, high = fights.difference(first, second, name)
        found = not math.isnan(low) and (low > 0 or high < 0)
        if found:
            differ.append(name)
        size = fights.spread([first, second], name)
        rows.append(
            [
                name,
                f"{_number(values_a.mean())} ({len(values_a)})" if len(values_a) else "",
                f"{_number(values_b.mean())} ({len(values_b)})" if len(values_b) else "",
                "" if math.isnan(change) else f"{change:+.3g} ({_number(low)} to {_number(high)})",
                "differ" if found else "",
                _number(fights.detectable(size, games)),
            ]
        )
    verdict = (
        "The folders differ in: " + ", ".join(differ) + "."
        if differ
        else "The folders do not differ in any measure."
    )
    return [
        f"{names[0]}: {first.height} games; {names[1]}: {second.height} games. Mean per game "
        "(games with a value); the difference is the second folder's minus the first's.",
        "",
        *table(
            [
                "measure",
                names[0],
                names[1],
                "difference (95% interval)",
                "verdict",
                f"smallest found with {games} games",
            ],
            rows,
        ),
        "",
        verdict,
    ]


def scenario_folders(folder: Path) -> dict[str, Path]:
    """The folders of games under `folder`, by scenario: `folder` itself when it holds
    games (the key is then empty), else its folders that do (`reason8 eval scenario all`)."""
    if not folder.is_dir():
        raise SystemExit(f"{folder} is not a folder")

    def holds_games(path: Path) -> bool:
        return (path / SELECTION_NAME).is_file() or any(path.glob(f"*/{RESULT_NAME}"))

    if holds_games(folder):
        return {"": folder}
    return {
        path.name: path for path in sorted(folder.iterdir()) if path.is_dir() and holds_games(path)
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("first", type=Path, help="a folder of `reason8 eval scenario`")
    parser.add_argument("second", type=Path, help="the folder compared with it")
    parser.add_argument(
        "--games",
        type=int,
        default=COMPARISON_GAMES,
        help="the games per folder the smallest difference found is given for",
    )


def run(args: argparse.Namespace) -> int:
    first, second = scenario_folders(args.first), scenario_folders(args.second)
    shared = [name for name in first if name in second]
    if not shared:
        raise SystemExit(f"{args.first} and {args.second} hold no games of the same scenario")
    names = (args.first.name, args.second.name)
    for name in shared:
        results_a, results_b = collect(first[name]), collect(second[name])
        scenarios = {result.get("scenario") for result in (*results_a, *results_b)}
        if len(scenarios) > 1:
            raise SystemExit(
                f"{first[name]} and {second[name]} hold games of different scenarios: "
                + ", ".join(sorted(str(scenario) for scenario in scenarios))
            )
        print(f"## {next(iter(scenarios))}\n")
        for run_name, results in zip(names, (results_a, results_b), strict=True):
            for result in results:
                for problem in result.get("army_problems", ()):
                    print(f"Left out {run_name} {result['game']}: {problem}\n")
        lines = compare(games_table(results_a), games_table(results_b), names, args.games)
        print("\n".join(lines) + "\n")
    only = sorted(set(first) ^ set(second))
    if only:
        print("In one folder only: " + ", ".join(only))
    return 0
