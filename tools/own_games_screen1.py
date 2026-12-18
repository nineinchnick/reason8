"""Screen 1 of learning army targets from our own games: how the missions of the drawn
targets went, by candidate.

The player draws the army's main target among the model's `missions.DRAWN_AMONG` most
likely and holds it until the army meets the enemy there. A candidate is the drawn
target's place in the model's order: 1 for the target the model found most likely, which
`missions.logged_missions` checks the candidates are listed in. The
plan marks each mission by its trade, the net scored metal as a share of all the metal
destroyed. A share gives a free kill of one scout +1 and a big battle won two to one
+0.33, so the report shows the net scored metal beside it: whether the trade prefers small
safe fights shows where the two rank the candidates differently.

A team without army units never changes target, so it never draws: the report counts, per
game, the teams of Reason8 that drew nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl


def candidate_lines(scored: pl.DataFrame) -> list[str]:
    """The report's section on the candidates, from the rows of `outcomes.score_missions`
    of logged missions; missions not scored are left out."""
    table = by_candidate(scored)
    if table.is_empty():
        return ["## The candidates by trade and by net scored metal", "", "No mission scored.", ""]
    by_trade = _ranked(table, "mean_trade")
    by_metal = _ranked(table, "net_metal_per_mission")
    verdict = "the same" if by_trade == by_metal else "differently"
    lines = [
        "## The candidates by trade and by net scored metal",
        "",
        "| Candidate | Missions | Mean trade | Net metal per mission | Net metal |",
        "| --------: | -------: | ---------: | --------------------: | --------: |",
    ]
    for row in table.iter_rows(named=True):
        lines.append(
            f"| {row['candidate']:>9} | {row['missions']:>8} | {row['mean_trade']:>+10.3f} | "
            f"{row['net_metal_per_mission']:>+21,.0f} | {row['net_metal']:>+9,.0f} |"
        )
    lines += [
        "",
        f"- by mean trade, best first: {_listed(by_trade)}; by net scored metal per mission: "
        f"{_listed(by_metal)}. The two rank the candidates {verdict}",
        "",
    ]
    return lines


def undrawn_lines(games: Mapping[str, tuple[Sequence[int], pl.DataFrame]]) -> list[str]:
    """The report's section on the teams that drew nothing, per game: `games` maps a game to
    its teams of Reason8 and the missions `missions.logged_missions` found in it."""
    lines = [
        "## The teams that drew nothing",
        "",
        "| Game | Teams | Drew nothing | Those teams |",
        "| ---- | ----: | -----------: | ----------- |",
    ]
    for game, (teams, found) in sorted(games.items()):
        idle = sorted(set(teams) - set(found["team"].to_list()))
        listed = ", ".join(str(team) for team in idle) or "-"
        lines.append(f"| {game} | {len(teams)} | {len(idle)} | {listed} |")
    return [*lines, ""]


def by_candidate(scored: pl.DataFrame) -> pl.DataFrame:
    """Per candidate: the missions scored, their mean trade, and their net scored metal
    (destroyed less lost) per mission and in all."""
    return (
        scored.filter(pl.col("scored"))
        .with_columns(
            (pl.col("drawn") + 1).cast(pl.Int32).alias("candidate"),
            (pl.col("killed_metal") - pl.col("lost_metal")).alias("net"),
        )
        .group_by("candidate")
        .agg(
            pl.len().alias("missions"),
            pl.col("trade").mean().alias("mean_trade"),
            pl.col("net").mean().alias("net_metal_per_mission"),
            pl.col("net").sum().alias("net_metal"),
        )
        .sort("candidate")
    )


def _ranked(table: pl.DataFrame, column: str) -> list[int]:
    """The candidates best first by `column`, the model's order first among equals."""
    return table.sort([column, "candidate"], descending=[True, False])["candidate"].to_list()


def _listed(candidates: list[int]) -> str:
    return ", ".join(str(candidate) for candidate in candidates)
