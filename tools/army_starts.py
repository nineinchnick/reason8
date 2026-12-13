"""Export the starting points available to each army-order viewer.

Run `uv run python -m tools.army_starts ORDERS OUT.parquet`. Coordinates are
in map units. Use only rows with frame <= the decision's state_frame. Position
and role describe the viewer on the own row only, for reporting by start.
"""

import argparse
import json
from pathlib import Path

import polars as pl
from polars import col

from reason8 import paths
from reason8.analysis.unit_classes import COMMANDER
from reason8.army.orders import FORMAT
from reason8.context.table import state_dir, state_stem
from reason8.game.positions import position_of, recommended_positions, spot_radii, team_sides
from reason8.headless.tables import table_path
from reason8.replays import tables
from reason8.replays.replay import Replay

SCHEMA = {
    "match_id": pl.Int64,
    "player_slot": pl.Int16,
    "kind": pl.String,
    "x": pl.Float32,
    "z": pl.Float32,
    "frame": pl.Int32,
    "position": pl.String,
    "role": pl.String,
    "layout_source": pl.String,
}


def _friendly_starts(events: pl.LazyFrame, players: list[int], commanders: list[str]):
    """Take each friendly team's first creation, ignoring transfers and respawns."""
    starts = (
        events.filter(
            col("team").is_in(players),
            col("kind") == "created",
            col("unit_def").is_in(commanders),
        )
        .select("team", "frame", "unit_id", "x", "z")
        .sort("frame", "unit_id")
        .unique("team", keep="first", maintain_order=True)
        .collect()
    )
    if (
        len(starts) != len(players)
        or starts.select("frame", "x", "z").null_count().sum_horizontal().item()
    ):
        raise ValueError(f"Missing commander creation for friendly teams {players}")
    return {team: (frame, (x, z)) for team, frame, _, x, z in starts.iter_rows()}


def game_starts(
    match_id: int,
    header: Replay,
    teams: pl.DataFrame,
    events: pl.LazyFrame,
    commanders: list[str],
) -> pl.DataFrame:
    """Use only the public roster for layout size. No replay start picks are needed."""
    groups = teams.group_by("ally_team").agg(col("team").sort()).sort("ally_team")
    positions, source = recommended_positions(header)
    shape = len(groups), groups["team"].list.len().max()
    layout = positions.layout_for(*shape) if positions else None
    if layout is None or len(layout.sides) != shape[0] or not all(layout.sides):
        raise ValueError(f"No public start layout for match {match_id} with shape {shape}")
    radii = spot_radii(layout)
    rows = []
    for alliance, players in groups.iter_rows():
        friendly = _friendly_starts(events, players, commanders)
        for viewer in players:
            for side in layout.sides:
                for point in side:
                    rows.append(
                        (match_id, viewer, "public", point.x, point.z, 0, None, None, source)
                    )

            # Matching all alliances to sides would let an opponent's start
            # change our label. Even a later ally is unknown at our creation.
            frame, start = friendly[viewer]
            known = [point for created, point in friendly.values() if created <= frame]
            side_index = team_sides(layout, {alliance: known})[alliance]
            own = position_of(layout, side_index, start, radii)
            rows.append((match_id, viewer, "own", *start, frame, own.spawn_point, own.role, source))
            for player, (created, point) in friendly.items():
                if player != viewer:
                    rows.append((match_id, viewer, "ally", *point, created, None, None, source))
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")


def export(orders: Path, matches: list[int] | None = None) -> pl.DataFrame:
    manifest = json.loads((orders / "manifest.json").read_text())
    if manifest["format"] != FORMAT:
        raise ValueError("Expected player army orders")
    classes = paths.data_dir() / "datasets" / manifest["army_table"] / "unit_classes.parquet"
    commanders = pl.read_parquet(classes).filter(col("class") == COMMANDER)["unit_def"].to_list()
    games = pl.read_parquet(orders / "games.parquet")
    if matches is not None:
        games = games.filter(col("match_id").is_in(matches))
        if set(games["match_id"]) != set(matches):
            raise ValueError("Missing requested matches")
    teams = pl.read_parquet(orders / "teams.parquet").filter(
        col("match_id").is_in(games["match_id"].implode())
    )
    if games.is_empty() or games["match_id"].n_unique() != len(games):
        raise ValueError("Expected unique army games")
    if (
        set(teams["match_id"]) != set(games["match_id"])
        or teams.select("match_id", "team").is_duplicated().any()
    ):
        raise ValueError("Missing or duplicate team records")

    # Read only public game metadata. The players table contains private picks.
    names = games["replay"].to_list()
    source = tables.open_source(replays=names, tables=[tables.GAMES])
    options = (
        source.scan(tables.GAMES, names).select("replay", "map", "match_id", "modoptions").collect()
    )
    games = games.join(options, on=["replay", "map", "match_id"], how="left", validate="1:1")
    result = []
    for game in games.sort("match_id").iter_rows(named=True):
        match = game["match_id"]
        header = Replay(
            {"meta": {"map": game["map"]}, "modoptions": tables.options_dict(game["modoptions"])}
        )
        events = pl.scan_parquet(
            table_path(state_stem(state_dir(), game["replay"]), "events")
        ).filter(col("replay") == game["replay"], col("frame") <= game["until_frame"])
        result.append(
            game_starts(match, header, teams.filter(col("match_id") == match), events, commanders)
        )
    return pl.concat(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--matches", type=int, nargs="+", help="restrict to these match IDs")
    args = parser.parse_args()
    starts = export(args.orders, args.matches)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    starts.write_parquet(args.out)
    print(starts.group_by("layout_source", "kind").agg(col("match_id").n_unique(), pl.len()))


if __name__ == "__main__":
    main()
