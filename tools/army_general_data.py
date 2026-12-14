"""The general's examples: what each player's team knew at a moment, per cell of the map,
and where the player's army stood then and later. One directory per game.

    uv run python -m tools.army_general_data OUT --split validation --matches 9809054
    uv run python -m tools.army_general_data OUT --split train --games 200

Moments, cells and targets come from the SQL of ``tools/sql/army_general`` over the
policy table's timelines and the army table's threats and hurt events, with the shared
views of `reason8.context.views_sql`. Teammates' pings come from the replay drawings
(`reason8.analysis.pings`). ``--games`` takes that many games of the split in a fixed
order, the army models' games first (``--first``).
"""

import argparse
import json
import random
import time
from pathlib import Path

import duckdb
import polars as pl
from polars import col

from reason8 import paths
from reason8.analysis import pings as ping_analysis
from reason8.analysis.unit_classes import ARMY, SCOUT
from reason8.context import views_sql
from reason8.context.army_loader import CLASS_INDEX
from reason8.context.army_views_sql import SQL_DIRECTORY as ARMY_VIEWS
from reason8.context.army_views_sql import set_numbering
from reason8.replays.replay import GAME_SPEED

SQL = Path(__file__).parent / "sql" / "army_general"
SECOND = GAME_SPEED
#: Map units per cell: divides all three maps of the games (6144, 8192, 10240, 12288),
#: about one fight's area (threats within 800 units are one threat).
CELL = 1024
HORIZONS = (0, 30 * SECOND, 60 * SECOND, 120 * SECOND)
TICK = 30 * SECOND
LAST_MOMENT = 18 * 60 * SECOND
END = LAST_MOMENT + HORIZONS[-1]
MOMENT_KINDS = ("ping", "help", "threat", "big", "loss", "sighting", "arrival")
SETTINGS = {
    "cell": CELL,
    "tick_frames": TICK,
    "last_frame": LAST_MOMENT,
    "end_frame": END,
    "horizon_frames": HORIZONS[-1],
    "debounce_frames": 5 * SECOND,
    "snapshot_frames": 5 * SECOND,
    "arrival_frames": 15 * SECOND,
    "arrival_share": 0.15,
    "arrival_metal": 300,
    "big_metal": 2000,
    "loss_frames": 60 * SECOND,
    "damage_frames": 30 * SECOND,
    "event_frames": 90 * SECOND,
    "event_half_life_frames": 30 * SECOND,
}
FILES = (
    "01_timelines.sql",
    views_sql.SHARED_SQL / "lives.sql",
    "02_army.sql",
    "03_snapshots.sql",
    "04_events.sql",
    "05_moments.sql",
    views_sql.SHARED_SQL / "lives.sql",
    views_sql.SHARED_SQL / "enemy_sightings.sql",
    ARMY_VIEWS / "radar_error.sql",
    "06_cells.sql",
    "07_targets.sql",
)
HELP_WORDS = ("need", "help")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--matches", type=int, nargs="*")
    parser.add_argument("--games", type=int)
    parser.add_argument("--first", type=Path, help="a directory whose games come first")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--policy", type=Path, help="the policy table (default: policy_v2)")
    parser.add_argument("--army", type=Path, help="the army table (default: army_v5)")
    arguments = parser.parse_args(argv)
    sources = Sources(arguments.split, arguments.policy, arguments.army)
    for game in sources.chosen(arguments.matches, arguments.games, arguments.first):
        target = arguments.out / arguments.split / str(game["match_id"])
        if (target / "done.json").exists():
            continue
        started = time.monotonic()
        tables = build_game(sources, game, arguments.threads)
        target.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.write_parquet(target / f"{name}.parquet")
        seconds = time.monotonic() - started
        summary = {"map": game["map"], "moments": len(tables["moments"]), "seconds": seconds}
        (target / "done.json").write_text(json.dumps(summary) + "\n")
        print(game["match_id"], json.dumps(summary), flush=True)


class Sources:
    """Where one split's tables are."""

    def __init__(self, split, policy=None, army=None):
        datasets = paths.data_dir() / "datasets"
        self.split = split
        self.policy = policy or datasets / "policy_v2"
        self.army = army or datasets / "army_v5"
        self.tables = paths.data_dir() / "tables"
        self.games = pl.read_parquet(self.policy / "games.parquet").filter(col("split") == split)
        self.kinds = pl.read_parquet(self.army / "unit_classes.parquet").select(
            "unit_def", "class", "metal", "extractor"
        )

    def chosen(self, matches, count, first):
        games = self.games.sort("match_id")
        if matches:
            return games.filter(col("match_id").is_in(matches)).iter_rows(named=True)
        listed = []
        if first is not None:
            listed = sorted(
                int(path.name.split(".")[0]) for path in (first / self.split).glob("*.steps")
            )
        rest = [match for match in games["match_id"].to_list() if match not in set(listed)]
        random.Random(0).shuffle(rest)
        order = (listed + rest)[:count]
        by_match = {row["match_id"]: row for row in games.iter_rows(named=True)}
        return [by_match[match] for match in order]

    def variables(self):
        timelines = self.policy / "timelines"
        return {
            "units_file": str(timelines / "units" / f"{self.split}.parquet"),
            "positions_file": str(timelines / "positions" / f"{self.split}.parquet"),
            "sight_file": str(timelines / "sight" / f"{self.split}.parquet"),
            "teams_file": str(self.policy / "teams.parquet"),
            "threats_file": str(self.army / "threats" / f"{self.split}.parquet"),
            "hurt_file": str(self.army / "hurt" / f"{self.split}.parquet"),
        }


def team_pings(sources, replay):
    """Hand-drawn pings of a game with the team that drew them and whether they ask for help."""
    points, players = ping_analysis.drawings(sources.tables, [replay])
    schema = {
        "team": pl.Int32,
        "frame": pl.Int32,
        "x": pl.Float32,
        "z": pl.Float32,
        "help": pl.Boolean,
    }
    if points.is_empty():
        return pl.DataFrame(schema=schema)
    joined = ping_analysis.pings(points, players)
    words = list(ping_analysis.WORDS)
    asks = [f"word_{words.index(word)}" for word in HELP_WORDS]
    teams = players.select("player", col("team_id").alias("team"))
    return joined.join(teams, on="player").select(
        col("team").cast(pl.Int32),
        col("frame").cast(pl.Int32),
        col("x").cast(pl.Float32),
        col("z").cast(pl.Float32),
        pl.any_horizontal(asks).alias("help"),
    )


def build_game(sources, game, threads=4):
    with views_sql.temporary_database(threads=threads, memory_limit="6GB") as connection:
        vocabulary = sources.kinds["unit_def"].to_list()
        type_class = [
            CLASS_INDEX.get(name, CLASS_INDEX["other"]) for name in sources.kinds["class"]
        ]
        set_numbering(connection, vocabulary, type_class)
        views_sql.table_of(connection, "kinds", sources.kinds)
        views_sql.table_of(connection, "pings", team_pings(sources, game["replay"]))
        variables = {
            **sources.variables(),
            **SETTINGS,
            "game": game["match_id"],
            "game_end_frame": game["until_frame"],
            "horizons": list(HORIZONS),
            "army_classes": [name for name in ARMY if name != SCOUT],
            "moment_kinds": list(MOMENT_KINDS),
        }
        map_size = connection.execute(
            "select max(map_x), max(map_z) from read_parquet(?) where match_id = ?",
            [variables["teams_file"], game["match_id"]],
        ).fetchone()
        variables["columns"] = map_size[0] // CELL
        variables["rows"] = map_size[1] // CELL
        for name, value in variables.items():
            connection.execute(f"set variable {name} = ?", [value])
        for file in FILES:
            path = file if isinstance(file, Path) else SQL / file
            try:
                connection.execute(path.read_text())
            except duckdb.Error as error:
                raise RuntimeError(f"{path.name}: {error}") from error

        def read(query):
            return pl.from_arrow(connection.sql(query).to_arrow_table())

        moments = read(
            "select moment.team, moment.frame, moment.tick, moment.kinds, army.metal, army.units "
            "from candidate_moments as moment "
            "join moment_army as army using (team, frame) "
            "semi join game_moments as kept "
            "on kept.team = moment.team and kept.state_frame = moment.frame "
            "order by team, frame"
        )
        game_columns = [
            pl.lit(game["match_id"], pl.Int64).alias("match_id"),
            pl.lit(game["map"]).alias("map"),
            pl.lit(variables["columns"], pl.Int16).alias("columns"),
            pl.lit(variables["rows"], pl.Int16).alias("rows"),
        ]
        return {
            "moments": moments.with_columns(game_columns),
            "cells": read("select * from moment_cells order by team, frame"),
            "targets": read("select * from moment_targets order by team, frame, horizon"),
            "starts": read("select * from starts order by team"),
            "events": read("select * from events order by team, frame"),
        }


if __name__ == "__main__":
    main()
