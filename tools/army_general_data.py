"""The general's examples: what each player's team knew at a moment, per cell of the map,
and where the player's army stood then and later. One directory per game.

    uv run python -m tools.army_general_data OUT --split validation --matches 9809054
    uv run python -m tools.army_general_data OUT --split train --games 200

Moments, cells and targets come from the SQL of ``reason8/army/sql/general`` over the
policy table's timelines and the army table's threats and hurt events, with the shared
views of `reason8.context.views_sql`. ``--from-state CLEAN`` takes games re-simulated
after those tables were built, the clean ones of the clean-games table in ``CLEAN``, and
makes what the tables would hold of each from its state tables (`StateSources`).
Teammates' pings come from the replay drawings (`reason8.analysis.pings`). ``--games``
takes that many games of the split in a fixed order.
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import polars as pl
from polars import col

from reason8 import paths
from reason8.analysis import army as army_analysis
from reason8.analysis import pings as ping_analysis
from reason8.analysis.unit_classes import ARMY, SCOUT
from reason8.army.general_data import (
    BIRTH_FILES,
    CELL,
    FIGHTER,
    FILES,
    HORIZONS,
    KNOWLEDGE_FILES,
    KNOWLEDGE_SETTINGS,
    MOMENT_KINDS,
    SETTINGS,
    general_kinds,
    load_knowledge,
    load_sight_entries,
    run_files,
    unit_classes_sha256,
)
from reason8.context import army as army_table
from reason8.context import entities, views_sql
from reason8.context.army_loader import CLASS_INDEX
from reason8.context.army_views_sql import set_numbering
from reason8.headless import tables as state_tables

HELP_WORDS = ("need", "help")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--matches", type=int, nargs="+")
    parser.add_argument("--games", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--policy", type=Path, help="the policy table (default: policy_v2)")
    parser.add_argument("--army", type=Path, help="the army table (default: army_v5)")
    parser.add_argument(
        "--state", type=Path, help="the state tables of the games (default: state-v8)"
    )
    parser.add_argument(
        "--from-state",
        type=Path,
        metavar="CLEAN",
        help="games without policy and army tables: the clean ones of the clean-games "
        "table in this directory, from their state tables",
    )
    parser.add_argument(
        "--whole-games",
        action="store_true",
        help="moments until the end of each game, not only up to minute 18",
    )
    arguments = parser.parse_args(argv)
    kinds_file = arguments.out / "unit_kinds.parquet"
    if arguments.from_state:
        sources = StateSources(
            arguments.split,
            arguments.from_state,
            arguments.out / "work",
            arguments.policy,
            arguments.army,
            arguments.state,
            kinds_file=kinds_file,
        )
    else:
        sources = Sources(
            arguments.split,
            arguments.policy,
            arguments.army,
            arguments.state,
            kinds_file=kinds_file,
        )
    classes_hash = unit_classes_sha256(sources.kinds)
    for game in sources.chosen(arguments.matches, arguments.games):
        target = arguments.out / arguments.split / str(game["match_id"])
        done = target / "done.json"
        if done.exists():
            previous = json.loads(done.read_text())
            if previous.get("whole_games") is not arguments.whole_games:
                raise ValueError(
                    f"{target}: extraction window changed or unknown, rebuild in a new directory"
                )
            if previous.get("unit_classes_sha256") != classes_hash:
                raise ValueError(
                    f"{target}: unit classes changed or unknown, rebuild in a new directory"
                )
            continue
        started = time.monotonic()
        sources.prepare(game)
        tables = build_game(sources, game, arguments.threads, arguments.whole_games)
        target.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.write_parquet(target / f"{name}.parquet")
        seconds = time.monotonic() - started
        summary = {"map": game["map"], "moments": len(tables["moments"]), "seconds": seconds}
        summary["whole_games"] = arguments.whole_games
        summary["unit_classes_sha256"] = classes_hash
        done.write_text(json.dumps(summary) + "\n")
        print(game["match_id"], json.dumps(summary), flush=True)


class Sources:
    """Where one split's tables are."""

    def __init__(self, split, policy=None, army=None, state=None, *, kinds_file=None):
        datasets = paths.data_dir() / "datasets"
        self.split = split
        self.policy = policy or datasets / "policy_v2"
        self.army = army or datasets / "army_v5"
        self.state = state or paths.data_dir() / "state-v8"
        self.tables = paths.data_dir() / "tables"
        self.games = pl.read_parquet(self.policy / "games.parquet").filter(col("split") == split)
        self.kinds = self._kinds(kinds_file)
        self._state_files = None

    def _kinds(self, cached):
        """The general's unit kinds (`general_kinds`), kept in `cached` so that every
        game of a directory is built with the same."""
        if cached is not None and cached.exists():
            return pl.read_parquet(cached)
        unit_classes = pl.read_parquet(self.army / "unit_classes.parquet")
        kinds = general_kinds(unit_classes, paths.data_dir() / "bar", self.games["game"])
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            kinds.write_parquet(cached)
        return kinds

    def state_file(self, replay, table):
        """The state table `table` of a game, by its replay's name."""
        if self._state_files is None:
            suffix = ".game.parquet"
            self._state_files = {
                path.name[: -len(suffix)]: path.parent for path in self.state.glob(f"*/*{suffix}")
            }
        return self._state_files[replay] / f"{replay}.{table}.parquet"

    def chosen(self, matches, count):
        games = self.games.sort("match_id")
        if matches:
            missing = set(matches) - set(games["match_id"])
            if missing:
                raise ValueError(
                    f"Matches absent from {self.policy}/{self.split}: {sorted(missing)}"
                )
            return games.filter(col("match_id").is_in(matches)).iter_rows(named=True)
        rest = games["match_id"].to_list()
        random.Random(0).shuffle(rest)
        order = rest[:count]
        by_match = {row["match_id"]: row for row in games.iter_rows(named=True)}
        return [by_match[match] for match in order]

    def prepare(self, game):
        """Make what `variables` names for `game`: nothing, the tables hold every game."""

    def variables(self):
        timelines = self.policy / "timelines"
        return {
            "units_file": str(timelines / "units" / f"{self.split}.parquet"),
            "positions_file": str(timelines / "positions" / f"{self.split}.parquet"),
            "sight_file": str(timelines / "sight" / f"{self.split}.parquet"),
            "places_file": str(timelines / "places" / f"{self.split}.parquet"),
            "coverage_file": str(timelines / "coverage" / f"{self.split}.parquet"),
            "features_file": str(timelines / "features" / f"{self.split}.parquet"),
            "reclaim_file": str(timelines / "reclaim" / f"{self.split}.parquet"),
            "teams_file": str(self.policy / "teams.parquet"),
            "threats_file": str(self.army / "threats" / f"{self.split}.parquet"),
            "hurt_file": str(self.army / "hurt" / f"{self.split}.parquet"),
        }


class StateSources(Sources):
    """Games re-simulated after the policy and army tables were built. `prepare` makes
    what those tables hold of a game, its timelines, teams, threats and hurt events, from
    its state tables with the steps that build them, into files of its own in `work`.
    The unit classes, types and metal spots stay those of the tables."""

    def __init__(self, split, clean, work, policy=None, army=None, state=None, *, kinds_file=None):
        super().__init__(split, policy, army, state, kinds_file=kinds_file)
        self.work = work
        self.folder = None
        self.games = self._clean_games(clean)
        self.settings = army_table.load_settings(paths.data_dir(), self.policy)

    def _clean_games(self, clean):
        """The clean games of the split with checked state, as the policy table lists its
        games: the game's end is where its state ends."""
        verdicts = pl.read_parquet(clean / "games.parquet").filter(
            col("clean"), col("state_checked"), col("split") == self.split
        )
        rows = []
        for match_id, file_name, map_name in verdicts.select(
            "match_id", "replay_file_name", "map"
        ).iter_rows():
            replay = file_name.removesuffix(".sdfz")
            try:
                path = self.state_file(replay, "game")
            except KeyError:
                continue
            game = pl.read_parquet(path, columns=["game", "last_frame"]).row(0, named=True)
            rows.append(
                {
                    "match_id": match_id,
                    "replay": replay,
                    "map": map_name,
                    "split": self.split,
                    "until_frame": game["last_frame"],
                    "game": game["game"],
                }
            )
        return pl.DataFrame(rows, schema=self.games.schema)

    def prepare(self, game):
        match_id, replay, span = game["match_id"], game["replay"], game["until_frame"]
        found = state_tables.read_game(self.state_file(replay, "game"))
        lines = entities.game_timelines(found, match_id)
        teams = (
            found["game"]
            .explode("teams")
            .unnest("teams")
            .filter(~col("gaia").fill_null(False))
            .select(
                pl.lit(match_id, pl.Int64).alias("match_id"),
                col("team").cast(pl.Int16),
                col("ally_team").cast(pl.Int16),
                col("map_x").cast(pl.Int32),
                col("map_z").cast(pl.Int32),
            )
        )
        allies = {
            int(team): int(ally) for team, ally in teams.select("team", "ally_team").iter_rows()
        }
        settings = self.settings
        played = army_analysis.Game(
            timelines=lines,
            teams=allies,
            unit_class=settings["unit_class"],
            vocabulary=settings["vocabulary"],
            extractors=settings["extractors"],
            spots=settings["spots"].filter(col("map") == game["map"]),
        )

        def read(table):
            return pl.read_parquet(self.state_file(replay, table))

        # as `reason8.analysis.army.GameInputs` and `reason8.context.army.game_tables` do
        hurt = army_analysis.hurt_events(played, read("hits"), read("events"), read("damage"), span)
        commands = army_analysis.read_commands(self.tables, replay, until_frame=span)
        commanding = set(commands["team"].unique().to_list())
        players = sorted(team for team in allies if team in commanding)
        events = army_analysis.threat_events(
            played,
            hurt,
            read("visibility"),
            players,
            span,
            sighted_senses=army_table.SIGHTED_SENSES,
        )
        threats = army_table.threat_rows(played, events, settings["class_of"])
        stamp = pl.lit(match_id, pl.Int64).alias("match_id")
        # a folder per game: builds of other games may share `work`, and the previous
        # game's files are no longer needed
        if self.folder is not None:
            shutil.rmtree(self.folder, ignore_errors=True)
        self.folder = self.work / str(match_id)
        self.folder.mkdir(parents=True, exist_ok=True)
        for name, frame in lines.items():
            frame.write_parquet(self.folder / f"{name}.parquet")
        teams.write_parquet(self.folder / "teams.parquet")
        threats.select(
            stamp,
            col("team").cast(pl.Int16).alias("player_slot"),
            "frame",
            "kind",
            "x",
            "z",
            "enemy_metal",
        ).write_parquet(self.folder / "threats.parquet")
        hurt.select(
            stamp,
            col("frame").cast(pl.Int32),
            col("unit_id").cast(pl.Int32),
            col("team").cast(pl.Int16),
            col("x").cast(pl.Float32),
            col("z").cast(pl.Float32),
            "how",
            "class",
            col("metal").cast(pl.Float32),
            "moves",
        ).write_parquet(self.folder / "hurt.parquet")

    def variables(self):
        files = {
            f"{name}_file": str(self.folder / f"{name}.parquet")
            for name in ("units", "positions", "sight", "places", "coverage", "features", "reclaim")
        }
        return {
            **files,
            "teams_file": str(self.folder / "teams.parquet"),
            "threats_file": str(self.folder / "threats.parquet"),
            "hurt_file": str(self.folder / "hurt.parquet"),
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


def build_game(sources, game, threads=4, whole_games=False):
    with views_sql.temporary_database(threads=threads, memory_limit="6GB") as connection:
        vocabulary = sources.kinds["unit_def"].to_list()
        # the views number fighters as the aircraft they are
        type_class = [
            CLASS_INDEX.get("air" if name == FIGHTER else name, CLASS_INDEX["other"])
            for name in sources.kinds["class"]
        ]
        set_numbering(connection, vocabulary, type_class)
        views_sql.table_of(connection, "kinds", sources.kinds)
        views_sql.table_of(connection, "pings", team_pings(sources, game["replay"]))
        variables = {
            **sources.variables(),
            **SETTINGS,
            **KNOWLEDGE_SETTINGS,
            "game": game["match_id"],
            "game_end_frame": game["until_frame"],
            "horizons": list(HORIZONS),
            "army_classes": [name for name in ARMY if name != SCOUT] + [FIGHTER],
            "moment_kinds": list(MOMENT_KINDS),
        }
        if whole_games:
            variables["last_frame"] = variables["end_frame"] = game["until_frame"]
        variables["winners"] = winners(sources, game)
        map_size = connection.execute(
            "select max(map_x), max(map_z) from read_parquet(?) where match_id = ?",
            [variables["teams_file"], game["match_id"]],
        ).fetchone()
        variables["columns"] = map_size[0] // CELL
        variables["rows"] = map_size[1] // CELL
        for name, value in variables.items():
            connection.execute(f"set variable {name} = ?", [value])
        load_sight_entries(
            connection, pl.read_parquet(sources.state_file(game["replay"], "visibility"))
        )
        run_files(connection, FILES)
        load_knowledge(
            connection,
            variables,
            game["match_id"],
            variables["end_frame"],
            army_queues=pl.read_parquet(sources.state_file(game["replay"], "army_queues")),
            resources=pl.read_parquet(sources.state_file(game["replay"], "resources")),
        )
        run_files(connection, KNOWLEDGE_FILES + BIRTH_FILES)

        def read(query):
            return pl.from_arrow(connection.sql(query).to_arrow_table())

        moments = read(
            "select moment.team, moment.frame, moment.tick, moment.kinds, army.metal, army.units, "
            "list_contains(getvariable('winners')::integer[], side.ally_team) as won "
            "from candidate_moments as moment "
            "join moment_army as army using (team, frame) "
            "join teams as side using (team) "
            "semi join game_moments as kept "
            "on kept.team = moment.team and kept.state_frame = moment.frame "
            "order by team, frame"
        )
        game_columns = [
            pl.lit(game["match_id"], pl.Int64).alias("match_id"),
            pl.lit(game["map"]).alias("map"),
            pl.lit(variables["columns"], pl.Int16).alias("columns"),
            pl.lit(variables["rows"], pl.Int16).alias("rows"),
            pl.lit(game["until_frame"], pl.Int32).alias("game_end_frame"),
        ]
        return {
            "moments": moments.with_columns(game_columns),
            "cells": read("select * from moment_cells order by team, frame"),
            "targets": read("select * from moment_targets order by team, frame, horizon"),
            "starts": read("select * from starts order by team"),
            "events": read("select * from events order by team, frame"),
            "knowledge": read("select * from knowledge_cells order by team, frame"),
            "globals": read("select * from knowledge_globals order by team, frame"),
            "births": read("select * from births order by team, frame, finished_frame"),
        }


def winners(sources, game):
    """The ally teams that won the game, by its state tables (none for a draw)."""
    found = pl.read_parquet(sources.state_file(game["replay"], "game"), columns=["winners"])
    return [int(team) for team in found["winners"].to_list()[0] or []]


if __name__ == "__main__":
    main()
