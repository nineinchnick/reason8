"""The general's examples: what each player's team knew at a moment, per cell of the map,
and where the player's army stood then and later. One directory per game.

    uv run python -m tools.army_general_data OUT --split validation --matches 9809054
    uv run python -m tools.army_general_data OUT --split train --games 200

Every game uses its saved state, replay commands and the same policy vocabulary.
The clean-games table supplies the split and takeover verdict. The general's SQL reads
the timelines, teams, damage and threats prepared for this game.
Teammates' pings come from the replay drawings (`reason8.analysis.pings`). ``--games``
takes that many games of the split in a fixed order. ``--steps`` makes a moment of every
5 s step instead of the ticks and events, and adds what the player answered at each
(`10_answers.sql`): ``answers`` and ``destinations``.
"""

import argparse
import hashlib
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
    ANSWER_FILES,
    ANSWER_SETTINGS,
    BIRTH_FILES,
    CELL,
    FIGHTER,
    FILES,
    HORIZONS,
    KNOWLEDGE_FILES,
    KNOWLEDGE_SETTINGS,
    MOMENT_KINDS,
    SETTINGS,
    SQL,
    STEP_FRAMES,
    cached_general_kinds,
    cached_structure_shapes,
    load_knowledge,
    load_sight_entries,
    run_files,
    start_spots,
    submerged_structures,
    unit_classes_sha256,
)
from reason8.context import army as army_table
from reason8.context import entities, policy, views_sql
from reason8.context import table as decisions
from reason8.context.army_loader import CLASS_INDEX
from reason8.context.army_views_sql import set_numbering
from reason8.game import maps, terrain
from reason8.headless import tables as state_tables
from tools.army_recipes import recipe_sha256

HELP_WORDS = ("need", "help")


def main(argv=None):
    arguments = _arguments(argv)
    sources = Sources(
        arguments.split,
        clean=arguments.from_state,
        out=arguments.out,
        policy_dir=arguments.policy,
        policy_games=arguments.policy_games,
        state=arguments.state,
    )
    recipe = extraction_sha256(steps=arguments.steps)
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
            # folders made before step moments existed hold ticks and events
            if previous.get("steps", False) is not arguments.steps:
                raise ValueError(
                    f"{target}: step moments changed or unknown, rebuild in a new directory"
                )
            if previous.get("unit_classes_sha256") != classes_hash:
                raise ValueError(
                    f"{target}: unit classes changed or unknown, rebuild in a new directory"
                )
            if (
                previous.get("extraction_sha256") != recipe
                or previous.get("inputs_sha256") != sources.inputs_sha256(game)
                or previous.get("outputs") != output_sizes(target)
            ):
                raise ValueError(f"{target}: stale or incomplete examples, use a fresh directory")
            continue
        inputs = sources.inputs_sha256(game)
        started = time.monotonic()
        sources.prepare(game)
        tables = build_game(
            sources, game, arguments.threads, arguments.whole_games, steps=arguments.steps
        )
        target.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.write_parquet(target / f"{name}.parquet")
        seconds = time.monotonic() - started
        summary = {"map": game["map"], "moments": len(tables["moments"]), "seconds": seconds}
        summary["whole_games"] = arguments.whole_games
        summary["steps"] = arguments.steps
        summary["unit_classes_sha256"] = classes_hash
        summary["extraction_sha256"] = recipe
        summary["inputs_sha256"] = inputs
        summary["outputs"] = output_sizes(target)
        temporary = done.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary) + "\n")
        temporary.replace(done)
        print(game["match_id"], json.dumps(summary), flush=True)


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--matches", type=int, nargs="+")
    parser.add_argument("--games", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--policy-games", action="store_true", help="use only clean games of the policy table"
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=policy.dataset_dir(army_analysis.POLICY_TABLE),
        help="the policy table (default: %(default)s)",
    )
    parser.add_argument(
        "--state",
        type=Path,
        default=decisions.state_dir(),
        help="the state tables of the games (default: %(default)s)",
    )
    parser.add_argument(
        "--from-state",
        type=Path,
        metavar="CLEAN",
        default=paths.data_dir() / "datasets" / "clean_games",
        help="clean-games directory (default: datasets/clean_games)",
    )
    parser.add_argument(
        "--whole-games",
        action="store_true",
        help="moments until the end of each game, not only up to minute 18",
    )
    parser.add_argument(
        "--steps",
        action="store_true",
        help="a moment every 5 s step, with the player's answers at each",
    )
    return parser.parse_args(argv)


def extraction_sha256(*, steps: bool = False) -> str:
    root = paths.REPO_ROOT / "reason8"
    files = [
        *(
            root / name
            for name in (
                "army/general_data.py",
                "game/maps.py",
                "game/models.py",
                "game/terrain.py",
                *army_analysis.GAME_SOURCES,
                "analysis/pings.py",
                "context/army.py",
                "context/builders.py",
                "context/entities.py",
                "context/policy.py",
                "context/army_views_sql.py",
                "headless/tables.py",
            )
        ),
        *(SQL / name for name in (*FILES, *KNOWLEDGE_FILES, *BIRTH_FILES)),
        # the answers' SQL shapes only step builds: editing it leaves tick builds' recipe as is
        *(SQL / name for name in (ANSWER_FILES if steps else ())),
    ]
    return recipe_sha256(_arguments, files)


def output_sizes(target: Path) -> dict[str, int]:
    return {path.name: path.stat().st_size for path in sorted(target.glob("*.parquet"))}


class Sources:
    """One clean split from saved state, including games absent from older tables."""

    def __init__(self, split, *, clean, out, policy_dir=None, state=None, policy_games=False):
        data = paths.data_dir()
        self.split = split
        self.policy = policy_dir or policy.dataset_dir(army_analysis.POLICY_TABLE)
        self.state = state or decisions.state_dir()
        self.tables = data / "tables"
        self.maps = data / "bar" / "maps"
        self.work = out / "work"
        self.folder = None
        self.games = self._clean_games(clean, policy_games=policy_games)
        self.settings = army_analysis.unit_settings(data, self.policy)
        self.kinds = cached_general_kinds(
            out / "unit_kinds.parquet",
            army_analysis.army_classes(data, self.policy),
            content=data / "bar",
            games=pl.read_parquet(self.policy / "games.parquet", columns=["game"])["game"],
        )
        self.shapes = cached_structure_shapes(
            out / "structure_shapes.parquet",
            self.kinds["unit_def"],
            content=data / "bar",
            games=pl.read_parquet(self.policy / "games.parquet", columns=["game"])["game"],
        )

    def state_file(self, replay, table):
        return state_tables.table_path(decisions.state_stem(self.state, replay), table)

    def inputs_sha256(self, game):
        replay = game["replay"]
        day = replay[:10]
        files = [
            *(self.state_file(replay, table) for table in state_tables.TABLES),
            *(
                self.tables / f"date={day}" / f"{day}.{name}.parquet"
                for name in ("commands", "selections", "drawings", "players")
            ),
            *(
                self.policy / f"{name}.parquet"
                for name in ("unit_types", "metal_spots", "builder_types")
            ),
            # the start spots and the heights under the structures
            maps.map_list_path(),
            self.maps / terrain.archive_name(game["map"]),
        ]
        # The state and replay tables can be large. Detect replacements without reading
        # several hundred GB just to resume a stopped extract.
        digest = hashlib.sha256(json.dumps(game, sort_keys=True).encode())
        for path in files:
            stat = path.stat()
            digest.update(f"{path.resolve()} {stat.st_size} {stat.st_mtime_ns}\n".encode())
        return digest.hexdigest()

    def chosen(self, matches, count):
        games = self.games.sort("match_id")
        if matches:
            missing = set(matches) - set(games["match_id"])
            if missing:
                raise ValueError(
                    f"Matches without clean, checked state for {self.split}: {sorted(missing)}"
                )
            return games.filter(col("match_id").is_in(matches)).iter_rows(named=True)
        rest = games["match_id"].to_list()
        random.Random(0).shuffle(rest)
        order = rest[:count]
        by_match = {row["match_id"]: row for row in games.iter_rows(named=True)}
        return [by_match[match] for match in order]

    def _clean_games(self, clean, *, policy_games):
        """The clean games of the split with checked state, as the policy table lists its
        games: the game's end is where its state ends."""
        verdicts = pl.read_parquet(clean / "games.parquet").filter(
            col("clean"), col("state_checked"), col("split") == self.split
        )
        if policy_games:
            verdicts = in_policy(verdicts, self.policy)
        rows = []
        for match_id, file_name, map_name in verdicts.select(
            "match_id", "replay_file_name", "map"
        ).iter_rows():
            replay = file_name.removesuffix(".sdfz")
            path = self.state_file(replay, "game")
            if not path.is_file() and not policy_games:
                continue
            game = pl.read_parquet(
                path, columns=["game", "last_frame", "complete", "version", "map"]
            ).row(0, named=True)
            if not game["complete"] or game["version"] != 8 or game["map"] != map_name:
                raise ValueError(f"{path}: expected complete format 8 state for {map_name}")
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
        return pl.DataFrame(
            rows,
            schema={
                "match_id": pl.Int64,
                "replay": pl.String,
                "map": pl.String,
                "split": pl.String,
                "until_frame": pl.Int64,
                "game": pl.String,
            },
        )

    def prepare(self, game):
        match_id, replay, span = game["match_id"], game["replay"], game["until_frame"]
        found = state_tables.read_game(self.state_file(replay, "game"))
        lines = entities.game_timelines(found, match_id)
        teams = policy.team_rows(self.state, pl.DataFrame([game]))
        allies = {
            int(team): int(ally) for team, ally in teams.select("team", "ally_team").iter_rows()
        }
        settings = self.settings
        played = army_analysis.Game(
            state=found,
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
        _, threats = army_table.game_threats(
            played, hurt, read("visibility"), players, span, settings["class_of"]
        )
        stamp = pl.lit(match_id, pl.Int64).alias("match_id")
        # a folder per game: builds of other games may share `work`, and the previous
        # game's files are no longer needed
        if self.folder is not None:
            shutil.rmtree(self.folder, ignore_errors=True)
        self.folder = self.work / str(match_id)
        self.folder.mkdir(parents=True, exist_ok=True)
        for name, frame in lines.items():
            frame.write_parquet(self.folder / f"{name}.parquet")
        submerged_structures(
            lines["units"], self.shapes, terrain.map_heights(game["map"], self.maps)
        ).write_parquet(self.folder / "submerged.parquet")
        teams.write_parquet(self.folder / "teams.parquet")
        start_spots(game["map"], teams, match_id).write_parquet(self.folder / "start_spots.parquet")
        commands.filter(col("frame").is_not_null()).select(
            stamp, col("frame").cast(pl.Int32), col("targets").alias("unit_id")
        ).explode("unit_id").drop_nulls("unit_id").with_columns(
            col("unit_id").cast(pl.Int32)
        ).unique().write_parquet(self.folder / "commanded.parquet")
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

    def submerged(self):
        return pl.read_parquet(self.folder / "submerged.parquet")

    def variables(self):
        files = {
            f"{name}_file": str(self.folder / f"{name}.parquet")
            for name in ("units", "positions", "sight", "places", "coverage", "features", "reclaim")
        }
        return {
            **files,
            "teams_file": str(self.folder / "teams.parquet"),
            "commanded_file": str(self.folder / "commanded.parquet"),
            "start_spots_file": str(self.folder / "start_spots.parquet"),
            "threats_file": str(self.folder / "threats.parquet"),
            "hurt_file": str(self.folder / "hurt.parquet"),
        }


def in_policy(clean: pl.DataFrame, directory: Path) -> pl.DataFrame:
    games = pl.read_parquet(
        directory / "games.parquet", columns=["match_id", "replay", "map", "split"]
    )
    return clean.with_columns(replay=col("replay_file_name").str.strip_suffix(".sdfz")).join(
        games, on=["match_id", "replay", "map", "split"], how="semi"
    )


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


def build_game(sources, game, threads=4, whole_games=False, *, steps=False):
    with views_sql.connect(threads=threads, memory_limit="6GB") as connection:
        connection.execute("set temp_directory = ?", [str(sources.folder / "spill")])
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
            **ANSWER_SETTINGS,
            "game": game["match_id"],
            "game_end_frame": game["until_frame"],
            "horizons": list(HORIZONS),
            "army_classes": [name for name in ARMY if name != SCOUT] + [FIGHTER],
            "moment_kinds": list(MOMENT_KINDS),
        }
        if whole_games:
            variables["last_frame"] = variables["end_frame"] = game["until_frame"]
        if steps:
            variables["step_frames"] = STEP_FRAMES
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
            submerged=sources.submerged(),
        )
        run_files(connection, KNOWLEDGE_FILES + BIRTH_FILES + (ANSWER_FILES if steps else ()))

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
        answers = {}
        if steps:
            answers = {
                "answers": read("select * from moment_answers order by team, frame"),
                "destinations": read(
                    "select team, frame, is_scout, class, cell.cx as cx, cell.cz as cz, metal "
                    "from moment_destinations order by team, frame, is_scout, class, cx, cz"
                ),
            }
        return {
            **answers,
            "moments": moments.with_columns(game_columns),
            "cells": read("select * from moment_cells order by team, frame"),
            "targets": read("select * from moment_targets order by team, frame, horizon"),
            "starts": read("select * from starts order by team"),
            "enemy_starts": read("select * from enemy_starts order by ally_team, spot"),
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
