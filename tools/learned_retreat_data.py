"""Hit seconds of army units or mobile workers, to study when players pull them back.

    uv run python -m tools.learned_retreat_data players OUT --games 600
    uv run python -m tools.learned_retreat_data bot OUT \
        --results 'data/jobs/results/*retreat-arm*'

`players` reads the clean, re-simulated games (`reason8.openings.clean`) straight from
their state exports; `bot` reads the state exports of the evaluation games and keeps
Reason8's units. Each batch of games becomes one parquet file of `02_seconds.sql`'s rows.
"""

import argparse
import glob
import hashlib
import json
import random
import time
from pathlib import Path

import duckdb
import polars as pl

from reason8 import paths
from reason8.analysis import army
from reason8.army.general_data import cached_disguises, check_disguises, newest_unit_defs
from reason8.evaluation.games import RESULT_NAME, TEAMS_NAME, result_paths
from tools.army_general_data import in_policy
from tools.army_recipes import recipe_sha256

SQL = Path(__file__).parent / "sql" / "learned_retreat"
FILES = ("01_state.sql", "02_seconds.sql")
TABLES = ("units", "positions", "unit_damage", "events", "visibility")
SETTINGS = {
    "radius": 600.0,
    "episode_gap": 20 * 30,
    "order_home": 300.0,
    "order_away": 300.0,
}


def main(argv=None):
    args = _arguments(argv)
    games, teams = player_games(args) if args.source == "players" else bot_games(args)
    kinds = kinds_table(args.policy, workers=args.workers)
    batches = [games[start : start + args.batch] for start in range(0, len(games), args.batch)]
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = args.out / "extract.json"
    inputs = {
        "source": args.source,
        "workers": args.workers,
        "batch": args.batch,
        "batches": len(batches),
        "recipe": extraction_sha256(),
        "inputs": input_signature(games, teams, kinds),
    }
    if metadata.exists():
        if (
            json.loads(metadata.read_text()) != inputs
            or saved_signature(args.out) != inputs["inputs"]
        ):
            raise ValueError(f"{args.out}: retreat inputs changed, use a fresh directory")
    elif any(args.out.glob("seconds-*.parquet")):
        raise ValueError(f"{args.out}: unverified retreat examples, use a fresh directory")
    else:
        games.write_parquet(args.out / "games.parquet")
        teams.write_parquet(args.out / "teams.parquet")
        kinds.write_parquet(args.out / "unit_classes.parquet")
        temporary = metadata.with_suffix(".tmp")
        temporary.write_text(json.dumps(inputs, indent=2) + "\n")
        temporary.replace(metadata)
    for number, batch in enumerate(batches):
        target = args.out / f"seconds-{number:04d}.parquet"
        if target.is_file():
            continue
        started = time.time()
        batch_teams = teams.filter(pl.col("game").is_in(batch["game"].implode()))
        rows = run_batch(batch, batch_teams, kinds, args)
        temporary = target.with_suffix(".tmp")
        rows.write_parquet(temporary)
        temporary.replace(target)
        print(
            f"batch {number + 1}/{len(batches)}: {len(rows):,} rows, {time.time() - started:.0f} s"
        )


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=("players", "bot"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", action="store_true", help="commander and mobile builder hits")
    parser.add_argument("--games", type=int)
    parser.add_argument("--clean-games", type=Path, help="frozen clean games.parquet for training")
    parser.add_argument("--state", type=Path, default=paths.data_dir() / "state-v8")
    parser.add_argument(
        "--policy",
        type=Path,
        default=paths.data_dir() / "datasets" / army.POLICY_TABLE,
        help="policy table for unit classes",
    )
    parser.add_argument(
        "--policy-games", action="store_true", help="use only clean games of the policy table"
    )
    parser.add_argument(
        "--spill", type=Path, default=paths.data_dir() / "scratch" / "learned-retreat" / "spill"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--results", help="glob of the evaluation job result folders")
    parser.add_argument("--memory", default="3GB")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    if args.source == "bot" and not args.results:
        parser.error("bot extraction needs --results")
    return args


def player_games(args) -> tuple[pl.DataFrame, pl.DataFrame]:
    data = paths.data_dir()
    clean = pl.read_parquet(
        args.clean_games or data / "datasets" / "clean_games" / "games.parquet"
    ).filter(pl.col("clean") & pl.col("state_checked"))
    if args.policy_games:
        clean = in_policy(clean, args.policy)
    rows = []
    for game in clean.sort("match_id").iter_rows(named=True):
        replay = game["replay_file_name"].removesuffix(".sdfz")
        folder = args.state / paths.partition(replay)
        if not args.policy_games and not (folder / f"{replay}.positions.parquet").exists():
            continue
        rows.append(
            {
                "match_id": game["match_id"],
                "replay": replay,
                "map": game["map"],
                "split": game["split"],
                "prefix": str(folder / f"{replay}."),
            }
        )
    if args.workers and len({row["replay"] for row in rows}) != len(rows):
        raise ValueError("Duplicate replay in worker splits")
    random.Random(args.seed).shuffle(rows)
    games = (
        pl.DataFrame(rows[: args.games])
        .with_row_index("game")
        .with_columns(pl.col("game").cast(pl.Int64))
    )
    teams = []
    with duckdb.connect(config={"threads": 1, "memory_limit": "512MB"}) as connection:
        for game in games.iter_rows(named=True):
            for team in game_teams(connection, game["prefix"]):
                teams.append({**team, "game": game["game"], "role": None})
    return games, pl.DataFrame(teams)


def bot_games(args) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = []
    teams = []
    with duckdb.connect(config={"threads": 1, "memory_limit": "512MB"}) as connection:
        for folder in sorted(Path(name) for name in glob.glob(args.results)):
            directory = folder / "games"
            roles = pl.read_parquet(directory / TEAMS_NAME)
            # games/<map>/<seed>-<side>, or games/<seed>-<side> when one map was played
            for positions in result_paths(directory, filename="state.positions.parquet"):
                game_folder = positions.parent
                result = game_folder / RESULT_NAME
                if result.is_file() and not json.loads(result.read_text(encoding="utf-8"))["ok"]:
                    continue
                if not positions.is_file():
                    raise FileNotFoundError(f"Missing selected game positions: {positions}")
                index = len(rows)
                replay, map_name = connection.sql(
                    f"select replay, map from '{game_folder}/state.game.parquet'"
                ).fetchall()[0]
                seed_side = game_folder.name
                seed, side = seed_side.split("-")
                rows.append(
                    {
                        "match_id": index,
                        "replay": replay,
                        "map": map_name,
                        "split": folder.name,
                        "prefix": str(game_folder / "state."),
                    }
                )
                game_roles = roles.filter(
                    (pl.col("map") == map_name)
                    & (pl.col("seed") == int(seed))
                    & (pl.col("game") == side)
                )
                playing = game_teams(connection, rows[-1]["prefix"])
                ais = dict(zip(game_roles["team"], game_roles["ai"], strict=True))
                if not ais or ais.keys() - {team["team"] for team in playing}:
                    raise ValueError(f"{game_folder}: team roles do not match the game")
                if len(ais) != game_roles.height or not all(ais.values()):
                    raise ValueError(f"{game_folder}: duplicate or missing team roles")
                for team in playing:
                    teams.append({**team, "game": index, "role": ais.get(team["team"])})
    if not rows:
        raise ValueError(f"{args.results}: no successful evaluation games")
    games = pl.DataFrame(rows).with_row_index("game")
    return games.with_columns(pl.col("game").cast(pl.Int64)), pl.DataFrame(teams)


def game_teams(connection, prefix: str) -> list[dict]:
    (teams,) = connection.execute(
        "select teams from read_parquet(?)", [f"{prefix}game.parquet"]
    ).fetchall()[0]
    return [
        {"team": team["team"], "ally_team": team["ally_team"]} for team in teams if not team["gaia"]
    ]


def kinds_table(policy: Path | None = None, *, workers: bool = False) -> pl.DataFrame:
    data = paths.data_dir()
    policy = policy or data / "datasets" / army.POLICY_TABLE
    kinds = army.army_classes(data, policy)
    columns = ["unit_def", "class", "metal", "health", "speed", "range"]
    if workers:
        kinds = worker_roles(kinds, policy, data / "bar")
        columns.extend(("moves", "worker_role"))
    classes = data / army.OUT / "unit_classes.parquet"
    return cached_disguises(
        classes.with_name("unit_disguises.parquet"),
        kinds.select(columns),
        content=data / "bar",
        games=pl.read_parquet(policy / "games.parquet", columns=["game"])["game"],
        classes_signature=pl.read_parquet_metadata(classes)["reason8.classes"],
    )


def worker_roles(kinds: pl.DataFrame, policy: Path, content: Path) -> pl.DataFrame:
    builders = pl.read_parquet(policy / "builder_types.parquet")
    mobile = builders.filter(
        pl.col("builder_moves")
        & (pl.col("builder_kind").is_in(["commander", "construction"]) | pl.col("can_resurrect"))
    )
    names = set(mobile["builder_unit"])
    definitions = newest_unit_defs(content, builders["game"], names)
    roles = {}
    for name in sorted(names):
        unit = definitions.get(name)
        if unit is None or unit.is_static:
            raise ValueError(f"Missing mobile worker definition for {name}")
        if unit.custom.get("iscommander"):
            roles[name] = "commander"
        elif unit.fields.get("canfly"):
            roles[name] = "air"
        elif unit.fields.get("canresurrect") and not unit.build_options:
            roles[name] = "rezbot"
        else:
            roles[name] = "ground"
    kinds = kinds.with_columns(
        worker_role=pl.col("unit_def").replace_strict(roles, default=None, return_dtype=pl.String)
    )
    eligible = kinds.filter(pl.col("moves") & pl.col("class").is_in(["commander", "builder"]))
    if missing := names - set(eligible["unit_def"]):
        raise ValueError(f"Missing worker classes: {sorted(missing)}")
    return kinds


def extraction_sha256() -> str:
    return recipe_sha256(_arguments, (SQL / name for name in FILES))


def training_kinds(
    folder: Path, *, policy: Path | None = None, workers: bool = False, source: str = "players"
) -> pl.DataFrame:
    metadata = folder / "extract.json"
    if not metadata.is_file():
        raise ValueError(f"{folder}: missing retreat metadata, rebuild the examples")
    inputs = json.loads(metadata.read_text())
    if (
        inputs["source"] != source
        or inputs["recipe"] != extraction_sha256()
        or inputs["workers"] != workers
    ):
        raise ValueError(f"{folder}: expected current {source} examples")
    expected = {f"seconds-{n:04d}.parquet" for n in range(inputs["batches"])}
    if not expected or expected != {p.name for p in folder.glob("seconds-*.parquet")}:
        raise ValueError(f"{folder}: incomplete retreat batches")
    kinds = pl.read_parquet(folder / "unit_classes.parquet")
    if saved_signature(folder) != inputs["inputs"]:
        raise ValueError(f"{folder}: retreat inputs changed, rebuild the examples")
    if not kinds.equals(kinds_table(policy, workers=workers)):
        raise ValueError(f"{folder}: retreat unit classes changed, rebuild the examples")
    return kinds


def saved_signature(folder: Path) -> str:
    return input_signature(
        pl.read_parquet(folder / "games.parquet"),
        pl.read_parquet(folder / "teams.parquet"),
        pl.read_parquet(folder / "unit_classes.parquet"),
    )


def input_signature(games: pl.DataFrame, teams: pl.DataFrame, kinds: pl.DataFrame) -> str:
    digest = hashlib.sha256()
    for frame in (games, teams, kinds):
        digest.update(frame.write_json().encode())
    for prefix in games["prefix"]:
        for name in (*TABLES, queue_table(kinds)):
            stat = Path(f"{prefix}{name}.parquet").stat()
            digest.update(f"{stat.st_size} {stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def queue_table(kinds: pl.DataFrame) -> str:
    return "queues" if "worker_role" in kinds.columns else "army_queues"


def run_batch(
    batch: pl.DataFrame, batch_teams: pl.DataFrame, kinds: pl.DataFrame, args
) -> pl.DataFrame:
    with duckdb.connect(
        config={"memory_limit": args.memory, "threads": args.threads}
    ) as connection:
        connection.execute("set temp_directory = ?", [str(args.spill)])
        batch_games = batch.select("prefix", "game")
        connection.register("batch_games", batch_games.to_arrow())
        connection.register("batch_teams", batch_teams.to_arrow())
        workers = "worker_role" in kinds.columns
        target = pl.col("worker_role") if workers else pl.col("class")
        connection.register("kinds", kinds.with_columns(target_class=target).to_arrow())
        connection.execute("set variable workers = ?", [workers])
        queue = queue_table(kinds)
        connection.execute("set variable queue_suffix = ?", [f"{queue}.parquet"])
        for table in (*TABLES, "order"):
            source = queue if table == "order" else table
            files = [f"{prefix}{source}.parquet" for prefix in batch["prefix"]]
            connection.execute(f"set variable {table}_files = $files", {"files": files})
        for name, value in SETTINGS.items():
            connection.execute(f"set variable {name} = {value}")
        for file in FILES:
            connection.execute((SQL / file).read_text())
        played = connection.sql("select distinct unit_def from lives")
        check_disguises(kinds, played.pl()["unit_def"])
        rows = pl.from_arrow(connection.sql("select * from seconds").arrow())
    if not workers:
        rows = rows.drop("from_frame", "episode")
    return rows.join(batch.select("game", "match_id"), on="game")


if __name__ == "__main__":
    main()
