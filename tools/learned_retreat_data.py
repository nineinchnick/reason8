"""Hit and exposed seconds of army units, for the study of when players pull a unit out of a fight.

    uv run python -m tools.learned_retreat_data players OUT --games 600
    uv run python -m tools.learned_retreat_data bot OUT \
        --results 'data/jobs/results/*retreat-arm*'

`players` reads the clean, re-simulated games (`reason8.openings.clean`) straight from
their state exports; `bot` reads the state exports of the evaluation games and keeps
Reason8's units. Each batch of games becomes one parquet file of `02_seconds.sql`'s rows.
"""

import argparse
import glob
import random
import time
from pathlib import Path

import duckdb
import polars as pl

from reason8 import paths

SQL = Path(__file__).parent / "sql" / "learned_retreat"
FILES = ("01_state.sql", "01_exposure.sql", "02_seconds.sql")
TABLES = ("units", "positions", "unit_damage", "events", "army_queues", "visibility")
SETTINGS = {
    "radius": 600.0,
    "episode_gap": 20 * 30,
    "order_home": 300.0,
    "order_away": 300.0,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=("players", "bot"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--games", type=int)
    parser.add_argument("--clean-games", type=Path, help="frozen clean games.parquet for training")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--results", help="glob of the evaluation job result folders")
    parser.add_argument("--memory", default="3GB")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    if args.source == "bot" and not args.results:
        parser.error("bot extraction needs --results")
    args.out.mkdir(parents=True)
    games, teams = player_games(args) if args.source == "players" else bot_games(args)
    games.write_parquet(args.out / "games.parquet")
    teams.write_parquet(args.out / "teams.parquet")
    kinds = kinds_table()
    batches = [games[start : start + args.batch] for start in range(0, len(games), args.batch)]
    for number, batch in enumerate(batches):
        target = args.out / f"seconds-{number:04d}.parquet"
        started = time.time()
        batch_teams = teams.filter(pl.col("game").is_in(batch["game"].implode()))
        rows = run_batch(batch, batch_teams, kinds, args)
        rows.write_parquet(target)
        print(
            f"batch {number + 1}/{len(batches)}: {len(rows):,} rows, {time.time() - started:.0f} s"
        )


def player_games(args) -> tuple[pl.DataFrame, pl.DataFrame]:
    data = paths.data_dir()
    clean = pl.read_parquet(
        args.clean_games or data / "datasets" / "clean_games" / "games.parquet"
    ).filter(pl.col("clean") & pl.col("state_checked"))
    state = data / "state-v8"
    rows = []
    for game in clean.sort("match_id").iter_rows(named=True):
        replay = game["replay_file_name"].removesuffix(".sdfz")
        folder = state / f"date={replay[:10]}"
        if (folder / f"{replay}.positions.parquet").exists():
            rows.append(
                {
                    "match_id": game["match_id"],
                    "replay": replay,
                    "map": game["map"],
                    "split": game["split"],
                    "prefix": str(folder / f"{replay}."),
                }
            )
    random.Random(args.seed).shuffle(rows)
    games = (
        pl.DataFrame(rows[: args.games])
        .with_row_index("game")
        .with_columns(pl.col("game").cast(pl.Int64))
    )
    teams = []
    with duckdb.connect() as connection:
        for game in games.iter_rows(named=True):
            for team in game_teams(connection, game["prefix"]):
                teams.append({**team, "game": game["game"], "role": None})
    return games, pl.DataFrame(teams)


def bot_games(args) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = []
    teams = []
    with duckdb.connect() as connection:
        for folder in sorted(Path(name) for name in glob.glob(args.results)):
            roles = pl.read_parquet(folder / "games" / "teams.parquet")
            # games/<map>/<seed>-<side>, or games/<seed>-<side> when one map was played
            found = (folder / "games").glob("*/state.positions.parquet")
            for game_folder in sorted(
                path.parent
                for path in [*found, *(folder / "games").glob("*/*/state.positions.parquet")]
            ):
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
                ais = dict(zip(game_roles["team"], game_roles["ai"], strict=True))
                for team in game_teams(connection, rows[-1]["prefix"]):
                    teams.append({**team, "game": index, "role": ais.get(team["team"])})
    games = pl.DataFrame(rows).with_row_index("game")
    return games.with_columns(pl.col("game").cast(pl.Int64)), pl.DataFrame(teams)


def game_teams(connection, prefix: str) -> list[dict]:
    (teams,) = connection.sql(f"select teams from '{prefix}game.parquet'").fetchall()[0]
    return [
        {"team": team["team"], "ally_team": team["ally_team"]} for team in teams if not team["gaia"]
    ]


def kinds_table() -> pl.DataFrame:
    return pl.read_parquet(
        paths.data_dir() / "datasets" / "army_v5" / "unit_classes.parquet"
    ).select("unit_def", "class", "metal", "health", "speed", "range")


def run_batch(
    batch: pl.DataFrame, batch_teams: pl.DataFrame, kinds: pl.DataFrame, args
) -> pl.DataFrame:
    with duckdb.connect(
        config={"memory_limit": args.memory, "threads": args.threads}
    ) as connection:
        connection.execute(
            f"set temp_directory = '{paths.data_dir() / 'scratch' / 'learned-retreat' / 'spill'}'"
        )
        batch_games = batch.select("prefix", "game")
        connection.register("batch_games", batch_games.to_arrow())
        connection.register("batch_teams", batch_teams.to_arrow())
        connection.register("kinds", kinds.to_arrow())
        for table in TABLES:
            files = [f"{prefix}{table}.parquet" for prefix in batch["prefix"]]
            connection.execute(f"set variable {table}_files = $files", {"files": files})
        for name, value in SETTINGS.items():
            connection.execute(f"set variable {name} = {value}")
        for file in FILES:
            connection.execute((SQL / file).read_text())
        rows = pl.from_arrow(connection.sql("select * from seconds").arrow())
    return rows.join(batch.select("game", "match_id"), on="game")


if __name__ == "__main__":
    main()
