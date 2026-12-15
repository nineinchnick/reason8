"""Hit seconds of army units, for the study of when players pull a unit out of a fight.

    uv run python -m tools.learned_retreat_data players OUT --games 600 --barb-config CONFIG
    uv run python -m tools.learned_retreat_data bot OUT --barb-config CONFIG \
        --results 'data/jobs/results/*retreat-arm*'

CONFIG is the folder of BARb's profile the bot plays, such as
`data/bar/engine-variants/<variant>/AI/Skirmish/Reason8/0.1/config/hard`.

`players` reads the clean, re-simulated games (`reason8.openings.clean`) straight from
their state exports; `bot` reads the state exports of a diagnostic arm's games and keeps
Reason8's units. Each batch of games becomes one parquet file of `02_seconds.sql`'s rows.
The unit classes are the army table's; the retreat health of each type is BARb's, read
from the profile's `behaviour*.json` by `barb_thresholds`.
"""

import argparse
import glob
import json
import random
import re
import time
from pathlib import Path

import duckdb
import polars as pl

from reason8 import paths

SQL = Path(__file__).parent / "sql" / "learned_retreat"
FILES = ("01_state.sql", "02_seconds.sql")
TABLES = ("units", "positions", "unit_damage", "events", "army_queues", "visibility")
SETTINGS = {
    "radius": 600.0,
    "episode_gap": 20 * 30,
    "order_home": 300.0,
    "order_away": 300.0,
}
#: BARb's retreat health of fighters without their own (hard profile, `behaviour.json`).
DEFAULT_RETREAT_HEALTH = 0.5


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", choices=("players", "bot"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--results", help="glob of a diagnostic arm's job result folders")
    parser.add_argument("--barb-config", type=Path, required=True)
    parser.add_argument("--memory", default="3GB")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    games, teams = player_games(args) if args.source == "players" else bot_games(args)
    games.write_parquet(args.out / "games.parquet")
    teams.write_parquet(args.out / "teams.parquet")
    kinds = kinds_table(barb_thresholds(args.barb_config))
    batches = [games[start : start + args.batch] for start in range(0, len(games), args.batch)]
    for number, batch in enumerate(batches):
        target = args.out / f"seconds-{number:04d}.parquet"
        if target.exists():
            continue
        started = time.time()
        batch_teams = teams.filter(pl.col("game").is_in(batch["game"].implode()))
        rows = run_batch(batch, batch_teams, kinds, args)
        rows.write_parquet(target)
        print(
            f"batch {number + 1}/{len(batches)}: {len(rows):,} rows, {time.time() - started:.0f} s"
        )


def player_games(args) -> pl.DataFrame:
    data = paths.data_dir()
    clean = pl.read_parquet(data / "datasets" / "clean_games" / "games.parquet").filter(
        pl.col("clean") & pl.col("state_checked")
    )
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
    connection = duckdb.connect()
    for game in games.iter_rows(named=True):
        replay_tables = data / "tables" / f"date={game['replay'][:10]}"
        players = connection.sql(
            f"select team_id as team, max(skill) as skill from read_parquet("
            f"'{replay_tables}/*.players.parquet') where replay = $replay group by all",
            params={"replay": game["replay"]},
        ).fetchall()
        skills = {team: parse_skill(skill) for team, skill in players}
        for team in game_teams(connection, game["prefix"]):
            teams.append(
                {**team, "game": game["game"], "skill": skills.get(team["team"]), "role": None}
            )
    return games, pl.DataFrame(teams)


def bot_games(args) -> pl.DataFrame:
    rows = []
    teams = []
    connection = duckdb.connect()
    for folder in sorted(Path(name) for name in glob.glob(args.results)):
        roles = pl.read_parquet(folder / "games" / "teams.parquet")
        # games/<map>/<seed>-<side>, or games/<seed>-<side> when one map was played
        found = (folder / "games").glob("*/state.positions.parquet")
        for game_folder in sorted(
            path.parent
            for path in [*found, *(folder / "games").glob("*/*/state.positions.parquet")]
        ):
            index = len(rows)
            replay = connection.sql(
                f"select replay from '{game_folder}/state.game.parquet'"
            ).fetchall()[0][0]
            map_name, seed_side = replay.split("/")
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
            game_roles = roles.filter((pl.col("seed") == int(seed)) & (pl.col("game") == side))
            ais = dict(zip(game_roles["team"], game_roles["ai"], strict=True))
            for team in game_teams(connection, rows[-1]["prefix"]):
                teams.append({**team, "game": index, "skill": None, "role": ais.get(team["team"])})
    games = pl.DataFrame(rows).with_row_index("game")
    return games.with_columns(pl.col("game").cast(pl.Int64)), pl.DataFrame(teams)


def game_teams(connection, prefix: str) -> list[dict]:
    (teams,) = connection.sql(f"select teams from '{prefix}game.parquet'").fetchall()[0]
    return [
        {"team": team["team"], "ally_team": team["ally_team"]} for team in teams if not team["gaia"]
    ]


def parse_skill(skill: str | None) -> float | None:
    found = re.search(r"-?\d+(\.\d+)?", skill or "")
    return float(found.group()) if found else None


def barb_thresholds(config: Path) -> dict[str, float]:
    """Each unit type's retreat health in a BARb profile: its own `retreat`, the middle
    of a [min, max] pair. The files are JSON with comments and trailing commas; one that
    still does not parse is read by pattern, unit block by unit block."""
    retreat = {}
    for file in sorted(config.glob("behaviour*.json")):
        text = re.sub(r"//[^\n]*", "", file.read_text())
        text = re.sub(r",(\s*[}\]])", r"\1", text)
        try:
            units = json.loads(text)["behaviour"].items()
        except json.JSONDecodeError, KeyError:
            units = (
                (block.group(1), {"retreat": float(found.group(1))})
                for block in re.finditer(r'"(\w+)"\s*:\s*\{([^{}]*)\}', text)
                for found in [re.search(r'"retreat"\s*:\s*([\d.]+)', block.group(2))]
                if found
            )
        for unit_def, behaviour in units:
            value = behaviour.get("retreat") if isinstance(behaviour, dict) else None
            if value is None:
                continue
            retreat.setdefault(
                unit_def, sum(value) / len(value) if isinstance(value, list) else value
            )
    return retreat


def kinds_table(retreat: dict[str, float]) -> pl.DataFrame:
    kinds = pl.read_parquet(
        paths.data_dir() / "datasets" / "army_v5" / "unit_classes.parquet"
    ).select("unit_def", "class", "metal", "health", "speed", "range")
    return kinds.with_columns(
        pl.col("unit_def")
        .replace_strict(retreat, default=DEFAULT_RETREAT_HEALTH, return_dtype=pl.Float64)
        .alias("retreat_health")
    )


def run_batch(
    batch: pl.DataFrame, batch_teams: pl.DataFrame, kinds: pl.DataFrame, args
) -> pl.DataFrame:
    connection = duckdb.connect(config={"memory_limit": args.memory, "threads": args.threads})
    connection.execute(
        f"set temp_directory = '{paths.data_dir() / 'scratch' / 'learned-retreat' / 'spill'}'"
    )
    batch_games = batch.select("replay", "game")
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
