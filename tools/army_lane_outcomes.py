"""What each 3-minute block gave each player of the bot's own headless games, in its lane.

    uv run python -m tools.army_lane_outcomes OUT RUN [RUN ...]

Every game under the RUN directories (a ``result.json`` next to the game's state export)
gets one row per player and block (``OUT/player_blocks.parquet``) and one per player
(``OUT/player_games.parquet``), from the SQL of ``tools/sql/army_outcomes``, and the
tilts the library drew (``OUT/tilts.parquet``) when it explored. A block is
3 minutes from 1:30 on, judged until 60 s after its end, the last ending by 19:30 (the
general plays to 18:00). The lane is the player's part of the base and the cells its
army stood in (`reason8.army.tilt_effects` reads the rows).
"""

import argparse
import json
import time
from pathlib import Path

import duckdb
import polars as pl
from polars import col

from reason8 import paths
from reason8.analysis.unit_classes import ARMY, SCOUT
from reason8.army import general, tilt_effects
from reason8.context import views_sql
from reason8.replays.replay import GAME_SPEED

SQL = Path(__file__).parent / "sql" / "army_outcomes"
FILES = ("01_state.sql", "02_lanes.sql", "03_outcomes.sql")
MINUTE = 60 * GAME_SPEED
SETTINGS = {
    "cell": general.CELL,
    "first_block_frame": 90 * GAME_SPEED,
    "block_frames": 3 * MINUTE,
    "after_frames": MINUTE,
    "last_block_end_frame": 19 * MINUTE + 30 * GAME_SPEED,
    # a cell joins the lane when the player's army kept this share of its metal there,
    # the share at which the general counts the army as moved
    "army_cell_share": general.MOVED,
    "enemy_half": general.ENEMY_HALF,
    "economy_frames": [10 * MINUTE, 20 * MINUTE],
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args(argv)
    kinds = unit_kinds()
    blocks, games, tilts = [], [], []
    for run in arguments.runs:
        for result in sorted(run.rglob("result.json")):
            if not (result.parent / "state.units.parquet").exists():
                continue
            started = time.monotonic()
            relative = result.parent.relative_to(run)
            name = run.name if relative == Path() else f"{run.name}/{relative}"
            tables = game_outcomes(result.parent, name, kinds, arguments.threads)
            blocks.append(tables["player_blocks"])
            games.append(tables["player_games"])
            drawn = tilt_effects.drawn_tilts(result.parent / "run")
            tilts.append(drawn.with_columns(game=pl.lit(name)))
            print(name, f"{time.monotonic() - started:.1f} s", flush=True)
    arguments.out.mkdir(parents=True, exist_ok=True)
    pl.concat(blocks).write_parquet(arguments.out / "player_blocks.parquet")
    pl.concat(games).write_parquet(arguments.out / "player_games.parquet")
    tilts = pl.concat(tilts)
    if not tilts.is_empty():
        tilts.write_parquet(arguments.out / "tilts.parquet")


def unit_kinds() -> pl.DataFrame:
    """What the outcomes count each unit as: its class, metal cost, whether it is an
    extractor, part of the army (its classes without scouts) or a structure."""
    army = [name for name in ARMY if name != SCOUT]
    classes = paths.data_dir() / "datasets" / "army_v5" / "unit_classes.parquet"
    return pl.read_parquet(classes).select(
        "unit_def",
        "class",
        col("metal").cast(pl.Float64),
        col("extractor").fill_null(False),
        col("class").is_in(army).alias("is_army"),
        (~col("moves").fill_null(False)).alias("static"),
    )


def game_outcomes(directory: Path, name: str, kinds: pl.DataFrame, threads: int = 4) -> dict:
    """One game's rows (module docs), with its name, map, and each player's AI and
    result: 1 won, -1 lost, 0 neither by the end."""
    result = json.loads((directory / "result.json").read_text())
    state = pl.read_parquet(directory / "state.game.parquet")
    winners = set(state["winners"].to_list()[0] or [])
    players = pl.DataFrame(
        [
            {
                "team": row["team"],
                "ally_team": row["ally_team"],
                "ai": row["ai"],
                "result": 0 if not winners else (1 if row["ally_team"] in winners else -1),
            }
            for row in result["teams"]
        ],
        schema={"team": pl.Int16, "ally_team": pl.Int16, "ai": pl.String, "result": pl.Int8},
    )
    variables = {
        **SETTINGS,
        "units_file": str(directory / "state.units.parquet"),
        "events_file": str(directory / "state.events.parquet"),
        "columns": int(state["map_x"][0]) // general.CELL,
        "rows": int(state["map_z"][0]) // general.CELL,
        "last_frame": int(state["last_frame"][0]),
    }
    with views_sql.temporary_database(threads=threads, memory_limit="4GB") as connection:
        views_sql.table_of(connection, "kinds", kinds)
        views_sql.table_of(connection, "players", players)
        for variable, value in variables.items():
            connection.execute(f"set variable {variable} = ?", [value])
        for file in FILES:
            try:
                connection.execute((SQL / file).read_text())
            except duckdb.Error as error:
                raise RuntimeError(f"{file}: {error}") from error

        def read(query):
            return pl.from_arrow(connection.sql(query).to_arrow_table())

        blocks = read("select * from player_blocks")
        economy = read("select * from player_economy")
        neighbours = read(
            "select team, list(neighbour order by neighbour) as neighbours "
            "from neighbours group by team"
        )
    game_columns = [pl.lit(name).alias("game"), pl.lit(state["map"][0]).alias("map")]
    minutes = economy.with_columns(minute=(col("judged_frame") // MINUTE).cast(pl.Int32)).pivot(
        "minute", index="team", values=["built_metal", "side_metal", "enemy_metal"]
    )
    games = (
        players.join(minutes, on="team", how="left")
        .join(neighbours, on="team", how="left")
        .with_columns(game_columns)
    )
    blocks = blocks.join(players.select("team", "ai"), on="team").with_columns(game_columns)
    return {"player_blocks": blocks, "player_games": games}


if __name__ == "__main__":
    main()
