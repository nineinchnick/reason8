"""Player army commands for offline learning, independently of threat detection.

Keep one row per replay command, even when a single drag gives different units
different destinations. A step is one decision. Packets and gestures within it
are ordered targets, never observations for predicting that same step.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from reason8 import paths
from reason8.analysis import unit_classes
from reason8.context import army, builders, views_sql
from reason8.openings.dataset import split_of
from reason8.replays import tables

FORMAT = "reason8.army-orders/1"
SQL = Path(__file__).parent / "sql"
PACKET = (
    "seq",
    "frame",
    "player",
    "team",
    "via",
    "ai",
    "command",
    "command_id",
    "options",
    "params",
    "inserted",
    "insert_options",
    "insert_position",
)


def read_manifest(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError(f"Expected player army orders in {directory}")
    return manifest


def policy_table(manifest: dict) -> Path:
    reference = manifest["policy_table"]
    policy = paths.data_dir() / "datasets" / reference["name"]
    if json.loads((policy / "manifest.json").read_text())["built_at"] != reference["built_at"]:
        raise ValueError(f"The order table and unit timelines use different builds of {policy}")
    return policy


def read_unit_classes(manifest: dict) -> pl.DataFrame:
    table = paths.data_dir() / "datasets" / manifest["army_table"]
    return pl.read_parquet(table / "unit_classes.parquet")


def read_development_games(directory: Path) -> pl.DataFrame:
    games = read_games(directory)
    if games["match_id"].n_unique() != len(games) or set(games["split"]) != {"train", "validation"}:
        raise ValueError(f"Expected unique training and validation matches in {directory}")
    return games.sort("match_id")


def read_games(directory: Path) -> pl.DataFrame:
    return pl.read_parquet(directory / "games.parquet")


def read_packets(directory: Path, split: str, match: int) -> pl.DataFrame:
    if split_of(match) != split:
        raise ValueError(f"Incorrect split for {match}")
    path = directory / split / f"{match}.parquet"
    packets = pl.read_parquet(path)
    if (
        packets.is_empty()
        or not (packets["match_id"] == match).all()
        or not (packets["split"] == split).all()
    ):
        raise ValueError(f"Incorrect army orders in {path}")
    return packets


def resolve_recipients(connection, requests: pl.DataFrame) -> None:
    """Match one game's requests to its units and eligible types before each order."""
    views_sql.table_of(connection, "requests", requests)
    connection.execute((SQL / "recipients.sql").read_text())


def player_orders(
    commands: pl.DataFrame, lives: pl.DataFrame, army_types: list[str]
) -> pl.DataFrame:
    """Resolve recipients at the frame before the order, including transfers and reused IDs."""
    options = pl.col("options").fill_null(0)
    manual = commands.filter(
        (pl.col("via") == "COMMAND")
        | ((pl.col("ai") == 255) & ((options & tables.OPTION["right"]) != 0))
    ).with_columns(
        pl.when(pl.col("via") == "COMMAND")
        .then(pl.lit(army.CLICKED))
        .otherwise(pl.lit(army.FORMATION))
        .alias("origin"),
        ((options & tables.OPTION["shift"]) != 0).alias("shift"),
    )
    with views_sql.temporary_database(threads=4) as connection:
        views_sql.table_of(connection, "units", lives)
        views_sql.table_of(
            connection,
            "types",
            pl.DataFrame({"unit_def": army_types}, schema={"unit_def": pl.String}),
        )
        resolve_recipients(connection, manual.select("seq", "team", "frame", "targets"))
        recipients = pl.from_arrow(
            connection.sql((SQL / "packet_units.sql").read_text()).to_arrow_table()
        )
    packets = manual.join(recipients, on="seq").sort("seq")
    # Keep separate clicks. A formation widget sends a packet per unit.
    gesture = ["team", "player", "frame", "command_id", "options", "origin", "inserted", "shift"]
    packets = packets.with_columns(
        pl.when(pl.col("origin") == army.FORMATION)
        .then(pl.col("seq").min().over(gesture))
        .otherwise(pl.col("seq"))
        .alias("gesture_seq")
    )
    gestures = packets.group_by("gesture_seq", maintain_order=True).agg(
        *[pl.col(name).first() for name in gesture],
        pl.col("unit_ids")
        .list.explode(keep_nulls=False, empty_as_null=False)
        .unique()
        .sort()
        .alias("selection"),
    )
    # A held button can emit a chain of quick updates. Preserve every update
    # and keep changes of selection and queue mode distinct.
    repeat = (
        (
            pl.all_horizontal(
                pl.col(name) == pl.col(name).shift()
                for name in ["player", "command_id", "options", "origin", "selection"]
            )
            & (pl.col("frame").diff() <= army.REPEAT_FRAMES)
            & ~pl.col("shift")
            & ~pl.col("inserted").fill_null(False)
            & ~pl.col("inserted").shift().fill_null(False)
        )
        .over("team")
        .fill_null(False)
    )
    steps = gestures.with_columns((~repeat).cast(pl.Int32).alias("new_step")).with_columns(
        (pl.col("new_step").cum_sum().over("team") - 1).alias("step_index")
    )
    # All updates of a held order use the state before its first packet.
    # A model predicting timing must use the previous decision as its clock.
    steps = (
        steps.with_columns(pl.col("frame").first().over("team", "step_index").alias("step_frame"))
        .with_columns(
            (pl.col("step_frame") - 1).clip(lower_bound=0).alias("state_frame"),
            pl.col("frame").diff().over("team").fill_null(pl.col("frame")).alias("_gap"),
        )
        .with_columns(pl.col("_gap").first().over("team", "step_index").alias("delay_frames"))
    )
    return (
        packets.join(
            steps.select("gesture_seq", "step_index", "step_frame", "state_frame", "delay_frames"),
            on="gesture_seq",
        )
        .sort("seq")
        .select(
            *PACKET,
            "origin",
            "shift",
            "step_index",
            "step_frame",
            "state_frame",
            "delay_frames",
            "gesture_seq",
            "unit_ids",
            pl.when(pl.col("via") == "COMMAND")
            .then(pl.col("targets").list.len())
            .alias("selection_size"),
        )
        .rename({"team": "player_slot"})
    )


def move_targets(packets: pl.DataFrame) -> pl.DataFrame:
    """Return one issued point per recipient for unambiguous MOVE gestures.

    Pass complete player-order packets, including held updates. Only direct
    single-unit clicks have a known destination for a six-parameter MOVE.
    Older tables have no selection size, so keep their three-coordinate
    points without guessing from the filtered list of army units.
    """
    if "selection_size" not in packets.columns:
        packets = packets.with_columns(pl.lit(None, dtype=pl.UInt32).alias("selection_size"))
    with views_sql.temporary_database(threads=4) as connection:
        connection.register("packets", packets.to_arrow())
        return connection.sql((SQL / "move_targets.sql").read_text()).pl()


def replay_commands(directory: Path, replay: str, until: int) -> pl.DataFrame:
    day = paths.file_date(replay)
    if day is None:
        raise ValueError(f"Undated replay: {replay}")
    source = tables.open_source(
        directory,
        since=day,
        until=day + timedelta(days=1),
        replays=[replay],
        tables=(tables.COMMANDS, tables.SELECTIONS),
        log=lambda _: None,
    )
    commands = source.scan(tables.COMMANDS, [replay]).filter(pl.col("frame").is_between(0, until))
    selections = source.scan(tables.SELECTIONS, [replay])
    found = builders.command_units(
        commands.select("replay", *PACKET, "units"), selections
    ).collect()
    if found.is_empty() or found.select(pl.col("seq").is_duplicated().any()).item():
        raise ValueError(f"Missing or duplicate commands for {replay}")
    clicks = found.filter(pl.col("via") == "COMMAND")
    if len(clicks) and clicks["selection"].null_count() == len(clicks):
        raise ValueError(f"Missing selections for {replay}")
    return found


def prepare(table: Path, matches: list[int], out: Path) -> dict:
    """Build only the requested games, with the original split and observation horizon."""
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    games = pl.read_parquet(table / "games.parquet").filter(pl.col("match_id").is_in(matches))
    if not matches or sorted(games["match_id"]) != sorted(set(matches)):
        raise ValueError("Expected exactly one army game per requested match")
    manifest = json.loads((table / "manifest.json").read_text())
    policy = table.parent / manifest["policy_table"]["name"]
    if (
        json.loads((policy / "manifest.json").read_text())["built_at"]
        != manifest["policy_table"]["built_at"]
    ):
        raise ValueError(f"Army table was built from a different version of {policy}")
    army_types = (
        pl.read_parquet(table / "unit_classes.parquet")
        .filter(pl.col("class").is_in(unit_classes.ARMY))["unit_def"]
        .to_list()
    )
    teams = (
        pl.scan_parquet(policy / "teams.parquet")
        .filter(pl.col("match_id").is_in(matches))
        .collect()
    )
    if (
        set(teams["match_id"]) != set(matches)
        or teams.select(pl.struct("match_id", "team").is_duplicated().any()).item()
    ):
        raise ValueError("Missing or duplicate team records")
    counts = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp) / "orders"
        staging.mkdir()
        for game in games.iter_rows(named=True):
            match = game["match_id"]
            split = game["split"]
            if split != split_of(match):
                raise ValueError(f"Wrong split for {match}: {split}")
            lives = (
                pl.scan_parquet(policy / "timelines" / "units" / f"{split}.parquet")
                .filter(pl.col("match_id") == match)
                .collect()
            )
            commands = replay_commands(
                paths.data_dir() / "tables", game["replay"], game["until_frame"]
            )
            orders = player_orders(commands, lives, army_types).with_columns(
                pl.lit(match, dtype=pl.Int64).alias("match_id"), pl.lit(split).alias("split")
            )
            if orders.is_empty():
                raise ValueError(f"No player army commands for {match}")
            (staging / split).mkdir(exist_ok=True)
            orders.write_parquet(staging / split / f"{match}.parquet")
            counts[split] = counts.get(split, 0) + len(orders)
        games.write_parquet(staging / "games.parquet")
        teams.write_parquet(staging / "teams.parquet")
        result = {
            "format": FORMAT,
            "army_table": manifest["name"],
            "policy_table": manifest["policy_table"],
            "games": len(games),
            "packets": counts,
            "repeat_frames": army.REPEAT_FRAMES,
        }
        (staging / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
        staging.rename(out)
    return result
