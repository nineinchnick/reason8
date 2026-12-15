"""Tell the clean games of the opening dataset from those that are poor examples of play.

Usage::

    uv run reason8 clean-games                      # -> <data dir>/datasets/clean_games/
    uv run reason8 clean-games --state data/state-v8 --state data/state
    uv run reason8 clean-games --state-only         # after a re-simulation batch: state only

A game is clean when nothing in it makes it a poor example of how BAR is played. The
rules are ADR 0009's; builders keep the other players when one fails a player rule:

- what the replay header says (`reason8.openings.dataset.game_exclusion`): bots, a mode
  that changes play, custom unit tweaks, a changed water level, not two teams of 8, a
  game over before 10:00;
- what a player did before 20:00 of game time, from the parsed-replay tables
  (``sql/clean_games/player_signals.sql``): resigned or left while the game went on for
  more than 2 minutes, sat 3 or more minutes in a row without a command, used a widget that
  decides what to build, was more than 20 skill points below the lobby average, or sent
  widget orders at a fixed rhythm;
- what the re-simulation shows (``sql/clean_games/takeovers.sql``): a player took over
  1,000 metal or more of army from a teammate who had stopped.

The first two need only the replay, so they are checked for every game of the dataset
before it is re-simulated; the last is checked for the games with state tables in one of
the ``--state`` folders. The output, in ``<data dir>/datasets/clean_games/``:

``games.parquet``
    One row per game of the opening dataset: ``match_id``, ``replay_file_name``, ``map``,
    ``split``, ``clean``, ``reasons`` (why it is not clean, empty when it is),
    ``state_checked`` (whether the re-simulated state was looked at) and ``end_frame``.
``players.parquet``
    One row per player of the games that pass the header: the signals, ``clean`` and ``reasons``, by
    ``match_id`` and ``team_id``.
``manifest.json``
    The thresholds, the sources and the counts.

Builders read `clean_player_keys`. Whole-game consumers read `clean_games`,
`clean_match_ids` or the DuckDB view from
`register_clean_games`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from reason8.analysis import unit_classes as classes
from reason8.headless import tables as state_tables
from reason8.openings import dataset as openings
from reason8.paths import data_dir, partition
from reason8.replays import tables, widgets
from reason8.replays.replay import GAME_SPEED

NAME = "clean_games"
FORMAT = "reason8.clean-games/2"
GAMES_FILE = "games.parquet"
PLAYERS_FILE = "players.parquet"
SQL_DIRECTORY = Path(__file__).parent / "sql" / NAME

# Why a game is not clean, besides the header's `game_exclusion` (column `reasons`).
STOPPED = "a player resigned or left before 20:00"
IDLE = "a player was idle 3 minutes in a row"
BUILD_WIDGET = "a player used a widget that decides builds"
FAR_BELOW_LOBBY = "a player was 20 skill points below the lobby"
PERIODIC_ORDERS = "a player sent periodic widget orders"
TOOK_OVER = "a player took over a stopped teammate's army"
PLAYER_REASONS = {
    "stopped_early": STOPPED,
    "idle_long": IDLE,
    "build_deciding_widget": BUILD_WIDGET,
    "far_below_lobby": FAR_BELOW_LOBBY,
    "periodic_widget_orders": PERIODIC_ORDERS,
    "took_over_army": TOOK_OVER,
}

# The thresholds, from the scan of the 4,498 re-simulated games of state format 8
# (docs/research/clean-games.md).
FRAMES_PER_MINUTE = 60 * GAME_SPEED
# The models read the first 20 minutes of a game; what a player does later does not count.
WINDOW_MINUTES = 20
# A stop counts when the game went on for this long after it: a resign in the last
# minutes of a lost game is how games end.
STOP_GAME_GOES_ON_SECONDS = 120
# An active player gives a command every minute (the 1st percentile still sends 27 command
# rows a minute); 1-2 empty minutes can be a slow moment, 3 in a row are a player away or a
# frozen client.
IDLE_MINUTES = 3
# Widget orders: those after the orders queued before the game (its first second), with
# gaps of at least 3 frames (shorter ones are the client sending one order in parts). A
# player whose most common gap of 10 or more frames is 30% or more of 200 or more gaps
# has a widget sending orders on a timer (targeting and repair helpers, in the scan).
FIRST_WIDGET_FRAME = GAME_SPEED
SHORTEST_WIDGET_GAP = 3
PERIODIC_GAPS = 200
PERIODIC_SHARE = 0.3
PERIODIC_GAP = 10
# OpenSkill points under the lobby's average: such a player is real play, but not the
# play to imitate (the lowest in the scan had 3.5 in a 33.4 lobby).
BELOW_LOBBY_POINTS = 20
# Widgets of `widgets.AUTOMATION_WIDGETS` that only spread the player's own build orders
# over more constructors and so do not decide what is built.
WIDGETS_NOT_DECIDING_BUILDS = ("Constructors copy queue of Constructors",)
# Army a player was given by a teammate who had stopped, or stopped within 10 seconds
# after: from 1,000 metal on (about ten tanks), the player plays someone else's army.
TAKEOVER_METAL = 1000
DONOR_STOP_LEAD_SECONDS = 10
ARMY_CLASSES = (*classes.ARMY, classes.OTHER)

SQL_THREADS = 4
SQL_MEMORY = "6GB"

GAME_SCHEMA = {
    "match_id": pl.Int64,
    "replay_file_name": pl.String,
    "map": pl.String,
    "split": pl.String,
    "clean": pl.Boolean,
    "reasons": pl.List(pl.String),
    "state_checked": pl.Boolean,
    "end_frame": pl.Int32,
}
PLAYER_SCHEMA = {
    "match_id": pl.Int64,
    "team_id": pl.Int16,
    "player_id": pl.Int16,
    "ally_team_id": pl.Int16,
    "stop_frame": pl.Int32,
    "stopped_early": pl.Boolean,
    "longest_idle_minutes": pl.Int64,
    "idle_start_minute": pl.Int64,
    "idle_long": pl.Boolean,
    "build_deciding_widget": pl.Boolean,
    "far_below_lobby": pl.Boolean,
    "periodic_widget_orders": pl.Boolean,
    "army_metal_from_stopped": pl.Float64,
    "took_over_army": pl.Boolean,
    "clean": pl.Boolean,
    "reasons": pl.List(pl.String),
}


def dataset_dir(name: str = NAME) -> Path:
    return data_dir() / "datasets" / name


def clean_games(directory: Path | None = None) -> pl.DataFrame:
    """The verdict of every game: `GAME_SCHEMA`, from ``games.parquet`` of `directory`."""
    path = (directory or dataset_dir()) / GAMES_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path}: build it with `reason8 clean-games`")
    return pl.read_parquet(path)


def clean_match_ids(
    match_ids: Iterable[int] | None = None,
    *,
    resimulated: bool = False,
    directory: Path | None = None,
) -> set[int]:
    """The clean games among `match_ids` (all games when None).

    With `resimulated` the games are taken from the re-simulated state: each of them must
    have been checked there too, or the table is out of date and this raises.
    """
    verdicts = clean_games(directory)
    if match_ids is not None:
        verdicts = verdicts.filter(pl.col("match_id").is_in(list(match_ids)))
    kept = verdicts.filter("clean")
    if resimulated:
        _require_state(kept)
    return set(kept["match_id"].to_list())


def clean_players(directory: Path | None = None) -> pl.DataFrame:
    return pl.read_parquet(_players_path(directory))


def clean_player_keys(
    match_ids: Iterable[int] | None = None,
    *,
    resimulated: bool = False,
    directory: Path | None = None,
) -> set[tuple[int, int]]:
    players = clean_players(directory)
    if match_ids is not None:
        players = players.filter(pl.col("match_id").is_in(list(match_ids)))
    if resimulated:
        # Only header-valid games have player rows. Even a flagged game can supply builders.
        matches = players.select("match_id").unique()
        verdicts = clean_games(directory).select("match_id", "state_checked")
        _require_state(matches.join(verdicts, on="match_id", how="left"))
    return set(players.filter("clean").select("match_id", "team_id").iter_rows())


def register_clean_players(
    connection: duckdb.DuckDBPyConnection, directory: Path | None = None
) -> None:
    path = _players_path(directory)
    connection.execute(
        f"create or replace view clean_players as select * from read_parquet({_sql_paths([path])})"
    )


def _players_path(directory: Path | None) -> Path:
    path = (directory or dataset_dir()) / PLAYERS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path}: build it with `reason8 clean-games`")
    if "clean" not in pl.read_parquet_schema(path):
        raise ValueError(f"{path}: update player verdicts with `reason8 clean-games --state-only`")
    return path


def _require_state(games: pl.DataFrame) -> None:
    unchecked = games.filter(~pl.col("state_checked").fill_null(False))
    if unchecked.is_empty():
        return
    if unchecked["state_checked"].null_count():
        missing = unchecked.filter(pl.col("state_checked").is_null())
        raise ValueError(
            f"Missing game verdict, no state check for match {missing['match_id'][0]}: "
            "rebuild the table with `reason8 clean-games`"
        )
    raise ValueError(
        f"{unchecked.height} games have no state check, e.g. match "
        f"{unchecked['match_id'][0]}: run `reason8 clean-games --state-only` with "
        "the state folders they were re-simulated into"
    )


def register_clean_games(
    connection: duckdb.DuckDBPyConnection, directory: Path | None = None
) -> None:
    """A view ``clean_games`` (`GAME_SCHEMA`) in `connection`, for SQL that keeps clean games
    only, e.g. ``semi join clean_games using (match_id)`` after ``where clean``."""
    path = (directory or dataset_dir()) / GAMES_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path}: build it with `reason8 clean-games`")
    connection.execute(
        f"create or replace view clean_games as select * from read_parquet({_sql_paths([path])})"
    )


def build(
    out_dir: Path,
    games: pl.DataFrame,
    *,
    tables_dir: Path | None = None,
    widgets_dir: Path | None = None,
    states: Sequence[Path] = (),
    unit_classes: Path | None = None,
    log: Callable[[str], None] = lambda message: print(message, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Check every game of `games` (``match_id``, ``replay_file_name``, ``map``, ``split``,
    as the opening dataset's ``games.parquet``) and write the table to `out_dir`.

    The players' signals come from the parsed-replay tables in `tables_dir` and the widget
    reports in `widgets_dir`; the takeovers from the state tables of the games in `states`,
    with the unit classes in `unit_classes`."""
    started = time.monotonic()
    names = dict(games.select(replay_stem(), pl.col("match_id")).iter_rows())
    source = tables.open_source(
        tables_dir,
        replays=names,
        tables=(tables.GAMES, tables.PLAYERS, tables.EVENTS, tables.COMMANDS),
        log=log,
    )
    automation = player_automation(widgets_dir)
    headers: list[dict[str, Any]] = []
    signals: list[pl.DataFrame] = []
    days = source.by_day()
    with _connection() as connection:
        for index, day in enumerate(days, 1):
            day_headers = header_verdicts(day)
            headers += day_headers
            checked = [row["replay"] for row in day_headers if row["reason"] is None]
            if checked:
                signals.append(player_signals(connection, day, checked, automation))
            if index % 10 == 0 or index == len(days):
                log(f"{index} of {len(days)} days read, {time.monotonic() - started:.0f} s")
    players = pl.concat(signals) if signals else pl.DataFrame(schema=_signal_schema())
    return write(
        out_dir,
        games,
        pl.DataFrame(headers, schema=_HEADER_SCHEMA, orient="row"),
        players,
        states=states,
        unit_classes=unit_classes,
        log=log,
    )


def recheck_state(
    out_dir: Path,
    *,
    states: Sequence[Path],
    unit_classes: Path | None = None,
    log: Callable[[str], None] = lambda message: print(message, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Check the games of the table in `out_dir` against the state in `states` again,
    keeping the signals of the replays it holds: what a new re-simulation batch needs."""
    verdicts = clean_games(out_dir)
    players = pl.read_parquet(out_dir / PLAYERS_FILE)
    headers = verdicts.select(
        replay_stem().alias("replay"),
        pl.col("end_frame"),
        pl.col("reasons")
        .list.filter(pl.element().is_in(list(_HEADER_REASONS)))
        .list.first()
        .alias("reason"),
    )
    replays = dict(verdicts.select("match_id", replay_stem()).iter_rows())
    signals = players.with_columns(
        pl.col("match_id").replace_strict(replays, return_dtype=pl.String).alias("replay")
    ).select(list(_signal_schema()))
    return write(
        out_dir,
        verdicts.select("match_id", "replay_file_name", "map", "split"),
        headers,
        signals,
        states=states,
        unit_classes=unit_classes,
        log=log,
    )


def write(
    out_dir: Path,
    games: pl.DataFrame,
    headers: pl.DataFrame,
    signals: pl.DataFrame,
    *,
    states: Sequence[Path],
    unit_classes: Path | None,
    log: Callable[[str], None],
) -> dict[str, Any]:
    """The verdicts from the header reasons, the players' signals and the takeovers in the
    state, written to `out_dir` with the manifest, which is returned."""
    resimulated = state_replays(signals["replay"].unique().to_list(), states)
    takeovers = pl.DataFrame(
        schema={"replay": pl.String, "team_id": pl.Int16, "army_metal_from_stopped": pl.Float64}
    )
    if resimulated:
        classes_path = unit_classes or default_unit_classes()
        with _connection() as connection:
            takeovers = takeover_signals(connection, signals, resimulated, classes_path)
        log(f"{len(resimulated)} games checked in their state")
    players = signals.join(takeovers, on=["replay", "team_id"], how="left").with_columns(
        pl.when(pl.col("replay").is_in(list(resimulated)))
        .then(pl.col("army_metal_from_stopped").is_not_null())
        .alias("took_over_army")
    )
    verdicts = game_verdicts(games, headers, players, resimulated)
    work_dir = out_dir.with_name(out_dir.name + ".building")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True)
    verdicts.write_parquet(work_dir / GAMES_FILE)
    replays = dict(verdicts.select(replay_stem(), "match_id").iter_rows())
    players = (
        players.with_columns(
            pl.col("replay").replace_strict(replays, return_dtype=pl.Int64).alias("match_id"),
            pl.concat_list(
                [
                    pl.when(pl.col(column)).then(pl.lit(reason))
                    for column, reason in PLAYER_REASONS.items()
                ]
            )
            .list.drop_nulls()
            .alias("reasons"),
        )
        .with_columns(pl.col("reasons").list.len().eq(0).alias("clean"))
        .select(list(PLAYER_SCHEMA))
        .cast(PLAYER_SCHEMA)
        .sort("match_id", "team_id")
    )
    players.write_parquet(work_dir / PLAYERS_FILE)
    manifest = describe(verdicts, players, states)
    (work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.rmtree(out_dir, ignore_errors=True)
    work_dir.rename(out_dir)
    return manifest


def game_verdicts(
    games: pl.DataFrame,
    headers: pl.DataFrame,
    players: pl.DataFrame,
    resimulated: Iterable[str],
) -> pl.DataFrame:
    """One row per game of `games` (`GAME_SCHEMA`): the header's reason, then those of its
    players, in the order of `PLAYER_REASONS` and `TOOK_OVER` last. A game whose replay is
    not in the tables gets the reason `NOT_PARSED`."""
    player_reasons = players.group_by("replay").agg(
        *[
            pl.when(pl.col(column).any()).then(pl.lit(reason)).alias(column)
            for column, reason in PLAYER_REASONS.items()
        ],
    )
    return (
        games.select("match_id", "replay_file_name", "map", "split")
        .with_columns(replay_stem().alias("replay"))
        .join(headers, on="replay", how="left")
        .join(player_reasons, on="replay", how="left")
        .with_columns(
            pl.when(pl.col("end_frame").is_null())
            .then(pl.lit(NOT_PARSED))
            .otherwise(pl.col("reason"))
            .alias("reason")
        )
        .with_columns(
            pl.concat_list("reason", *PLAYER_REASONS).list.drop_nulls().alias("reasons"),
            pl.col("replay").is_in(list(resimulated)).alias("state_checked"),
        )
        .with_columns(pl.col("reasons").list.len().eq(0).alias("clean"))
        .select(list(GAME_SCHEMA))
        .cast(GAME_SCHEMA)
        .sort("match_id")
    )


def describe(
    verdicts: pl.DataFrame, players: pl.DataFrame, states: Sequence[Path]
) -> dict[str, Any]:
    reasons = (
        verdicts.select(pl.col("reasons").explode())
        .drop_nulls()
        .group_by("reasons")
        .len()
        .sort("len", descending=True)
    )
    by_map_and_split = (
        verdicts.group_by("map", "split")
        .agg(pl.len().alias("games"), pl.col("clean").sum().alias("clean"))
        .sort("map", "split")
    )
    return {
        "format": FORMAT,
        "name": NAME,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": openings._code_version(),
        "thresholds": {
            "window_minutes": WINDOW_MINUTES,
            "stop_game_goes_on_seconds": STOP_GAME_GOES_ON_SECONDS,
            "idle_minutes": IDLE_MINUTES,
            "periodic_gaps": PERIODIC_GAPS,
            "periodic_share": PERIODIC_SHARE,
            "periodic_gap_frames": PERIODIC_GAP,
            "below_lobby_points": BELOW_LOBBY_POINTS,
            "takeover_metal": TAKEOVER_METAL,
            "donor_stop_lead_seconds": DONOR_STOP_LEAD_SECONDS,
            "widgets_not_deciding_builds": list(WIDGETS_NOT_DECIDING_BUILDS),
        },
        "states": [str(directory) for directory in states],
        "games": verdicts.height,
        "players": players.height,
        "clean_players": int(players["clean"].sum()),
        "clean": int(verdicts["clean"].sum()),
        "state_checked": int(verdicts["state_checked"].sum()),
        "reasons": {row["reasons"]: row["len"] for row in reasons.iter_rows(named=True)},
        "games_by_map_and_split": by_map_and_split.to_dicts(),
    }


def replay_stem(column: str = "replay_file_name") -> pl.Expr:
    return pl.col(column).str.replace(r"\.sdfz$", "")


# A game of the opening dataset whose replay is not in the parsed-replay tables.
NOT_PARSED = "replay not in the tables"
_HEADER_REASONS = (
    openings.WITH_BOTS,
    openings.NOT_A_RELEASE,
    openings.UNIT_TWEAKS,
    openings.WATER_LEVEL,
    openings.PLAY_CHANGING_MODE,
    openings.WRONG_SHAPE,
    openings.SHORT_GAME,
    NOT_PARSED,
)
_HEADER_SCHEMA = {"replay": pl.String, "end_frame": pl.Int32, "reason": pl.String}


def header_verdicts(source: tables.Source) -> list[dict[str, Any]]:
    """Per replay of `source`: its end frame and `game_exclusion`'s reason (None: used)."""
    headers = tables.replay_headers(
        source.scan(tables.GAMES).collect(), source.scan(tables.PLAYERS).collect()
    )
    return [
        {"replay": name, "end_frame": header.end_frame, "reason": openings.game_exclusion(header)}
        for name, header in sorted(headers.items())
    ]


def player_automation(widgets_dir: Path | None) -> pl.DataFrame:
    """Per replay and team, the automation widgets the player had enabled."""
    directory = widgets_dir or data_dir() / "widgets"
    reports = pl.DataFrame(schema=widgets.REPORT_SCHEMA)
    if (directory / widgets.REPORTS_FILE).is_file():
        reports = pl.read_parquet(directory / widgets.REPORTS_FILE)
    return widgets.player_widgets(reports).select(
        replay_stem().alias("replay"),
        pl.col("team_id").cast(pl.Int16),
        "automation_widgets",
    )


def player_signals(
    connection: duckdb.DuckDBPyConnection,
    source: tables.Source,
    replays: Sequence[str],
    automation: pl.DataFrame,
) -> pl.DataFrame:
    """The rows of ``player_signals.sql`` for `replays`, read from the files of `source`."""
    _set_variables(connection)
    connection.register("checked_replays", pl.DataFrame({"replay": replays}).to_arrow())
    for table in (tables.GAMES, tables.PLAYERS, tables.EVENTS, tables.COMMANDS):
        connection.execute(
            f"create or replace temp view {table} as "
            f"select * from read_parquet({_sql_paths(source.files[table])}) "
            "semi join checked_replays using (replay)"
        )
    connection.register(
        "player_widgets", automation.filter(pl.col("replay").is_in(replays)).to_arrow()
    )
    connection.execute((SQL_DIRECTORY / "player_signals.sql").read_text())
    found = connection.sql("select * exclude (skill) from player_signals").pl()
    connection.unregister("player_widgets")
    connection.unregister("checked_replays")
    return found.select(list(_signal_schema())).cast(_signal_schema())


def state_replays(replays: Iterable[str], states: Sequence[Path]) -> dict[str, Path]:
    """Replay -> its events table, for the replays with state tables in one of `states`
    (the first folder that has them)."""
    found = {}
    for replay in replays:
        for directory in states:
            path = state_tables.table_path(directory / partition(replay) / replay, "events")
            if path.is_file():
                found[replay] = path
                break
    return found


def takeover_signals(
    connection: duckdb.DuckDBPyConnection,
    signals: pl.DataFrame,
    resimulated: dict[str, Path],
    unit_classes: Path,
) -> pl.DataFrame:
    """The rows of ``takeovers.sql`` for the `resimulated` games."""
    _set_variables(connection)
    connection.register("player_signals", signals.to_arrow())
    connection.execute(
        "create or replace temp table given as "
        "select replay, frame, unit_id, unit_def, team, from_team "
        f"from read_parquet({_sql_paths(resimulated.values())}) where kind = 'given'"
    )
    connection.execute(
        "create or replace temp view unit_classes as "
        f"select unit_def, class, metal from read_parquet({_sql_paths([unit_classes])})"
    )
    connection.execute((SQL_DIRECTORY / "takeovers.sql").read_text())
    found = connection.sql("select * from takeovers").pl()
    connection.unregister("player_signals")
    return found.cast({"team_id": pl.Int16, "army_metal_from_stopped": pl.Float64})


def default_unit_classes() -> Path:
    from reason8.analysis.army import OUT

    return data_dir() / OUT / "unit_classes.parquet"


def _signal_schema() -> dict[str, Any]:
    return {
        "replay": pl.String,
        **{
            name: dtype
            for name, dtype in PLAYER_SCHEMA.items()
            if name
            not in ("match_id", "army_metal_from_stopped", "took_over_army", "clean", "reasons")
        },
    }


def _sql_paths(paths: Iterable[Path]) -> str:
    quoted = ", ".join("'" + str(path).replace("'", "''") + "'" for path in paths)
    return f"[{quoted}]"


def _connection() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.execute(f"set threads = {SQL_THREADS}")
    connection.execute(f"set memory_limit = '{SQL_MEMORY}'")
    connection.execute("set preserve_insertion_order = false")
    return connection


def _set_variables(connection: duckdb.DuckDBPyConnection) -> None:
    for name, value in {
        "frames_per_minute": FRAMES_PER_MINUTE,
        "window_minutes": WINDOW_MINUTES,
        "window_frames": WINDOW_MINUTES * FRAMES_PER_MINUTE,
        "stop_game_goes_on_frames": STOP_GAME_GOES_ON_SECONDS * GAME_SPEED,
        "idle_minutes": IDLE_MINUTES,
        "first_widget_frame": FIRST_WIDGET_FRAME,
        "shortest_widget_gap": SHORTEST_WIDGET_GAP,
        "periodic_gaps": PERIODIC_GAPS,
        "periodic_share": PERIODIC_SHARE,
        "periodic_gap": PERIODIC_GAP,
        "below_lobby_points": BELOW_LOBBY_POINTS,
        "widgets_not_deciding_builds": list(WIDGETS_NOT_DECIDING_BUILDS),
        "takeover_metal": TAKEOVER_METAL,
        "donor_stop_lead_frames": DONOR_STOP_LEAD_SECONDS * GAME_SPEED,
        "army_classes": list(ARMY_CLASSES),
    }.items():
        connection.execute(f"set variable {name} = ?", [value])


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source", type=Path, default=openings.dataset_dir(), help="the opening dataset"
    )
    parser.add_argument("--tables", type=Path, default=None, help="the parsed-replay tables")
    parser.add_argument("--widgets", type=Path, default=None, help="the widget reports")
    parser.add_argument(
        "--state",
        type=Path,
        action="append",
        default=None,
        metavar="DIR",
        help="state tables of re-simulated games, checked for takeovers (repeatable; "
        "default: <data dir>/state-v8)",
    )
    parser.add_argument("--unit-classes", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=dataset_dir())
    parser.add_argument(
        "--state-only",
        action="store_true",
        help="keep the replays' signals of the table in --out and check the state again",
    )


def run(args: argparse.Namespace) -> int:
    from reason8.context.table import state_dir

    states = args.state if args.state is not None else [state_dir()]
    if args.state_only:
        manifest = recheck_state(args.out, states=states, unit_classes=args.unit_classes)
    else:
        games = pl.read_parquet(
            args.source / GAMES_FILE, columns=["match_id", "replay_file_name", "map", "split"]
        )
        manifest = build(
            args.out,
            games,
            tables_dir=args.tables,
            widgets_dir=args.widgets,
            states=states,
            unit_classes=args.unit_classes,
        )
    print(
        json.dumps(
            {
                key: manifest[key]
                for key in (
                    "games",
                    "clean",
                    "players",
                    "clean_players",
                    "state_checked",
                    "reasons",
                )
            },
            indent=2,
        )
    )
    return 0
