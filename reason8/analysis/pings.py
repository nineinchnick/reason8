"""How often players ping the map, how long their labels are, and how pings follow threats.

Usage::

    uv run reason8 analysis pings              # the army table's games -> the tables of
                                               # docs/research/team-pings.md
    uv run reason8 analysis pings --splits validation test

A replay keeps every map drawing (`reason8.replays.tables.DRAWINGS`): a point with its label,
a line, an erase, and whether a widget drew it. BAR sends player clicks through Lua too.
A **ping** here is a player point, with the points the same player drew within `JOIN_SECONDS` and
`JOIN_RADIUS` of the one before folded in (a double click, a point and its label). Games are
those of the army table (`reason8.context.army`, its `games.parquet`), their first
`MINUTES` minutes, so that rates are per player and game minute of the same games as the
threats.

What it measures:

- the rate of pings per player and game minute, by minute, per 8-player team and minute;
- the length of the labels in characters and words (never their text), and the share of
  labels with a few words that fights call for (counted, not shown);
- for every threat of the army table (`threats`, the kinds of
  `reason8.analysis.army.threat_events`), whether a player of the threatened player's ally
  team pinged within `NEAR` map units of one of its events, from `BEFORE_SECONDS` before
  its first event to `AFTER_SECONDS` after its last; by the threat's size, against the same
  place `CONTROL_SECONDS` later (chance);
- a player's **fights**: threats joined when one begins within `AFTER_SECONDS` of another's
  last event and within `NEAR_FIGHT` of one of its events, with the value involved (own
  metal lost at its threats' events plus the most enemy army seen at a first event), how
  many a player meets a game above a size, and how early the big ones begin.

Labels are players' words: only their lengths and counts of a few words leave this module.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from reason8.context.army import NAME as ARMY_TABLE
from reason8.markdown import table
from reason8.paths import data_dir
from reason8.replays import tables as replay_tables

GAME_SPEED = 30
MINUTES = 20
JOIN_SECONDS = 3
JOIN_RADIUS = 300.0
NEAR = 1500.0
NEAR_FIGHT = 1000.0
BEFORE_SECONDS = 10
AFTER_SECONDS = 30
CONTROL_SECONDS = 300
SIZE_EDGES = (1, 200, 500, 1000, 2000, 4000, 8000)
FIGHT_SIZES = (2000, 3000, 5000, 8000)
#: Words of fights in labels, as regular expressions on the lower-cased label.
WORDS = {
    "need": r"\bneed",
    "help": r"\bhelp",
    "push": r"\bpush",
    "def, defend": r"\bdef",
    "held, hold": r"\bheld\b|\bhold",
    "lost": r"\blost\b",
    "inc, incoming": r"\binc(oming)?\b",
    "air": r"\bair\b",
    "com, commander": r"\bcomm?\b|\bcommander",
}


def _days(replays: Sequence[str]) -> list[str]:
    return sorted({name[:10] for name in replays})


def drawings(source: Path, replays: Sequence[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The map points of `replays` in the game and its players' ids and teams."""
    wanted = pl.Series(replays).implode()
    days = _days(replays)
    frames = []
    players = []
    for day in days:
        folder = source / f"date={day}"
        frames.append(
            pl.scan_parquet(folder / f"{day}.{replay_tables.DRAWINGS}.parquet").filter(
                pl.col("replay").is_in(wanted)
            )
        )
        players.append(
            pl.scan_parquet(folder / f"{day}.{replay_tables.PLAYERS}.parquet").filter(
                pl.col("replay").is_in(wanted)
            )
        )
    # Widgets can label a blank click after another click elsewhere. Match the original
    # position before joining nearby clicks so the delayed label cannot start a new ping.
    frame = pl.col("frame")
    blank = pl.col("label").fill_null("") == ""
    last_click = pl.when(blank).then(frame).forward_fill().over("replay", "player", "x", "z")
    echo = pl.col("from_lua") & ~blank & (frame - last_click <= JOIN_SECONDS * GAME_SPEED)
    points = (
        pl.concat(frames)
        .filter(
            pl.col("action") == "point",
            pl.col("frame").is_between(0, MINUTES * 60 * GAME_SPEED - 1),
        )
        .sort("replay", "frame", "seq")
        .filter(~echo.fill_null(False))
        .select("replay", "frame", "player", "x", "z", "label")
        .collect()
    )
    found = (
        pl.concat(players)
        .filter(pl.col("role") == "player")
        .select("replay", "slot", pl.col("player_id").alias("player"), "team_id", "ally_team_id")
        .collect()
    )
    return points, found


def pings(points: pl.DataFrame, players: pl.DataFrame) -> pl.DataFrame:
    """A player's points joined into pings (module docs), with the label's length."""
    joined = points.join(
        players.select("replay", "player", "ally_team_id"),
        on=["replay", "player"],
        maintain_order="left",
    ).sort("replay", "player", "frame", maintain_order=True)
    previous = ["replay", "player"]
    gap = pl.col("frame") - pl.col("frame").shift(1).over(previous)
    moved = (
        (pl.col("x") - pl.col("x").shift(1).over(previous)) ** 2
        + (pl.col("z") - pl.col("z").shift(1).over(previous)) ** 2
    ).sqrt()
    label = pl.col("label").fill_null("").str.strip_chars()
    return (
        joined.with_columns(gap=gap, moved=moved)
        .filter(
            pl.col("gap").is_null()
            | (pl.col("gap") > JOIN_SECONDS * GAME_SPEED)
            | (pl.col("moved") > JOIN_RADIUS)
        )
        .with_columns(
            chars=label.str.len_chars(),
            words=pl.when(label == "").then(0).otherwise(label.str.split(" ").list.len()),
            **{
                f"word_{index}": label.str.to_lowercase().str.contains(pattern)
                for index, pattern in enumerate(WORDS.values())
            },
        )
        .drop("label")
    )


def threat_pings(threats: pl.DataFrame, found: pl.DataFrame) -> pl.DataFrame:
    """Each threat with whether its ally team pinged near it, and at the same place
    `CONTROL_SECONDS` later (null when that is past the games' minutes)."""
    by_game = {
        key[0]: (
            frame["frame"].to_numpy(),
            frame["x"].to_numpy().astype(float),
            frame["z"].to_numpy().astype(float),
            frame["ally_team_id"].to_numpy(),
        )
        for key, frame in found.partition_by("replay", as_dict=True).items()
    }
    end = MINUTES * 60 * GAME_SPEED
    near, control = [], []
    for row in threats.iter_rows(named=True):
        result = [False, None]
        game = by_game.get(row["replay"])
        for slot, shift in enumerate((0, CONTROL_SECONDS * GAME_SPEED)):
            low = row["frame"] - BEFORE_SECONDS * GAME_SPEED + shift
            high = row["last_frame"] + AFTER_SECONDS * GAME_SPEED + shift
            if slot == 1 and high > end:
                break
            result[slot] = False
            if game is None:
                continue
            frames, xs, zs, ally = game
            inside = (frames >= low) & (frames <= high) & (ally == row["ally_team_id"])
            chosen = np.nonzero(inside)[0]
            if len(chosen) == 0:
                continue
            event_x = np.asarray(row["event_x"], dtype=float)
            event_z = np.asarray(row["event_z"], dtype=float)
            distance = np.hypot(xs[chosen, None] - event_x, zs[chosen, None] - event_z).min(axis=1)
            result[slot] = bool((distance <= NEAR).any())
        near.append(result[0])
        control.append(result[1])
    return threats.with_columns(
        pinged=pl.Series(near, dtype=pl.Boolean), control=pl.Series(control, dtype=pl.Boolean)
    )


def fights(threats: pl.DataFrame) -> pl.DataFrame:
    """A player's threats joined into fights (module docs): start, value lost, the most
    enemy seen, and the value involved."""
    rows = []
    for _, frame in threats.sort("match_id", "player_slot", "frame").group_by(
        ["match_id", "player_slot"], maintain_order=True
    ):
        current = None
        for row in frame.iter_rows(named=True):
            xs = np.asarray(row["event_x"], dtype=float)
            zs = np.asarray(row["event_z"], dtype=float)
            if (
                current is not None
                and row["frame"] <= current["end"] + AFTER_SECONDS * GAME_SPEED
                and np.hypot(current["x"][:, None] - xs, current["z"][:, None] - zs).min()
                <= NEAR_FIGHT
            ):
                current["end"] = max(current["end"], row["last_frame"])
                current["lost"] += row["metal_lost"]
                current["enemy"] = max(current["enemy"], row["enemy_metal"])
                current["x"] = np.concatenate([current["x"], xs])
                current["z"] = np.concatenate([current["z"], zs])
                continue
            if current is not None:
                rows.append(current)
            current = {
                "start": row["frame"],
                "end": row["last_frame"],
                "lost": row["metal_lost"],
                "enemy": row["enemy_metal"],
                "x": xs,
                "z": zs,
            }
        if current is not None:
            rows.append(current)
    return pl.DataFrame(
        [{key: value for key, value in row.items() if key not in ("x", "z")} for row in rows]
    ).with_columns(involved=pl.col("lost") + pl.col("enemy"))


def size_band(value: pl.Expr) -> pl.Expr:
    """The band of `SIZE_EDGES` a value lies in, as its index (0: below the first edge)."""
    band = pl.lit(0)
    for index, edge in enumerate(SIZE_EDGES, start=1):
        band = pl.when(value >= edge).then(pl.lit(index)).otherwise(band)
    return band


def band_name(index: int) -> str:
    """The value involved of a band of `size_band`."""
    if index == 0:
        return f"below {SIZE_EDGES[0]:,}"
    if index == len(SIZE_EDGES):
        return f"{SIZE_EDGES[-1]:,} and more"
    return f"{SIZE_EDGES[index - 1]:,} to {SIZE_EDGES[index]:,}"


def _round(value: float | None, digits: int = 3) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def report(found: pl.DataFrame, threats: pl.DataFrame, player_games: int) -> list[str]:
    """The tables of the research doc."""
    minutes = MINUTES
    lines = [f"Player-games: {player_games:,}; pings: {found.height:,}.", ""]
    pingers = found.select("replay", "player").n_unique()
    labelled = found.filter(pl.col("chars") > 0)
    gaps = found["gap"].drop_nulls() / GAME_SPEED
    per_team = (
        found.with_columns(minute=pl.col("frame") // (60 * GAME_SPEED))
        .group_by("replay", "ally_team_id", "minute")
        .len()
    )
    team_minutes = player_games / 8 * minutes
    lines += table(
        ["measure", "value"],
        [
            ["pings per player and minute", _round(found.height / player_games / minutes)],
            ["pings per player in 20 minutes", _round(found.height / player_games, 2)],
            ["players who pinged", _round(pingers / player_games)],
            ["pings with a label", _round(labelled.height / max(found.height, 1))],
            ["label characters, median", _round(labelled["chars"].median(), 0)],
            ["label words, median", _round(labelled["words"].median(), 0)],
            ["labels of at most 3 words", _round((labelled["words"] <= 3).mean())],
            ["seconds since the player's last ping, median", _round(gaps.median(), 0)],
            ["pings per 8-player team and minute", _round(found.height / team_minutes)],
            ["team minutes without a ping", _round(1 - per_team.height / team_minutes)],
            ["pings in a team minute with any, median", _round(per_team["len"].median(), 0)],
            ["... 90th percentile", _round(per_team["len"].quantile(0.9), 0)],
        ],
    )
    lines += ["", "Labels with a word, share of labelled pings:", ""]
    lines += table(
        ["word", "share"],
        [[word, _round(labelled[f"word_{index}"].mean(), 4)] for index, word in enumerate(WORDS)],
    )
    by_minute = (
        found.with_columns(minute=pl.col("frame") // (60 * GAME_SPEED)).group_by("minute").len()
    )
    lines += ["", "Pings per player and minute, by game minute:", ""]
    lines += table(
        ["minute", "pings"],
        [
            [str(row["minute"]), _round(row["len"] / player_games)]
            for row in by_minute.sort("minute").iter_rows(named=True)
        ],
    )
    sized = threats.with_columns(
        involved=pl.col("metal_lost") + pl.col("enemy_metal")
    ).with_columns(size=size_band(pl.col("involved")))
    rows = []
    for row in (
        sized.group_by("size")
        .agg(
            threats=pl.len(),
            pinged=pl.col("pinged").mean(),
            control=pl.col("control").drop_nulls().mean(),
        )
        .sort("size")
        .iter_rows(named=True)
    ):
        rows.append(
            [
                band_name(row["size"]),
                f"{row['threats'] / threats.height:.3f}",
                _round(row["pinged"]),
                _round(row["control"]),
            ]
        )
    rows.append(
        [
            "all",
            "1.000",
            _round(threats["pinged"].mean()),
            _round(threats["control"].drop_nulls().mean()),
        ]
    )
    lines += ["", "Threats with a ping of the team near them, by value involved:", ""]
    lines += table(["value involved", "share of threats", "pinged", "5 min later"], rows)
    joined = fights(threats)
    lines += [
        "",
        f"Fights per player: {joined.height / player_games:.2f} "
        f"({threats.height / max(joined.height, 1):.1f} threats a fight).",
        "",
    ]
    lines += table(
        ["value involved at least", "fights per player", "begun before 2:00", "before 3:00"],
        [
            [
                f"{size:,}",
                _round(joined.filter(pl.col("involved") >= size).height / player_games, 2),
                _round(
                    joined.filter(pl.col("involved") >= size)
                    .select((pl.col("start") < 2 * 60 * GAME_SPEED).mean())
                    .item()
                ),
                _round(
                    joined.filter(pl.col("involved") >= size)
                    .select((pl.col("start") < 3 * 60 * GAME_SPEED).mean())
                    .item()
                ),
            ]
            for size in FIGHT_SIZES
        ],
    )
    return lines


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--army-table", type=Path, help=f"the army table (default <data dir>/datasets/{ARMY_TABLE})"
    )
    parser.add_argument(
        "--tables", type=Path, help="the replays' tables (default <data dir>/tables)"
    )
    parser.add_argument(
        "--splits", nargs="+", default=["train", "validation", "test"], help="splits to use"
    )


def run(args: argparse.Namespace) -> int:
    army_table = args.army_table or data_dir() / "datasets" / ARMY_TABLE
    source = args.tables or data_dir() / "tables"
    games = pl.read_parquet(army_table / "games.parquet").filter(pl.col("split").is_in(args.splits))
    points, players = drawings(source, games["replay"].to_list())
    found = pings(points, players)
    threats = (
        pl.concat(
            [pl.read_parquet(army_table / "threats" / f"{split}.parquet") for split in args.splits]
        )
        .join(games.select("match_id", "replay"), on="match_id")
        .join(
            players.select(
                "replay", pl.col("slot").cast(pl.Int16).alias("player_slot"), "ally_team_id"
            ),
            on=["replay", "player_slot"],
        )
    )
    threats = threat_pings(threats, found)
    player_games = players.join(games.select("replay"), on="replay").height
    print("\n".join(report(found, threats, player_games)))
    return 0
