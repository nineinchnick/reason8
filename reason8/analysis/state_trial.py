"""Measure a trial of a state format: what whole games cost and what the new lines add.

Usage::

    uv run reason8 headless list --out data/state-v8-trial/trial.txt --first 100 \\
        --state-dir data/state-v8-trial/state
    uv run reason8 headless batch --data-dir data/bar --out-dir data/state-v8-trial/state \\
        --jobs 2 --timeout 10800 --set Reason8Timing=1 --list data/state-v8-trial/trial.txt \\
        >> data/state-v8-trial/batch.log
    uv run reason8 analysis state-trial --verify [--prune]   # after each game, or at the end
    uv run reason8 analysis player-objectives --state-dir data/state-v8-trial/state \\
        --out data/state-v8-trial/player-objectives --last-minute 60
    uv run reason8 analysis state-trial                      # the report, as Markdown

A trial plays the first games of the context sample (``reason8 headless list --first``) to
their end in state format 8, and compares them with the 20-minute format 7 runs of the same
games (``--baseline``, the batch log of ``data/state-v7``, a folder no longer kept).
``--verify`` runs the checks of ``reason8 headless tables --check`` on each game whose
tables are there and that is not checked yet, and records them with the sizes of its state
file per kind of line in ``checks.jsonl``; with ``--prune`` it then deletes the state file
(the JSON lines), which a trial does not keep. The report has:

- per game, the wall and CPU time, the simulation time until minute 20 of the same run, the
  widget's own time, peak memory, and the sizes of the state file and of each table, against
  the format 7 run of the same game; the game lengths, desyncs and failures;
- what the cost and size of whole games come to for all games of the sample and for 10,000,
  scaled from the cloud's cost of a 20-minute game by the simulation time of the same runs;
- what format 8 adds: the damage whose attacker is known, the repair jobs that find a
  structure's health, how far the units that fight move between the 5 s snapshots, the
  builders' orders that wait behind others in a queue and whether every queued build order
  of the replay reached a queue, the features in sight, and the resources sent by overflow
  against those shared by hand;
- how the team economy tells the winner past minute 20: a logistic model fitted on the
  format 7 games (without the trial's) at 19:00, their last minute, scored on the trial's
  games at later minutes (``player-objectives`` must have run on the trial with
  ``--last-minute``).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from reason8.analysis import player_objectives_report as objectives
from reason8.headless import tables as state_tables
from reason8.headless.state import summarise
from reason8.paths import data_dir, find_files
from reason8.replays import tables as replay_tables

#: The cloud's cost of re-simulating a 20-minute game (docs/reference/cloud.md: m7a.2xlarge
#: spot, five engines at once).
CLOUD_COST_PER_20_MINUTES = 0.006
#: Games of the context sample, and a bigger set to price.
SAMPLE_GAMES = 2991
BIG_SET = 10_000
FRAMES_PER_MINUTE = 1800
#: A build order of the replay and the order in a queue are the same when this close.
PLACE_TOLERANCE = 16
#: How long after an order its queue line may come, in frames.
QUEUE_DELAY = 30
#: The minutes at which the economy's prediction is scored.
LATE_MINUTES = (10, 15, 19, 20, 25, 30, 35, 40, 45)
#: The last minute at which games of the earlier, 20-minute runs were still running.
LAST_EARLIER_MINUTE = 19


def trial_dir() -> Path:
    return data_dir() / "state-v8-trial"


def read_json_lines(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    return rows


# --- verifying


def verify(trial: Path, prune: bool = False, log=print) -> int:
    """Check every converted game of the trial that is not checked yet; with `prune`, delete
    its state file afterwards. The number of games checked."""
    checks_path = trial / "checks.jsonl"
    done = {row["replay"] for row in read_json_lines(checks_path)}
    checked = 0
    for path in find_files(trial / "state", "*.jsonl.gz"):
        replay = state_tables.replay_name(path)
        if replay in done or not state_tables.converted(path):
            continue
        summary = summarise(path)
        result = state_tables.check_file(path)
        row = {
            "replay": replay,
            "state_bytes": summary["bytes"],
            "state_gzip_bytes": path.stat().st_size,
            "bytes_by_kind": summary["bytes_by_kind"],
            "checks": result,
        }
        with checks_path.open("a") as file:
            file.write(json.dumps(row, default=str) + "\n")
        checked += 1
        log(f"checked {replay}")
        if prune:
            path.unlink()
    return checked


# --- cost


def cost_rows(trial: Path, baseline: Path) -> pl.DataFrame:
    """One row per game played in the trial, with its format 7 run."""
    before = {row["target"]: row for row in read_json_lines(baseline) if "wall_seconds" in row}
    checks = {row["replay"]: row for row in read_json_lines(trial / "checks.jsonl")}
    rows = []
    for row in read_json_lines(trial / "batch.log"):
        if row.get("skipped") or "wall_seconds" not in row:
            continue
        name = row["target"].removesuffix(".sdfz")
        old = before.get(row["target"], {})
        minutes = row.get("minute_seconds") or []
        check = checks.get(name, {})
        tables = row.get("tables") or {}
        rows.append(
            {
                "replay": name,
                "map": row.get("replay_map"),
                "ok": row.get("ok"),
                "desyncs": row.get("desyncs"),
                "minutes": row["frames"] / FRAMES_PER_MINUTE,
                "wall": row["wall_seconds"],
                "cpu": row.get("cpu_seconds"),
                "load": row["load_seconds"],
                "sim": row["sim_seconds"],
                # the same run until minute 20 (null: the game ended before)
                "sim_20": minutes[20] if len(minutes) > 20 else None,
                "widget": row.get("widget_seconds"),
                "peak_gb": (row.get("peak_rss_mb") or 0) / 1024,
                "raw_mb": (row.get("state_bytes") or 0) / 1e6,
                "gzip_mb": check.get("state_gzip_bytes", 0) / 1e6,
                "tables_mb": sum(tables.values()) / 1e6,
                **{f"table_{table}": size for table, size in tables.items()},
                "v7_wall": old.get("wall_seconds"),
                "v7_cpu": old.get("cpu_seconds"),
                "v7_peak_gb": (old.get("peak_rss_mb") or 0) / 1024 or None,
                "v7_minutes": old["frames"] / FRAMES_PER_MINUTE if old else None,
                "v7_tables_mb": sum((old.get("tables") or {}).values()) / 1e6 or None,
                "v7_raw_mb": (old.get("state_bytes") or 0) / 1e6 or None,
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None)


def _median(values: Sequence[float]) -> float:
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else float("nan")


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    return objectives._markdown(header, rows)


def cost_report(games: pl.DataFrame) -> str:
    """The cost, size and length of the trial's games, and what all games would cost."""
    ok = games.filter(pl.col("ok"))
    lines = [
        f"Games played: {games.height}; to their end without a desync: {ok.height}; "
        f"failed: {games.height - ok.height} "
        f"(desyncs in {games.filter(pl.col('desyncs') > 0).height})."
    ]
    by_map = ok.group_by("map").len().sort("map")
    lines.append(
        "By map: " + ", ".join(f"{name} {count}" for name, count in by_map.iter_rows()) + "."
    )
    minutes = ok["minutes"].to_list()
    after_20 = ok.filter(pl.col("minutes") > 20)
    lines.append(
        f"Game length: median {_median(minutes):.1f} min, "
        f"quartiles {np.percentile(minutes, 25):.1f} to {np.percentile(minutes, 75):.1f}, "
        f"longest {max(minutes):.1f}; {after_20.height} of {ok.height} end after 20:00, "
        "their ends at "
        + ", ".join(
            f"{np.percentile(after_20['minutes'].to_list(), q):.1f}" for q in (25, 50, 75, 90)
        )
        + " min (quartiles and 90th percentile)."
    )
    whole = ok.select(
        (pl.col("load") + pl.col("sim")).alias("engine"),
        (pl.col("load") + pl.col("sim_20").fill_null(pl.col("sim"))).alias("engine_20"),
        "wall",
        "cpu",
        "v7_wall",
        "v7_cpu",
        "peak_gb",
        "v7_peak_gb",
        "widget",
        "sim",
    )
    ratio = whole["engine"].sum() / whole["engine_20"].sum()
    rows = [
        ("wall time per game, s", _median(whole["wall"]), _median(whole["v7_wall"])),
        ("CPU time per game, s", _median(whole["cpu"]), _median(whole["v7_cpu"])),
        ("peak memory, GB", _median(whole["peak_gb"]), _median(whole["v7_peak_gb"])),
        ("peak memory, largest, GB", whole["peak_gb"].max(), whole["v7_peak_gb"].max()),
    ]
    lines.append(
        _table(
            ["median per game", "format 8, whole game", "format 7, 20 min (6 engines)"],
            [(name, f"{new:.1f}", f"{old:.1f}") for name, new, old in rows],
        )
    )
    widget_share = whole["widget"].sum() / whole["sim"].sum()
    lines.append(
        f"Loading and simulation of the whole games took {ratio:.2f} times their first 20 "
        f"minutes in the same runs ({whole['engine'].sum() / 3600:.1f} against "
        f"{whole['engine_20'].sum() / 3600:.1f} engine hours); the widget's own time was "
        f"{100 * widget_share:.1f}% of the simulation."
    )
    sizes = ok.select(
        "raw_mb",
        "gzip_mb",
        "tables_mb",
        "v7_raw_mb",
        "v7_tables_mb",
        *[column for column in ok.columns if column.startswith("table_")],
    )
    table_rows = [
        (column.removeprefix("table_"), f"{sizes[column].mean() / 1e3:.0f}")
        for column in sizes.columns
        if column.startswith("table_")
    ]
    lines.append(
        f"Size per game, mean: state file {sizes['raw_mb'].mean():.1f} MB raw, "
        f"{sizes['gzip_mb'].mean():.1f} MB gzipped; tables {sizes['tables_mb'].mean():.1f} MB "
        f"(format 7, 20 min: {sizes['v7_raw_mb'].mean():.1f} MB raw, "
        f"{sizes['v7_tables_mb'].mean():.1f} MB of tables)."
    )
    lines.append(_table(["table", "KB per game, mean"], table_rows))
    per_game = CLOUD_COST_PER_20_MINUTES * ratio
    tables_gb = sizes["tables_mb"].mean() / 1e3
    gzip_gb = sizes["gzip_mb"].mean() / 1e3
    lines.append(
        _table(
            ["games", "cloud cost", "engine hours", "tables", "state files, gzipped"],
            [
                (
                    f"{count:,}",
                    f"${per_game * count:,.0f}",
                    f"{whole['engine'].mean() * count / 3600:,.0f}",
                    f"{tables_gb * count:,.0f} GB",
                    f"{gzip_gb * count:,.0f} GB",
                )
                for count in (SAMPLE_GAMES, BIG_SET)
            ],
        )
    )
    lines.append(
        f"The cost scales the cloud's ${CLOUD_COST_PER_20_MINUTES} per 20-minute game by the "
        f"ratio above: ${per_game:.4f} per whole game. It assumes five engines still fit an "
        "instance; the largest peak memory decides that."
    )
    return "\n\n".join(lines)


# --- what format 8 adds


def _game_tables(trial: Path) -> list[Path]:
    return [
        path.with_name(path.name.removesuffix(".game.parquet"))
        for path in find_files(trial / "state", "*.game.parquet")
    ]


def _scan(stems: list[Path], table: str) -> pl.DataFrame:
    paths = [state_tables.table_path(stem, table) for stem in stems]
    return (
        state_tables.scan_files([path for path in paths if path.is_file()], table)
        .with_columns(pl.col("replay").cast(pl.String))
        .collect()
    )


def damage_added(stems: list[Path]) -> dict:
    damage = _scan(stems, "unit_damage")
    hits = _scan(stems, "hits")
    lines = _scan(stems, "damage")
    late = pl.col("frame") > 20 * FRAMES_PER_MINUTE
    total = float(damage["damage"].sum())
    known = float(damage.filter(pl.col("attacker") >= 0)["damage"].sum())
    return {
        "damage": total,
        "known_attacker_share": known / total,
        "known_attacker_share_after_20": float(
            damage.filter(late & (pl.col("attacker") >= 0))["damage"].sum()
        )
        / float(damage.filter(late)["damage"].sum() or 1),
        "first_hits_share": float(hits["damage"].sum()) / total,
        "team_lines_share": float(lines["damage"].sum()) / total,
        "after_20_share": float(damage.filter(late)["damage"].sum()) / total,
        "rows": damage.height,
    }


def positions_added(stems: list[Path]) -> dict:
    """How far an engaged unit is, at each of its 1 s rows, from where the last 5 s snapshot
    before put it: what format 7 would have given instead."""
    errors = []
    for stem in stems:
        positions = _scan([stem], "positions")
        snapshots = _scan([stem], "units").select(
            "unit_id", pl.col("frame").alias("snapshot"), pl.col("x").alias("sx"), "z"
        )
        joined = (
            positions.sort("frame")
            .join_asof(
                snapshots.rename({"z": "sz"}).sort("snapshot"),
                left_on="frame",
                right_on="snapshot",
                by="unit_id",
                strategy="backward",
                check_sortedness=False,
            )
            .drop_nulls("snapshot")
            .filter(pl.col("frame") - pl.col("snapshot") < 150)
        )
        errors.append(
            ((joined["x"] - joined["sx"]) ** 2 + (joined["z"] - joined["sz"]) ** 2).sqrt()
        )
    error = pl.concat(errors).to_numpy()
    return {
        "rows": int(error.size),
        "median": float(np.median(error)),
        "p90": float(np.percentile(error, 90)),
        "over_100": float((error > 100).mean()),
        "over_300": float((error > 300).mean()),
    }


def queues_added(stems: list[Path], tables_dir: Path | None) -> dict:
    """The orders behind others when first queued, and the replay's build orders to builders
    found in their queue (the join of orders with the state)."""
    behind = first = build_behind = build_first = 0
    orders_found = orders_sent = 0
    source = replay_tables.open_source(
        tables_dir,
        replays=[stem.name for stem in stems],
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
        log=lambda message: None,
    )
    from reason8.context import builders

    for stem in stems:
        queues = state_tables.expand_queues(_scan([stem], "queues"))
        if queues.height == 0:
            continue
        game = pl.read_parquet(state_tables.table_path(stem, "game")).row(0, named=True)
        names = {unit_def["unit_def_id"]: unit_def["name"] for unit_def in game["unit_defs"]}
        exploded = (
            queues.select("unit_id", "frame", pl.col("queue"))
            .with_columns(pl.int_ranges(pl.col("queue").list.len()).alias("index"))
            .explode("queue", "index")
            .drop_nulls("queue")
            .unnest("queue")
        )
        seen = exploded.with_columns(pl.col("params").cast(pl.List(pl.String)).list.join(","))
        firsts = seen.sort("frame").unique(["unit_id", "command", "params"], keep="first")
        behind += firsts.filter(pl.col("index") > 0).height
        first += firsts.height
        builds = firsts.filter(pl.col("command") < 0)
        build_behind += builds.filter(pl.col("index") > 0).height
        build_first += builds.height
        # the replay's build orders to units that have a queue: in a queue line soon after
        if stem.name not in source.stored:
            continue
        commands = (
            builders.command_units(
                source.scan(replay_tables.COMMANDS, [stem.name]).filter(
                    (pl.col("command") == "BUILD") & ~pl.col("inserted").fill_null(False)
                ),
                source.scan(replay_tables.SELECTIONS, [stem.name]),
            )
            .collect()
            .select("seq", "frame", "unit", "x", "z", pl.col("targets").alias("unit_id"))
            .explode("unit_id")
            .filter(pl.col("unit_id").is_in(queues["unit_id"].unique().implode()))
            .drop_nulls("x")
        )
        builds_queued = exploded.filter(pl.col("command") < 0).select(
            "unit_id",
            pl.col("frame").alias("queue_frame"),
            (-pl.col("command")).replace_strict(names, default=None).alias("unit"),
            pl.col("params").list.get(0).alias("qx"),
            pl.col("params").list.get(2).alias("qz"),
        )
        matched = (
            commands.join(builds_queued, on=["unit_id", "unit"])
            .filter(
                (pl.col("queue_frame") >= pl.col("frame"))
                & (pl.col("queue_frame") <= pl.col("frame") + QUEUE_DELAY)
                & ((pl.col("qx") - pl.col("x")).abs() <= PLACE_TOLERANCE)
                & ((pl.col("qz") - pl.col("z")).abs() <= PLACE_TOLERANCE)
            )
            .unique(["seq", "unit_id"])
        )
        orders_found += matched.height
        orders_sent += commands.unique(["seq", "unit_id"]).height
    return {
        "orders": first,
        "behind_share": behind / first if first else None,
        "build_orders": build_first,
        "build_behind_share": build_behind / build_first if build_first else None,
        "replay_build_orders": orders_sent,
        "replay_build_orders_in_a_queue": orders_found,
    }


#: The engine's id of a move order.
CMD_MOVE = 10


def army_queues_added(stems: list[Path], tables_dir: Path | None) -> dict:
    """The replay's move orders to finished army units (not builders, not structures) that
    are at their place in the unit's queue: in the queue as it stood at the order's frame (a
    held button repeats an order the queue already has) or in a queue line within a second
    after it. Orders in the last second of a game are left out."""
    from reason8.context import builders
    from reason8.headless import army

    source = replay_tables.open_source(
        tables_dir,
        replays=[stem.name for stem in stems],
        tables=(replay_tables.COMMANDS, replay_tables.SELECTIONS),
        log=lambda message: None,
    )
    found = sent = rows = drops = 0
    for stem in stems:
        queues = state_tables.expand_queues(_scan([stem], "army_queues"))
        if queues.height == 0 or stem.name not in source.stored:
            continue
        rows += queues.height
        drops += queues.filter(pl.col("change") == "drop").height
        game = pl.read_parquet(state_tables.table_path(stem, "game")).row(0, named=True)
        not_army = set(game["builder_types"] or []) | {
            unit_def["name"] for unit_def in game["unit_defs"] if unit_def["static"]
        }
        lives = army.unit_lives(_scan([stem], "events").drop("replay"))
        moves = (
            builders.command_units(
                source.scan(replay_tables.COMMANDS, [stem.name]).filter(
                    (pl.col("command") == "MOVE") & ~pl.col("inserted").fill_null(False)
                ),
                source.scan(replay_tables.SELECTIONS, [stem.name]),
            )
            .collect()
            .select(
                "seq",
                "frame",
                pl.col("params").list.get(0, null_on_oob=True).alias("x"),
                pl.col("params").list.get(2, null_on_oob=True).alias("z"),
                pl.col("targets").alias("unit_id"),
            )
            .explode("unit_id")
            .drop_nulls("x")
            .filter(pl.col("frame") < game["last_frame"] - QUEUE_DELAY)
            .unique(["seq", "unit_id"])
        )
        moves = army._alive_at(moves, lives).filter(
            pl.col("finished").is_not_null()
            & (pl.col("finished") <= pl.col("frame"))
            & (pl.col("destroyed").is_null() | (pl.col("destroyed") > pl.col("frame")))
            & ~pl.col("unit_def").is_in(list(not_army))
        )
        lines = queues.select("unit_id", pl.col("frame").alias("queue_frame"), "queue")
        lines = lines.with_row_index("line")
        points = (
            lines.select("line", "queue")
            .explode("queue")
            .drop_nulls("queue")
            .unnest("queue")
            .filter(pl.col("command") == CMD_MOVE)
            .select(
                "line",
                pl.col("params").list.get(0).alias("qx"),
                pl.col("params").list.get(2).alias("qz"),
            )
        )
        at_place = ((pl.col("qx") - pl.col("x")).abs() <= PLACE_TOLERANCE) & (
            (pl.col("qz") - pl.col("z")).abs() <= PLACE_TOLERANCE
        )
        standing = (
            moves.sort("frame")
            .join_asof(
                lines.select("unit_id", "queue_frame", "line").sort("queue_frame"),
                left_on="frame",
                right_on="queue_frame",
                by="unit_id",
                strategy="backward",
                check_sortedness=False,
            )
            .join(points, on="line")
            .filter(at_place)
            .select("seq", "unit_id")
        )
        after = (
            moves.join(lines.select("unit_id", "queue_frame", "line"), on="unit_id")
            .filter(
                (pl.col("queue_frame") >= pl.col("frame"))
                & (pl.col("queue_frame") <= pl.col("frame") + QUEUE_DELAY)
            )
            .join(points, on="line")
            .filter(at_place)
            .select("seq", "unit_id")
        )
        found += pl.concat([standing, after]).unique().height
        sent += moves.height
    return {
        "rows": rows,
        "drops": drops,
        "replay_moves_to_army_units": sent,
        "replay_moves_in_a_queue": found,
    }


def flows_added(stems: list[Path], tables_dir: Path | None) -> dict:
    """Metal and energy sent between teams, against the shares by hand of the replays."""
    resources = _scan(stems, "resources")
    source = replay_tables.open_source(
        tables_dir,
        replays=[stem.name for stem in stems],
        tables=(replay_tables.SHARES,),
        log=lambda message: None,
    )
    shares = (
        source.scan(replay_tables.SHARES, [stem.name for stem in stems])
        .filter(pl.col("type") == "share")
        .collect()
    )
    stats = _scan(stems, "team_stats")
    last = stats.group_by("replay", "team").agg(pl.all().sort_by("frame").last())
    sent_metal = float(resources["metal_sent"].sum())
    sent_energy = float(resources["energy_sent"].sum())
    hand_metal = float(shares["metal"].sum())
    hand_energy = float(shares["energy"].sum())
    return {
        "games": resources["replay"].n_unique(),
        "metal_sent": sent_metal,
        "metal_sent_engine": float(last["metal_sent"].sum()),
        "metal_by_hand": hand_metal,
        "metal_overflow_share": 1 - hand_metal / sent_metal if sent_metal else None,
        "energy_sent": sent_energy,
        "energy_by_hand": hand_energy,
        "energy_overflow_share": 1 - hand_energy / sent_energy if sent_energy else None,
        "metal_excess": float(resources["metal_excess"].sum()),
        "energy_excess": float(resources["energy_excess"].sum()),
    }


def checks_report(trial: Path) -> str:
    """The checks of `verify`, summed over the games."""
    rows = [row["checks"] for row in read_json_lines(trial / "checks.jsonl")]
    if not rows:
        return "No game checked yet."
    army = [row["army"] for row in rows if "army" in row]
    standing: dict[str, int] = {}
    for row in rows:
        for key, count in (row.get("counts") or {}).items():
            standing[key] = standing.get(key, 0) + count

    def total(path: Sequence[str]) -> float:
        value = 0.0
        for row in army:
            item = row
            for key in path:
                item = item.get(key, {}) if isinstance(item, dict) else {}
            value += item if isinstance(item, int | float) else 0
        return value

    lines = [
        f"Games checked: {len(rows)}. Units rebuilt from the events against the snapshots: "
        + ", ".join(f"{key} {count:,}" for key, count in standing.items())
        + ".",
        _table(
            ["check", "sum over the games"],
            [
                ("damage rows", f"{total(('damage', 'rows')):,.0f}"),
                (
                    "seconds of enemy damage / differing from format 7's damage lines",
                    f"{total(('damage', 'seconds_of_enemy_teams')):,.0f} / "
                    f"{total(('damage', 'seconds_differing_from_damage_lines')):,.0f}",
                ),
                (
                    "first hits / found in the damage per pair",
                    f"{total(('damage', 'first_hits')):,.0f} / "
                    f"{total(('damage', 'first_hits_found')):,.0f}",
                ),
                (
                    "damage received: per pair / engine",
                    f"{total(('damage', 'engine', 'received')):,.0f} / "
                    f"{total(('damage', 'engine', 'received_engine')):,.0f}",
                ),
                (
                    "damage dealt (known attacker): per pair / engine",
                    f"{total(('damage', 'engine', 'dealt')):,.0f} / "
                    f"{total(('damage', 'engine', 'dealt_engine')):,.0f}",
                ),
                (
                    "health rows / not a structure / not standing",
                    f"{total(('health', 'rows')):,.0f} / "
                    f"{total(('health', 'not_a_structure')):,.0f} / "
                    f"{total(('health', 'not_standing')):,.0f}",
                ),
                (
                    "repair jobs on structures / below full health",
                    f"{total(('health', 'repair_jobs_on_structures')):,.0f} / "
                    f"{total(('health', 'repair_jobs_below_full')):,.0f}",
                ),
                (
                    "position rows / not mobile / not standing / faster than possible",
                    f"{total(('positions', 'rows')):,.0f} / "
                    f"{total(('positions', 'not_mobile')):,.0f} / "
                    f"{total(('positions', 'not_standing')):,.0f} / "
                    f"{total(('positions', 'faster_than_possible')):,.0f}",
                ),
                (
                    "queue rows / builders not of a builder type",
                    f"{total(('queues', 'rows')):,.0f} / "
                    f"{total(('queues', 'not_a_builder_type')):,.0f}",
                ),
            ],
        ),
    ]
    differences: dict[str, list[float]] = {}
    for row in army:
        for field, values in (row.get("team_stats") or {}).items():
            differences.setdefault(field, []).append(abs(values["largest_difference"]))
    lines.append(
        _table(
            ["team statistics field", "largest difference of a team, over the games"],
            [(field, f"{max(values):,.1f}") for field, values in differences.items()],
        )
    )
    return "\n\n".join(lines)


def feature_visibility(stems: list[Path], content_dir: Path) -> dict[str, int]:
    """The game's rule of which features each team sees (``featureVisibility`` in its
    ``gamedata/modrules.lua``; 3: every feature, always) -> how many games had it. The engine
    does not give it to a widget, so it is read from each game version."""
    from reason8.game.package import find_game_package, read_package

    games = _scan(stems, "game").select("game")["game"].to_list()
    rules: dict[str, str] = {}
    counts: dict[str, int] = {}
    for game in games:
        if game not in rules:
            files = read_package(content_dir, find_game_package(content_dir, game), "gamedata/")
            text = files.get("modrules.lua", b"").decode("utf-8", "replace")
            match = re.search(r"featureVisibility\s*=\s*(\d+)", text)
            rules[game] = match.group(1) if match else "not set"
        counts[rules[game]] = counts.get(rules[game], 0) + 1
    return counts


#: The engine's statistics a replay records at the end of the original game, compared with
#: the re-simulation's last row: equal when the re-simulation is the recorded game.
RECORDED_STATISTICS = (
    "metal_used",
    "metal_produced",
    "energy_produced",
    "metal_excess",
    "metal_sent",
    "damage_dealt",
    "damage_received",
    "units_produced",
    "units_died",
    "units_killed",
)


def recorded_statistics(stems: list[Path], tables_dir: Path | None) -> str:
    """Each team's statistics as the replay recorded them at the end of the original game
    (only some replays have them) against the re-simulation's last statistics row: how many
    teams agree within 0.1% per field. The original game may run on for a few seconds after
    the re-simulation's game over, which moves resources sent and wasted a little."""
    names = [stem.name for stem in stems]
    source = replay_tables.open_source(
        tables_dir, replays=names, tables=(replay_tables.TEAM_STATISTICS,), log=lambda m: None
    )
    recorded = source.scan(replay_tables.TEAM_STATISTICS, names).collect()
    if recorded.height == 0:
        return "No replay of the trial records its team statistics."
    last = (
        _scan(stems, "team_stats").group_by("replay", "team").agg(pl.all().sort_by("frame").last())
    )
    joined = recorded.with_columns(pl.col("team_id").cast(pl.Int16).alias("team")).join(
        last, on=["replay", "team"], suffix="_ours"
    )
    rows = []
    for field in RECORDED_STATISTICS:
        difference = (joined[field] - joined[f"{field}_ours"]).abs() / (joined[field].abs() + 1)
        rows.append(
            (
                field,
                f"{int((difference < 0.001).sum())} of {joined.height}",
                f"{difference.max():.4f}",
            )
        )
    return (
        f"Replays that record the original game's team statistics: "
        f"{recorded['replay'].n_unique()} of {len(names)}, {recorded.height} teams.\n\n"
        + _table(["field", "teams within 0.1%", "largest relative difference"], rows)
    )


# --- the late game


def late_game_report(trial: Path, before: Path) -> str:
    """The economy's prediction of the winner at later minutes, on the trial's games, by a
    model fitted on the format 7 games without them, at the same minute up to 19:00 and at
    19:00 after it."""
    if not (trial / "player-objectives" / "minutes.parquet").is_file():
        return "Run `reason8 analysis player-objectives` on the trial first."
    trial_economy = objectives.team_economy(
        objectives.player_measures(objectives.load(trial / "player-objectives"), LATE_MINUTES)
    )
    trial_games = set(trial_economy["replay"].unique().to_list())
    # the format 7 games stop at 20:00, where no game counts as still running: their last
    # minute is 19:00
    old = objectives.team_economy(
        objectives.player_measures(
            objectives.load(before), [m for m in LATE_MINUTES if m < 20] + [LAST_EARLIER_MINUTE]
        )
    ).filter(~pl.col("replay").is_in(list(trial_games)))
    features = list(objectives.BASELINE)
    games = trial_economy["replay"].n_unique()
    rows = []
    models = {}
    for minute in LATE_MINUTES:
        fit_minute = min(minute, LAST_EARLIER_MINUTE)
        train = old.filter(pl.col("minute") == fit_minute)
        scored = trial_economy.filter(pl.col("minute") == minute)
        if scored.height < 5 or scored["won"].n_unique() < 2:
            continue
        beta = objectives.fit_logistic(train.select(features).to_numpy(), train["won"].to_numpy())
        models[fit_minute] = beta
        p = objectives.predict(beta, scored.select(features).to_numpy())
        outcome = scored["won"].to_numpy()
        rows.append(
            (
                f"{minute}:00",
                scored.height,
                f"{fit_minute}:00",
                f"{objectives.auc(p, outcome):.3f}",
                f"{objectives.log_loss(p, outcome).mean():.3f}",
                f"{((p > 0.5) == (outcome > 0.5)).mean():.2f}",
            )
        )
    # the same games, at 19:00 and later: what the minutes after 20:00 tell of them
    same_games = []
    beta = models.get(LAST_EARLIER_MINUTE)
    for minute in (25, 30, 35):
        later = trial_economy.filter(pl.col("minute") == minute)
        early = trial_economy.filter(
            (pl.col("minute") == LAST_EARLIER_MINUTE)
            & pl.col("replay").is_in(later["replay"].implode())
        )
        if beta is None or later.height < 5 or later["won"].n_unique() < 2:
            continue
        scores = []
        for rows_at in (early, later):
            p = objectives.predict(beta, rows_at.select(features).to_numpy())
            outcome = rows_at["won"].to_numpy()
            scores.append(
                f"{objectives.auc(p, outcome):.3f} / {objectives.log_loss(p, outcome).mean():.3f}"
            )
        same_games.append((f"{minute}:00", later.height, *scores))
    header = ["minute", "games still running", "model fitted at", "AUC", "log-loss", "winner right"]
    return (
        f"Trial games with a winner: {games}.\n\n"
        + _table(header, rows)
        + "\n\nThe games still running at a later minute, scored at 19:00 and at that minute "
        "(AUC / log-loss):\n\n"
        + _table(["games running at", "games", "at 19:00", "at that minute"], same_games)
    )


def report(
    trial: Path, baseline: Path, before: Path, tables_dir: Path | None, content_dir: Path
) -> str:
    stems = _game_tables(trial)
    games = cost_rows(trial, baseline)
    parts = ["# State format 8 trial", "## Cost and size", cost_report(games)]
    parts += ["## Checks", checks_report(trial), recorded_statistics(stems, tables_dir)]
    damage = damage_added(stems)
    positions = positions_added(stems)
    queues = queues_added(stems, tables_dir)
    army_queues = army_queues_added(stems, tables_dir)
    flows = flows_added(stems, tables_dir)
    features_seen = feature_visibility(stems, content_dir)
    parts += [
        "## What format 8 adds",
        json.dumps(
            {
                "damage": damage,
                "positions": positions,
                "queues": queues,
                "army_queues": army_queues,
                "flows": flows,
                "feature_visibility_of_games": features_seen,
            },
            indent=1,
        ),
        "## The late game",
        late_game_report(trial, before),
    ]
    return "\n\n".join(parts) + "\n"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--trial", type=Path, help="default: <data dir>/state-v8-trial")
    parser.add_argument(
        "--baseline",
        type=Path,
        help="the format 7 batch log (default: <data dir>/logs/batch-v7.log)",
    )
    parser.add_argument(
        "--objectives",
        type=Path,
        help="player objectives of the format 7 games (default: <data dir>/player-objectives)",
    )
    parser.add_argument(
        "--tables", type=Path, help="the replay tables (default: <data dir>/tables)"
    )
    parser.add_argument(
        "--content-dir", type=Path, help="installed game versions (default: <data dir>/bar)"
    )
    parser.add_argument("--verify", action="store_true", help="check the games not checked yet")
    parser.add_argument(
        "--prune", action="store_true", help="with --verify: delete each state file once checked"
    )


def run(args: argparse.Namespace) -> int:
    trial = args.trial or trial_dir()
    if args.verify:
        checked = verify(trial, args.prune, log=lambda message: print(message, file=sys.stderr))
        print(json.dumps({"checked": checked}))
        return 0
    print(
        report(
            trial,
            args.baseline or data_dir() / "logs" / "batch-v7.log",
            args.objectives or data_dir() / "player-objectives",
            args.tables,
            args.content_dir or data_dir() / "bar",
        )
    )
    return 0
