"""Measure standing metal and completed fighter production on matched evaluation starts."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import polars as pl

from reason8.bot.game import FRAMES_PER_MINUTE
from reason8.context import views_sql
from reason8.evaluation.breakdown import kinds_table
from reason8.evaluation.fights import built_metal
from reason8.evaluation.games import GAMES, file_sha256, result_paths
from reason8.game.package import find_game_package
from reason8.game.unitdefs import game_unit_defs
from reason8.headless.tables import replay_name, table_path

MINUTES = (5, 10, 15, 20)
AIS = ("Reason8", "BARb")
STANDING = "standing_10"
METRICS = (STANDING, *(f"produced_{minute}" for minute in MINUTES))


def fighter_production(events: pl.DataFrame, kinds: pl.DataFrame) -> dict[tuple[int, int], float]:
    """Cumulative metal by team and minute, from life events in frame and export order."""
    checkpoints = pl.DataFrame(
        {"minute": MINUTES, "frame": [minute * FRAMES_PER_MINUTE for minute in MINUTES]}
    )
    with views_sql.temporary_database(memory_limit="256MB") as connection:
        views_sql.table_of(connection, "unit_types", kinds.select("unit_def", "kind", "metal"))
        views_sql.table_of(connection, "checkpoints", checkpoints)
        views_sql.table_of(
            connection,
            "events",
            events.select(
                "frame", "kind", "unit_id", "unit_def", "team", "builder", "resurrected_from"
            ).with_row_index("event_order"),
        )
        query = Path(__file__).parent / "sql" / "production.sql"
        totals = connection.execute(query.read_text(encoding="utf-8")).fetchall()
        return {(team, minute): produced for team, minute, produced in totals}


def game_start_rows(path: Path, result: dict, kinds: pl.DataFrame) -> list[dict]:
    stem = path.parent / "state"
    game_path = table_path(stem, "game")
    game = pl.read_parquet(game_path).row(0, named=True)
    end = MINUTES[-1] * FRAMES_PER_MINUTE
    if game["last_frame"] < end:
        raise ValueError(f"state ends before {MINUTES[-1]}:00 (frame {game['last_frame']})")
    if not game["complete"] or game["version"] < 6:
        raise ValueError("state needs a complete export with resurrection tracking")
    identity = result["identity"]
    if (
        game["replay"] != replay_name(game_path.resolve())
        or result["game"] not in (path.parent.name, game["replay"])
        or identity["side"] not in GAMES
        or path.parent.name != f"{identity['seed']:03d}-{identity['side']}"
        or game["map"] != result["map"]
        or game["game"] != identity["game"]
        or identity["map"] != result["map"]
        or identity["seed"] != result["seed"]
    ):
        raise ValueError("state and result identify different games")

    teams = {row["team"]: row for row in result["teams"]}
    state_teams = {row["team"]: row for row in game["teams"] if not row["gaia"]}
    if not teams or len(teams) != len(result["teams"]) or set(teams) != set(state_teams):
        raise ValueError("result and state have different starts")
    for team, row in teams.items():
        state = state_teams[team]
        if (
            row["ai"] != identity["ais"][state["ally_team"]]
            or not state["ai"]
            or row["map"] != result["map"]
            or row["seed"] != result["seed"]
            or row["game"] != identity["side"]
            or row["faction"].lower() != state["side"].lower()
            or row["ally_team"] != state["ally_team"]
            or not row["position"]
        ):
            raise ValueError(f"inconsistent start for team {team}")

    events = (
        pl.scan_parquet(table_path(stem, "events"))
        .filter(
            pl.col("frame") <= end,
            pl.col("kind").is_in(["created", "destroyed", "finished", "given"]),
        )
        .collect()
        .sort("frame", maintain_order=True)
    )
    standing_minute = 10
    standing_frame = standing_minute * FRAMES_PER_MINUTE
    resources = (
        pl.scan_parquet(table_path(stem, "resources"))
        .filter(pl.col("frame").is_in([standing_frame, end]))
        .select("frame", "team")
        .collect()
    )
    for frame in (standing_frame, end):
        if not teams.keys() <= set(resources.filter(pl.col("frame") == frame)["team"]):
            raise ValueError(f"missing team measurements at {frame // FRAMES_PER_MINUTE}:00")

    metal = dict(kinds.select("unit_def", "metal").iter_rows())
    unknown = set(events.filter(pl.col("team").is_in(list(teams)))["unit_def"]) - metal.keys()
    if unknown:
        raise ValueError(f"missing unit definitions for {sorted(unknown, key=str)}")
    starts = defaultdict(list)
    for team, x, z in (
        events.filter(
            pl.col("frame") == 0,
            pl.col("kind") == "created",
            pl.col("unit_def")
            .cast(pl.String)
            .is_in(kinds.filter(pl.col("commander"))["unit_def"].to_list()),
        )
        .select("team", "x", "z")
        .iter_rows()
    ):
        starts[team].append((x, z))
    if any(len(starts[team]) != 1 or None in starts[team][0] for team in teams):
        raise ValueError("missing or ambiguous commander start in life events")

    # The unit snapshots omit finished buildings. Life events cover both buildings and
    # mobile units, and transfers change the standing total of both teams.
    standing_metal = dict(
        built_metal(events, metal, [standing_minute]).select("team", "built_metal").iter_rows()
    )
    if not teams.keys() <= standing_metal.keys():
        raise ValueError("missing completed units in opening life events")
    production = fighter_production(events, kinds)
    return [
        {
            **row,
            "coordinates": starts[team][0],
            STANDING: standing_metal[team],
            **{f"produced_{minute}": production.get((team, minute), 0) for minute in MINUTES},
        }
        for team, row in teams.items()
    ]


def match_starts(rows: list[dict]) -> list[dict[str, dict]]:
    starts = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in ("map", "seed", "position", "faction"))
        if row["ai"] in starts[key]:
            raise ValueError(f"{key}: duplicate start for {row['ai']}")
        starts[key][row["ai"]] = row
    for key, pair in starts.items():
        if set(pair) != set(AIS) or len({row["coordinates"] for row in pair.values()}) != 1:
            raise ValueError(f"{key}: missing matching start")
    return list(starts.values())


def summarize(pairs: list[dict[str, dict]]) -> dict:
    groups = defaultdict(list)
    for pair in pairs:
        row = pair[AIS[0]]
        for key in ("overall", ("map", row["map"]), ("faction", row["faction"])):
            groups[key].append(pair)

    summaries = {"map": {}, "faction": {}}
    for key, group in groups.items():
        summary = {"starts": len(group)}
        for metric in METRICS:
            candidate, stock = (sum(pair[ai][metric] for pair in group) for ai in AIS)
            summary[metric] = {
                AIS[0]: candidate,
                AIS[1]: stock,
                "ratio": candidate / stock if stock else None,
            }
        if key == "overall":
            summaries[key] = summary
        else:
            field, value = key
            summaries[field][value] = summary
    return summaries


def load_report(runs: list[Path], data_dir: Path) -> dict:
    reference = None
    kinds = None
    map_hashes = {}
    run_reports = {}
    combined = []
    seen = set()
    for directory in runs:
        paths = result_paths(directory)
        if not paths:
            raise ValueError(f"{directory}: no evaluation games")
        rows = []
        for path in paths:
            try:
                resolved = path.resolve()
                if resolved in seen:
                    raise ValueError("game was selected twice")
                seen.add(resolved)
                result = json.loads(path.read_text(encoding="utf-8"))
                if not result["ok"]:
                    raise ValueError("evaluation game failed")
                # A plain run can also be scored one map directory at a time.
                if result["game"] not in (
                    path.parent.relative_to(directory).as_posix(),
                    replay_name(table_path(resolved.parent / "state", "game")),
                ):
                    raise ValueError("result identifies a different game directory")
                identity = result["identity"]
                if not identity["settings"]["Reason8Events"]:
                    raise ValueError("life events were disabled")
                options = dict(zip(identity["ais"], identity["options"], strict=True))
                if set(options) != set(AIS) or options["BARb"]:
                    raise ValueError("expected Reason8 against BARb with default options")
                build = (
                    *(
                        identity[key]
                        for key in (
                            "game",
                            "game_package_sha256",
                            "engine_sha256",
                            "widget_sha256",
                            "deathmode",
                        )
                    ),
                    identity["bots"],
                    options,
                )
                if reference is None:
                    reference = build
                    package = find_game_package(data_dir, identity["game"])
                    if file_sha256(package) != identity["game_package_sha256"]:
                        raise ValueError("installed game package differs from the saved games")
                    kinds = kinds_table(game_unit_defs(data_dir, identity["game"]))
                if build != reference:
                    raise ValueError(
                        "mixed AI builds, options, engine, game package, widget or deathmode"
                    )
                map_hash = identity["map_sha256"]
                if map_hash != map_hashes.setdefault(result["map"], map_hash):
                    raise ValueError("mixed map builds")
                rows.extend(game_start_rows(path, result, kinds))
            except (OSError, KeyError, IndexError, ValueError, pl.exceptions.PolarsError) as error:
                raise ValueError(f"{path}: {error}") from error
        try:
            pairs = match_starts(rows)
        except ValueError as error:
            raise ValueError(f"{directory}: {error}") from error
        combined.extend(pairs)
        run_reports[str(directory)] = summarize(pairs)
    return {"runs": run_reports, "combined": summarize(combined)}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("runs", type=Path, nargs="+", help="matched evaluation runs")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/bar"), help="installed game data"
    )


def run(args: argparse.Namespace) -> int:
    try:
        report = load_report(args.runs, args.data_dir)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0
