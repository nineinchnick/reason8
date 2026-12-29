"""Generate `human_reference.json` from 60 complete 8v8 human replays.

Usage::

    uv run python -m reason8.evaluation.diagnose_reference \\
        --state-dir data/state-v8 --data-dir data/bar

Runs the exact `diagnose_sql` DuckDB pipeline (`build_unit_meta` and
`analyze_state_tables`, `threads=2`, `memory_limit="2GB"`) on the 60 pinned
8v8 human replays (20 per target map, at least 25 minutes long) and writes
`reason8/evaluation/human_reference.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from reason8 import paths
from reason8.context import views_sql
from reason8.evaluation import diagnose_sql
from reason8.evaluation.unit_files import evaluation_unit_defs
from reason8.game import maps as game_maps
from reason8.game import positions as game_positions

DEFAULT_OUTPUT_PATH = Path(__file__).parent / "human_reference.json"
DEFAULT_GAME_VERSION = "Beyond All Reason test-32018-ad135b9"
TARGET_MAPS: tuple[str, ...] = (
    "All That Glitters v2.2.3",
    "Rosetta 1.4.4",
    "Supreme Isthmus v2.1",
)
REPLAYS_PER_MAP = 20
MIN_DURATION_MINUTES = 25
METAL_PER_K = 1000.0

_FACTORY_WINDOWS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("T1", "0-10", ("0-10",)),
    ("T1", "10-20", ("10-20",)),
    ("T1", "20+", ("20-30", "30+")),
    ("T2+", "10-20", ("10-20",)),
    ("T2+", "20-30", ("20-30",)),
    ("T2+", "30+", ("30+",)),
)
_MILESTONE_KEYS: tuple[str, ...] = (
    "first_t2_fac",
    "first_t2_mex",
    "first_fus",
    "first_afus",
    "first_gantry_fin",
    "first_com_lost",
)


@dataclass(frozen=True, kw_only=True)
class _ReplayRecord:
    replay_id: str
    stem: Path
    map_name: str
    last_frame: int
    resource_frames: int
    teams_raw: tuple[Mapping[str, Any], ...]


def generate_human_reference(
    *,
    state_dir: Path,
    data_dir: Path,
    replay_ids: Sequence[str] | None = None,
    game_version: str = DEFAULT_GAME_VERSION,
    map_list_file: Path | None = None,
) -> dict[str, Any]:
    """Run the diagnose SQL pipeline across 60 human 8v8 replays and aggregate reference bands."""
    map_list = _load_map_list(data_dir, map_list_file)
    if not map_list:
        raise ValueError(f"{data_dir}: map list metadata not found; run `reason8 maps fetch`")

    unit_meta = diagnose_sql.build_unit_meta(evaluation_unit_defs(data_dir, game_version))
    records = (
        _load_pinned_replays(state_dir, replay_ids)
        if replay_ids is not None
        else _select_replays(state_dir)
    )
    if not records:
        raise ValueError(f"{state_dir}: no matching 8v8 human replays found")

    analyzed: list[dict[str, Any]] = []
    cadence_counts: Counter[int] = Counter()
    with views_sql.temporary_database(threads=2, memory_limit="2GB") as connection:
        views_sql.table_of(connection, "unit_meta", unit_meta)
        for record in records:
            cadence_counts[record.resource_frames] += 1
            teams_info, seats_by_role = _infer_replay_roles(connection, record, map_list)
            state_metrics = diagnose_sql.analyze_state_tables(
                connection,
                record.stem,
                teams_info=teams_info,
                last_frame=record.last_frame,
                our_ally=None,
            )
            analyzed.append(
                {
                    "replay_id": record.replay_id,
                    "map": record.map_name,
                    "ally_teams": sorted({int(entry["ally_team"]) for entry in teams_info}),
                    "seats_by_role": seats_by_role,
                    **state_metrics,
                }
            )

    ordered_ids = sorted(record.replay_id for record in records)
    map_counts = Counter(record.map_name for record in records)
    date_strings = [replay_id[:10] for replay_id in ordered_ids]
    cadence_frames = cadence_counts.most_common(1)[0][0]
    sql_files = list(diagnose_sql.HUMAN_REFERENCE_SQL_FILES)

    return {
        "provenance": {
            "calculation_version": diagnose_sql.CALCULATION_VERSION,
            "description": (
                f"Reference percentiles from {len(records)} complete 8v8 human replays "
                f"({2 * len(records)} team-sides, {REPLAYS_PER_MAP} per map, at least "
                f"{MIN_DURATION_MINUTES} minutes long) computed with the exact diagnose "
                "SQL pipeline."
            ),
            "game_version": game_version,
            "selection_method": (
                "Newest complete non-AI 8v8 replays in state-v8 lasting at least 25 minutes "
                "with events and team_stats tables, scanned by date directory descending and "
                "filename ascending, taking the first 20 per target map."
            ),
            "games": len(records),
            "sides": 2 * len(records),
            "maps": dict(sorted(map_counts.items())),
            "replay_date_range": f"{min(date_strings)} to {max(date_strings)}",
            "replays_sha256": hashlib.sha256("\n".join(ordered_ids).encode("utf-8")).hexdigest(),
            "replay_ids": ordered_ids,
            "sql_queries": sql_files,
            "sql_sha256": diagnose_sql.sql_files_sha256(sql_files),
            "resource_cadence_frames": cadence_frames,
            "resource_cadence_verified_games": {
                str(cadence): count for cadence, count in sorted(cadence_counts.items())
            },
            "stall_predicate": (
                "metal_storage > 0 and metal < 0.02 * metal_storage and metal_pull > "
                "metal_income (and equivalent for energy), excluding NULL and "
                "non-positive-storage samples"
            ),
            "fighting_units": (
                "armed mobile combat units including armed scouts (e.g. Flea, Rover, Drone); "
                "excludes commanders, mobile builders, unarmed transports, mobile radar/jammers, "
                "spies, interceptor-only antinukes, and unarmed scout planes"
            ),
            "commander_losses_predicate": (
                "finished non-reclaimed commanders destroyed in combat (opposing attacker with "
                "non-negative or crash weapon, or unnamed destroyer with weapon >= 0 or crash "
                "-8); excludes self-destructs (-10), Lua removals (-21), and same-ally kills"
            ),
            "generated_date": date.today().isoformat(),
            "units": {
                "standing_metal_k": (
                    "thousands of metal cost of finished units per 8-player team-side"
                ),
                "fighting_army_share_pct": (
                    "percentage of total standing metal in armed mobile fighting units"
                ),
                "metal_produced_k": "thousands of cumulative metal produced per 8-player team-side",
                "metal_overflow_pct": "percentage of produced metal lost to overflow",
                "stall_pct": (
                    "percentage of 1-second (30-frame) available resource samples stalling "
                    "on metal or energy"
                ),
                "build_power_per_metal_s": (
                    "workerTime of standing units that can build or assist (factories and "
                    "resurrection units excluded) divided by per-frame mean side metal "
                    "income/s within +/- 30 s"
                ),
                "empty_factory_pct": (
                    "percentage of standing factory-minutes with zero units under construction"
                ),
                "milestones_min": (
                    "game minutes from match start (linearly interpolated P10/P50/P90)"
                ),
                "reached_pct": (
                    f"percentage of {2 * len(records)} human team-sides reaching the milestone"
                ),
                "extractors": "standing metal extractor count per role group at 20:00",
                "commanders_lost_per_seat_per_game": (
                    "finished non-reclaimed commanders destroyed in combat per participating "
                    "seat per game"
                ),
            },
        },
        "standing_metal_k": _aggregate_standing(analyzed),
        "economy_and_factories": _aggregate_economy(analyzed),
        "milestones_min": _aggregate_milestones(analyzed),
        "roles_by_map": _aggregate_roles(analyzed),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate human_reference.json from replays.")
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=paths.data_dir() / "state-v8",
        help="directory containing date=YYYY-MM-DD state-v8 replay parquets",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=paths.data_dir() / "bar",
        help="installed BAR content directory",
    )
    parser.add_argument(
        "--map-list",
        type=Path,
        help="optional explicit path to pinned map_list-*.yaml",
    )
    parser.add_argument(
        "--replay-ids-from",
        type=Path,
        default=None,
        help=(
            "existing JSON file supplying pinned provenance.replay_ids (defaults to "
            "human_reference.json unless --select-fresh is passed)"
        ),
    )
    parser.add_argument(
        "--select-fresh",
        action="store_true",
        help="re-select the newest 20 replays per map instead of reusing pinned replay_ids",
    )
    parser.add_argument(
        "--game-version",
        type=str,
        default=DEFAULT_GAME_VERSION,
        help="BAR game version whose unitDefs define unit costs and categories",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="output path for human_reference.json",
    )
    args = parser.parse_args(argv)

    pinned_ids: list[str] | None = None
    if not args.select_fresh:
        replay_ids_path = (
            args.replay_ids_from if args.replay_ids_from is not None else DEFAULT_OUTPUT_PATH
        )
        if not replay_ids_path.is_file():
            raise SystemExit(
                f"{replay_ids_path}: pinned replay-ids file not found "
                "(pass --select-fresh to select replays from scratch)"
            )
        existing = json.loads(replay_ids_path.read_text(encoding="utf-8"))
        pinned_ids = list(existing["provenance"]["replay_ids"])

    reference = generate_human_reference(
        state_dir=args.state_dir,
        data_dir=args.data_dir,
        replay_ids=pinned_ids,
        game_version=args.game_version,
        map_list_file=args.map_list,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reference, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


# --- Private helpers: Replay discovery and role inference


def _load_map_list(data_dir: Path, explicit_path: Path | None) -> dict[str, game_maps.MapMetadata]:
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise ValueError(f"{explicit_path}: map list file not found")
        try:
            loaded = game_maps.load_map_list(explicit_path)
        except OSError as error:
            raise ValueError(f"{explicit_path}: cannot read map list: {error}") from error
        if not loaded:
            raise ValueError(f"{explicit_path}: map list file is empty or invalid")
        return loaded

    resolved = data_dir.resolve()
    candidates: list[Path | None] = [
        None,
        game_maps.map_list_path(resolved.parent / game_maps.DIRECTORY),
        game_maps.map_list_path(resolved / game_maps.DIRECTORY),
    ]
    for candidate in candidates:
        try:
            loaded = game_maps.load_map_list(candidate)
        except OSError:
            continue
        if loaded:
            return loaded
    return {}


def _load_pinned_replays(state_dir: Path, replay_ids: Sequence[str]) -> list[_ReplayRecord]:
    records: list[_ReplayRecord] = []
    for replay_id in sorted(replay_ids):
        stem = state_dir / f"date={replay_id[:10]}" / replay_id
        game_path = Path(f"{stem}.game.parquet")
        if not game_path.is_file():
            raise ValueError(f"{game_path}: pinned human replay not found")
        records.append(_read_replay_record(stem, game_path))
    return records


def _select_replays(state_dir: Path) -> list[_ReplayRecord]:
    min_frames = MIN_DURATION_MINUTES * diagnose_sql.FRAMES_PER_MINUTE
    picked: dict[str, list[_ReplayRecord]] = {map_name: [] for map_name in TARGET_MAPS}
    for date_dir in sorted(state_dir.glob("date=*"), reverse=True):
        if all(len(items) >= REPLAYS_PER_MAP for items in picked.values()):
            break
        for game_path in sorted(date_dir.glob("*.game.parquet")):
            matched_map = next(
                (
                    map_name
                    for map_name in TARGET_MAPS
                    if map_name in game_path.name and len(picked[map_name]) < REPLAYS_PER_MAP
                ),
                None,
            )
            if matched_map is None:
                continue
            stem = Path(str(game_path).removesuffix(".game.parquet"))
            if not (
                Path(f"{stem}.events.parquet").is_file()
                and Path(f"{stem}.team_stats.parquet").is_file()
            ):
                continue
            record = _read_replay_record(stem, game_path, require_complete_8v8=True)
            if record is None or record.last_frame < min_frames:
                continue
            picked[matched_map].append(record)
    return [record for map_name in TARGET_MAPS for record in picked[map_name]]


def _read_replay_record(
    stem: Path, game_path: Path, *, require_complete_8v8: bool = False
) -> _ReplayRecord | None:
    row = pl.read_parquet(
        game_path,
        columns=["map", "last_frame", "complete", "teams", "resource_frames"],
    ).row(0, named=True)
    non_gaia = tuple(team for team in row["teams"] if not team["gaia"])
    if require_complete_8v8:
        ally_counts = Counter(int(team["ally_team"]) for team in non_gaia)
        if (
            not row["complete"]
            or len(non_gaia) != 16
            or any(team["ai"] for team in non_gaia)
            or sorted(ally_counts.values()) != [8, 8]
        ):
            return None
    return _ReplayRecord(
        replay_id=stem.name,
        stem=stem,
        map_name=str(row["map"]),
        last_frame=int(row["last_frame"]),
        resource_frames=int(row["resource_frames"] or 30),
        teams_raw=non_gaia,
    )


def _infer_replay_roles(
    connection: duckdb.DuckDBPyConnection,
    record: _ReplayRecord,
    map_list: Mapping[str, game_maps.MapMetadata],
) -> tuple[list[dict[str, Any]], dict[int, dict[str, int]]]:
    map_meta = map_list.get(record.map_name)
    layout = (
        map_meta.start_positions.layout_for(2, 8) if map_meta and map_meta.start_positions else None
    )
    radii = game_positions.spot_radii(layout) if layout is not None else {}
    team_to_ally = {int(team["team"]): int(team["ally_team"]) for team in record.teams_raw}

    starts_query = (
        "select e.team, e.x, e.z "
        "from read_parquet(?) as e "
        "join unit_meta as u on u.unit_def = e.unit_def::varchar "
        "where e.kind = 'created' and e.frame <= 300 and u.category = 'commander'"
    )
    ally_starts: dict[int, list[tuple[float, float]]] = defaultdict(list)
    team_position: dict[int, tuple[float, float]] = {}
    for team_id, x, z in connection.execute(
        starts_query, [f"{record.stem}.events.parquet"]
    ).fetchall():
        team_int = int(team_id)
        if team_int in team_to_ally and team_int not in team_position:
            point = (float(x), float(z))
            team_position[team_int] = point
            ally_starts[team_to_ally[team_int]].append(point)

    role_of_team: dict[int, str] = {}
    if layout is not None and len(ally_starts) == 2:
        side_indices = game_positions.team_sides(layout, ally_starts)
        for team_int, point in team_position.items():
            side_index = side_indices.get(team_to_ally[team_int])
            if side_index is None:
                continue
            spawn = game_positions.position_of(layout, side_index, point, radii)
            role_of_team[team_int] = (spawn.role or "front").lower()

    teams_info: list[dict[str, Any]] = []
    seats_by_role: dict[int, Counter[str]] = defaultdict(Counter)
    for team in record.teams_raw:
        team_int = int(team["team"])
        ally_int = int(team["ally_team"])
        role_name = role_of_team.get(team_int, "front")
        teams_info.append({"team": team_int, "ally_team": ally_int, "role": role_name})
        seats_by_role[ally_int][role_name] += 1
    return teams_info, {ally: dict(counts) for ally, counts in seats_by_role.items()}


# --- Private helpers: Aggregation across 120 human team-sides


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    return {
        "mean": round(statistics.fmean(values), 1),
        "p25": round(_percentile(values, 0.25), 1),
        "p50": round(_percentile(values, 0.50), 1),
        "p75": round(_percentile(values, 0.75), 1),
        "n_sides": len(values),
    }


def _aggregate_standing(analyzed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    standing_out: dict[str, Any] = {}
    for minute in diagnose_sql.CHECKPOINT_MINUTES:
        minute_key = str(minute)
        samples: dict[str, list[float]] = defaultdict(list)
        for game in analyzed:
            for ally_team in game["ally_teams"]:
                snapshot = game["standing_by_side"].get(minute_key, {}).get(ally_team)
                if snapshot is None:
                    continue
                categories = snapshot["categories"]
                counts = snapshot["counts"]
                land_k = categories.get("fighting_land", 0.0) / METAL_PER_K
                air_k = categories.get("fighting_air", 0.0) / METAL_PER_K
                sea_k = categories.get("fighting_sea", 0.0) / METAL_PER_K
                army_k = land_k + air_k + sea_k
                total_k = sum(categories.values()) / METAL_PER_K
                samples["total"].append(total_k)
                samples["fighting_army"].append(army_k)
                samples["fighting_army_share_pct"].append(
                    100.0 * army_k / total_k if total_k > 0.0 else 0.0
                )
                samples["fighting_land"].append(land_k)
                samples["fighting_air"].append(air_k)
                samples["fighting_sea"].append(sea_k)
                samples["economy"].append(categories.get("economy", 0.0) / METAL_PER_K)
                samples["build_con"].append(categories.get("build_con", 0.0) / METAL_PER_K)
                samples["build_turret"].append(categories.get("build_turret", 0.0) / METAL_PER_K)
                samples["factory_t1"].append(categories.get("factory_t1", 0.0) / METAL_PER_K)
                samples["factory_t2plus"].append(
                    categories.get("factory_t2plus", 0.0) / METAL_PER_K
                )
                samples["factory_t1_count"].append(float(counts.get("factory_t1", 0)))
                samples["factory_t2plus_count"].append(float(counts.get("factory_t2plus", 0)))
                samples["defense"].append(categories.get("defense", 0.0) / METAL_PER_K)
                samples["commander_and_utility"].append(
                    (categories.get("commander", 0.0) + categories.get("utility", 0.0))
                    / METAL_PER_K
                )
                income = snapshot.get("side_metal_income")
                if income is not None and income > 0.0:
                    samples["build_power_per_metal_s"].append(snapshot["builder_bp"] / income)

        standing_out[minute_key] = {
            "n_sides": len(samples["total"]),
            "total_mean": round(statistics.fmean(samples["total"]), 1),
            "fighting_army": _distribution(samples["fighting_army"]),
            "fighting_army_share_pct": _distribution(samples["fighting_army_share_pct"]),
            "fighting_land_mean": round(statistics.fmean(samples["fighting_land"]), 1),
            "fighting_air_mean": round(statistics.fmean(samples["fighting_air"]), 1),
            "fighting_sea_mean": round(statistics.fmean(samples["fighting_sea"]), 1),
            "economy_mean": round(statistics.fmean(samples["economy"]), 1),
            "build_con_mean": round(statistics.fmean(samples["build_con"]), 1),
            "build_turret": _distribution(samples["build_turret"]),
            "factory_t1_mean": round(statistics.fmean(samples["factory_t1"]), 1),
            "factory_t2plus_mean": round(statistics.fmean(samples["factory_t2plus"]), 1),
            "factory_t1_count_mean": round(statistics.fmean(samples["factory_t1_count"]), 1),
            "factory_t2plus_count_mean": round(
                statistics.fmean(samples["factory_t2plus_count"]), 1
            ),
            "defense_mean": round(statistics.fmean(samples["defense"]), 1),
            "commander_and_utility_mean": round(
                statistics.fmean(samples["commander_and_utility"]), 1
            ),
            "build_power_per_metal_s": _distribution(samples["build_power_per_metal_s"]),
        }
    return standing_out


def _aggregate_economy(analyzed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    metal_20: list[float] = []
    metal_30: list[float] = []
    overflow_percents: list[float] = []
    metal_stall_percents: list[float] = []
    energy_stall_percents: list[float] = []
    build_power_20: list[float] = []
    build_power_30: list[float] = []
    pre_gantry_standing = 0
    pre_gantry_busy = 0

    for game in analyzed:
        for ally_team in game["ally_teams"]:
            stats_20 = game["team_stats"].get("20", {}).get(ally_team)
            if stats_20:
                metal_20.append(stats_20["metal_produced"] / METAL_PER_K)
            stats_30 = game["team_stats"].get("30", {}).get(ally_team)
            if stats_30:
                metal_30.append(stats_30["metal_produced"] / METAL_PER_K)
            stats_end = game["team_stats"].get("end", {}).get(ally_team)
            if stats_end and stats_end["metal_produced"] > 0.0:
                overflow_percents.append(
                    100.0 * stats_end["metal_excess"] / stats_end["metal_produced"]
                )
            stalls = game["resource_stalls"].get(ally_team, {}).get("10-20")
            if stalls:
                if stalls["metal_stall"] is not None:
                    metal_stall_percents.append(100.0 * stalls["metal_stall"])
                if stalls["energy_stall"] is not None:
                    energy_stall_percents.append(100.0 * stalls["energy_stall"])
            for minute_key, bucket in (("20", build_power_20), ("30", build_power_30)):
                snap = game["standing_by_side"].get(minute_key, {}).get(ally_team)
                if snap and snap.get("side_metal_income") and snap["side_metal_income"] > 0.0:
                    bucket.append(snap["builder_bp"] / snap["side_metal_income"])
            pre_gantry = game["tier2_factory_pre_gantry_20_30"].get(ally_team)
            if pre_gantry is not None:
                pre_gantry_standing += int(pre_gantry["standing_frames"])
                pre_gantry_busy += int(pre_gantry["busy_frames"])

    empty_factory_pct: dict[str, dict[str, float | None]] = {"T1": {}, "T2+": {}}
    for tier, window_label, source_windows in _FACTORY_WINDOWS:
        standing_frames = 0
        busy_frames = 0
        for game in analyzed:
            for ally_team in game["ally_teams"]:
                tier_util = game["factory_utilization"].get(ally_team, {}).get(tier, {})
                for source_window in source_windows:
                    entry = tier_util.get(source_window)
                    if entry is None:
                        continue
                    standing_frames += int(entry["standing_frames"])
                    busy_frames += int(entry["busy_frames"])
        empty_factory_pct[tier][window_label] = (
            round(100.0 * (standing_frames - busy_frames) / standing_frames, 1)
            if standing_frames > 0
            else None
        )

    pre_gantry_empty_pct = (
        round(100.0 * (pre_gantry_standing - pre_gantry_busy) / pre_gantry_standing, 1)
        if pre_gantry_standing > 0
        else None
    )
    return {
        "metal_produced_20m_k": _distribution(metal_20),
        "metal_produced_30m_k": _distribution(metal_30),
        "metal_overflow_pct": round(statistics.fmean(overflow_percents), 1),
        "metal_overflow_n_sides": len(overflow_percents),
        "metal_stall_10_20m_pct": round(statistics.fmean(metal_stall_percents), 1),
        "metal_stall_10_20m_n_sides": len(metal_stall_percents),
        "energy_stall_10_20m_pct": round(statistics.fmean(energy_stall_percents), 1),
        "energy_stall_10_20m_n_sides": len(energy_stall_percents),
        "build_power_per_metal_s_20m": _distribution(build_power_20),
        "build_power_per_metal_s_30m": _distribution(build_power_30),
        "empty_factory_pct": empty_factory_pct,
        "empty_t2plus_20_30m_pre_gantry_pct": pre_gantry_empty_pct,
    }


def _aggregate_milestones(analyzed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total_sides = sum(len(game["ally_teams"]) for game in analyzed)
    milestones_out: dict[str, Any] = {}
    for milestone_key in _MILESTONE_KEYS:
        reached_minutes: list[float] = []
        for game in analyzed:
            for ally_team in game["ally_teams"]:
                if milestone_key == "first_com_lost":
                    frames = game["commander_loss_frames"].get(ally_team, [])
                    frame = min(frames) if frames else None
                else:
                    frame = game["milestones"].get(ally_team, {}).get(milestone_key)
                if frame is not None:
                    reached_minutes.append(frame / diagnose_sql.FRAMES_PER_MINUTE)
        milestones_out[milestone_key] = {
            "p10": round(_percentile(reached_minutes, 0.10), 1) if reached_minutes else None,
            "p50": round(_percentile(reached_minutes, 0.50), 1) if reached_minutes else None,
            "p90": round(_percentile(reached_minutes, 0.90), 1) if reached_minutes else None,
            "reached_sides": len(reached_minutes),
            "total_sides": total_sides,
            "reached_pct": round(100.0 * len(reached_minutes) / total_sides, 1),
        }
    return milestones_out


def _aggregate_roles(analyzed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    games_by_map: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for game in analyzed:
        games_by_map[game["map"]].append(game)

    roles_out: dict[str, Any] = {}
    for map_name in sorted(games_by_map):
        subset = games_by_map[map_name]
        role_names: set[str] = set()
        for game in subset:
            for ally_team in game["ally_teams"]:
                role_names.update(game["seats_by_role"].get(ally_team, {}).keys())

        map_roles: dict[str, Any] = {}
        for role_name in sorted(role_names):
            army_20: list[float] = []
            army_30: list[float] = []
            extractors_20: list[float] = []
            turret_20: list[float] = []
            turret_30: list[float] = []
            t2_standing = 0
            t2_busy = 0
            commanders_lost = 0
            seat_sides = 0
            side_count = 0

            for game in subset:
                for ally_team in game["ally_teams"]:
                    side_count += 1
                    seat_sides += int(game["seats_by_role"].get(ally_team, {}).get(role_name, 0))
                    standing_20 = (
                        game["standing_by_role"].get("20", {}).get(ally_team, {}).get(role_name)
                    )
                    if standing_20 is not None:
                        army_20.append(standing_20["fighting"] / METAL_PER_K)
                        extractors_20.append(standing_20["extractors"])
                        turret_20.append(standing_20["turret"] / METAL_PER_K)
                    standing_30 = (
                        game["standing_by_role"].get("30", {}).get(ally_team, {}).get(role_name)
                    )
                    if standing_30 is not None:
                        army_30.append(standing_30["fighting"] / METAL_PER_K)
                        turret_30.append(standing_30["turret"] / METAL_PER_K)
                    factory_entry = game["tier2_factory_by_role"].get(ally_team, {}).get(role_name)
                    if factory_entry is not None:
                        t2_standing += int(factory_entry["standing_frames"])
                        t2_busy += int(factory_entry["busy_frames"])
                    commanders_lost += int(
                        game["commander_losses_by_role"].get(ally_team, {}).get(role_name, 0)
                    )

            map_roles[role_name] = {
                "n_sides_20m": len(army_20),
                "n_sides_30m": len(army_30),
                "seats_per_side": round(seat_sides / side_count, 1) if side_count else 0.0,
                "fighting_army_20m_k": round(statistics.fmean(army_20), 1) if army_20 else None,
                "fighting_army_30m_k": round(statistics.fmean(army_30), 1) if army_30 else None,
                "extractors_20m": (
                    round(statistics.fmean(extractors_20), 1) if extractors_20 else None
                ),
                "empty_t2plus_factory_pct": (
                    round(100.0 * (t2_standing - t2_busy) / t2_standing, 1)
                    if t2_standing > 0
                    else None
                ),
                "turret_metal_20m_k": round(statistics.fmean(turret_20), 1) if turret_20 else None,
                "turret_metal_30m_k": round(statistics.fmean(turret_30), 1) if turret_30 else None,
                "commanders_lost_per_side": round(commanders_lost / side_count, 2),
                "commanders_lost_per_seat_per_game": (
                    round(commanders_lost / seat_sides, 2) if seat_sides > 0 else None
                ),
            }
        roles_out[map_name] = map_roles
    return roles_out


if __name__ == "__main__":
    raise SystemExit(main())
