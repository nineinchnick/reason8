"""Cross-game aggregation and matched-start comparisons for eval diagnose."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from reason8.evaluation import report
from reason8.evaluation.diagnose_flags import MILESTONE_DEADLINE_FRAMES
from reason8.evaluation.diagnose_sql import (
    CHECKPOINT_MINUTES,
    FIGHT_BUCKETS,
    FIGHT_DOMAINS,
    FRAMES_PER_MINUTE,
    MILESTONE_SPECS,
)

METAL_PER_K = 1000.0

_FACTORY_UTILIZATION_WINDOWS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("T1", "0-10", ("0-10",)),
    ("T1", "10-20", ("10-20",)),
    ("T1", "20+", ("20-30", "30+")),
    ("T2+", "10-20", ("10-20",)),
    ("T2+", "20-30", ("20-30",)),
    ("T2+", "30+", ("30+",)),
)


def aggregate_arm(
    analyzed: Sequence[Mapping[str, Any]],
    *,
    label: str,
    role_lookup_missing: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate per-game state metrics into six diagnostic sections and raw floats."""
    maps = Counter(game["map"] for game in analyzed)
    factions = Counter(game["faction"] for game in analyzed)
    opponents = {game["opponent"] for game in analyzed}
    if len(opponents) != 1:
        raise ValueError(f"{label}: mixed opponents across games: {sorted(opponents)}")
    opponent_name = next(iter(opponents))

    standing_ours, standing_ours_raw = _aggregate_standing(analyzed, side="ours")
    standing_opponent, _ = _aggregate_standing(analyzed, side="opponent")
    economy_ours, economy_ours_raw = _aggregate_economy_and_factories(analyzed, side="ours")
    economy_opponent, _ = _aggregate_economy_and_factories(analyzed, side="opponent")
    milestones_ours, milestones_ours_raw = _aggregate_milestones(analyzed, side="ours")
    milestones_opponent, _ = _aggregate_milestones(analyzed, side="opponent")
    roles_ours, roles_ours_raw = _aggregate_roles(analyzed, side="ours")
    roles_opponent, _ = _aggregate_roles(analyzed, side="opponent")
    fights_summary, fights_raw = _aggregate_fights(analyzed)

    coverage = {
        "games_total": len(analyzed),
        "reached_10m": sum(
            1 for game in analyzed if game["duration_frames"] >= 10 * FRAMES_PER_MINUTE
        ),
        "reached_20m": sum(
            1 for game in analyzed if game["duration_frames"] >= 20 * FRAMES_PER_MINUTE
        ),
        "reached_30m": sum(
            1 for game in analyzed if game["duration_frames"] >= 30 * FRAMES_PER_MINUTE
        ),
        "team_stats_games": sum(1 for game in analyzed if game["has_team_stats"]),
        "metal_produced_20m_games": economy_ours["metal_produced_20m_games"],
        "metal_produced_30m_games": economy_ours["metal_produced_30m_games"],
        "metal_overflow_games": economy_ours["metal_overflow_games"],
        "resources_games": sum(1 for game in analyzed if game["has_resources"]),
        "metal_stall_10_20m_games": economy_ours["metal_stall_10_20m_games"],
        "energy_stall_10_20m_games": economy_ours["energy_stall_10_20m_games"],
        "bp_per_metal_s_20m_games": economy_ours["bp_per_metal_s_20m_games"],
        "bp_per_metal_s_30m_games": economy_ours["bp_per_metal_s_30m_games"],
        "fights_games": fights_summary["observed_games"],
        "unit_damage_games": sum(
            1 for game in analyzed if game["fights"] is not None and game["has_unit_damage"]
        ),
        "missing_enemy_snapshot_episodes": fights_summary["missing_enemy_snapshot_episodes"],
        "arrival_observed_episodes": fights_summary["arrival_observed_episodes"],
        "missing_arrival_episodes": fights_summary["missing_arrival_episodes"],
        "general_push_games": sum(1 for game in analyzed if game["has_push_telemetry"]),
        "general_push_corrupt_games": sum(1 for game in analyzed if game["push_telemetry_corrupt"]),
        "role_lookup_missing": role_lookup_missing,
    }

    summary = {
        "label": label,
        "games": len(analyzed),
        "opponent": opponent_name,
        "maps": dict(sorted(maps.items())),
        "factions": dict(sorted(factions.items())),
        "max_duration_min": round(
            max(game["duration_frames"] for game in analyzed) / FRAMES_PER_MINUTE, 1
        ),
        "coverage": coverage,
        "match_results": _aggregate_match_results(analyzed),
        "standing_metal_k": {"ours": standing_ours, "opponent": standing_opponent},
        "economy_and_factories": {"ours": economy_ours, "opponent": economy_opponent},
        "milestones_min": {
            "ours": milestones_ours,
            "opponent": milestones_opponent,
            "push_telemetry_games": coverage["general_push_games"],
            "push_telemetry_corrupt_games": coverage["general_push_corrupt_games"],
        },
        "roles_by_map": {"ours": roles_ours, "opponent": roles_opponent},
        "fights": fights_summary,
    }
    raw_metrics = {
        "standing_metal_k": {"ours": standing_ours_raw},
        "economy_and_factories": {"ours": economy_ours_raw},
        "milestones_min": {"ours": milestones_ours_raw},
        "roles_by_map": {"ours": roles_ours_raw},
        "fights": fights_raw,
    }
    return summary, raw_metrics


def compute_matched_comparisons(
    candidate_by_key: Mapping[Any, Mapping[str, Any]],
    baseline_by_key: Mapping[Any, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute relative checkpoint means over the exact intersection of matched starts
    where both candidate and baseline reached the checkpoint."""
    common_keys = [key for key in candidate_by_key if key in baseline_by_key]
    standing_public, standing_raw = _compute_matched_standing(
        common_keys, candidate_by_key, baseline_by_key
    )
    roles_public, roles_raw = _compute_matched_roles_20m(
        common_keys, candidate_by_key, baseline_by_key
    )
    return (
        {"standing": standing_public, "roles_20m": roles_public},
        {"standing": standing_raw, "roles_20m": roles_raw},
    )


def censored_median_frames(reached_frames: Sequence[int], missed_count: int) -> float | None:
    """Median frame over eligible games, treating eligible misses as +infinity.

    Returns None when half or more eligible games missed the milestone.
    """
    total_eligible = len(reached_frames) + missed_count
    if total_eligible == 0:
        return None
    ordered_frames: list[float] = (
        sorted(float(frame) for frame in reached_frames) + [math.inf] * missed_count
    )
    midpoint = total_eligible // 2
    if total_eligible % 2 == 1:
        median_frame = ordered_frames[midpoint]
        return None if math.isinf(median_frame) else median_frame
    lower_frame = ordered_frames[midpoint - 1]
    upper_frame = ordered_frames[midpoint]
    if math.isinf(lower_frame) or math.isinf(upper_frame):
        return None
    return 0.5 * (lower_frame + upper_frame)


# --- Private helpers: Matched-start comparisons


def _compute_matched_standing(
    common_keys: Sequence[Any],
    candidate_by_key: Mapping[Any, Mapping[str, Any]],
    baseline_by_key: Mapping[Any, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    standing_public: dict[str, dict[str, Any]] = {}
    standing_raw: dict[str, dict[str, Any]] = {}
    for minute in CHECKPOINT_MINUTES:
        minute_key = str(minute)
        candidate_reached = 0
        baseline_reached = 0
        candidate_values: list[float] = []
        baseline_values: list[float] = []
        for key in common_keys:
            candidate_game = candidate_by_key[key]
            baseline_game = baseline_by_key[key]
            candidate_snapshot = (
                candidate_game["standing_by_side"]
                .get(minute_key, {})
                .get(candidate_game["our_ally"])
            )
            baseline_snapshot = (
                baseline_game["standing_by_side"].get(minute_key, {}).get(baseline_game["our_ally"])
            )
            if candidate_snapshot is not None:
                candidate_reached += 1
            if baseline_snapshot is not None:
                baseline_reached += 1
            if candidate_snapshot is None or baseline_snapshot is None:
                continue
            candidate_values.append(
                _fighting_army_k_from_categories(candidate_snapshot["categories"])
            )
            baseline_values.append(
                _fighting_army_k_from_categories(baseline_snapshot["categories"])
            )

        candidate_mean = _mean_or_none(candidate_values)
        baseline_mean = _mean_or_none(baseline_values)
        shared_counts = {
            "matched_games": len(candidate_values),
            "candidate_reached": candidate_reached,
            "baseline_reached": baseline_reached,
        }
        standing_public[minute_key] = {
            **shared_counts,
            "candidate_fighting_army_k": _round_or_none(candidate_mean),
            "baseline_fighting_army_k": _round_or_none(baseline_mean),
        }
        standing_raw[minute_key] = {
            **shared_counts,
            "candidate_fighting_army_k": candidate_mean,
            "baseline_fighting_army_k": baseline_mean,
        }
    return standing_public, standing_raw


def _compute_matched_roles_20m(
    common_keys: Sequence[Any],
    candidate_by_key: Mapping[Any, Mapping[str, Any]],
    baseline_by_key: Mapping[Any, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, dict[str, Any]]]]:
    keys_by_map: dict[str, list[Any]] = defaultdict(list)
    for key in common_keys:
        keys_by_map[candidate_by_key[key]["map"]].append(key)

    roles_public: dict[str, dict[str, dict[str, Any]]] = {}
    roles_raw: dict[str, dict[str, dict[str, Any]]] = {}
    for map_name in sorted(keys_by_map):
        map_keys = keys_by_map[map_name]
        roles_seen: set[str] = set()
        for key in map_keys:
            candidate_game = candidate_by_key[key]
            roles_seen.update(
                candidate_game["standing_by_role"]
                .get("20", {})
                .get(candidate_game["our_ally"], {})
                .keys()
            )
        roles_public[map_name] = {}
        roles_raw[map_name] = {}
        for role_name in sorted(roles_seen):
            candidate_reached = 0
            candidate_values: list[float] = []
            baseline_values: list[float] = []
            for key in map_keys:
                candidate_game = candidate_by_key[key]
                baseline_game = baseline_by_key[key]
                candidate_role = (
                    candidate_game["standing_by_role"]
                    .get("20", {})
                    .get(candidate_game["our_ally"], {})
                    .get(role_name)
                )
                baseline_role = (
                    baseline_game["standing_by_role"]
                    .get("20", {})
                    .get(baseline_game["our_ally"], {})
                    .get(role_name)
                )
                if candidate_role is not None:
                    candidate_reached += 1
                if candidate_role is None or baseline_role is None:
                    continue
                candidate_values.append(candidate_role["fighting"] / METAL_PER_K)
                baseline_values.append(baseline_role["fighting"] / METAL_PER_K)

            candidate_mean = _mean_or_none(candidate_values)
            baseline_mean = _mean_or_none(baseline_values)
            shared_counts = {
                "matched_games": len(candidate_values),
                "candidate_reached": candidate_reached,
            }
            roles_public[map_name][role_name] = {
                **shared_counts,
                "candidate_fighting_army_20m_k": _round_or_none(candidate_mean),
                "baseline_fighting_army_20m_k": _round_or_none(baseline_mean),
            }
            roles_raw[map_name][role_name] = {
                **shared_counts,
                "candidate_fighting_army_20m_k": candidate_mean,
                "baseline_fighting_army_20m_k": baseline_mean,
            }
    return roles_public, roles_raw


# --- Private helpers: Aggregation across games


def _side_ally_team(game: Mapping[str, Any], side: str) -> int:
    return int(game["our_ally"] if side == "ours" else game["opponent_ally"])


def _fighting_army_k_from_categories(categories: Mapping[str, float]) -> float:
    return (
        categories.get("fighting_land", 0.0)
        + categories.get("fighting_air", 0.0)
        + categories.get("fighting_sea", 0.0)
    ) / METAL_PER_K


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered_values = sorted(values)
    position = (len(ordered_values) - 1) * quantile
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered_values) - 1)
    fraction = position - lower_index
    return (
        ordered_values[lower_index]
        + (ordered_values[upper_index] - ordered_values[lower_index]) * fraction
    )


def _mean_or_none(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _round_or_none(value: float | None, ndigits: int = 1) -> float | None:
    return round(value, ndigits) if value is not None else None


def _round_mean(values: Sequence[float], ndigits: int = 1) -> float | None:
    return _round_or_none(_mean_or_none(values), ndigits)


def _aggregate_match_results(analyzed: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = {"Overall": list(analyzed)}
    for map_name in sorted({game["map"] for game in analyzed}):
        groups[f"Map: {map_name}"] = [game for game in analyzed if game["map"] == map_name]
    for faction in sorted({game["faction"] for game in analyzed}):
        groups[f"Faction: {faction}"] = [game for game in analyzed if game["faction"] == faction]

    results_by_group: dict[str, dict[str, Any]] = {}
    for group_label, subset in groups.items():
        game_count = len(subset)
        wins = sum(1 for game in subset if game["winner_status"] == "win")
        draws = sum(1 for game in subset if game["winner_status"] == "draw")
        losses = game_count - wins - draws
        wilson_low, wilson_high = report.wilson_interval(wins, game_count)
        opponent_commanders_lost = sum(
            len(game["commander_loss_frames"].get(game["opponent_ally"], [])) for game in subset
        )
        own_commanders_lost = sum(
            len(game["commander_loss_frames"].get(game["our_ally"], [])) for game in subset
        )
        duration_minutes = [game["duration_frames"] / FRAMES_PER_MINUTE for game in subset]
        results_by_group[group_label] = {
            "games": game_count,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "win_rate_pct": round(100.0 * wins / game_count, 1) if game_count else 0.0,
            "wilson95_pct": (
                [round(100.0 * wilson_low, 1), round(100.0 * wilson_high, 1)]
                if game_count
                else [0.0, 0.0]
            ),
            "opponent_commanders_lost_per_game": (
                round(opponent_commanders_lost / game_count, 2) if game_count else 0.0
            ),
            "own_commanders_lost_per_game": (
                round(own_commanders_lost / game_count, 2) if game_count else 0.0
            ),
            "median_duration_min": (
                round(_percentile(duration_minutes, 0.50), 1) if duration_minutes else 0.0
            ),
        }
    return results_by_group


def _aggregate_standing(
    analyzed: Sequence[Mapping[str, Any]], *, side: str
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    standing_public: dict[str, dict[str, Any]] = {}
    standing_raw: dict[str, dict[str, Any]] = {}
    for minute in CHECKPOINT_MINUTES:
        minute_key = str(minute)
        metric_samples: dict[str, list[float]] = defaultdict(list)
        for game in analyzed:
            ally_team = _side_ally_team(game, side)
            snapshot = game["standing_by_side"].get(minute_key, {}).get(ally_team)
            if snapshot is None:
                continue
            categories = snapshot["categories"]
            counts = snapshot["counts"]
            fighting_land_k = categories.get("fighting_land", 0.0) / METAL_PER_K
            fighting_air_k = categories.get("fighting_air", 0.0) / METAL_PER_K
            fighting_sea_k = categories.get("fighting_sea", 0.0) / METAL_PER_K
            fighting_army_k = fighting_land_k + fighting_air_k + fighting_sea_k
            total_metal_k = sum(categories.values()) / METAL_PER_K
            metric_samples["total"].append(total_metal_k)
            metric_samples["fighting_army"].append(fighting_army_k)
            metric_samples["fighting_army_share_pct"].append(
                100.0 * fighting_army_k / total_metal_k if total_metal_k > 0.0 else 0.0
            )
            metric_samples["fighting_land"].append(fighting_land_k)
            metric_samples["fighting_air"].append(fighting_air_k)
            metric_samples["fighting_sea"].append(fighting_sea_k)
            metric_samples["economy"].append(categories.get("economy", 0.0) / METAL_PER_K)
            metric_samples["build_con"].append(categories.get("build_con", 0.0) / METAL_PER_K)
            metric_samples["build_turret"].append(categories.get("build_turret", 0.0) / METAL_PER_K)
            metric_samples["factory_t1"].append(categories.get("factory_t1", 0.0) / METAL_PER_K)
            metric_samples["factory_t2plus"].append(
                categories.get("factory_t2plus", 0.0) / METAL_PER_K
            )
            metric_samples["factory_t1_count"].append(float(counts.get("factory_t1", 0)))
            metric_samples["factory_t2plus_count"].append(float(counts.get("factory_t2plus", 0)))
            metric_samples["defense"].append(categories.get("defense", 0.0) / METAL_PER_K)
            metric_samples["commander_and_utility"].append(
                (categories.get("commander", 0.0) + categories.get("utility", 0.0)) / METAL_PER_K
            )
            metal_income = snapshot.get("side_metal_income")
            if metal_income is not None and metal_income > 0.0:
                metric_samples["bp_per_metal_s"].append(snapshot["builder_bp"] / metal_income)
        if not metric_samples["total"]:
            continue
        standing_public[minute_key] = {
            "games": len(metric_samples["total"]),
            "total_k": _round_mean(metric_samples["total"]),
            "fighting_army_k": _round_mean(metric_samples["fighting_army"]),
            "fighting_army_share_pct": _round_mean(metric_samples["fighting_army_share_pct"]),
            "fighting_land_k": _round_mean(metric_samples["fighting_land"]),
            "fighting_air_k": _round_mean(metric_samples["fighting_air"]),
            "fighting_sea_k": _round_mean(metric_samples["fighting_sea"]),
            "economy_k": _round_mean(metric_samples["economy"]),
            "build_con_k": _round_mean(metric_samples["build_con"]),
            "build_turret_k": _round_mean(metric_samples["build_turret"]),
            "factory_t1_k": _round_mean(metric_samples["factory_t1"]),
            "factory_t2plus_k": _round_mean(metric_samples["factory_t2plus"]),
            "factory_t1_count": _round_mean(metric_samples["factory_t1_count"]),
            "factory_t2plus_count": _round_mean(metric_samples["factory_t2plus_count"]),
            "defense_k": _round_mean(metric_samples["defense"]),
            "commander_and_utility_k": _round_mean(metric_samples["commander_and_utility"]),
            "build_power_per_metal_s": _round_mean(metric_samples["bp_per_metal_s"]),
            "build_power_per_metal_s_games": len(metric_samples["bp_per_metal_s"]),
        }
        standing_raw[minute_key] = {
            "games": len(metric_samples["total"]),
            "fighting_army_k": _mean_or_none(metric_samples["fighting_army"]),
            "fighting_army_share_pct": _mean_or_none(metric_samples["fighting_army_share_pct"]),
            "build_power_per_metal_s": _mean_or_none(metric_samples["bp_per_metal_s"]),
            "build_power_per_metal_s_games": len(metric_samples["bp_per_metal_s"]),
        }
    return standing_public, standing_raw


def _aggregate_economy_and_factories(
    analyzed: Sequence[Mapping[str, Any]], *, side: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    metal_produced_k: dict[str, list[float]] = {"20": [], "30": []}
    metal_overflow_percents: list[float] = []
    metal_stall_percents: list[float] = []
    energy_stall_percents: list[float] = []
    build_power_per_metal_s: dict[str, list[float]] = {"20": [], "30": []}
    factory_t1_counts: dict[str, list[float]] = {"20": [], "30": []}
    factory_t2plus_counts: dict[str, list[float]] = {"20": [], "30": []}

    for game in analyzed:
        ally_team = _side_ally_team(game, side)
        for minute_key in ("20", "30"):
            team_stats = game["team_stats"].get(minute_key, {}).get(ally_team)
            if team_stats:
                metal_produced_k[minute_key].append(team_stats["metal_produced"] / METAL_PER_K)
            standing = game["standing_by_side"].get(minute_key, {}).get(ally_team)
            if standing is None:
                continue
            factory_t1_counts[minute_key].append(float(standing["counts"].get("factory_t1", 0)))
            factory_t2plus_counts[minute_key].append(
                float(standing["counts"].get("factory_t2plus", 0))
            )
            income = standing.get("side_metal_income")
            if income is not None and income > 0.0:
                build_power_per_metal_s[minute_key].append(standing["builder_bp"] / income)

        team_stats_end = game["team_stats"].get("end", {}).get(ally_team)
        if team_stats_end and team_stats_end["metal_produced"] > 0:
            metal_overflow_percents.append(
                100.0 * team_stats_end["metal_excess"] / team_stats_end["metal_produced"]
            )
        stalls = game["resource_stalls"].get(ally_team, {}).get("10-20")
        if stalls:
            if stalls["metal_stall"] is not None:
                metal_stall_percents.append(100.0 * stalls["metal_stall"])
            if stalls["energy_stall"] is not None:
                energy_stall_percents.append(100.0 * stalls["energy_stall"])

    empty_factory_percent, raw_empty_factory_percent, raw_empty_factory_frames = (
        _aggregate_empty_factory_windows(analyzed, side=side)
    )
    pre_gantry_empty_percent, raw_pre_gantry_empty_percent, pre_gantry_standing, pre_gantry_busy = (
        _aggregate_pre_gantry_factory_window(analyzed, side=side)
    )

    public = {
        "metal_produced_20m_k": _round_mean(metal_produced_k["20"]),
        "metal_produced_20m_games": len(metal_produced_k["20"]),
        "metal_produced_30m_k": _round_mean(metal_produced_k["30"]),
        "metal_produced_30m_games": len(metal_produced_k["30"]),
        "metal_overflow_pct": _round_mean(metal_overflow_percents),
        "metal_overflow_games": len(metal_overflow_percents),
        "metal_stall_10_20m_pct": _round_mean(metal_stall_percents),
        "metal_stall_10_20m_games": len(metal_stall_percents),
        "energy_stall_10_20m_pct": _round_mean(energy_stall_percents),
        "energy_stall_10_20m_games": len(energy_stall_percents),
        "build_power_per_metal_s_20m": _round_mean(build_power_per_metal_s["20"]),
        "bp_per_metal_s_20m_games": len(build_power_per_metal_s["20"]),
        "build_power_per_metal_s_30m": _round_mean(build_power_per_metal_s["30"]),
        "bp_per_metal_s_30m_games": len(build_power_per_metal_s["30"]),
        "factory_t1_count_20m": _round_mean(factory_t1_counts["20"]),
        "factory_t2plus_count_20m": _round_mean(factory_t2plus_counts["20"]),
        "factory_t1_count_30m": _round_mean(factory_t1_counts["30"]),
        "factory_t2plus_count_30m": _round_mean(factory_t2plus_counts["30"]),
        "empty_factory_pct": empty_factory_percent,
        "empty_t2plus_20_30m_pre_gantry_pct": pre_gantry_empty_percent,
        "t2plus_20_30m_pre_gantry_standing_min": round(pre_gantry_standing / FRAMES_PER_MINUTE, 2),
    }
    raw = {
        "metal_overflow_pct": _mean_or_none(metal_overflow_percents),
        "metal_overflow_games": len(metal_overflow_percents),
        "metal_stall_10_20m_pct": _mean_or_none(metal_stall_percents),
        "build_power_per_metal_s_20m": _mean_or_none(build_power_per_metal_s["20"]),
        "bp_per_metal_s_20m_games": len(build_power_per_metal_s["20"]),
        "build_power_per_metal_s_30m": _mean_or_none(build_power_per_metal_s["30"]),
        "empty_factory_pct": raw_empty_factory_percent,
        "empty_factory_frames": raw_empty_factory_frames,
        "empty_t2plus_20_30m_pre_gantry_pct": raw_pre_gantry_empty_percent,
        "pre_gantry_20_30_frames": (pre_gantry_standing, pre_gantry_busy),
    }
    return public, raw


def _aggregate_empty_factory_windows(
    analyzed: Sequence[Mapping[str, Any]], *, side: str
) -> tuple[
    dict[str, dict[str, float | None]],
    dict[str, dict[str, float | None]],
    dict[str, dict[str, tuple[int, int]]],
]:
    empty_factory_percent: dict[str, dict[str, float | None]] = {"T1": {}, "T2+": {}}
    raw_empty_factory_percent: dict[str, dict[str, float | None]] = {"T1": {}, "T2+": {}}
    raw_empty_factory_frames: dict[str, dict[str, tuple[int, int]]] = {"T1": {}, "T2+": {}}
    for tier, window_label, source_windows in _FACTORY_UTILIZATION_WINDOWS:
        standing_frames = 0
        busy_frames = 0
        for game in analyzed:
            ally_team = _side_ally_team(game, side)
            tier_utilization = game["factory_utilization"].get(ally_team, {}).get(tier, {})
            for source_window in source_windows:
                entry = tier_utilization.get(source_window)
                if entry is None:
                    continue
                standing_frames += int(entry["standing_frames"])
                busy_frames += int(entry["busy_frames"])
        raw_empty_percent = (
            100.0 * (standing_frames - busy_frames) / standing_frames
            if standing_frames > 0
            else None
        )
        raw_empty_factory_percent[tier][window_label] = raw_empty_percent
        raw_empty_factory_frames[tier][window_label] = (standing_frames, busy_frames)
        empty_factory_percent[tier][window_label] = _round_or_none(raw_empty_percent)
    return empty_factory_percent, raw_empty_factory_percent, raw_empty_factory_frames


def _aggregate_pre_gantry_factory_window(
    analyzed: Sequence[Mapping[str, Any]], *, side: str
) -> tuple[float | None, float | None, int, int]:
    standing_frames = 0
    busy_frames = 0
    for game in analyzed:
        pre_gantry_entry = game["tier2_factory_pre_gantry_20_30"].get(_side_ally_team(game, side))
        if pre_gantry_entry is None:
            continue
        standing_frames += int(pre_gantry_entry["standing_frames"])
        busy_frames += int(pre_gantry_entry["busy_frames"])
    raw_empty_percent = (
        100.0 * (standing_frames - busy_frames) / standing_frames if standing_frames > 0 else None
    )
    return _round_or_none(raw_empty_percent), raw_empty_percent, standing_frames, busy_frames


def _aggregate_milestones(
    analyzed: Sequence[Mapping[str, Any]], *, side: str
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    total_games = len(analyzed)
    milestones_by_key: dict[str, dict[str, Any]] = {}
    raw_by_key: dict[str, dict[str, Any]] = {}
    for milestone_key, _milestone_title in MILESTONE_SPECS:
        deadline_frames = MILESTONE_DEADLINE_FRAMES.get(milestone_key)
        all_reached_frames: list[int] = []
        eligible_reached_frames: list[int] = []
        eligible_missed_count = 0
        observed_total = 0

        for game in analyzed:
            if milestone_key == "first_push" and (side != "ours" or not game["has_push_telemetry"]):
                continue
            observed_total += 1
            ally_team = _side_ally_team(game, side)
            if milestone_key == "first_com_lost":
                loss_frames = game["commander_loss_frames"].get(ally_team, [])
                milestone_frame: int | None = min(loss_frames) if loss_frames else None
            else:
                milestone_frame = game["milestones"].get(ally_team, {}).get(milestone_key)

            if milestone_frame is not None:
                all_reached_frames.append(int(milestone_frame))
            if deadline_frames is None:
                continue
            if milestone_frame is not None:
                eligible_reached_frames.append(int(milestone_frame))
            elif int(game["duration_frames"]) >= deadline_frames:
                eligible_missed_count += 1

        denominator = observed_total if milestone_key == "first_push" else total_games
        reached_minutes = [frame / FRAMES_PER_MINUTE for frame in all_reached_frames]
        raw_p50_frames = (
            _percentile([float(frame) for frame in all_reached_frames], 0.50)
            if all_reached_frames
            else None
        )
        entry: dict[str, Any] = {
            "p10": round(_percentile(reached_minutes, 0.10), 1) if reached_minutes else None,
            "p50": round(_percentile(reached_minutes, 0.50), 1) if reached_minutes else None,
            "p90": round(_percentile(reached_minutes, 0.90), 1) if reached_minutes else None,
            "reached": len(all_reached_frames),
            "total": denominator,
            "reached_pct": (
                round(100.0 * len(all_reached_frames) / denominator, 1) if denominator else None
            ),
        }
        raw_entry: dict[str, Any] = {
            "p50_frames": raw_p50_frames,
            "reached": len(all_reached_frames),
            "total": denominator,
        }
        if deadline_frames is not None:
            eligible_total = len(eligible_reached_frames) + eligible_missed_count
            censored_median = censored_median_frames(eligible_reached_frames, eligible_missed_count)
            entry.update(
                {
                    "deadline_min": round(deadline_frames / FRAMES_PER_MINUTE, 1),
                    "eligible": eligible_total,
                    "eligible_reached": len(eligible_reached_frames),
                    "eligible_missed": eligible_missed_count,
                    "eligible_reached_pct": (
                        round(100.0 * len(eligible_reached_frames) / eligible_total, 1)
                        if eligible_total
                        else None
                    ),
                    "censored_p50_frames": censored_median,
                    "censored_p50_min": (
                        round(censored_median / FRAMES_PER_MINUTE, 1)
                        if censored_median is not None
                        else None
                    ),
                }
            )
            raw_entry.update(
                {
                    "eligible": eligible_total,
                    "eligible_reached": len(eligible_reached_frames),
                    "eligible_missed": eligible_missed_count,
                    "censored_p50_frames": censored_median,
                }
            )
        milestones_by_key[milestone_key] = entry
        raw_by_key[milestone_key] = raw_entry
    return milestones_by_key, raw_by_key


def _aggregate_roles(
    analyzed: Sequence[Mapping[str, Any]], *, side: str
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, dict[str, Any]]]]:
    games_by_map: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for game in analyzed:
        games_by_map[game["map"]].append(game)

    roles_public: dict[str, dict[str, dict[str, Any]]] = {}
    roles_raw: dict[str, dict[str, dict[str, Any]]] = {}
    for map_name in sorted(games_by_map):
        subset = games_by_map[map_name]
        roles_seen = _collect_roles_for_map(subset, side=side)
        map_public: dict[str, dict[str, Any]] = {}
        map_raw: dict[str, dict[str, Any]] = {}
        for role_name in sorted(roles_seen):
            public_role, raw_role = _aggregate_single_role(subset, role_name, side=side)
            map_public[role_name] = public_role
            map_raw[role_name] = raw_role
        roles_public[map_name] = map_public
        roles_raw[map_name] = map_raw
    return roles_public, roles_raw


def _collect_roles_for_map(subset: Sequence[Mapping[str, Any]], *, side: str) -> set[str]:
    roles_seen: set[str] = set()
    for game in subset:
        ally_team = _side_ally_team(game, side)
        roles_seen.update((game.get("seats_by_role") or {}).get(ally_team, {}).keys())
        for minute_key in ("10", "20", "30"):
            roles_seen.update(
                game["standing_by_role"].get(minute_key, {}).get(ally_team, {}).keys()
            )
        roles_seen.update(game["tier2_factory_by_role"].get(ally_team, {}).keys())
        roles_seen.update(game["commander_losses_by_role"].get(ally_team, {}).keys())
    return roles_seen


def _aggregate_single_role(
    subset: Sequence[Mapping[str, Any]], role_name: str, *, side: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    game_count = len(subset)
    army_20m_k: list[float] = []
    army_30m_k: list[float] = []
    extractors_20m: list[float] = []
    turrets_20m_k: list[float] = []
    turrets_30m_k: list[float] = []
    standing_tier2_frames = 0
    busy_tier2_frames = 0
    commanders_lost = 0
    seat_games = 0

    for game in subset:
        ally_team = _side_ally_team(game, side)
        seat_games += int((game.get("seats_by_role") or {}).get(ally_team, {}).get(role_name, 0))
        standing_20m = game["standing_by_role"].get("20", {}).get(ally_team, {}).get(role_name)
        if standing_20m is not None:
            army_20m_k.append(standing_20m["fighting"] / METAL_PER_K)
            extractors_20m.append(standing_20m["extractors"])
            turrets_20m_k.append(standing_20m["turret"] / METAL_PER_K)
        standing_30m = game["standing_by_role"].get("30", {}).get(ally_team, {}).get(role_name)
        if standing_30m is not None:
            army_30m_k.append(standing_30m["fighting"] / METAL_PER_K)
            turrets_30m_k.append(standing_30m["turret"] / METAL_PER_K)
        factory_stats = game["tier2_factory_by_role"].get(ally_team, {}).get(role_name)
        if factory_stats is not None:
            standing_tier2_frames += int(factory_stats["standing_frames"])
            busy_tier2_frames += int(factory_stats["busy_frames"])
        commanders_lost += int(
            game["commander_losses_by_role"].get(ally_team, {}).get(role_name, 0)
        )

    raw_empty_tier2 = (
        100.0 * (standing_tier2_frames - busy_tier2_frames) / standing_tier2_frames
        if standing_tier2_frames > 0
        else None
    )
    raw_standing_per_game = (
        standing_tier2_frames / (FRAMES_PER_MINUTE * game_count) if game_count else 0.0
    )
    raw_commanders_per_seat = commanders_lost / seat_games if seat_games > 0 else None

    public_role = {
        "games": game_count,
        "seats_per_game": round(seat_games / game_count, 2) if game_count else 0.0,
        "fighting_army_20m_k": _round_mean(army_20m_k),
        "fighting_army_30m_k": _round_mean(army_30m_k),
        "extractors_20m": _round_mean(extractors_20m),
        "empty_t2plus_factory_pct": _round_or_none(raw_empty_tier2),
        "t2plus_standing_min_per_game": round(raw_standing_per_game, 1),
        "turret_metal_20m_k": _round_mean(turrets_20m_k),
        "turret_metal_30m_k": _round_mean(turrets_30m_k),
        "commanders_lost_per_game": (round(commanders_lost / game_count, 2) if game_count else 0.0),
        "commanders_lost_per_seat_per_game": _round_or_none(raw_commanders_per_seat, 2),
    }
    raw_role = {
        "games": game_count,
        "fighting_army_20m_k": _mean_or_none(army_20m_k),
        "empty_t2plus_factory_pct": raw_empty_tier2,
        "t2plus_standing_min_per_game": raw_standing_per_game,
        "t2plus_standing_frames": standing_tier2_frames,
        "t2plus_busy_frames": busy_tier2_frames,
        "commanders_lost_per_seat_per_game": raw_commanders_per_seat,
    }
    return public_role, raw_role


def _aggregate_fights(
    analyzed: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    total_games = len(analyzed)
    observed_games_list = [game for game in analyzed if game["fights"] is not None]
    observed_games = len(observed_games_list)
    all_episodes = [episode for game in observed_games_list for episode in game["fights"]]
    missing_enemy_snapshot = sum(
        1 for episode in all_episodes if episode.get("missing_enemy_snapshot")
    )
    arrival_observed_episodes = sum(
        1 for episode in all_episodes if episode["local_army_change"] is not None
    )
    missing_arrival_episodes = len(all_episodes) - arrival_observed_episodes

    by_bucket: dict[str, dict[str, Any]] = {}
    raw_by_bucket: dict[str, dict[str, Any]] = {}
    for domain, engagement, label in FIGHT_BUCKETS:
        subset = [
            episode
            for episode in all_episodes
            if (domain == "all" or episode["domain"] == domain)
            and episode["engagement"] == engagement
        ]
        public_bucket, raw_bucket = _summarize_fight_episodes(subset, observed_games=observed_games)
        by_bucket[f"{domain}:{engagement}"] = {"label": label, **public_bucket}
        raw_by_bucket[f"{domain}:{engagement}"] = {"label": label, **raw_bucket}

    by_domain: dict[str, dict[str, Any]] = {}
    raw_by_domain: dict[str, dict[str, Any]] = {}
    for domain in FIGHT_DOMAINS:
        subset = [episode for episode in all_episodes if episode["domain"] == domain]
        public_domain, raw_domain = _summarize_fight_episodes(subset, observed_games=observed_games)
        by_domain[domain] = public_domain
        raw_by_domain[domain] = raw_domain

    public_summary = {
        "total_games": total_games,
        "observed_games": observed_games,
        "total_episodes": len(all_episodes),
        "missing_enemy_snapshot_episodes": missing_enemy_snapshot,
        "arrival_observed_episodes": arrival_observed_episodes,
        "missing_arrival_episodes": missing_arrival_episodes,
        "by_bucket": by_bucket,
        "by_domain": by_domain,
    }
    raw_summary = {
        "observed_games": observed_games,
        "by_bucket": raw_by_bucket,
        "by_domain": raw_by_domain,
    }
    return public_summary, raw_summary


def _summarize_fight_episodes(
    episodes: Sequence[Mapping[str, Any]],
    *,
    observed_games: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if observed_games == 0 or not episodes:
        empty = {
            "count": 0,
            "engagements_per_game": None if observed_games == 0 else 0.0,
            "local_exchange_pct": None,
            "extractors_lost_per_engagement": None,
            "structures_lost_per_engagement": None,
            "net_local_army_change_30s_metal": None,
            "arrival_observed_count": 0,
        }
        return empty, dict(empty)

    ally_lost_value = sum(episode["ally_lost_value"] for episode in episodes)
    killed_value = sum(episode["killed_value"] for episode in episodes)
    total_loss_value = ally_lost_value + killed_value
    raw_exchange_percent = (
        100.0 * killed_value / total_loss_value if total_loss_value > 0.0 else None
    )
    local_changes = [
        episode["local_army_change"]
        for episode in episodes
        if episode["local_army_change"] is not None
    ]
    raw_change_metal = statistics.fmean(local_changes) if local_changes else None
    public = {
        "count": len(episodes),
        "engagements_per_game": round(len(episodes) / observed_games, 1),
        "local_exchange_pct": _round_or_none(raw_exchange_percent),
        "extractors_lost_per_engagement": round(
            statistics.fmean(episode["extractors_lost"] for episode in episodes), 2
        ),
        "structures_lost_per_engagement": round(
            statistics.fmean(episode["structures_lost"] for episode in episodes), 2
        ),
        "net_local_army_change_30s_metal": _round_or_none(raw_change_metal, 0),
        "arrival_observed_count": len(local_changes),
    }
    raw = {
        "count": len(episodes),
        "local_exchange_pct": raw_exchange_percent,
        "net_local_army_change_30s_metal": raw_change_metal,
        "arrival_observed_count": len(local_changes),
    }
    return public, raw
