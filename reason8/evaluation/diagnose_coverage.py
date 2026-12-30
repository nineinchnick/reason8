"""Partial-coverage diagnostics for `reason8 eval diagnose`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def short_map_name(map_name: str) -> str:
    """Strip BAR map version suffixes like ' v1.2' or ' 1.5' for display labels."""
    without_v_suffix, _, _ = map_name.partition(" v")
    short_name, _, _ = without_v_suffix.partition(" 1.")
    return short_name


def list_partial_coverage(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None = None,
    *,
    matched: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return explicit partial-coverage records whenever observed < eligible."""
    entries = _arm_partial_coverage(candidate, arm_name="candidate", note_prefix="")
    if baseline is not None:
        entries.extend(
            _arm_partial_coverage(baseline, arm_name="baseline", note_prefix="Baseline: ")
        )
        entries.extend(_matched_partial_coverage(candidate, baseline, matched))
    return entries


# --- Private helpers


def _append_coverage(
    entries: list[dict[str, Any]],
    arm_name: str,
    metric: str,
    observed: int,
    eligible: int,
    note: str,
) -> None:
    entries.append(
        {
            "arm": arm_name,
            "metric": metric,
            "observed": observed,
            "eligible": eligible,
            "note": note,
        }
    )


def _arm_partial_coverage(
    arm: Mapping[str, Any], *, arm_name: str, note_prefix: str
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    total_games = int(arm["games"])
    coverage = arm.get("coverage") or {}
    reached_10m = int(coverage.get("reached_10m", total_games))
    reached_20m = int(coverage.get("reached_20m", total_games))
    reached_30m = int(coverage.get("reached_30m", total_games))

    if coverage.get("role_lookup_missing"):
        _append_coverage(
            entries,
            arm_name,
            "role_lookup",
            0,
            total_games,
            f"{note_prefix}Map start-position role metadata unavailable "
            "(map list missing; seats without explicit roles labeled Unknown).",
        )

    table_checks = (
        (
            "resources_games",
            f"{note_prefix}Resource metrics unavailable (state.resources.parquet absent).",
            f"{note_prefix}Resource tables present in {{observed}}/{{total}} games "
            "(stalls and Build Power / Metal/s reflect partial coverage).",
            (
                ("bp_per_metal_s_20m_games", "20:00 Build Power / Metal/s", reached_20m),
                ("bp_per_metal_s_30m_games", "30:00 Build Power / Metal/s", reached_30m),
                ("metal_stall_10_20m_games", "10-20m metal stall", reached_10m),
                ("energy_stall_10_20m_games", "10-20m energy stall", reached_10m),
            ),
        ),
        (
            "team_stats_games",
            f"{note_prefix}Cumulative metal stats unavailable (state.team_stats.parquet absent).",
            f"{note_prefix}Cumulative metal stats observed in {{observed}}/{{total}} games.",
            (
                ("metal_produced_20m_games", "20:00 metal produced", reached_20m),
                ("metal_produced_30m_games", "30:00 metal produced", reached_30m),
                ("metal_overflow_games", "Metal overflow", total_games),
            ),
        ),
    )
    for table_key, missing_note, partial_template, sub_metrics in table_checks:
        observed = int(coverage.get(table_key, total_games))
        if observed == 0 and total_games > 0:
            _append_coverage(entries, arm_name, table_key, 0, total_games, missing_note)
            continue
        if 0 < observed < total_games:
            _append_coverage(
                entries,
                arm_name,
                table_key,
                observed,
                total_games,
                partial_template.format(observed=observed, total=total_games),
            )
        if observed <= 0:
            continue
        for metric_key, label, eligible_games in sub_metrics:
            if metric_key not in coverage or eligible_games <= 0:
                continue
            observed_metric = int(coverage[metric_key])
            if observed_metric < eligible_games:
                _append_coverage(
                    entries,
                    arm_name,
                    metric_key,
                    observed_metric,
                    eligible_games,
                    f"{note_prefix}{label} observed in {observed_metric}/{eligible_games} "
                    "eligible games.",
                )

    if "governor" in arm:
        _append_governor_coverage(entries, arm, arm_name, note_prefix)
    _append_fight_and_push_coverage(
        entries,
        arm["fights"],
        coverage,
        total_games=total_games,
        arm_name=arm_name,
        note_prefix=note_prefix,
    )
    return entries


def _append_governor_coverage(
    entries: list[dict[str, Any]], arm: Mapping[str, Any], arm_name: str, prefix: str
) -> None:
    health = arm["governor"]
    missing = health["missing_event_games"]
    if missing:
        _append_coverage(
            entries,
            arm_name,
            "event_games",
            arm["games"] - missing,
            arm["games"],
            f"{prefix}Missing Reason8 event files in {missing}/{arm['games']} games. "
            "Played models and settings unverified for those games.",
        )
    overall = health["phases"].get("Overall", {})
    rows = overall.get("rows", 0)
    if not rows:
        _append_coverage(
            entries,
            arm_name,
            "governor_rows",
            0,
            health["expected_rows"],
            f"{prefix}Governor checks skipped (no usable governor_minute records).",
        )
        return
    for metric, label, observed, eligible in (
        ("governor_rows", "Governor seat-minutes", rows, health["expected_rows"]),
        ("recipient_rows", "Valid by_recipient rows", overall["recipient_rows"], rows),
        ("checked_seats", "Governor compliance by seat", health["checked_seats"], health["seats"]),
        (
            "retreat_seats",
            "Verified 20m+ retreat logs by seat",
            health["retreat_seats"],
            health["late_seats"],
        ),
    ):
        if observed < eligible:
            _append_coverage(
                entries,
                arm_name,
                metric,
                observed,
                eligible,
                f"{prefix}{label}: {observed}/{eligible}.",
            )


def _append_fight_and_push_coverage(
    entries: list[dict[str, Any]],
    fights: Mapping[str, Any],
    coverage: Mapping[str, Any],
    *,
    total_games: int,
    arm_name: str,
    note_prefix: str,
) -> None:
    fights_games = int(fights.get("observed_games", 0))
    if fights_games == 0 and total_games > 0:
        _append_coverage(
            entries,
            arm_name,
            "fights_games",
            0,
            total_games,
            f"{note_prefix}Local fight checks skipped "
            "(state.hits.parquet / state.units.parquet absent in all games).",
        )
    elif 0 < fights_games < total_games:
        _append_coverage(
            entries,
            arm_name,
            "fights_games",
            fights_games,
            total_games,
            f"{note_prefix}Local fight checks evaluated on {fights_games}/{total_games} games "
            "(missing hits/units tables in remaining games).",
        )

    unit_damage_games = int(coverage.get("unit_damage_games", fights_games))
    if fights_games > 0 and unit_damage_games < fights_games:
        _append_coverage(
            entries,
            arm_name,
            "unit_damage_games",
            unit_damage_games,
            fights_games,
            f"{note_prefix}Fight damage domains from state.unit_damage.parquet available "
            f"in {unit_damage_games}/{fights_games} fight-observed games "
            "(remaining games fell back to first hits).",
        )

    total_episodes = int(fights.get("total_episodes", 0))
    missing_enemy = int(fights.get("missing_enemy_snapshot_episodes", 0))
    if missing_enemy > 0:
        _append_coverage(
            entries,
            arm_name,
            "fight_enemy_snapshot_episodes",
            total_episodes - missing_enemy,
            total_episodes,
            f"{note_prefix}{missing_enemy}/{total_episodes} local fight episodes lacked a "
            "usable unit snapshot near fight end (classified as unclassified when not "
            "commander/raid).",
        )

    raw_arrival_observed = fights.get("arrival_observed_episodes")
    arrival_observed = (
        max(0, total_episodes - int(fights.get("missing_arrival_episodes", 0)))
        if raw_arrival_observed is None
        else int(raw_arrival_observed)
    )
    if total_episodes > 0 and arrival_observed < total_episodes:
        _append_coverage(
            entries,
            arm_name,
            "fight_arrival_episodes",
            arrival_observed,
            total_episodes,
            f"{note_prefix}30 s local army change observed in "
            f"{arrival_observed}/{total_episodes} local fight episodes "
            "(remaining episodes lacked a pre-fight or +30 s snapshot).",
        )

    push_corrupt = int(coverage.get("general_push_corrupt_games", 0))
    push_valid = int(coverage.get("general_push_games", 0))
    if push_corrupt > 0:
        _append_coverage(
            entries,
            arm_name,
            "general_push_games",
            push_valid,
            total_games,
            f"{note_prefix}First Push milestone excluded {push_corrupt}/{total_games} games "
            "with corrupt or incomplete general decision logs.",
        )
    elif 0 < push_valid < total_games:
        _append_coverage(
            entries,
            arm_name,
            "general_push_games",
            push_valid,
            total_games,
            f"{note_prefix}First Push telemetry available in {push_valid}/{total_games} games.",
        )


def _matched_partial_coverage(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    matched: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    cand_standing = candidate["standing_metal_k"]["ours"]
    base_standing = baseline["standing_metal_k"]["ours"]
    matched_standing = (matched or {}).get("standing") or {}
    for minute_key, clock_label in (("10", "10:00"), ("20", "20:00")):
        checkpoint = cand_standing.get(minute_key)
        if checkpoint is None:
            continue
        cand_games = int(checkpoint.get("games", 0))
        metric = f"matched_standing_{minute_key}m"
        if minute_key not in base_standing:
            _append_coverage(
                entries,
                "matched",
                metric,
                0,
                cand_games,
                f"Baseline reached {clock_label} in 0/{baseline['games']} games "
                f"(relative {clock_label} army comparison skipped).",
            )
            continue
        if minute_key not in matched_standing:
            continue
        matched_games = int(matched_standing[minute_key].get("matched_games", 0))
        if matched_games < cand_games:
            _append_coverage(
                entries,
                "matched",
                metric,
                matched_games,
                cand_games,
                f"Relative {clock_label} army comparison evaluated on "
                f"{matched_games}/{cand_games} matched starts where both arms reached "
                f"{clock_label}.",
            )

    matched_roles = (matched or {}).get("roles_20m") or {}
    for map_name in sorted(matched_roles):
        for role_name in sorted(matched_roles[map_name]):
            role_info = matched_roles[map_name][role_name]
            cand_games = int(role_info.get("candidate_reached", 0))
            matched_games = int(role_info.get("matched_games", 0))
            if cand_games <= 0 or matched_games >= cand_games:
                continue
            role_label = f"{short_map_name(map_name)} / {role_name.title()}"
            _append_coverage(
                entries,
                "matched",
                f"matched_seat_20m:{map_name}:{role_name}",
                matched_games,
                cand_games,
                f"Relative 20:00 seat army check ({role_label}) evaluated on "
                f"{matched_games}/{cand_games} matched starts where both arms reached 20:00.",
            )
    return entries
