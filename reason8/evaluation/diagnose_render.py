"""Plain-English Markdown rendering and report headers for eval diagnose."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from reason8.evaluation.diagnose_flags import (
    HEALTHY_BUILD_POWER_PER_METAL_S_HIGH,
    HEALTHY_BUILD_POWER_PER_METAL_S_LOW,
    SEAT_COMMANDERS_LOST_BASELINE_DELTA,
    SEAT_COMMANDERS_LOST_CAP_PER_SEAT,
    SEAT_COMMANDERS_LOST_FLOOR_PER_SEAT,
    SEAT_COMMANDERS_LOST_HUMAN_MULTIPLIER,
    SEAT_COMMANDERS_LOST_UNKNOWN_ROLE_CEILING,
    short_map_name,
)
from reason8.evaluation.diagnose_sql import (
    CALCULATION_VERSION,
    CHECKPOINT_MINUTES,
    FIGHT_BUCKETS,
    FIGHT_DOMAINS,
    MILESTONE_SPECS,
)

type TableAlignment = Literal["left", "right"]

_MIN_TABLE_COLUMN_WIDTH = 3


def build_header(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    provenance = reference.get("provenance", {})
    return {
        "calculation_version": CALCULATION_VERSION,
        "candidate_label": candidate["label"],
        "candidate_games": candidate["games"],
        "candidate_maps": candidate["maps"],
        "candidate_factions": candidate["factions"],
        "baseline_label": baseline["label"] if baseline else None,
        "baseline_games": baseline["games"] if baseline else None,
        "opponent": candidate["opponent"],
        "human_reference_games": provenance.get("games"),
        "human_reference_sides": provenance.get("sides"),
        "human_reference_version": provenance.get("calculation_version"),
        "healthy_bp_per_metal_s_band": [
            HEALTHY_BUILD_POWER_PER_METAL_S_LOW,
            HEALTHY_BUILD_POWER_PER_METAL_S_HIGH,
        ],
    }


def render_markdown(diagnostic: Mapping[str, Any]) -> str:
    """Render the complete diagnostic report as aligned, plain-ASCII Markdown."""
    candidate = diagnostic["candidate"]
    baseline = diagnostic["baseline"]
    reference = diagnostic["human_reference"]
    flags = diagnostic["red_flags"]
    skipped = diagnostic.get("skipped_checks") or []
    check_summary = diagnostic.get("check_summary")

    title = (
        f"# Diagnostic Evaluation Report: {candidate['label']} vs {baseline['label']}"
        if baseline is not None
        else f"# Diagnostic Evaluation Report: {candidate['label']}"
    )
    lines: list[str] = [title, ""]
    lines.extend(_render_header(candidate, baseline, reference))
    lines.extend(_render_red_flags(flags, skipped, candidate["label"], check_summary))
    lines.extend(_render_section_match_results(candidate, baseline))
    lines.extend(_render_section_standing_metal(candidate, baseline, reference))
    lines.extend(_render_section_economy_and_factories(candidate, baseline, reference))
    lines.extend(_render_section_milestones(candidate, baseline, reference))
    lines.extend(_render_section_roles(candidate, baseline, reference))
    lines.extend(_render_section_fights(candidate, baseline))
    arms = [candidate] if baseline is None else [candidate, baseline]
    if any(arm.get("governor", {}).get("phases") for arm in arms):
        lines.extend(["## 7. Governor & APM Health", ""])
        for arm in arms:
            lines.extend(_render_governor(arm, comparison=baseline is not None))

    return "\n".join(lines).rstrip() + "\n"


# --- Private helpers: Header and red flags


def _render_header(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    reference: Mapping[str, Any],
) -> list[str]:
    map_summary = ", ".join(
        f"{short_map_name(map_name)} ({game_count})"
        for map_name, game_count in candidate["maps"].items()
    )
    faction_summary = ", ".join(
        f"{faction_name} ({game_count})"
        for faction_name, game_count in candidate["factions"].items()
    )
    provenance = reference.get("provenance", {})

    lines = [
        f"- **Candidate:** {candidate['label']} - {candidate['games']} games vs "
        f"{candidate['opponent']} ({map_summary}; {faction_summary}).",
    ]
    if baseline is not None:
        baseline_maps = ", ".join(
            f"{short_map_name(map_name)} ({game_count})"
            for map_name, game_count in baseline["maps"].items()
        )
        lines.append(
            f"- **Baseline:** {baseline['label']} - {baseline['games']} matched games vs "
            f"{baseline['opponent']} ({baseline_maps})."
        )
    reading_guide = [
        f"- **References:** {candidate['opponent']} (opponent in candidate games) and "
        f"Human 8v8 ({provenance.get('games', 60)} replays >= 25 min, "
        f"{provenance.get('sides', 120)} team-sides).",
        "- **Reading guide (units and definitions):**",
        "  - Alive metal (`k metal`): thousands of metal cost of finished units standing "
        "per 8-player side.",
        "  - Fighting army (`Army`): armed mobile combat units including armed scouts "
        "(for example Flea, Rover, and drones); excludes commanders, mobile builders, "
        "unarmed transports, mobile radar/jammers, spies, interceptor-only antinukes, and "
        "unarmed scout planes.",
        "  - Build Power per Metal/s: workerTime of standing units that can build or assist "
        "(factories and resurrection units excluded) / per-frame mean side metal income/s "
        "within +/- 30 s of the checkpoint (healthy Human and "
        f"Stock BARb band: {HEALTHY_BUILD_POWER_PER_METAL_S_LOW:.0f}-"
        f"{HEALTHY_BUILD_POWER_PER_METAL_S_HIGH:.0f}).",
        "  - Empty factory time (`%`): share of standing factory-minutes with zero units "
        "under construction; 20-30m pre-Gantry excludes post-Gantry idle time only in "
        "games finishing a Gantry before 25:00.",
        "  - Local fight clustering and exchange (`%`): combat hits and deaths across "
        "both sides are clustered symmetrically so `our exchange + opponent exchange = "
        "100%` (`50%` = even); value is metal cost + energy cost / 60, with each death "
        "assigned once to its nearest active fight.",
        "  - Engagement buckets (evaluated in order; commander, economy-hit, and "
        "structure-loss triggers apply to either side, so our raids and enemy raids "
        "are pooled): `Commander Under Fire` (either side's commander hit or killed), "
        "`Major Push` (>= 3,000 metal fighting army on one side near fight end and "
        ">= 2,000 total loss value, even if economy buildings were hit), `Eco Raid` "
        "(either side's economy structure or builder hit, or any structure destroyed), "
        "`Fighter Skirmish` (remaining fights with a usable snapshot), and "
        "`Unclassified Engagement` (remaining fights missing a usable snapshot).",
        "  - Net local army change (`30 s metal`): net change in own fighting army metal "
        "within 1,000 elmos from the preceding snapshot to 30 s later (truncated windows "
        "omitted).",
        "  - Commanders lost (`/seat`): finished commanders destroyed in combat (excluding "
        "reclaims, self-destructs, Lua removals, and same-ally kills) per participating "
        "seat per game (alert above "
        f"min({SEAT_COMMANDERS_LOST_CAP_PER_SEAT:.2f}, "
        f"max({SEAT_COMMANDERS_LOST_FLOOR_PER_SEAT:.2f}, "
        f"{SEAT_COMMANDERS_LOST_HUMAN_MULTIPLIER:.2f}x human combat rate)), "
        f"{SEAT_COMMANDERS_LOST_UNKNOWN_ROLE_CEILING:.2f} for roles without human "
        f"reference data, or baseline + {SEAT_COMMANDERS_LOST_BASELINE_DELTA:.2f}).",
    ]
    if any(arm and arm.get("governor", {}).get("phases") for arm in (candidate, baseline)):
        reading_guide.extend(
            [
                "  - APM: charged actions per whole seat-minute, excluding setup. Human 30-40 "
                "means come from 180 replays (20m+ reference ends at 45m).",
                "  - Deferred: share of submitted commands held back. Wait columns count "
                "seat-minutes with a sent command delayed that long, including partial rows. "
                "Seen is each recipient's share of submissions.",
                "  - Solo: share of nonempty army gestures ordering one unit. Retreat budget "
                "uses the pacing balance before any charges on the decision frame.",
            ]
        )
    lines.extend(reading_guide)
    lines.append("")
    return lines


def _render_red_flags(
    flags: Sequence[Mapping[str, Any]],
    skipped: Sequence[str],
    label: str,
    check_summary: Mapping[str, int] | None,
) -> list[str]:
    lines = [f"## Red Flags ({label})", ""]
    if not flags:
        if check_summary is not None:
            evaluated = int(check_summary["evaluated"])
            total = int(check_summary["total"])
            not_evaluated = int(check_summary["not_evaluated"])
            if not_evaluated > 0:
                lines.append(
                    f"- No red flags triggered across {evaluated}/{total} evaluated checks "
                    f"({not_evaluated} not evaluated; see notes below)."
                )
            elif skipped:
                lines.append(
                    f"- No red flags triggered across {evaluated}/{total} evaluated checks "
                    "(partial coverage noted below)."
                )
            else:
                lines.append(
                    f"- No red flags triggered across all {evaluated}/{total} evaluated checks."
                )
        elif skipped:
            lines.append(
                "- No red flags triggered on evaluated checks (partial coverage noted below)."
            )
        else:
            lines.append("- No red flags triggered on evaluated checks.")
    else:
        for flag in flags:
            lines.append(f"- {flag['message']}")
        if check_summary is not None:
            lines.append(
                f"- Check summary: {check_summary['flagged']} flagged, "
                f"{check_summary['passed']} passed, {check_summary['not_evaluated']} not "
                f"evaluated ({check_summary['evaluated']}/{check_summary['total']} evaluated)."
            )

    lines.append(
        "- Informational metrics not thresholded: metal overflow, energy stall, Tier 1 empty "
        "factory time, Tier 2+ empty factory time after 30:00, 30:00 fighting army, First "
        "Fusion and first commander loss timing, and fight exchange in Land Major Push, Air, "
        "Commander Under Fire, and mixed/unknown-domain fights."
    )
    for note in skipped:
        lines.append(f"- Coverage note: {note}")
    lines.append("")
    return lines


# --- Private helpers: Report sections


def _render_section_match_results(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
) -> list[str]:
    lines = ["## 1. Match Results by Map and Faction", ""]
    candidate_results = candidate["match_results"]
    baseline_results = baseline["match_results"] if baseline else {}
    groups = list(dict.fromkeys([*candidate_results.keys(), *baseline_results.keys()]))
    alignments: list[TableAlignment] = ["left", "right", "right", "right", "right"]

    if baseline is None:
        headers = [
            "Group",
            "Games",
            f"{candidate['label']} W-L-D (95% Wilson)",
            "Commanders Lost (Opp / Own, /game)",
            "Median Length (min)",
        ]
        rows = [
            [
                _clean_group_label(group),
                str(candidate_results[group]["games"]),
                _format_win_loss_draw(candidate_results[group]),
                _format_commanders_lost(candidate_results[group]),
                _format_duration_minutes(candidate_results[group]),
            ]
            for group in groups
        ]
    else:
        headers = [
            "Group",
            f"{candidate['label']} W-L-D (95% Wilson)",
            f"{baseline['label']} W-L-D (95% Wilson)",
            "Commanders Lost (Opp / Own, Cand vs Base)",
            "Median Length (Cand vs Base)",
        ]
        rows = [
            [
                _clean_group_label(group),
                _format_win_loss_draw(candidate_results.get(group)),
                _format_win_loss_draw(baseline_results.get(group)),
                _format_comparison(
                    _format_commanders_lost(candidate_results.get(group)),
                    _format_commanders_lost(baseline_results.get(group)),
                ),
                _format_comparison(
                    _format_duration_minutes(candidate_results.get(group)),
                    _format_duration_minutes(baseline_results.get(group)),
                ),
            ]
            for group in groups
        ]

    lines.extend(aligned_table(headers, rows, alignments))
    lines.append("")
    return lines


def _render_section_standing_metal(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    reference: Mapping[str, Any],
) -> list[str]:
    lines = ["## 2. Broken-Down Alive Metal (k metal per 8-player side)", ""]
    human_standing = reference.get("standing_metal_k", {})
    headers = [
        "Group",
        "Sample",
        "Total (k)",
        "Army (k)",
        "Army (%)",
        "Land (k)",
        "Air (k)",
        "Sea (k)",
        "Economy (k)",
        "Mobile Builders (k)",
        "Turrets (k)",
        "Tier 1 Factories (k)",
        "Tier 2+ Factories (k)",
        "Defense (k)",
        "Commander & Utility (k)",
    ]
    alignments: list[TableAlignment] = ["left", *(["right"] * (len(headers) - 1))]

    has_any_checkpoint = False
    for minute in CHECKPOINT_MINUTES:
        minute_key = str(minute)
        candidate_checkpoint = candidate["standing_metal_k"]["ours"].get(minute_key)
        baseline_checkpoint = (
            baseline["standing_metal_k"]["ours"].get(minute_key) if baseline else None
        )
        opponent_checkpoint = candidate["standing_metal_k"]["opponent"].get(minute_key)
        if candidate_checkpoint is None and baseline_checkpoint is None:
            continue
        has_any_checkpoint = True
        lines.extend([f"### Minute {minute}:00 (mean k metal per 8-player side)", ""])
        rows: list[list[str]] = []
        if candidate_checkpoint is not None:
            rows.append(_standing_row(candidate["label"], candidate_checkpoint))
        if baseline is not None and baseline_checkpoint is not None:
            rows.append(_standing_row(baseline["label"], baseline_checkpoint))
        if opponent_checkpoint is not None:
            rows.append(_standing_row(candidate["opponent"], opponent_checkpoint))
        human_checkpoint = human_standing.get(minute_key)
        if human_checkpoint is not None:
            rows.append(_human_standing_row(human_checkpoint))
        lines.extend(aligned_table(headers, rows, alignments))
        lines.append("")

    if not has_any_checkpoint:
        lines.extend(["No games reached the 10:00 checkpoint.", ""])
    return lines


def _standing_row(label: str, data: Mapping[str, Any]) -> list[str]:
    return [
        label,
        f"{data['games']} games",
        _format_number(data["total_k"]),
        _format_number(data["fighting_army_k"]),
        _format_percent(data["fighting_army_share_pct"]),
        _format_number(data["fighting_land_k"]),
        _format_number(data["fighting_air_k"]),
        _format_number(data["fighting_sea_k"]),
        _format_number(data["economy_k"]),
        _format_number(data["build_con_k"]),
        _format_number(data["build_turret_k"]),
        _format_number(data["factory_t1_k"]),
        _format_number(data["factory_t2plus_k"]),
        _format_number(data["defense_k"]),
        _format_number(data["commander_and_utility_k"]),
    ]


def _human_standing_row(data: Mapping[str, Any]) -> list[str]:
    army = data["fighting_army"]
    share = data["fighting_army_share_pct"]
    turret = data["build_turret"]
    return [
        "Human 8v8 (ref)",
        f"{data['n_sides']} team-sides",
        _format_number(data["total_mean"]),
        f"{army['mean']:.1f} ({army['p25']:.0f}-{army['p75']:.0f})",
        f"{share['mean']:.1f}%",
        _format_number(data["fighting_land_mean"]),
        _format_number(data["fighting_air_mean"]),
        _format_number(data["fighting_sea_mean"]),
        _format_number(data["economy_mean"]),
        _format_number(data["build_con_mean"]),
        _format_number(turret["mean"]),
        _format_number(data["factory_t1_mean"]),
        _format_number(data["factory_t2plus_mean"]),
        _format_number(data["defense_mean"]),
        _format_number(data.get("commander_and_utility_mean")),
    ]


def _render_section_economy_and_factories(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    reference: Mapping[str, Any],
) -> list[str]:
    lines = ["## 3. Economy Health and Factory Utilization", ""]
    lines.extend(_render_economy_health_table(candidate, baseline, reference))
    lines.extend(_render_empty_factory_table(candidate, baseline, reference))
    return lines


def _render_economy_health_table(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    reference: Mapping[str, Any],
) -> list[str]:
    human_economy = reference.get("economy_and_factories", {})
    human_standing = reference.get("standing_metal_k", {})
    headers = [
        "Group",
        "Metal Produced 20m (k)",
        "Metal Produced 30m (k)",
        "Metal Overflow (%)",
        "Metal Stall 10-20m (%)",
        "Energy Stall 10-20m (%)",
        "Build Power / Metal/s 20m",
        "Build Power / Metal/s 30m",
        "Tier 1 Factories (20/30m)",
        "Tier 2+ Factories (20/30m)",
    ]
    alignments: list[TableAlignment] = ["left", *(["right"] * (len(headers) - 1))]
    rows: list[list[str]] = [
        _economy_row(candidate["label"], candidate["economy_and_factories"]["ours"]),
    ]
    if baseline is not None:
        rows.append(_economy_row(baseline["label"], baseline["economy_and_factories"]["ours"]))
    rows.append(_economy_row(candidate["opponent"], candidate["economy_and_factories"]["opponent"]))
    if human_economy:
        rows.append(_human_economy_row(human_economy, human_standing))

    heading = (
        "### Economy Health (healthy Build Power per Metal/s band: "
        f"{HEALTHY_BUILD_POWER_PER_METAL_S_LOW:.0f}-{HEALTHY_BUILD_POWER_PER_METAL_S_HIGH:.0f})"
    )
    return [heading, "", *aligned_table(headers, rows, alignments), ""]


def _render_empty_factory_table(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    reference: Mapping[str, Any],
) -> list[str]:
    human_economy = reference.get("economy_and_factories", {})
    headers = [
        "Group",
        "Tier 1 Empty 0-10m (%)",
        "Tier 1 Empty 10-20m (%)",
        "Tier 1 Empty 20m+ (%)",
        "Tier 2+ Empty 10-20m (%)",
        "Tier 2+ Empty 20-30m (%)",
        "Tier 2+ Empty 20-30m (pre-Gantry %)",
        "Tier 2+ Empty 30m+ (%)",
    ]
    alignments: list[TableAlignment] = ["left", *(["right"] * (len(headers) - 1))]
    rows: list[list[str]] = [
        _factory_row(candidate["label"], candidate["economy_and_factories"]["ours"]),
    ]
    if baseline is not None:
        rows.append(_factory_row(baseline["label"], baseline["economy_and_factories"]["ours"]))
    rows.append(_factory_row(candidate["opponent"], candidate["economy_and_factories"]["opponent"]))
    if human_economy.get("empty_factory_pct"):
        rows.append(_factory_row("Human 8v8 (ref)", human_economy))

    return [
        "### Empty Factory Time (% of standing factory-minutes idle)",
        "",
        *aligned_table(headers, rows, alignments),
        "",
    ]


def _economy_row(label: str, economy: Mapping[str, Any]) -> list[str]:
    return [
        label,
        _format_number(economy["metal_produced_20m_k"], 0),
        _format_number(economy["metal_produced_30m_k"], 0),
        _format_percent(economy["metal_overflow_pct"]),
        _format_percent(economy["metal_stall_10_20m_pct"]),
        _format_percent(economy["energy_stall_10_20m_pct"]),
        _format_number(economy["build_power_per_metal_s_20m"], 1),
        _format_number(economy["build_power_per_metal_s_30m"], 1),
        _format_slash_pair(
            _format_number(economy["factory_t1_count_20m"]),
            _format_number(economy["factory_t1_count_30m"]),
        ),
        _format_slash_pair(
            _format_number(economy["factory_t2plus_count_20m"]),
            _format_number(economy["factory_t2plus_count_30m"]),
        ),
    ]


def _human_economy_row(
    human_economy: Mapping[str, Any], human_standing: Mapping[str, Any]
) -> list[str]:
    build_power_20m = human_economy.get("build_power_per_metal_s_20m") or {}
    build_power_30m = human_economy.get("build_power_per_metal_s_30m") or {}
    tier1_factories_20m = (human_standing.get("20") or {}).get("factory_t1_count_mean")
    tier1_factories_30m = (human_standing.get("30") or {}).get("factory_t1_count_mean")
    tier2_factories_20m = (human_standing.get("20") or {}).get("factory_t2plus_count_mean")
    tier2_factories_30m = (human_standing.get("30") or {}).get("factory_t2plus_count_mean")
    return [
        "Human 8v8 (ref)",
        _format_number((human_economy.get("metal_produced_20m_k") or {}).get("mean"), 0),
        _format_number((human_economy.get("metal_produced_30m_k") or {}).get("mean"), 0),
        _format_percent(human_economy.get("metal_overflow_pct")),
        _format_percent(human_economy.get("metal_stall_10_20m_pct")),
        _format_percent(human_economy.get("energy_stall_10_20m_pct")),
        f"{build_power_20m.get('mean', 0):.1f} "
        f"({build_power_20m.get('p25', 0):.0f}-{build_power_20m.get('p75', 0):.0f})",
        f"{build_power_30m.get('mean', 0):.1f} "
        f"({build_power_30m.get('p25', 0):.0f}-{build_power_30m.get('p75', 0):.0f})",
        _format_slash_pair(
            _format_number(tier1_factories_20m), _format_number(tier1_factories_30m)
        ),
        _format_slash_pair(
            _format_number(tier2_factories_20m), _format_number(tier2_factories_30m)
        ),
    ]


def _factory_row(label: str, economy: Mapping[str, Any]) -> list[str]:
    empty = economy.get("empty_factory_pct") or {}
    tier1_empty = empty.get("T1", {})
    tier2_empty = empty.get("T2+", {})
    return [
        label,
        _format_percent(tier1_empty.get("0-10")),
        _format_percent(tier1_empty.get("10-20")),
        _format_percent(tier1_empty.get("20+")),
        _format_percent(tier2_empty.get("10-20")),
        _format_percent(tier2_empty.get("20-30")),
        _format_percent(economy.get("empty_t2plus_20_30m_pre_gantry_pct")),
        _format_percent(tier2_empty.get("30+")),
    ]


def _render_section_milestones(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    reference: Mapping[str, Any],
) -> list[str]:
    lines = [
        "## 4. Game Milestones Timeline (reached median [P10-P90], % reached; "
        "eligible censored median when misses occur)",
        "",
    ]
    human_milestones = reference.get("milestones_min", {})
    show_push = candidate["milestones_min"]["push_telemetry_games"] > 0 or (
        baseline is not None and baseline["milestones_min"]["push_telemetry_games"] > 0
    )

    headers = ["Milestone", candidate["label"]]
    if baseline is not None:
        headers.append(baseline["label"])
    headers.extend([candidate["opponent"], "Human 8v8 (ref, >= 25m)"])
    alignments: list[TableAlignment] = ["left", *(["right"] * (len(headers) - 1))]

    rows: list[list[str]] = []
    for milestone_key, title in MILESTONE_SPECS:
        if milestone_key == "first_push" and not show_push:
            continue
        row = [title, _format_milestone(candidate["milestones_min"]["ours"].get(milestone_key))]
        if baseline is not None:
            row.append(_format_milestone(baseline["milestones_min"]["ours"].get(milestone_key)))
        if milestone_key == "first_push":
            row.extend(["-", "-"])
        else:
            row.append(
                _format_milestone(candidate["milestones_min"]["opponent"].get(milestone_key))
            )
            row.append(_format_milestone(human_milestones.get(milestone_key)))
        rows.append(row)

    lines.extend(aligned_table(headers, rows, alignments))
    lines.append("")
    return lines


def _render_section_roles(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    reference: Mapping[str, Any],
) -> list[str]:
    lines = [
        "## 5. Role Totals and Per-Seat Commander Losses by Map",
        "",
        "Army, extractors, and turrets are summed across all seats of each role; "
        "Commanders Lost (/seat) is normalized per participating seat.",
        "",
    ]
    candidate_roles = candidate["roles_by_map"]["ours"]
    baseline_roles = baseline["roles_by_map"]["ours"] if baseline else {}
    opponent_roles = candidate["roles_by_map"]["opponent"]
    human_roles = reference.get("roles_by_map", {})

    for map_name in sorted(candidate_roles):
        lines.extend([f"### {short_map_name(map_name)}", ""])
        if baseline is None:
            table_lines = _render_roles_single_arm_table(
                candidate_roles[map_name],
                opponent_roles.get(map_name) or {},
                human_roles.get(map_name) or {},
            )
        else:
            table_lines = _render_roles_comparison_table(
                candidate_roles[map_name],
                baseline_roles.get(map_name) or {},
                human_roles.get(map_name) or {},
            )
        lines.extend(table_lines)
        lines.append("")
    return lines


def _render_roles_single_arm_table(
    candidate_map_roles: Mapping[str, Mapping[str, Any]],
    opponent_map_roles: Mapping[str, Mapping[str, Any]],
    human_map_roles: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    headers = [
        "Role",
        "Seats",
        "Army 20m (k)",
        "Army 30m (k)",
        "Extractors 20m",
        "Empty Tier 2+ (%)",
        "Turrets 20/30m (k)",
        "Commanders Lost (/seat)",
        "Human Cmdr Lost (/seat)",
        "Opp Army 20m (k)",
        "Human Army 20m (k)",
    ]
    alignments: list[TableAlignment] = ["left", *(["right"] * (len(headers) - 1))]
    rows: list[list[str]] = []
    for role_name in sorted(candidate_map_roles):
        candidate_role = candidate_map_roles[role_name]
        opponent_role = opponent_map_roles.get(role_name) or {}
        human_role = human_map_roles.get(role_name) or {}
        rows.append(
            [
                role_name.title(),
                _format_number(candidate_role.get("seats_per_game"), 1),
                _format_number(candidate_role["fighting_army_20m_k"]),
                _format_number(candidate_role["fighting_army_30m_k"]),
                _format_number(candidate_role["extractors_20m"]),
                _format_percent(candidate_role["empty_t2plus_factory_pct"]),
                _format_slash_pair(
                    _format_number(candidate_role["turret_metal_20m_k"]),
                    _format_number(candidate_role["turret_metal_30m_k"]),
                ),
                _format_number(candidate_role.get("commanders_lost_per_seat_per_game"), 2),
                _format_number(human_role.get("commanders_lost_per_seat_per_game"), 2),
                _format_number(opponent_role.get("fighting_army_20m_k")),
                _format_number(human_role.get("fighting_army_20m_k")),
            ]
        )
    return aligned_table(headers, rows, alignments)


def _render_roles_comparison_table(
    candidate_map_roles: Mapping[str, Mapping[str, Any]],
    baseline_map_roles: Mapping[str, Mapping[str, Any]],
    human_map_roles: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    headers = [
        "Role",
        "Seats",
        "Army 20m (k, Cand vs Base)",
        "Army 30m (k, Cand vs Base)",
        "Extractors 20m (Cand vs Base)",
        "Empty Tier 2+ (%, Cand vs Base)",
        "Turrets 30m (k, Cand vs Base)",
        "Commanders Lost (/seat, Cand vs Base)",
        "Human Cmdr Lost (/seat)",
    ]
    alignments: list[TableAlignment] = ["left", *(["right"] * (len(headers) - 1))]
    rows: list[list[str]] = []
    for role_name in sorted(candidate_map_roles):
        candidate_role = candidate_map_roles[role_name]
        baseline_role = baseline_map_roles.get(role_name) or {}
        human_role = human_map_roles.get(role_name) or {}
        rows.append(
            [
                role_name.title(),
                _format_number(candidate_role.get("seats_per_game"), 1),
                _format_comparison(
                    _format_number(candidate_role["fighting_army_20m_k"]),
                    _format_number(baseline_role.get("fighting_army_20m_k")),
                ),
                _format_comparison(
                    _format_number(candidate_role["fighting_army_30m_k"]),
                    _format_number(baseline_role.get("fighting_army_30m_k")),
                ),
                _format_comparison(
                    _format_number(candidate_role["extractors_20m"]),
                    _format_number(baseline_role.get("extractors_20m")),
                ),
                _format_comparison(
                    _format_percent(candidate_role["empty_t2plus_factory_pct"]),
                    _format_percent(baseline_role.get("empty_t2plus_factory_pct")),
                ),
                _format_comparison(
                    _format_number(candidate_role["turret_metal_30m_k"]),
                    _format_number(baseline_role.get("turret_metal_30m_k")),
                ),
                _format_comparison(
                    _format_number(candidate_role.get("commanders_lost_per_seat_per_game"), 2),
                    _format_number(baseline_role.get("commanders_lost_per_seat_per_game"), 2),
                ),
                _format_number(human_role.get("commanders_lost_per_seat_per_game"), 2),
            ]
        )
    return aligned_table(headers, rows, alignments)


def _render_section_fights(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
) -> list[str]:
    lines = ["## 6. Single-Raid and Skirmish Breakdown (Domain x Engagement Type)", ""]
    candidate_fights = candidate["fights"]
    baseline_fights = baseline["fights"] if baseline else None

    if candidate_fights["observed_games"] == 0 and (
        baseline_fights is None or baseline_fights["observed_games"] == 0
    ):
        lines.extend(
            ["Local fight data unavailable (state.hits.parquet / state.units.parquet absent).", ""]
        )
        return lines

    if candidate_fights["total_episodes"] == 0 and (
        baseline_fights is None or baseline_fights["total_episodes"] == 0
    ):
        lines.extend(["Zero local fight episodes observed across available games.", ""])
        return lines

    alignments: list[TableAlignment] = [
        "left",
        "right",
        "right",
        "right",
        "right",
        "right",
        "right",
    ]
    if baseline_fights is None:
        headers = [
            "Domain and Engagement",
            "Fights (n)",
            "Fights / game",
            "Local Exchange (%)",
            "Own Extractors Lost / Fight",
            "Own Structures Lost / Fight",
            "Net Local Army Change 30s (metal)",
        ]
        rows = _build_single_arm_fight_rows(candidate_fights)
    else:
        headers = [
            "Domain and Engagement",
            "Fights (n, Cand vs Base)",
            "Fights / game (Cand vs Base)",
            "Local Exchange % (Cand vs Base)",
            "Own Extractors Lost / Fight (Cand vs Base)",
            "Own Structures Lost / Fight (Cand vs Base)",
            "Net Local Army Change 30s metal (Cand vs Base)",
        ]
        rows = _build_comparison_fight_rows(candidate_fights, baseline_fights)

    lines.extend(aligned_table(headers, rows, alignments))
    lines.append("")
    return lines


def _build_single_arm_fight_rows(candidate_fights: Mapping[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for domain, engagement, label in FIGHT_BUCKETS:
        bucket = candidate_fights["by_bucket"][f"{domain}:{engagement}"]
        if bucket["count"] > 0:
            rows.append([label, *_format_fight_metrics(bucket)])
    for domain in FIGHT_DOMAINS:
        domain_stats = candidate_fights["by_domain"][domain]
        if domain_stats["count"] > 0:
            rows.append([f"Domain Total: {domain.title()}", *_format_fight_metrics(domain_stats)])
    return rows


def _build_comparison_fight_rows(
    candidate_fights: Mapping[str, Any],
    baseline_fights: Mapping[str, Any],
) -> list[list[str]]:
    rows: list[list[str]] = []
    for domain, engagement, label in FIGHT_BUCKETS:
        bucket_key = f"{domain}:{engagement}"
        candidate_bucket = candidate_fights["by_bucket"][bucket_key]
        baseline_bucket = baseline_fights["by_bucket"][bucket_key]
        if candidate_bucket["count"] > 0 or baseline_bucket["count"] > 0:
            rows.append(
                [label, *_format_fight_comparison_metrics(candidate_bucket, baseline_bucket)]
            )
    for domain in FIGHT_DOMAINS:
        candidate_domain = candidate_fights["by_domain"][domain]
        baseline_domain = baseline_fights["by_domain"][domain]
        if candidate_domain["count"] > 0 or baseline_domain["count"] > 0:
            rows.append(
                [
                    f"Domain Total: {domain.title()}",
                    *_format_fight_comparison_metrics(candidate_domain, baseline_domain),
                ]
            )
    return rows


def _format_fight_metrics(bucket: Mapping[str, Any]) -> list[str]:
    return [
        str(int(bucket.get("count") or 0)),
        _format_number(bucket["engagements_per_game"]),
        _format_percent(bucket["local_exchange_pct"]),
        _format_number(bucket["extractors_lost_per_engagement"], 2),
        _format_number(bucket["structures_lost_per_engagement"], 2),
        _format_signed_integer(bucket.get("net_local_army_change_30s_metal")),
    ]


def _format_fight_comparison_metrics(
    candidate_bucket: Mapping[str, Any],
    baseline_bucket: Mapping[str, Any],
) -> list[str]:
    return [
        _format_comparison(candidate_cell, baseline_cell)
        for candidate_cell, baseline_cell in zip(
            _format_fight_metrics(candidate_bucket),
            _format_fight_metrics(baseline_bucket),
            strict=True,
        )
    ]


def _render_governor(arm: Mapping[str, Any], *, comparison: bool) -> list[str]:
    health = arm.get("governor") or {}
    phases = health.get("phases")
    if not phases:
        return []
    label = f" ({arm['label']})" if comparison else ""
    lines = [f"### Governor & APM by Phase{label}", ""]
    headers = [
        "Phase",
        "Whole / rows",
        "APM",
        "Human 30-40",
        ">=60 APM",
        "Deferred",
        ">=1 s",
        ">=3 s",
        "Max (s)",
        "Solo",
    ]
    rows = []
    for name in ("0-10m", "10-20m", "20-30m", "30-45m", "20m+", "Overall"):
        if name not in phases:
            continue
        phase = phases[name]
        human = health["human_apm"].get("20-45m" if name == "20m+" else name)
        rows.append(
            [
                name,
                f"{phase['whole_minutes']} / {phase['rows']}",
                _format_number(phase["apm"]),
                _format_number(human) if name != "Overall" else "-",
                _format_percent(phase["busy_pct"]),
                _format_percent(phase["deferred_pct"]),
                _format_percent(phase["wait_1s_pct"]),
                _format_percent(phase["wait_3s_pct"]),
                _format_number(phase["max_wait_s"], 2),
                _format_percent(phase["single_gesture_pct"]),
            ]
        )
    lines.extend(aligned_table(headers, rows, ["left"] + ["right"] * (len(headers) - 1)))
    lines.append("")
    if health["mean_seat_apm"] is not None:
        lines.append(
            f"- Whole-game APM (equal weight per seat): {health['mean_seat_apm']:.1f} "
            f"vs Human 30-40 {health['human_apm']['Overall']:.1f}."
        )
    if checked := health["checked_seats"]:
        lines.append(
            f"- Rolling caps and governor accounting: {checked - health['violations']}/{checked} "
            "seats passed."
        )
    if starts := health["late_retreats"]:
        empty = health["empty_budget"]
        lines.append(
            f"- 20m+ retreats: {empty:,}/{starts:,} ({empty / starts:.1%}) started without "
            f"budget for another action, {starts - empty:,} ({1 - empty / starts:.1%}) with it. "
            "A shortage alone cannot prove a missed move."
        )
    elif health["retreat_seats"]:
        lines.append("- No 20m+ retreats in verified seats.")
    lines.append("")
    periods = [p for p in ("Overall", "20m+") if phases.get(p, {}).get("by_recipient")]
    if not periods:
        return lines
    lines.extend([f"### Commands and Deferrals by Recipient{label}", ""])
    headers = ["Recipient"]
    for period in periods:
        headers.extend([f"{period} seen", "Deferred", "Mean wait (s)"])
    rows = []
    for name in phases[periods[0]]["by_recipient"]:
        cells = [name]
        for period in periods:
            split = phases[period]["by_recipient"][name]
            low = _format_number(split["mean_wait_min_s"], 2)
            high = _format_number(split["mean_wait_max_s"], 2)
            wait = low if low == high else f"{low}-{high}"
            cells.extend(
                [_format_percent(split["seen_pct"]), _format_percent(split["deferred_pct"]), wait]
            )
        rows.append(cells)
    lines.extend(aligned_table(headers, rows, ["left"] + ["right"] * (len(headers) - 1)))
    lines.extend(
        [
            "",
            "Ranges bound the mean wait among delayed sends. Only the combined count of delayed "
            "sends is logged.",
            "",
        ]
    )
    return lines


# --- Private helpers: Table alignment and value formatting


def _escape_cell(text: str) -> str:
    normalized = " ".join(text.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    return normalized.replace("|", "\\|")


def _pad_cell(text: str, width: int, alignment: TableAlignment) -> str:
    return text.rjust(width) if alignment == "right" else text.ljust(width)


def _format_table_row(
    cells: Sequence[str],
    column_widths: Sequence[int],
    alignments: Sequence[TableAlignment],
) -> str:
    padded_cells = [
        _pad_cell(cell, width, alignment)
        for cell, width, alignment in zip(cells, column_widths, alignments, strict=True)
    ]
    return "| " + " | ".join(padded_cells) + " |"


def aligned_table(
    headers: Sequence[str],
    rows: Iterable[Sequence[str]],
    alignments: Sequence[TableAlignment],
) -> list[str]:
    """Format a plain-ASCII Markdown table with equal-width padded columns."""
    escaped_headers = [_escape_cell(header) for header in headers]
    materialized_rows = [[_escape_cell(cell) for cell in row] for row in rows]
    if materialized_rows:
        column_widths = [
            max(len(header), *(len(cell) for cell in column), _MIN_TABLE_COLUMN_WIDTH)
            for header, column in zip(
                escaped_headers, zip(*materialized_rows, strict=True), strict=True
            )
        ]
    else:
        column_widths = [max(len(header), _MIN_TABLE_COLUMN_WIDTH) for header in escaped_headers]

    header_line = _format_table_row(escaped_headers, column_widths, alignments)
    separator_cells = [
        ("-" * (width - 1) + ":") if alignment == "right" else ("-" * width)
        for width, alignment in zip(column_widths, alignments, strict=True)
    ]
    separator_line = "| " + " | ".join(separator_cells) + " |"
    body_lines = [_format_table_row(row, column_widths, alignments) for row in materialized_rows]
    return [header_line, separator_line, *body_lines]


def _clean_group_label(group: str) -> str:
    if group.startswith("Map: "):
        return f"Map: {short_map_name(group.removeprefix('Map: '))}"
    return group


def _format_win_loss_draw(entry: Mapping[str, Any] | None) -> str:
    if entry is None:
        return "-"
    wilson_low, wilson_high = entry["wilson95_pct"]
    return (
        f"{entry['wins']}-{entry['losses']}-{entry['draws']} ({wilson_low:.0f}%-{wilson_high:.0f}%)"
    )


def _format_commanders_lost(entry: Mapping[str, Any] | None) -> str:
    if entry is None:
        return "-"
    return (
        f"{entry['opponent_commanders_lost_per_game']:.2f} / "
        f"{entry['own_commanders_lost_per_game']:.2f}"
    )


def _format_duration_minutes(entry: Mapping[str, Any] | None) -> str:
    if entry is None:
        return "-"
    return f"{entry['median_duration_min']:.1f}m"


def _format_milestone(entry: Mapping[str, Any] | None) -> str:
    if entry is None:
        return "-"
    if entry.get("reached_pct") is None:
        return "Unavailable"
    if entry.get("p50") is None:
        return f"Never ({entry['reached_pct']:.0f}%)"
    base = (
        f"{entry['p50']:.1f}m ({entry['p10']:.1f}-{entry['p90']:.1f}m), {entry['reached_pct']:.0f}%"
    )
    if int(entry.get("eligible_missed") or 0) <= 0:
        return base
    censored_p50 = entry.get("censored_p50_min")
    if isinstance(censored_p50, int | float):
        return f"{base} [elig p50 {censored_p50:.1f}m]"
    deadline = entry.get("deadline_min")
    if isinstance(deadline, int | float):
        return f"{base} [elig p50 >{deadline:.0f}m]"
    return base


def _format_number(value: float | None, ndigits: int = 1) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:.{ndigits}f}"


def _format_percent(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:.1f}%"


def _format_signed_integer(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:+.0f}"


def _format_comparison(left: str, right: str) -> str:
    return f"{left} vs {right}"


def _format_slash_pair(left: str, right: str) -> str:
    return f"{left} / {right}"
