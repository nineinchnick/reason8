"""Deterministic red-flag checks, explicit check outcomes, and coverage diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from reason8.evaluation.diagnose_coverage import (
    list_partial_coverage as list_partial_coverage,
)
from reason8.evaluation.diagnose_coverage import (
    short_map_name as short_map_name,
)
from reason8.evaluation.diagnose_sql import FIGHT_BUCKETS, FRAMES_PER_MINUTE

type CheckStatus = Literal["passed", "flagged", "not_evaluated"]

# Standalone macro, economy, milestone, and role floors/ceilings are calibrated against the
# regenerated 60-game human 8v8 reference so healthy human 8v8 play passes every standalone
# macro/economy/milestone/role check, while baseline-relative checks catch regressions
# against a matched baseline arm. (human_reference.json has no fight section.)
FIGHTING_ARMY_10M_MIN_K_METAL = 10.0
FIGHTING_ARMY_10M_MAX_DROP_SHARE = 0.15
FIGHTING_ARMY_20M_MIN_K_METAL = 30.0
FIGHTING_ARMY_20M_MAX_DROP_SHARE = 0.20

EMPTY_TIER2_FACTORY_10_20M_MAX_PERCENT = 40
EMPTY_TIER2_FACTORY_20_30M_MAX_PERCENT = 40
EMPTY_TIER2_FACTORY_BASELINE_DELTA_PERCENT = 10.0
EMPTY_TIER2_FACTORY_BASELINE_MIN_PERCENT = 20

METAL_STALL_10_20M_MAX_PERCENT = 35.0
# Build Power per Metal/s leaves factories and resurrection units out. Each ceiling sits just
# above the highest human side of the reference replays: 68.4 at 20:00 (120 sides) and 74.5 at
# 30:00 (74 sides). Means at 20:00 and 30:00: human 49.1 and 53.6, Stock BARb 57.5 and 53.6,
# Shipped v4 58.4 and 81.4.
BUILD_POWER_PER_METAL_S_20M_MAX = 70.0
BUILD_POWER_PER_METAL_S_30M_MAX = 75.0
# Spans the human P25-P75 (44-54 at 20:00, 48-59 at 30:00) and the Stock BARb means.
HEALTHY_BUILD_POWER_PER_METAL_S_LOW = 40.0
HEALTHY_BUILD_POWER_PER_METAL_S_HIGH = 60.0

TIER2_FACTORY_MAX_MINUTES = 8.0
TIER2_EXTRACTOR_MAX_MINUTES = 11.0
ADVANCED_FUSION_MAX_MINUTES = 26.0
ADVANCED_FUSION_MIN_REACHED_PERCENT = 70
GANTRY_MIN_REACHED_PERCENT = 50
GANTRY_MAX_MINUTES = 28.0

# Local fight alert lines are pragmatic thresholds (not calibrated from human_reference.json):
# >= 5 fights filters small-sample noise; < 45% land skirmish catches below-even head-to-head
# trades; < 35% land eco raid catches severe asymmetric defense losses; < 40% sea catches
# weak naval trades; <= -250 metal catches meaningful local army collapse over 30 s.
FIGHT_MIN_EPISODES = 5
LAND_SKIRMISH_MIN_EXCHANGE_PERCENT = 45.0
LAND_RAID_MIN_EXCHANGE_PERCENT = 35.0
SEA_FIGHT_MIN_EXCHANGE_PERCENT = 40.0
FIGHT_LOCAL_ARMY_CHANGE_ALERT_METAL = -250.0

SEAT_EMPTY_TIER2_FACTORY_MAX_PERCENT = 45
SEAT_MIN_TIER2_STANDING_MINUTES_PER_GAME = 1.0
SEAT_ARMY_20M_MIN_BASELINE_K_METAL = 1.0
SEAT_ARMY_20M_MIN_BASELINE_SHARE = 0.65

# Per-seat combat commander loss ceiling is strictly below 1.0:
# min(0.85, max(0.50, 1.25 * human_combat_rate)) when human role data exists (0.75 fallback),
# OR baseline_role_rate + 0.35 when a baseline is present.
SEAT_COMMANDERS_LOST_FLOOR_PER_SEAT = 0.50
SEAT_COMMANDERS_LOST_CAP_PER_SEAT = 0.85
SEAT_COMMANDERS_LOST_UNKNOWN_ROLE_CEILING = 0.75
SEAT_COMMANDERS_LOST_HUMAN_MULTIPLIER = 1.25
SEAT_COMMANDERS_LOST_BASELINE_DELTA = 0.35

MILESTONE_DEADLINE_FRAMES: dict[str, int] = {
    "first_t2_fac": int(TIER2_FACTORY_MAX_MINUTES * FRAMES_PER_MINUTE),
    "first_t2_mex": int(TIER2_EXTRACTOR_MAX_MINUTES * FRAMES_PER_MINUTE),
    "first_afus": int(ADVANCED_FUSION_MAX_MINUTES * FRAMES_PER_MINUTE),
    "first_gantry_fin": int(GANTRY_MAX_MINUTES * FRAMES_PER_MINUTE),
}

# 22 is 60% of the human 30-40 opening mean (36.59). A quarter of late
# submissions or minutes separates persistent pressure from isolated bursts:
# the audit saw 20% deferred and 22% with 3-second waits at 10-20m, then
# 31% and 40% after 20m. Any failed budget check breaks the live contract.
OPENING_APM_FLOOR = 22
LATE_PRESSURE_PERCENT = 25

_ALERT_LOCAL_CHANGE_DOMAINS = frozenset({"land", "air", "sea", "all"})


@dataclass(frozen=True, kw_only=True)
class RedFlag:
    """One deterministic diagnostic red flag raised on the candidate run."""

    category: str
    metric: str
    value: float | None
    threshold: str
    message: str


@dataclass(frozen=True, kw_only=True)
class CheckOutcome:
    """Explicit evaluation status of one deterministic red-flag check."""

    category: str
    metric: str
    status: CheckStatus
    reason: str | None = None


@dataclass
class _CheckRecorder:
    flags: list[RedFlag] = field(default_factory=list)
    outcomes: list[CheckOutcome] = field(default_factory=list)

    def passed(self, category: str, metric: str) -> None:
        self.outcomes.append(CheckOutcome(category=category, metric=metric, status="passed"))

    def skipped(self, category: str, metric: str, reason: str) -> None:
        self.outcomes.append(
            CheckOutcome(category=category, metric=metric, status="not_evaluated", reason=reason)
        )

    def flagged(self, flag: RedFlag) -> None:
        self.flags.append(flag)
        self.outcomes.append(
            CheckOutcome(category=flag.category, metric=flag.metric, status="flagged")
        )


@dataclass(frozen=True, kw_only=True)
class _SeatContext:
    map_name: str
    role_name: str
    role_label: str
    stats: Mapping[str, Any]


@dataclass(frozen=True, kw_only=True)
class _EmptyFactorySpec:
    category: str
    metric: str
    subject: str
    empty_percent: float | None
    baseline_percent: float | None
    human_percent: float | None
    standing_frames: int | None
    busy_frames: int | None
    max_percent: int
    threshold: str
    not_evaluated_reason: str


def evaluate_checks(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None = None,
    *,
    raw_candidate: Mapping[str, Any] | None = None,
    raw_baseline: Mapping[str, Any] | None = None,
    matched: Mapping[str, Any] | None = None,
    human_reference: Mapping[str, Any] | None = None,
) -> tuple[list[RedFlag], list[CheckOutcome]]:
    """Evaluate all deterministic red-flag checks and record explicit pass/flag/skip outcomes."""
    recorder = _CheckRecorder()
    cand = raw_candidate or candidate
    base = raw_baseline or baseline
    reference = human_reference or {}
    human_economy = reference.get("economy_and_factories") or {}
    cand_standing = cand["standing_metal_k"]["ours"]
    cand_economy = cand["economy_and_factories"]["ours"]

    _check_army_flags(
        recorder,
        cand_standing,
        base["standing_metal_k"]["ours"] if base is not None else {},
        matched_standing=(matched or {}).get("standing"),
        human_standing=reference.get("standing_metal_k") or {},
    )
    _check_factory_flags(
        recorder,
        cand_economy,
        base["economy_and_factories"]["ours"] if base is not None else None,
        human_economy=human_economy,
    )
    _check_metal_stall_flag(recorder, cand_economy, human_economy=human_economy)
    _check_build_power_flags(
        recorder,
        cand_standing,
        cand_economy,
        coverage=candidate.get("coverage") or {},
        human_economy=human_economy,
    )
    _check_milestone_flags(
        recorder,
        candidate["milestones_min"]["ours"],
        human_milestones=reference.get("milestones_min") or {},
    )
    _check_fight_flags(recorder, cand["fights"])
    _check_seat_flags(
        recorder,
        cand["roles_by_map"]["ours"],
        base["roles_by_map"]["ours"] if base is not None else None,
        matched_roles=(matched or {}).get("roles_20m"),
        human_roles=reference.get("roles_by_map") or {},
    )
    if "governor" in candidate:
        _check_governor(recorder, candidate["governor"])
    return recorder.flags, recorder.outcomes


def summarize_check_outcomes(
    outcomes: Sequence[CheckOutcome | Mapping[str, Any]],
) -> dict[str, int]:
    """Count total, evaluated, passed, flagged, and not-evaluated diagnostic checks."""
    counts = {"passed": 0, "flagged": 0, "not_evaluated": 0}
    for outcome in outcomes:
        status = outcome.status if isinstance(outcome, CheckOutcome) else outcome["status"]
        counts[status] += 1
    evaluated = counts["passed"] + counts["flagged"]
    return {"total": evaluated + counts["not_evaluated"], "evaluated": evaluated, **counts}


def list_skipped_checks(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None = None,
    *,
    matched: Mapping[str, Any] | None = None,
    partial_coverage: Sequence[Mapping[str, Any]] | None = None,
    check_outcomes: Sequence[CheckOutcome | Mapping[str, Any]] | None = None,
) -> list[str]:
    """List red-flag checks that were not evaluated or ran on partial coverage."""
    outcomes = (
        check_outcomes
        if check_outcomes is not None
        else evaluate_checks(candidate, baseline, matched=matched)[1]
    )
    notes = [
        reason
        for outcome in outcomes
        if (outcome.status if isinstance(outcome, CheckOutcome) else outcome["status"])
        == "not_evaluated"
        and (
            reason := outcome.reason if isinstance(outcome, CheckOutcome) else outcome.get("reason")
        )
    ]
    partials = (
        partial_coverage
        if partial_coverage is not None
        else list_partial_coverage(candidate, baseline, matched=matched)
    )
    notes.extend(str(item["note"]) for item in partials)
    return list(dict.fromkeys(notes))


# --- Private helpers: Deterministic red flags and outcomes


def _check_governor(recorder: _CheckRecorder, health: Mapping[str, Any]) -> None:
    phases = health["phases"]
    opening = phases.get("0-10m", {}).get("apm")
    late = phases.get("20m+", {})
    missing = "Governor checks skipped (no usable governor_minute records)."
    for metric, value, threshold, triggered, message, reason in (
        (
            "opening_apm",
            opening,
            f"< {OPENING_APM_FLOOR}",
            opening is not None and opening < OPENING_APM_FLOOR,
            "0-10m APM (Human 30-40 mean 36.6)",
            "Opening APM check skipped (no complete 0-10m opening).",
        ),
        (
            "late_deferred_pct",
            late.get("deferred_pct"),
            f">= {LATE_PRESSURE_PERCENT}%",
            (late.get("deferred_pct") or 0) >= LATE_PRESSURE_PERCENT,
            "20m+ commands deferred",
            "Late deferral check skipped (no commands seen at 20m+).",
        ),
        (
            "late_wait_3s_pct",
            late.get("wait_3s_pct"),
            f">= {LATE_PRESSURE_PERCENT}%",
            late.get("wait_3s_pct", 0) >= LATE_PRESSURE_PERCENT,
            "20m+ seat-minutes with a wait >= 3 s",
            "Late stall check skipped (no seat-minutes at 20m+).",
        ),
        (
            "governor_violations",
            health["violations"] if health["checked_seats"] else None,
            "> 0",
            health["violations"] > 0,
            "Seats failing rolling caps or governor accounting",
            "Governor compliance unchecked (need defer mode, action frames and totals).",
        ),
    ):
        if value is None or (metric == "opening_apm" and not health["complete_openings"]):
            if not phases:
                reason = missing
            elif not late and metric.startswith("late_"):
                reason = "Late governor checks skipped (no seat-minutes at 20m+)."
            recorder.skipped("governor", metric, reason)
            continue
        if not triggered:
            recorder.passed("governor", metric)
            continue
        unit = "%" if metric.endswith("_pct") else ""
        recorder.flagged(
            RedFlag(
                category="governor",
                metric=metric,
                value=value,
                threshold=threshold,
                message=f"{message}: {value:.2f}{unit} (alert {threshold}).",
            )
        )


def _check_army_flags(
    recorder: _CheckRecorder,
    candidate_standing: Mapping[str, Any],
    baseline_standing: Mapping[str, Any],
    *,
    matched_standing: Mapping[str, Any] | None,
    human_standing: Mapping[str, Any],
) -> None:
    for minute_key, min_army_k, max_drop_share, clock_label in (
        ("10", FIGHTING_ARMY_10M_MIN_K_METAL, FIGHTING_ARMY_10M_MAX_DROP_SHARE, "10:00"),
        ("20", FIGHTING_ARMY_20M_MIN_K_METAL, FIGHTING_ARMY_20M_MAX_DROP_SHARE, "20:00"),
    ):
        metric_name = f"fighting_army_{minute_key}m_k"
        candidate_army_k = (candidate_standing.get(minute_key) or {}).get("fighting_army_k")
        if candidate_army_k is None:
            recorder.skipped(
                "army_starvation",
                metric_name,
                f"{clock_label} fighting army check not evaluated "
                f"(no games reached {clock_label}).",
            )
            continue

        below_floor = candidate_army_k < min_army_k
        if matched_standing is not None and minute_key in matched_standing:
            matched_cp = matched_standing[minute_key]
            compared_cand_k = matched_cp.get("candidate_fighting_army_k")
            compared_base_k = matched_cp.get("baseline_fighting_army_k")
            matched_games = int(matched_cp.get("matched_games") or 0)
        else:
            compared_cand_k = candidate_army_k
            compared_base_k = (baseline_standing.get(minute_key) or {}).get("fighting_army_k")
            matched_games = 0

        below_baseline = (
            compared_cand_k is not None
            and compared_base_k is not None
            and compared_base_k > 0.0
            and (compared_base_k - compared_cand_k) / compared_base_k > max_drop_share
        )
        if not (below_floor or below_baseline):
            recorder.passed("army_starvation", metric_name)
            continue

        human_army = (human_standing.get(minute_key) or {}).get("fighting_army") or {}
        human_note = (
            f"; human 8v8 mean {human_army['mean']:.1f}k, P25 {human_army['p25']:.1f}k"
            if isinstance(human_army.get("mean"), int | float)
            and isinstance(human_army.get("p25"), int | float)
            else ""
        )
        reasons: list[str] = []
        if below_floor:
            reasons.append(f"below {min_army_k:.0f}k metal floor")
        if below_baseline and compared_cand_k is not None and compared_base_k is not None:
            drop_percent = 100.0 * (compared_base_k - compared_cand_k) / compared_base_k
            matched_note = f" over {matched_games} matched starts" if matched_games > 0 else ""
            reasons.append(
                f"{drop_percent:.0f}% below baseline ({compared_cand_k:.1f}k vs "
                f"{compared_base_k:.1f}k{matched_note}, limit {100 * max_drop_share:.0f}%)"
            )
        recorder.flagged(
            RedFlag(
                category="army_starvation",
                metric=metric_name,
                value=round(candidate_army_k, 1),
                threshold=(
                    f">= {min_army_k:.0f}k and within {100 * max_drop_share:.0f}% of baseline"
                ),
                message=(
                    f"Fighting army starvation at {clock_label}: {candidate_army_k:.1f}k metal "
                    f"({'; '.join(reasons)}{human_note})."
                ),
            )
        )


def _exceeds_empty_percent(
    empty_percent: float | None,
    threshold_percent: int,
    *,
    standing_frames: int | None = None,
    busy_frames: int | None = None,
) -> bool:
    """Compare empty factory share against an integer percent threshold without float overshoot."""
    if standing_frames is not None and busy_frames is not None:
        return standing_frames > 0 and (
            100 * (standing_frames - busy_frames) > threshold_percent * standing_frames
        )
    return empty_percent is not None and empty_percent > float(threshold_percent)


def _evaluate_empty_factory(recorder: _CheckRecorder, spec: _EmptyFactorySpec) -> None:
    if spec.empty_percent is None or (
        spec.standing_frames is not None and spec.standing_frames <= 0
    ):
        recorder.skipped(spec.category, spec.metric, spec.not_evaluated_reason)
        return

    exceeds_absolute = _exceeds_empty_percent(
        spec.empty_percent,
        spec.max_percent,
        standing_frames=spec.standing_frames,
        busy_frames=spec.busy_frames,
    )
    exceeds_baseline = (
        spec.baseline_percent is not None
        and _exceeds_empty_percent(
            spec.empty_percent,
            EMPTY_TIER2_FACTORY_BASELINE_MIN_PERCENT,
            standing_frames=spec.standing_frames,
            busy_frames=spec.busy_frames,
        )
        and (spec.empty_percent - spec.baseline_percent)
        > EMPTY_TIER2_FACTORY_BASELINE_DELTA_PERCENT
    )
    if not (exceeds_absolute or exceeds_baseline):
        recorder.passed(spec.category, spec.metric)
        return

    reasons: list[str] = []
    if exceeds_absolute:
        reasons.append(f"above {spec.max_percent}% ceiling")
    if exceeds_baseline and spec.baseline_percent is not None:
        reasons.append(
            f"+{spec.empty_percent - spec.baseline_percent:.1f} pp vs baseline "
            f"{spec.baseline_percent:.1f}% (limit +{EMPTY_TIER2_FACTORY_BASELINE_DELTA_PERCENT:.0f}"
            f" pp above {EMPTY_TIER2_FACTORY_BASELINE_MIN_PERCENT}%)"
        )
    human_note = (
        f"; human 8v8 {spec.human_percent:.1f}%"
        if isinstance(spec.human_percent, int | float)
        else ""
    )
    recorder.flagged(
        RedFlag(
            category=spec.category,
            metric=spec.metric,
            value=round(spec.empty_percent, 1),
            threshold=spec.threshold,
            message=(
                f"{spec.subject}: {spec.empty_percent:.1f}% ({'; '.join(reasons)}{human_note})."
            ),
        )
    )


def _check_factory_flags(
    recorder: _CheckRecorder,
    candidate_economy: Mapping[str, Any],
    baseline_economy: Mapping[str, Any] | None,
    *,
    human_economy: Mapping[str, Any],
) -> None:
    empty_t2 = candidate_economy["empty_factory_pct"].get("T2+", {})
    t2_frames = (candidate_economy.get("empty_factory_frames") or {}).get("T2+", {})
    standing_10_20, busy_10_20 = t2_frames.get("10-20") or (None, None)
    standing_20_30, busy_20_30 = candidate_economy.get("pre_gantry_20_30_frames") or (None, None)
    base_empty_t2 = (baseline_economy or {}).get("empty_factory_pct", {}).get("T2+", {})
    human_empty_t2 = (human_economy.get("empty_factory_pct") or {}).get("T2+", {})
    human_pre_gantry = human_economy.get("empty_t2plus_20_30m_pre_gantry_pct")

    # 20-30m excludes post-Gantry idle time only in games finishing a Gantry before 25:00.
    for (
        metric,
        window_label,
        empty_pct,
        base_pct,
        human_pct,
        standing_frames,
        busy_frames,
        max_pct,
    ) in (
        (
            "empty_t2plus_10_20m_pct",
            "10-20m",
            empty_t2.get("10-20"),
            base_empty_t2.get("10-20"),
            human_empty_t2.get("10-20"),
            standing_10_20,
            busy_10_20,
            EMPTY_TIER2_FACTORY_10_20M_MAX_PERCENT,
        ),
        (
            "empty_t2plus_20_30m_pct",
            "20-30m (pre-Gantry)",
            candidate_economy.get("empty_t2plus_20_30m_pre_gantry_pct"),
            (baseline_economy or {}).get("empty_t2plus_20_30m_pre_gantry_pct"),
            human_pre_gantry if human_pre_gantry is not None else human_empty_t2.get("20-30"),
            standing_20_30,
            busy_20_30,
            EMPTY_TIER2_FACTORY_20_30M_MAX_PERCENT,
        ),
    ):
        _evaluate_empty_factory(
            recorder,
            _EmptyFactorySpec(
                category="empty_t2_factories",
                metric=metric,
                subject=f"Empty Tier 2+ factories in {window_label}",
                empty_percent=empty_pct,
                baseline_percent=base_pct,
                human_percent=human_pct,
                standing_frames=standing_frames,
                busy_frames=busy_frames,
                max_percent=max_pct,
                threshold=(
                    f"<= {max_pct}% (or <= baseline "
                    f"+{EMPTY_TIER2_FACTORY_BASELINE_DELTA_PERCENT:.0f} pp)"
                ),
                not_evaluated_reason=(
                    f"Empty Tier 2+ factory check in {window_label} not evaluated "
                    "(0 Tier 2+ standing factory time)."
                ),
            ),
        )


def _check_metal_stall_flag(
    recorder: _CheckRecorder,
    candidate_economy: Mapping[str, Any],
    *,
    human_economy: Mapping[str, Any],
) -> None:
    stall_percent = candidate_economy.get("metal_stall_10_20m_pct")
    if stall_percent is None:
        recorder.skipped(
            "resource_stall",
            "metal_stall_10_20m_pct",
            "10-20m metal stall check not evaluated (no usable resource samples).",
        )
        return
    if stall_percent <= METAL_STALL_10_20M_MAX_PERCENT:
        recorder.passed("resource_stall", "metal_stall_10_20m_pct")
        return

    human_stall = human_economy.get("metal_stall_10_20m_pct")
    human_note = f"; human 8v8 {human_stall:.1f}%" if isinstance(human_stall, int | float) else ""
    recorder.flagged(
        RedFlag(
            category="resource_stall",
            metric="metal_stall_10_20m_pct",
            value=round(stall_percent, 1),
            threshold=f"<= {METAL_STALL_10_20M_MAX_PERCENT:.0f}%",
            message=(
                f"Heavy metal stall in 10-20m: {stall_percent:.1f}% "
                f"(alert above {METAL_STALL_10_20M_MAX_PERCENT:.0f}%{human_note})."
            ),
        )
    )


def _check_build_power_flags(
    recorder: _CheckRecorder,
    candidate_standing: Mapping[str, Any],
    candidate_economy: Mapping[str, Any],
    *,
    coverage: Mapping[str, Any],
    human_economy: Mapping[str, Any],
) -> None:
    healthy_band = (
        f"{HEALTHY_BUILD_POWER_PER_METAL_S_LOW:.0f}-{HEALTHY_BUILD_POWER_PER_METAL_S_HIGH:.0f}"
    )
    resources_absent = coverage.get("resources_games") == 0
    for minute_key, metric_key, max_ratio, clock_label in (
        ("20", "build_power_per_metal_s_20m", BUILD_POWER_PER_METAL_S_20M_MAX, "20:00"),
        ("30", "build_power_per_metal_s_30m", BUILD_POWER_PER_METAL_S_30M_MAX, "30:00"),
    ):
        ratio_value = candidate_economy.get(metric_key)
        if ratio_value is None:
            if resources_absent:
                detail = "state.resources.parquet absent"
            elif minute_key not in candidate_standing:
                detail = f"no games reached {clock_label}"
            else:
                detail = "no positive income sample"
            recorder.skipped(
                "build_power_bloat",
                metric_key,
                f"{clock_label} Build Power / Metal/s check not evaluated ({detail}).",
            )
            continue
        if ratio_value <= max_ratio:
            recorder.passed("build_power_bloat", metric_key)
            continue

        human_bp = (human_economy.get(metric_key) or {}).get("mean")
        human_note = f"; human 8v8 mean {human_bp:.1f}" if isinstance(human_bp, int | float) else ""
        recorder.flagged(
            RedFlag(
                category="build_power_bloat",
                metric=metric_key,
                value=round(ratio_value, 1),
                threshold=f"<= {max_ratio:.0f} (healthy band {healthy_band})",
                message=(
                    f"Build-power bloat at {clock_label}: {ratio_value:.1f} Build Power per "
                    f"Metal/s (alert above {max_ratio:.0f}; healthy Human and Stock BARb band "
                    f"{healthy_band}{human_note})."
                ),
            )
        )


def _check_milestone_flags(
    recorder: _CheckRecorder,
    candidate_milestones: Mapping[str, Any],
    *,
    human_milestones: Mapping[str, Any],
) -> None:
    milestone_rules: tuple[tuple[str, str, float, int | None], ...] = (
        ("first_t2_fac", "First Tier 2 factory", TIER2_FACTORY_MAX_MINUTES, None),
        ("first_t2_mex", "First Tier 2 extractor", TIER2_EXTRACTOR_MAX_MINUTES, None),
        (
            "first_afus",
            "First Advanced Fusion",
            ADVANCED_FUSION_MAX_MINUTES,
            ADVANCED_FUSION_MIN_REACHED_PERCENT,
        ),
        (
            "first_gantry_fin",
            "First Tier 3 Gantry",
            GANTRY_MAX_MINUTES,
            GANTRY_MIN_REACHED_PERCENT,
        ),
    )
    for milestone_key, label, max_minutes, min_reached_percent in milestone_rules:
        entry = candidate_milestones.get(milestone_key) or {}
        eligible_games = int(entry.get("eligible") or 0)
        if eligible_games <= 0:
            recorder.skipped(
                "late_tech_milestone",
                milestone_key,
                f"{label} milestone check not evaluated (no games reached its deadline).",
            )
            continue
        reached_games = int(entry.get("eligible_reached") or 0)
        missed_games = int(entry.get("eligible_missed") or 0)
        censored_frames = entry.get("censored_p50_frames")
        is_late = (
            censored_frames is None or censored_frames > MILESTONE_DEADLINE_FRAMES[milestone_key]
        )
        is_rare = (
            min_reached_percent is not None
            and 100 * reached_games < min_reached_percent * eligible_games
        )
        if not (is_late or is_rare):
            recorder.passed("late_tech_milestone", milestone_key)
            continue

        median_minutes = (
            round(censored_frames / FRAMES_PER_MINUTE, 1) if censored_frames is not None else None
        )
        human_entry = human_milestones.get(milestone_key) or {}
        human_p50 = human_entry.get("p50")
        human_reached = human_entry.get("reached_pct")
        if min_reached_percent is None:
            miss_note = f", {missed_games}/{eligible_games} eligible missed" if missed_games else ""
            detail = (
                f"missed in {missed_games}/{eligible_games} eligible games"
                if median_minutes is None
                else f"eligible median {median_minutes:.1f}m{miss_note}"
            )
            human_note = (
                f"; human 8v8 median {human_p50:.1f}m" if isinstance(human_p50, int | float) else ""
            )
            threshold = f"<= {max_minutes:.1f}m across eligible games"
            message = (
                f"Late or missed {label}: {detail} (target <= {max_minutes:.1f}m{human_note})."
            )
        else:
            raw_reached_pct = 100.0 * reached_games / eligible_games
            median_desc = (
                "missed by >= 50% of eligible games"
                if median_minutes is None
                else f"eligible median {median_minutes:.1f}m"
            )
            human_note = (
                f"; human 8v8 median {human_p50:.1f}m, {human_reached:.0f}% reached"
                if isinstance(human_p50, int | float) and isinstance(human_reached, int | float)
                else ""
            )
            threshold = f">= {min_reached_percent}% eligible reached and <= {max_minutes:.1f}m"
            message = (
                f"Late or missed {label}: {reached_games}/{eligible_games} eligible games "
                f"({raw_reached_pct:.0f}%), {median_desc} "
                f"(target >= {min_reached_percent}% and <= {max_minutes:.1f}m{human_note})."
            )
        recorder.flagged(
            RedFlag(
                category="late_tech_milestone",
                metric=milestone_key,
                value=median_minutes,
                threshold=threshold,
                message=message,
            )
        )


def _check_fight_flags(recorder: _CheckRecorder, fights: Mapping[str, Any]) -> None:
    if fights.get("observed_games", 0) == 0:
        for metric_name, label in (
            ("land_skirmish_exchange_pct", "Land Fighter Skirmish exchange"),
            ("land_raid_exchange_pct", "Land Eco Raid exchange"),
            ("sea_exchange_pct", "Sea fight exchange"),
            ("net_local_army_change_30s_metal", "Net local army change (30 s)"),
        ):
            reason = f"{label} check not evaluated (fight tables absent)."
            recorder.skipped("fight_collapse", metric_name, reason)
        return

    by_bucket, by_domain = fights["by_bucket"], fights["by_domain"]
    for bucket_metrics, metric_name, label, min_exchange in (
        (
            by_bucket["land:skirmish"],
            "land_skirmish_exchange_pct",
            "Land Fighter Skirmish",
            LAND_SKIRMISH_MIN_EXCHANGE_PERCENT,
        ),
        (
            by_bucket["land:raid"],
            "land_raid_exchange_pct",
            "Land Eco Raid",
            LAND_RAID_MIN_EXCHANGE_PERCENT,
        ),
        (by_domain["sea"], "sea_exchange_pct", "Sea fight", SEA_FIGHT_MIN_EXCHANGE_PERCENT),
    ):
        count = int(bucket_metrics.get("count") or 0)
        exchange = bucket_metrics["local_exchange_pct"]
        if count < FIGHT_MIN_EPISODES or exchange is None:
            reason = (
                f"{label} exchange check not evaluated (n={count} < {FIGHT_MIN_EPISODES} fights)."
                if count < FIGHT_MIN_EPISODES
                else f"{label} exchange check not evaluated (no combat losses observed)."
            )
            recorder.skipped("fight_collapse", metric_name, reason)
            continue
        if exchange >= min_exchange:
            recorder.passed("fight_collapse", metric_name)
            continue
        recorder.flagged(
            RedFlag(
                category="fight_collapse",
                metric=metric_name,
                value=round(exchange, 1),
                threshold=f">= {min_exchange:.0f}% (n >= {FIGHT_MIN_EPISODES})",
                message=(
                    f"{label} collapse (n={count}): {exchange:.1f}% local exchange "
                    f"(alert below {min_exchange:.0f}%)."
                ),
            )
        )

    # Exclude mixed, unknown-domain, and missing-snapshot fights from local-change alerts.
    eligible_buckets = 0
    negative_changes: list[str] = []
    worst_change = 0.0
    for domain, engagement, _label in FIGHT_BUCKETS:
        if domain not in _ALERT_LOCAL_CHANGE_DOMAINS or engagement == "unknown":
            continue
        bucket = by_bucket[f"{domain}:{engagement}"]
        observed_count = int(bucket.get("arrival_observed_count") or 0)
        change_metal = bucket.get("net_local_army_change_30s_metal")
        if observed_count < FIGHT_MIN_EPISODES or change_metal is None:
            continue
        eligible_buckets += 1
        if change_metal <= FIGHT_LOCAL_ARMY_CHANGE_ALERT_METAL:
            negative_changes.append(f"{bucket['label']} ({change_metal:+.0f}, n={observed_count})")
            worst_change = min(worst_change, change_metal)

    if eligible_buckets == 0:
        recorder.skipped(
            "fight_collapse",
            "net_local_army_change_30s_metal",
            "Net local army change (30 s) check not evaluated "
            f"(no fight bucket had >= {FIGHT_MIN_EPISODES} observed windows).",
        )
        return
    if not negative_changes:
        recorder.passed("fight_collapse", "net_local_army_change_30s_metal")
        return
    recorder.flagged(
        RedFlag(
            category="fight_collapse",
            metric="net_local_army_change_30s_metal",
            value=round(worst_change, 0),
            threshold=(
                f"> {FIGHT_LOCAL_ARMY_CHANGE_ALERT_METAL:.0f} metal (n >= {FIGHT_MIN_EPISODES})"
            ),
            message=(
                "Negative net local army change (30 s) "
                f"(alert <= {FIGHT_LOCAL_ARMY_CHANGE_ALERT_METAL:.0f} metal): "
                + ", ".join(negative_changes)
                + "."
            ),
        )
    )


def _check_seat_flags(
    recorder: _CheckRecorder,
    candidate_roles: Mapping[str, Mapping[str, Any]],
    baseline_roles: Mapping[str, Mapping[str, Any]] | None,
    *,
    matched_roles: Mapping[str, Mapping[str, Any]] | None,
    human_roles: Mapping[str, Mapping[str, Any]],
) -> None:
    for map_name in sorted(candidate_roles):
        for role_name in sorted(candidate_roles[map_name]):
            seat = _SeatContext(
                map_name=map_name,
                role_name=role_name,
                role_label=f"{short_map_name(map_name)} / {role_name.title()}",
                stats=candidate_roles[map_name][role_name],
            )
            human_role = (human_roles.get(map_name) or {}).get(role_name) or {}
            baseline_role = (
                ((baseline_roles.get(map_name) or {}).get(role_name) or {})
                if baseline_roles is not None
                else None
            )
            _check_seat_factory(recorder, seat, baseline_role, human_role)
            if baseline_roles is not None:
                _check_seat_army(recorder, seat, baseline_roles, matched_roles=matched_roles)
            _check_seat_commander_loss(recorder, seat, baseline_role, human_role)


def _check_seat_factory(
    recorder: _CheckRecorder,
    seat: _SeatContext,
    baseline_role: Mapping[str, Any] | None,
    human_role: Mapping[str, Any],
) -> None:
    metric_name = f"seat_empty_t2:{seat.map_name}:{seat.role_name}"
    standing_frames = seat.stats.get("t2plus_standing_frames")
    role_games = seat.stats.get("games")
    enough_standing = (
        standing_frames >= int(role_games) * FRAMES_PER_MINUTE
        if standing_frames is not None and role_games is not None
        else seat.stats["t2plus_standing_min_per_game"] >= SEAT_MIN_TIER2_STANDING_MINUTES_PER_GAME
    )
    _evaluate_empty_factory(
        recorder,
        _EmptyFactorySpec(
            category="seat_failure",
            metric=metric_name,
            subject=f"Seat factory stall ({seat.role_label}) empty Tier 2+ factories",
            empty_percent=seat.stats["empty_t2plus_factory_pct"] if enough_standing else None,
            baseline_percent=(
                baseline_role.get("empty_t2plus_factory_pct") if baseline_role is not None else None
            ),
            human_percent=human_role.get("empty_t2plus_factory_pct"),
            standing_frames=standing_frames,
            busy_frames=seat.stats.get("t2plus_busy_frames"),
            max_percent=SEAT_EMPTY_TIER2_FACTORY_MAX_PERCENT,
            threshold=(
                f"<= {SEAT_EMPTY_TIER2_FACTORY_MAX_PERCENT}% "
                f"(or <= baseline +{EMPTY_TIER2_FACTORY_BASELINE_DELTA_PERCENT:.0f} pp)"
            ),
            not_evaluated_reason=(
                f"Seat factory check ({seat.role_label}) not evaluated "
                f"(< {SEAT_MIN_TIER2_STANDING_MINUTES_PER_GAME:.0f} min/game Tier 2+ standing)."
            ),
        ),
    )


def _check_seat_army(
    recorder: _CheckRecorder,
    seat: _SeatContext,
    baseline_roles: Mapping[str, Mapping[str, Any]],
    *,
    matched_roles: Mapping[str, Mapping[str, Any]] | None,
) -> None:
    metric_name = f"seat_army_20m:{seat.map_name}:{seat.role_name}"
    if matched_roles is not None and seat.role_name in (matched_roles.get(seat.map_name) or {}):
        matched_role = matched_roles[seat.map_name][seat.role_name]
        cand_army_k = matched_role.get("candidate_fighting_army_20m_k")
        base_army_k = matched_role.get("baseline_fighting_army_20m_k")
        matched_games = int(matched_role.get("matched_games") or 0)
    else:
        base_stats = (baseline_roles.get(seat.map_name) or {}).get(seat.role_name)
        cand_army_k = seat.stats["fighting_army_20m_k"]
        base_army_k = base_stats["fighting_army_20m_k"] if base_stats else None
        matched_games = 0

    if (
        cand_army_k is None
        or base_army_k is None
        or base_army_k < SEAT_ARMY_20M_MIN_BASELINE_K_METAL
    ):
        recorder.skipped(
            "seat_failure",
            metric_name,
            f"Seat 20:00 army check ({seat.role_label}) not evaluated "
            "(missing 20:00 sample or baseline < 1.0k).",
        )
        return
    if cand_army_k >= SEAT_ARMY_20M_MIN_BASELINE_SHARE * base_army_k:
        recorder.passed("seat_failure", metric_name)
        return

    share_percent = 100.0 * cand_army_k / base_army_k
    matched_note = f" over {matched_games} matched starts" if matched_games > 0 else ""
    recorder.flagged(
        RedFlag(
            category="seat_failure",
            metric=metric_name,
            value=round(cand_army_k, 1),
            threshold=f">= {100 * SEAT_ARMY_20M_MIN_BASELINE_SHARE:.0f}% of baseline",
            message=(
                f"Seat army collapse at 20:00 ({seat.role_label}): {cand_army_k:.1f}k "
                f"vs baseline {base_army_k:.1f}k ({share_percent:.0f}% of baseline{matched_note})."
            ),
        )
    )


def _check_seat_commander_loss(
    recorder: _CheckRecorder,
    seat: _SeatContext,
    baseline_role: Mapping[str, Any] | None,
    human_role: Mapping[str, Any],
) -> None:
    metric_name = f"seat_commanders_lost:{seat.map_name}:{seat.role_name}"
    lost_per_seat = seat.stats.get("commanders_lost_per_seat_per_game")
    if lost_per_seat is None:
        recorder.skipped(
            "seat_failure",
            metric_name,
            f"Seat commander loss check ({seat.role_label}) not evaluated (0 seats).",
        )
        return

    human_rate = human_role.get("commanders_lost_per_seat_per_game")
    has_human_rate = isinstance(human_rate, int | float)
    scaled_human_ceiling = (
        SEAT_COMMANDERS_LOST_HUMAN_MULTIPLIER * float(human_rate) if has_human_rate else 0.0
    )
    was_capped = has_human_rate and scaled_human_ceiling > SEAT_COMMANDERS_LOST_CAP_PER_SEAT
    absolute_ceiling = (
        min(
            SEAT_COMMANDERS_LOST_CAP_PER_SEAT,
            max(SEAT_COMMANDERS_LOST_FLOOR_PER_SEAT, scaled_human_ceiling),
        )
        if has_human_rate
        else SEAT_COMMANDERS_LOST_UNKNOWN_ROLE_CEILING
    )
    baseline_lost = (
        baseline_role.get("commanders_lost_per_seat_per_game")
        if baseline_role is not None
        else None
    )
    exceeds_absolute = lost_per_seat > absolute_ceiling
    exceeds_baseline = (
        baseline_lost is not None
        and lost_per_seat > baseline_lost + SEAT_COMMANDERS_LOST_BASELINE_DELTA
    )
    if not (exceeds_absolute or exceeds_baseline):
        recorder.passed("seat_failure", metric_name)
        return

    reasons: list[str] = []
    if exceeds_absolute:
        if has_human_rate:
            cap_note = f"capped at {SEAT_COMMANDERS_LOST_CAP_PER_SEAT:.2f}; " if was_capped else ""
            detail = f" ({cap_note}human 8v8 combat rate {human_rate:.2f})"
        else:
            detail = ""
        reasons.append(f"above {absolute_ceiling:.2f} ceiling{detail}")
    if exceeds_baseline and baseline_lost is not None:
        reasons.append(
            f"+{lost_per_seat - baseline_lost:.2f} vs baseline {baseline_lost:.2f} "
            f"(limit +{SEAT_COMMANDERS_LOST_BASELINE_DELTA:.2f})"
        )
    recorder.flagged(
        RedFlag(
            category="seat_failure",
            metric=metric_name,
            value=round(lost_per_seat, 2),
            threshold=(
                f"<= {absolute_ceiling:.2f} / seat / game and within "
                f"+{SEAT_COMMANDERS_LOST_BASELINE_DELTA:.2f} of baseline"
            ),
            message=(
                f"Seat commander losses ({seat.role_label}): {lost_per_seat:.2f} combat "
                f"commanders lost per seat per game ({'; '.join(reasons)})."
            ),
        )
    )
