"""Stage catalog, calibrated gates, and boundary-safe evaluation for `eval screen-eco`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from reason8.evaluation import benchmark, diagnose, diagnose_sql, games

type GateOperator = Literal["==", "<=", ">="]
type GateStatus = Literal["pass", "fail", "skipped", "info"]
type StageStatus = Literal["pass", "fail", "skipped_fail_fast"]
type BaselineStatus = Literal["none", "available", "comparison_unavailable"]

STAGE_5M, STAGE_10M, STAGE_20M, STAGE_ALL = "5m", "10m", "20m", "all"
STAGE_NAMES: tuple[str, ...] = (STAGE_5M, STAGE_10M, STAGE_20M)
STAGE_CHOICES: tuple[str, ...] = (*STAGE_NAMES, STAGE_ALL)

ALL_THAT_GLITTERS = "All That Glitters v2.2.3"
ROSETTA = "Rosetta 1.4.4"
SUPREME_ISTHMUS = "Supreme Isthmus v2.1"

DEFAULT_SEED = 671
DEFAULT_SIDES: tuple[str, str] = ("Armada", "Cortex")
DEFAULT_OPPONENT = "BARb"
DEFAULT_JOBS = 3
DEFAULT_FREE_MEMORY_GB = 8.0
ENGINE_MEMORY_GB = 6.5
DECISION_MS_BUDGET_MS = 50.0
TECH_MIN_STANDING_MIN_PER_GAME = 1.0
FIVE_MINUTE_FRAME = 5 * diagnose_sql.FRAMES_PER_MINUTE

# Measured over the exact 60 pinned 8v8 human replays listed in
# `reason8/evaluation/human_reference.json` (`provenance.replay_ids`, 120 team-sides in
# `data/state-v8`) via `diagnose_sql.analyze_state_tables(..., checkpoint_minutes=(5, 10, 20, 30))`
# for 5:00 standing fighting army and `reason8/evaluation/sql/screen_eco_metrics.sql`
# (`screen_tech_10_20`) for the 20 All That Glitters replays (40 human sides).
HUMAN_5M_ARMY_REF = "5.7k (P25 4.9k)"
HUMAN_GLITTERS_TECH_10_20M_REF = "49.3%*"
REFERENCE_NOTES_20M: tuple[str, ...] = (
    "*Human 8v8 Tier 2+ empty factory time is higher than Shipped v4 and Stock BARb "
    "(31.4% overall in 10-20m; 49.3% on the Glitters Tech seat in 10-20m); this screen holds bots "
    "to the tighter v4/BARb regression ceiling.",
)


@dataclass(frozen=True, kw_only=True)
class StartPlan:
    start_id: str
    map_name: str
    seed: int
    side: Literal["a", "b"]
    sides: tuple[str, str] = DEFAULT_SIDES

    @property
    def reason8_faction(self) -> str:
        return self.sides[0] if self.side == "a" else self.sides[1]

    def to_game_spec(self, opponent: str) -> games.GameSpec:
        ais = ("Reason8", opponent) if self.side == "a" else (opponent, "Reason8")
        return games.GameSpec(
            seed=self.seed,
            game=self.side,
            ais=ais,
            sides=self.sides,
            map_name=self.map_name,
            nested=True,
        )

    def start_key(self, opponent: str) -> tuple[Any, ...]:
        spec = self.to_game_spec(opponent)
        return (spec.map_name, spec.seed, *spec.ais, *spec.sides)


@dataclass(frozen=True, kw_only=True)
class GateSpec:
    metric: str
    label: str
    unit: str
    operator: GateOperator
    threshold: float
    source: str
    reference: str
    advisory: bool = False


@dataclass(frozen=True, kw_only=True)
class StagePlan:
    name: str
    title: str
    minutes: float
    timeout_seconds: float
    wall_estimate_min: float
    purpose: str
    starts: tuple[StartPlan, ...]
    gates: tuple[GateSpec, ...]


@dataclass(frozen=True, kw_only=True)
class GateEvaluation:
    spec: GateSpec
    observed: float | None
    baseline: float | None
    status: GateStatus
    detail: str

    @property
    def metric(self) -> str:
        return self.spec.metric

    @property
    def advisory(self) -> bool:
        return self.spec.advisory

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self.spec),
            "observed": self.observed,
            "baseline": self.baseline,
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True, kw_only=True)
class GovernorHealth:
    pass_pct: float | None
    skip_reason: str | None = None
    missing_reason: str | None = None
    offenders: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class LatencyHealth:
    max_ms: float | None
    missing_reason: str | None = None
    offenders: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class GameHealth:
    start_id: str
    map_name: str
    seed: int
    side: str
    faction: str
    ok: bool
    folder: str | None
    problems: tuple[str, ...]
    governor_ok: float | None
    max_decision_ms: float | None
    events_complete: bool
    expected_budget_mode: str | None
    governor_problems: tuple[str, ...] = ()
    latency_problems: tuple[str, ...] = ()
    unknown_event_kinds: tuple[tuple[str, int], ...] = ()
    unknown_event_fields: tuple[tuple[str, int], ...] = ()
    played_options: dict[str, str] | None = None


@dataclass(frozen=True, kw_only=True)
class StageReport:
    stage: str
    title: str
    minutes: float
    status: StageStatus
    planned_games: int
    valid_games: int
    broken_games: int
    wall_seconds: float | None
    games: tuple[GameHealth, ...]
    gates: tuple[GateEvaluation, ...]
    red_flags: tuple[str, ...]
    errors: tuple[str, ...]
    baseline_status: BaselineStatus = "none"
    baseline_errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    health_offenders: tuple[str, ...] = ()
    seat_factory_summary: str | None = None
    played_options: dict[str, str] | None = None
    skip_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["gates"] = [gate.to_dict() for gate in self.gates]
        return payload


@dataclass(frozen=True, kw_only=True)
class StageExtraMetrics:
    fighting_army_5m_k: float | None = None
    fighting_army_5m_vs_opp_pct: float | None = None
    teams_without_factory_5m_pct: float | None = None
    per_start_without_factory: tuple[tuple[str, int, int], ...] = ()
    build_power_per_metal_s_5m: float | None = None
    tech_empty_t2plus_10_20m_pct: float | None = None
    tech_standing_min_10_20m: float = 0.0
    resource_coverage_problem: str | None = None
    team_stats_coverage_problem: str | None = None


def selected_stages(
    stage: str = STAGE_ALL,
    *,
    seed: int = DEFAULT_SEED,
    human_reference: Mapping[str, Any] | None = None,
) -> tuple[StagePlan, ...]:
    reference = human_reference if human_reference is not None else diagnose.load_human_reference()
    all_stages = (
        _stage_5m_plan(reference, seed=seed),
        _stage_10m_plan(reference, seed=seed),
        _stage_20m_plan(reference, seed=seed),
    )
    if stage == STAGE_ALL:
        return all_stages
    matched = tuple(plan for plan in all_stages if plan.name == stage)
    if not matched:
        raise ValueError(f"Unknown stage {stage!r}; choose from {', '.join(STAGE_CHOICES)}.")
    return matched


def reference_notes_for(stage_names: Sequence[str]) -> list[str]:
    return list(REFERENCE_NOTES_20M) if STAGE_20M in stage_names else []


def build_dry_run_plan(
    stages: Sequence[StagePlan],
    *,
    seed: int = DEFAULT_SEED,
    opponent: str,
    jobs: int,
    threads: int,
    free_memory_gb: float,
    timeout_override: float | None,
    fail_fast: bool,
    resume: bool,
    out_dir: Path | None,
    game: str | None,
    engine_dir: Path | None,
    ai_options: Sequence[str],
    resolved_options: Mapping[str, str] | None,
    options_note: str,
    baseline_dir: Path | None,
) -> dict[str, Any]:
    return {
        "mode": "dry_run",
        "seed": seed,
        "opponent": opponent,
        "fail_fast": fail_fast,
        "resume": resume,
        "jobs": jobs,
        "threads": threads,
        "free_memory_gb": free_memory_gb,
        "timeout_override_seconds": timeout_override,
        "out_dir": str(out_dir) if out_dir is not None else None,
        "game": game,
        "engine_dir": str(engine_dir) if engine_dir is not None else None,
        "baseline_dir": str(baseline_dir) if baseline_dir is not None else None,
        "default_ai_options": list(benchmark.DEFAULT_OPTIONS),
        "ai_option_overrides": list(ai_options),
        "effective_ai_options": dict(resolved_options) if resolved_options is not None else None,
        "ai_options_note": options_note,
        "total_games": sum(len(stage.starts) for stage in stages),
        "reference_notes": reference_notes_for([stage.name for stage in stages]),
        "stages": [
            {
                "stage": stage.name,
                "title": stage.title,
                "minutes": stage.minutes,
                "timeout_seconds": (
                    timeout_override if timeout_override is not None else stage.timeout_seconds
                ),
                "wall_estimate_min": stage.wall_estimate_min,
                "purpose": stage.purpose,
                "starts": [
                    {
                        "start_id": s.start_id,
                        "map": s.map_name,
                        "seed": s.seed,
                        "side": s.side,
                        "reason8_faction": s.reason8_faction,
                        "opponent": opponent,
                        "minutes": stage.minutes,
                    }
                    for s in stage.starts
                ],
                "gates": [asdict(gate) for gate in stage.gates],
            }
            for stage in stages
        ],
    }


def evaluate_gate(
    spec: GateSpec,
    observed: float | None,
    *,
    baseline: float | None = None,
    allow_skip_reason: str | None = None,
    missing_reason: str | None = None,
    detail_suffix: str | None = None,
) -> GateEvaluation:
    """Compare raw unrounded measurement against threshold; missing/non-finite fails closed."""
    clean_base = clean_number(baseline)
    if allow_skip_reason is not None:
        return GateEvaluation(
            spec=spec,
            observed=None,
            baseline=clean_base,
            status="skipped",
            detail=allow_skip_reason,
        )
    raw_obs = clean_number(observed)
    if raw_obs is None:
        return GateEvaluation(
            spec=spec,
            observed=None,
            baseline=clean_base,
            status="info" if spec.advisory else "fail",
            detail=missing_reason or "missing required measurement",
        )
    passed = _compare_threshold(raw_obs, spec.operator, spec.threshold)
    obs_text = format_metric_value(raw_obs, operator=spec.operator, threshold=spec.threshold)
    obs_with_unit = f"{obs_text} {spec.unit}".strip()
    target_text = f"{spec.operator} {spec.threshold:g} {spec.unit}".strip()
    if spec.advisory:
        detail = f"{obs_with_unit} (advisory; reference target {target_text})"
        status: GateStatus = "info"
    else:
        detail = f"{obs_with_unit} {'meets' if passed else 'violates'} {target_text}"
        status = "pass" if passed else "fail"
    if detail_suffix:
        detail = f"{detail}; {detail_suffix}"
    return GateEvaluation(
        spec=spec, observed=raw_obs, baseline=clean_base, status=status, detail=detail
    )


def evaluate_stage_gates(
    stage: StagePlan,
    *,
    broken_games: int,
    governor_health: GovernorHealth,
    latency_health: LatencyHealth,
    candidate_metrics: Mapping[str, float | None],
    candidate_missing: Mapping[str, str],
    baseline_metrics: Mapping[str, float | None],
    errors: Sequence[str],
    seat_factory_detail: str | None = None,
) -> list[GateEvaluation]:
    default_missing = f"unavailable ({errors[0]})" if errors else "missing required measurement"
    evaluations: list[GateEvaluation] = []
    for gate in stage.gates:
        if gate.metric == "broken_games":
            evaluations.append(
                evaluate_gate(
                    gate, float(broken_games), missing_reason=errors[0] if errors else None
                )
            )
        elif gate.metric == "governor_pass_pct":
            evaluations.append(
                evaluate_gate(
                    gate,
                    governor_health.pass_pct,
                    allow_skip_reason=governor_health.skip_reason,
                    missing_reason=governor_health.missing_reason,
                )
            )
        elif gate.metric == "max_decision_ms":
            evaluations.append(
                evaluate_gate(
                    gate, latency_health.max_ms, missing_reason=latency_health.missing_reason
                )
            )
        else:
            suffix = seat_factory_detail if gate.metric == "teams_without_factory_5m_pct" else None
            evaluations.append(
                evaluate_gate(
                    gate,
                    candidate_metrics.get(gate.metric),
                    baseline=baseline_metrics.get(gate.metric),
                    missing_reason=candidate_missing.get(gate.metric, default_missing),
                    detail_suffix=suffix,
                )
            )
    return evaluations


def format_metric_value(
    value: float,
    *,
    operator: GateOperator | None = None,
    threshold: float | None = None,
    default_decimals: int = 2,
) -> str:
    """Format concisely, increasing precision near boundaries so display matches verdict."""
    if operator is None or threshold is None:
        return f"{round(value, default_decimals):g}"
    raw_pass = _compare_threshold(value, operator, threshold)
    for decimals in (default_decimals, 3, 4, 6, 9, 12):
        rounded = round(value, decimals)
        if _compare_threshold(rounded, operator, threshold) == raw_pass:
            return f"{rounded:.{decimals}f}".rstrip("0").rstrip(".") or "0"
    return repr(value)


def clean_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except TypeError, ValueError:
        return None
    return numeric if math.isfinite(numeric) else None


# --- Private helpers: Stage plans and human-reference formatters


def _gates_from_rows(rows: Sequence[tuple[Any, ...]]) -> tuple[GateSpec, ...]:
    health_rows: tuple[tuple[Any, ...], ...] = (
        (
            "broken_games",
            "Broken / missing games",
            "games",
            "==",
            0.0,
            "hard health gate",
            "0 crashed, desynced, or missing starts",
            False,
        ),
        (
            "governor_pass_pct",
            "Governor compliance",
            "%",
            "==",
            100.0,
            "ADR 0004 health gate",
            "100% of games (all 8 seats pass budget checks)",
            False,
        ),
        (
            "max_decision_ms",
            "Max decision latency",
            "ms",
            "<=",
            DECISION_MS_BUDGET_MS,
            "ADR 0004 latency budget",
            "<= 50 ms (Shipped v4 max 48.2 ms)",
            False,
        ),
    )
    return tuple(
        GateSpec(
            metric=m,
            label=lbl,
            unit=u,
            operator=op,
            threshold=thr,
            source=src,
            reference=ref,
            advisory=adv,
        )
        for m, lbl, u, op, thr, src, ref, adv in (*health_rows, *rows)
    )


def _stage_5m_plan(reference: Mapping[str, Any], *, seed: int = DEFAULT_SEED) -> StagePlan:
    eco = reference.get("economy_and_factories") or {}
    h_t1 = _fmt_ref(((eco.get("empty_factory_pct") or {}).get("T1") or {}).get("0-10"), "%")
    rows = (
        (
            "fighting_army_5m_k",
            "Fighting army at 5:00",
            "k metal",
            ">=",
            4.5,
            "v4/BARb/human regression floor",
            f"Human {HUMAN_5M_ARMY_REF}; Shipped v4 5.1-7.0k (s671: 6.1k); BARb 5.6-6.0k",
            False,
        ),
        (
            "fighting_army_5m_vs_opp_pct",
            "Fighting army at 5:00 vs opponent",
            "%",
            ">=",
            82.0,
            "v4/BARb regression floor",
            "Shipped v4 84.6-124.1% (s671: 104.8%); Stock BARb 100.0%",
            False,
        ),
        (
            "empty_t1_factory_0_5m_pct",
            "Empty T1 factory time (0-5.5m)",
            "%",
            "<=",
            25.0,
            "v4/BARb/human T1 ceiling",
            f"Human 0-10m {h_t1}; Shipped v4 18.3-21.6% (s671: 19.1%); BARb 10.6-11.1%",
            False,
        ),
        (
            "teams_without_factory_5m_pct",
            "Seats without factory by 5:00 (avg across starts)",
            "%",
            "<=",
            12.5,
            "v4 opening floor (<=3/24 pooled seats)",
            "Shipped v4 0.0-4.2% (s671: 0.0%); BARb 0.0%",
            False,
        ),
        (
            "build_power_per_metal_s_5m",
            "Build Power / (Metal/s) at 5:00",
            "BP/(metal/s)",
            "<=",
            50.0,
            "v4/BARb early BP ceiling",
            "Shipped v4 35.9-42.2 (s671: 40.1); BARb 39.6-44.7",
            False,
        ),
    )
    return StagePlan(
        name=STAGE_5M,
        title="Stage 1: Opening & T1 Balance",
        minutes=5.5,
        timeout_seconds=1200.0,
        wall_estimate_min=1.5,
        purpose="Catch early T1 factory pausing, greedy 0-factory openings, and early BP bloat.",
        starts=(
            StartPlan(start_id="06", map_name=ALL_THAT_GLITTERS, seed=seed, side="a"),
            StartPlan(start_id="00", map_name=ALL_THAT_GLITTERS, seed=seed, side="b"),
            StartPlan(start_id="01", map_name=ROSETTA, seed=seed, side="a"),
        ),
        gates=_gates_from_rows(rows),
    )


def _stage_10m_plan(reference: Mapping[str, Any], *, seed: int = DEFAULT_SEED) -> StagePlan:
    s10 = (reference.get("standing_metal_k") or {}).get("10") or {}
    eco, ms = reference.get("economy_and_factories") or {}, reference.get("milestones_min") or {}
    h_army = _fmt_mean_q(s10.get("fighting_army"), "p25", "k")
    h_share = _fmt_mean_q(s10.get("fighting_army_share_pct"), "p25", "%")
    h_bp = _fmt_mean_q(s10.get("build_power_per_metal_s"), "p75", "")
    h_t2 = _fmt_p50_p90(ms.get("first_t2_fac"), "m")
    h_ovf = _fmt_ref(eco.get("metal_overflow_pct"), "%")
    rows = (
        (
            "fighting_army_10m_k",
            "Fighting army at 10:00",
            "k metal",
            ">=",
            13.5,
            "v4/BARb regression floor (diagnose red flag 10k)",
            f"Shipped v4 14.8-17.3k (s671: 14.8k); BARb 19.2-22.9k; Human {h_army}",
            False,
        ),
        (
            "fighting_army_share_10m_pct",
            "Fighting army share at 10:00",
            "%",
            ">=",
            17.0,
            "v4/BARb regression floor",
            f"Shipped v4 17.8-22.0% (s671: 18.5%); BARb 23.0-27.0%; Human {h_share}",
            False,
        ),
        (
            "first_t2_fac_min",
            "First Tier 2 factory (median, missed counts as late)",
            "min",
            "<=",
            8.0,
            "v4/human tech ceiling (matches diagnose 8.0m)",
            f"Human {h_t2}; Shipped v4 5.3-7.3m (s671: 7.3m); BARb 11.4-13.1m",
            False,
        ),
        (
            "build_power_per_metal_s_10m",
            "Build Power / (Metal/s) at 10:00",
            "BP/(metal/s)",
            "<=",
            65.0,
            "v4/BARb/human BP ceiling",
            f"Human {h_bp}; Shipped v4 44.0-55.9 (s671: 48.3); BARb 58.9-63.9",
            False,
        ),
        (
            "metal_overflow_pct",
            "Metal overflow (whole game)",
            "%",
            "<=",
            3.0,
            "catastrophic overflow guardrail",
            f"Human {h_ovf}; Shipped v4 0.0%; BARb 0.1%",
            False,
        ),
    )
    return StagePlan(
        name=STAGE_10M,
        title="Stage 2: Early Army & T2 Transition",
        minutes=10.5,
        timeout_seconds=1800.0,
        wall_estimate_min=3.0,
        purpose="Catch 10:00 army starvation, late T2 factory, early BP bloat, overflow, >50ms.",
        starts=(
            StartPlan(start_id="06", map_name=ALL_THAT_GLITTERS, seed=seed, side="a"),
            StartPlan(start_id="01", map_name=ROSETTA, seed=seed, side="a"),
            StartPlan(start_id="02", map_name=SUPREME_ISTHMUS, seed=seed, side="a"),
        ),
        gates=_gates_from_rows(rows),
    )


def _stage_20m_plan(reference: Mapping[str, Any], *, seed: int = DEFAULT_SEED) -> StagePlan:
    s20 = (reference.get("standing_metal_k") or {}).get("20") or {}
    eco, ms = reference.get("economy_and_factories") or {}, reference.get("milestones_min") or {}
    h_t2e = _fmt_ref(((eco.get("empty_factory_pct") or {}).get("T2+") or {}).get("10-20"), "%")
    h_army = _fmt_mean_q(s20.get("fighting_army"), "p25", "k")
    h_share = _fmt_mean_q(s20.get("fighting_army_share_pct"), "p25", "%")
    h_mex, h_fus = _fmt_p50_p90(ms.get("first_t2_mex"), "m"), _fmt_p50_p90(ms.get("first_fus"), "m")
    h_bp = _fmt_mean_q(eco.get("build_power_per_metal_s_20m"), "p75", "")
    h_ovf = _fmt_ref(eco.get("metal_overflow_pct"), "%")
    rows = (
        (
            "empty_t2plus_10_20m_pct",
            "Empty T2+ factory time (10-20m)",
            "%",
            "<=",
            16.0,
            "v4/BARb utilization ceiling (diagnose red flag 40%)",
            f"Shipped v4 7.9-12.4% (s671: 7.9%); BARb 2.7-3.3%; Human {h_t2e}*",
            False,
        ),
        (
            "tech_empty_t2plus_pct",
            "Tech seat empty T2+ (Glitters, 10-20m)",
            "%",
            "<=",
            30.0,
            "v4 seat utilization ceiling (diagnose red flag 45%)",
            f"Shipped v4 3.0-23.7% (s671: 3.0%); Human 10-20m {HUMAN_GLITTERS_TECH_10_20M_REF}",
            False,
        ),
        (
            "fighting_army_20m_k",
            "Fighting army at 20:00",
            "k metal",
            ">=",
            38.0,
            "v4 regression floor (diagnose red flag 30k)",
            f"Shipped v4 44.1-64.1k (s671: 44.1k); BARb 34.7-45.0k; Human {h_army}",
            False,
        ),
        (
            "fighting_army_share_20m_pct",
            "Fighting army share at 20:00",
            "%",
            ">=",
            20.0,
            "v4/BARb regression floor",
            f"Shipped v4 22.6-28.8% (s671: 23.4%); BARb 21.9-25.4%; Human {h_share}",
            False,
        ),
        (
            "first_t2_mex_min",
            "First Tier 2 extractor (median, missed counts as late)",
            "min",
            "<=",
            12.5,
            "v4 tech ceiling (diagnose red flag 11.0m)",
            f"Human {h_mex}; Shipped v4 8.5-11.6m (s671: 11.6m); BARb 12.8-15.8m",
            False,
        ),
        (
            "first_fus_min",
            "First Fusion reactor (advisory median)",
            "min",
            "<=",
            19.0,
            "advisory (2-start variance; no diagnose deadline)",
            f"Human {h_fus}; Shipped v4 14.9-18.3m (s671: 18.3m on a-side)",
            True,
        ),
        (
            "build_power_per_metal_s_20m",
            "Build Power / (Metal/s) at 20:00",
            "BP/(metal/s)",
            "<=",
            70.0,
            "v4/BARb/human BP ceiling (matches diagnose 70)",
            f"Human {h_bp}; Shipped v4 42.0-54.8 (s671: 50.8); BARb 52.3-61.2",
            False,
        ),
        (
            "metal_overflow_pct",
            "Metal overflow (whole game)",
            "%",
            "<=",
            3.0,
            "catastrophic overflow guardrail",
            f"Human {h_ovf}; Shipped v4 0.0%; BARb 0.0%",
            False,
        ),
    )
    return StagePlan(
        name=STAGE_20M,
        title="Stage 3: T2+ Factory Utilization & Mid-Game",
        minutes=20.5,
        timeout_seconds=3000.0,
        wall_estimate_min=7.0,
        purpose=(
            "Catch 10-20m empty T2+ factory time, 20:00 army starvation, late T2 mex, BP bloat."
        ),
        starts=(
            StartPlan(start_id="06", map_name=ALL_THAT_GLITTERS, seed=seed, side="a"),
            StartPlan(start_id="01", map_name=ROSETTA, seed=seed, side="a"),
        ),
        gates=_gates_from_rows(rows),
    )


def _compare_threshold(observed: float, operator: GateOperator, threshold: float) -> bool:
    match operator:
        case "==":
            return observed == threshold
        case "<=":
            return observed <= threshold
        case ">=":
            return observed >= threshold


def _fmt_ref(value: Any, suffix: str) -> str:
    cleaned = clean_number(value)
    return f"{cleaned:.1f}{suffix}" if cleaned is not None else "unavailable"


def _fmt_mean_q(entry: Mapping[str, Any] | None, quantile: str, suffix: str) -> str:
    if not isinstance(entry, Mapping):
        return "unavailable"
    mean, bound = clean_number(entry.get("mean")), clean_number(entry.get(quantile))
    return (
        "unavailable"
        if mean is None or bound is None
        else f"{mean:.1f}{suffix} ({quantile.upper()} {bound:.1f}{suffix})"
    )


def _fmt_p50_p90(entry: Mapping[str, Any] | None, suffix: str) -> str:
    if not isinstance(entry, Mapping):
        return "unavailable"
    p50, p90 = clean_number(entry.get("p50")), clean_number(entry.get("p90"))
    return (
        "unavailable"
        if p50 is None or p90 is None
        else f"{p50:.1f}{suffix} (P90 {p90:.1f}{suffix})"
    )
