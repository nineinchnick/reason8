"""Single-pass DuckDB scoring, cross-stage identity, and metric extraction for `eval screen-eco`."""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from reason8.context import views_sql
from reason8.evaluation import benchmark, diagnose, diagnose_sql, games, scoreboard
from reason8.evaluation.screen_eco_gates import (
    ALL_THAT_GLITTERS,
    DECISION_MS_BUDGET_MS,
    STAGE_5M,
    STAGE_10M,
    STAGE_20M,
    TECH_MIN_STANDING_MIN_PER_GAME,
    BaselineStatus,
    StageExtraMetrics,
    StagePlan,
    StageReport,
    clean_number,
    evaluate_stage_gates,
)
from reason8.evaluation.screen_eco_inspect import (
    aggregate_governor_health,
    aggregate_latency_health,
    inspect_stage_games,
)
from reason8.evaluation.unit_files import evaluation_unit_defs

_CHECKPOINT_MINUTES = (5, 10, 20, 30)
_STAGE_CP_MINUTE = {STAGE_5M: 5, STAGE_10M: 10, STAGE_20M: 20}
_DEFAULT_RESOURCE_FRAMES = 30
_NEVER_COVERED_RED_FLAGS = frozenset(
    {
        "empty_t2plus_20_30m_pct",
        "build_power_per_metal_s_30m",
        "first_afus",
        "first_gantry_fin",
    }
)
_STAGE_20M_ONLY_RED_FLAGS = frozenset(
    {
        "fighting_army_20m_k",
        "empty_t2plus_10_20m_pct",
        "metal_stall_10_20m_pct",
        "build_power_per_metal_s_20m",
        "first_t2_mex",
    }
)
_STAGE_10M_PLUS_RED_FLAGS = frozenset({"fighting_army_10m_k", "first_t2_fac"})
_STRUCTURED_FAILURE_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    OverflowError,
    duckdb.Error,
    pl.exceptions.PolarsError,
)


@dataclass(frozen=True, kw_only=True)
class StageArmResult:
    analysis: diagnose.ArmAnalysis
    extra: StageExtraMetrics
    build_identity: tuple[Any, ...]
    map_hashes: dict[str, str]
    played_options: dict[str, str]


def score_stage_detailed(
    stage: StagePlan,
    stage_dir: Path,
    *,
    opponent: str,
    data_dir: Path,
    baseline_dir: Path | None,
    candidate_label: str | None,
    baseline_label: str | None,
    unit_meta: pl.DataFrame | None,
    role_lookup: Mapping[tuple[str, str], str] | None,
    human_reference: Mapping[str, Any] | None,
    run_failures: Mapping[str, str] | None,
    wall_seconds: float | None,
    verified_export_dirs: AbstractSet[Path] = frozenset(),
) -> tuple[StageReport, StageArmResult | None, StageArmResult | None]:
    """Validate and score one stage, keeping candidate verdict isolated from baseline errors."""
    reference = human_reference if human_reference is not None else diagnose.load_human_reference()
    game_health, valid_entries, inspect_errors = inspect_stage_games(
        stage,
        stage_dir,
        opponent=opponent,
        run_failures=run_failures or {},
        verified_export_dirs=verified_export_dirs,
    )
    planned = len(stage.starts)
    valid_count = len(valid_entries)
    broken_count = planned - valid_count
    errors = list(inspect_errors)
    baseline_errors: list[str] = []
    warnings = _unknown_kind_warnings(game_health)
    cand_arm: StageArmResult | None = None
    base_arm: StageArmResult | None = None
    red_flags: list[str] = []

    cand_plan: dict[str, Any] | None = None
    if stage_dir.is_dir():
        try:
            cand_plan = diagnose.read_plan_if_present(stage_dir)
        except _STRUCTURED_FAILURE_ERRORS as error:
            errors.append(f"candidate plan invalid: {error}")

    if broken_count == 0 and not errors:
        try:
            cand_arm = analyze_stage_arm(
                stage,
                stage_dir,
                valid_entries,
                opponent=opponent,
                label=candidate_label or stage_dir.name,
                data_dir=data_dir,
                unit_meta=unit_meta,
                role_lookup=role_lookup,
            )
            corrupt = int(
                (cand_arm.analysis.summary.get("coverage") or {}).get(
                    "general_push_corrupt_games", 0
                )
            )
            if corrupt > 0:
                errors.append(
                    f"general push telemetry corrupt in {corrupt}/{planned} candidate games"
                )
        except _STRUCTURED_FAILURE_ERRORS as error:
            errors.append(f"candidate analysis failed: {error}")

    if baseline_dir is not None:
        base_arm = _score_baseline(
            stage,
            baseline_dir,
            opponent=opponent,
            candidate_entries=valid_entries,
            label=baseline_label or baseline_dir.name,
            data_dir=data_dir,
            unit_meta=unit_meta,
            role_lookup=role_lookup,
            fallback_plan=cand_plan,
            baseline_errors=baseline_errors,
            warnings=warnings,
        )

    if cand_arm is not None:
        matched_raw = (
            diagnose.compute_matched_comparisons(
                cand_arm.analysis.by_key, base_arm.analysis.by_key
            )[1]
            if base_arm is not None
            else None
        )
        flags, _ = diagnose.evaluate_checks(
            cand_arm.analysis.summary,
            base_arm.analysis.summary if base_arm is not None else None,
            raw_candidate=cand_arm.analysis.raw,
            raw_baseline=base_arm.analysis.raw if base_arm is not None else None,
            matched=matched_raw,
            human_reference=reference,
        )
        red_flags = [
            flag.message for flag in flags if _flag_covered_by_stage(stage.name, flag.metric)
        ]

    gov = aggregate_governor_health(game_health, planned)
    lat = aggregate_latency_health(game_health, planned)
    cand_metrics, cand_missing = extract_stage_metrics(stage.name, cand_arm)
    base_metrics, base_missing = extract_stage_metrics(stage.name, base_arm)
    for metric, reason in sorted(base_missing.items()):
        baseline_errors.append(f"baseline missing {metric}: {reason}")
    seat_summary = _format_seat_factory_summary(cand_arm)
    gates = evaluate_stage_gates(
        stage,
        broken_games=broken_count,
        governor_health=gov,
        latency_health=lat,
        candidate_metrics=cand_metrics,
        candidate_missing=cand_missing,
        baseline_metrics=base_metrics,
        errors=errors,
        seat_factory_detail=seat_summary,
    )
    passed = broken_count == 0 and not errors and all(g.status != "fail" for g in gates)
    baseline_status: BaselineStatus = (
        "none"
        if baseline_dir is None
        else ("comparison_unavailable" if (base_arm is None or baseline_errors) else "available")
    )
    played_opts = (
        cand_arm.played_options
        if cand_arm is not None
        else next((g.played_options for g in game_health if g.played_options), None)
    )
    rep = StageReport(
        stage=stage.name,
        title=stage.title,
        minutes=stage.minutes,
        status="pass" if passed else "fail",
        planned_games=planned,
        valid_games=valid_count,
        broken_games=broken_count,
        wall_seconds=wall_seconds,
        games=tuple(game_health),
        gates=tuple(gates),
        red_flags=tuple(red_flags),
        errors=tuple(errors),
        baseline_status=baseline_status,
        baseline_errors=tuple(dict.fromkeys(baseline_errors)),
        warnings=tuple(warnings),
        health_offenders=(*gov.offenders, *lat.offenders),
        seat_factory_summary=seat_summary,
        played_options=played_opts,
    )
    return rep, cand_arm, base_arm


def validate_baseline_stage_for_launch(
    stage: StagePlan,
    baseline_dir: Path,
    *,
    opponent: str,
    expected_game: str,
    content_by_map: Mapping[str, Mapping[str, Any]],
    expected_settings: Mapping[str, Any] | None = None,
) -> tuple[tuple[Any, ...], dict[str, str]]:
    """Pre-validate baseline stage contents before launching any live candidate engines."""
    if not baseline_dir.is_dir():
        raise ValueError(f"baseline stage directory missing before launch: {baseline_dir}")
    try:
        health, entries, errs = inspect_stage_games(
            stage, baseline_dir, opponent=opponent, run_failures={}
        )
        planned = len(stage.starts)
        problems = [f"baseline stage {stage.name}: {err}" for err in errs]
        problems.extend(
            f"baseline stage {stage.name} start `{g.start_id}` invalid: {'; '.join(g.problems)}"
            for g in health
            if not g.ok
        )
        gov = aggregate_governor_health(health, planned)
        if gov.skip_reason is None and (gov.pass_pct is None or gov.pass_pct < 100.0):
            detail = gov.missing_reason or "; ".join(gov.offenders)
            problems.append(f"baseline stage {stage.name} governor check failed: {detail}")
        lat = aggregate_latency_health(health, planned)
        if lat.max_ms is None or lat.max_ms > DECISION_MS_BUDGET_MS:
            detail = lat.missing_reason or "; ".join(lat.offenders)
            problems.append(f"baseline stage {stage.name} latency check failed: {detail}")
        if problems or len(entries) < planned:
            raise ValueError(
                problems[0] if problems else f"baseline stage {stage.name}: missing required starts"
            )

        _validate_stage_plan_and_arm(stage, baseline_dir, entries)
        for start in stage.starts:
            key = start.start_key(opponent)
            b_entry = entries[key]
            diagnose.validate_result_structure(b_entry.folder / games.RESULT_NAME, b_entry.result)
            ident = b_entry.result["identity"]
            expected_content = content_by_map[start.map_name]
            opp_bot = expected_content["bots"][opponent]
            opp_opts = ident["options"][ident["ais"].index(opponent)]
            if (
                ident.get("game") != expected_game
                or ident.get("game_package_sha256") != expected_content["game_package_sha256"]
                or ident.get("engine_sha256") != expected_content["engine_sha256"]
                or ident.get("widget_sha256") != expected_content["widget_sha256"]
                or ident.get("map_sha256") != expected_content["map_sha256"]
                or (ident.get("bots") or {}).get(opponent) != opp_bot
                or opp_opts != {}
                or (
                    expected_settings is not None
                    and ident.get("settings") != dict(expected_settings)
                )
            ):
                raise ValueError(
                    f"baseline stage {stage.name} start `{start.start_id}`: game, engine, "
                    "widget, map, settings, or opponent options differ from candidate before "
                    "launch"
                )
        identity, map_hashes, _ = _arm_build_identity(entries, settings={})
    except _STRUCTURED_FAILURE_ERRORS as error:
        if isinstance(error, ValueError):
            raise
        raise ValueError(f"baseline stage {stage.name} malformed metadata: {error}") from error
    return identity, map_hashes


def analyze_stage_arm(
    stage: StagePlan,
    stage_dir: Path,
    entries: Mapping[tuple[Any, ...], diagnose.ValidatedGameEntry],
    *,
    opponent: str,
    label: str,
    data_dir: Path,
    unit_meta: pl.DataFrame | None,
    role_lookup: Mapping[tuple[str, str], str] | None,
    fallback_plan: Mapping[str, Any] | None = None,
) -> StageArmResult:
    """Validate plan/arm consistency and compute diagnose + screen metrics in one DuckDB pass."""
    _validate_stage_plan_and_arm(stage, stage_dir, entries)
    first_ident = next(iter(entries.values())).result["identity"]
    game_name = diagnose.verify_game_package(data_dir, first_ident)
    resolved_meta = (
        unit_meta
        if unit_meta is not None
        else diagnose.build_unit_meta(evaluation_unit_defs(data_dir, game_name))
    )
    roles = role_lookup if role_lookup is not None else diagnose.load_role_lookup(data_dir)
    general = diagnose.planned_general_for(stage_dir, entries, fallback_plan=fallback_plan)
    sql = {
        name: (diagnose_sql.SQL_DIR / f"screen_eco_{name}.sql").read_text(encoding="utf-8")
        for name in ("metrics", "resources", "team_stats")
    }
    start_ids = {s.start_key(opponent): s.start_id for s in stage.starts}
    cp_minute = _STAGE_CP_MINUTE[stage.name]
    cp_frame = cp_minute * diagnose_sql.FRAMES_PER_MINUTE
    end_frame = round(stage.minutes * diagnose_sql.FRAMES_PER_MINUTE)

    our_5m: list[float] = []
    opp_5m: list[float] = []
    bp_5m: list[float] = []
    no_fac_rows: list[tuple[str, int, int]] = []
    tech_stand, tech_busy = 0, 0
    res_probs: list[str] = []
    ts_probs: list[str] = []

    def on_game(
        conn: duckdb.DuckDBPyConnection,
        key: Any,
        entry: diagnose.ValidatedGameEntry,
        game_metrics: Mapping[str, Any],
    ) -> None:
        nonlocal tech_stand, tech_busy
        sid = start_ids.get(key, str(key))
        conn.execute("set variable screen_ally = ?", [int(game_metrics["our_ally"])])
        conn.execute("set variable screen_opp_ally = ?", [int(game_metrics["opponent_ally"])])
        conn.execute(sql["metrics"])
        summary_row = _fetch_one(
            conn,
            "select our_army_5m_k, opp_army_5m_k, our_builder_bp_5m, "
            "our_seats_with_factory_5m, our_seat_count from screen_5m_summary",
        )
        our_army_5m_k, opp_army_5m_k, builder_bp_5m, seats_with_factory, seat_count = summary_row
        seat_n = int(seat_count)
        if stage.name == STAGE_5M:
            our_5m.append(float(our_army_5m_k))
            opp_5m.append(float(opp_army_5m_k))
            no_fac_rows.append((sid, max(0, seat_n - int(seats_with_factory)), seat_n))
        if stage.name == STAGE_20M and game_metrics["map"] == ALL_THAT_GLITTERS:
            standing_frames, busy_frames = _fetch_one(
                conn, "select standing_frames, busy_frames from screen_tech_10_20"
            )
            tech_stand += int(standing_frames)
            tech_busy += int(busy_frames)
        _check_resources(
            conn,
            entry.folder,
            sid,
            seat_n,
            cp_minute,
            cp_frame,
            end_frame,
            sql["resources"],
            stage.name,
            float(builder_bp_5m),
            bp_5m,
            res_probs,
        )
        if stage.name in (STAGE_10M, STAGE_20M):
            _check_team_stats(conn, entry.folder, sid, seat_n, sql["team_stats"], ts_probs)

    with views_sql.temporary_database(threads=2, memory_limit="2GB") as conn:
        views_sql.table_of(conn, "unit_meta", resolved_meta)
        analysis = diagnose.analyze_validated_entries(
            conn,
            entries,
            label=label,
            role_lookup=roles,
            general=general,
            role_lookup_missing=role_lookup is None and not roles,
            checkpoint_minutes=_CHECKPOINT_MINUTES,
            on_game_analyzed=on_game,
        )

    planned = len(entries)
    total_seats = sum(t for _, _, t in no_fac_rows)
    extra = StageExtraMetrics(
        fighting_army_5m_k=statistics.fmean(our_5m) if len(our_5m) == planned else None,
        fighting_army_5m_vs_opp_pct=(
            100.0 * sum(our_5m) / sum(opp_5m)
            if len(our_5m) == planned and sum(opp_5m) > 0.0
            else None
        ),
        teams_without_factory_5m_pct=(
            100.0 * sum(m for _, m, _ in no_fac_rows) / total_seats if total_seats > 0 else None
        ),
        per_start_without_factory=tuple(no_fac_rows),
        build_power_per_metal_s_5m=(
            statistics.fmean(bp_5m) if len(bp_5m) == planned and not res_probs else None
        ),
        tech_empty_t2plus_10_20m_pct=(
            100.0 * (tech_stand - tech_busy) / tech_stand if tech_stand > 0 else None
        ),
        tech_standing_min_10_20m=tech_stand / diagnose_sql.FRAMES_PER_MINUTE,
        resource_coverage_problem="; ".join(res_probs) if res_probs else None,
        team_stats_coverage_problem="; ".join(ts_probs) if ts_probs else None,
    )
    identity, map_hashes, played_options = _arm_build_identity(entries, analysis.settings)
    return StageArmResult(
        analysis=analysis,
        extra=extra,
        build_identity=identity,
        map_hashes=map_hashes,
        played_options=played_options,
    )


def check_cross_stage_identity(
    arm_label: str,
    prior_identity: tuple[Any, ...] | None,
    prior_maps: Mapping[str, str],
    stage_name: str,
    stage_result: StageArmResult,
) -> list[str]:
    """Verify stages of one arm used identical build, options, settings, and map hashes."""
    return check_cross_stage_identity_parts(
        arm_label,
        prior_identity,
        prior_maps,
        stage_name,
        stage_result.build_identity,
        stage_result.map_hashes,
    )


def check_cross_stage_identity_parts(
    arm_label: str,
    prior_identity: tuple[Any, ...] | None,
    prior_maps: Mapping[str, str],
    stage_name: str,
    build_identity: tuple[Any, ...],
    map_hashes: Mapping[str, str],
) -> list[str]:
    """Compare raw build identity and map hash dicts across stages of one arm."""
    errors: list[str] = []
    if prior_identity is not None and build_identity != prior_identity:
        errors.append(
            f"{arm_label} stage {stage_name}: build, AI options, or game settings differ from "
            "an earlier stage"
        )
    for map_name, digest in map_hashes.items():
        if map_name in prior_maps and prior_maps[map_name] != digest:
            errors.append(
                f"{arm_label} stage {stage_name}: map_sha256 for {map_name!r} differs from "
                "an earlier stage"
            )
    return errors


def extract_stage_metrics(
    stage_name: str, arm_result: StageArmResult | None
) -> tuple[dict[str, float | None], dict[str, str]]:
    """Extract raw unrounded metrics and missing reasons for one stage arm."""
    if arm_result is None:
        return {}, {}
    summary, raw, extra = arm_result.analysis.summary, arm_result.analysis.raw, arm_result.extra
    total_games = int(summary.get("games") or 0)
    raw_standing = raw["standing_metal_k"]["ours"]
    raw_economy = raw["economy_and_factories"]["ours"]
    raw_milestones = raw["milestones_min"]["ours"]
    metrics: dict[str, float | None] = {}
    missing: dict[str, str] = {}

    if stage_name == STAGE_5M:
        metrics["fighting_army_5m_k"] = extra.fighting_army_5m_k
        metrics["fighting_army_5m_vs_opp_pct"] = extra.fighting_army_5m_vs_opp_pct
        metrics["teams_without_factory_5m_pct"] = extra.teams_without_factory_5m_pct
        metrics["build_power_per_metal_s_5m"] = extra.build_power_per_metal_s_5m
        t1_empty = clean_number((raw_economy["empty_factory_pct"].get("T1") or {}).get("0-10"))
        metrics["empty_t1_factory_0_5m_pct"] = t1_empty
        if t1_empty is None:
            missing["empty_t1_factory_0_5m_pct"] = "0 Tier 1 factory standing time in 0-5.5m"
        if extra.resource_coverage_problem:
            metrics["build_power_per_metal_s_5m"] = None
            missing["build_power_per_metal_s_5m"] = extra.resource_coverage_problem
        return metrics, missing

    if stage_name == STAGE_10M:
        _extract_checkpoint_standing(
            raw_standing.get("10") or {},
            "10m",
            total_games,
            extra.resource_coverage_problem,
            metrics,
            missing,
        )
        _assign_milestone(
            raw_milestones, "first_t2_fac", "first_t2_fac_min", False, metrics, missing
        )
        _populate_overflow(metrics, missing, raw_economy, extra, total_games)
        return metrics, missing

    if stage_name == STAGE_20M:
        t2_empty = clean_number((raw_economy["empty_factory_pct"].get("T2+") or {}).get("10-20"))
        metrics["empty_t2plus_10_20m_pct"] = t2_empty
        if t2_empty is None:
            missing["empty_t2plus_10_20m_pct"] = "0 Tier 2+ factory standing time in 10-20m"
        if (summary.get("coverage") or {}).get("role_lookup_missing"):
            metrics["tech_empty_t2plus_pct"] = None
            missing["tech_empty_t2plus_pct"] = "map role metadata missing (run reason8 maps fetch)"
        elif (
            extra.tech_empty_t2plus_10_20m_pct is None
            or extra.tech_standing_min_10_20m < TECH_MIN_STANDING_MIN_PER_GAME
        ):
            metrics["tech_empty_t2plus_pct"] = None
            missing["tech_empty_t2plus_pct"] = (
                f"Glitters Tech seat had {extra.tech_standing_min_10_20m:.2f} min Tier 2+ "
                f"standing in 10-20m (< {TECH_MIN_STANDING_MIN_PER_GAME:.1f} min)"
            )
        else:
            metrics["tech_empty_t2plus_pct"] = extra.tech_empty_t2plus_10_20m_pct
        _extract_checkpoint_standing(
            raw_standing.get("20") or {},
            "20m",
            total_games,
            extra.resource_coverage_problem,
            metrics,
            missing,
        )
        _assign_milestone(
            raw_milestones, "first_t2_mex", "first_t2_mex_min", False, metrics, missing
        )
        _assign_milestone(raw_milestones, "first_fus", "first_fus_min", True, metrics, missing)
        _populate_overflow(metrics, missing, raw_economy, extra, total_games)
    return metrics, missing


# --- Private helpers: Baseline validation, SQL coverage, flag filtering, and arm identity


def _fetch_one(conn: duckdb.DuckDBPyConnection, query: str) -> tuple[Any, ...]:
    result = conn.execute(query)
    row = result.fetchone()
    if row is None or result.fetchone() is not None:
        raise ValueError(f"Expected single summary row from query: {query}")
    return row


def _flag_covered_by_stage(stage_name: str, metric: str) -> bool:
    """Keep only `eval diagnose` red flags whose full window this stage covers."""
    if metric in _NEVER_COVERED_RED_FLAGS:
        return False
    if metric in _STAGE_20M_ONLY_RED_FLAGS or metric.startswith(
        ("seat_empty_t2:", "seat_army_20m:")
    ):
        return stage_name == STAGE_20M
    if metric in _STAGE_10M_PLUS_RED_FLAGS:
        return stage_name in (STAGE_10M, STAGE_20M)
    return True


def _score_baseline(
    stage: StagePlan,
    baseline_dir: Path,
    *,
    opponent: str,
    candidate_entries: Mapping[tuple[Any, ...], diagnose.ValidatedGameEntry],
    label: str,
    data_dir: Path,
    unit_meta: pl.DataFrame | None,
    role_lookup: Mapping[tuple[str, str], str] | None,
    fallback_plan: Mapping[str, Any] | None,
    baseline_errors: list[str],
    warnings: list[str],
) -> StageArmResult | None:
    try:
        health, entries, errs = inspect_stage_games(
            stage, baseline_dir, opponent=opponent, run_failures={}
        )
        warnings.extend(_unknown_kind_warnings(health, prefix="baseline "))
        planned = len(stage.starts)
        baseline_errors.extend(f"baseline: {e}" for e in errs)
        baseline_errors.extend(
            f"baseline start `{g.start_id}` invalid: {'; '.join(g.problems)}"
            for g in health
            if not g.ok
        )
        gov = aggregate_governor_health(health, planned)
        if gov.skip_reason is None and (gov.pass_pct is None or gov.pass_pct < 100.0):
            detail = gov.missing_reason or "; ".join(gov.offenders)
            baseline_errors.append(f"baseline governor check failed: {detail}")
        lat = aggregate_latency_health(health, planned)
        if lat.max_ms is None or lat.max_ms > DECISION_MS_BUDGET_MS:
            detail = lat.missing_reason or "; ".join(lat.offenders)
            baseline_errors.append(f"baseline latency check failed: {detail}")
        if len(entries) < planned or baseline_errors:
            return None
        for key, c_entry in candidate_entries.items():
            b_entry = entries.get(key)
            if b_entry is None:
                baseline_errors.append(f"baseline: missing start {key}")
                return None
            diagnose.validate_result_structure(b_entry.folder / games.RESULT_NAME, b_entry.result)
            if (
                scoreboard.match_inputs(c_entry.result) != scoreboard.match_inputs(b_entry.result)
                or c_entry.result["identity"]["map_sha256"]
                != b_entry.result["identity"]["map_sha256"]
            ):
                baseline_errors.append(f"baseline: start {key} inputs differ from candidate")
                return None
        arm = analyze_stage_arm(
            stage,
            baseline_dir,
            entries,
            opponent=opponent,
            label=label,
            data_dir=data_dir,
            unit_meta=unit_meta,
            role_lookup=role_lookup,
            fallback_plan=fallback_plan,
        )
        corrupt = int(
            (arm.analysis.summary.get("coverage") or {}).get("general_push_corrupt_games", 0)
        )
        if corrupt > 0:
            baseline_errors.append(
                f"baseline: general push telemetry corrupt in {corrupt}/{planned}"
            )
            return None
        return arm
    except _STRUCTURED_FAILURE_ERRORS as error:
        baseline_errors.append(f"baseline analysis failed: {error}")
        return None


def _read_resource_cadence_frames(folder: Path) -> int:
    game_path = folder / "state.game.parquet"
    if not game_path.is_file():
        return _DEFAULT_RESOURCE_FRAMES
    schema_cols = pl.scan_parquet(game_path).collect_schema().names()
    if "resource_frames" not in schema_cols:
        return _DEFAULT_RESOURCE_FRAMES
    frame = pl.read_parquet(game_path, columns=["resource_frames"])
    if frame.height == 0:
        return _DEFAULT_RESOURCE_FRAMES
    raw = frame.row(0)[0]
    if raw is None:
        return _DEFAULT_RESOURCE_FRAMES
    if type(raw) is not int or raw <= 0:
        raise ValueError(f"{game_path}: invalid resource_frames={raw!r}")
    return raw


def _check_resources(
    conn: duckdb.DuckDBPyConnection,
    folder: Path,
    sid: str,
    seat_n: int,
    cp_minute: int,
    cp_frame: int,
    end_frame: int,
    sql_text: str,
    stage_name: str,
    builder_bp_5m: float,
    bp_5m_ratios: list[float],
    res_probs: list[str],
) -> None:
    res_path = folder / "state.resources.parquet"
    if not res_path.is_file():
        res_probs.append(f"start {sid}: missing state.resources.parquet")
        return
    cadence = _read_resource_cadence_frames(folder)
    win_start = cp_frame - diagnose_sql.INCOME_WINDOW_FRAMES
    win_end = min(end_frame, cp_frame + diagnose_sql.INCOME_WINDOW_FRAMES)
    first_expected = ((win_start + cadence - 1) // cadence) * cadence
    last_expected = (win_end // cadence) * cadence
    expected_frames = max(1, (last_expected - first_expected) // cadence + 1)

    conn.execute("set variable screen_resources_file = ?", [str(res_path)])
    conn.execute("set variable screen_checkpoint_frame = ?", [cp_frame])
    conn.execute("set variable screen_expected_seats = ?", [seat_n])
    conn.execute("set variable screen_cadence = ?", [cadence])
    conn.execute(sql_text)
    res_row = _fetch_one(
        conn,
        "select avg_complete_income, complete_frames, incomplete_frames, duplicate_frames, "
        "off_cadence_frames, min_frame, max_frame, min_gap, max_gap, bad_income "
        "from screen_checkpoint_income",
    )
    (
        avg_inc,
        complete_f,
        incomplete_f,
        duplicate_f,
        off_cadence_f,
        min_frame,
        max_frame,
        min_gap,
        max_gap,
        bad_inc,
    ) = res_row
    if bad_inc:
        raise ValueError(f"{res_path}: non-finite metal_income near {cp_minute}:00")
    if int(duplicate_f) > 0:
        res_probs.append(
            f"start {sid}: {int(duplicate_f)} resource frame(s) near {cp_minute}:00 "
            "have duplicate seat rows"
        )
    elif int(incomplete_f) > 0:
        res_probs.append(
            f"start {sid}: {int(incomplete_f)} resource frame(s) near {cp_minute}:00 "
            "missing seats or null metal_income"
        )
    elif int(off_cadence_f) > 0:
        res_probs.append(
            f"start {sid}: off-cadence resource sampling near {cp_minute}:00 "
            f"({int(off_cadence_f)} off-cadence frames at {cadence}-frame cadence)"
        )
    elif (
        int(complete_f) != expected_frames
        or min_frame is None
        or max_frame is None
        or int(min_frame) != first_expected
        or int(max_frame) != last_expected
        or (
            expected_frames > 1
            and (
                min_gap is None
                or max_gap is None
                or int(min_gap) != cadence
                or int(max_gap) != cadence
            )
        )
    ):
        res_probs.append(
            f"start {sid}: incomplete resource sampling near {cp_minute}:00 "
            f"({int(complete_f)}/{expected_frames} frames at {cadence}-frame cadence)"
        )
    elif avg_inc is None or float(avg_inc) <= 0.0:
        res_probs.append(f"start {sid}: no positive full-side metal_income near {cp_minute}:00")
    elif stage_name == STAGE_5M:
        bp_5m_ratios.append(builder_bp_5m / float(avg_inc))


def _check_team_stats(
    conn: duckdb.DuckDBPyConnection,
    folder: Path,
    sid: str,
    seat_n: int,
    sql_text: str,
    ts_probs: list[str],
) -> None:
    ts_path = folder / "state.team_stats.parquet"
    if not ts_path.is_file():
        ts_probs.append(f"start {sid}: missing state.team_stats.parquet")
        return
    conn.execute("set variable screen_team_stats_file = ?", [str(ts_path)])
    conn.execute(sql_text)
    ts_row = _fetch_one(
        conn,
        "select teams_present, valid_teams, bad_values, metal_produced, metal_excess "
        "from screen_end_team_stats",
    )
    present, valid_t, bad_v, produced, _excess = ts_row
    if bad_v:
        raise ValueError(f"{ts_path}: non-finite metal_produced/metal_excess")
    if int(present) < seat_n or int(valid_t) < seat_n:
        ts_probs.append(
            f"start {sid}: team_stats covers {int(valid_t)}/{seat_n} valid Reason8 seats near end"
        )
    elif float(produced) <= 0.0:
        ts_probs.append(f"start {sid}: non-positive cumulative metal_produced")


def _validate_stage_plan_and_arm(
    stage: StagePlan,
    stage_dir: Path,
    entries: Mapping[tuple[Any, ...], diagnose.ValidatedGameEntry],
) -> None:
    if not entries:
        raise ValueError(f"{stage_dir}: no valid games for stage {stage.name}")
    plan = diagnose.read_plan_if_present(stage_dir)
    if plan is not None:
        raw_starts = plan.get("starts")
        if not isinstance(raw_starts, list):
            raise ValueError(f"{stage_dir}: benchmark.json starts must be a JSON list")
        expected_starts: dict[tuple[Any, ...], str] = {}
        for item in raw_starts:
            if (
                not isinstance(item, Mapping)
                or not isinstance(item.get("key"), list)
                or not isinstance(item.get("content"), str)
            ):
                raise ValueError(f"{stage_dir}: malformed start entry in benchmark.json")
            try:
                start_key = tuple(item["key"])
                expected_starts[start_key] = item["content"]
            except TypeError as error:
                raise ValueError(
                    f"{stage_dir}: invalid start key in benchmark.json: {error}"
                ) from error
        if set(entries) != set(expected_starts):
            raise ValueError(f"{stage_dir}: stage starts differ from benchmark.json plan")
        plan_minutes = plan.get("minutes")
        if (
            plan.get("full_game") is not False
            or type(plan_minutes) not in (int, float)
            or float(plan_minutes) != stage.minutes
        ):
            raise ValueError(
                f"{stage_dir}: benchmark.json plan ({plan_minutes}m, "
                f"full_game={plan.get('full_game')}) does not match stage {stage.name}"
            )
        for key, entry in entries.items():
            ident = entry.result["identity"]
            if (
                benchmark.fingerprint({k: ident[k] for k in scoreboard.CONTENT})
                != expected_starts[key]
                or ident["options"][ident["ais"].index("Reason8")] != plan.get("options")
                or ident["game"] != plan.get("game")
            ):
                raise ValueError(f"{entry.folder}: inputs differ from benchmark.json plan")
    ref_build: tuple[Any, ...] | None = None
    map_hashes: dict[str, str] = {}
    for key, entry in entries.items():
        diagnose.validate_result_structure(entry.folder / games.RESULT_NAME, entry.result)
        ident = entry.result["identity"]
        build = (
            scoreboard.match_inputs(entry.result),
            ident["bots"],
            ident["options"][ident["ais"].index("Reason8")],
        )
        if ref_build is None:
            ref_build = build
        elif build != ref_build:
            raise ValueError(f"{entry.folder}: mixed builds, options, or settings within stage")
        if map_hashes.setdefault(key[0], ident["map_sha256"]) != ident["map_sha256"]:
            raise ValueError(f"{entry.folder}: mixed map_sha256 for {key[0]!r}")


def _arm_build_identity(
    entries: Mapping[tuple[Any, ...], diagnose.ValidatedGameEntry], settings: Mapping[str, Any]
) -> tuple[tuple[Any, ...], dict[str, str], dict[str, str]]:
    ident = next(iter(entries.values())).result["identity"]
    our_side = ident["ais"].index("Reason8")
    played_opts = {str(k): str(v) for k, v in ident["options"][our_side].items()}
    key = (
        ident["game"],
        ident["game_package_sha256"],
        ident["engine_sha256"],
        ident["widget_sha256"],
        json.dumps(ident["bots"], sort_keys=True),
        json.dumps(played_opts, sort_keys=True),
        json.dumps(ident["options"][1 - our_side], sort_keys=True),
        json.dumps(ident["settings"], sort_keys=True),
        json.dumps(dict(settings), sort_keys=True),
    )
    maps = {
        str(e.result["identity"]["map"]): str(e.result["identity"]["map_sha256"])
        for e in entries.values()
    }
    return key, maps, played_opts


def _extract_checkpoint_standing(
    cp: Mapping[str, Any],
    suffix: str,
    total_games: int,
    res_prob: str | None,
    metrics: dict[str, float | None],
    missing: dict[str, str],
) -> None:
    army_k, share_k, bp_k = (
        f"fighting_army_{suffix}_k",
        f"fighting_army_share_{suffix}_pct",
        f"build_power_per_metal_s_{suffix}",
    )
    if int(cp.get("games") or 0) != total_games or total_games <= 0:
        for k in (army_k, share_k, bp_k):
            missing[k] = f"not all games reached {suffix[:-1]}:00 checkpoint"
        return
    metrics[army_k] = clean_number(cp.get("fighting_army_k"))
    metrics[share_k] = clean_number(cp.get("fighting_army_share_pct"))
    if res_prob:
        metrics[bp_k] = None
        missing[bp_k] = res_prob
    elif int(cp.get("build_power_per_metal_s_games") or 0) == total_games:
        metrics[bp_k] = clean_number(cp.get("build_power_per_metal_s"))
    else:
        missing[bp_k] = f"{suffix[:-1]}:00 BP/(metal/s) missing in >=1 game"


def _assign_milestone(
    raw_ms: Mapping[str, Any],
    ms_key: str,
    metric_key: str,
    advisory: bool,
    metrics: dict[str, float | None],
    missing: dict[str, str],
) -> None:
    entry = raw_ms.get(ms_key)
    if not entry:
        metrics[metric_key], missing[metric_key] = None, "milestone record absent"
        return
    if not advisory and "eligible" in entry:
        eligible = int(entry.get("eligible") or 0)
        frames = clean_number(entry.get("censored_p50_frames"))
        if eligible <= 0:
            metrics[metric_key], missing[metric_key] = None, "no games reached milestone deadline"
        elif frames is None:
            missed = int(entry.get("eligible_missed") or 0)
            metrics[metric_key], missing[metric_key] = None, f"missed in {missed}/{eligible} games"
        else:
            metrics[metric_key] = frames / diagnose_sql.FRAMES_PER_MINUTE
        return
    total, reached = int(entry.get("total") or 0), int(entry.get("reached") or 0)
    frames = clean_number(entry.get("p50_frames"))
    if total <= 0 or reached < total or frames is None:
        metrics[metric_key], missing[metric_key] = (
            None,
            f"reached in {reached}/{total} games before stage clock",
        )
    else:
        metrics[metric_key] = frames / diagnose_sql.FRAMES_PER_MINUTE


def _populate_overflow(
    metrics: dict[str, float | None],
    missing: dict[str, str],
    raw_economy: Mapping[str, Any],
    extra: StageExtraMetrics,
    total_games: int,
) -> None:
    if extra.team_stats_coverage_problem:
        metrics["metal_overflow_pct"] = None
        missing["metal_overflow_pct"] = extra.team_stats_coverage_problem
    elif int(raw_economy.get("metal_overflow_games") or 0) == total_games and total_games > 0:
        metrics["metal_overflow_pct"] = clean_number(raw_economy.get("metal_overflow_pct"))
    else:
        metrics["metal_overflow_pct"] = None
        missing["metal_overflow_pct"] = "metal overflow missing in >=1 game (team_stats)"


def _unknown_kind_warnings(game_health: Sequence[Any], *, prefix: str = "") -> list[str]:
    warnings: list[str] = []
    for g in game_health:
        if g.unknown_event_kinds:
            warnings.append(
                f"{prefix}Start `{g.start_id}`: unknown event kinds ignored by reader: "
                + ", ".join(f"{k} ({n})" for k, n in g.unknown_event_kinds)
            )
        if g.unknown_event_fields:
            warnings.append(
                f"{prefix}Start `{g.start_id}`: unknown event fields ignored by reader: "
                + ", ".join(f"{k} ({n})" for k, n in g.unknown_event_fields)
            )
    return warnings


def _format_seat_factory_summary(cand_arm: StageArmResult | None) -> str | None:
    if cand_arm is None or not cand_arm.extra.per_start_without_factory:
        return None
    return "per-start " + ", ".join(
        f"{sid}: {missing}/{total}"
        for sid, missing, total in cand_arm.extra.per_start_without_factory
    )
