"""Fast authentic-clock 8v8 economy and builder screen (`reason8 eval screen-eco`).

Runs authentic-clock 8v8 games from frame 0 in three fail-fast stages (5.5m, 10.5m, 20.5m).
Shares measurement definitions with `eval diagnose` while applying tighter v4/BARb regression
ceilings tuned for 2-3 game screening stages.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from reason8.evaluation import benchmark, diagnose, games
from reason8.evaluation.screen_eco_gates import (
    DEFAULT_FREE_MEMORY_GB,
    DEFAULT_JOBS,
    DEFAULT_OPPONENT,
    DEFAULT_SEED,
    ENGINE_MEMORY_GB,
    STAGE_ALL,
    STAGE_CHOICES,
    StagePlan,
    StageReport,
    build_dry_run_plan,
    reference_notes_for,
    selected_stages,
)
from reason8.evaluation.screen_eco_render import (
    emit_output,
    render_dry_run_markdown,
    render_report_markdown,
)
from reason8.evaluation.screen_eco_run import (
    play_stage_games,
    prepare_live_runner,
    resolve_baseline_stage_dir,
    resolve_dry_run_options,
    resolve_stage_dir,
)
from reason8.evaluation.screen_eco_score import check_cross_stage_identity, score_stage_detailed

__all__ = ["add_arguments", "run", "run_screen", "score_stage"]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--stage", choices=STAGE_CHOICES, default=STAGE_ALL, help="5m, 10m, 20m, or all"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"match seed for all stages (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--fail-fast",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stop after the first failing stage (default: on)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="preflight and reuse matching saved starts under --out (default: off)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", default=False, help="print plan and gates only"
    )
    parser.add_argument(
        "--score-only",
        "--measure-again",
        dest="score_only",
        action="store_true",
        default=False,
        help="re-score saved stage folders under --out without launching engines",
    )
    parser.add_argument("--out", type=Path, default=None, help="output folder (5m/, 10m/, 20m/)")
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="BAR content dir (default: REASON8_BAR_DIR)"
    )
    parser.add_argument(
        "--engine-dir", "--engine", dest="engine_dir", type=Path, default=None, help="engine dir"
    )
    parser.add_argument("--game", type=str, default=None, help="installed BAR game version name")
    parser.add_argument("--opponent", type=str, default=DEFAULT_OPPONENT, help="opponent AI name")
    parser.add_argument(
        "--ai-option", action="append", default=[], metavar="KEY=VALUE", help="override AI option"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=f"engines per stage (default: {DEFAULT_JOBS})",
    )
    parser.add_argument("--timeout", type=float, default=None, help="wall-clock timeout (seconds)")
    parser.add_argument(
        "--free-memory",
        type=float,
        default=DEFAULT_FREE_MEMORY_GB,
        metavar="GB",
        help=(
            f"RAM reserve in GB plus {ENGINE_MEMORY_GB:g} GB/engine "
            f"(default: {DEFAULT_FREE_MEMORY_GB:g})"
        ),
    )
    games.add_threads_argument(parser)
    parser.add_argument("--baseline", type=Path, default=None, help="optional baseline folder")
    parser.add_argument("--candidate-label", type=str, default=None, help="candidate display label")
    parser.add_argument("--baseline-label", type=str, default=None, help="baseline display label")
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        nargs="?",
        const=Path("-"),
        help="write strict JSON to FILE, or print only JSON when omitted",
    )


def run(args: argparse.Namespace) -> int:
    if args.opponent == "Reason8":
        print("Choose an opponent other than Reason8.", file=sys.stderr)
        return 2
    if args.seed < 1:
        print("--seed must be a positive integer.", file=sys.stderr)
        return 2
    if args.jobs < 1:
        print("--jobs must be at least 1.", file=sys.stderr)
        return 2
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        print("--timeout must be a positive finite number.", file=sys.stderr)
        return 2
    if not math.isfinite(args.free_memory) or args.free_memory < 0:
        print("--free-memory must be a finite non-negative number.", file=sys.stderr)
        return 2
    try:
        reference = diagnose.load_human_reference()
        stages = selected_stages(args.stage, seed=args.seed, human_reference=reference)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    if args.dry_run:
        resolved_opts, opts_note = resolve_dry_run_options(args.engine_dir, args.ai_option)
        plan = build_dry_run_plan(
            stages,
            seed=args.seed,
            opponent=args.opponent,
            jobs=args.jobs,
            threads=args.threads,
            free_memory_gb=args.free_memory,
            timeout_override=args.timeout,
            fail_fast=args.fail_fast,
            resume=args.resume,
            out_dir=args.out,
            game=args.game,
            engine_dir=args.engine_dir,
            ai_options=args.ai_option,
            resolved_options=resolved_opts,
            options_note=opts_note,
            baseline_dir=args.baseline,
        )
        emit_output(render_dry_run_markdown(plan), plan, args.json_out)
        return 0

    if args.out is None:
        print("--out is required unless --dry-run is set.", file=sys.stderr)
        return 2
    if not args.score_only and not args.game:
        print("--game is required when launching games.", file=sys.stderr)
        return 2

    data_dir = (args.data_dir or benchmark.default_data_dir()).expanduser().resolve()
    try:
        report = run_screen(
            stages,
            out_dir=args.out.expanduser(),
            data_dir=data_dir,
            engine_dir=args.engine_dir.expanduser() if args.engine_dir else None,
            game=args.game,
            opponent=args.opponent,
            ai_options=args.ai_option,
            jobs=args.jobs,
            threads=args.threads,
            free_memory_gb=args.free_memory,
            timeout=args.timeout,
            fail_fast=args.fail_fast,
            resume=args.resume,
            score_only=args.score_only,
            baseline_dir=args.baseline.expanduser() if args.baseline else None,
            candidate_label=args.candidate_label,
            baseline_label=args.baseline_label,
            human_reference=reference,
        )
    except (OSError, ValueError, duckdb.Error, pl.exceptions.PolarsError) as error:
        print(error, file=sys.stderr)
        return 1

    emit_output(render_report_markdown(report), report, args.json_out)
    return 0 if report["verdict"] == "PASS" else 1


def run_screen(
    stages: Sequence[StagePlan],
    *,
    out_dir: Path,
    data_dir: Path,
    engine_dir: Path | None,
    game: str | None,
    opponent: str,
    ai_options: Sequence[str],
    jobs: int,
    threads: int,
    free_memory_gb: float,
    timeout: float | None,
    fail_fast: bool,
    resume: bool = False,
    score_only: bool,
    baseline_dir: Path | None,
    candidate_label: str | None,
    baseline_label: str | None,
    unit_meta: pl.DataFrame | None = None,
    role_lookup: Mapping[tuple[str, str], str] | None = None,
    human_reference: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run (unless score_only) and score the selected stages with optional fail-fast."""
    reference = human_reference if human_reference is not None else diagnose.load_human_reference()
    single_stage = len(stages) == 1
    runner = (
        None
        if score_only
        else prepare_live_runner(
            stages,
            out_dir=out_dir,
            game=game,
            data_dir=data_dir,
            engine_dir=engine_dir,
            opponent=opponent,
            ai_options=ai_options,
            jobs=jobs,
            threads=threads,
            free_memory_gb=free_memory_gb,
            timeout=timeout,
            resume=resume,
            baseline_dir=baseline_dir,
            single_stage=single_stage,
        )
    )

    started = time.monotonic()
    stage_reports: list[StageReport] = []
    cross_errors: list[str] = []
    baseline_cross_errors: list[str] = []
    cand_id: tuple[Any, ...] | None = None
    cand_maps: dict[str, str] = {}
    base_id: tuple[Any, ...] | None = None
    base_maps: dict[str, str] = {}
    played_opts: dict[str, str] | None = None
    failed_stage: str | None = None
    verified_exports = runner.verified_export_dirs if runner is not None else frozenset()

    for stage in stages:
        if failed_stage is not None and fail_fast:
            stage_reports.append(_skipped_stage_report(stage, failed_stage))
            continue
        stage_dir = resolve_stage_dir(
            out_dir, stage.name, single_stage=single_stage, score_only=score_only
        )
        base_stage_dir = resolve_baseline_stage_dir(
            baseline_dir, stage.name, single_stage=single_stage
        )
        t0 = time.monotonic()
        run_failures = play_stage_games(stage, stage_dir, runner) if runner is not None else {}
        wall_s = round(time.monotonic() - t0, 1) if runner is not None else None
        rep, cand_arm, base_arm = score_stage_detailed(
            stage,
            stage_dir,
            opponent=opponent,
            data_dir=data_dir,
            baseline_dir=base_stage_dir,
            candidate_label=candidate_label or out_dir.name,
            baseline_label=baseline_label or (baseline_dir.name if baseline_dir else None),
            unit_meta=unit_meta,
            role_lookup=role_lookup,
            human_reference=reference,
            run_failures=run_failures,
            wall_seconds=wall_s,
            verified_export_dirs=verified_exports,
        )
        if cand_arm is not None:
            stage_cross = check_cross_stage_identity(
                "candidate", cand_id, cand_maps, stage.name, cand_arm
            )
            if stage_cross:
                cross_errors.extend(stage_cross)
                rep = replace(rep, status="fail", errors=tuple((*rep.errors, *stage_cross)))
            if cand_id is None:
                cand_id, played_opts = cand_arm.build_identity, cand_arm.played_options
            cand_maps.update(cand_arm.map_hashes)
        elif played_opts is None and rep.played_options:
            played_opts = rep.played_options
        if base_arm is not None:
            stage_base_cross = check_cross_stage_identity(
                "baseline", base_id, base_maps, stage.name, base_arm
            )
            if stage_base_cross:
                baseline_cross_errors.extend(stage_base_cross)
                rep = replace(
                    rep,
                    baseline_status="comparison_unavailable",
                    baseline_errors=tuple((*rep.baseline_errors, *stage_base_cross)),
                    gates=tuple(replace(g, baseline=None) for g in rep.gates),
                )
            base_id = base_id or base_arm.build_identity
            base_maps.update(base_arm.map_hashes)
        stage_reports.append(rep)
        if rep.status != "pass" and failed_stage is None:
            failed_stage = stage.name

    limits_ok, limits_note = _check_adr0004_limits(played_opts)
    passed = (
        bool(stage_reports) and not cross_errors and all(r.status == "pass" for r in stage_reports)
    )
    verdict = "FAIL" if not passed else ("PASS" if limits_ok else "PASS (limits off)")
    seeds = sorted({start.seed for stage in stages for start in stage.starts})
    return {
        "mode": "score_only" if score_only else "run",
        "verdict": verdict,
        "seed": seeds[0] if len(seeds) == 1 else None,
        "limits_enforced": limits_ok,
        "limits_note": limits_note,
        "played_options": played_opts,
        "fail_fast": fail_fast,
        "resume": resume,
        "opponent": opponent,
        "candidate_label": candidate_label or out_dir.name,
        "baseline_label": baseline_label or (baseline_dir.name if baseline_dir else None),
        "out_dir": str(out_dir),
        "baseline_dir": str(baseline_dir) if baseline_dir is not None else None,
        "stopped_after_stage": failed_stage if (failed_stage and fail_fast) else None,
        "cross_stage_errors": cross_errors,
        "baseline_cross_stage_errors": baseline_cross_errors,
        "reference_notes": reference_notes_for([s.name for s in stages]),
        "total_wall_seconds": round(time.monotonic() - started, 1),
        "stages": [rep.to_dict() for rep in stage_reports],
    }


def score_stage(
    stage: StagePlan,
    stage_dir: Path,
    *,
    opponent: str = DEFAULT_OPPONENT,
    data_dir: Path,
    baseline_dir: Path | None = None,
    candidate_label: str | None = None,
    baseline_label: str | None = None,
    unit_meta: pl.DataFrame | None = None,
    role_lookup: Mapping[tuple[str, str], str] | None = None,
    human_reference: Mapping[str, Any] | None = None,
    run_failures: Mapping[str, str] | None = None,
    wall_seconds: float | None = None,
) -> StageReport:
    """Validate and score one stage directory against its calibrated gates."""
    report, _, _ = score_stage_detailed(
        stage,
        stage_dir,
        opponent=opponent,
        data_dir=data_dir,
        baseline_dir=baseline_dir,
        candidate_label=candidate_label,
        baseline_label=baseline_label,
        unit_meta=unit_meta,
        role_lookup=role_lookup,
        human_reference=human_reference,
        run_failures=run_failures,
        wall_seconds=wall_seconds,
    )
    return report


# --- Private helpers


def _skipped_stage_report(stage: StagePlan, failed_stage: str) -> StageReport:
    return StageReport(
        stage=stage.name,
        title=stage.title,
        minutes=stage.minutes,
        status="skipped_fail_fast",
        planned_games=len(stage.starts),
        valid_games=0,
        broken_games=0,
        wall_seconds=None,
        games=(),
        gates=(),
        red_flags=(),
        errors=(),
        skip_reason=f"Skipped because stage {failed_stage} failed (--fail-fast).",
    )


def _check_adr0004_limits(played_options: Mapping[str, str] | None) -> tuple[bool, str | None]:
    if not played_options:
        return True, None
    relaxed = [
        f"{key}={played_options.get(key)}"
        for key, req in (("command_budget", "defer"), ("reaction_delays", "on"))
        if played_options.get(key, req) != req
    ]
    if not relaxed:
        return True, None
    return False, f"non-default limits ({', '.join(relaxed)}); exits non-zero as PASS (limits off)"
