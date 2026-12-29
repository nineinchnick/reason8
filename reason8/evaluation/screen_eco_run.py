"""Live engine launching, saved-run preflight, and RAM reservation for `eval screen-eco`."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reason8.evaluation import benchmark, games
from reason8.evaluation.screen_eco_gates import ENGINE_MEMORY_GB, STAGE_NAMES, StagePlan, StartPlan
from reason8.evaluation.screen_eco_inspect import describe_failed_result
from reason8.evaluation.screen_eco_score import (
    check_cross_stage_identity_parts,
    validate_baseline_stage_for_launch,
)
from reason8.headless import run as headless_run

# Longest observed headless engine startup/load time is 127 s (evaluation.md).
_RESERVE_SETTLE_SECONDS = 130.0
_POLL_SECONDS = 30.0


class MemoryReservationGuard:
    """Serialize launches so concurrent workers preserve `free_memory_gb` plus 6.5 GB/engine."""

    def __init__(
        self,
        free_memory_gb: float,
        *,
        settle_seconds: float = _RESERVE_SETTLE_SECONDS,
        poll_seconds: float = _POLL_SECONDS,
        available: Callable[[], float | None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self._free_gb = max(0.0, free_memory_gb)
        self._settle_seconds = settle_seconds
        self._poll_seconds = poll_seconds
        self._available = available
        self._sleep = sleep
        self._monotonic = monotonic
        self._log = log or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self._lock = threading.Lock()
        self._next_token = 0
        self._in_flight: dict[int, float] = {}

    def acquire_launch_slot(self) -> int:
        told = False
        while True:
            with self._lock:
                now = self._monotonic()
                self._in_flight = {
                    tok: ts
                    for tok, ts in self._in_flight.items()
                    if now - ts < self._settle_seconds
                }
                avail = (
                    self._available()
                    if self._available is not None
                    else games.available_gigabytes()
                )
                if avail is None:
                    return self._record_launch(now)
                reserved = len(self._in_flight) * ENGINE_MEMORY_GB
                needed = self._free_gb + ENGINE_MEMORY_GB
                if avail - reserved >= needed:
                    return self._record_launch(now)
                if not told:
                    self._log(
                        f"waiting: {avail:.1f} GB available ({reserved:.1f} GB launching), "
                        f"need >= {needed:.1f} GB ({self._free_gb:g} GB reserve + "
                        f"{ENGINE_MEMORY_GB:g} GB/engine)"
                    )
                    told = True
            self._sleep(self._poll_seconds)

    def release_launch_slot(self, token: int) -> None:
        if token < 0:
            return
        with self._lock:
            self._in_flight.pop(token, None)

    def _record_launch(self, now: float) -> int:
        token = self._next_token
        self._next_token += 1
        self._in_flight[token] = now
        return token


@dataclass(frozen=True, kw_only=True)
class LiveRunner:
    data_dir: Path
    engine_dir: Path
    game: str
    opponent: str
    options: Mapping[str, str]
    content_by_map: Mapping[str, dict[str, Any]]
    stage_plans: Mapping[str, dict[str, Any]]
    resumed_results: Mapping[str, Mapping[str, dict[str, Any]]]
    verified_export_dirs: frozenset[Path]
    jobs: int
    threads: int
    timeout_override: float | None
    resume: bool
    mem_guard: MemoryReservationGuard


def prepare_live_runner(
    stages: Sequence[StagePlan],
    *,
    out_dir: Path,
    game: str | None,
    data_dir: Path,
    engine_dir: Path | None,
    opponent: str,
    ai_options: Sequence[str],
    jobs: int,
    threads: int,
    free_memory_gb: float,
    timeout: float | None,
    resume: bool,
    baseline_dir: Path | None,
    single_stage: bool,
) -> LiveRunner:
    """Verify options, installation, baseline contents, and all stage folders before launch."""
    if not game:
        raise ValueError("game is required when score_only is False")
    resolved_engine = (
        engine_dir.resolve() if engine_dir is not None else headless_run.find_engine(data_dir, None)
    )
    games.require_installed_ais(resolved_engine, ("Reason8", opponent))
    options = games.parse_options(
        [*benchmark.default_options(resolved_engine), *ai_options],
        engine_dir=resolved_engine,
        ai="Reason8",
    )
    if options.get("event_file") == "off":
        raise ValueError(
            "event_file=off cannot be used with eval screen-eco because health gates require "
            "Reason8 event files"
        )
    all_specs = [start.to_game_spec(opponent) for stage in stages for start in stage.starts]
    content = benchmark.installed_content_by_map(resolved_engine, data_dir, game, all_specs)
    try:
        benchmark.build_hashes(content[all_specs[0].map_name])
    except KeyError as error:
        raise ValueError(
            f"{resolved_engine}: installation is missing scoreboard-required file {error}"
        ) from error

    if baseline_dir is not None:
        expected_settings = dict(headless_run.BASE_SETTINGS)
        expected_settings["Reason8SnapshotFrames"] = int(games.SNAPSHOT_SECONDS * 30)
        expected_settings["Reason8Events"] = 1
        if threads:
            expected_settings["WorkerThreadCount"] = threads
        base_id: tuple[Any, ...] | None = None
        base_maps: dict[str, str] = {}
        for stage in stages:
            bdir = resolve_baseline_stage_dir(baseline_dir, stage.name, single_stage=single_stage)
            if bdir is None:
                raise ValueError(f"baseline stage directory missing before launch: {baseline_dir}")
            stage_id, stage_maps = validate_baseline_stage_for_launch(
                stage,
                bdir,
                opponent=opponent,
                expected_game=game,
                content_by_map=content,
                expected_settings=expected_settings,
            )
            cross_errs = check_cross_stage_identity_parts(
                "baseline", base_id, base_maps, stage.name, stage_id, stage_maps
            )
            if cross_errs:
                raise ValueError(cross_errs[0])
            base_id = base_id or stage_id
            base_maps.update(stage_maps)

    stage_plans: dict[str, dict[str, Any]] = {}
    resumed_results: dict[str, dict[str, dict[str, Any]]] = {}
    verified_dirs: set[Path] = set()
    for stage in stages:
        specs = [(s, s.to_game_spec(opponent)) for s in stage.starts]
        stage_timeout = timeout if timeout is not None else stage.timeout_seconds
        plan = benchmark.build_plan(
            game,
            minutes=stage.minutes,
            full_game=False,
            options=options,
            engine=resolved_engine,
            specs=[spec for _, spec in specs],
            content_by_map=content,
        )
        stage_dir = resolve_stage_dir(
            out_dir, stage.name, single_stage=single_stage, score_only=False
        )
        resumed_by_id, stage_verified = _preflight_stage_dir(
            stage_dir,
            plan=plan,
            specs=specs,
            stage=stage,
            timeout=stage_timeout,
            resume=resume,
            game=game,
            options=options,
            content_by_map=content,
            data_dir=data_dir,
            engine_dir=resolved_engine,
            threads=threads,
        )
        stage_plans[stage.name] = plan
        resumed_results[stage.name] = resumed_by_id
        verified_dirs.update(stage_verified)

    return LiveRunner(
        data_dir=data_dir,
        engine_dir=resolved_engine,
        game=game,
        opponent=opponent,
        options=options,
        content_by_map=content,
        stage_plans=stage_plans,
        resumed_results=resumed_results,
        verified_export_dirs=frozenset(verified_dirs),
        jobs=jobs,
        threads=threads,
        timeout_override=timeout,
        resume=resume,
        mem_guard=MemoryReservationGuard(free_memory_gb),
    )


def resolve_dry_run_options(
    engine_dir: Path | None, ai_options: Sequence[str]
) -> tuple[dict[str, str] | None, str]:
    """Resolve effective AI options when `--engine-dir` is available, else mark unresolved."""
    if engine_dir is None:
        return (
            None,
            "unresolved (pass --engine-dir to resolve manifest retreat settings, log_inputs, "
            "and AIOptions.lua defaults)",
        )
    resolved = engine_dir.expanduser().resolve()
    try:
        opts = games.parse_options(
            [*benchmark.default_options(resolved), *ai_options], engine_dir=resolved, ai="Reason8"
        )
        return opts, f"resolved from {resolved}"
    except (OSError, ValueError, SystemExit) as error:
        return None, f"unresolved ({error})"


def play_stage_games(stage: StagePlan, stage_dir: Path, runner: LiveRunner) -> dict[str, str]:
    """Write `benchmark.json`, reuse preflighted starts, and play missing starts concurrently."""
    specs = [(s, s.to_game_spec(runner.opponent)) for s in stage.starts]
    timeout = (
        runner.timeout_override if runner.timeout_override is not None else stage.timeout_seconds
    )
    benchmark.write_plan(stage_dir / benchmark.PLAN, runner.stage_plans[stage.name])
    resumed_stage = runner.resumed_results.get(stage.name, {})
    unit_defs = (
        games.game_unit_defs(runner.data_dir, runner.game)
        if any(s.start_id not in resumed_stage for s, _ in specs)
        else {}
    )
    print_lock = threading.Lock()
    failures: dict[str, str] = {}

    def one(item: tuple[StartPlan, games.GameSpec]) -> tuple[str, dict[str, Any]]:
        start, spec = item
        if start.start_id in resumed_stage:
            res = resumed_stage[start.start_id]
            info = res.get("run") or {}
            with print_lock:
                print(
                    f"[{stage_dir.name}] {start.start_id} {spec.name} resumed: "
                    f"{info.get('wall_seconds')} s, {info.get('peak_rss_mb')} MB",
                    file=sys.stderr,
                    flush=True,
                )
            return start.start_id, res

        launch_token: list[int] = []

        def reserve() -> None:
            launch_token.append(runner.mem_guard.acquire_launch_slot())

        try:
            _, res = benchmark.play_slot(
                spec,
                raw_slot=stage_dir / "raw" / start.start_id,
                failed_slot=stage_dir / "failed" / start.start_id,
                data_dir=runner.data_dir,
                engine_dir=runner.engine_dir,
                game=runner.game,
                minutes=stage.minutes,
                timeout=timeout,
                options=runner.options,
                unit_defs=unit_defs,
                expected_content=runner.content_by_map[start.map_name],
                full_game=False,
                threads=runner.threads,
                before_launch=reserve,
            )
        finally:
            if launch_token:
                runner.mem_guard.release_launch_slot(launch_token[0])
        info = res.get("run") or {}
        status = "ok" if res.get("ok") is True else "FAILED"
        with print_lock:
            print(
                f"[{stage_dir.name}] {start.start_id} {spec.name} {status}: "
                f"{info.get('wall_seconds')} s, {info.get('peak_rss_mb')} MB",
                file=sys.stderr,
                flush=True,
            )
        return start.start_id, res

    with ThreadPoolExecutor(max_workers=min(max(1, runner.jobs), len(specs))) as pool:
        for start_id, result in pool.map(one, specs):
            if result.get("ok") is not True:
                failures[start_id] = describe_failed_result(result)
    return failures


def resolve_stage_dir(
    out_dir: Path, stage_name: str, *, single_stage: bool, score_only: bool
) -> Path:
    sub_dir = out_dir / stage_name
    if not score_only or sub_dir.is_dir():
        return sub_dir
    if single_stage and ((out_dir / "raw").is_dir() or any(out_dir.rglob(games.RESULT_NAME))):
        return out_dir
    return sub_dir


def resolve_baseline_stage_dir(
    baseline_dir: Path | None, stage_name: str, *, single_stage: bool
) -> Path | None:
    if baseline_dir is None:
        return None
    sub_dir = baseline_dir / stage_name
    if sub_dir.is_dir():
        return sub_dir
    if single_stage and not any((baseline_dir / name).is_dir() for name in STAGE_NAMES):
        if (baseline_dir / "raw").is_dir() or any(baseline_dir.rglob(games.RESULT_NAME)):
            return baseline_dir
    return sub_dir


# --- Private helpers


def _preflight_stage_dir(
    stage_dir: Path,
    *,
    plan: Mapping[str, Any],
    specs: Sequence[tuple[StartPlan, games.GameSpec]],
    stage: StagePlan,
    timeout: float,
    resume: bool,
    game: str,
    options: Mapping[str, str],
    content_by_map: Mapping[str, dict[str, Any]],
    data_dir: Path,
    engine_dir: Path,
    threads: int,
) -> tuple[dict[str, dict[str, Any]], set[Path]]:
    if not stage_dir.exists() or not any(stage_dir.iterdir()):
        return {}, set()
    if not resume:
        raise ValueError(
            f"{stage_dir}: output directory is not empty; pass --resume to reuse matching starts "
            "or choose a fresh --out directory"
        )
    plan_path = stage_dir / benchmark.PLAN
    expected_text = json.dumps(plan, indent=2) + "\n"
    if not plan_path.is_file() or plan_path.read_text(encoding="utf-8") != expected_text:
        raise ValueError(f"{stage_dir}: cannot --resume; {benchmark.PLAN} is missing or differs")

    resumed_by_dir: dict[Path, dict[str, Any]] = {}
    resumed_by_id: dict[str, dict[str, Any]] = {}
    try:
        for start, spec in specs:
            raw_slot = stage_dir / "raw" / start.start_id
            if not raw_slot.exists():
                continue
            game_dir = raw_slot / spec.name
            if not game_dir.is_dir() or not (game_dir / games.RESULT_NAME).is_file():
                raise ValueError(
                    f"{raw_slot}: incomplete committed start slot (missing "
                    f"{spec.name}/{games.RESULT_NAME}); remove it or use a fresh --out directory"
                )
            inputs = games.game_inputs(
                spec,
                map_name=start.map_name,
                game=game,
                minutes=stage.minutes,
                timeout=timeout,
                options=options,
                full_game=False,
                deathmode="neverend",
                content=content_by_map[start.map_name],
                game_dir=game_dir,
                data_dir=data_dir,
                engine_dir=engine_dir,
                threads=threads,
            )
            existing = games.saved_result(game_dir, inputs.identity)
            if existing is None or existing.get("ok") is not True:
                raise ValueError(
                    f"{raw_slot}: committed raw slot is not a valid passed result; "
                    "remove it or use a fresh --out directory"
                )
            resumed_by_dir[game_dir] = existing
            resumed_by_id[start.start_id] = existing
    except Exception, SystemExit:
        games.refuse_unbacked_exports(resumed_by_dir)
        raise
    games.refuse_unbacked_exports(resumed_by_dir)
    return resumed_by_id, {path.resolve() for path in resumed_by_dir}
