"""Shared synthetic game builders and boundary fakes for `eval screen-eco` tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from reason8.bot import budget
from reason8.bot import events as bot_events
from reason8.evaluation import (
    benchmark,
    diagnose,
    diagnose_sql,
    games,
    screen_eco,
    screen_eco_score,
)
from reason8.evaluation.screen_eco_gates import StagePlan, StartPlan
from tests.evaluation import diagnose_fixtures as fixtures

FPM = fixtures.FPM
RESOURCE_CADENCE_FRAMES = 30


def make_data_dir(tmp_path: Path) -> Path:
    data_dir = tmp_path / "bar"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def run_screen_helper(
    stages: Any,
    out_dir: Path,
    data_dir: Path,
    *,
    engine_dir: Path | None = None,
    game: str | None = "Synthetic BAR",
    ai_options: list[str] | None = None,
    fail_fast: bool = True,
    resume: bool = False,
    score_only: bool = False,
    baseline_dir: Path | None = None,
    label: str = "Test",
    **extra: Any,
) -> dict[str, Any]:
    return screen_eco.run_screen(
        stages,
        out_dir=out_dir,
        data_dir=data_dir,
        engine_dir=engine_dir,
        game=game,
        opponent="BARb",
        ai_options=ai_options or [],
        jobs=2,
        threads=1,
        free_memory_gb=8.0,
        timeout=None,
        fail_fast=fail_fast,
        resume=resume,
        score_only=score_only,
        baseline_dir=baseline_dir,
        candidate_label=label,
        baseline_label="Base" if baseline_dir is not None else None,
        **extra,
    )


def patch_unit_and_roles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diagnose, "build_unit_meta", lambda _defs: fixtures.UNIT_META)
    monkeypatch.setattr(screen_eco_score, "evaluation_unit_defs", lambda _d, _g: fixtures.UNIT_DEFS)
    monkeypatch.setattr(games, "game_unit_defs", lambda _d, _g: fixtures.UNIT_DEFS)
    monkeypatch.setattr(diagnose, "load_role_lookup", lambda _d=None: fixtures.ROLE_LOOKUP)


def install_fake_live_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stage_overrides: dict[str, dict[str, Any]] | None = None,
    played_calls: list[tuple[str, str]] | None = None,
    missing_general_manifest: bool = False,
) -> dict[str, Any]:
    """Mock external engine/installation boundaries while exercising real launch & preflight."""
    content_template: dict[str, Any] = {
        "engine_sha256": fixtures.ENGINE_SHA,
        "game_package_sha256": fixtures.GAME_PKG_SHA,
        "map_sha256": fixtures.MAP_SHA,
        "widget_sha256": fixtures.WIDGET_SHA,
        "bots": {
            "Reason8": {
                "version": "0.1",
                "files_sha256": {
                    "libSkirmishAI.so": fixtures.LIBRARY_SHA,
                    "reason8/policy.r8onnx": fixtures.POLICY_SHA,
                    "reason8/army_general/general.onnx": fixtures.GENERAL_SHA,
                    "reason8/army_general/manifest.json": fixtures.MANIFEST_SHA,
                },
            },
            "BARb": {"version": "stable", "files_sha256": {"libSkirmishAI.so": "3" * 64}},
        },
    }
    if missing_general_manifest:
        del content_template["bots"]["Reason8"]["files_sha256"][
            "reason8/army_general/manifest.json"
        ]
    base_opts = {
        "army_control": "general",
        "command_budget": "defer",
        "general_retreat": "learned",
        "general_retreat_cut": "0.50",
        "log_inputs": "off",
        "reaction_delays": "on",
        "team_pings": "on",
    }

    def fake_parse_options(raw_opts: list[str], **_kw: Any) -> dict[str, str]:
        parsed = dict(base_opts)
        for item in raw_opts:
            if "=" in item:
                key, value = item.split("=", 1)
                parsed[key] = value
        return parsed

    monkeypatch.setattr(games, "require_installed_ais", lambda _e, _ais: None)
    monkeypatch.setattr(benchmark, "default_options", lambda _e: benchmark.DEFAULT_OPTIONS)
    monkeypatch.setattr(
        benchmark, "installed_general", lambda _e: {"retreat_cut": 0.5, "last_frame": None}
    )
    monkeypatch.setattr(games, "parse_options", fake_parse_options)
    monkeypatch.setattr(
        games, "installed_content", lambda _e, _d, _g, _m, _ais, _dig=None: dict(content_template)
    )
    monkeypatch.setattr(games, "available_gigabytes", lambda: 40.0)
    patch_unit_and_roles(monkeypatch)

    stage_by_minutes = {5.5: "5m", 10.5: "10m", 20.5: "20m"}
    defaults_by_stage = {
        "5m": {"our_fighter_count": 30, "opp_fighter_count": 28, "metal_income_per_team": 10.0},
        "10m": {"our_fighter_count": 90, "opp_fighter_count": 80, "metal_income_per_team": 10.0},
        "20m": {"our_fighter_count": 240, "opp_fighter_count": 180, "metal_income_per_team": 10.0},
    }

    def fake_play_game(spec: games.GameSpec, *, out_dir: Path, minutes: float, **_kw: Any) -> dict:
        stage_name = stage_by_minutes[minutes]
        slot_name = out_dir.name
        start_id = slot_name.removesuffix(".partial")
        stage_dir = out_dir.parent.parent
        if played_calls is not None:
            played_calls.append((stage_name, start_id))
        start = StartPlan(
            start_id=start_id,
            map_name=str(spec.map_name),
            seed=spec.seed,
            side=spec.game,  # type: ignore[arg-type]
        )
        params = {**defaults_by_stage[stage_name], **(stage_overrides or {}).get(stage_name, {})}
        game_dir = write_synthetic_start(
            stage_dir,
            start,
            stage_name=stage_name,
            minutes=minutes,
            slot_subdir=slot_name,
            **params,
        )
        return json.loads((game_dir / "result.json").read_text(encoding="utf-8"))

    monkeypatch.setattr(games, "play_game", fake_play_game)
    return content_template


def assert_aligned_markdown_tables(text: str) -> None:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("|"):
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    assert blocks, "expected at least one Markdown table"
    for block in blocks:
        assert len({len(row) for row in block}) == 1, "misaligned table:\n" + "\n".join(block)


def build_healthy_events(
    *,
    our_ally: int,
    stage_name: str,
    our_fighter_count: int = 120,
    opp_fighter_count: int = 100,
    t1_busy_fraction: float = 0.90,
    t2_busy_fraction: float = 0.92,
    tech_t2_busy_fraction: float = 0.92,
    tech_t2_early_busy_only: bool = False,
    factories_built_by_5m: int = 8,
    t2_fac_frame: int | None = None,
    t2_fac_min: float = 6.0,
    t2_mex_min: float = 9.0,
    fus_min: float = 15.0,
    include_tech_t2: bool = True,
) -> list[tuple[Any, ...]]:
    our_teams = list(range(8)) if our_ally == 0 else list(range(8, 16))
    opp_teams = list(range(8, 16)) if our_ally == 0 else list(range(8))
    tech_team = our_teams[6]
    end_frame = int({"5m": 5.5, "10m": 10.5, "20m": 20.5}[stage_name] * FPM)
    rows: list[tuple[Any, ...]] = []
    uid = 10

    for team in (*our_teams, *opp_teams):
        rows.append((0, "created", uid, "armcom", team, 100, 100, None, -1, False))
        rows.append((0, "finished", uid, "armcom", team, 100, 100, None, -1, False))
        uid += 1

    for idx, team in enumerate(our_teams):
        if idx >= factories_built_by_5m:
            continue
        fac_id = uid
        uid += 1
        rows.append((300, "created", fac_id, "armlab", team, 150, 150, None, -1, False))
        rows.append((600, "finished", fac_id, "armlab", team, 150, 150, None, -1, False))
        win_end = min(end_frame, 10 * FPM)
        busy_end = 600 + int((win_end - 600) * t1_busy_fraction)
        if busy_end > 600:
            cid = uid
            uid += 1
            rows.append((600, "created", cid, "armck", team, 160, 160, fac_id, -1, False))
            rows.append((busy_end, "finished", cid, "armck", team, 160, 160, fac_id, -1, False))

    for i in range(our_fighter_count):
        team = our_teams[i % len(our_teams)]
        rows.append((1800, "created", uid, "armpt", team, 300, 300, None, -1, False))
        rows.append((2400, "finished", uid, "armpt", team, 300, 300, None, -1, False))
        uid += 1
    for i in range(opp_fighter_count):
        team = opp_teams[i % len(opp_teams)]
        rows.append((1800, "created", uid, "armpt", team, 900, 900, None, -1, False))
        rows.append((2400, "finished", uid, "armpt", team, 900, 900, None, -1, False))
        uid += 1

    resolved_t2_frame = t2_fac_frame if t2_fac_frame is not None else int(t2_fac_min * FPM)
    if stage_name in ("10m", "20m") and resolved_t2_frame <= end_frame:
        fac_id = uid
        uid += 1
        rows.append(
            (
                resolved_t2_frame - 300,
                "created",
                fac_id,
                "armalab",
                our_teams[0],
                200,
                200,
                None,
                -1,
                False,
            )
        )
        rows.append(
            (
                resolved_t2_frame,
                "finished",
                fac_id,
                "armalab",
                our_teams[0],
                200,
                200,
                None,
                -1,
                False,
            )
        )
        if stage_name == "20m":
            b_start = max(resolved_t2_frame, 10 * FPM)
            b_end = b_start + int((20 * FPM - b_start) * t2_busy_fraction)
            if b_end > b_start:
                cid = uid
                uid += 1
                rows.append(
                    (b_start, "created", cid, "armpw", our_teams[0], 210, 210, fac_id, -1, False)
                )
                rows.append(
                    (b_end, "finished", cid, "armpw", our_teams[0], 210, 210, fac_id, -1, False)
                )

    if stage_name == "20m":
        if include_tech_t2:
            tfac = uid
            uid += 1
            rows.append(
                (
                    resolved_t2_frame - 300,
                    "created",
                    tfac,
                    "armalab",
                    tech_team,
                    220,
                    220,
                    None,
                    -1,
                    False,
                )
            )
            rows.append(
                (
                    resolved_t2_frame,
                    "finished",
                    tfac,
                    "armalab",
                    tech_team,
                    220,
                    220,
                    None,
                    -1,
                    False,
                )
            )
            if tech_t2_early_busy_only:
                # Busy only in 6-10m (before 18000), completely idle during 10-20m [18000, 36000)!
                cid = uid
                uid += 1
                rows.append(
                    (
                        resolved_t2_frame,
                        "created",
                        cid,
                        "armpw",
                        tech_team,
                        225,
                        225,
                        tfac,
                        -1,
                        False,
                    )
                )
                rows.append(
                    (10 * FPM, "finished", cid, "armpw", tech_team, 225, 225, tfac, -1, False)
                )
            else:
                b_start = max(resolved_t2_frame, 10 * FPM)
                b_end = b_start + int((20 * FPM - b_start) * tech_t2_busy_fraction)
                if b_end > b_start:
                    cid = uid
                    uid += 1
                    rows.append(
                        (b_start, "created", cid, "armpw", tech_team, 225, 225, tfac, -1, False)
                    )
                    rows.append(
                        (b_end, "finished", cid, "armpw", tech_team, 225, 225, tfac, -1, False)
                    )
        mex_f = int(t2_mex_min * FPM)
        if mex_f <= end_frame:
            rows.append(
                (mex_f - 300, "created", uid, "armmoho", our_teams[1], 250, 250, None, -1, False)
            )
            rows.append(
                (mex_f, "finished", uid, "armmoho", our_teams[1], 250, 250, None, -1, False)
            )
            uid += 1
        fus_f = int(fus_min * FPM)
        if fus_f <= end_frame:
            rows.append(
                (fus_f - 300, "created", uid, "armfus", tech_team, 260, 260, None, -1, False)
            )
            rows.append((fus_f, "finished", uid, "armfus", tech_team, 260, 260, None, -1, False))
            uid += 1
    return rows


def write_synthetic_start(
    stage_dir: Path,
    start: StartPlan,
    *,
    stage_name: str,
    minutes: float,
    opponent: str = "BARb",
    our_fighter_count: int = 120,
    opp_fighter_count: int = 100,
    t1_busy_fraction: float = 0.90,
    t2_busy_fraction: float = 0.92,
    tech_t2_busy_fraction: float = 0.92,
    tech_t2_early_busy_only: bool = False,
    factories_built_by_5m: int = 8,
    t2_fac_frame: int | None = None,
    t2_fac_min: float = 6.0,
    t2_mex_min: float = 9.0,
    fus_min: float = 15.0,
    include_tech_t2: bool = True,
    metal_income_per_team: float = 10.0,
    metal_pull_per_team: float = 5.0,
    metal_stored_per_team: float = 500.0,
    metal_excess: float = 5.0,
    include_resources: bool = True,
    single_frame_resources: bool = False,
    drop_resource_team: int | None = None,
    null_resource_team: int | None = None,
    duplicate_resource_team: int | None = None,
    include_team_stats: bool = True,
    drop_team_stats_team: int | None = None,
    ok: bool = True,
    exit_code: int = 0,
    desyncs: int = 0,
    max_ms: Any = 12.5,
    dropped: int = 0,
    command_budget: str = "defer",
    reaction_delays: str = "on",
    policy_sha: str = fixtures.POLICY_SHA,
    map_sha: str = fixtures.MAP_SHA,
    identity_frames_override: int | None = None,
    outcome_end_frame_override: int | None = None,
    full_game: bool = False,
    deathmode: str = "neverend",
    write_events_file: bool = True,
    corrupt_event_line: bool = False,
    extra_bot_events: list[bot_events.Event] | None = None,
    extra_raw_event_lines: list[dict[str, Any]] | None = None,
    omit_governor_total: bool = False,
    omit_governor_optional_counters: bool = False,
    omit_final_decision_times_team: int | None = None,
    omit_release_team: int | None = None,
    omit_all_releases: bool = False,
    corrupt_general_times_count: bool = False,
    omit_general_times_team: int | None = None,
    teams_override: list[dict[str, Any]] | None = None,
    custom_events: list[tuple[Any, ...]] | None = None,
    slot_subdir: str | None = None,
    root_subdir: str = "raw",
) -> Path:
    spec = start.to_game_spec(opponent)
    slot_name = slot_subdir if slot_subdir is not None else start.start_id
    game_dir = stage_dir / root_subdir / slot_name / spec.name
    our_ally = 0 if start.side == "a" else 1
    cap_frames = (
        identity_frames_override if identity_frames_override is not None else round(minutes * FPM)
    )
    end_frame = outcome_end_frame_override if outcome_end_frame_override is not None else cap_frames
    teams = (
        teams_override
        if teams_override is not None
        else fixtures._default_teams(
            our_ally=our_ally,
            our_faction=start.reason8_faction,
            opp_faction=start.sides[1 - our_ally],
        )
    )
    our_teams = [int(team["team"]) for team in teams if team.get("ai") == "Reason8"]
    events = (
        custom_events
        if custom_events is not None
        else build_healthy_events(
            our_ally=our_ally,
            stage_name=stage_name,
            our_fighter_count=our_fighter_count,
            opp_fighter_count=opp_fighter_count,
            t1_busy_fraction=t1_busy_fraction,
            t2_busy_fraction=t2_busy_fraction,
            tech_t2_busy_fraction=tech_t2_busy_fraction,
            tech_t2_early_busy_only=tech_t2_early_busy_only,
            factories_built_by_5m=factories_built_by_5m,
            t2_fac_frame=t2_fac_frame,
            t2_fac_min=t2_fac_min,
            t2_mex_min=t2_mex_min,
            fus_min=fus_min,
            include_tech_t2=include_tech_t2,
        )
    )
    options = {
        "army_control": "general",
        "command_budget": command_budget,
        "general_retreat": "learned",
        "general_retreat_cut": "0.50",
        "log_inputs": "off",
        "reaction_delays": reaction_delays,
        "team_pings": "on",
    }
    options_by_ally = [options, {}] if our_ally == 0 else [{}, options]
    result = {
        "ok": ok,
        "map": start.map_name,
        "seed": start.seed,
        "ais": list(spec.ais),
        "run": {
            "exit_code": exit_code,
            "timed_out": False,
            "desyncs": desyncs,
            "frames": end_frame,
            "wall_seconds": 42.0,
            "peak_rss_mb": 4800,
        },
        "identity": {
            "game": "Synthetic BAR",
            "game_package_sha256": fixtures.GAME_PKG_SHA,
            "engine_sha256": fixtures.ENGINE_SHA,
            "widget_sha256": fixtures.WIDGET_SHA,
            "map": start.map_name,
            "map_sha256": map_sha,
            "seed": start.seed,
            "side": start.side,
            "ais": list(spec.ais),
            "sides": list(start.sides),
            "frames": cap_frames,
            "full_game": full_game,
            "deathmode": deathmode,
            "settings": {"startmetal": 1000},
            "options": options_by_ally,
            "bots": {
                "Reason8": {
                    "version": "0.1",
                    "files_sha256": {
                        "libSkirmishAI.so": fixtures.LIBRARY_SHA,
                        "reason8/policy.r8onnx": policy_sha,
                        "reason8/army_general/general.onnx": fixtures.GENERAL_SHA,
                        "reason8/army_general/manifest.json": fixtures.MANIFEST_SHA,
                    },
                },
                opponent: {"version": "stable", "files_sha256": {"libSkirmishAI.so": "3" * 64}},
            },
        },
        "outcome": {
            "end_frame": end_frame,
            "end_reason": "maxframe",
            "winning_ally_teams": [],
            "winner_ai": "draw",
        },
        "teams": teams,
    }
    game_dir.mkdir(parents=True, exist_ok=True)
    (game_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
    fixtures._write_game_table(game_dir, end_frame=end_frame, end_reason="maxframe", winners=[])
    fixtures._write_events(game_dir, events)

    if include_resources:
        res_rows: list[tuple[Any, ...]] = []
        sampled_frames: set[int] = set()
        for minute in (5, 10, 20):
            cp_frame = minute * FPM
            if cp_frame > end_frame:
                continue
            if single_frame_resources:
                sampled_frames.add(cp_frame)
            else:
                win_start = cp_frame - diagnose_sql.INCOME_WINDOW_FRAMES
                win_end = min(end_frame, cp_frame + diagnose_sql.INCOME_WINDOW_FRAMES)
                sampled_frames.update(range(win_start, win_end + 1, RESOURCE_CADENCE_FRAMES))
        for frame in sorted(sampled_frames):
            for team in range(16):
                if team == drop_resource_team:
                    continue
                inc = None if team == null_resource_team else metal_income_per_team
                row = (
                    frame,
                    team,
                    metal_stored_per_team,
                    1000.0,
                    inc,
                    metal_pull_per_team,
                    500.0,
                    1000.0,
                    100.0,
                    50.0,
                )
                res_rows.append(row)
                if duplicate_resource_team is not None and team == duplicate_resource_team:
                    res_rows.append(row)
        fixtures._write_resources(game_dir, res_rows)

    if include_team_stats:
        ts_rows = [
            (end_frame, team, 10000.0, 9500.0, metal_excess)
            for team in range(16)
            if team != drop_team_stats_team
        ]
        fixtures._write_team_stats(game_dir, ts_rows)

    if write_events_file:
        _write_bot_events(
            game_dir,
            our_teams=our_teams,
            options=options,
            policy_sha=policy_sha,
            command_budget=command_budget,
            max_ms=max_ms,
            dropped=dropped,
            corrupt_event_line=corrupt_event_line,
            extra_bot_events=extra_bot_events,
            extra_raw_event_lines=extra_raw_event_lines,
            omit_governor_total=omit_governor_total,
            omit_governor_optional_counters=omit_governor_optional_counters,
            omit_final_decision_times_team=omit_final_decision_times_team,
            omit_release_team=omit_release_team,
            omit_all_releases=omit_all_releases,
            corrupt_general_times_count=corrupt_general_times_count,
            omit_general_times_team=omit_general_times_team,
        )
    return game_dir


def build_healthy_stage_dir(root: Path, stage: StagePlan, **overrides: Any) -> Path:
    stage_dir = root / stage.name
    defaults_by_stage: dict[str, dict[str, Any]] = {
        "5m": {"our_fighter_count": 30, "opp_fighter_count": 28, "metal_income_per_team": 10.0},
        "10m": {"our_fighter_count": 90, "opp_fighter_count": 80, "metal_income_per_team": 10.0},
        "20m": {"our_fighter_count": 240, "opp_fighter_count": 180, "metal_income_per_team": 10.0},
    }
    params = {**defaults_by_stage[stage.name], **overrides}
    for start in stage.starts:
        write_synthetic_start(
            stage_dir, start, stage_name=stage.name, minutes=stage.minutes, **params
        )
    return stage_dir


def write_stage_plan(
    stage_dir: Path,
    stage: StagePlan,
    *,
    opponent: str = "BARb",
    options: dict[str, str] | None = None,
    policy_sha: str = fixtures.POLICY_SHA,
    map_sha: str = fixtures.MAP_SHA,
) -> dict[str, Any]:
    resolved_options = options or {
        "army_control": "general",
        "command_budget": "defer",
        "general_retreat": "learned",
        "general_retreat_cut": "0.50",
        "log_inputs": "off",
        "reaction_delays": "on",
        "team_pings": "on",
    }
    content = {
        "engine_sha256": fixtures.ENGINE_SHA,
        "game_package_sha256": fixtures.GAME_PKG_SHA,
        "map_sha256": map_sha,
        "widget_sha256": fixtures.WIDGET_SHA,
        "bots": {
            "Reason8": {
                "version": "0.1",
                "files_sha256": {
                    "libSkirmishAI.so": fixtures.LIBRARY_SHA,
                    "reason8/policy.r8onnx": policy_sha,
                    "reason8/army_general/general.onnx": fixtures.GENERAL_SHA,
                    "reason8/army_general/manifest.json": fixtures.MANIFEST_SHA,
                },
            },
            opponent: {"version": "stable", "files_sha256": {"libSkirmishAI.so": "3" * 64}},
        },
    }
    plan = {
        "game": "Synthetic BAR",
        "minutes": stage.minutes,
        "full_game": False,
        "options": resolved_options,
        "general": {"retreat_cut": 0.5, "last_frame": None},
        "sha256": benchmark.build_hashes(content),
        "starts": [
            {
                "key": benchmark.start_key(s.to_game_spec(opponent)),
                "content": benchmark.fingerprint(content),
            }
            for s in stage.starts
        ],
    }
    benchmark.write_plan(stage_dir / benchmark.PLAN, plan)
    return plan


def _write_bot_events(
    game_dir: Path,
    *,
    our_teams: list[int],
    options: dict[str, str],
    policy_sha: str,
    command_budget: str,
    max_ms: Any,
    dropped: int,
    corrupt_event_line: bool,
    extra_bot_events: list[bot_events.Event] | None,
    extra_raw_event_lines: list[dict[str, Any]] | None,
    omit_governor_total: bool,
    omit_governor_optional_counters: bool,
    omit_final_decision_times_team: int | None,
    omit_release_team: int | None,
    omit_all_releases: bool,
    corrupt_general_times_count: bool,
    omit_general_times_team: int | None,
) -> None:
    ev_dir = game_dir / "run" / bot_events.DIRECTORY
    ev_dir.mkdir(parents=True, exist_ok=True)
    full_options = {
        **options,
        "skill": "",
        "batch_cap": "16",
        "general_explore": "off",
        "share_builders": "on",
        "event_file": "on",
    }
    records: list[bot_events.Event] = [
        bot_events.make("file", frame=-1, team=-1, ai=-1, schema=1, short_name="Reason8")
    ]
    for team in our_teams:
        records.extend(
            [
                bot_events.make("start", frame=0, team=team, ai=team, options=full_options),
                bot_events.make(
                    "governor_mode",
                    frame=0,
                    team=team,
                    ai=team,
                    mode=command_budget,
                    band=budget.DEFAULT_BAND,
                    revision=budget.REVISION,
                ),
                bot_events.make("army_control", frame=0, team=team, ai=team, mode="general"),
                bot_events.make("notice", frame=0, team=team, ai=team, code="inputs_off"),
                bot_events.make(
                    "model",
                    frame=0,
                    team=team,
                    ai=team,
                    role="policy",
                    sha256=policy_sha,
                    batch_cap=16,
                    skill=35.0,
                    skill_source="default",
                ),
                bot_events.make(
                    "general_models",
                    frame=0,
                    team=team,
                    ai=team,
                    general_sha256=fixtures.GENERAL_SHA,
                    manifest_sha256=fixtures.MANIFEST_SHA,
                    log_inputs=False,
                    retreat_cut=0.5,
                    retreat_cut_source="option",
                    push_cut=0.8,
                ),
            ]
        )
        if team != omit_final_decision_times_team:
            records.append(
                bot_events.make(
                    "decision_times",
                    frame=100,
                    team=team,
                    ai=team,
                    final=True,
                    decisions=10,
                    max_ms=max_ms,
                )
            )
        if corrupt_general_times_count:
            records.append(
                bot_events.make(
                    "general_times",
                    frame=1800,
                    team=team,
                    ai=team,
                    decisions=5,
                    max_ms=10.0,
                    p99_ms=10.0,
                    mean_ms=5.0,
                )
            )
        else:
            records.append(
                bot_events.make(
                    "general_decision",
                    frame=900,
                    team=team,
                    ai=team,
                    moment=900,
                    tick=True,
                    push_chance=0.2,
                    push_last=-1,
                    push_target=-1,
                    ms=8.0,
                )
            )
            if team != omit_general_times_team:
                records.append(
                    bot_events.make(
                        "general_times",
                        frame=1800,
                        team=team,
                        ai=team,
                        decisions=1,
                        max_ms=8.0,
                        p99_ms=8.0,
                        mean_ms=8.0,
                    )
                )
        seen = 2 + dropped
        opt_counters = {} if omit_governor_optional_counters else {"withdrawn": 0, "expired": 0}
        if command_budget != "off":
            records.append(
                bot_events.make(
                    "governor_minute",
                    frame=1800,
                    team=team,
                    ai=team,
                    minute=1,
                    part=0,
                    seen=seen,
                    sent_at_once=2,
                    sent_later=0,
                    deferred=0,
                    collapsed=0,
                    dropped=dropped,
                    failed=0,
                    actions=2,
                    worst_delay=0,
                    held=0,
                    action_frames=[30, 120],
                    **opt_counters,
                )
            )
            if not omit_governor_total:
                records.append(
                    bot_events.make(
                        "governor_total",
                        frame=1800,
                        team=team,
                        ai=team,
                        seen=seen,
                        sent_at_once=2,
                        sent_later=0,
                        deferred=0,
                        collapsed=0,
                        dropped=dropped,
                        failed=0,
                        actions=2,
                        worst_delay=0,
                        held=0,
                        **opt_counters,
                    )
                )
        if not omit_all_releases and team != omit_release_team:
            records.append(
                bot_events.make(
                    "release",
                    frame=1800,
                    team=team,
                    ai=team,
                    lines=20,
                    bytes=1024,
                    flushes=1,
                    write_ms=1.0,
                    emit_ms=2.0,
                    dropped=0,
                )
            )
    if extra_bot_events:
        records.extend(extra_bot_events)
    ev_file = ev_dir / "synthetic_Reason8.jsonl"
    bot_events.write_file(ev_file, records)
    if extra_raw_event_lines:
        with ev_file.open("a", encoding="utf-8") as handle:
            for obj in extra_raw_event_lines:
                handle.write(json.dumps(obj) + "\n")
    if corrupt_event_line:
        with ev_file.open("a", encoding="utf-8") as handle:
            handle.write("{corrupt json line\n")
