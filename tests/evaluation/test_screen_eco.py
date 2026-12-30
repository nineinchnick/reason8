"""Unit and synthetic end-to-end tests for `reason8 eval screen-eco`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from reason8 import cli
from reason8.bot import events as bot_events
from reason8.evaluation import benchmark, diagnose, games, screen_eco, screen_eco_render
from reason8.evaluation.diagnose import load_human_reference
from reason8.evaluation.diagnose_flags import (
    BUILD_POWER_PER_METAL_S_20M_MAX,
    BUILD_POWER_PER_METAL_S_30M_MAX,
)
from reason8.evaluation.screen_eco_gates import (
    GateSpec,
    StagePlan,
    StageReport,
    evaluate_gate,
    format_metric_value,
    selected_stages,
)
from tests.evaluation import diagnose_fixtures as d_fixtures
from tests.evaluation import screen_eco_fixtures as fx

FPM = fx.FPM


@pytest.fixture(autouse=True)
def _synthetic_game_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "_synthetic_bar.sdp"
    pkg.write_bytes(d_fixtures.SYNTHETIC_PKG_BYTES)
    monkeypatch.setattr(diagnose.games, "find_game_package", lambda _d, _g: pkg)


def _score(stage: StagePlan, stage_dir: Path, data_dir: Path, **extra: Any) -> StageReport:
    return screen_eco.score_stage(
        stage,
        stage_dir,
        data_dir=data_dir,
        unit_meta=d_fixtures.UNIT_META,
        role_lookup=d_fixtures.ROLE_LOOKUP,
        **extra,
    )


# --- Tests: Planning, --seed, dry-run, and CLI argument validation


def test_dry_run_seed_options_and_argument_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli.main(["eval", "screen-eco", "--dry-run", "--timeout", "1500", "--stage", "20m"]) == 0
    stdout = capsys.readouterr().out
    assert "timeout `1500 s`" in stdout
    assert "seed `671`" in stdout
    assert "unresolved" in stdout
    assert "Human 8v8 Tier 2+ empty factory time" in stdout
    assert "elig p50" not in stdout
    fx.assert_aligned_markdown_tables(stdout)

    # Verify --seed 671 default start IDs and --seed 672 Armada mapping on Stages 2 and 3.
    default_stages = selected_stages("all")
    assert [s.start_id for s in default_stages[0].starts] == ["06", "00", "01"]
    assert [s.start_id for s in default_stages[1].starts] == ["06", "01", "02"]
    assert [s.start_id for s in default_stages[2].starts] == ["06", "01"]

    assert cli.main(["eval", "screen-eco", "--dry-run", "--seed", "672", "--json"]) == 0
    plan_672 = json.loads(capsys.readouterr().out)
    assert plan_672["seed"] == 672
    assert all(st["seed"] == 672 for stage in plan_672["stages"] for st in stage["starts"])
    for stage_idx in (1, 2):
        assert all(
            st["reason8_faction"] == "Armada" for st in plan_672["stages"][stage_idx]["starts"]
        )

    engine = tmp_path / "engine"
    engine.mkdir()
    monkeypatch.setattr(benchmark, "default_options", lambda _e: ("command_budget=defer",))
    monkeypatch.setattr(
        games, "parse_options", lambda _opts, **_kw: {"command_budget": "defer", "log_inputs": "on"}
    )
    assert (
        cli.main(
            [
                "eval",
                "screen-eco",
                "--dry-run",
                "--stage",
                "5m",
                "--engine-dir",
                str(engine),
                "--json",
            ]
        )
        == 0
    )
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["effective_ai_options"] == {"command_budget": "defer", "log_inputs": "on"}
    assert "resolved from" in parsed["ai_options_note"]

    for bad_args in (
        ["eval", "screen-eco", "--opponent", "Reason8", "--dry-run"],
        ["eval", "screen-eco", "--seed", "0", "--dry-run"],
        ["eval", "screen-eco", "--jobs", "0", "--dry-run"],
        ["eval", "screen-eco", "--timeout", "-5", "--dry-run"],
        ["eval", "screen-eco", "--free-memory", "nan", "--dry-run"],
        ["eval", "screen-eco", "--free-memory", "inf", "--dry-run"],
        ["eval", "screen-eco", "--free-memory", "-1", "--dry-run"],
        ["eval", "screen-eco"],
        ["eval", "screen-eco", "--out", str(tmp_path / "run")],
    ):
        assert cli.main(bad_args) == 2
    capsys.readouterr()


@pytest.mark.parametrize(
    ("stage_name", "ceiling"),
    [("5m", 50.0), ("10m", 65.0), ("20m", 70.0)],
)
def test_build_power_gate_passes_at_its_ceiling_and_fails_just_above(
    stage_name: str, ceiling: float
) -> None:
    metric = f"build_power_per_metal_s_{stage_name}"
    (stage,) = selected_stages(stage_name)
    (gate,) = [gate for gate in stage.gates if gate.metric == metric]

    assert (gate.operator, gate.threshold, gate.advisory) == ("<=", ceiling, False)
    assert evaluate_gate(gate, ceiling).status == "pass"
    assert evaluate_gate(gate, math.nextafter(ceiling, math.inf)).status == "fail"


def test_build_power_ceilings_agree_with_diagnose_and_pass_human_play() -> None:
    human = load_human_reference()["standing_metal_k"]
    ceilings = {
        gate.metric: gate.threshold for stage in selected_stages("all") for gate in stage.gates
    }

    assert ceilings["build_power_per_metal_s_20m"] == BUILD_POWER_PER_METAL_S_20M_MAX
    for minute, ceiling in (
        ("10", ceilings["build_power_per_metal_s_10m"]),
        ("20", BUILD_POWER_PER_METAL_S_20M_MAX),
        ("30", BUILD_POWER_PER_METAL_S_30M_MAX),
    ):
        assert human[minute]["build_power_per_metal_s"]["p75"] < ceiling


# --- Tests: Unrounded precision, boundary formatting, and Glitters 10-20m window


def test_unrounded_comparisons_and_boundary_display(tmp_path: Path) -> None:
    le_spec = GateSpec(
        metric="max_decision_ms",
        label="Max latency",
        unit="ms",
        operator="<=",
        threshold=50.0,
        source="ADR 0004",
        reference="<= 50 ms",
    )
    over = evaluate_gate(le_spec, 50.004)
    assert over.status == "fail"
    assert over.observed == 50.004
    assert "50.004 ms violates <= 50 ms" in over.detail
    assert evaluate_gate(le_spec, math.nan).status == "fail"

    # Very tiny boundary overshoot never prints "50 ms violates <= 50 ms".
    tiny = evaluate_gate(le_spec, 50.0000001)
    assert tiny.status == "fail"
    assert "50.0000001 ms violates <= 50 ms" in tiny.detail
    ultra_tiny = 50.0 + 1e-13
    formatted_ultra = format_metric_value(ultra_tiny, operator="<=", threshold=50.0)
    assert float(formatted_ultra) > 50.0

    ge_spec = GateSpec(
        metric="fighting_army_5m_k",
        label="Army",
        unit="k metal",
        operator=">=",
        threshold=3.0,
        source="floor",
        reference=">= 3k",
    )
    under = evaluate_gate(ge_spec, 2.999)
    assert under.status == "fail"
    assert under.observed == 2.999
    assert "2.999 k metal violates >= 3 k metal" in under.detail

    data_dir = fx.make_data_dir(tmp_path)
    stage_10m = selected_stages("10m")[0]
    lat_root = tmp_path / "lat_edge"
    fx.build_healthy_stage_dir(lat_root, stage_10m, max_ms=50.004)
    rep = _score(stage_10m, lat_root / "10m", data_dir)
    assert rep.status == "fail"
    lat_gate = next(g for g in rep.gates if g.metric == "max_decision_ms")
    assert lat_gate.status == "fail"
    assert lat_gate.observed == 50.004
    assert any("50.0040 ms" in off for off in rep.health_offenders)

    t2_root = tmp_path / "t2_edge"
    fx.build_healthy_stage_dir(t2_root, stage_10m, t2_fac_frame=8 * FPM + 1)
    t2_rep = _score(stage_10m, t2_root / "10m", data_dir)
    t2_gate = next(g for g in t2_rep.gates if g.metric == "first_t2_fac_min")
    assert t2_gate.status == "fail"
    assert t2_gate.observed is not None and t2_gate.observed > 8.0


def test_glitters_tech_gate_measures_strict_10_to_20m_interval(tmp_path: Path) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stage_20m = selected_stages("20m")[0]
    root = tmp_path / "early_only"
    fx.build_healthy_stage_dir(root, stage_20m, tech_t2_early_busy_only=True)
    rep = _score(stage_20m, root / "20m", data_dir)
    assert rep.status == "fail"
    tech_gate = next(g for g in rep.gates if g.metric == "tech_empty_t2plus_pct")
    assert tech_gate.status == "fail"
    assert tech_gate.observed == pytest.approx(100.0)


# --- Tests: Stage clock, 16-team validation, resource cadence/dedup, event integrity


def test_wrong_stage_clock_full_game_deathmode_and_15_player_teams_rejected(
    tmp_path: Path,
) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stage_5m = selected_stages("5m")[0]

    for label, kwargs in (
        ("wrong_duration", {"identity_frames_override": round(10.5 * FPM)}),
        ("full_game", {"full_game": True}),
        ("wrong_deathmode", {"deathmode": "com"}),
    ):
        root = tmp_path / label
        fx.build_healthy_stage_dir(root, stage_5m, **kwargs)
        rep = _score(stage_5m, root / "5m", data_dir)
        assert rep.status == "fail"
        assert rep.broken_games == 3

    # 15-player result (7 opponent teams + 8 Reason8 teams) and skewed/mismatched faction rejected.
    fifteen = d_fixtures._default_teams(our_ally=0, our_faction="Armada", opp_faction="Cortex")[:-1]
    root_15 = tmp_path / "fifteen_players"
    fx.build_healthy_stage_dir(root_15, stage_5m, teams_override=fifteen)
    rep_15 = _score(stage_5m, root_15 / "5m", data_dir)
    assert rep_15.status == "fail"
    assert rep_15.broken_games == 3
    assert any("expected two complete teams of eight" in p for p in rep_15.games[0].problems)

    # Empty teams list hits the empty `our_teams` early path without crashing (_EventHealthResult).
    root_empty_teams = tmp_path / "empty_teams"
    fx.build_healthy_stage_dir(root_empty_teams, stage_5m, teams_override=[])
    rep_empty = _score(stage_5m, root_empty_teams / "5m", data_dir)
    assert rep_empty.status == "fail"
    assert rep_empty.broken_games == 3


def test_resource_cadence_and_duplicate_seat_rows_rejected(tmp_path: Path) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stage_5m = selected_stages("5m")[0]

    # Single-frame resource table at frame 9000 only -> fails cadence check.
    single_root = tmp_path / "single_res"
    fx.build_healthy_stage_dir(single_root, stage_5m, single_frame_resources=True)
    single_rep = _score(stage_5m, single_root / "5m", data_dir)
    assert single_rep.status == "fail"
    bp_gate = next(g for g in single_rep.gates if g.metric == "build_power_per_metal_s_5m")
    assert bp_gate.status == "fail"
    assert "incomplete resource sampling" in bp_gate.detail

    # Duplicate seat rows on resource frames -> fails dedup check instead of inflating income.
    dup_root = tmp_path / "dup_res"
    fx.build_healthy_stage_dir(dup_root, stage_5m, duplicate_resource_team=0)
    dup_rep = _score(stage_5m, dup_root / "5m", data_dir)
    assert dup_rep.status == "fail"
    dup_gate = next(g for g in dup_rep.gates if g.metric == "build_power_per_metal_s_5m")
    assert dup_gate.status == "fail"
    assert "duplicate seat rows" in dup_gate.detail


def test_event_health_crash_paths_release_monotonic_notices_and_governor_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stage_10m = selected_stages("10m")[0]

    # Missing/corrupt/capped event files and unreadable OSError all fail cleanly.
    for name, kwargs in (
        ("missing_events", {"write_events_file": False}),
        ("corrupt_line", {"corrupt_event_line": True}),
        (
            "capped_log",
            {
                "extra_bot_events": [
                    bot_events.make("capped", frame=100, team=-1, ai=-1, bytes=1024)
                ]
            },
        ),
        ("zero_releases", {"omit_all_releases": True}),
        ("missing_one_release", {"omit_release_team": 2}),
        ("missing_final_dt", {"omit_final_decision_times_team": 3}),
        ("bool_max_ms", {"max_ms": True}),
        ("string_max_ms", {"max_ms": "10"}),
        ("general_times_mismatch", {"corrupt_general_times_count": True}),
        (
            "non_monotonic_dt",
            {
                "extra_bot_events": [
                    bot_events.make(
                        "decision_times",
                        frame=50,
                        team=0,
                        ai=0,
                        final=False,
                        decisions=100,
                        max_ms=5.0,
                    ),
                ]
            },
        ),
        (
            "general_minute_without_decisions",
            {
                "extra_bot_events": [
                    bot_events.make(
                        "general_minute",
                        frame=1800,
                        team=0,
                        ai=0,
                        minute=1,
                        decisions=5,
                        max_ms=4.0,
                    )
                ]
            },
        ),
        (
            "general_minute_without_total",
            {
                "omit_general_times_team": 0,
                "extra_bot_events": [
                    bot_events.make(
                        "general_minute",
                        frame=1800,
                        team=0,
                        ai=0,
                        minute=1,
                        decisions=1,
                        max_ms=4.0,
                    )
                ],
            },
        ),
        (
            "failed_army_notice",
            {
                "extra_bot_events": [
                    bot_events.make(
                        "notice",
                        frame=10,
                        team=0,
                        ai=0,
                        code="general_no_start",
                        text="no start position",
                    )
                ]
            },
        ),
        ("missing_res_team", {"drop_resource_team": 0}),
        ("null_res_team", {"null_resource_team": 1}),
        ("missing_ts_team", {"drop_team_stats_team": 0}),
    ):
        root = tmp_path / name
        fx.build_healthy_stage_dir(root, stage_10m, **kwargs)
        rep = _score(stage_10m, root / "10m", data_dir)
        assert rep.status == "fail", f"{name} unexpectedly passed"

    # Non-monotonic periodic decision_times (100 -> 1) specifically flags non-monotonic count.
    nm_root = tmp_path / "non_mono_exact"
    fx.build_healthy_stage_dir(nm_root, stage_10m)
    ev_file = next((nm_root / "10m" / "raw").rglob("*Reason8.jsonl"))
    raw_lines = ev_file.read_text(encoding="utf-8").splitlines()
    injected = json.dumps(
        {
            "v": 1,
            "frame": 50,
            "team": 0,
            "ai": 0,
            "kind": "decision_times",
            "final": False,
            "decisions": 100,
            "max_ms": 5.0,
        }
    )
    # Insert periodic decisions=100 right before final decisions=10 for team 0.
    out_lines: list[str] = []
    inserted = False
    for line in raw_lines:
        obj = json.loads(line)
        if not inserted and obj.get("kind") == "decision_times" and obj.get("team") == 0:
            out_lines.append(injected)
            inserted = True
        out_lines.append(line)
    ev_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    nm_rep = _score(stage_10m, nm_root / "10m", data_dir)
    assert nm_rep.status == "fail"
    assert any("non-monotonic decision_times.decisions" in o for o in nm_rep.health_offenders)

    # Unreadable event log (OSError from bot_events.load) fails cleanly without TypeError.
    unreadable_root = tmp_path / "unreadable_events"
    fx.build_healthy_stage_dir(unreadable_root, stage_10m)

    def raise_oserror(*_a: Any, **_kw: Any) -> Any:
        raise OSError("permission denied")

    with monkeypatch.context() as mp:
        mp.setattr(bot_events, "load", raise_oserror)
        unreadable_rep = _score(stage_10m, unreadable_root / "10m", data_dir)
    assert unreadable_rep.status == "fail"
    assert unreadable_rep.broken_games == 3

    # Older governor logs omitting optional withdrawn/expired still PASS, while invalid values FAIL.
    legacy_gov = tmp_path / "legacy_gov"
    fx.build_healthy_stage_dir(legacy_gov, stage_10m, omit_governor_optional_counters=True)
    assert _score(stage_10m, legacy_gov / "10m", data_dir).status == "pass"

    bad_gov = tmp_path / "bad_gov_fields"
    fx.build_healthy_stage_dir(bad_gov, stage_10m)
    gov_ev = next((bad_gov / "10m" / "raw").rglob("*Reason8.jsonl"))
    mod_lines = []
    for line in gov_ev.read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        if obj.get("kind") == "governor_minute" and obj.get("team") == 0:
            obj["minute"] = [1]  # unhashable minute must not crash with TypeError!
        if obj.get("kind") == "governor_total" and obj.get("team") == 1:
            obj["withdrawn"] = "bad"
        mod_lines.append(json.dumps(obj))
    gov_ev.write_text("\n".join(mod_lines) + "\n", encoding="utf-8")
    bad_gov_rep = _score(stage_10m, bad_gov / "10m", data_dir)
    assert bad_gov_rep.status == "fail"
    assert any("governor_minute.minute" in off for off in bad_gov_rep.health_offenders)
    assert any("governor_total.withdrawn" in off for off in bad_gov_rep.health_offenders)


def test_malformed_plan_and_baseline_identity_stay_inside_failure_boundary(tmp_path: Path) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stage_10m = selected_stages("10m")[0]

    # Candidate benchmark.json with "starts": null -> clean FAIL, zero uncaught TypeError.
    null_starts = tmp_path / "null_starts"
    fx.build_healthy_stage_dir(null_starts, stage_10m)
    (null_starts / "10m" / benchmark.PLAN).write_text(
        json.dumps({"game": "Synthetic BAR", "minutes": 10.5, "full_game": False, "starts": None}),
        encoding="utf-8",
    )
    rep = _score(stage_10m, null_starts / "10m", data_dir)
    assert rep.status == "fail"
    assert any("starts must be a JSON list" in err for err in rep.errors)

    # Candidate healthy vs baseline with missing identity fields -> candidate still PASSES,
    # baseline reports comparison unavailable without uncaught TypeError/KeyError.
    cand = tmp_path / "cand_good"
    bad_base = tmp_path / "base_corrupt_ident"
    fx.build_healthy_stage_dir(cand, stage_10m)
    fx.build_healthy_stage_dir(bad_base, stage_10m)
    base_res = next((bad_base / "10m" / "raw").rglob("result.json"))
    parsed = json.loads(base_res.read_text(encoding="utf-8"))
    parsed["identity"].pop("settings", None)
    base_res.write_text(json.dumps(parsed), encoding="utf-8")
    rep_b = _score(stage_10m, cand / "10m", data_dir, baseline_dir=bad_base / "10m")
    assert rep_b.status == "pass"
    assert rep_b.baseline_status == "comparison_unavailable"
    assert rep_b.baseline_errors


# --- Tests: Cross-stage identity, unknown event kinds, advisory red-flag filtering, limits off


def test_cross_stage_policy_mismatch_marks_affected_stage_failed(tmp_path: Path) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stages = selected_stages("all")
    root = tmp_path / "mixed_build"
    fx.build_healthy_stage_dir(root, stages[0], policy_sha="a" * 64)
    fx.build_healthy_stage_dir(root, stages[1], policy_sha="9" * 64)
    fx.build_healthy_stage_dir(root, stages[2], policy_sha="9" * 64)
    report = fx.run_screen_helper(
        stages,
        root,
        data_dir,
        game=None,
        fail_fast=True,
        score_only=True,
        label="Mixed",
        unit_meta=d_fixtures.UNIT_META,
        role_lookup=d_fixtures.ROLE_LOOKUP,
    )
    assert report["verdict"] == "FAIL"
    assert report["stopped_after_stage"] == "10m"
    assert report["cross_stage_errors"]
    assert [s["status"] for s in report["stages"]] == ["pass", "fail", "skipped_fail_fast"]
    md = screen_eco_render.render_report_markdown(report)
    assert "1 passed, 1 failed, 1 skipped" in md
    assert "Stopped after stage `10m` failed" in md


def test_unknown_event_kinds_warn_without_breaking_economy_gates(tmp_path: Path) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stage_10m = selected_stages("10m")[0]
    root = tmp_path / "unknown_kinds"
    extra = [
        {"v": 1, "frame": 600, "team": 0, "ai": 0, "kind": "factory_queue", "units": 3},
        {"v": 1, "frame": 630, "team": 0, "ai": 0, "kind": "factory_check", "ok": True},
        {"v": 1, "frame": 660, "team": 0, "ai": 0, "kind": "order", "mystery_field": 1},
    ]
    fx.build_healthy_stage_dir(root, stage_10m, extra_raw_event_lines=extra)
    rep = _score(stage_10m, root / "10m", data_dir)
    assert rep.status == "pass"
    assert rep.valid_games == 3
    assert any("factory_queue (1)" in w and "factory_check (1)" in w for w in rep.warnings)
    assert any("order.mystery_field (1)" in w for w in rep.warnings)


def test_advisory_red_flags_filter_out_uncovered_stage_windows(tmp_path: Path) -> None:
    """10-20m stall/factory flags are dropped on 10m stage (which only reaches 10.5m)."""
    data_dir = fx.make_data_dir(tmp_path)
    stage_10m = selected_stages("10m")[0]
    root = tmp_path / "stall_10m"
    # Force heavy metal stall in the 30s sliver [18000, 18900] (metal=0, pull > income).
    fx.build_healthy_stage_dir(
        root,
        stage_10m,
        metal_stored_per_team=0.0,
        metal_income_per_team=10.0,
        metal_pull_per_team=50.0,
    )
    rep = _score(stage_10m, root / "10m", data_dir)
    assert rep.status == "pass"
    assert not any("10-20m" in flag for flag in rep.red_flags)
    assert not any("20-30m" in flag or "30:00" in flag for flag in rep.red_flags)


def test_limits_off_count_off_and_reaction_delays_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stage_10m = selected_stages("10m")[0]
    fx.patch_unit_and_roles(monkeypatch)

    # command_budget=count with complete totals -> PASS (limits off), exit code 1.
    count_ok = tmp_path / "count_ok"
    fx.build_healthy_stage_dir(count_ok, stage_10m, command_budget="count")
    rc = cli.main(
        [
            "eval",
            "screen-eco",
            "--stage",
            "10m",
            "--score-only",
            "--out",
            str(count_ok),
            "--data-dir",
            str(data_dir),
            "--json",
        ]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "PASS (limits off)"
    assert payload["limits_enforced"] is False
    gov_gate = next(g for g in payload["stages"][0]["gates"] if g["metric"] == "governor_pass_pct")
    assert gov_gate["status"] == "pass"

    # command_budget=off skips governor gate, emits PASS (limits off), exits 1.
    off_ok = tmp_path / "budget_off"
    fx.build_healthy_stage_dir(off_ok, stage_10m, command_budget="off")
    rc_off = cli.main(
        [
            "eval",
            "screen-eco",
            "--stage",
            "10m",
            "--score-only",
            "--out",
            str(off_ok),
            "--data-dir",
            str(data_dir),
            "--json",
        ]
    )
    assert rc_off == 1
    payload_off = json.loads(capsys.readouterr().out)
    assert payload_off["verdict"] == "PASS (limits off)"
    off_gate = next(
        g for g in payload_off["stages"][0]["gates"] if g["metric"] == "governor_pass_pct"
    )
    assert off_gate["status"] == "skipped"

    # command_budget=count with missing governor_total -> FAILS governor gate!
    count_bad = tmp_path / "count_bad"
    fx.build_healthy_stage_dir(
        count_bad, stage_10m, command_budget="count", omit_governor_total=True
    )
    bad_rep = _score(stage_10m, count_bad / "10m", data_dir)
    assert bad_rep.status == "fail"
    assert next(g for g in bad_rep.gates if g.metric == "governor_pass_pct").status == "fail"

    # reaction_delays=off -> PASS (limits off) and exit code 1.
    nodelay = tmp_path / "nodelay"
    fx.build_healthy_stage_dir(nodelay, stage_10m, reaction_delays="off")
    rc2 = cli.main(
        [
            "eval",
            "screen-eco",
            "--stage",
            "10m",
            "--score-only",
            "--out",
            str(nodelay),
            "--data-dir",
            str(data_dir),
            "--json",
        ]
    )
    assert rc2 == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS (limits off)"


# --- Tests: Baseline isolation (never fails candidate or triggers fail-fast!)


def test_baseline_fault_never_fails_candidate_or_triggers_fail_fast(tmp_path: Path) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stages = selected_stages("all")
    cand = tmp_path / "cand_healthy"
    bad_base = tmp_path / "bad_base"
    for stage in stages:
        fx.build_healthy_stage_dir(cand, stage)
    # Stage 1 baseline fails latency (> 50 ms), Stage 2 has mismatched map_sha256, Stage 3 healthy.
    fx.build_healthy_stage_dir(bad_base, stages[0], max_ms=75.0)
    fx.build_healthy_stage_dir(bad_base, stages[1], map_sha="9" * 64)
    fx.build_healthy_stage_dir(bad_base, stages[2])

    report = fx.run_screen_helper(
        stages,
        cand,
        data_dir,
        game=None,
        fail_fast=True,
        score_only=True,
        baseline_dir=bad_base,
        label="HealthyCand",
        unit_meta=d_fixtures.UNIT_META,
        role_lookup=d_fixtures.ROLE_LOOKUP,
    )
    assert report["verdict"] == "PASS"
    assert report["stopped_after_stage"] is None
    assert [s["status"] for s in report["stages"]] == ["pass", "pass", "pass"]
    assert report["stages"][0]["baseline_status"] == "comparison_unavailable"
    assert any("baseline latency check failed" in e for e in report["stages"][0]["baseline_errors"])
    assert report["stages"][1]["baseline_status"] == "comparison_unavailable"
    assert report["stages"][2]["baseline_status"] == "available"
    md = screen_eco_render.render_report_markdown(report)
    assert "comparison unavailable" in md


def test_stage_20m_advisory_fusion_does_not_fail_healthy_stage(tmp_path: Path) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stage_20m = selected_stages("20m")[0]
    root = tmp_path / "slow_fus"
    fx.build_healthy_stage_dir(root, stage_20m, fus_min=22.0)
    rep = _score(stage_20m, root / "20m", data_dir)
    assert rep.status == "pass"
    fus_gate = next(g for g in rep.gates if g.metric == "first_fus_min")
    assert fus_gate.status == "info"
    assert fus_gate.advisory is True


def test_failed_attempt_in_failed_slot_reported_cleanly(tmp_path: Path) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stage_5m = selected_stages("5m")[0]
    root = tmp_path / "with_failed_slot" / "5m"
    fx.write_synthetic_start(root, stage_5m.starts[0], stage_name="5m", minutes=5.5)
    fx.write_synthetic_start(root, stage_5m.starts[1], stage_name="5m", minutes=5.5)
    fx.write_synthetic_start(
        root,
        stage_5m.starts[2],
        stage_name="5m",
        minutes=5.5,
        ok=False,
        exit_code=137,
        root_subdir="failed",
    )
    rep = _score(stage_5m, root, data_dir)
    assert rep.status == "fail"
    assert rep.valid_games == 2
    assert rep.broken_games == 1
    broken = next(g for g in rep.games if g.start_id == stage_5m.starts[2].start_id)
    assert any("exit_code=137" in p for p in broken.problems)


# --- Tests: Asymmetric aggregation semantics


def test_asymmetric_stage_5m_aggregation_and_frame_9000_ownership(tmp_path: Path) -> None:
    """Verify pooled opponent ratio, frame-weighted T1 empty %, mean BP/income, and frame 9000."""
    data_dir = fx.make_data_dir(tmp_path)
    stage_5m = selected_stages("5m")[0]
    root = tmp_path / "asym_5m" / "5m"

    configs = [
        (stage_5m.starts[0], 10, 40, 10.0, 8, 0.90),
        (stage_5m.starts[1], 50, 20, 5.0, 4, 0.60),
        (stage_5m.starts[2], 30, 30, 10.0, 8, 0.90),
    ]
    for start, our_n, opp_n, inc, facs, busy in configs:
        fx.write_synthetic_start(
            root,
            start,
            stage_name="5m",
            minutes=5.5,
            our_fighter_count=our_n,
            opp_fighter_count=opp_n,
            metal_income_per_team=inc,
            factories_built_by_5m=facs,
            t1_busy_fraction=busy,
        )
    fx.write_synthetic_start(
        root,
        stage_5m.starts[0],
        stage_name="5m",
        minutes=5.5,
        slot_subdir="06.partial",
        ok=False,
    )

    rep = _score(stage_5m, root, data_dir)
    assert rep.status == "fail"
    by_metric = {g.metric: g for g in rep.gates}
    assert by_metric["fighting_army_5m_k"].observed == pytest.approx(6.0)
    assert by_metric["fighting_army_5m_vs_opp_pct"].observed == pytest.approx(100.0)
    assert by_metric["build_power_per_metal_s_5m"].observed == pytest.approx(50.0)
    assert by_metric["empty_t1_factory_0_5m_pct"].observed == pytest.approx(16.0, abs=0.05)
    assert by_metric["teams_without_factory_5m_pct"].observed == pytest.approx(100.0 * 4.0 / 24.0)
    assert rep.seat_factory_summary == "per-start 06: 0/8, 00: 4/8, 01: 0/8"


def test_frame_9000_completion_destruction_and_ownership_transfer(tmp_path: Path) -> None:
    """Units finished at frame 9000 count; units destroyed at 9000 do not; given units transfer."""
    data_dir = fx.make_data_dir(tmp_path)
    stage_5m = selected_stages("5m")[0]
    root = tmp_path / "f9000" / "5m"

    def make_events_for(our_ally: int) -> list[tuple[Any, ...]]:
        our_t = list(range(8)) if our_ally == 0 else list(range(8, 16))
        opp_t = list(range(8, 16)) if our_ally == 0 else list(range(8))
        rows = fx.build_healthy_events(
            our_ally=our_ally, stage_name="5m", our_fighter_count=25, opp_fighter_count=25
        )
        rows.append((8700, "created", 9001, "armpt", our_t[0], 300, 300, None, -1, False))
        rows.append((9000, "finished", 9001, "armpt", our_t[0], 300, 300, None, -1, False))
        rows.append((3000, "created", 9002, "armpt", our_t[1], 300, 300, None, -1, False))
        rows.append((3300, "finished", 9002, "armpt", our_t[1], 300, 300, None, -1, False))
        rows.append((9000, "destroyed", 9002, "armpt", our_t[1], 300, 300, None, opp_t[0], False))
        rows.append((4000, "created", 9003, "armpt", opp_t[0], 300, 300, None, -1, False))
        rows.append((4300, "finished", 9003, "armpt", opp_t[0], 300, 300, None, -1, False))
        rows.append((8000, "given", 9003, "armpt", our_t[2], 300, 300, None, opp_t[0], False))
        return rows

    for start in stage_5m.starts:
        our_ally = 0 if start.side == "a" else 1
        fx.write_synthetic_start(
            root,
            start,
            stage_name="5m",
            minutes=5.5,
            custom_events=make_events_for(our_ally),
        )
    rep = _score(stage_5m, root, data_dir)
    assert rep.status == "pass"
    by_metric = {g.metric: g for g in rep.gates}
    assert by_metric["fighting_army_5m_k"].observed == pytest.approx(5.4)
    assert by_metric["fighting_army_5m_vs_opp_pct"].observed == pytest.approx(108.0)
