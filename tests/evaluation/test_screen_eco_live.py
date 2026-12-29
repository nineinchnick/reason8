"""Live launch preflight, --resume, RAM reservation, and CLI e2e tests for `eval screen-eco`."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import polars as pl
import pytest

from reason8 import cli
from reason8.bot import events as bot_events
from reason8.evaluation import diagnose, games
from reason8.evaluation.screen_eco import score_stage
from reason8.evaluation.screen_eco_gates import selected_stages
from reason8.evaluation.screen_eco_run import MemoryReservationGuard
from reason8.evaluation.screen_eco_score import validate_baseline_stage_for_launch
from tests.evaluation import diagnose_fixtures as d_fixtures
from tests.evaluation import screen_eco_fixtures as fx


@pytest.fixture(autouse=True)
def _synthetic_game_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "_synthetic_bar.sdp"
    pkg.write_bytes(d_fixtures.SYNTHETIC_PKG_BYTES)
    monkeypatch.setattr(diagnose.games, "find_game_package", lambda _d, _g: pkg)


def test_live_cli_json_stdout_preflight_all_stages_and_event_file_off_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    played: list[tuple[str, str]] = []
    fx.install_fake_live_boundaries(monkeypatch, played_calls=played)
    out_dir = tmp_path / "live_json"
    engine_dir = tmp_path / "engine"
    engine_dir.mkdir()
    data_dir = fx.make_data_dir(tmp_path)

    # event_file=off rejected BEFORE launching any live game.
    with pytest.raises(ValueError, match="event_file=off"):
        fx.run_screen_helper(
            selected_stages("5m"),
            tmp_path / "ev_off",
            data_dir,
            engine_dir=engine_dir,
            ai_options=["event_file=off"],
        )
    assert played == []

    # Non-empty Stage 2 dir without --resume rejected BEFORE launching Stage 1!
    dirty_all = tmp_path / "dirty_stage2"
    (dirty_all / "10m").mkdir(parents=True)
    (dirty_all / "10m" / "leftover.txt").write_text("stale", encoding="utf-8")
    with pytest.raises(ValueError, match="--resume"):
        fx.run_screen_helper(selected_stages("all"), dirty_all, data_dir, engine_dir=engine_dir)
    assert played == []

    # Unhealthy baseline rejected BEFORE launching Stage 1 in live mode!
    bad_base = tmp_path / "bad_live_base"
    fx.build_healthy_stage_dir(bad_base, selected_stages("5m")[0], max_ms=80.0)
    with pytest.raises(ValueError, match="baseline stage 5m latency check failed"):
        fx.run_screen_helper(
            selected_stages("5m"),
            tmp_path / "live_with_bad_base",
            data_dir,
            engine_dir=engine_dir,
            baseline_dir=bad_base,
        )
    assert played == []

    rc = cli.main(
        [
            "eval",
            "screen-eco",
            "--stage",
            "5m",
            "--engine-dir",
            str(engine_dir),
            "--data-dir",
            str(data_dir),
            "--game",
            "Synthetic BAR",
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["verdict"] == "PASS"
    assert "[5m]" in captured.err
    assert len(played) == 3

    rc_no_resume = cli.main(
        [
            "eval",
            "screen-eco",
            "--stage",
            "5m",
            "--engine-dir",
            str(engine_dir),
            "--data-dir",
            str(data_dir),
            "--game",
            "Synthetic BAR",
            "--out",
            str(out_dir),
        ]
    )
    assert rc_no_resume == 1
    assert "--resume" in capsys.readouterr().err


def test_live_fail_fast_vs_no_fail_fast_and_missing_manifest_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    engine_dir = tmp_path / "engine"
    engine_dir.mkdir()
    stages = selected_stages("all")

    played_ff: list[tuple[str, str]] = []
    fx.install_fake_live_boundaries(
        monkeypatch,
        stage_overrides={"5m": {"factories_built_by_5m": 5}},
        played_calls=played_ff,
    )
    rep_ff = fx.run_screen_helper(
        stages, tmp_path / "ff_run", data_dir, engine_dir=engine_dir, fail_fast=True, label="FF"
    )
    assert rep_ff["verdict"] == "FAIL"
    assert rep_ff["stopped_after_stage"] == "5m"
    assert {st for st, _ in played_ff} == {"5m"}

    played_all: list[tuple[str, str]] = []
    fx.install_fake_live_boundaries(
        monkeypatch,
        stage_overrides={"5m": {"factories_built_by_5m": 5}},
        played_calls=played_all,
    )
    rep_all = fx.run_screen_helper(
        stages,
        tmp_path / "noff_run",
        data_dir,
        engine_dir=engine_dir,
        fail_fast=False,
        label="NoFF",
    )
    assert {st for st, _ in played_all} == {"5m", "10m", "20m"}
    assert [s["status"] for s in rep_all["stages"]] == ["fail", "pass", "pass"]

    fx.install_fake_live_boundaries(monkeypatch, missing_general_manifest=True)
    with pytest.raises(ValueError, match="scoreboard-required file"):
        fx.run_screen_helper(
            stages[:1], tmp_path / "no_manifest", data_dir, engine_dir=engine_dir, label="Bad"
        )


def test_memory_reservation_guard_settle_unlock_and_zero_reserve() -> None:
    # 1. Holds reservation across 127s (< 130s) and releases after 130s.
    now = [0.0]
    avail = [15.0]
    waits: list[float] = []
    logs: list[str] = []

    def fake_sleep(secs: float) -> None:
        waits.append(secs)
        now[0] += secs

    guard = MemoryReservationGuard(
        8.0,
        available=lambda: avail[0],
        sleep=fake_sleep,
        monotonic=lambda: now[0],
        log=logs.append,
    )
    tok1 = guard.acquire_launch_slot()
    assert not waits and tok1 == 0
    # 15.0 - 6.5 = 8.5 < 14.5 -> waits 5 * 30s = 150s (>= 130s settle window).
    guard.acquire_launch_slot()
    assert len(waits) == 5 and sum(waits) == 150.0
    assert len(logs) == 1 and "6.5 GB launching" in logs[0]

    # 2. Releases lock while sleeping so another worker can call release_launch_slot immediately.
    entered_sleep = threading.Event()
    proceed_sleep = threading.Event()

    def blocking_sleep(_secs: float) -> None:
        entered_sleep.set()
        proceed_sleep.wait(timeout=5.0)

    guard2 = MemoryReservationGuard(
        8.0,
        available=lambda: 15.0,
        sleep=blocking_sleep,
        monotonic=lambda: 0.0,
        log=lambda _m: None,
    )
    first_tok = guard2.acquire_launch_slot()
    acquired_second: list[int] = []
    worker = threading.Thread(target=lambda: acquired_second.append(guard2.acquire_launch_slot()))
    worker.start()
    assert entered_sleep.wait(timeout=5.0)
    # Lock MUST NOT be held during sleep, so release_launch_slot completes without deadlock!
    guard2.release_launch_slot(first_tok)
    proceed_sleep.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive() and len(acquired_second) == 1

    # 3. Even with --free-memory 0, 6.5 GB per-engine capacity check stays enforced!
    zero_waits: list[float] = []
    zero_now = [0.0]

    def zero_sleep(secs: float) -> None:
        zero_waits.append(secs)
        zero_now[0] += secs

    guard_zero = MemoryReservationGuard(
        0.0,
        available=lambda: 10.0,
        sleep=zero_sleep,
        monotonic=lambda: zero_now[0],
        log=lambda _m: None,
    )
    guard_zero.acquire_launch_slot()
    assert not zero_waits
    # 10.0 - 6.5 = 3.5 < 6.5 -> must wait even when free_memory_gb == 0.0!
    guard_zero.acquire_launch_slot()
    assert len(zero_waits) == 5


def test_resume_successful_partial_starts_single_export_check_and_incomplete_slot_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    played: list[tuple[str, str]] = []
    fx.install_fake_live_boundaries(monkeypatch, played_calls=played)
    data_dir = fx.make_data_dir(tmp_path)
    engine_dir = tmp_path / "engine"
    engine_dir.mkdir()
    stage_5m = selected_stages("5m")[0]

    # 1. Incomplete committed raw/<start_id> slot (empty dir) rejected before launch!
    incomplete_out = tmp_path / "incomplete_slot"
    incomplete_stage = incomplete_out / "5m"
    fx.write_stage_plan(incomplete_stage, stage_5m)
    (incomplete_stage / "raw" / "06").mkdir(parents=True)
    with pytest.raises(ValueError, match="incomplete committed start slot"):
        fx.run_screen_helper(
            (stage_5m,),
            incomplete_out,
            data_dir,
            engine_dir=engine_dir,
            resume=True,
            label="Incomplete",
        )
    assert played == []

    # 2. Successful resume with 1 saved start + 2 missing starts plays only the 2 missing starts
    #    and checks the resumed start's export ONLY ONCE (never 3 times!).
    resume_out = tmp_path / "resume_ok"
    resume_stage = resume_out / "5m"
    fx.write_stage_plan(resume_stage, stage_5m)
    saved_dir = fx.write_synthetic_start(
        resume_stage, stage_5m.starts[0], stage_name="5m", minutes=5.5
    )
    saved_ident = json.loads((saved_dir / "result.json").read_text(encoding="utf-8"))["identity"]
    monkeypatch.setattr(
        games,
        "game_inputs",
        lambda *_a, **_kw: games.GameInputs(
            layout=None,  # type: ignore[arg-type]
            script="",
            request=None,  # type: ignore[arg-type]
            identity=saved_ident,
        ),
    )

    checked_dirs: list[Path] = []
    orig_export_problem = games.export_problem

    def counted_export_problem(folder: Path, result: dict) -> str | None:
        checked_dirs.append(folder.resolve())
        return orig_export_problem(folder, result)

    monkeypatch.setattr(games, "export_problem", counted_export_problem)

    report = fx.run_screen_helper(
        (stage_5m,), resume_out, data_dir, engine_dir=engine_dir, resume=True, label="ResumeOK"
    )
    assert report["verdict"] == "PASS"
    assert sorted(sid for _, sid in played) == ["00", "01"]
    assert checked_dirs.count(saved_dir.resolve()) == 1

    # 3. Corrupt saved export rejected during preflight before launching any new engine!
    played.clear()
    corrupt_out = tmp_path / "resume_corrupt"
    corrupt_stage = corrupt_out / "5m"
    fx.write_stage_plan(corrupt_stage, stage_5m)
    gdir = fx.write_synthetic_start(corrupt_stage, stage_5m.starts[0], stage_name="5m", minutes=5.5)
    (gdir / "state.game.parquet").unlink()
    with pytest.raises(SystemExit, match="Cannot resume"):
        fx.run_screen_helper(
            (stage_5m,), corrupt_out, data_dir, engine_dir=engine_dir, resume=True, label="Corrupt"
        )
    assert played == []


def test_score_only_three_stages_with_baseline_and_reference_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = fx.make_data_dir(tmp_path)
    stages = selected_stages("all")
    cand, base = tmp_path / "cand", tmp_path / "base"
    for stage in stages:
        fx.build_healthy_stage_dir(cand, stage)
        fx.build_healthy_stage_dir(base, stage)
    fx.patch_unit_and_roles(monkeypatch)

    json_file = tmp_path / "out" / "screen.json"
    rc = cli.main(
        [
            "eval",
            "screen-eco",
            "--score-only",
            "--out",
            str(cand),
            "--baseline",
            str(base),
            "--data-dir",
            str(data_dir),
            "--json",
            str(json_file),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Played AI options:" in stdout
    assert "Human 8v8 Tier 2+ empty factory time" in stdout
    fx.assert_aligned_markdown_tables(stdout)
    payload = json.loads(json_file.read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["reference_notes"]
    assert [s["status"] for s in payload["stages"]] == ["pass", "pass", "pass"]


def test_r3_cadence_minute_mismatch_baseline_isolation_and_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover off-cadence frames, zero-decision general_minute, unhashable baseline fields,
    and missing/mismatched baseline settings in live preflight.
    """
    data_dir = fx.make_data_dir(tmp_path)
    stage_5m = selected_stages("5m")[0]
    fx.patch_unit_and_roles(monkeypatch)

    # 1. Replacing frame 9000 with off-cadence 8999 and 9001 must fail resource cadence.
    cad_root = tmp_path / "cadence"
    fx.build_healthy_stage_dir(cad_root, stage_5m)
    res_file = next((cad_root / "5m" / "raw" / "06").rglob("state.resources.parquet"))
    res_df = pl.read_parquet(res_file)
    drop_9000 = res_df.filter(pl.col("frame") != 9000)
    f9000 = res_df.filter(pl.col("frame") == 9000)
    f8999 = f9000.with_columns(pl.lit(8999).cast(pl.Int32).alias("frame"))
    f9001 = f9000.with_columns(pl.lit(9001).cast(pl.Int32).alias("frame"))
    pl.concat([drop_9000, f8999, f9001]).write_parquet(res_file)
    rep_cad = score_stage(stage_5m, cad_root / "5m", opponent="BARb", data_dir=data_dir)
    assert rep_cad.status == "fail"
    by_m = {g.metric: g for g in rep_cad.gates}
    assert by_m["build_power_per_metal_s_5m"].status == "fail"
    assert "off-cadence" in (by_m["build_power_per_metal_s_5m"].detail or "")

    # 2. Completed general_minute reporting 0 decisions despite a decision in minute 1 fails.
    gm_root = tmp_path / "gm_zero" / "5m"
    fx.write_stage_plan(gm_root, stage_5m)
    for idx, start in enumerate(stage_5m.starts):
        extra = (
            [
                bot_events.make(
                    "general_minute",
                    frame=1800,
                    team=0,
                    ai=0,
                    minute=1,
                    decisions=0,
                    max_ms=1.0,
                )
            ]
            if idx == 0
            else []
        )
        fx.write_synthetic_start(
            gm_root, start, stage_name="5m", minutes=5.5, extra_bot_events=extra
        )
    rep_gm = score_stage(stage_5m, gm_root, opponent="BARb", data_dir=data_dir)
    assert rep_gm.status == "fail"
    assert any(
        "general_minute 1 decisions mismatch" in p for g in rep_gm.games for p in g.latency_problems
    )

    # 3. Baseline with list-valued command_budget & notice.code must not crash candidate scoring.
    cand_root, bad_base = tmp_path / "cand_iso", tmp_path / "bad_base"
    fx.build_healthy_stage_dir(cand_root, stage_5m)
    fx.build_healthy_stage_dir(bad_base, stage_5m)
    b_res = next((bad_base / "5m" / "raw" / "06").rglob("result.json"))
    b_payload = json.loads(b_res.read_text(encoding="utf-8"))
    b_payload["identity"]["options"][0]["command_budget"] = ["defer"]
    b_res.write_text(json.dumps(b_payload), encoding="utf-8")
    b_ev = next((bad_base / "5m" / "raw" / "06").rglob("*.jsonl"))
    with b_ev.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "v": bot_events.SCHEMA_VERSION,
                    "kind": "notice",
                    "frame": 100,
                    "team": 0,
                    "ai": 0,
                    "code": ["x"],
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "v": bot_events.SCHEMA_VERSION,
                    "kind": "decision_times",
                    "frame": 200,
                    "team": 0,
                    "ai": 0,
                    "decisions": 1,
                    "max_ms": 10**400,
                }
            )
            + "\n"
        )
    rep_iso = score_stage(
        stage_5m,
        cand_root / "5m",
        opponent="BARb",
        data_dir=data_dir,
        baseline_dir=bad_base / "5m",
    )
    assert rep_iso.status == "pass"
    assert rep_iso.baseline_status == "comparison_unavailable"
    assert rep_iso.baseline_errors

    # 4. Live baseline preflight catches missing identity.settings, mismatched settings & opp opts.
    pre_base = tmp_path / "pre_base"
    fx.build_healthy_stage_dir(pre_base, stage_5m)
    p_res = next((pre_base / "5m" / "raw" / "06").rglob("result.json"))
    orig_res = json.loads(p_res.read_text(encoding="utf-8"))
    content = {}
    for s in stage_5m.starts:
        s_res = json.loads(
            next((pre_base / "5m" / "raw" / s.start_id).rglob("result.json")).read_text(
                encoding="utf-8"
            )
        )["identity"]
        content[s.map_name] = {
            "game_package_sha256": s_res["game_package_sha256"],
            "engine_sha256": s_res["engine_sha256"],
            "widget_sha256": s_res["widget_sha256"],
            "map_sha256": s_res["map_sha256"],
            "bots": s_res["bots"],
        }
    expected_game = orig_res["identity"]["game"]

    # Mismatched expected_settings fails with ValueError.
    with pytest.raises(ValueError, match="settings"):
        validate_baseline_stage_for_launch(
            stage_5m,
            pre_base / "5m",
            opponent="BARb",
            expected_game=expected_game,
            content_by_map=content,
            expected_settings={"WorkerThreadCount": 99},
        )

    # Non-empty opponent options across all starts fails with ValueError.
    saved_results: list[tuple[Path, str]] = []
    for s in stage_5m.starts:
        rp = next((pre_base / "5m" / "raw" / s.start_id).rglob("result.json"))
        raw_txt = rp.read_text(encoding="utf-8")
        saved_results.append((rp, raw_txt))
        mod = json.loads(raw_txt)
        opp_idx = mod["identity"]["ais"].index("BARb")
        mod["identity"]["options"][opp_idx] = {"difficulty": "hard"}
        rp.write_text(json.dumps(mod), encoding="utf-8")
    with pytest.raises(ValueError, match="opponent options"):
        validate_baseline_stage_for_launch(
            stage_5m,
            pre_base / "5m",
            opponent="BARb",
            expected_game=expected_game,
            content_by_map=content,
            expected_settings=orig_res["identity"]["settings"],
        )
    for rp, raw_txt in saved_results:
        rp.write_text(raw_txt, encoding="utf-8")

    # Missing identity.settings raises ValueError (never KeyError).
    no_settings = json.loads(json.dumps(orig_res))
    del no_settings["identity"]["settings"]
    p_res.write_text(json.dumps(no_settings), encoding="utf-8")
    with pytest.raises(ValueError, match="settings"):
        validate_baseline_stage_for_launch(
            stage_5m,
            pre_base / "5m",
            opponent="BARb",
            expected_game=expected_game,
            content_by_map=content,
            expected_settings=orig_res["identity"]["settings"],
        )

    # Malformed start.built_for (list) inside baseline events raises ValueError (never TypeError).
    p_res.write_text(json.dumps(orig_res), encoding="utf-8")
    p_ev = next((pre_base / "5m" / "raw" / "06").rglob("*.jsonl"))
    with p_ev.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "v": bot_events.SCHEMA_VERSION,
                    "kind": "start",
                    "frame": 0,
                    "team": 0,
                    "ai": 0,
                    "built_for": ["bad"],
                }
            )
            + "\n"
        )
    with pytest.raises(ValueError, match="malformed|invalid|start"):
        validate_baseline_stage_for_launch(
            stage_5m,
            pre_base / "5m",
            opponent="BARb",
            expected_game=expected_game,
            content_by_map=content,
            expected_settings=orig_res["identity"]["settings"],
        )
