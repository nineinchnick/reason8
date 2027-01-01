"""Tests for the parts of `reason8 headless run` that need no engine."""

import argparse
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from reason8.headless import run


def test_with_speed_existing_modoptions():
    script = "[GAME]\n{\n\t[MODOPTIONS]\n\t{\n\t\tdeathmode=neverend;\n\t}\n}\n"
    result = run.with_speed(script, 100)
    assert "MinSpeed=100;" in result and "MaxSpeed=100;" in result
    assert result.index("MinSpeed") < result.index("deathmode")


def test_with_speed_no_modoptions():
    result = run.with_speed("[GAME]\n{\n\tMapName=x;\n}\n", 20)
    assert "[MODOPTIONS]" in result and "MaxSpeed=20;" in result


def test_sim_window(tmp_path):
    log = tmp_path / "infolog.txt"
    log.write_text(
        "[t=00:00:00.500000] starting\n"
        "[t=00:00:10.000000][f=-000001] loading\n"
        "[t=00:00:12.000000][f=0000000] ingame\n"
        "[t=00:00:20.000000][f=0000900] something\n"
        "[t=00:01:12.000000][f=0018000] quit\n"
        "[t=00:01:15.000000][f=0018000] shutdown\n"
    )
    load_seconds, sim_seconds, frames = run.sim_window(log)
    assert load_seconds == 12.0
    assert sim_seconds == 60.0
    assert frames == 18000


def test_widget_config_enables_our_widget():
    config = run.widget_config([run.STATE_WIDGET])
    assert '["Reason8 state export"] = 1' in config
    assert "allowUserWidgets = true" in config


def test_find_engine_linux_and_windows(tmp_path):
    for tag, name in (("2026.07.04", "spring-headless"), ("2026.09.03", "spring-headless.exe")):
        engine = tmp_path / "engine" / f"recoil_{tag}"
        engine.mkdir(parents=True)
        (engine / name).write_bytes(b"")
    assert run.find_engine(tmp_path, "2026.09.03").name == "recoil_2026.09.03"
    assert run.find_engine(tmp_path, None).name == "recoil_2026.09.03"
    assert run.headless_executable(tmp_path / "engine" / "recoil_2026.07.04").name == (
        "spring-headless"
    )
    with pytest.raises(SystemExit):
        run.find_engine(tmp_path, "2025.01.01")


def test_wslenv_with():
    assert run.wslenv_with("", "SPRING_DATADIR/p") == "SPRING_DATADIR/p"
    assert run.wslenv_with("WT_SESSION:SPRING_DATADIR/u", "SPRING_DATADIR/p") == (
        "WT_SESSION:SPRING_DATADIR/p"
    )


def test_parse_cpu_list():
    assert run.parse_cpu_list("") == set()
    assert run.parse_cpu_list("  \n") == set()
    assert run.parse_cpu_list("4") == {4}
    assert run.parse_cpu_list("0-3,8") == {0, 1, 2, 3, 8}
    assert run.parse_cpu_list("1, 3-5, 7\n") == {1, 3, 4, 5, 7}


def test_isolated_and_allowed_cpus(tmp_path, monkeypatch):
    missing = tmp_path / "missing"
    assert run.isolated_cpus(missing) == set()

    empty = tmp_path / "empty"
    empty.write_text("\n", encoding="utf-8")
    assert run.isolated_cpus(empty) == set()

    isolated = tmp_path / "isolated"
    isolated.write_text("0-1,6\n", encoding="utf-8")
    assert run.isolated_cpus(isolated) == {0, 1, 6}

    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3, 4, 5, 6, 7})
    assert run.allowed_cpus(isolated) == {2, 3, 4, 5, 7}
    assert run.resolve_cpu_affinity(None, isolated) == {2, 3, 4, 5, 7}
    assert run.resolve_cpu_affinity(None, empty) is None
    assert run.resolve_cpu_affinity({2, 4}, empty) == {2, 4}
    assert run.resolve_cpu_affinity("0-2,5", empty) == {0, 1, 2, 5}

    # If every available CPU were isolated, do not return an empty affinity set.
    all_isolated = tmp_path / "all_isolated"
    all_isolated.write_text("0-7\n", encoding="utf-8")
    assert run.resolve_cpu_affinity(None, all_isolated) is None


def test_play_applies_cpu_affinity_via_preexec(tmp_path, monkeypatch):
    data_dir = tmp_path / "bar"
    engine_dir = data_dir / "engine" / "recoil_2026.07.04"
    engine_dir.mkdir(parents=True)
    (engine_dir / "spring-headless").write_bytes(b"")
    script = tmp_path / "script.txt"
    script.write_text("[GAME]\n{\n\tMapName=$MAP;\n}\n", encoding="utf-8")

    isolated = tmp_path / "isolated"
    isolated.write_text("0-1\n", encoding="utf-8")
    monkeypatch.setattr(run, "ISOLATED_CPUS_PATH", isolated)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1, 2, 3})

    applied: list[tuple[int, set[int]]] = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: applied.append((pid, set(cpus))))

    captured_preexec = []

    class FakeProcess:
        pid = 12345
        returncode = 0

    def fake_popen(*args, **kwargs):
        preexec = kwargs.get("preexec_fn")
        captured_preexec.append(preexec)
        if preexec is not None:
            preexec()
        return FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(os, "wait4", lambda pid, opts: (pid, 0, None))
    merges: list[bool] = []
    monkeypatch.setattr(run, "offer_pages_for_merging", lambda: merges.append(True))

    def launch(folder, **kwargs):
        parser = argparse.ArgumentParser()
        run.add_arguments(parser)
        args = parser.parse_args(
            [
                str(script),
                "--data-dir",
                str(data_dir),
                "--run-dir",
                str(tmp_path / folder),
                "--threads",
                "2",
                "--set",
                "WorkerThreadCount=1",
                "--var",
                "MAP=example",
                "--speed",
                "0",
            ]
        )
        run.run(args, **kwargs)

    # Default: excludes isolated CPUs automatically.
    launch("run")
    assert "MapName=example;" in (tmp_path / "run/script.txt").read_text()
    assert "WorkerThreadCount = 1\n" in (tmp_path / "run/springsettings.cfg").read_text()
    assert applied == [(0, {2, 3})]

    # Explicit cpu_affinity parameter overrides isolated auto-detection.
    applied.clear()
    launch("run2", cpu_affinity={1, 3})
    assert applied == [(0, {1, 3})]

    # No isolated CPUs and no explicit affinity: the engine keeps its CPUs, and every
    # engine is offered for page merging.
    applied.clear()
    merges.clear()
    isolated.write_text("", encoding="utf-8")
    launch("run3")
    assert applied == []
    assert merges == [True]


def test_share_archive_cache_replaces_a_stale_shared_cache(tmp_path):
    run_cache = tmp_path / "run" / "cache"
    shared_cache = tmp_path / "bar" / "cache"
    run_cache.mkdir(parents=True)
    shared_cache.mkdir(parents=True)
    (run_cache / "ArchiveCache22.lua").write_text("maps = 8\n", encoding="utf-8")
    (run_cache / "CACHEDIR.TAG").write_text("run's tag\n", encoding="utf-8")
    (shared_cache / "ArchiveCache22.lua").write_text("maps = 1\n", encoding="utf-8")

    run.share_archive_cache(run_cache, shared_cache)

    assert (shared_cache / "ArchiveCache22.lua").read_text(encoding="utf-8") == "maps = 8\n"
    assert not (shared_cache / "CACHEDIR.TAG").exists()
    assert sorted(path.name for path in shared_cache.iterdir()) == ["ArchiveCache22.lua"]


def test_share_archive_cache_creates_the_shared_cache_and_keeps_an_equal_one(tmp_path):
    run_cache = tmp_path / "run" / "cache"
    run_cache.mkdir(parents=True)
    (run_cache / "ArchiveCache22.lua").write_text("maps = 8\n", encoding="utf-8")
    shared_cache = tmp_path / "bar" / "cache"

    run.share_archive_cache(run_cache, shared_cache)
    written = (shared_cache / "ArchiveCache22.lua").stat().st_mtime_ns
    os.utime(shared_cache / "ArchiveCache22.lua", ns=(written - 10**9, written - 10**9))
    run.share_archive_cache(run_cache, shared_cache)

    assert (shared_cache / "ArchiveCache22.lua").read_text(encoding="utf-8") == "maps = 8\n"
    assert (shared_cache / "ArchiveCache22.lua").stat().st_mtime_ns == written - 10**9


def test_share_archive_cache_from_threads_finishing_together(tmp_path, monkeypatch):
    shared_cache = tmp_path / "shared" / "cache"
    run_caches = [tmp_path / f"run{number}" / "cache" for number in range(4)]
    for run_cache in run_caches:
        run_cache.mkdir(parents=True)
        (run_cache / "ArchiveCache22.lua").write_text("maps and games")
    all_copied = threading.Barrier(len(run_caches), timeout=10)
    copy2 = shutil.copy2

    def copy_and_wait_for_the_others(source, destination):
        copy2(source, destination)
        all_copied.wait()

    monkeypatch.setattr(run.shutil, "copy2", copy_and_wait_for_the_others)
    with ThreadPoolExecutor(len(run_caches)) as threads:
        shares = [
            threads.submit(run.share_archive_cache, cache, shared_cache) for cache in run_caches
        ]
        for share in shares:
            share.result()

    assert [path.name for path in shared_cache.iterdir()] == ["ArchiveCache22.lua"]
    assert (shared_cache / "ArchiveCache22.lua").read_text() == "maps and games"


def test_share_archive_cache_without_a_run_cache_changes_nothing(tmp_path):
    shared_cache = tmp_path / "bar" / "cache"

    run.share_archive_cache(tmp_path / "run" / "cache", shared_cache)

    assert not shared_cache.exists()


@pytest.mark.skipif(
    not os.path.exists("/proc/self/ksm_stat"), reason="kernel without KSM process stats"
)
def test_offer_pages_for_merging_reaches_the_child_process():
    result = subprocess.run(
        ["cat", "/proc/self/ksm_stat"],
        preexec_fn=run.offer_pages_for_merging,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "ksm_merge_any: yes" in result.stdout


def test_widget_config_supports_single_quotes_and_rejects_missing_name(tmp_path):
    single_quoted = tmp_path / "single.lua"
    single_quoted.write_text(
        '-- name = "commented"\nfunction widget:GetInfo() return { name = \'Custom "A"\' } end\n'
    )
    assert '["Custom \\"A\\""] = 1' in run.widget_config([single_quoted])

    nameless = tmp_path / "nameless.lua"
    nameless.write_text("function widget:GetInfo() return { enabled = true } end\n")
    with pytest.raises(ValueError, match="no matchable name"):
        run.widget_config([nameless])

    no_get_info = tmp_path / "noinfo.lua"
    no_get_info.write_text('local name = "outside"\n')
    with pytest.raises(ValueError, match="no widget:GetInfo"):
        run.widget_config([no_get_info])


@pytest.mark.parametrize("bad", ["foo", "=bar", ""])
def test_parse_settings_rejects_missing_equals_or_key(bad):
    with pytest.raises(ValueError, match="KEY=VALUE"):
        run.parse_settings([bad])


def test_run_turns_bad_settings_into_system_exit(tmp_path):
    parser = argparse.ArgumentParser()
    run.add_arguments(parser)
    args = parser.parse_args(
        [str(tmp_path / "script.txt"), "--data-dir", str(tmp_path), "--set", "broken"]
    )
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        run.run(args)


def test_play_fails_loudly_on_child_process_error_missing_out_stale_state_and_export_errors(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "bar"
    engine_dir = data_dir / "engine" / "recoil_2026.07.04"
    engine_dir.mkdir(parents=True)
    (engine_dir / "spring-headless").write_bytes(b"")
    script = tmp_path / "script.txt"
    script.write_text("[GAME]\n{\n\tMapName=example;\n}\n", encoding="utf-8")

    class FakeProcess:
        pid = 12345
        returncode = 0

    popen_hook = []

    def fake_popen(*args, **kwargs):
        if popen_hook:
            popen_hook[0](kwargs["cwd"])
        return FakeProcess()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr(run, "offer_pages_for_merging", lambda: None)

    def make_args(folder: str, extra: list[str] | None = None):
        parser = argparse.ArgumentParser()
        run.add_arguments(parser)
        return parser.parse_args(
            [
                str(script),
                "--data-dir",
                str(data_dir),
                "--run-dir",
                str(tmp_path / folder),
                "--speed",
                "0",
                *(extra or []),
            ]
        )

    # ChildProcessError must not map to exit_code 0.
    monkeypatch.setattr(os, "wait4", lambda pid, opts: (_ for _ in ()).throw(ChildProcessError()))
    assert run.run(make_args("lost-child")) == 1

    # Exit 0 with --out requested but no state file produced must fail loudly, even if a stale
    # state file existed in the reused --run-dir before launch.
    monkeypatch.setattr(os, "wait4", lambda pid, opts: (pid, 0, None))
    out_file = tmp_path / "out" / "state.jsonl"
    stale_dir = tmp_path / "stale-state"
    stale_path = stale_dir / run.STATE_FILE
    stale_path.parent.mkdir(parents=True, exist_ok=True)
    stale_path.write_text('{"t":"header"}\n', encoding="utf-8")
    request = run.prepare(
        script,
        data_dir=data_dir,
        run_dir=stale_dir,
        out=out_file,
        speed=0,
    )
    result = run.play(request)
    assert result["missing_state"] is True
    assert any("was not produced" in error for error in result["errors"])
    assert not out_file.exists()
    assert run.run(make_args("missing-state-cli", ["--out", str(out_file)])) == 1

    # [R8] ERROR in infolog must fail the run and avoid copying partial state to --out.
    def write_partial_and_error(cwd):
        state_path = cwd / run.STATE_FILE
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text('{"t":"header"}\n', encoding="utf-8")
        (cwd / "infolog.txt").write_text(
            "[R8] ERROR: failed to write: disk full\n", encoding="utf-8"
        )

    popen_hook[:] = [write_partial_and_error]
    assert run.run(make_args("export-error", ["--out", str(out_file)])) == 1
    assert not out_file.exists()

    # Exit 0 with --out and freshly written state file succeeds and copies the file.
    def write_fresh_state(cwd):
        state_path = cwd / run.STATE_FILE
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text('{"t":"header"}\n', encoding="utf-8")

    popen_hook[:] = [write_fresh_state]
    assert run.run(make_args("with-state", ["--out", str(out_file)])) == 0
    assert out_file.read_text(encoding="utf-8") == '{"t":"header"}\n'


@pytest.mark.skipif(shutil.which("lua5.1") is None, reason="widget tests require lua5.1")
@pytest.mark.parametrize("mode", ["open", "write", "close"])
def test_state_export_widget_aborts_and_quits_on_io_failure(tmp_path, mode):
    harness = tmp_path / f"harness_{mode}.lua"
    harness.write_text(
        f"""
widget = {{}}
commands = {{}}
Spring = {{
    GetGameFrame = function() return 0 end,
    GetAllUnits = function() return {{}} end,
    GetAllFeatures = function() return {{}} end,
    GetTeamList = function() return {{}} end,
    GetAllyTeamList = function() return {{}} end,
    GetUnitDefID = function() end,
    GetUnitTeam = function() end,
    GetUnitPosition = function() end,
    GetUnitHealth = function() end,
    GetUnitIsDead = function() end,
    GetTeamResources = function() end,
    GetUnitLastAttacker = function() end,
    GetWind = function() return 0, 0, 0, 0 end,
    GetUnitWorkerTask = function() end,
    GetFeatureDefID = function() end,
    GetFeaturePosition = function() end,
    GetFeatureResources = function() end,
    GetFeatureResurrect = function() end,
    GetFeatureRadius = function() end,
    GetUnitsInCylinder = function() return {{}} end,
    GetUnitLosState = function() return 0 end,
    GetUnitCommands = function() return {{}} end,
    GetConfigInt = function(_, default) return default end,
    GetGaiaTeamID = function() return 99 end,
    GetUnitStates = function() end,
    GetUnitIsCloaked = function() return false end,
    GetUnitIsStunned = function() return false, false end,
    GetUnitTransporter = function() end,
    GetUnitWeaponTarget = function() end,
    GetUnitStockpile = function() end,
    GetPositionLosState = function() return false, false, false end,
    IsReplay = function() return false end,
    CreateDir = function() end,
    SendCommands = function(cmd)
        commands[#commands + 1] = cmd
        io.stderr:write("CMD:" .. cmd .. "\\n")
    end,
    Echo = function(msg) io.stderr:write(msg .. "\\n") end,
}}
Game = {{
    maxUnits = 10000,
    gameName = "BAR",
    gameVersion = "1",
    mapName = "M",
    mapSizeX = 1024,
    mapSizeZ = 1024,
    windMin = 0,
    windMax = 20,
    tidal = 10,
}}
Engine = {{ version = "2026" }}
CMD = {{ REPAIR = 40, RECLAIM = 90, RESURRECT = 125 }}
UnitDefs = {{}}
if "{mode}" == "open" then
    io.open = function() return nil, "permission denied" end
elseif "{mode}" == "write" then
    io.open = function()
        return {{
            write = function() return nil, "no space left" end,
            close = function() return true end,
        }}
    end
else
    io.open = function()
        return {{
            write = function() return true end,
            close = function() return nil, "flush failed" end,
        }}
    end
end
dofile(arg[1])
widget:Initialize()
if "{mode}" == "close" then
    widget:Shutdown()
end
""",
        encoding="utf-8",
    )
    completed = subprocess.run(
        ["lua5.1", str(harness), str(run.STATE_WIDGET)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode != 0
    assert f"[R8] ERROR: failed to {mode} LuaUI/Config/reason8_state.jsonl" in completed.stderr
    assert "CMD:quitforce" in completed.stderr
