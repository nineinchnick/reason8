"""Tests for the parts of `reason8 headless run` that need no engine."""

import argparse
import os
import subprocess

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
