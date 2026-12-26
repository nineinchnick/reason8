"""Balanced benchmark starts and replay scoreboards, without a live engine."""

import json
import re
import shlex
import subprocess
from collections import Counter
from itertools import product

import polars as pl
import pytest

from reason8 import cli, paths
from reason8.bot import build, promote, provenance
from reason8.evaluation import benchmark, games
from reason8.evaluation import scoreboard as score
from reason8.jobs import queue, stage
from reason8.jobs.hosts import Host
from tests.bot.test_promote import _make_army_general_dir
from tests.evaluation.test_games import install_fake_ai

RETREAT_TREES = {"trees": {"file": "trees.json"}, "units": {"file": "units.json"}}


def install_general(engine, retreat):
    folder = install_fake_ai(engine, "Reason8").parent / build.ARMY_GENERAL
    folder.mkdir(parents=True, exist_ok=True)
    (folder / build.ARMY_GENERAL_MANIFEST).write_text(json.dumps({"retreat": retreat}))


@pytest.fixture
def engine(tmp_path_factory):
    folder = tmp_path_factory.mktemp("engine")
    install_general(folder, {"cut": 0.8, **RETREAT_TREES})
    return folder


def test_each_seed_balances_all_maps_slots_and_faction_orders():
    starts = benchmark.starts("111-114", "all", "BARbLimited")
    assert len(starts) == 48
    assert starts[:12] == benchmark.starts("111-111", "all", "BARbLimited")
    assert Counter((s.seed, s.map_name, s.ais, s.sides) for s in starts) == Counter(
        product(
            range(111, 115),
            games.DEFAULT_MAPS,
            [("Reason8", "BARbLimited"), ("BARbLimited", "Reason8")],
            [("Armada", "Cortex"), ("Cortex", "Armada")],
        )
    )
    with pytest.raises(SystemExit, match="repeat"):
        benchmark.starts("1,1", "all", "BARb")


def test_a_benchmark_plays_the_defaults_of_a_build_with_a_general():
    source = (paths.REPO_ROOT / "ai" / "Reason8" / "AIOptions.lua").read_text(encoding="utf-8")
    options = build.ai_options(source, limits_only=False, holds_general=True, holds_retreat=True)
    defaults = dict(re.findall(r"key = '(\w+)',[^{}]*?\bdef = '([^']*)'", options))
    played = dict(option.split("=") for option in benchmark.DEFAULT_OPTIONS)
    assert played["general_retreat_cut"] == "0.50"
    assert played == {name: defaults[name] for name in played}


def installed():
    return {
        "engine_sha256": "a" * 64,
        "game_package_sha256": "b" * 64,
        "map_sha256": "c" * 64,
        "widget_sha256": "d" * 64,
        "bots": {
            "BARb": {},
            "Reason8": {
                "files_sha256": {
                    "libSkirmishAI.so": "e" * 64,
                    "reason8/policy.r8onnx": "f" * 64,
                    "reason8/army_general/general.onnx": "1" * 64,
                    "reason8/army_general/manifest.json": "4" * 64,
                }
            },
        },
    }


@pytest.mark.parametrize(("trees", "retreat"), [(RETREAT_TREES, "learned"), ({}, "off")])
def test_a_benchmark_asks_for_the_retreat_only_where_the_build_holds_it(
    engine, tmp_path, monkeypatch, capsys, trees, retreat
):
    monkeypatch.setattr(games, "installed_content", lambda *args: installed())
    install_general(engine, {"cut": 0.8, **trees})
    source = (paths.REPO_ROOT / "ai" / "Reason8" / "AIOptions.lua").read_text(encoding="utf-8")
    menu = build.ai_options(
        source, limits_only=False, holds_general=True, holds_retreat=bool(trees)
    )
    menu_default = re.search(r"key = 'general_retreat',[^{}]*?\bdef = '([^']*)'", menu)[1]
    command = ["eval", "benchmark", "--dry-run", "--data-dir", "bar", "--game", "BAR test"]
    command += ["--engine-dir", str(engine), "--out", str(tmp_path / "run")]

    def planned(*options):
        assert cli.main([*command, *options]) == 0
        return json.loads(capsys.readouterr().out)["options"]["general_retreat"]

    assert planned() == menu_default == retreat
    assert planned("--ai-option", "general_retreat=learned") == "learned"
    assert planned("--ai-option", "general_retreat=off") == "off"


def test_a_benchmark_needs_an_installed_general(tmp_path):
    install_fake_ai(tmp_path, "Reason8")
    with pytest.raises(SystemExit, match="missing benchmark file .*manifest.json"):
        benchmark.default_options(tmp_path)


def test_dry_run_matches_isolated_queue_and_worker_rechecks_install(
    engine, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    content = installed()
    monkeypatch.setattr(games, "installed_content", lambda *args: content)
    monkeypatch.setattr(benchmark.add, "resolve_commit", lambda ref: "abcd")
    out = tmp_path / "my test"
    args = [
        "eval",
        "benchmark",
        "--data-dir",
        "bar",
        "--game",
        "BAR test",
        "--engine-dir",
        str(engine),
        "--host",
        "orb",
        "--priority",
        "urgent",
        "--host-data-dir",
        "~/data/bar-resim",
        "--host-engine-dir",
        str(engine),
        "--out",
        str(out),
        "--full-game",
        "--minutes",
        "45",
        "--maps",
        "Glitters",
        "--threads",
        "4",
        "--ai-option",
        "general_retreat_cut=0.65",
        "--ai-option",
        "team_pings=off",
    ]
    assert cli.main([*args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert not list(tmp_path.iterdir())
    assert plan["sha256"] == {
        "engine": "a" * 64,
        "library": "e" * 64,
        "policy": "f" * 64,
        "general": "1" * 64,
        "general_manifest": "4" * 64,
    }
    assert len(plan["jobs"]) == len(plan["starts"]) == 4
    assert plan["options"]["general_retreat_cut"] == "0.65"
    assert plan["options"]["team_pings"] == "off"
    root = tmp_path / "jobs"
    root.mkdir()
    (root / "hosts.toml").write_text(f'[hosts.orb]\ndata_directory = "{tmp_path}"\n')
    assert cli.main(args) == 0
    assert json.loads((out / benchmark.PLAN).read_text()) == plan
    jobs = queue.JobQueue(root).jobs("queued")
    assert len(jobs) == 4
    with pytest.raises(SystemExit, match="fresh output directory"):
        cli.main(args)
    for i, job in enumerate(jobs):
        assert job.command == shlex.split(plan["jobs"][i])[-1]
        assert job.hosts == ["orb"] and job.priority == "urgent" and not job.gpu
        assert job.threads == 5 and job.stage == []
        assert job.collect[0]["target"] == job.collect[0]["source"] == f"my test/raw/{i:02}"
    worker = shlex.split(jobs[0].command)[1:]
    content["engine_sha256"] = "2" * 64
    with pytest.raises(SystemExit, match="differ"):
        cli.main(worker)
    content["engine_sha256"] = "a" * 64
    monkeypatch.setattr(games, "game_unit_defs", lambda *args: {})

    def play(spec, **kwargs):
        assert benchmark.start_key(spec) == plan["starts"][0]["key"]
        assert kwargs["options"] == plan["options"]
        assert kwargs["full_game"] and kwargs["minutes"] == 45
        assert kwargs["threads"] == 4
        assert kwargs["expected_content"] == content
        (kwargs["out_dir"] / "played").touch()
        return {"ok": True}

    monkeypatch.setattr(games, "play_game", play)
    assert cli.main(worker) == 0
    assert (out / "raw/00/played").is_file()


def test_multi_host_benchmark_uses_host_bar_dir_and_stages_engine(engine, tmp_path, monkeypatch):
    fractal_data = tmp_path / "fractal-data"
    worker_data = tmp_path / "worker-data"
    worker_bar = tmp_path / "worker-bar"
    fractal_data.mkdir()
    worker_data.mkdir()
    worker_bar.mkdir()
    monkeypatch.setenv("REASON8_DATA_DIR", str(fractal_data))
    content = installed()
    seen_data_dirs = []

    def fake_installed(engine_dir, data_dir, *args):
        seen_data_dirs.append((engine_dir, data_dir))
        return content

    monkeypatch.setattr(games, "installed_content", fake_installed)
    monkeypatch.setattr(benchmark.add, "resolve_commit", lambda ref: "abcd")
    root = fractal_data / "jobs"
    root.mkdir()
    (root / "hosts.toml").write_text(
        f'[hosts.orb]\ndata_directory = "{worker_data}"\n'
        f'[hosts.ryzen]\ndata_directory = "{worker_data}"\n'
    )
    out = fractal_data / "eval" / "multi"
    assert (
        cli.main(
            [
                "eval",
                "benchmark",
                "--data-dir",
                str(fractal_data / "bar"),
                "--game",
                "BAR test",
                "--engine-dir",
                str(engine),
                "--host",
                "orb",
                "--host",
                "ryzen",
                "--host",
                "orb",
                "--maps",
                "Glitters",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    jobs = queue.JobQueue(root).jobs("queued")
    assert len(jobs) == 4
    job = jobs[0]
    assert job.hosts == ["orb", "ryzen"]
    assert "--data-dir" not in shlex.split(job.command)
    assert len(job.stage) == 1
    assert job.stage[0]["source"] == str(engine.resolve())
    staged_target = job.stage[0]["target"]
    assert staged_target.startswith(f"staged/engines/{engine.name}-")

    # Stage onto the worker's data directory and run the worker using its own REASON8_BAR_DIR.
    stage.stage_job(Host(name="worker", data_directory=str(worker_data)), job)
    staged_engine = (worker_data / staged_target).resolve()
    assert staged_engine.is_dir()

    monkeypatch.setenv("REASON8_DATA_DIR", str(worker_data))
    monkeypatch.setenv("REASON8_BAR_DIR", str(worker_bar))
    monkeypatch.setattr(games, "game_unit_defs", lambda *args: {})
    played_with = {}

    def play(spec, **kwargs):
        played_with["data_dir"] = kwargs["data_dir"]
        played_with["engine_dir"] = kwargs["engine_dir"]
        (kwargs["out_dir"] / "played").touch()
        return {"ok": True}

    monkeypatch.setattr(games, "play_game", play)
    seen_data_dirs.clear()
    assert cli.main(shlex.split(job.command)[1:]) == 0
    assert seen_data_dirs == [(staged_engine, worker_bar.resolve())]
    assert played_with == {"data_dir": worker_bar.resolve(), "engine_dir": staged_engine}
    assert (worker_data / "eval/multi/raw/00/played").is_file()


def test_explicit_relative_host_engine_dir_resolves_from_working_directory(
    engine, tmp_path, monkeypatch
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("REASON8_DATA_DIR", str(data_dir))
    work_dir = tmp_path / "workdir"
    work_dir.mkdir()
    rel_engine = work_dir / "candidate"
    rel_engine.symlink_to(engine)
    monkeypatch.chdir(work_dir)

    content = installed()
    seen = []

    def fake_installed(engine_dir, bar_dir, *args):
        seen.append(engine_dir)
        return content

    monkeypatch.setattr(games, "installed_content", fake_installed)
    monkeypatch.setattr(games, "game_unit_defs", lambda *args: {})
    monkeypatch.setattr(benchmark.add, "resolve_commit", lambda ref: "abcd")
    root = data_dir / "jobs"
    root.mkdir()
    (root / "hosts.toml").write_text(f'[hosts.orb]\ndata_directory = "{data_dir}"\n')

    assert (
        cli.main(
            [
                "eval",
                "benchmark",
                "--data-dir",
                str(data_dir / "bar"),
                "--game",
                "BAR test",
                "--engine-dir",
                str(engine),
                "--host",
                "orb",
                "--host-engine-dir",
                "candidate",
                "--maps",
                "Glitters",
                "--out",
                str(data_dir / "eval" / "rel"),
            ]
        )
        == 0
    )
    job = queue.JobQueue(root).jobs("queued")[0]
    assert job.stage == []
    assert "--staged-engine" not in shlex.split(job.command)
    seen.clear()
    monkeypatch.setattr(
        games,
        "play_game",
        lambda spec, **kwargs: (kwargs["out_dir"].mkdir(parents=True, exist_ok=True), {"ok": True})[
            1
        ],
    )
    assert cli.main(shlex.split(job.command)[1:]) == 0
    assert seen == [rel_engine.resolve()]


def test_staged_engine_digest_covers_runtime_files_and_validates_before_writing_plan(
    engine, tmp_path, monkeypatch, capsys
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setenv("REASON8_DATA_DIR", str(data_dir))
    monkeypatch.setattr(games, "installed_content", lambda *args: installed())
    monkeypatch.setattr(benchmark.add, "resolve_commit", lambda ref: "abcd")

    interface = engine / "AI" / "Interfaces" / "C" / "0.1" / "libAIInterface.so"
    interface.parent.mkdir(parents=True)
    interface.write_bytes(b"v1")
    first_target, first_digest = benchmark.staged_engine_target(engine)
    interface.write_bytes(b"v2")
    second_target, second_digest = benchmark.staged_engine_target(engine)
    assert first_target != second_target and first_digest != second_digest

    # Offline dry run succeeds without hosts.toml, while real submission validates before write.
    out = data_dir / "eval" / "no-data"
    base = [
        "eval",
        "benchmark",
        "--data-dir",
        str(data_dir / "bar"),
        "--game",
        "BAR test",
        "--engine-dir",
        str(engine),
        "--host",
        "orb",
        "--maps",
        "Glitters",
        "--out",
        str(out),
    ]
    assert cli.main([*base, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["jobs"]
    assert not out.exists()

    root = data_dir / "jobs"
    root.mkdir()
    (root / "hosts.toml").write_text("[hosts.orb]\n")
    with pytest.raises(SystemExit, match="data_directory or REASON8_DATA_DIR"):
        cli.main(base)
    assert not out.exists()

    # Even with explicit --host-engine-dir, missing host data_directory is rejected up front
    # because benchmark collection uses relative sources.
    with pytest.raises(SystemExit, match="data_directory or REASON8_DATA_DIR"):
        cli.main([*base, "--host-engine-dir", str(engine)])
    assert not out.exists()

    # Reject --out inside --engine-dir when staging the engine.
    nested_engine = data_dir / "nested-engine"
    nested_engine.mkdir()
    install_general(nested_engine, {"cut": 0.8, **RETREAT_TREES})
    (root / "hosts.toml").write_text(f'[hosts.orb]\ndata_directory = "{data_dir}"\n')
    with pytest.raises(SystemExit, match="--out cannot be inside --engine-dir"):
        cli.main(
            [
                "eval",
                "benchmark",
                "--data-dir",
                str(data_dir / "bar"),
                "--game",
                "BAR test",
                "--engine-dir",
                str(nested_engine),
                "--host",
                "orb",
                "--maps",
                "Glitters",
                "--out",
                str(nested_engine / "eval-out"),
            ]
        )
    assert not (nested_engine / "eval-out").exists()


@pytest.fixture
def local_run(engine, tmp_path, monkeypatch):
    """Runs a benchmark of four starts whose games end as `outcomes` say, in turn."""
    monkeypatch.setattr(games, "installed_content", lambda *args: installed())
    monkeypatch.setattr(games, "game_unit_defs", lambda *args: {})
    played = []

    def run(*outcomes, options=()):
        remaining = iter(outcomes)

        def play(spec, *, out_dir, **kwargs):
            saved = out_dir / "result.json"
            if saved.exists():
                return json.loads(saved.read_text())
            played.append(out_dir)
            outcome = next(remaining)
            if isinstance(outcome, BaseException):
                raise outcome
            out_dir.mkdir(parents=True, exist_ok=True)
            result = {"ok": outcome, "start": benchmark.start_key(spec)}
            saved.write_text(json.dumps(result))
            return result

        monkeypatch.setattr(games, "play_game", play)
        command = ["eval", "benchmark", "--data-dir", "bar", "--engine-dir", str(engine)]
        command += ["--game", "BAR test", "--maps", "Glitters", "--out", str(tmp_path / "run")]
        return cli.main([*command, *options])

    run.played = played
    return run


def folders(directory):
    return sorted(path.name for path in directory.iterdir())


def test_a_retried_job_plays_a_failed_game_again(local_run, tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    worker = ["--index", "0", "--expected", benchmark.fingerprint(installed())]
    worker += ["--out", "run/raw/00"]
    assert local_run(False, options=worker) == 1
    assert folders(tmp_path / "run/raw") == []
    assert (tmp_path / "run/failed/00/result.json").is_file()  # kept to find out why
    assert local_run(True, options=worker) == 0
    assert folders(tmp_path / "run/raw") == ["00"]
    assert local_run(options=worker) == 0  # a finished game is not played again


def test_a_killed_attempt_leaves_nothing_behind_once_the_game_is_played(
    local_run, tmp_path, monkeypatch
):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    worker = ["--index", "0", "--expected", benchmark.fingerprint(installed())]
    worker += ["--out", "run/raw/00"]
    with pytest.raises(KeyboardInterrupt):
        local_run(KeyboardInterrupt(), options=worker)
    # a pause kills the process, which then cannot remove what it wrote
    local_run.played[0].mkdir(parents=True, exist_ok=True)
    (local_run.played[0] / "state.jsonl").touch()
    assert local_run(True, options=worker) == 0
    assert folders(tmp_path / "run/raw") == ["00"]
    assert folders(tmp_path / "run/raw/00") == ["result.json"]


def test_a_stopped_local_run_goes_on_with_the_same_plan_only(local_run, tmp_path):
    assert local_run(True, False) == 1
    with pytest.raises(SystemExit, match="fresh output directory"):
        local_run(options=["--ai-option", "team_pings=off"])
    assert local_run(True, True, True) == 0
    assert len(local_run.played) == 5  # the first game was not played again
    assert folders(tmp_path / "run/raw") == ["00", "01", "02", "03"]


def test_win_interval_counts_time_limits_as_nonwins():
    rows = [
        {"winner": winner, "map": "Map", "faction": "Cortex"}
        for winner in ["Reason8", "BARbLimited", "draw", "draw"]
    ]
    result = score.results(rows)
    assert result["Overall"] == result["Map"] == result["Cortex"]
    assert result["Overall"] == {
        "wins": 1,
        "losses": 1,
        "draws": 2,
        "wilson95": pytest.approx((0.0455873, 0.6993582), abs=1e-6),
    }


def test_every_team_must_load_the_installed_models(tmp_path):
    events = tmp_path / "run/reason8/events"
    events.mkdir(parents=True)
    (tmp_path / "run/infolog.txt").write_text(
        "Reason8 next order: team 2: mean decision ms 5, site"
    )
    path = events / "test_Reason8.jsonl"
    records = [
        {"team": 2, "kind": "model", "role": "policy", "sha256": "f" * 64},
        {
            "team": 2,
            "kind": "general_models",
            "general_sha256": "1" * 64,
            "manifest_sha256": "4" * 64,
        },
        {"team": 2, "kind": "decision_times", "final": True, "max_ms": 8},
        {"team": 2, "kind": "decision", "outcome": "model_chose", "answer": "armshltx"},
        {"team": 2, "kind": "order", "answer": "armshltx"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    hashes = benchmark.build_hashes(installed())
    builders, orders, played = score.read_events(tmp_path, {2}, hashes, options={})
    assert builders[0]["mean_ms"] == 5
    assert orders == {"gantry_chosen": 1, "gantry_placed": 1}
    assert played == {"policy", "general", "general_manifest"}
    with pytest.raises(ValueError, match="missing policy"):
        score.read_events(tmp_path, {2, 3}, hashes, options={})
    for role in ("policy", "general", "general_manifest"):
        with pytest.raises(ValueError, match=f"{role} SHA-256"):
            score.read_events(tmp_path, {2}, {**hashes, role: "wrong"}, options={})


def test_the_general_must_load_only_where_it_commands_the_army(tmp_path):
    events = tmp_path / "run/reason8/events"
    events.mkdir(parents=True)
    (tmp_path / "run/infolog.txt").touch()
    records = [
        {"team": 2, "kind": "model", "role": "policy", "sha256": "f" * 64},
        {"team": 2, "kind": "decision_times", "final": True, "max_ms": 8},
    ]
    (events / "test_Reason8.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    hashes = benchmark.build_hashes(installed())
    builders, _, played = score.read_events(tmp_path, {2}, hashes, options={"army_control": "barb"})
    assert len(builders) == 1
    assert played == {"policy"}
    with pytest.raises(ValueError, match="missing general"):
        score.read_events(tmp_path, {2}, hashes, options={"army_control": "general"})


def test_checks_cache_the_inputs_and_keep_failed_results(tmp_path, monkeypatch):
    folder = tmp_path / "game"
    events = folder / "run/reason8/events"
    events.mkdir(parents=True)
    log = events / "one_Reason8.jsonl"
    log.touch()
    (folder / "run/infolog.txt").touch()
    (folder / "run/demos").mkdir()
    (folder / "run/demos/replay.sdfz").touch()
    calls = []

    def check(cmd, **kwargs):
        calls.append(cmd)
        assert cmd[cmd.index("--max-decision-ms") + 1] == "50"
        return subprocess.CompletedProcess(cmd, 1, '{"ok":false}')

    monkeypatch.setattr(subprocess, "run", check)
    for _ in range(2):
        assert not score.check_game(folder, tmp_path / "checks")["ok"]
    assert len(calls) == 1
    log.write_text("changed")
    score.check_game(folder, tmp_path / "checks")
    assert len(calls) == 2


def test_sql_uses_owner_at_cutoff_and_distinguishes_damage_repair_and_reclaim(tmp_path):
    types = pl.DataFrame(
        [
            ("tank", "assault", 100, False, False, 3, "army"),
            ("armcom", "commander", 500, False, False, 1, "builders"),
            ("armmoho", "structure", 50, True, True, 2, "economy"),
            ("armafus", "structure", 300, False, True, 2, "economy"),
            ("armshltx", "factory", 200, False, True, 3, "factories"),
        ],
        schema=["unit_def", "class", "metal", "extractor", "static", "tech", "bucket"],
        orient="row",
    ).with_columns(health=100)
    events = [
        (0, "created", 1, "tank", 0, False),
        (1, "finished", 1, "tank", 0, False),
        (0, "created", 2, "armcom", 1, False),
        (1, "finished", 2, "armcom", 1, False),
        (0, "created", 3, "armmoho", 1, False),
        (1, "finished", 3, "armmoho", 1, False),
        (0, "created", 4, "armmoho", 0, False),
        (1, "finished", 4, "armmoho", 0, False),
        (18000, "given", 3, "armmoho", 0, False),
        (18000, "destroyed", 1, "tank", 0, False),
        (18001, "destroyed", 4, "armmoho", 0, True),
        (18002, "created", 1, "tank", 1, False),
        (18003, "destroyed", 1, "tank", 1, False),
        (36000, "destroyed", 2, "armcom", 1, False),
        (36000, "created", 5, "armshltx", 0, False),
        (36001, "finished", 5, "armshltx", 0, False),
        (36002, "created", 6, "armafus", 0, False),
        (36003, "finished", 6, "armafus", 0, False),
        (36004, "created", 7, "tank", 0, False),
        (36005, "finished", 7, "tank", 0, False),
    ]
    pl.DataFrame(
        events, schema=["frame", "kind", "unit_id", "unit_def", "team", "reclaimed"], orient="row"
    ).with_columns(x=0, z=0).write_parquet(tmp_path / "state.events.parquet")
    pl.DataFrame(
        {"frame": [30], "unit_id": [1], "build_pct": [100], "health_pct": [100]}
    ).write_parquet(tmp_path / "state.units.parquet")
    pl.DataFrame(
        {"frame": [60, 90, 300], "unit_id": [1] * 3, "health_pct": [60, 70, 100]}
    ).write_parquet(tmp_path / "state.positions.parquet")
    pl.DataFrame(
        {
            "frame": [60, 70],
            "unit_def": ["tank"] * 2,
            "team": [0, 0],
            "attacker_team": [1, 0],
            "damage": [40, 5],
        }
    ).write_parquet(tmp_path / "state.unit_damage.parquet")
    result = {
        "teams": [{"team": 0, "ai": "Reason8"}, {"team": 1, "ai": "BARb"}],
        "outcome": {"end_frame": 37000},
    }
    scores = score.game_scores(tmp_path, result, types)
    assert set(scores) == {"10", "20", "end"}
    assert scores["10"]["us"]["assets"] == 100
    assert scores["10"]["them"]["assets"] == 500
    assert scores["20"]["us"]["lost"] == 100
    assert scores["20"]["them"]["lost"] == 500
    assert scores["20"]["us"]["gantry_started"] == 1
    assert scores["20"]["us"]["gantry_finished"] == 0
    rows = [{"map": "Test", "scores": scores}]
    assert score.period_scores(rows, "30") == {"games": 0}
    period = score.period_scores(rows, "20")
    assert period["trade"] == 5
    assert period["own_bars"] == 0.4
    assert period["own_healed"] == 0.25
    assert period["commanders"]["Test"] == [0, 1]
    assert period["mex"] == [1, 0]
    production = score.production(rows)
    assert production["gantry_finished"] == 1
    assert production["t2_mex"] == 1
    assert production["t2_eco_after20_per_game"] == 300
    assert production["t3_army_after20_per_game"] == 100


def saved_game(directory, seed, *, content=None, options=None, end_frame=18000):
    identity = {
        **(content or installed()),
        "game": "BAR test",
        "map": "Map",
        "seed": seed,
        "ais": ["Reason8", "BARb"],
        "sides": ["Armada", "Cortex"],
        "options": options or [{}, {}],
        "settings": {},
        "frames": 18000,
        "full_game": False,
        "deathmode": "neverend",
    }
    folder = directory / str(seed)
    folder.mkdir(parents=True)
    state = {"complete": True, "end_reason": "shutdown", "last_frame": end_frame, "winners": []}
    pl.DataFrame([state]).write_parquet(folder / "state.game.parquet")
    result = {
        "ok": True,
        "identity": identity,
        "run": {"exit_code": 0, "timed_out": False, "desyncs": [], "frames": end_frame},
        "teams": [
            {
                "team": t,
                "ally_team": t // 8,
                "faction": identity["sides"][t // 8],
                "ai": identity["ais"][t // 8],
            }
            for t in range(16)
        ],
        "outcome": {
            "winner_ai": "draw",
            "end_frame": end_frame,
            "winning_ally_teams": [],
            "end_reason": "shutdown",
        },
    }
    (folder / "result.json").write_text(json.dumps(result))


def test_incomplete_plan_and_mixed_installations_fail_before_scoring(tmp_path):
    saved_game(tmp_path, 1)
    planned = [
        {
            "key": ["Map", seed, "Reason8", "BARb", "Armada", "Cortex"],
            "content": benchmark.fingerprint(installed()),
        }
        for seed in (1, 2)
    ]
    (tmp_path / benchmark.PLAN).write_text(json.dumps({"starts": planned}))
    with pytest.raises(ValueError, match="1 of 2"):
        score.load_arm(tmp_path)
    other = installed()
    other["bots"]["Reason8"]["files_sha256"]["libSkirmishAI.so"] = "3" * 64
    saved_game(tmp_path, 2, content=other)
    with pytest.raises(ValueError, match="mixed builds"):
        score.load_arm(tmp_path)


def test_a_damaged_state_file_is_named(tmp_path, capsys):
    saved_game(tmp_path, 1)
    state = tmp_path / "1/state.game.parquet"
    state.write_bytes(state.read_bytes()[:-20])
    assert cli.main(["eval", "scoreboard", str(tmp_path)]) == 1
    message = capsys.readouterr().err
    assert str(tmp_path / "1") in message
    assert "state.game.parquet cannot be read or has no end record" in message


def test_a_game_that_shut_down_before_its_cap_is_not_scored(tmp_path, capsys):
    saved_game(tmp_path, 1, end_frame=900)
    assert cli.main(["eval", "scoreboard", str(tmp_path)]) == 1
    message = capsys.readouterr().err
    assert str(tmp_path / "1") in message
    assert "shutdown at frame 900, not at the cap at frame 18000" in message


def test_comparison_selects_matching_starts_and_prints_failures(tmp_path, monkeypatch, capsys):
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    saved_game(candidate, 1)
    saved_game(baseline, 2)
    output = tmp_path / "summary.json"
    args = [
        "eval",
        "scoreboard",
        str(candidate),
        "--baseline",
        str(baseline),
        "--jobs",
        "1",
        "--json",
        str(output),
    ]
    assert cli.main(args) == 1
    assert "no matching baseline" in capsys.readouterr().err
    saved_game(baseline, 1)
    monkeypatch.setattr(score, "unit_table", lambda data, identity: None)
    monkeypatch.setattr(
        score,
        "game_scores",
        lambda *args: {"end": {"us": {"commanders": 1}, "them": {"commanders": 2}}},
    )
    monkeypatch.setattr(
        score,
        "read_events",
        lambda *args, **kwargs: ([{"decisions": 1, "max_ms": 8}], {}, {"policy"}),
    )

    def check(folder, cache):
        assert folder.name == "1"
        return {
            "ok": folder.parent == baseline,
            "log": {
                "pings": {"pings_by_kind": {"need_help": 2}},
                "governor_by_team": {str(t): {"ok": True} for t in range(8)},
                "general_times_by_team": {},
                "general_retreats_by_team": {},
            },
        }

    monkeypatch.setattr(score, "check_game", check)
    assert cli.main(args) == 1
    text = capsys.readouterr().out
    assert "| Metric | candidate | baseline |" in text
    assert "| passed | 0 | 1 |" in text
    scores = json.loads(output.read_text())
    assert scores["baseline"]["seeds"] == [1]
    assert scores["command"] == (
        "reason8 eval scoreboard <candidate> --baseline <baseline> --jobs 1 --json <summary.json>"
    )
    assert scores["code"] == provenance.code_version()
    assert scores["candidate"]["played"] == {"policy": "f" * 64}
    assert scores["candidate"]["pings"] == {"total": 2, "need_help": 2}
    assert scores["candidate"]["periods"]["end"]["commanders"]["Map"] == [1, 2]


@pytest.fixture
def scored(tmp_path, monkeypatch):
    """Scores two games of an installed general with the event logs the given teams wrote,
    without replays or state, and returns the path of the saved report."""
    monkeypatch.setattr(score, "unit_table", lambda data, identity: None)
    monkeypatch.setattr(
        score,
        "game_scores",
        lambda *args: {"end": {"us": {"commanders": 0}, "them": {"commanders": 0}}},
    )
    monkeypatch.setattr(
        score,
        "check_game",
        lambda folder, cache: {
            "ok": True,
            "log": {
                "pings": None,
                "governor_by_team": {str(t): {"ok": True} for t in range(8)},
                "general_times_by_team": {},
                "general_retreats_by_team": {},
            },
        },
    )

    def run(*, options, loaded, content=None):
        content = content or installed()
        directory = tmp_path / "run"
        for seed, general_loaded in enumerate(loaded, start=1):
            saved_game(directory, seed, content=content, options=[options, {}])
            write_team_events(directory / str(seed), content, general_loaded=general_loaded)
        report = tmp_path / "scores.json"
        assert cli.main(["eval", "scoreboard", str(directory), "--json", str(report)]) == 0
        return report

    return run


def write_team_events(folder, content, *, general_loaded):
    hashes = benchmark.build_hashes(content)
    events = folder / "run/reason8/events"
    events.mkdir(parents=True)
    (folder / "run/infolog.txt").touch()
    records = []
    for team in range(8):
        records.append({"team": team, "kind": "model", "role": "policy", "sha256": "f" * 64})
        records.append(
            {"team": team, "kind": "decision_times", "final": True, "decisions": 1, "max_ms": 8}
        )
        if general_loaded:
            records.append(
                {
                    "team": team,
                    "kind": "general_models",
                    "general_sha256": hashes["general"],
                    "manifest_sha256": hashes["general_manifest"],
                }
            )
    (events / "test_Reason8.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


@pytest.mark.parametrize(
    ("options", "loaded", "played"),
    [
        (
            {"army_control": "general"},
            (True, True),
            {"policy", "general", "general_manifest"},
        ),
        ({"army_control": "barb"}, (False, False), {"policy"}),
        ({}, (True, False), {"policy"}),  # one game did not load the general
    ],
)
def test_the_report_names_only_what_every_game_played(scored, options, loaded, played):
    candidate = json.loads(scored(options=options, loaded=loaded).read_text())["candidate"]
    assert candidate["played"].keys() == played
    assert candidate["sha256"].keys() > played


def test_a_report_promotes_the_general_that_played_and_no_other_bundle(
    scored, tmp_path, monkeypatch
):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path / "data"))
    played = _make_army_general_dir(tmp_path / "played")
    other = _make_army_general_dir(tmp_path / "other", with_retreat=False)
    content = installed()
    files = content["bots"]["Reason8"]["files_sha256"]
    for name in ("general.onnx", "manifest.json"):
        files[f"reason8/army_general/{name}"] = games._sha256(played / name)
    report = scored(options={"army_control": "general"}, loaded=(True,), content=content)

    with pytest.raises(ValueError, match="games did not play this army_general"):
        promote.promote(kind=promote.ARMY_GENERAL_KIND, source=other, benchmark=report)
    promote.promote(kind=promote.ARMY_GENERAL_KIND, source=played, benchmark=report)


def test_latency_uses_decision_counts_and_preserves_missing_quantiles():
    samples = [{"checks": 1, "mean_ms": 4, "max_ms": 4}, {"checks": 3, "mean_ms": 2, "max_ms": 5}]
    assert score.latency(samples) == {"max": 5, "mean": 2.5, "worst_team_p99": None}
