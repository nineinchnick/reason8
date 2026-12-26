"""Balanced benchmark starts and replay scoreboards, without a live engine."""

import json
import shlex
import subprocess
from collections import Counter
from contextlib import nullcontext
from itertools import product
from pathlib import Path

import polars as pl
import pytest

from reason8 import cli
from reason8.bot import provenance
from reason8.bot.game import team_game_script
from reason8.evaluation import benchmark, games
from reason8.evaluation import scoreboard as score
from reason8.game.maps import Layout, SpawnPoint
from reason8.jobs import queue
from tests.evaluation.test_games import install_fake_ai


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
                }
            },
        },
    }


@pytest.fixture
def engine(tmp_path_factory):
    """An engine folder with nothing but the menu of the installed AI's options."""
    folder = tmp_path_factory.mktemp("engine")
    install_fake_ai(folder, "Reason8")
    return str(folder)


def test_dry_run_matches_isolated_queue_and_worker_rechecks_install(
    tmp_path, engine, monkeypatch, capsys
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
        engine,
        "--host",
        "orb",
        "--priority",
        "urgent",
        "--host-data-dir",
        "~/data/bar-resim",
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
    }
    assert len(plan["jobs"]) == len(plan["starts"]) == 4
    assert plan["options"]["general_retreat_cut"] == "0.65"
    assert plan["options"]["team_pings"] == "off"
    root = tmp_path / "jobs"
    root.mkdir()
    (root / "hosts.toml").write_text("[hosts.orb]\n")
    assert cli.main(args) == 0
    assert json.loads((out / benchmark.PLAN).read_text()) == plan
    jobs = queue.JobQueue(root).jobs("queued")
    assert len(jobs) == 4
    with pytest.raises(SystemExit, match="fresh output directory"):
        cli.main(args)
    for i, job in enumerate(jobs):
        assert job.command == shlex.split(plan["jobs"][i])[-1]
        assert job.hosts == ["orb"] and job.priority == "urgent" and not job.gpu
        assert job.threads == 5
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


@pytest.fixture
def local_run(tmp_path, engine, monkeypatch):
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
        command = ["eval", "benchmark", "--data-dir", "bar", "--engine-dir", engine]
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


def test_an_installed_key_a_start_script_cannot_hold_stops_the_plan(local_run, engine, tmp_path):
    menu = Path(engine) / "AI/Skirmish/Reason8/0.1/AIOptions.lua"
    start = "local options = {"
    custom = "{ key = 'custom:key', type = 'list', items = { { key = 'on' } } },"
    text = menu.read_text()
    assert start in text
    menu.write_text(text.replace(start, start + custom))
    with pytest.raises(SystemExit, match="bad AI option custom:key=on"):
        local_run(options=["--ai-option", "custom:key=on", "--dry-run"])
    assert not (tmp_path / "run").exists()


def test_an_option_the_installed_ai_lacks_stops_the_plan(local_run, tmp_path):
    with pytest.raises(SystemExit, match="has no option 'army_model'"):
        local_run(options=["--ai-option", "army_model=on"])
    assert not (tmp_path / "run").exists()


def test_a_value_the_option_does_not_take_stops_the_plan(local_run, tmp_path):
    with pytest.raises(SystemExit, match="one of on, off"):
        local_run(options=["--ai-option", "team_pings=of", "--dry-run"])
    assert not (tmp_path / "run").exists()


def test_an_empty_cut_reaches_the_queued_games(local_run, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(benchmark.add, "resolve_commit", lambda ref: "abcd")
    queued = ["--host", "orb", "--ai-option", "general_retreat_cut="]
    assert local_run(options=[*queued, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["options"]["general_retreat_cut"] == ""
    worker = shlex.split(shlex.split(plan["jobs"][0])[-1])[1:]
    given = []

    def play(spec, **kwargs):
        given.append(kwargs["options"])
        return {"ok": True}

    monkeypatch.setattr(games, "play_game", play)
    assert cli.main(worker) == 0
    assert given == [plan["options"]]
    script = team_game_script(
        map_name="Some Map",
        game="BAR test",
        layout=Layout(1, 1, ((SpawnPoint(id="P1", x=1, z=2, role=None),),)),
        ais=("Reason8", "BARb"),
        sides=("Armada", "Cortex"),
        seed=111,
        frames=900,
        options=given[0],
    )
    assert "army_control=general;" in script
    assert "general_retreat_cut" not in script  # the AI then takes its manifest's cut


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
        {"team": 2, "kind": "general_models", "general_sha256": "1" * 64},
        {"team": 2, "kind": "decision_times", "final": True, "max_ms": 8},
        {"team": 2, "kind": "decision", "outcome": "model_chose", "answer": "armshltx"},
        {"team": 2, "kind": "order", "answer": "armshltx"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    hashes = benchmark.build_hashes(installed())
    builders, orders = score.read_events(tmp_path, {2}, hashes, options={})
    assert builders[0]["mean_ms"] == 5
    assert orders == {"gantry_chosen": 1, "gantry_placed": 1}
    with pytest.raises(ValueError, match="missing policy"):
        score.read_events(tmp_path, {2, 3}, hashes, options={})
    for role in ("policy", "general"):
        with pytest.raises(ValueError, match=f"{role} SHA-256"):
            score.read_events(tmp_path, {2}, {**hashes, role: "wrong"}, options={})


#: What the benchmark planned for an older library with its retreat off: its default cut too.
RETREAT_OFF = {"general_retreat": "off", "general_retreat_cut": "0.80"}


@pytest.mark.parametrize(
    ("planned", "played", "refused"),
    [
        pytest.param({"general_retreat_cut": "0.80"}, 0.8, False, id="the planned cut"),
        pytest.param({"general_retreat_cut": "0.80"}, 0.85, True, id="another cut"),
        pytest.param({"general_retreat_cut": "0.80"}, 0, True, id="no retreat"),
        pytest.param({"general_retreat_cut": ""}, 0.85, False, id="the manifest's cut"),
        pytest.param({}, 0.85, False, id="no plan for the cut"),
        pytest.param(RETREAT_OFF, 0, False, id="an older library with its retreat off"),
        pytest.param(RETREAT_OFF, 0.8, True, id="an older library that did retreat"),
    ],
)
def test_the_general_must_play_the_planned_retreat_cut(tmp_path, planned, played, refused):
    events = tmp_path / "run/reason8/events"
    events.mkdir(parents=True)
    (tmp_path / "run/infolog.txt").touch()
    general = {"kind": "general_models", "general_sha256": "1" * 64, "retreat_cut": played}
    records = [
        {"team": 2, "kind": "model", "role": "policy", "sha256": "f" * 64},
        {"team": 2, **general},
        {"team": 2, "kind": "decision_times", "final": True, "max_ms": 8},
    ]
    (events / "test_Reason8.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    hashes = benchmark.build_hashes(installed())
    outcome = pytest.raises(ValueError, match="retreat cut differs") if refused else nullcontext()
    with outcome:
        score.read_events(tmp_path, {2}, hashes, options=planned)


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
    builders, _ = score.read_events(tmp_path, {2}, hashes, options={"army_control": "barb"})
    assert len(builders) == 1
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


def saved_game(directory, seed, *, content=None):
    identity = {
        **(content or installed()),
        "game": "BAR test",
        "map": "Map",
        "seed": seed,
        "ais": ["Reason8", "BARb"],
        "sides": ["Armada", "Cortex"],
        "options": [{}, {}],
        "settings": {},
        "frames": 18000,
        "full_game": False,
        "deathmode": "neverend",
    }
    folder = directory / str(seed)
    folder.mkdir(parents=True)
    state = {"complete": True, "end_reason": "shutdown", "last_frame": 18000, "winners": []}
    pl.DataFrame([state]).write_parquet(folder / "state.game.parquet")
    result = {
        "ok": True,
        "identity": identity,
        "run": {"exit_code": 0, "timed_out": False, "desyncs": []},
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
            "end_frame": 18000,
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
    assert "incomplete state" in message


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
        score, "read_events", lambda *args, **kwargs: ([{"decisions": 1, "max_ms": 8}], {})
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
    assert scores["candidate"]["pings"] == {"total": 2, "need_help": 2}
    assert scores["candidate"]["periods"]["end"]["commanders"]["Map"] == [1, 2]


def test_latency_uses_decision_counts_and_preserves_missing_quantiles():
    samples = [{"checks": 1, "mean_ms": 4, "max_ms": 4}, {"checks": 3, "mean_ms": 2, "max_ms": 5}]
    assert score.latency(samples) == {"max": 5, "mean": 2.5, "worst_team_p99": None}
