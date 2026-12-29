"""Tests for `reason8 eval diagnose` validation, red flags, coverage, CLI, and rendering."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from reason8 import cli
from reason8.bot import events as bot_events
from reason8.evaluation import diagnose, diagnose_aggregate, diagnose_reference
from tests.evaluation.diagnose_fixtures import (
    FPM,
    ROLE_LOOKUP,
    SYNTHETIC_PKG_BYTES,
    UNIT_DEFS,
    UNIT_META,
    _default_teams,
    _make_game,
    _write_hits,
    _write_resources,
    _write_team_stats,
    _write_unit_damage,
    _write_units,
)


@pytest.fixture(autouse=True)
def _synthetic_game_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg = tmp_path / "_synthetic_bar.sdp"
    pkg.write_bytes(SYNTHETIC_PKG_BYTES)
    monkeypatch.setattr(diagnose.games, "find_game_package", lambda _d, _g: pkg)


def test_validation_rejects_invalid_mismatched_mixed_and_corrupt_inputs(tmp_path: Path) -> None:
    """Reject invalid games, unmatched baseline starts, mixed builds,
    package hash mismatch, truncated gzip logs, NaN/Inf parquet values, empty game table."""
    # 1. Invalid game (ok=False) rejected
    bad_dir = tmp_path / "bad"
    _make_game(bad_dir / "g1", ok=False)
    with pytest.raises(ValueError, match="failed game"):
        diagnose.diagnose_runs(bad_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)

    # 2. Premature shutdown rejected
    premature_dir = tmp_path / "premature"
    _make_game(
        premature_dir / "g1",
        end_frame=10 * FPM,
        cap_frames=45 * FPM,
        winner_ai="draw",
        end_reason="shutdown",
    )
    with pytest.raises(ValueError, match="shutdown at frame"):
        diagnose.diagnose_runs(premature_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)

    # 3. Empty state.game.parquet rejected
    empty_g_dir = tmp_path / "empty_game"
    gd = _make_game(empty_g_dir / "g1")
    pl.DataFrame(
        schema={
            "replay": pl.String,
            "last_frame": pl.Int32,
            "complete": pl.Boolean,
            "end_reason": pl.String,
            "winners": pl.List(pl.Int16),
        }
    ).write_parquet(gd / "state.game.parquet")
    with pytest.raises(ValueError, match="0 rows in the game table"):
        diagnose.diagnose_runs(empty_g_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)

    # 4. Unmatched baseline start rejected
    cand_dir = tmp_path / "cand"
    base_dir = tmp_path / "base"
    _make_game(cand_dir / "g1", seed=1)
    _make_game(base_dir / "g1", seed=2)
    with pytest.raises(ValueError, match="no matching baseline"):
        diagnose.diagnose_runs(
            cand_dir,
            baseline_dir=base_dir,
            unit_meta=UNIT_META,
            role_lookup=ROLE_LOOKUP,
        )

    # 5. Baseline with extra games selects ONLY matching starts!
    _make_game(base_dir / "g2", seed=1)
    matched = diagnose.diagnose_runs(
        cand_dir,
        baseline_dir=base_dir,
        unit_meta=UNIT_META,
        role_lookup=ROLE_LOOKUP,
    )
    assert matched["candidate"]["games"] == 1
    assert matched["baseline"]["games"] == 1

    # 6. Mixed builds within one arm rejected
    mixed_dir = tmp_path / "mixed"
    _make_game(mixed_dir / "g1", seed=1, policy_sha="a" * 64)
    _make_game(mixed_dir / "g2", seed=2, policy_sha="9" * 64)
    with pytest.raises(ValueError, match="mixed builds"):
        diagnose.diagnose_runs(mixed_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)

    # 7. Truncated gzip event log rejected with path
    trunc_dir = tmp_path / "trunc"
    tg = _make_game(trunc_dir / "g1", compress_events=True)
    gz_file = next((tg / "run" / bot_events.DIRECTORY).glob("*.jsonl.gz"))
    gz_file.write_bytes(gz_file.read_bytes()[:20])
    with pytest.raises(ValueError, match="cannot read event file"):
        diagnose.diagnose_runs(trunc_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)

    # 8. NaN / Inf in resources.parquet rejected with file and metric name
    for bad_val in (float("nan"), float("inf")):
        nan_dir = tmp_path / f"nan_{bad_val}"
        ng = _make_game(nan_dir / "g1", end_frame=22 * FPM)
        _write_resources(
            ng, [(20 * FPM, 0, 500.0, 1000.0, bad_val, 8.0, 500.0, 1000.0, 50.0, 40.0)]
        )
        with pytest.raises(ValueError, match="non-finite value"):
            diagnose.diagnose_runs(nan_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)


def test_missing_optional_files_skipped_checks_and_unknown_roles(tmp_path: Path) -> None:
    """Missing hits/units & resources produce coverage/skipped checks rather than fake zeros;
    unknown positions fall back to `unknown` consistently."""
    g1 = _make_game(
        tmp_path / "short" / "g1",
        map_name="Unlisted Custom Map v1.0",
        end_frame=6 * FPM,
        push_cut=None,
    )
    assert not (g1 / "state.hits.parquet").exists()

    rep = diagnose.diagnose_runs(tmp_path / "short", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    assert rep["candidate"]["fights"]["observed_games"] == 0
    assert rep["candidate"]["fights"]["by_domain"]["land"]["engagements_per_game"] is None
    assert "unknown" in rep["candidate"]["roles_by_map"]["ours"]["Unlisted Custom Map v1.0"]
    assert any("Local fight checks skipped" in s for s in rep["skipped_checks"])
    assert any("Build Power / Metal/s check not evaluated" in s for s in rep["skipped_checks"])
    md = diagnose.render_markdown(rep)
    assert "Coverage note:" in md
    assert "Local fight data unavailable" in md
    assert "not evaluated; see notes below" in md
    json.dumps(rep, allow_nan=False)


def test_red_flags_per_seat_commanders_and_milestone_misses() -> None:
    """Per-seat commander normalization and censored milestone misses."""

    def healthy_run(label: str) -> dict[str, Any]:
        return {
            "label": label,
            "games": 10,
            "opponent": "Stock BARb",
            "maps": {"All That Glitters v2.2.3": 10},
            "factions": {"Armada": 10},
            "max_duration_min": 40.0,
            "coverage": {
                "games_total": 10,
                "reached_10m": 10,
                "reached_20m": 10,
                "reached_30m": 10,
                "team_stats_games": 10,
                "resources_games": 10,
                "bp_per_metal_s_20m_games": 10,
                "bp_per_metal_s_30m_games": 10,
                "fights_games": 10,
                "unit_damage_games": 10,
                "general_push_games": 10,
            },
            "match_results": {},
            "standing_metal_k": {
                "ours": {
                    "10": {"fighting_army_k": 18.0},
                    "20": {"fighting_army_k": 50.0},
                    "30": {"fighting_army_k": 110.0},
                },
                "opponent": {},
            },
            "economy_and_factories": {
                "ours": {
                    "metal_stall_10_20m_pct": 15.0,
                    "build_power_per_metal_s_20m": 60.0,
                    "build_power_per_metal_s_30m": 65.0,
                    "empty_factory_pct": {
                        "T1": {"0-10": 15.0, "10-20": 18.0, "20+": 22.0},
                        "T2+": {"10-20": 10.0, "20-30": 12.0, "30+": 14.0},
                    },
                    "empty_t2plus_20_30m_pre_gantry_pct": 12.0,
                },
                "opponent": {},
            },
            "milestones_min": {
                "ours": {
                    "first_t2_fac": {
                        "p50": 6.0,
                        "eligible": 10,
                        "eligible_reached": 10,
                        "eligible_missed": 0,
                        "eligible_reached_pct": 100.0,
                        "censored_p50_frames": 6 * FPM,
                    },
                    "first_t2_mex": {
                        "p50": 8.5,
                        "eligible": 10,
                        "eligible_reached": 10,
                        "eligible_missed": 0,
                        "eligible_reached_pct": 100.0,
                        "censored_p50_frames": int(8.5 * FPM),
                    },
                    "first_fus": {"p50": 14.0, "reached_pct": 100.0},
                    "first_afus": {
                        "p50": 22.0,
                        "eligible": 10,
                        "eligible_reached": 8,
                        "eligible_missed": 2,
                        "eligible_reached_pct": 80.0,
                        "censored_p50_frames": 22 * FPM,
                    },
                    "first_gantry_fin": {
                        "p50": 26.0,
                        "eligible": 10,
                        "eligible_reached": 6,
                        "eligible_missed": 4,
                        "eligible_reached_pct": 60.0,
                        "censored_p50_frames": 26 * FPM,
                    },
                },
                "opponent": {},
                "push_telemetry_games": 10,
            },
            "roles_by_map": {
                "ours": {
                    "All That Glitters v2.2.3": {
                        "front": {
                            "seats_per_game": 6.0,
                            "fighting_army_20m_k": 35.0,
                            "empty_t2plus_factory_pct": 12.0,
                            "t2plus_standing_min_per_game": 20.0,
                            "commanders_lost_per_game": 2.4,
                            "commanders_lost_per_seat_per_game": 0.40,
                        },
                    }
                },
                "opponent": {},
            },
            "fights": {
                "total_games": 10,
                "observed_games": 10,
                "total_episodes": 100,
                "by_bucket": {
                    f"{d}:{e}": {
                        "label": lbl,
                        "count": 10,
                        "arrival_observed_count": 10,
                        "local_exchange_pct": 52.0,
                        "net_local_army_change_30s_metal": 80.0,
                    }
                    for d, e, lbl in diagnose.FIGHT_BUCKETS
                },
                "by_domain": {
                    d: {"count": 20, "local_exchange_pct": 52.0} for d in diagnose.FIGHT_DOMAINS
                },
            },
        }

    base = healthy_run("Baseline")
    cand = healthy_run("Candidate")
    # 6-seat front losing 2.4 coms/game = 0.40/seat -> healthy (no false alarm!)
    assert diagnose.evaluate_checks(cand, base)[0] == []

    # Mixed / unknown domain poor exchange must NOT trigger land/air/sea domain alerts
    cand["fights"]["by_domain"]["mixed"]["local_exchange_pct"] = 10.0
    cand["fights"]["by_bucket"]["unknown:raid"]["net_local_army_change_30s_metal"] = -500.0
    assert diagnose.evaluate_checks(cand, base)[0] == []

    for metric, ceiling in (
        ("build_power_per_metal_s_20m", 70.0),
        ("build_power_per_metal_s_30m", 75.0),
    ):
        crowded = healthy_run("Too many builders")
        economy = crowded["economy_and_factories"]["ours"]
        economy[metric] = ceiling
        assert diagnose.evaluate_checks(crowded, base)[0] == []
        economy[metric] = math.nextafter(ceiling, math.inf)
        assert [flag.metric for flag in diagnose.evaluate_checks(crowded, base)[0]] == [metric]

    # 6/10 eligible games missing T2 fac (even if 4 reached at 6m!) MUST trigger T2 alert!
    broken = healthy_run("Broken")
    broken["milestones_min"]["ours"]["first_t2_fac"].update(
        {
            "eligible": 10,
            "eligible_reached": 4,
            "eligible_missed": 6,
            "eligible_reached_pct": 40.0,
            "censored_p50_frames": None,
        }
    )
    broken["roles_by_map"]["ours"]["All That Glitters v2.2.3"]["front"][
        "commanders_lost_per_seat_per_game"
    ] = 0.80
    metrics = {f.metric for f in diagnose.evaluate_checks(broken, base)[0]}
    assert "first_t2_fac" in metrics
    assert "seat_commanders_lost:All That Glitters v2.2.3:front" in metrics


def test_cli_real_unit_defs_package_hash_and_markdown_pipe_escaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise real `build_unit_meta` + package SHA verification through CLI,
    and verify pipe/newline escaping in Markdown tables."""
    pkg_file = tmp_path / "bar" / "packages" / "synthetic.sdp"
    pkg_file.parent.mkdir(parents=True)
    pkg_file.write_bytes(b"synthetic BAR game package")
    pkg_sha = hashlib.sha256(pkg_file.read_bytes()).hexdigest()

    _make_game(tmp_path / "cand" / "g1", end_frame=12 * FPM, game_pkg_sha=pkg_sha)
    _make_game(tmp_path / "base" / "g1", end_frame=12 * FPM, winner_ai="BARb", game_pkg_sha=pkg_sha)

    monkeypatch.setattr(diagnose.games, "find_game_package", lambda _d, _g: pkg_file)
    monkeypatch.setattr(diagnose, "evaluation_unit_defs", lambda _d, _g: UNIT_DEFS)
    monkeypatch.setattr(diagnose, "load_role_lookup", lambda _d=None: ROLE_LOOKUP)

    json_file = tmp_path / "out.json"
    code = cli.main(
        [
            "eval",
            "diagnose",
            str(tmp_path / "cand"),
            "--baseline",
            str(tmp_path / "base"),
            "--data-dir",
            str(tmp_path / "bar"),
            "--candidate-label",
            "Candidate | experimental\nv2",
            "--baseline-label",
            "Baseline | v1",
            "--json",
            str(json_file),
        ]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert "Candidate \\| experimental v2" in stdout
    assert "Baseline \\| v1" in stdout
    assert "Commander & Utility (k)" in stdout
    assert "team-sides" in stdout
    assert "energy cost / 60" in stdout

    # Corrupt package file -> CLI must fail with exit code 1!
    pkg_file.write_bytes(b"tampered package")
    bad_code = cli.main(
        [
            "eval",
            "diagnose",
            str(tmp_path / "cand"),
            "--data-dir",
            str(tmp_path / "bar"),
        ]
    )
    assert bad_code == 1
    assert "installed game package differs" in capsys.readouterr().err


def test_human_reference_json_reproducible_provenance_and_no_issue_refs() -> None:
    """Verify complete provenance, replay list, SQL hash, verified 30-frame resource
    cadence, and zero `#` characters."""
    raw = diagnose.HUMAN_REFERENCE_PATH.read_text(encoding="utf-8")
    assert "#" not in raw
    ref = diagnose.load_human_reference()
    prov = ref["provenance"]
    assert prov["calculation_version"] == diagnose.CALCULATION_VERSION
    assert prov["games"] == 60
    assert prov["sides"] == 120
    assert sum(prov["maps"].values()) == 60
    assert len(prov["replay_ids"]) == 60
    assert (
        prov["replays_sha256"]
        == hashlib.sha256("\n".join(sorted(prov["replay_ids"])).encode("utf-8")).hexdigest()
    )
    assert prov["resource_cadence_frames"] == 30
    assert prov["sql_queries"] == list(diagnose.HUMAN_REFERENCE_SQL_FILES)
    expected_digest = hashlib.sha256()
    for name in prov["sql_queries"]:
        sql_path = (
            diagnose.OWNERSHIP_SQL
            if name == diagnose.OWNERSHIP_SQL.name
            else diagnose.SQL_DIR / name
        )
        expected_digest.update(name.encode("utf-8"))
        expected_digest.update(b"\0")
        expected_digest.update(sql_path.read_bytes())
        expected_digest.update(b"\0")
    assert prov["sql_sha256"] == expected_digest.hexdigest()
    assert prov["sql_sha256"] == diagnose.sql_files_sha256(prov["sql_queries"])
    assert "fighting_units" in prov
    assert "commander_losses_predicate" in prov
    assert "selection_method" in prov
    assert "healthy_bands" not in ref
    assert isinstance(ref["economy_and_factories"]["empty_t2plus_20_30m_pre_gantry_pct"], float)


def test_explicit_role_preserved_and_malformed_cli_inputs_handled(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Explicit result role preserved; malformed JSON and null team IDs
    return clean exit code 1 without uncaught tracebacks."""
    teams = _default_teams()
    teams[0]["role"] = "custom_flex"
    _make_game(
        tmp_path / "explicit" / "g1",
        map_name="Unlisted Custom Map v1.0",
        teams=teams,
    )
    rep = diagnose.diagnose_runs(
        tmp_path / "explicit",
        unit_meta=UNIT_META,
        role_lookup=ROLE_LOOKUP,
    )
    roles = rep["candidate"]["roles_by_map"]["ours"]["Unlisted Custom Map v1.0"]
    assert "custom_flex" in roles
    assert "unknown" in roles

    # Malformed result.json shape (list instead of object) -> CLI returns 1 cleanly
    bad_json = tmp_path / "bad_json" / "g1"
    bad_json.mkdir(parents=True)
    (bad_json / "result.json").write_text("[1, 2, 3]", encoding="utf-8")
    assert cli.main(["eval", "diagnose", str(tmp_path / "bad_json")]) == 1
    assert capsys.readouterr().err.strip()

    # Null team ID in result.json -> CLI returns 1 cleanly
    null_team = tmp_path / "null_team" / "g1"
    _make_game(null_team)
    data = json.loads((null_team / "result.json").read_text(encoding="utf-8"))
    data["teams"][0]["team"] = None
    (null_team / "result.json").write_text(json.dumps(data), encoding="utf-8")
    assert cli.main(["eval", "diagnose", str(tmp_path / "null_team")]) == 1
    assert capsys.readouterr().err.strip()


def test_censored_median_odd_and_even_eligible(tmp_path: Path) -> None:
    """Odd eligible populations inspect only the exact median index (no inf interpolation);
    even eligible populations return None when half or more missed."""
    assert diagnose_aggregate.censored_median_frames([6 * FPM, 7 * FPM], 1) == 7.0 * FPM
    assert diagnose_aggregate.censored_median_frames([6 * FPM, 7 * FPM], 2) is None
    assert diagnose_aggregate.censored_median_frames([6 * FPM, 7 * FPM, 8 * FPM], 1) == 7.5 * FPM
    assert diagnose_aggregate.censored_median_frames([6 * FPM], 2) is None
    assert diagnose_aggregate.censored_median_frames([], 0) is None

    # End-to-end 3-game check: 2 reach T2 fac at 6m and 7m, 1 misses -> censored median 7.0m (<= 8m)
    for seed, fin_min in ((1, 6), (2, 7), (3, None)):
        ev = []
        if fin_min is not None:
            ev = [
                (fin_min * FPM - 60, "created", 1, "armalab", 6, 100, 100, None, -1, False),
                (fin_min * FPM, "finished", 1, "armalab", 6, 100, 100, None, -1, False),
            ]
        _make_game(tmp_path / "run" / f"g{seed}", seed=seed, end_frame=10 * FPM, events=ev)

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    t2 = rep["candidate"]["milestones_min"]["ours"]["first_t2_fac"]
    assert t2["eligible"] == 3
    assert t2["eligible_missed"] == 1
    assert t2["censored_p50_min"] == 7.0
    assert "first_t2_fac" not in {f["metric"] for f in rep["red_flags"]}


def test_missing_or_empty_game_package_sha256_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing or empty game_package_sha256 never bypasses package verification."""
    pkg_file = tmp_path / "bar" / "packages" / "synthetic.sdp"
    pkg_file.parent.mkdir(parents=True)
    pkg_file.write_bytes(b"synthetic package")
    monkeypatch.setattr(diagnose.games, "find_game_package", lambda _d, _g: pkg_file)
    monkeypatch.setattr(diagnose, "evaluation_unit_defs", lambda _d, _g: UNIT_DEFS)
    monkeypatch.setattr(diagnose, "load_role_lookup", lambda _d=None: ROLE_LOOKUP)

    for bad_sha in (None, ""):
        with pytest.raises(ValueError, match="game_package_sha256"):
            diagnose.verify_game_package(
                tmp_path / "bar", {"game": "Synthetic BAR", "game_package_sha256": bad_sha}
            )

        run_dir = tmp_path / f"run_{bad_sha!r}"
        g = _make_game(run_dir / "g1")
        data = json.loads((g / "result.json").read_text(encoding="utf-8"))
        data["identity"]["game_package_sha256"] = bad_sha
        (g / "result.json").write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="game_package_sha256"):
            diagnose.diagnose_runs(run_dir, data_dir=tmp_path / "bar")


def test_strict_ok_bool_and_ally_team_bounds(tmp_path: Path) -> None:
    """Reject non-boolean truthy ok values (e.g. 'false', 1) and out-of-range ally_team (-1, 2)."""
    for bad_ok in ("false", 1):
        run_dir = tmp_path / f"ok_{bad_ok}"
        g = _make_game(run_dir / "g1")
        data = json.loads((g / "result.json").read_text(encoding="utf-8"))
        data["ok"] = bad_ok
        (g / "result.json").write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="failed game"):
            diagnose.diagnose_runs(run_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)

    for bad_ally, expected_match in ((-1, "invalid ally_team"), (2, "list index out of range")):
        run_dir = tmp_path / f"ally_{bad_ally}"
        g = _make_game(run_dir / "g1")
        data = json.loads((g / "result.json").read_text(encoding="utf-8"))
        # Team 8 is BARb (ally_team=1); setting ally_team=-1 indexes ais[-1]=='BARb' in Python!
        data["teams"][8]["ally_team"] = bad_ally
        (g / "result.json").write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match=expected_match):
            diagnose.diagnose_runs(run_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)


def test_event_files_prefer_plain_over_gzipped_copy(tmp_path: Path) -> None:
    """When both .jsonl and .jsonl.gz exist for the same game, only the plain file is read."""
    plain_push = [
        bot_events.make(
            "general_decision",
            frame=16 * FPM,
            team=0,
            ai=0,
            moment=16 * FPM,
            tick=True,
            push_chance=0.9,
            push_last=-1,
            push_target=10,
            push_x=1000.0,
            push_z=1000.0,
        ),
        bot_events.make("general_times", frame=20 * FPM, team=0, ai=0, decisions=1),
    ]
    g = _make_game(
        tmp_path / "run" / "g1",
        end_frame=20 * FPM,
        extra_bot_events=plain_push,
    )
    ev_dir = g / "run" / bot_events.DIRECTORY
    plain = ev_dir / "synthetic_Reason8.jsonl"
    # Create a matching .jsonl.gz copy with an earlier push tick (5m) that MUST be ignored!
    gz_content = plain.read_text(encoding="utf-8").replace(str(16 * FPM), str(5 * FPM))
    (ev_dir / "synthetic_Reason8.jsonl.gz").write_bytes(gzip.compress(gz_content.encode("utf-8")))

    assert diagnose._event_files(g) == [plain]
    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    assert rep["candidate"]["milestones_min"]["ours"]["first_push"]["p50"] == 16.0


def test_push_target_bounds_and_corrupt_telemetry_distinguished_from_no_push(
    tmp_path: Path,
) -> None:
    """Reject out-of-range push targets (-2, 144) and mismatched general_times counts as
    corrupt telemetry rather than pushes or verified absence of pushes."""
    # Valid no-push game
    _make_game(tmp_path / "valid_none" / "g1", end_frame=20 * FPM)
    rep_none = diagnose.diagnose_runs(
        tmp_path / "valid_none",
        unit_meta=UNIT_META,
        role_lookup=ROLE_LOOKUP,
    )
    assert rep_none["candidate"]["coverage"]["general_push_games"] == 1
    assert rep_none["candidate"]["coverage"]["general_push_corrupt_games"] == 0
    assert rep_none["candidate"]["milestones_min"]["ours"]["first_push"]["total"] == 1
    assert rep_none["candidate"]["milestones_min"]["ours"]["first_push"]["reached"] == 0
    assert rep_none["candidate"]["milestones_min"]["ours"]["first_push"]["reached_pct"] == 0.0

    # Corrupt cases: target=-2, target=144 (CELLS), and mismatched general_times count
    corrupt_cases = {
        "neg2": [
            bot_events.make(
                "general_decision",
                frame=10 * FPM,
                team=0,
                ai=0,
                moment=10 * FPM,
                tick=True,
                push_chance=0.9,
                push_last=-1,
                push_target=-2,
                push_x=500.0,
                push_z=500.0,
            ),
            bot_events.make("general_times", frame=20 * FPM, team=0, ai=0, decisions=1),
        ],
        "oob144": [
            bot_events.make(
                "general_decision",
                frame=10 * FPM,
                team=0,
                ai=0,
                moment=10 * FPM,
                tick=True,
                push_chance=0.9,
                push_last=-1,
                push_target=144,
                push_x=500.0,
                push_z=500.0,
            ),
            bot_events.make("general_times", frame=20 * FPM, team=0, ai=0, decisions=1),
        ],
        "count_mismatch": [
            bot_events.make(
                "general_decision",
                frame=10 * FPM,
                team=0,
                ai=0,
                moment=10 * FPM,
                tick=True,
                push_chance=0.2,
                push_last=-1,
                push_target=-1,
            ),
            bot_events.make("general_times", frame=20 * FPM, team=0, ai=0, decisions=5),
        ],
    }
    for name, extra in corrupt_cases.items():
        run_dir = tmp_path / name
        _make_game(run_dir / "g1", end_frame=20 * FPM, extra_bot_events=extra)
        rep = diagnose.diagnose_runs(run_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
        assert rep["candidate"]["coverage"]["general_push_games"] == 0
        assert rep["candidate"]["coverage"]["general_push_corrupt_games"] == 1
        assert rep["candidate"]["milestones_min"]["ours"]["first_push"]["total"] == 0
        assert rep["candidate"]["milestones_min"]["ours"]["first_push"]["reached_pct"] is None
        assert any(
            "corrupt or incomplete general decision logs" in s for s in rep["skipped_checks"]
        )


def test_partial_coverage_surfaced_in_json_and_markdown(tmp_path: Path) -> None:
    """When optional telemetry is present in only a subset of eligible games, partial coverage
    is surfaced in JSON (`partial_coverage` and `skipped_checks`) and Markdown."""
    g1 = _make_game(tmp_path / "run" / "g1", seed=1, end_frame=22 * FPM)
    g2 = _make_game(tmp_path / "run" / "g2", seed=2, end_frame=22 * FPM)
    # Only g1 has resources, team_stats, and unit_damage; both have hits + units
    _write_resources(
        g1,
        [
            (12 * FPM, 0, 500.0, 1000.0, 10.0, 8.0, 500.0, 1000.0, 50.0, 40.0),
            (20 * FPM, 0, 500.0, 1000.0, 10.0, 8.0, 500.0, 1000.0, 50.0, 40.0),
        ],
    )
    _write_team_stats(
        g1,
        [
            (20 * FPM, 0, 50000.0, 49000.0, 500.0),
            (22 * FPM, 0, 60000.0, 58000.0, 600.0),
        ],
    )
    for g in (g1, g2):
        _write_hits(g, [(6000, 1, "armcom", 0, 100, 100, 8, "armpw", 10.0, False)])
        _write_units(g, [(5950, 1, "armcom", 0, 100, 100, 100)])
    _write_unit_damage(g1, [(6030, 1, "armcom", 0, 90, "armpw", 8, 1, 10.0, 0.0)])

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    partial_metrics = {
        (p["arm"], p["metric"]): (p["observed"], p["eligible"]) for p in rep["partial_coverage"]
    }
    assert partial_metrics[("candidate", "resources_games")] == (1, 2)
    assert partial_metrics[("candidate", "team_stats_games")] == (1, 2)
    assert partial_metrics[("candidate", "unit_damage_games")] == (1, 2)
    assert partial_metrics[("candidate", "bp_per_metal_s_20m_games")] == (1, 2)
    assert partial_metrics[("candidate", "metal_produced_20m_games")] == (1, 2)
    md = diagnose.render_markdown(rep)
    assert "Coverage note:" in md
    assert "Resource tables present in 1/2 games" in md
    assert "Cumulative metal stats observed in 1/2 games" in md
    assert "Fight damage domains from state.unit_damage.parquet available in 1/2" in md


def test_malformed_nested_result_json_caught_by_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Malformed nested mappings (`options[side]=null`, `files_sha256=null`) raise path-specific
    ValueError and return clean CLI exit code 1."""
    # 1. options[reason8_side] = null
    opt_dir = tmp_path / "null_opt"
    g1 = _make_game(opt_dir / "g1")
    data1 = json.loads((g1 / "result.json").read_text(encoding="utf-8"))
    data1["identity"]["options"][0] = None
    (g1 / "result.json").write_text(json.dumps(data1), encoding="utf-8")
    with pytest.raises(ValueError, match="result.json.*options"):
        diagnose.diagnose_runs(opt_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    assert cli.main(["eval", "diagnose", str(opt_dir)]) == 1
    assert "options" in capsys.readouterr().err

    # 2. bots.Reason8.files_sha256 = null
    sha_dir = tmp_path / "null_sha"
    g2 = _make_game(sha_dir / "g1")
    data2 = json.loads((g2 / "result.json").read_text(encoding="utf-8"))
    data2["identity"]["bots"]["Reason8"]["files_sha256"] = None
    (g2 / "result.json").write_text(json.dumps(data2), encoding="utf-8")
    with pytest.raises(ValueError, match="result.json.*files_sha256"):
        diagnose.diagnose_runs(sha_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    assert cli.main(["eval", "diagnose", str(sha_dir)]) == 1
    assert "files_sha256" in capsys.readouterr().err


def test_relative_baseline_alerts_use_matched_checkpoint_intersection(tmp_path: Path) -> None:
    """Relative baseline checkpoint regression alerts compare ONLY matched starts where both
    arms reached the checkpoint, while preserving independent means for descriptive reporting."""

    # 1000 armpw = 50k metal; 2000 armpw = 100k metal (use armshltx? No, armpt = 200m fighter!)
    # 250 armpt = 50k metal; 500 armpt = 100k metal.
    def make_army_events(count: int) -> list[tuple[Any, ...]]:
        ev = []
        for idx in range(1, count + 1):
            ev.append((0, "created", idx, "armpt", 0, 100, 100, None, -1, False))
            ev.append((10, "finished", idx, "armpt", 0, 100, 100, None, -1, False))
        return ev

    # Start 1: Candidate ends at 18m (win!), Baseline plays to 22m with 100k army.
    # Start 2: Both play to 22m with identical 50k army.
    _make_game(tmp_path / "cand" / "g1", seed=1, end_frame=18 * FPM, events=make_army_events(250))
    _make_game(tmp_path / "cand" / "g2", seed=2, end_frame=22 * FPM, events=make_army_events(250))
    _make_game(tmp_path / "base" / "g1", seed=1, end_frame=22 * FPM, events=make_army_events(500))
    _make_game(tmp_path / "base" / "g2", seed=2, end_frame=22 * FPM, events=make_army_events(250))

    rep = diagnose.diagnose_runs(
        tmp_path / "cand",
        baseline_dir=tmp_path / "base",
        unit_meta=UNIT_META,
        role_lookup=ROLE_LOOKUP,
    )
    # Descriptive means: Candidate 50.0k (1 game) vs Baseline 75.0k (2 games -> would look -33%!)
    assert rep["candidate"]["standing_metal_k"]["ours"]["20"]["fighting_army_k"] == 50.0
    assert rep["baseline"]["standing_metal_k"]["ours"]["20"]["fighting_army_k"] == 75.0
    # Matched intersection (Start 2 only): 50.0k vs 50.0k -> NO 20:00 army starvation flag!
    matched_20 = rep["matched_comparisons"]["standing"]["20"]
    assert matched_20["matched_games"] == 1
    assert matched_20["candidate_fighting_army_k"] == 50.0
    assert matched_20["baseline_fighting_army_k"] == 50.0
    flag_metrics = {f["metric"] for f in rep["red_flags"]}
    assert "fighting_army_20m_k" not in flag_metrics
    assert "seat_army_20m:All That Glitters v2.2.3:front" not in flag_metrics

    # Reverse: Baseline ends Start 1 at 18m while Candidate reaches 22m -> partial matched coverage!
    _make_game(tmp_path / "cand2" / "g1", seed=1, end_frame=22 * FPM, events=make_army_events(250))
    _make_game(tmp_path / "cand2" / "g2", seed=2, end_frame=22 * FPM, events=make_army_events(250))
    _make_game(tmp_path / "base2" / "g1", seed=1, end_frame=18 * FPM, events=make_army_events(250))
    _make_game(tmp_path / "base2" / "g2", seed=2, end_frame=22 * FPM, events=make_army_events(500))
    rep2 = diagnose.diagnose_runs(
        tmp_path / "cand2",
        baseline_dir=tmp_path / "base2",
        unit_meta=UNIT_META,
        role_lookup=ROLE_LOOKUP,
    )
    assert rep2["matched_comparisons"]["standing"]["20"]["matched_games"] == 1
    assert any(
        "1/2 matched starts where both arms reached 20:00" in s for s in rep2["skipped_checks"]
    )
    assert "fighting_army_20m_k" in {f["metric"] for f in rep2["red_flags"]}


def test_commander_loss_calibrated_against_human_and_baseline() -> None:
    """The REAL unmodified human_reference.json passes every standalone macro, economy,
    milestone, and role check (fight checks are skipped because human_reference.json has no
    fight section), while excessive combat commander losses (> min(0.85, max(0.50,
    1.25x human))) or baseline spikes (+0.35) alert."""
    ref = diagnose.load_human_reference()
    human_standing = ref["standing_metal_k"]
    human_eco = ref["economy_and_factories"]
    human_ms = ref["milestones_min"]
    human_roles = ref["roles_by_map"]

    def build_real_human_candidate(use_p25_army: bool = False) -> dict[str, Any]:
        army_key = "p25" if use_p25_army else "mean"
        return {
            "games": 60,
            "standing_metal_k": {
                "ours": {
                    "10": {"fighting_army_k": human_standing["10"]["fighting_army"][army_key]},
                    "20": {"fighting_army_k": human_standing["20"]["fighting_army"][army_key]},
                    "30": {"fighting_army_k": human_standing["30"]["fighting_army"][army_key]},
                }
            },
            "economy_and_factories": {
                "ours": {
                    "metal_stall_10_20m_pct": human_eco["metal_stall_10_20m_pct"],
                    "build_power_per_metal_s_20m": human_eco["build_power_per_metal_s_20m"]["mean"],
                    "build_power_per_metal_s_30m": human_eco["build_power_per_metal_s_30m"]["mean"],
                    "empty_factory_pct": human_eco["empty_factory_pct"],
                    "empty_t2plus_20_30m_pre_gantry_pct": human_eco[
                        "empty_t2plus_20_30m_pre_gantry_pct"
                    ],
                }
            },
            "milestones_min": {
                "ours": {
                    key: {
                        "p50": human_ms[key]["p50"],
                        "eligible": human_ms[key]["total_sides"],
                        "eligible_reached": human_ms[key]["reached_sides"],
                        "eligible_missed": (
                            human_ms[key]["total_sides"] - human_ms[key]["reached_sides"]
                        ),
                        "censored_p50_frames": int(human_ms[key]["p50"] * FPM),
                    }
                    for key in ("first_t2_fac", "first_t2_mex", "first_afus", "first_gantry_fin")
                }
            },
            "roles_by_map": {
                "ours": {
                    m: {
                        r: {
                            "fighting_army_20m_k": d["fighting_army_20m_k"],
                            "empty_t2plus_factory_pct": d["empty_t2plus_factory_pct"],
                            "t2plus_standing_min_per_game": 20.0,
                            "commanders_lost_per_seat_per_game": d[
                                "commanders_lost_per_seat_per_game"
                            ],
                        }
                        for r, d in rmap.items()
                    }
                    for m, rmap in human_roles.items()
                }
            },
            "fights": {"observed_games": 0},
        }

    # REAL unmodified human_reference.json (both mean and P25 army, real idle %s, real com rates)
    # must pass every standalone macro/economy/milestone/role check (fight checks not_evaluated).
    for use_p25 in (False, True):
        flags_human, outcomes_human = diagnose.evaluate_checks(
            build_real_human_candidate(use_p25), None, human_reference=ref
        )
        assert flags_human == []
        for outcome in outcomes_human:
            if outcome.category == "fight_collapse":
                assert outcome.status == "not_evaluated"
            else:
                assert outcome.status == "passed"

    def wrap_roles(roles_by_map: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
        return {
            "games": 20,
            "standing_metal_k": {"ours": {}},
            "economy_and_factories": {
                "ours": {
                    "empty_factory_pct": {"T1": {}, "T2+": {}},
                    "empty_t2plus_20_30m_pre_gantry_pct": None,
                }
            },
            "milestones_min": {"ours": {}},
            "roles_by_map": {"ours": roles_by_map},
            "fights": {"observed_games": 0},
        }

    # Standalone spike above max(0.50, 1.25 * 0.25) = 0.50 on Rosetta air -> flags without cap note!
    spike_roles = {
        "Rosetta 1.4.4": {
            "air": {
                "fighting_army_20m_k": 10.0,
                "empty_t2plus_factory_pct": 10.0,
                "t2plus_standing_min_per_game": 10.0,
                "commanders_lost_per_seat_per_game": 0.55,
            }
        }
    }
    flags_spike = diagnose.evaluate_checks(wrap_roles(spike_roles), None, human_reference=ref)[0]
    assert {f.metric for f in flags_spike} == {"seat_commanders_lost:Rosetta 1.4.4:air"}
    assert "capped at 0.85" not in flags_spike[0].message

    # Front ceiling is capped at 0.85 (min(0.85, 1.25 * 0.72 = 0.90) = 0.85): 0.86 flags WITH cap!
    front_cap = {
        "Rosetta 1.4.4": {
            "front": {
                "fighting_army_20m_k": 30.0,
                "empty_t2plus_factory_pct": 10.0,
                "t2plus_standing_min_per_game": 10.0,
                "commanders_lost_per_seat_per_game": 0.86,
            }
        }
    }
    flags_cap = diagnose.evaluate_checks(wrap_roles(front_cap), None, human_reference=ref)[0]
    assert {f.metric for f in flags_cap} == {"seat_commanders_lost:Rosetta 1.4.4:front"}
    assert "capped at 0.85" in flags_cap[0].message

    # Baseline delta spike: 0.70 on Rosetta front (< 0.85 cap, but > baseline 0.22 + 0.35!)
    cand_front = {
        "Rosetta 1.4.4": {
            "front": {
                "fighting_army_20m_k": 30.0,
                "empty_t2plus_factory_pct": 10.0,
                "t2plus_standing_min_per_game": 10.0,
                "commanders_lost_per_seat_per_game": 0.70,
            }
        }
    }
    base_front = {
        "Rosetta 1.4.4": {
            "front": {
                "fighting_army_20m_k": 30.0,
                "empty_t2plus_factory_pct": 10.0,
                "t2plus_standing_min_per_game": 10.0,
                "commanders_lost_per_seat_per_game": 0.22,
            }
        }
    }
    assert diagnose.evaluate_checks(wrap_roles(cand_front), None, human_reference=ref)[0] == []
    flags_vs_base = diagnose.evaluate_checks(
        wrap_roles(cand_front), wrap_roles(base_front), human_reference=ref
    )[0]
    assert {f.metric for f in flags_vs_base} == {"seat_commanders_lost:Rosetta 1.4.4:front"}


def test_red_flags_compare_unrounded_floats(tmp_path: Path) -> None:
    """Red-flag thresholds compare raw unrounded floats (e.g. 40.04% > 40%, 9.97k < 10k)
    even when display rounding produces the exact boundary value (40.0%, 10.0k)."""
    # T2 factory stands 10m..20m (18000 frames), busy 10792 frames -> 7208/18000 = 40.0444% empty
    # (rounds to 40.0% in JSON, yet exceeds 40.0% unrounded!)
    # Standing army at 10m: 199 armpw (50m each = 9950m) + 1 armflea (21m) = 9.971k
    # (rounds to 10.0k in JSON, yet is below 10.0k floor unrounded!)
    events = [
        (10 * FPM, "created", 1, "armalab", 6, 100, 100, None, -1, False),
        (10 * FPM, "finished", 1, "armalab", 6, 100, 100, None, -1, False),
        (10 * FPM, "created", 2, "armpw", 6, 100, 100, 1, -1, False),
        (10 * FPM + 10792, "finished", 2, "armpw", 6, 100, 100, 1, -1, False),
    ]
    for idx in range(10, 10 + 199):
        events.append((0, "created", idx, "armpw", 0, 100, 100, None, -1, False))
        events.append((10, "finished", idx, "armpw", 0, 100, 100, None, -1, False))
    events.append((0, "created", 999, "armflea", 0, 100, 100, None, -1, False))
    events.append((10, "finished", 999, "armflea", 0, 100, 100, None, -1, False))

    _make_game(tmp_path / "run" / "g1", end_frame=20 * FPM, events=events)
    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    assert (
        rep["candidate"]["economy_and_factories"]["ours"]["empty_factory_pct"]["T2+"]["10-20"]
        == 40.0
    )
    assert rep["candidate"]["standing_metal_k"]["ours"]["10"]["fighting_army_k"] == 10.0
    metrics = {f["metric"] for f in rep["red_flags"]}
    assert "empty_t2plus_10_20m_pct" in metrics
    assert "fighting_army_10m_k" in metrics


def test_programmatic_unit_meta_still_verifies_game_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Passing prebuilt `unit_meta` to `diagnose_runs` still unconditionally verifies
    `game_package_sha256` against `data_dir` (and default data dir), and malformed digests
    are always rejected."""
    pkg_file = tmp_path / "bar" / "packages" / "synthetic.sdp"
    pkg_file.parent.mkdir(parents=True)
    pkg_file.write_bytes(b"real package bytes")
    pkg_sha = hashlib.sha256(pkg_file.read_bytes()).hexdigest()

    run_dir = tmp_path / "run"
    _make_game(run_dir / "g1", end_frame=12 * FPM, game_pkg_sha=pkg_sha)

    monkeypatch.setattr(diagnose.games, "find_game_package", lambda _d, _g: pkg_file)
    monkeypatch.setattr(diagnose.paths, "data_dir", lambda: tmp_path)

    # Matching package succeeds with explicit data_dir AND with default data_dir
    rep = diagnose.diagnose_runs(
        run_dir, data_dir=tmp_path / "bar", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP
    )
    assert rep["candidate"]["games"] == 1
    rep_default = diagnose.diagnose_runs(run_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    assert rep_default["candidate"]["games"] == 1

    # Tampered package fails even when programmatic caller supplies `unit_meta`
    pkg_file.write_bytes(b"tampered package bytes")
    with pytest.raises(ValueError, match="installed game package differs"):
        diagnose.diagnose_runs(
            run_dir, data_dir=tmp_path / "bar", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP
        )
    with pytest.raises(ValueError, match="installed game package differs"):
        diagnose.diagnose_runs(run_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)

    # Malformed non-hex digest is rejected before package lookup
    bad_dir = tmp_path / "bad_digest"
    g_bad = _make_game(bad_dir / "g1", end_frame=12 * FPM, game_pkg_sha="not-a-sha256")
    assert g_bad.is_dir()
    with pytest.raises(ValueError, match="game_package_sha256"):
        diagnose.diagnose_runs(bad_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)


def test_incomplete_push_decisions_classified_as_corrupt(tmp_path: Path) -> None:
    """Missing `push_chance`, missing `push_last`, or inconsistent `push_last` sequence
    is classified as corrupt telemetry rather than a verified push."""
    incomplete_cases = {
        "missing_chance": [
            bot_events.make(
                "general_decision",
                frame=10 * FPM,
                team=0,
                ai=0,
                moment=10 * FPM,
                tick=True,
                push_last=-1,
                push_target=10,
                push_x=500.0,
                push_z=500.0,
            ),
            bot_events.make("general_times", frame=20 * FPM, team=0, ai=0, decisions=1),
        ],
        "missing_last": [
            bot_events.make(
                "general_decision",
                frame=10 * FPM,
                team=0,
                ai=0,
                moment=10 * FPM,
                tick=True,
                push_chance=0.9,
                push_target=10,
                push_x=500.0,
                push_z=500.0,
            ),
            bot_events.make("general_times", frame=20 * FPM, team=0, ai=0, decisions=1),
        ],
        "wrong_last_sequence": [
            bot_events.make(
                "general_decision",
                frame=10 * FPM,
                team=0,
                ai=0,
                moment=10 * FPM,
                tick=True,
                push_chance=0.9,
                push_last=-1,
                push_target=10,
                push_x=500.0,
                push_z=500.0,
            ),
            bot_events.make(
                "general_decision",
                frame=11 * FPM,
                team=0,
                ai=0,
                moment=11 * FPM,
                tick=True,
                push_chance=0.9,
                push_last=-1,  # should be 10 from the previous tick!
                push_target=12,
                push_x=600.0,
                push_z=600.0,
            ),
            bot_events.make("general_times", frame=20 * FPM, team=0, ai=0, decisions=2),
        ],
    }
    for name, extra in incomplete_cases.items():
        run_dir = tmp_path / name
        _make_game(run_dir / "g1", end_frame=20 * FPM, extra_bot_events=extra)
        rep = diagnose.diagnose_runs(run_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
        assert rep["candidate"]["coverage"]["general_push_games"] == 0
        assert rep["candidate"]["coverage"]["general_push_corrupt_games"] == 1
        assert rep["candidate"]["milestones_min"]["ours"]["first_push"]["total"] == 0
        assert rep["candidate"]["milestones_min"]["ours"]["first_push"]["reached_pct"] is None
        assert any(
            "corrupt or incomplete general decision logs" in s for s in rep["skipped_checks"]
        )


def test_partial_coverage_zero_stalls_metal_overflow_and_truncated_arrivals(
    tmp_path: Path,
) -> None:
    """Zero usable stall samples, partial metal overflow coverage, and truncated fight arrival
    windows all surface explicit observed/eligible coverage notes."""
    end_f = 22 * FPM
    g1 = _make_game(
        tmp_path / "run" / "g1",
        seed=1,
        end_frame=end_f,
        events=[
            (100, "created", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
            (100, "created", 2, "armmex", 0, 9000, 9000, None, -1, False, 0),
            (200, "finished", 2, "armmex", 0, 9000, 9000, None, -1, False, 0),
        ],
    )
    g2 = _make_game(tmp_path / "run" / "g2", seed=2, end_frame=end_f)

    # Both games have state.resources.parquet, but 10-20m rows have storage=0 -> 0 usable stalls!
    for g in (g1, g2):
        _write_resources(
            g,
            [
                (12 * FPM, 0, 0.0, 0.0, 10.0, 20.0, 0.0, 0.0, 50.0, 60.0),
                (20 * FPM, 0, 500.0, 1000.0, 10.0, 8.0, 500.0, 1000.0, 50.0, 40.0),
            ],
        )
    # Both games have team_stats, but g2 has metal_produced=0 at end -> overflow observed in 1/2!
    _write_team_stats(
        g1,
        [
            (20 * FPM, 0, 50000.0, 49000.0, 500.0),
            (end_f, 0, 60000.0, 58000.0, 600.0),
        ],
    )
    _write_team_stats(
        g2,
        [
            (20 * FPM, 0, 50000.0, 49000.0, 500.0),
            (end_f, 0, 0.0, 0.0, 0.0),
        ],
    )
    # g1 has 2 fight episodes: ep1 at 6000 has full arrival window; ep2 near end_f is truncated!
    _write_hits(
        g1,
        [
            (6000, 1, "armmex", 0, 1000, 1000, 8, "armpw", 50.0, False),
            (end_f - 300, 2, "armmex", 0, 9000, 9000, 8, "armpw", 50.0, False),
        ],
    )
    _write_units(
        g1,
        [
            (5950, 50, "armpw", 0, 1050, 1000, 100),
            (6900, 50, "armpw", 0, 1050, 1000, 100),
            (end_f - 400, 51, "armpw", 0, 9050, 9000, 100),
        ],
    )
    _write_hits(g2, [])
    _write_units(g2, [(5950, 1, "armcom", 0, 100, 100, 100)])

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    partial_metrics = {
        (p["arm"], p["metric"]): (p["observed"], p["eligible"]) for p in rep["partial_coverage"]
    }
    assert partial_metrics[("candidate", "metal_stall_10_20m_games")] == (0, 2)
    assert partial_metrics[("candidate", "energy_stall_10_20m_games")] == (0, 2)
    assert partial_metrics[("candidate", "metal_overflow_games")] == (1, 2)
    assert partial_metrics[("candidate", "fight_arrival_episodes")] == (1, 2)
    assert rep["candidate"]["fights"]["arrival_observed_episodes"] == 1
    assert rep["candidate"]["fights"]["missing_arrival_episodes"] == 1
    md = diagnose.render_markdown(rep)
    assert "10-20m metal stall observed in 0/2 eligible games." in md
    assert "Metal overflow observed in 1/2 eligible games." in md
    assert "30 s local army change observed in 1/2 local fight episodes" in md


def test_exact_integer_empty_factory_threshold_equality(tmp_path: Path) -> None:
    """Exact integer boundary shares (e.g. 55/100 busy = exact 45% empty for seats, 60/100 busy =
    exact 40% empty for side windows) must NOT trigger `>` alerts, while 1 frame less busy DOES."""
    assert 100.0 * (1.0 - 7 / 10) > 30.0  # prove float formulation can overshoot exact fractions

    exact_events = [
        # Tech T2 factory: stands [0, 10m) = 18000 frames, busy 9900 frames = exact 45.0% empty
        (0, "created", 1, "armalab", 6, 100, 100, None, -1, False),
        (0, "finished", 1, "armalab", 6, 100, 100, None, -1, False),
        (0, "created", 2, "armpw", 6, 100, 100, 1, -1, False),
        (9900, "finished", 2, "armpw", 6, 100, 100, 1, -1, False),
        (10 * FPM, "destroyed", 1, "armalab", 6, 100, 100, None, 8, False),
        # Front T2 factory: stands 10m..20m (18000 frames), busy 10800 frames = exact 40.0% empty;
        # and 20m..30m (18000 frames), busy 10800 frames = exact 40.0% empty!
        (10 * FPM, "created", 3, "armalab", 0, 100, 100, None, -1, False),
        (10 * FPM, "finished", 3, "armalab", 0, 100, 100, None, -1, False),
        (10 * FPM, "created", 4, "armpw", 0, 100, 100, 3, -1, False),
        (10 * FPM + 10800, "finished", 4, "armpw", 0, 100, 100, 3, -1, False),
        (20 * FPM, "created", 5, "armpw", 0, 100, 100, 3, -1, False),
        (20 * FPM + 10800, "finished", 5, "armpw", 0, 100, 100, 3, -1, False),
    ]
    _make_game(tmp_path / "exact" / "g1", end_frame=30 * FPM - 1, events=exact_events)
    rep_exact = diagnose.diagnose_runs(
        tmp_path / "exact", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP
    )
    assert (
        rep_exact["candidate"]["roles_by_map"]["ours"]["All That Glitters v2.2.3"]["tech"][
            "empty_t2plus_factory_pct"
        ]
        == 45.0
    )
    assert (
        rep_exact["candidate"]["economy_and_factories"]["ours"]["empty_factory_pct"]["T2+"]["10-20"]
        == 40.0
    )
    assert (
        rep_exact["candidate"]["economy_and_factories"]["ours"][
            "empty_t2plus_20_30m_pre_gantry_pct"
        ]
        == 40.0
    )
    exact_metrics = {f["metric"] for f in rep_exact["red_flags"]}
    assert "seat_empty_t2:All That Glitters v2.2.3:tech" not in exact_metrics
    assert "empty_t2plus_10_20m_pct" not in exact_metrics
    assert "empty_t2plus_20_30m_pct" not in exact_metrics

    # One single frame less busy (9899 / 18000 -> 45.0056% empty) MUST trigger seat alert!
    over_events = [
        (0, "created", 1, "armalab", 6, 100, 100, None, -1, False),
        (0, "finished", 1, "armalab", 6, 100, 100, None, -1, False),
        (0, "created", 2, "armpw", 6, 100, 100, 1, -1, False),
        (9899, "finished", 2, "armpw", 6, 100, 100, 1, -1, False),
        (10 * FPM, "destroyed", 1, "armalab", 6, 100, 100, None, 8, False),
    ]
    _make_game(tmp_path / "over" / "g1", end_frame=10 * FPM, events=over_events)
    rep_over = diagnose.diagnose_runs(
        tmp_path / "over", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP
    )
    assert "seat_empty_t2:All That Glitters v2.2.3:tech" in {
        f["metric"] for f in rep_over["red_flags"]
    }


def test_inconsistent_push_cuts_and_missing_baseline_fights(tmp_path: Path) -> None:
    """Disagreeing team push thresholds mark push telemetry corrupt, and missing baseline
    fight tables surface an explicit baseline coverage entry."""
    cand_dir = tmp_path / "cand"
    base_dir = tmp_path / "base"
    cand_game = _make_game(
        cand_dir / "g1",
        end_frame=15 * FPM,
        extra_bot_events=[
            bot_events.make(
                "general_decision",
                frame=10 * FPM,
                team=0,
                ai=0,
                moment=10 * FPM,
                tick=True,
                push_chance=0.90,
                push_last=-1,
                push_target=10,
                push_x=500.0,
                push_z=500.0,
            ),
            bot_events.make("general_times", frame=15 * FPM, team=0, ai=0, decisions=1),
        ],
    )
    # Set team 1's general_models push_cut to 0.6 so team 0 (0.8) and team 1 (0.6) disagree
    ev_path = next((cand_game / "run" / "reason8" / "events").glob("*Reason8.jsonl"))
    updated_lines: list[str] = []
    for line in ev_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("kind") == "general_models" and record.get("team") == 1:
            record["push_cut"] = 0.6
        updated_lines.append(json.dumps(record))
    ev_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    _write_hits(cand_game, [])
    _write_units(cand_game, [])

    # Baseline has no hits/units tables at all (fights_games == 0)
    _make_game(base_dir / "g1", end_frame=15 * FPM)

    rep = diagnose.diagnose_runs(
        cand_dir, baseline_dir=base_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP
    )
    assert rep["candidate"]["coverage"]["general_push_corrupt_games"] == 1
    assert rep["candidate"]["milestones_min"]["ours"]["first_push"]["reached"] == 0
    partial_map = {
        (entry["arm"], entry["metric"]): (entry["observed"], entry["eligible"])
        for entry in rep["partial_coverage"]
    }
    assert partial_map[("baseline", "fights_games")] == (0, 1)
    assert any(
        note.startswith("Baseline: Local fight checks skipped") for note in rep["skipped_checks"]
    )


def test_fight_min_count_margin_metal_stall_afus_timing_and_baseline_factory_delta() -> None:
    """Verify M2 fight count >= 5 and <= -250 margin, M4 metal stall > 35% and AFUS timing > 26m,
    and H1 baseline-relative empty Tier 2+ factory regression (+10 pp and > 20%)."""
    ref = diagnose.load_human_reference()

    def make_arm(
        *,
        stall_pct: float = 15.0,
        afus_min: float = 20.0,
        empty_t2_10_20: float = 10.0,
        seat_empty_t2: float = 10.0,
        fight_count: int = 4,
        exchange_pct: float = 10.0,
        arrival_count: int = 4,
        local_change: float = -200.0,
    ) -> dict[str, Any]:
        return {
            "games": 10,
            "standing_metal_k": {
                "ours": {"10": {"fighting_army_k": 15.0}, "20": {"fighting_army_k": 45.0}}
            },
            "economy_and_factories": {
                "ours": {
                    "metal_stall_10_20m_pct": stall_pct,
                    "build_power_per_metal_s_20m": 55.0,
                    "build_power_per_metal_s_30m": 60.0,
                    "empty_factory_pct": {"T1": {}, "T2+": {"10-20": empty_t2_10_20}},
                    "empty_t2plus_20_30m_pre_gantry_pct": empty_t2_10_20,
                }
            },
            "milestones_min": {
                "ours": {
                    "first_t2_fac": {
                        "eligible": 10,
                        "eligible_reached": 10,
                        "eligible_missed": 0,
                        "censored_p50_frames": 6 * FPM,
                    },
                    "first_t2_mex": {
                        "eligible": 10,
                        "eligible_reached": 10,
                        "eligible_missed": 0,
                        "censored_p50_frames": 8 * FPM,
                    },
                    "first_afus": {
                        "eligible": 10,
                        "eligible_reached": 8,
                        "eligible_missed": 2,
                        "censored_p50_frames": int(afus_min * FPM),
                    },
                    "first_gantry_fin": {
                        "eligible": 10,
                        "eligible_reached": 8,
                        "eligible_missed": 2,
                        "censored_p50_frames": 24 * FPM,
                    },
                }
            },
            "roles_by_map": {
                "ours": {
                    "All That Glitters v2.2.3": {
                        "front": {
                            "fighting_army_20m_k": 30.0,
                            "empty_t2plus_factory_pct": seat_empty_t2,
                            "t2plus_standing_min_per_game": 20.0,
                            "commanders_lost_per_seat_per_game": 0.30,
                        }
                    }
                }
            },
            "fights": {
                "observed_games": 10,
                "by_bucket": {
                    f"{d}:{e}": {
                        "label": lbl,
                        "count": fight_count if (d, e) == ("land", "skirmish") else 0,
                        "arrival_observed_count": arrival_count
                        if (d, e) == ("land", "skirmish")
                        else 0,
                        "local_exchange_pct": exchange_pct
                        if (d, e) == ("land", "skirmish")
                        else None,
                        "net_local_army_change_30s_metal": local_change
                        if (d, e) == ("land", "skirmish")
                        else None,
                    }
                    for d, e, lbl in diagnose.FIGHT_BUCKETS
                },
                "by_domain": {
                    d: {"count": 0, "local_exchange_pct": None} for d in diagnose.FIGHT_DOMAINS
                },
            },
        }

    # Count=4 (< 5) and arrival_count=4 (< 5) stay not_evaluated even with bad values!
    small_flags, small_outcomes = diagnose.evaluate_checks(
        make_arm(fight_count=4, exchange_pct=10.0, arrival_count=4, local_change=-400.0),
        None,
        human_reference=ref,
    )
    assert small_flags == []
    status_by_metric = {o.metric: o.status for o in small_outcomes}
    assert status_by_metric["land_skirmish_exchange_pct"] == "not_evaluated"
    assert status_by_metric["net_local_army_change_30s_metal"] == "not_evaluated"

    # Count=5 with local_change=-200 (> -250 margin) does NOT flag local change, DOES flag exchange!
    mid_flags = diagnose.evaluate_checks(
        make_arm(fight_count=5, exchange_pct=30.0, arrival_count=5, local_change=-200.0),
        None,
        human_reference=ref,
    )[0]
    assert [f.metric for f in mid_flags] == ["land_skirmish_exchange_pct"]
    assert "n=5" in mid_flags[0].message

    # Count=5 with local_change=-260 (<= -250), metal stall=40% (> 35%), AFUS=27m (> 26m),
    # and baseline-relative factory regression (25% vs baseline 12%: +13pp and > 20%) all flag!
    base = make_arm(empty_t2_10_20=12.0, seat_empty_t2=12.0)
    cand = make_arm(
        stall_pct=40.0,
        afus_min=27.0,
        empty_t2_10_20=25.0,
        seat_empty_t2=25.0,
        fight_count=5,
        exchange_pct=30.0,
        arrival_count=5,
        local_change=-260.0,
    )
    flags = diagnose.evaluate_checks(cand, base, human_reference=ref)[0]
    by_metric = {f.metric: f for f in flags}
    assert {
        "metal_stall_10_20m_pct",
        "first_afus",
        "empty_t2plus_10_20m_pct",
        "empty_t2plus_20_30m_pct",
        "seat_empty_t2:All That Glitters v2.2.3:front",
        "land_skirmish_exchange_pct",
        "net_local_army_change_30s_metal",
    } <= set(by_metric)
    assert "human 8v8 16.7%" in by_metric["metal_stall_10_20m_pct"].message
    assert "human 8v8 median 18.1m" in by_metric["first_afus"].message
    assert "n=5" in by_metric["net_local_army_change_30s_metal"].message


def test_missing_role_lookup_coverage_note_labels_and_keyerror_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing map list emits an explicit coverage note; rendered Markdown carries all M5
    labels without the false Gantry footnote; KeyError in CLI prints a clean message."""
    cand_dir = tmp_path / "cand"
    base_dir = tmp_path / "base"
    g1 = _make_game(cand_dir / "g1", seed=1, end_frame=28 * FPM)
    g2 = _make_game(base_dir / "g1", seed=1, end_frame=28 * FPM)
    for g in (g1, g2):
        _write_hits(g, [(6000, 1, "armcom", 0, 100, 100, 8, "armpw", 10.0, False)])
        _write_units(g, [(5950, 1, "armcom", 0, 100, 100, 100)])

    monkeypatch.setattr(diagnose, "load_role_lookup", lambda _d=None: {})
    rep = diagnose.diagnose_runs(cand_dir, baseline_dir=base_dir, unit_meta=UNIT_META)
    assert rep["candidate"]["coverage"]["role_lookup_missing"] is True
    assert any("Map start-position role metadata unavailable" in s for s in rep["skipped_checks"])
    md = diagnose.render_markdown(rep)
    assert "Human 8v8 (60 replays >= 25 min, 120 team-sides)" in md
    assert "Tier 2+ Empty 20-30m (pre-Gantry %)" in md
    assert "## 5. Role Totals and Per-Seat Commander Losses by Map" in md
    assert "Human Cmdr Lost (/seat)" in md
    assert "Fights (n, Cand vs Base)" in md
    assert "Own Extractors Lost / Fight (Cand vs Base)" in md
    assert "Own Structures Lost / Fight (Cand vs Base)" in md
    assert "Net Local Army Change 30s metal (Cand vs Base)" in md
    assert "0.75 for roles without human reference data" in md
    assert "Informational metrics not thresholded:" in md
    assert "Land Major Push, Air, Commander Under Fire" in md
    assert "pause older Tier 2 factories" not in md

    # Explicit missing --replay-ids-from and --map-list fail loudly instead of falling back
    with pytest.raises(SystemExit, match="pinned replay-ids file not found"):
        diagnose_reference.main(["--replay-ids-from", str(tmp_path / "missing_ref.json")])
    with pytest.raises(ValueError, match="map list file not found"):
        diagnose_reference._load_map_list(tmp_path, tmp_path / "missing_maps.yaml")

    # KeyError inside diagnose_runs prints clean contextual error, not bare "'missing_key'"
    def _raise_key_error(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise KeyError("missing_key")

    monkeypatch.setattr(diagnose, "diagnose_runs", _raise_key_error)
    assert cli.main(["eval", "diagnose", str(cand_dir)]) == 1
    stderr = capsys.readouterr().err.strip()
    assert "diagnose failed: missing expected field 'missing_key'" in stderr
