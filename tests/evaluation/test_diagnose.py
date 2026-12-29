"""Tests for `reason8 eval diagnose` SQL extraction, fights, and telemetry."""

from __future__ import annotations

from pathlib import Path

import pytest

from reason8.bot import events as bot_events
from reason8.evaluation import diagnose, diagnose_sql
from tests.evaluation.diagnose_fixtures import (
    FPM,
    ROLE_LOOKUP,
    SYNTHETIC_PKG_BYTES,
    UNIT_META,
    _make_game,
    _write_hits,
    _write_positions,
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


def test_standing_metal_armed_scouts_vs_unarmed_utility_and_economy(tmp_path: Path) -> None:
    """Armed scouts count as fighting army while unarmed utility does not;
    per-frame side income keeps <=10 metal/s; NULL stall samples excluded."""
    game_dir = _make_game(
        tmp_path / "run" / "raw" / "00" / "g1",
        end_frame=32 * FPM,
        events=[
            # 10 armpw (500m) + 10 armflea armed scouts (210m) = 710m fighting land;
            # 1 armatlas transport (68m) + 1 armjam mobile jammer (105m) = unarmed utility!
            *[(0, "created", i, "armpw", 0, 100, 100, None, -1, False) for i in range(1, 11)],
            *[(10, "finished", i, "armpw", 0, 100, 100, None, -1, False) for i in range(1, 11)],
            (15 * FPM, "given", 1, "armpw", 6, 100, 100, None, -1, False),
            *[(0, "created", i, "armflea", 0, 100, 100, None, -1, False) for i in range(11, 21)],
            *[(10, "finished", i, "armflea", 0, 100, 100, None, -1, False) for i in range(11, 21)],
            (0, "created", 21, "armatlas", 7, 100, 100, None, -1, False),
            (10, "finished", 21, "armatlas", 7, 100, 100, None, -1, False),
            (0, "created", 22, "armjam", 0, 100, 100, None, -1, False),
            (10, "finished", 22, "armjam", 0, 100, 100, None, -1, False),
            # 2 armfig (200m air) and 1 armpt (200m sea, destroyed at 25m)
            (0, "created", 23, "armfig", 7, 100, 100, None, -1, False),
            (10, "finished", 23, "armfig", 7, 100, 100, None, -1, False),
            (0, "created", 24, "armfig", 7, 100, 100, None, -1, False),
            (10, "finished", 24, "armfig", 7, 100, 100, None, -1, False),
            (0, "created", 25, "armpt", 0, 100, 100, None, -1, False),
            (10, "finished", 25, "armpt", 0, 100, 100, None, -1, False),
            (25 * FPM, "destroyed", 25, "armpt", 0, 100, 100, None, 8, False),
            # Builders & structures: BP = 200 (nanotc) + 100 (ck) + 300 (com) = 600
            (0, "created", 26, "armmex", 0, 100, 100, None, -1, False),
            (10, "finished", 26, "armmex", 0, 100, 100, None, -1, False),
            (0, "created", 27, "armnanotc", 6, 100, 100, None, -1, False),
            (10, "finished", 27, "armnanotc", 6, 100, 100, None, -1, False),
            (0, "created", 28, "armck", 0, 100, 100, None, -1, False),
            (10, "finished", 28, "armck", 0, 100, 100, None, -1, False),
            (0, "created", 29, "armlab", 0, 100, 100, None, -1, False),
            (10, "finished", 29, "armlab", 0, 100, 100, None, -1, False),
            (0, "created", 30, "armalab", 6, 100, 100, None, -1, False),
            (6 * FPM, "finished", 30, "armalab", 6, 100, 100, None, -1, False),
            (0, "created", 31, "armllt", 0, 100, 100, None, -1, False),
            (10, "finished", 31, "armllt", 0, 100, 100, None, -1, False),
            (0, "created", 32, "armcom", 0, 100, 100, None, -1, False),
            (0, "finished", 32, "armcom", 0, 100, 100, None, -1, False),
        ],
    )
    _write_team_stats(
        game_dir,
        [
            (20 * FPM, 0, 60000.0, 58000.0, 600.0),
            (20 * FPM, 6, 40000.0, 39000.0, 400.0),
            (30 * FPM, 0, 120000.0, 118000.0, 1200.0),
            (30 * FPM, 6, 80000.0, 79000.0, 800.0),
            (32 * FPM, 0, 150000.0, 147000.0, 3000.0),
            (32 * FPM, 6, 50000.0, 49000.0, 1000.0),
        ],
    )
    # 10-20m stalls: 1 stalling, 1 healthy, 2 NULL/zero-storage (excluded -> 50%).
    # At 20m: unequal per-team counts (team 0 at 20m & 20m+30, team 6 only at 20m).
    #   Frame 20m sum=20, frame 20m+30 sum=10 -> mean 15.0 -> BP/m/s = 600/15 = 40.0.
    # At 30m: low positive side income = 6.0 (<= 10.0, kept) -> BP/m/s = 600/6 = 100.0.
    _write_resources(
        game_dir,
        [
            (12 * FPM, 0, 1.0, 1000.0, 10.0, 20.0, 500.0, 1000.0, 50.0, 40.0),
            (13 * FPM, 0, 500.0, 1000.0, 10.0, 8.0, 500.0, 1000.0, 50.0, 40.0),
            (14 * FPM, 0, 1.0, 1000.0, 10.0, None, None, 1000.0, 50.0, 40.0),
            (15 * FPM, 0, 1.0, 0.0, 10.0, 20.0, 500.0, 0.0, 50.0, 40.0),
            (20 * FPM, 0, 500.0, 1000.0, 10.0, 8.0, 500.0, 1000.0, 50.0, 40.0),
            (20 * FPM, 6, 500.0, 1000.0, 10.0, 8.0, 500.0, 1000.0, 50.0, 40.0),
            (20 * FPM + 30, 0, 500.0, 1000.0, 10.0, 8.0, 500.0, 1000.0, 50.0, 40.0),
            (30 * FPM, 0, 500.0, 1000.0, 6.0, 5.0, 500.0, 1000.0, 50.0, 40.0),
        ],
    )

    rep = diagnose.diagnose_runs(
        tmp_path / "run",
        candidate_label="Test Run",
        unit_meta=UNIT_META,
        role_lookup=ROLE_LOOKUP,
    )
    ours_20 = rep["candidate"]["standing_metal_k"]["ours"]["20"]
    ours_30 = rep["candidate"]["standing_metal_k"]["ours"]["30"]
    # 500 (armpw) + 210 (armflea) = 710 -> 0.7k; armatlas (68) + armjam (105) in utility, NOT army!
    assert ours_20["fighting_land_k"] == 0.7
    assert ours_20["fighting_air_k"] == 0.2
    assert ours_20["fighting_sea_k"] == 0.2
    assert ours_20["fighting_army_k"] == 1.1
    assert ours_30["fighting_sea_k"] == 0.0
    # Commander (2700) + armatlas (68) + armjam (105) = 2873 -> 2.9k
    assert ours_20["commander_and_utility_k"] == 2.9

    eco = rep["candidate"]["economy_and_factories"]["ours"]
    assert eco["metal_produced_20m_k"] == 100.0
    assert eco["metal_produced_30m_k"] == 200.0
    assert eco["metal_overflow_pct"] == 2.0
    assert eco["metal_stall_10_20m_pct"] == 50.0
    assert eco["energy_stall_10_20m_pct"] == 0.0
    assert eco["build_power_per_metal_s_20m"] == 40.0
    assert eco["build_power_per_metal_s_30m"] == 100.0


def test_ownership_parity_and_eliminated_role_zero_standing(tmp_path: Path) -> None:
    """00_ownership.sql parity (gifts, captures, reclaims, resurrections/reused IDs,
    last-frame transfers) and eliminated role emitting 0.0 at reached checkpoints."""
    _make_game(
        tmp_path / "run" / "g1",
        end_frame=20 * FPM,
        events=[
            # Air player (team 7) loses its only fighter at 15m -> must emit 0.0 at 20m!
            (0, "created", 1, "armfig", 7, 100, 100, None, -1, False),
            (10, "finished", 1, "armfig", 7, 100, 100, None, -1, False),
            (15 * FPM, "destroyed", 1, "armfig", 7, 100, 100, None, 8, False),
            # Unit 2: captured by enemy at 5m, reclaimed at 12m (not standing at 20m)
            (0, "created", 2, "armpw", 0, 100, 100, None, -1, False),
            (10, "finished", 2, "armpw", 0, 100, 100, None, -1, False),
            (5 * FPM, "given", 2, "armpw", 8, 100, 100, None, -1, False),
            (12 * FPM, "destroyed", 2, "armpw", 8, 100, 100, None, -1, True),
            # Unit 2 ID reused on team 6 at 14m, gifted on exact last_frame (20m) to team 0
            (14 * FPM, "created", 2, "armpw", 6, 100, 100, None, -1, False),
            (14 * FPM + 10, "finished", 2, "armpw", 6, 100, 100, None, -1, False),
            (20 * FPM, "given", 2, "armpw", 0, 100, 100, None, -1, False),
        ],
    )
    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    roles = rep["candidate"]["roles_by_map"]["ours"]["All That Glitters v2.2.3"]
    # Air was eliminated before 20m -> genuine 0.0 at 20m (not None!), and None at unreached 30m!
    assert roles["air"]["fighting_army_20m_k"] == 0.0
    assert roles["air"]["fighting_army_30m_k"] is None
    # Unit 2 transferred at exact last_frame (20m) from tech (team 6) to front (team 0):
    # front owns it at 20m (0.05k -> 0.1k), tech has 0.0!
    assert roles["front"]["fighting_army_20m_k"] == 0.1
    assert roles["tech"]["fighting_army_20m_k"] == 0.0


def test_factory_transfer_id_reuse_zero_length_and_per_game_gantry_exemption(
    tmp_path: Path,
) -> None:
    """Builds underway > 300 frames across factory transfer stay busy,
    reused factory unit_id never inherits old life's build, zero-length intervals stay 0,
    and per-game early Gantry exemption excludes only post-Gantry time in that game."""
    # Game 1: early Gantry at 22m -> 20-22m T2 factory is busy (0% empty), 22-30m idle (excluded!)
    # Also T1 factory (id=10, life=1) builds unit 100 from 0..8m, transferred at 5m (>300 frames
    # after build start!) -> span 2 (5..8m) still counts as busy!
    # At 8m factory id=10 dies; new factory id=10 (life=2) created at 9m, stays idle 9..10m,
    # plus a zero-length build (9m..9m) -> life=2 has 0 busy frames!
    _make_game(
        tmp_path / "run" / "g1",
        seed=1,
        end_frame=30 * FPM,
        events=[
            (0, "created", 10, "armlab", 0, 100, 100, None, -1, False),
            (0, "finished", 10, "armlab", 0, 100, 100, None, -1, False),
            (0, "created", 100, "armpw", 0, 100, 100, 10, -1, False),
            (5 * FPM, "given", 10, "armlab", 1, 100, 100, None, -1, False),
            (8 * FPM, "finished", 100, "armpw", 0, 100, 100, 10, -1, False),
            (8 * FPM, "destroyed", 10, "armlab", 1, 100, 100, None, 8, False),
            # Reused id=10 life=2 at 9m with a zero-length build at 9m
            (9 * FPM, "created", 10, "armlab", 0, 100, 100, None, -1, False),
            (9 * FPM, "finished", 10, "armlab", 0, 100, 100, None, -1, False),
            (9 * FPM, "created", 101, "armpw", 0, 100, 100, 10, -1, False),
            (9 * FPM, "destroyed", 101, "armpw", 0, 100, 100, 10, 8, False),
            # T2 factory stands 20..30m; busy 20..22m; Gantry finishes at 22m (<25m!)
            (20 * FPM, "created", 20, "armalab", 6, 200, 200, None, -1, False),
            (20 * FPM, "finished", 20, "armalab", 6, 200, 200, None, -1, False),
            (20 * FPM, "created", 200, "armpw", 6, 200, 200, 20, -1, False),
            (22 * FPM, "finished", 200, "armpw", 6, 200, 200, 20, -1, False),
            (20 * FPM, "created", 30, "armshltx", 6, 200, 200, None, -1, False),
            (22 * FPM, "finished", 30, "armshltx", 6, 200, 200, None, -1, False),
        ],
    )
    # Game 2: NO Gantry; T2 factory stands 20..30m completely IDLE (10m empty!).
    # With old run-median exemption (50% games reached Gantry <25m), this idle factory was hidden!
    _make_game(
        tmp_path / "run" / "g2",
        seed=2,
        end_frame=30 * FPM,
        events=[
            (20 * FPM, "created", 20, "armalab", 6, 200, 200, None, -1, False),
            (20 * FPM, "finished", 20, "armalab", 6, 200, 200, None, -1, False),
        ],
    )

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    eco = rep["candidate"]["economy_and_factories"]["ours"]
    # Game 1 T1 0-10m: 9m standing (0..8m + 9..10m), 8m busy across transfer -> 11.1% empty
    assert eco["empty_factory_pct"]["T1"]["0-10"] == 11.1
    # Pre-Gantry 20-30m T2+: Game 1 has 2m standing (2m busy), Game 2 has 10m (0m busy)
    # -> 10 / 12 = 83.3% empty -> MUST trigger empty_t2plus_20_30m_pct flag!
    assert eco["empty_t2plus_20_30m_pre_gantry_pct"] == 83.3
    flag_metrics = {f["metric"] for f in rep["red_flags"]}
    assert "empty_t2plus_20_30m_pct" in flag_metrics


def test_milestones_ownership_unfinished_commanders_and_general_push(tmp_path: Path) -> None:
    """Captured unfinished factory credits finisher; unfinished commander excluded;
    opposing commander losses labeled accurately; general_push tick+moment semantics;
    consistent percentiles on small samples."""
    extra_bot = [
        # Non-tick decision at 5m MUST be ignored!
        bot_events.make(
            "general_decision",
            frame=5 * FPM,
            team=0,
            ai=0,
            moment=5 * FPM,
            tick=False,
            push_chance=0.9,
            push_last=-1,
            push_target=12,
            push_x=500.0,
            push_z=500.0,
        ),
        # Tick decision with NO_TARGET (-1) MUST be ignored!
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
        # Real push tick at moment 16m (logged on frame 16m+30 -> must use moment 16.0!)
        bot_events.make(
            "general_decision",
            frame=16 * FPM + 30,
            team=0,
            ai=0,
            moment=16 * FPM,
            tick=True,
            push_chance=0.95,
            push_last=-1,
            push_target=42,
            push_x=2000.0,
            push_z=3000.0,
        ),
        bot_events.make(
            "general_times",
            frame=30 * FPM,
            team=0,
            ai=0,
            decisions=3,
        ),
    ]
    _make_game(
        tmp_path / "run" / "g1",
        seed=1,
        end_frame=30 * FPM,
        compress_events=True,
        extra_bot_events=extra_bot,
        events=[
            # Enemy starts armalab at 4m, captured by team 6 at 5m, finished by team 6 at 6m!
            # Must credit OUR side (finisher), NOT enemy (birth_team)!
            (4 * FPM, "created", 1, "armalab", 8, 100, 100, None, -1, False),
            (5 * FPM, "given", 1, "armalab", 6, 100, 100, None, -1, False),
            (6 * FPM, "finished", 1, "armalab", 6, 100, 100, None, -1, False),
            # Unfinished commander destroyed at 3m MUST NOT count!
            (2 * FPM, "created", 2, "armcom", 0, 100, 100, None, -1, False),
            (3 * FPM, "destroyed", 2, "armcom", 0, 100, 100, None, 8, False),
            # Finished commander destroyed at 26m counts!
            (0, "created", 3, "armcom", 0, 100, 100, None, -1, False),
            (0, "finished", 3, "armcom", 0, 100, 100, None, -1, False),
            (26 * FPM, "destroyed", 3, "armcom", 0, 100, 100, None, 8, False),
            # Enemy finished commander destroyed at 29m counts as opposing commander lost!
            (0, "created", 4, "armcom", 8, 900, 900, None, -1, False),
            (0, "finished", 4, "armcom", 8, 900, 900, None, -1, False),
            (29 * FPM, "destroyed", 4, "armcom", 8, 900, 900, None, 0, False),
        ],
    )
    # Second game: short 10m game (must NOT count against AFUS/Gantry 25m/28m eligibility,
    # and T2 fac at 7m gives 2 values [6.0, 7.0] -> P10=6.1, P90=6.9, NOT min/max!)
    _make_game(
        tmp_path / "run" / "g2",
        seed=2,
        end_frame=10 * FPM,
        events=[
            (5 * FPM, "created", 1, "armalab", 6, 100, 100, None, -1, False),
            (7 * FPM, "finished", 1, "armalab", 6, 100, 100, None, -1, False),
        ],
    )

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    ms_ours = rep["candidate"]["milestones_min"]["ours"]
    ms_opp = rep["candidate"]["milestones_min"]["opponent"]
    assert ms_ours["first_t2_fac"]["reached"] == 2
    assert ms_ours["first_t2_fac"]["p10"] == 6.1
    assert ms_ours["first_t2_fac"]["p90"] == 6.9
    assert ms_opp["first_t2_fac"]["reached"] == 0
    assert ms_ours["first_push"]["p50"] == 16.0
    assert ms_ours["first_com_lost"]["p50"] == 26.0
    # Only g1 (30m) is eligible for AFUS (25m) & Gantry (28m); g2 (10m) is excluded!
    assert ms_ours["first_afus"]["eligible"] == 1
    assert ms_ours["first_gantry_fin"]["eligible"] == 1
    overall = rep["candidate"]["match_results"]["Overall"]
    assert overall["opponent_commanders_lost_per_game"] == 0.5
    assert overall["own_commanders_lost_per_game"] == 0.5
    md = diagnose.render_markdown(rep)
    assert "First Push decision" in md
    assert "Commanders Lost (Opp / Own" in md


def test_team_stats_checkpoint_strictness_and_tie_breaker(tmp_path: Path) -> None:
    """Game ending at 19:45 does NOT qualify for 20:00; stale samples (>450f)
    excluded; equidistant tie breaks deterministically toward earlier frame."""
    g1 = _make_game(tmp_path / "run" / "g1", seed=1, end_frame=19 * FPM + 45 * 30)
    _write_team_stats(g1, [(19 * FPM + 45 * 30, 0, 50000.0, 49000.0, 500.0)])

    g2 = _make_game(tmp_path / "run" / "g2", seed=2, end_frame=25 * FPM)
    _write_team_stats(
        g2,
        [
            # Equidistant around 20:00 (+/- 150f): earlier frame (80k) wins over later (90k)
            (20 * FPM - 150, 0, 80000.0, 79000.0, 100.0),
            (20 * FPM + 150, 0, 90000.0, 89000.0, 100.0),
            # Only stale sample (10m) for team 1 near 20m -> ignored (>450 frames away)!
            (10 * FPM, 1, 999999.0, 999999.0, 0.0),
            (25 * FPM, 0, 100000.0, 98000.0, 2000.0),
        ],
    )
    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    eco = rep["candidate"]["economy_and_factories"]["ours"]
    assert eco["metal_produced_20m_games"] == 1
    assert eco["metal_produced_20m_k"] == 80.0


def test_fights_spatial_clustering_single_death_local_enemy_damage_and_snapshots(
    tmp_path: Path,
) -> None:
    """Verify spatially bounded fights, single death assignment, life/owner death fallback,
    local enemy-only damage domains, and actual snapshot frames."""
    end_f = 15 * FPM
    game_dir = _make_game(
        tmp_path / "run" / "g1",
        end_frame=end_f,
        events=[
            # Fight 1 (West, x=1000, z=1000, frame 6000): Land Eco Raid on armmex, kills armpw
            (100, "created", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
            (6100, "destroyed", 1, "armmex", 0, 1000, 1000, None, 8, False, 0),
            (100, "created", 2, "armpw", 8, 1050, 1000, None, -1, False, 0),
            (200, "finished", 2, "armpw", 8, 1050, 1000, None, -1, False, 0),
            (6200, "destroyed", 2, "armpw", 8, 1050, 1000, None, 0, False, 0),
            # Self-destruct (weapon_def=-10) at 6250 near Fight 1: must NOT count as enemy loss
            (100, "created", 3, "armpw", 0, 1020, 1000, None, -1, False, 0),
            (200, "finished", 3, "armpw", 0, 1020, 1000, None, -1, False, 0),
            (6250, "destroyed", 3, "armpw", 0, 1020, 1000, None, -1, False, -10),
            # Fight 2 (East, x=9000, z=9000, SAME frame 6000): Sea raid (60% sea + 40% air -> sea!)
            (100, "created", 4, "armmex", 0, 9000, 9000, None, -1, False, 0),
            (200, "finished", 4, "armmex", 0, 9000, 9000, None, -1, False, 0),
            (6150, "destroyed", 4, "armmex", 0, 9000, 9000, None, 8, False, 0),
            # Fight 3 (x=5000, z=5000, frame 12000): Commander + extractor -> 1 fight, 50/50 tie
            (0, "created", 5, "armcom", 0, 5000, 5000, None, -1, False, 0),
            (0, "finished", 5, "armcom", 0, 5000, 5000, None, -1, False, 0),
            (100, "created", 6, "armmex", 0, 5100, 5000, None, -1, False, 0),
            (200, "finished", 6, "armmex", 0, 5100, 5000, None, -1, False, 0),
            (12100, "destroyed", 6, "armmex", 0, 5100, 5000, None, 8, False, 0),
            # Fight 4 (near game end, x=3000, z=8000): truncated 30s window & 0 damage -> unknown
            (100, "created", 7, "armpw", 0, 3000, 8000, None, -1, False, 0),
            (200, "finished", 7, "armpw", 0, 3000, 8000, None, -1, False, 0),
            (end_f - 300, "destroyed", 7, "armpw", 0, 3000, 8000, None, 8, False, 0),
        ],
    )
    _write_hits(
        game_dir,
        [
            # Fight 1 (West) hit by land armpw + hit on self-destructed id=3
            (6000, 1, "armmex", 0, 1000, 1000, 8, "armpw", 100.0, False),
            (6050, 3, "armpw", 0, 1020, 1000, 8, "armpw", 50.0, False),
            # Fight 2 (East) hit simultaneously at frame 6000
            (6000, 4, "armmex", 0, 9000, 9000, 8, "armpt", 100.0, False),
            # Fight 3 (Commander + nearby extractor)
            (12000, 5, "armcom", 0, 5000, 5000, 8, "armpw", 50.0, False),
            (12020, 6, "armmex", 0, 5100, 5000, 8, "armfig", 50.0, False),
        ],
    )
    _write_unit_damage(
        game_dir,
        [
            # Friendly sea damage on unit 1 at Fight 1: MUST BE IGNORED (same ally team)!
            (6020, 1, "armmex", 0, 99, "armpt", 1, 1, 9999.0, 0.0),
            # Real land damage on unit 1 at Fight 1
            (6020, 1, "armmex", 0, 2, "armpw", 8, 1, 200.0, 0.0),
            # Fight 2 (East, far from Fight 1): 60% sea + 40% air -> sea, never leaks to Fight 1
            (6030, 4, "armmex", 0, 98, "armpt", 8, 1, 600.0, 0.0),
            (6040, 4, "armmex", 0, 97, "armfig", 8, 1, 400.0, 0.0),
            # Fight 3: 50% land + 50% air -> mixed!
            (12010, 5, "armcom", 0, 96, "armpw", 8, 1, 100.0, 0.0),
            (12010, 6, "armmex", 0, 95, "armfig", 8, 1, 100.0, 0.0),
        ],
    )
    _write_units(
        game_dir,
        [
            # Fight 1: preceding snapshot at 5950 (50m); snapshot at 6900 (200m) -> +150
            (5950, 50, "armpw", 0, 1050, 1000, 100),
            (6900, 50, "armpw", 0, 1050, 1000, 100),
            (6900, 51, "armpw", 0, 1050, 1020, 100),
            (6900, 52, "armpw", 0, 1050, 1040, 100),
            (6900, 53, "armpw", 0, 1050, 1060, 100),
            # Unarmed transport near Fight 1 at 6900 must NOT inflate arriving army
            (6900, 54, "armatlas", 0, 1050, 1080, 100),
            # Fight 4 (near end_f): truncated +900 arrival window -> army_arrived=None
            (end_f - 400, 70, "armpw", 0, 3050, 8000, 100),
            (end_f - 400, 71, "armpw", 0, 3050, 8020, 100),
        ],
    )

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    fights = rep["candidate"]["fights"]
    assert fights["total_episodes"] == 4
    buckets = fights["by_bucket"]
    # Fight 1: Land Eco Raid (not corrupted by friendly sea or far-away East sea fight!)
    # Self-destruct id=3 excluded -> only armmex (60) lost vs enemy armpw (60) killed = 50.0%
    assert buckets["land:raid"]["count"] == 1
    assert buckets["land:raid"]["local_exchange_pct"] == 50.0
    assert buckets["land:raid"]["net_local_army_change_30s_metal"] == 150.0
    # Fight 2: Sea Eco Raid (60% sea > 40% air!)
    assert buckets["sea:raid"]["count"] == 1
    # Fight 3: Commander + nearby extractor merged into 1 fight, 50/50 tie -> mixed
    assert buckets["all:commander"]["count"] == 1
    assert fights["by_domain"]["mixed"]["count"] == 1
    # Fight 4: 0 attacker damage -> unknown domain, truncated arrival window -> None (NOT -100!)
    assert buckets["unknown:skirmish"]["count"] == 1
    assert buckets["unknown:skirmish"]["net_local_army_change_30s_metal"] is None


def test_mobile_victim_positions_and_life_owner_death_fallback(tmp_path: Path) -> None:
    """Mobile victim damage follows positions.parquet (not birth coordinates),
    and unnamed-destroyer fallback never crosses unit ID reuse or ownership transfers."""
    game_dir = _make_game(
        tmp_path / "run" / "g1",
        end_frame=15 * FPM,
        events=[
            # Unit 10 born at (1000, 1000), moves to (9000, 9000) via positions.parquet
            (100, "created", 10, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 10, "armpw", 0, 1000, 1000, None, -1, False, 0),
            # Static mex at (1000, 1000) raided by land at the same frame 6000
            (100, "created", 11, "armmex", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 11, "armmex", 0, 1000, 1000, None, -1, False, 0),
            # Unit 20 (life 1) hit at 5900, dies at 5950; ID 20 reused (life 2) at 6000,
            # crashes at 6100 (-8) with no hit in life 2 -> must NOT credit life 1 hit
            (100, "created", 20, "armfig", 0, 5000, 5000, None, -1, False, 0),
            (200, "finished", 20, "armfig", 0, 5000, 5000, None, -1, False, 0),
            (5950, "destroyed", 20, "armfig", 0, 5000, 5000, None, 8, False, 0),
            (6000, "created", 20, "armfig", 0, 1000, 1000, None, -1, False, 0),
            (6020, "finished", 20, "armfig", 0, 1000, 1000, None, -1, False, 0),
            (6100, "destroyed", 20, "armfig", 0, 1000, 1000, None, -1, False, -8),
            # Unit 21 hit by enemy at 6010 while owned by team 0, gifted to team 1 at 6050,
            # crashes at 6100 with by_team=-1 -> must NOT credit pre-transfer hit!
            (100, "created", 21, "armfig", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 21, "armfig", 0, 1000, 1000, None, -1, False, 0),
            (6050, "given", 21, "armfig", 1, 1000, 1000, None, -1, False, 0),
            (6100, "destroyed", 21, "armfig", 1, 1000, 1000, None, -1, False, -8),
        ],
    )
    _write_hits(
        game_dir,
        [
            (5900, 20, "armfig", 0, 5000, 5000, 8, "armfig", 50.0, False),
            (6000, 11, "armmex", 0, 1000, 1000, 8, "armpw", 50.0, False),
            (6000, 10, "armpw", 0, 9000, 9000, 8, "armpt", 50.0, False),
            (6010, 21, "armfig", 0, 1000, 1000, 8, "armpw", 50.0, False),
        ],
    )
    _write_units(game_dir, [(5950, 10, "armpw", 0, 1000, 1000, 100)])
    _write_positions(game_dir, [(5990, 10, 9000, 9000)])
    _write_unit_damage(
        game_dir,
        [
            # Sea damage on mobile unit 10 at 6010: positions.parquet places it at (9000, 9000),
            # so this damage belongs ONLY to the East fight, not the West raid at (1000, 1000).
            (6010, 10, "armpw", 0, 90, "armpt", 8, 1, 500.0, 0.0),
            (6010, 11, "armmex", 0, 91, "armpw", 8, 1, 100.0, 0.0),
        ],
    )

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    buckets = rep["candidate"]["fights"]["by_bucket"]
    assert buckets["land:raid"]["count"] == 1
    assert (
        buckets["land:raid"]["local_exchange_pct"] is None
    )  # Neither unit 20 (life 2) nor unit 21 counted!
    assert buckets["sea:skirmish"]["count"] == 1


def test_lethal_interval_end_damage_and_reused_id_disambiguation(tmp_path: Path) -> None:
    """Lethal damage flushed at aggregation interval end (after victim death) is retained,
    disambiguated by victim unit_def on ID reuse, and dropped when reused ID is ambiguous."""
    game_dir = _make_game(
        tmp_path / "run" / "g1",
        end_frame=15 * FPM,
        sampled="frame_end",
        damage_frames=30,
        events=[
            # Unit 10 (life 1, armpw) moves to (9000, 9000), dies at 6010;
            # ID 10 reused at 6020 as DIFFERENT unit_def (armmex) at (1000, 1000).
            (100, "created", 10, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 10, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (6010, "destroyed", 10, "armpw", 0, 9000, 9000, None, 8, False, 0),
            (6020, "created", 10, "armmex", 0, 1000, 1000, None, -1, False, 0),
            (6025, "finished", 10, "armmex", 0, 1000, 1000, None, -1, False, 0),
            # Unit 12 (life 1, armpw) dies at 6010 at (5000, 5000);
            # ID 12 reused at 6020 as SAME (team=0, unit_def=armpw) at (1000, 1000) -> ambiguous!
            (100, "created", 12, "armpw", 0, 5000, 5000, None, -1, False, 0),
            (200, "finished", 12, "armpw", 0, 5000, 5000, None, -1, False, 0),
            (6010, "destroyed", 12, "armpw", 0, 5000, 5000, None, 8, False, 0),
            (6020, "created", 12, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (6025, "finished", 12, "armpw", 0, 1000, 1000, None, -1, False, 0),
            # Raid anchor at (1000, 1000) hit by land at 6000
            (100, "created", 11, "armmex", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 11, "armmex", 0, 1000, 1000, None, -1, False, 0),
        ],
    )
    _write_hits(
        game_dir,
        [
            # West raid at (1000, 1000)
            (6000, 11, "armmex", 0, 1000, 1000, 8, "armpw", 10.0, False),
            # East fight at (9000, 9000): hit has 0 land damage, lethal sea damage flushed at 6030!
            (6005, 10, "armpw", 0, 9000, 9000, 8, "armpw", 10.0, False),
        ],
    )
    _write_units(
        game_dir,
        [
            (5950, 10, "armpw", 0, 9000, 9000, 100),
            (5950, 12, "armpw", 0, 5000, 5000, 100),
        ],
    )
    _write_positions(
        game_dir,
        [
            (5990, 10, 9000, 9000),
            (6025, 10, 1000, 1000),
            (5990, 12, 5000, 5000),
            (6025, 12, 1000, 1000),
        ],
    )
    _write_unit_damage(
        game_dir,
        [
            # Lethal sea damage on unit 10 flushed at 6030 (after death at 6010):
            # matches life 1 (armpw) unambiguously and places at (9000, 9000) -> sea:skirmish!
            (6030, 10, "armpw", 0, 90, "armpt", 8, 1, 500.0, 0.0),
            # West raid land damage
            (6030, 11, "armmex", 0, 91, "armpw", 8, 1, 100.0, 0.0),
            # Ambiguous reused ID 12 (two armpw lives on team 0 in [6001, 6030]):
            # huge air damage must NOT leak into the West raid at (1000, 1000)!
            (6030, 12, "armpw", 0, 92, "armfig", 8, 1, 9999.0, 0.0),
        ],
    )

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    buckets = rep["candidate"]["fights"]["by_bucket"]
    assert buckets["sea:skirmish"]["count"] == 1
    assert buckets["land:raid"]["count"] == 1
    assert buckets["air:raid"]["count"] == 0


def test_static_defense_damage_retained_in_domain_denominator(tmp_path: Path) -> None:
    """Static/defense and unrecognized enemy damage remain in the domain denominator:
    990 defense + 10 air stays mixed (NOT air), and 100% defense maps to unknown."""
    assert diagnose_sql._classify_fight_domain(0.0, 10.0, 0.0, 990.0) == "mixed"
    assert diagnose_sql._classify_fight_domain(0.0, 0.0, 0.0, 1000.0) == "unknown"
    assert diagnose_sql._classify_fight_domain(0.0, 600.0, 0.0, 400.0) == "air"

    game_dir = _make_game(
        tmp_path / "run" / "g1",
        end_frame=15 * FPM,
        events=[
            (100, "created", 1, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 1, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (100, "created", 2, "armpw", 0, 9000, 9000, None, -1, False, 0),
            (200, "finished", 2, "armpw", 0, 9000, 9000, None, -1, False, 0),
        ],
    )
    _write_hits(
        game_dir,
        [
            (6000, 1, "armpw", 0, 1000, 1000, 8, "armllt", 990.0, False),
            (6005, 1, "armpw", 0, 1000, 1000, 8, "armfig", 10.0, False),
            (6000, 2, "armpw", 0, 9000, 9000, 8, "armllt", 500.0, False),
        ],
    )
    _write_units(
        game_dir,
        [
            (5950, 1, "armpw", 0, 1000, 1000, 100),
            (5950, 2, "armpw", 0, 9000, 9000, 100),
        ],
    )
    _write_unit_damage(
        game_dir,
        [
            # Fight 1: 990 static defense (armllt) + 10 air (armfig) -> mixed, NOT air!
            (6030, 1, "armpw", 0, 80, "armllt", 8, 5, 990.0, 0.0),
            (6030, 1, "armpw", 0, 81, "armfig", 8, 1, 10.0, 0.0),
            # Fight 2: 100% static defense -> unknown
            (6030, 2, "armpw", 0, 82, "armllt", 8, 5, 500.0, 0.0),
        ],
    )

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    buckets = rep["candidate"]["fights"]["by_bucket"]
    assert buckets["air:skirmish"]["count"] == 0
    assert buckets["mixed:skirmish"]["count"] == 1
    assert buckets["unknown:skirmish"]["count"] == 1

    # Remove unit_damage.parquet so hits fallback runs: 990 armllt + 10 armfig STILL mixed!
    (game_dir / "state.unit_damage.parquet").unlink()
    rep_hits = diagnose.diagnose_runs(
        tmp_path / "run",
        unit_meta=UNIT_META,
        role_lookup=ROLE_LOOKUP,
    )
    assert rep_hits["candidate"]["fights"]["by_bucket"]["air:skirmish"]["count"] == 0
    assert rep_hits["candidate"]["fights"]["by_bucket"]["mixed:skirmish"]["count"] == 1
    assert rep_hits["candidate"]["fights"]["by_bucket"]["unknown:skirmish"]["count"] == 1


def test_death_fallback_uses_repeated_enemy_unit_damage(tmp_path: Path) -> None:
    """Unit first hit 40 s ago (in hits), hit again 5 s ago (in unit_damage), then crashing
    with unnamed destroyer is attributed to the enemy; noncombat causes stay excluded."""
    game_dir = _make_game(
        tmp_path / "run" / "g1",
        end_frame=15 * FPM,
        events=[
            # Unit 30 (armfig, value=140): first hit at 4800 (40 s before 6000), repeated hit
            # in unit_damage at 5850 (5 s before 6000), crashes at 6000 (by_team=-1, weapon=-8)
            (100, "created", 30, "armfig", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 30, "armfig", 0, 1000, 1000, None, -1, False, 0),
            (6000, "destroyed", 30, "armfig", 0, 1000, 1000, None, -1, False, -8),
            # Unit 31 (armfig): hit in unit_damage at 5850, self-destructs (-10) -> excluded!
            (100, "created", 31, "armfig", 0, 1020, 1000, None, -1, False, 0),
            (200, "finished", 31, "armfig", 0, 1020, 1000, None, -1, False, 0),
            (6000, "destroyed", 31, "armfig", 0, 1020, 1000, None, -1, False, -10),
            # Enemy armpw killed by us at 6020 (value=60)
            (100, "created", 40, "armpw", 8, 1050, 1000, None, -1, False, 0),
            (200, "finished", 40, "armpw", 8, 1050, 1000, None, -1, False, 0),
            (6020, "destroyed", 40, "armpw", 8, 1050, 1000, None, 0, False, 0),
        ],
    )
    _write_hits(
        game_dir,
        [
            # First hit on unit 30 was 40 s (1200 frames) before death -> outside 30 s hits window!
            (4800, 30, "armfig", 0, 1000, 1000, 8, "armpw", 20.0, False),
            (4800, 31, "armfig", 0, 1020, 1000, 8, "armpw", 20.0, False),
        ],
    )
    _write_unit_damage(
        game_dir,
        [
            # Repeated enemy hit 5 s before death (5850) in unit_damage
            (5850, 30, "armfig", 0, 40, "armpw", 8, 2, 100.0, 0.0),
            (5850, 31, "armfig", 0, 40, "armpw", 8, 2, 100.0, 0.0),
            (6000, 30, "armfig", 0, 40, "armpw", 8, 1, 50.0, 0.0),
        ],
    )
    _write_units(game_dir, [(5950, 30, "armfig", 0, 1000, 1000, 100)])

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    # Fight at 6000: unit 30 lost (140) vs enemy armpw killed (60) -> 60 / (140 + 60) = 30.0%!
    # (If unit 30 weren't attributed, exchange would be 100% or fight missing;
    # if self-destruct unit 31 were wrongly attributed, exchange would be 60 / 340 = 17.6%!)
    assert rep["candidate"]["fights"]["by_bucket"]["land:skirmish"]["local_exchange_pct"] == 30.0


def test_initial_army_snapshot_respects_sampled_convention(tmp_path: Path) -> None:
    """Under sampled='frame_end', initial army picks the snapshot strictly before first_f so
    opening casualties on first_f are not missing; under 'frame_start', first_f is valid."""
    for sampled, expected_arrived in (("frame_end", 50.0), ("frame_start", 200.0)):
        run_dir = tmp_path / sampled
        g = _make_game(
            run_dir / "g1",
            end_frame=15 * FPM,
            sampled=sampled,
            events=[
                (100, "created", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
                (200, "finished", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
            ],
        )
        _write_hits(g, [(6000, 1, "armmex", 0, 1000, 1000, 8, "armpw", 50.0, False)])
        _write_units(
            g,
            [
                # 5850: 4 armpw = 200m (before opening casualties on frame 6000)
                (5850, 50, "armpw", 0, 1050, 1000, 100),
                (5850, 51, "armpw", 0, 1060, 1000, 100),
                (5850, 52, "armpw", 0, 1070, 1000, 100),
                (5850, 53, "armpw", 0, 1080, 1000, 100),
                # 6000: only 1 armpw = 50m left (3 died on frame 6000!)
                (6000, 50, "armpw", 0, 1050, 1000, 100),
                # 6900 (+30s): 5 armpw = 250m
                (6900, 50, "armpw", 0, 1050, 1000, 100),
                (6900, 54, "armpw", 0, 1060, 1000, 100),
                (6900, 55, "armpw", 0, 1070, 1000, 100),
                (6900, 56, "armpw", 0, 1080, 1000, 100),
                (6900, 57, "armpw", 0, 1090, 1000, 100),
            ],
        )
        rep = diagnose.diagnose_runs(run_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
        assert (
            rep["candidate"]["fights"]["by_bucket"]["land:raid"]["net_local_army_change_30s_metal"]
            == expected_arrived
        )


def test_missing_enemy_snapshot_classified_unknown_not_skirmish(tmp_path: Path) -> None:
    """When no snapshot exists near fight end, enemy_value stays NULL and non-raid/non-commander
    fights report unknown engagement + coverage note instead of silently becoming skirmishes."""
    g = _make_game(
        tmp_path / "run" / "g1",
        end_frame=15 * FPM,
        events=[
            (100, "created", 1, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 1, "armpw", 0, 1000, 1000, None, -1, False, 0),
        ],
    )
    _write_hits(g, [(6000, 1, "armpw", 0, 1000, 1000, 8, "armpw", 50.0, False)])
    # Only snapshot is far away at frame 1000 (> 300 frames from 6000) -> f_last is NULL!
    _write_units(g, [(1000, 1, "armpw", 0, 1000, 1000, 100)])

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    fights = rep["candidate"]["fights"]
    assert fights["missing_enemy_snapshot_episodes"] == 1
    assert fights["by_bucket"]["land:skirmish"]["count"] == 0
    assert fights["by_bucket"]["all:unknown"]["count"] == 1
    assert any("lacked a usable unit snapshot" in s for s in rep["skipped_checks"])


def test_frame_start_reused_id_at_periodic_flush_and_final_partial_flush(
    tmp_path: Path,
) -> None:
    """Under sampled='frame_start', periodic flush at F covers [F-D, F-1] (excluding F) so
    a reused ID born at F never makes the preceding victim's lethal damage ambiguous, while
    the final partial flush at last_frame covers [(last_frame//D)*D, last_frame] inclusively."""
    last_frame = 6045  # non-multiple of damage_frames=30 -> final partial flush [6030, 6045]
    game_dir = _make_game(
        tmp_path / "run" / "g1",
        end_frame=last_frame,
        sampled="frame_start",
        damage_frames=30,
        events=[
            # Unit 10 (life 1, armpw) at (9000, 9000): dies at 6010 with unnamed destroyer (-8);
            # ID 10 reused as SAME (team=0, unit_def=armpw) at periodic flush frame F=6030
            # at (1000, 1000) and destroyed at 6045 by enemy team 8.
            (100, "created", 10, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (200, "finished", 10, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (6010, "destroyed", 10, "armpw", 0, 9000, 9000, None, -1, False, -8),
            (6030, "created", 10, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (6035, "finished", 10, "armpw", 0, 1000, 1000, None, -1, False, 0),
            (6045, "destroyed", 10, "armpw", 0, 1000, 1000, None, 8, False, 0),
            # Enemy armpw killed near East fight (9000, 9000) so East exchange = 60/(60+60)=50%
            # ONLY if life 1's unnamed death is credited via periodic flush [6000, 6029]!
            (100, "created", 20, "armpw", 8, 9050, 9000, None, -1, False, 0),
            (200, "finished", 20, "armpw", 8, 9050, 9000, None, -1, False, 0),
            (6020, "destroyed", 20, "armpw", 8, 9050, 9000, None, 0, False, 0),
        ],
    )
    _write_hits(
        game_dir,
        [
            # First hit on life 1 was > 30s before death (outside hits fallback window)
            (4000, 10, "armpw", 0, 9000, 9000, 8, "armpw", 5.0, False),
            # West fight anchor at 6040 on life 2 (born at 6030)
            (6040, 10, "armpw", 0, 1000, 1000, 8, "armpw", 5.0, False),
        ],
    )
    _write_positions(
        game_dir,
        [
            (5990, 10, 9000, 9000),
            (6035, 10, 1000, 1000),
        ],
    )
    _write_units(
        game_dir,
        [
            (6000, 10, "armpw", 0, 9000, 9000, 100),
            (6030, 10, "armpw", 0, 1000, 1000, 100),
        ],
    )
    _write_unit_damage(
        game_dir,
        [
            # Periodic frame_start flush at F=6030 -> [6000, 6029]: must match ONLY life 1
            # (excluding life 2 born at 6030!), classifying East fight as sea:skirmish
            # AND crediting life 1's unnamed death to team 8 (50.0% exchange)!
            (6030, 10, "armpw", 0, 90, "armpt", 8, 2, 500.0, 0.0),
            # Final partial flush at last_frame=6045 -> [6030, 6045]: must match ONLY life 2
            # (born at 6030, died at 6045), classifying West fight as air:skirmish!
            (6045, 10, "armpw", 0, 91, "armfig", 8, 2, 500.0, 0.0),
        ],
    )

    rep = diagnose.diagnose_runs(
        tmp_path / "run",
        unit_meta=UNIT_META,
        role_lookup=ROLE_LOOKUP,
    )
    buckets = rep["candidate"]["fights"]["by_bucket"]
    assert buckets["sea:skirmish"]["count"] == 1
    assert buckets["sea:skirmish"]["local_exchange_pct"] == 50.0
    assert buckets["air:skirmish"]["count"] == 1
    assert buckets["air:skirmish"]["local_exchange_pct"] == 0.0


def test_first_available_frame_end_snapshot_at_first_f_excluded_from_arrival(
    tmp_path: Path,
) -> None:
    """Under sampled='frame_end', if the earliest snapshot is at `first_f` (no strictly
    preceding snapshot `< first_f`), initial army stays NULL and the arrival observation is
    excluded with a partial-coverage note; under 'frame_start', `first_f` remains valid."""
    for sampled, expect_arrived, expect_obs in (("frame_end", None, 0), ("frame_start", 100.0, 1)):
        run_dir = tmp_path / sampled
        g = _make_game(
            run_dir / "g1",
            end_frame=15 * FPM,
            sampled=sampled,
            events=[
                (100, "created", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
                (200, "finished", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
            ],
        )
        _write_hits(g, [(6000, 1, "armmex", 0, 1000, 1000, 8, "armpw", 50.0, False)])
        # Earliest snapshot in the entire game is AT first_f = 6000 (no snapshot < 6000!)
        _write_units(
            g,
            [
                (6000, 50, "armpw", 0, 1050, 1000, 100),
                (6900, 50, "armpw", 0, 1050, 1000, 100),
                (6900, 51, "armpw", 0, 1060, 1000, 100),
                (6900, 52, "armpw", 0, 1070, 1000, 100),
            ],
        )
        rep = diagnose.diagnose_runs(run_dir, unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
        fights = rep["candidate"]["fights"]
        assert fights["by_bucket"]["land:raid"]["net_local_army_change_30s_metal"] == expect_arrived
        assert fights["by_bucket"]["land:raid"]["arrival_observed_count"] == expect_obs
        assert fights["arrival_observed_episodes"] == expect_obs
        assert fights["missing_arrival_episodes"] == 1 - expect_obs
        partial_metrics = {
            (p["arm"], p["metric"]): (p["observed"], p["eligible"]) for p in rep["partial_coverage"]
        }
        if expect_obs == 0:
            assert partial_metrics[("candidate", "fight_arrival_episodes")] == (0, 1)
        else:
            assert ("candidate", "fight_arrival_episodes") not in partial_metrics


def test_mobile_tracks_duplicate_unit_frame_tie_breaker(tmp_path: Path) -> None:
    """Duplicate (unit_id, frame) track rows prefer positions.parquet over units.parquet,
    and within positions.parquet break ties deterministically by earlier file_row_number."""
    game_dir = _make_game(
        tmp_path / "run" / "g1",
        end_frame=15 * FPM,
        events=[
            # Static extractor at Fight A so Fight A is an eco_raid while Fight B is a skirmish
            (100, "created", 9, "armmex", 0, 9000, 9000, None, -1, False, 0),
            (200, "finished", 9, "armmex", 0, 9000, 9000, None, -1, False, 0),
            # Unit 10 (mobile armpw) born at (5000, 5000)
            (100, "created", 10, "armpw", 0, 5000, 5000, None, -1, False, 0),
            (200, "finished", 10, "armpw", 0, 5000, 5000, None, -1, False, 0),
            # Unit 11 (mobile armpw) born at (5000, 5000)
            (100, "created", 11, "armpw", 0, 5000, 5000, None, -1, False, 0),
            (200, "finished", 11, "armpw", 0, 5000, 5000, None, -1, False, 0),
        ],
    )
    _write_hits(
        game_dir,
        [
            # Fight A at (9000, 9000) is an eco_raid; Fight B at (1000, 1000) is a skirmish.
            (6000, 9, "armmex", 0, 9000, 9000, 8, "armpt", 10.0, False),
            (6000, 10, "armpw", 0, 9000, 9000, 8, "armpw", 10.0, False),
            (6000, 11, "armpw", 0, 1000, 1000, 8, "armpw", 10.0, False),
        ],
    )
    # Unit 10 has duplicate (10, 6000) in positions.parquet: row 0 is (9000, 9000),
    # row 1 is (1000, 1000). Earlier file_row_number MUST win -> Fight A (eco_raid) gets sea!
    # Unit 11 has (11, 6000) at (1000, 1000) in positions.parquet AND at (9000, 9000) in
    # units.parquet -> positions.parquet MUST win -> Fight B (skirmish) gets air!
    _write_positions(
        game_dir,
        [
            (6000, 10, 9000, 9000),
            (6000, 10, 1000, 1000),
            (6000, 11, 1000, 1000),
        ],
    )
    _write_units(
        game_dir,
        [
            (5950, 10, "armpw", 0, 9000, 9000, 100),
            (6000, 10, "armpw", 0, 1000, 1000, 100),
            (6000, 11, "armpw", 0, 9000, 9000, 100),
        ],
    )
    _write_unit_damage(
        game_dir,
        [
            (6030, 10, "armpw", 0, 90, "armpt", 8, 1, 500.0, 0.0),
            (6030, 11, "armpw", 0, 91, "armfig", 8, 1, 500.0, 0.0),
        ],
    )

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    buckets = rep["candidate"]["fights"]["by_bucket"]
    assert buckets["sea:raid"]["count"] == 1
    assert buckets["air:skirmish"]["count"] == 1
    assert buckets["air:raid"]["count"] == 0
    assert buckets["sea:skirmish"]["count"] == 0
    assert buckets["mixed:raid"]["count"] == 0
    assert buckets["mixed:skirmish"]["count"] == 0


def test_symmetric_fight_clustering_swapping_our_ally_sums_to_100(tmp_path: Path) -> None:
    """Swapping our_ally=0 vs our_ally=1 produces identical fight clusters, domains, and
    engagement buckets with complementary exchanges summing to 100.0%."""
    events = [
        # Fight 1 (West, frame 6000): Side 0 raids Side 1's extractor (only Side 1 takes damage!)
        (100, "created", 1, "armmex", 8, 1000, 1000, None, -1, False, 0),
        (200, "finished", 1, "armmex", 8, 1000, 1000, None, -1, False, 0),
        (6100, "destroyed", 1, "armmex", 8, 1000, 1000, None, 0, False, 0),
        # Fight 2 (East, frame 12000): Mutual skirmish (Side 0 loses 1 armpw=60, Side 1 loses 3=180)
        (100, "created", 2, "armpw", 0, 9000, 9000, None, -1, False, 0),
        (200, "finished", 2, "armpw", 0, 9000, 9000, None, -1, False, 0),
        (12100, "destroyed", 2, "armpw", 0, 9000, 9000, None, 8, False, 0),
        *[(100, "created", i, "armpw", 8, 9050, 9000, None, -1, False, 0) for i in range(3, 6)],
        *[(200, "finished", i, "armpw", 8, 9050, 9000, None, -1, False, 0) for i in range(3, 6)],
        *[(12120, "destroyed", i, "armpw", 8, 9050, 9000, None, 0, False, 0) for i in range(3, 6)],
    ]
    hits = [
        (6000, 1, "armmex", 8, 1000, 1000, 0, "armpw", 100.0, False),
        (12000, 2, "armpw", 0, 9000, 9000, 8, "armpw", 100.0, False),
        (12010, 3, "armpw", 8, 9050, 9000, 0, "armpw", 100.0, False),
    ]
    units = [
        (5950, 50, "armpw", 0, 1050, 1000, 100),
        (11950, 2, "armpw", 0, 9000, 9000, 100),
        (11950, 3, "armpw", 8, 9050, 9000, 100),
    ]
    unit_damage = [
        (6030, 1, "armmex", 8, 50, "armpw", 0, 1, 200.0, 0.0),
        (12030, 2, "armpw", 0, 3, "armpw", 8, 1, 100.0, 0.0),
        (12030, 3, "armpw", 8, 2, "armpw", 0, 1, 300.0, 0.0),
    ]
    g = _make_game(tmp_path / "run" / "g1", end_frame=15 * FPM, events=events)
    _write_hits(g, hits)
    _write_units(g, units)
    _write_unit_damage(g, unit_damage)

    teams_info = [
        {"team": idx, "ally_team": 0 if idx < 8 else 1, "role": "front"} for idx in range(16)
    ]
    with diagnose.views_sql.temporary_database(threads=2, memory_limit="2GB") as con:
        diagnose.views_sql.table_of(con, "unit_meta", UNIT_META)
        side0 = diagnose_sql.analyze_state_tables(
            con, g / "state", teams_info=teams_info, last_frame=15 * FPM, our_ally=0
        )
        side1 = diagnose_sql.analyze_state_tables(
            con, g / "state", teams_info=teams_info, last_frame=15 * FPM, our_ally=1
        )

    assert len(side0["fights"]) == len(side1["fights"]) == 2
    for ep0, ep1 in zip(side0["fights"], side1["fights"], strict=True):
        assert ep0["domain"] == ep1["domain"] == "land"
        assert ep0["engagement"] == ep1["engagement"]
        total0 = ep0["ally_lost_value"] + ep0["killed_value"]
        total1 = ep1["ally_lost_value"] + ep1["killed_value"]
        assert total0 == total1 > 0
        ex0 = 100.0 * ep0["killed_value"] / total0
        ex1 = 100.0 * ep1["killed_value"] / total1
        assert ex0 + ex1 == pytest.approx(100.0)


def test_fight_classification_major_push_precedes_eco_raid(tmp_path: Path) -> None:
    """Major Push (>=3k army and >=2k total loss) takes precedence over economy hits,
    Commander takes precedence over Major Push, and structures lost stay reported in all buckets."""
    events = [
        # Fight 1 (West, frame 6000): Major Push with 4k enemy army AND armmex destroyed:
        # 1 armmex (60) + 1 armalab (3300) = 3360 loss value; 20 enemy armpt (4000m).
        (100, "created", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
        (200, "finished", 1, "armmex", 0, 1000, 1000, None, -1, False, 0),
        (6100, "destroyed", 1, "armmex", 0, 1000, 1000, None, 8, False, 0),
        (100, "created", 2, "armalab", 0, 1050, 1000, None, -1, False, 0),
        (200, "finished", 2, "armalab", 0, 1050, 1000, None, -1, False, 0),
        (6150, "destroyed", 2, "armalab", 0, 1050, 1000, None, 8, False, 0),
        # Fight 2 (East, frame 12000): Small fight where static defense armllt is destroyed -> raid!
        (100, "created", 3, "armllt", 0, 9000, 9000, None, -1, False, 0),
        (200, "finished", 3, "armllt", 0, 9000, 9000, None, -1, False, 0),
        (12100, "destroyed", 3, "armllt", 0, 9000, 9000, None, 8, False, 0),
        # Fight 3 (North, frame 18000): Commander hit + 4k enemy army + armalab destroyed ->
        # Commander Under Fire takes precedence over Major Push!
        (0, "created", 4, "armcom", 0, 5000, 1000, None, -1, False, 0),
        (0, "finished", 4, "armcom", 0, 5000, 1000, None, -1, False, 0),
        (100, "created", 5, "armalab", 0, 5050, 1000, None, -1, False, 0),
        (200, "finished", 5, "armalab", 0, 5050, 1000, None, -1, False, 0),
        (18100, "destroyed", 5, "armalab", 0, 5050, 1000, None, 8, False, 0),
    ]
    g = _make_game(tmp_path / "run" / "g1", end_frame=15 * FPM, events=events)
    _write_hits(
        g,
        [
            (6000, 1, "armmex", 0, 1000, 1000, 8, "armpw", 100.0, False),
            (6050, 2, "armalab", 0, 1050, 1000, 8, "armpw", 500.0, False),
            (12000, 3, "armllt", 0, 9000, 9000, 8, "armpw", 100.0, False),
            (18000, 4, "armcom", 0, 5000, 1000, 8, "armpw", 100.0, False),
            (18020, 5, "armalab", 0, 5050, 1000, 8, "armpw", 500.0, False),
        ],
    )
    _write_units(
        g,
        [
            # 20 enemy armpt = 4000 metal at Fight 1 (West) near fight end (6050)
            *[(6000, 100 + i, "armpt", 8, 1020, 1000, 100) for i in range(20)],
            # 1 enemy armpw = 50 metal at Fight 2 (East)
            (11950, 200, "armpw", 8, 9020, 9000, 100),
            # 20 enemy armpt = 4000 metal at Fight 3 (North) near fight end (18020)
            *[(18000, 300 + i, "armpt", 8, 5020, 1000, 100) for i in range(20)],
        ],
    )

    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    buckets = rep["candidate"]["fights"]["by_bucket"]
    assert buckets["land:push"]["count"] == 1
    assert buckets["land:push"]["extractors_lost_per_engagement"] == 1.0
    assert buckets["land:push"]["structures_lost_per_engagement"] == 2.0
    # Fight 2 had armllt (defence, static) destroyed with small army -> Eco Raid!
    assert buckets["land:raid"]["count"] == 1
    assert buckets["land:raid"]["structures_lost_per_engagement"] == 1.0
    # Fight 3 had commander + 4k army + 3300 loss -> Commander Under Fire beats Major Push!
    assert buckets["all:commander"]["count"] == 1
    assert buckets["all:commander"]["structures_lost_per_engagement"] == 1.0


def test_commander_losses_exclude_self_destruct_lua_and_same_ally(tmp_path: Path) -> None:
    """Combat-only commander losses exclude self-destruct (-10), Lua removal (-21),
    and same-ally friendly fire, while keeping enemy kills and combat crashes (-8)."""
    _make_game(
        tmp_path / "run" / "g1",
        end_frame=20 * FPM,
        events=[
            # Team 0 (front): self-destruct (-10) at 5m -> EXCLUDED!
            (0, "created", 1, "armcom", 0, 100, 100, None, -1, False, 0),
            (0, "finished", 1, "armcom", 0, 100, 100, None, -1, False, 0),
            (5 * FPM, "destroyed", 1, "armcom", 0, 100, 100, None, -1, False, -10),
            # Team 6 (tech): Lua script removal (-21) at 19m -> EXCLUDED!
            (0, "created", 2, "armcom", 6, 200, 200, None, -1, False, 0),
            (0, "finished", 2, "armcom", 6, 200, 200, None, -1, False, 0),
            (19 * FPM, "destroyed", 2, "armcom", 6, 200, 200, None, -1, False, -21),
            # Team 7 (air): friendly fire by teammate team 1 -> EXCLUDED!
            (0, "created", 3, "armcom", 7, 300, 300, None, -1, False, 0),
            (0, "finished", 3, "armcom", 7, 300, 300, None, -1, False, 0),
            (8 * FPM, "destroyed", 3, "armcom", 7, 300, 300, None, 1, False, 0),
            # Team 1 (front): enemy combat kill (by_team=8, weapon=0) at 12m -> INCLUDED!
            (0, "created", 4, "armcom", 1, 400, 400, None, -1, False, 0),
            (0, "finished", 4, "armcom", 1, 400, 400, None, -1, False, 0),
            (12 * FPM, "destroyed", 4, "armcom", 1, 400, 400, None, 8, False, 0),
            # Team 2 (front): unnamed combat crash (-8) at 15m -> INCLUDED!
            (0, "created", 5, "armcom", 2, 500, 500, None, -1, False, 0),
            (0, "finished", 5, "armcom", 2, 500, 500, None, -1, False, 0),
            (15 * FPM, "destroyed", 5, "armcom", 2, 500, 500, None, -1, False, -8),
        ],
    )
    rep = diagnose.diagnose_runs(tmp_path / "run", unit_meta=UNIT_META, role_lookup=ROLE_LOOKUP)
    assert rep["candidate"]["milestones_min"]["ours"]["first_com_lost"]["p50"] == 12.0
    overall = rep["candidate"]["match_results"]["Overall"]
    assert overall["own_commanders_lost_per_game"] == 2.0
    roles = rep["candidate"]["roles_by_map"]["ours"]["All That Glitters v2.2.3"]
    assert roles["tech"]["commanders_lost_per_seat_per_game"] == 0.0
    assert roles["air"]["commanders_lost_per_seat_per_game"] == 0.0
    assert roles["front"]["commanders_lost_per_game"] == 2.0
