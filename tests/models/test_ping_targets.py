"""Tests for `reason8/army/sql/general/11_ping_targets.sql`."""

from pathlib import Path

import polars as pl
import pytest

from reason8.analysis.unit_classes import ARMY, SCOUT
from reason8.army.general_data import (
    ANSWER_SETTINGS,
    CELL,
    FIGHTER,
    FILES,
    HORIZONS,
    KNOWLEDGE_SETTINGS,
    MOMENT_KINDS,
    PING_SETTINGS,
    SETTINGS,
    load_sight_entries,
    run_files,
)
from reason8.context import views_sql
from reason8.context.army_loader import CLASS_INDEX
from reason8.context.army_views_sql import set_numbering

MATCH = 1
COLUMNS = 4
ROWS = 4
MAP_SIZE = COLUMNS * CELL
END = 6000
KINDS = pl.DataFrame(
    [
        ("tank", "assault", 600.0, False, None, 1, 300.0, False),
        ("raider", "raider", 500.0, False, None, 1, 250.0, False),
        ("scout", "scout", 1200.0, False, None, 1, 200.0, False),
        ("mex", "structure", 50.0, True, "extractors", 1, 0.0, False),
        ("factory", "factory", 600.0, False, "production", 1, 0.0, False),
        ("builder", "builder", 150.0, False, None, 1, 0.0, False),
        ("com", "commander", 2000.0, False, None, 1, 300.0, False),
        ("tower", "defence", 1200.0, False, "towers", 1, 400.0, False),
    ],
    schema={
        "unit_def": pl.String,
        "class": pl.String,
        "metal": pl.Float32,
        "extractor": pl.Boolean,
        "building": pl.String,
        "tech": pl.Int8,
        "range": pl.Float32,
        "map_weapon": pl.Boolean,
    },
    orient="row",
).with_columns(shown_as=pl.lit(None, pl.String))


def _write(path: Path, rows: list[tuple], schema: dict) -> str:
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path)
    return str(path)


def _run_ping_targets(
    tmp_path: Path,
    *,
    moments: list[tuple[int, int]],
    units: list[tuple] = (),
    positions: list[tuple] = (),
    hurt: list[tuple] = (),
) -> pl.DataFrame:
    """Run `01_timelines`..`03_snapshots` and `11_ping_targets.sql` on synthetic tables.

    `moments` are ``(frame, team)`` pairs for teams 0 (ally team 0) and 1 (ally team 1).
    """
    teams = [(MATCH, 0, 0, MAP_SIZE, MAP_SIZE), (MATCH, 1, 1, MAP_SIZE, MAP_SIZE)]
    base_units = [
        (MATCH, 900, "com", 0, 500, 500, 0, 0, None, True),
        (MATCH, 901, "com", 1, 3500, 3500, 0, 0, None, True),
        *units,
    ]
    files = {
        "units_file": _write(
            tmp_path / "units.parquet",
            base_units,
            {
                "match_id": pl.Int64,
                "unit_id": pl.Int32,
                "unit_def": pl.String,
                "team": pl.Int16,
                "x": pl.Int16,
                "z": pl.Int16,
                "from_frame": pl.Int32,
                "finished_frame": pl.Int32,
                "until_frame": pl.Int32,
                "moves": pl.Boolean,
            },
        ),
        "positions_file": _write(
            tmp_path / "positions.parquet",
            list(positions),
            {
                "match_id": pl.Int64,
                "unit_id": pl.Int32,
                "frame": pl.Int32,
                "x": pl.Int16,
                "z": pl.Int16,
                "health_pct": pl.Int16,
            },
        ),
        "sight_file": _write(
            tmp_path / "sight.parquet",
            [],
            {
                "match_id": pl.Int64,
                "unit_id": pl.Int32,
                "ally_team": pl.Int16,
                "sense": pl.String,
                "from_frame": pl.Int32,
                "until_frame": pl.Int32,
            },
        ),
        "teams_file": _write(
            tmp_path / "teams.parquet",
            teams,
            {
                "match_id": pl.Int64,
                "team": pl.Int16,
                "ally_team": pl.Int16,
                "map_x": pl.Int32,
                "map_z": pl.Int32,
            },
        ),
        "start_spots_file": _write(
            tmp_path / "start_spots.parquet",
            [(MATCH, 0, 0, 500.0, 500.0), (MATCH, 1, 1, 3500.0, 3500.0)],
            {
                "match_id": pl.Int64,
                "side": pl.Int16,
                "spot": pl.Int16,
                "x": pl.Float32,
                "z": pl.Float32,
            },
        ),
        "threats_file": _write(
            tmp_path / "threats.parquet",
            [],
            {
                "match_id": pl.Int64,
                "player_slot": pl.Int16,
                "frame": pl.Int32,
                "kind": pl.String,
                "x": pl.Float32,
                "z": pl.Float32,
                "enemy_metal": pl.Float32,
            },
        ),
        "hurt_file": _write(
            tmp_path / "hurt.parquet",
            list(hurt),
            {
                "match_id": pl.Int64,
                "frame": pl.Int32,
                "unit_id": pl.Int32,
                "team": pl.Int16,
                "x": pl.Float32,
                "z": pl.Float32,
                "how": pl.String,
                "class": pl.String,
                "metal": pl.Float32,
                "moves": pl.Boolean,
            },
        ),
    }
    visibility = pl.DataFrame(
        [],
        schema={
            "unit_id": pl.Int32,
            "ally_team": pl.Int16,
            "sense": pl.String,
            "entered": pl.Boolean,
            "frame": pl.Int32,
            "x": pl.Float32,
            "z": pl.Float32,
        },
    )
    variables = {
        **files,
        **SETTINGS,
        **KNOWLEDGE_SETTINGS,
        **ANSWER_SETTINGS,
        **PING_SETTINGS,
        "game": MATCH,
        "game_end_frame": END,
        "last_frame": END,
        "end_frame": END,
        "columns": COLUMNS,
        "rows": ROWS,
        "horizons": list(HORIZONS),
        "army_classes": [name for name in ARMY if name != SCOUT] + [FIGHTER],
        "moment_kinds": list(MOMENT_KINDS),
    }
    with views_sql.connect(threads=2, memory_limit="1GB") as connection:
        set_numbering(
            connection,
            KINDS["unit_def"].to_list(),
            [
                CLASS_INDEX.get("air" if name == FIGHTER else name, CLASS_INDEX["other"])
                for name in KINDS["class"]
            ],
        )
        views_sql.table_of(connection, "kinds", KINDS)
        for name, value in variables.items():
            connection.execute(f"set variable {name} = ?", [value])
        load_sight_entries(connection, visibility)
        run_files(connection, FILES[:4])
        chosen = pl.DataFrame(moments, schema={"frame": pl.Int32, "team": pl.Int16}, orient="row")
        views_sql.table_of(connection, "chosen", chosen)
        connection.execute(
            "create or replace temp table moments as "
            "select chosen.frame, chosen.team, teams.ally_team "
            "from chosen join teams using (team)"
        )
        run_files(connection, ["11_ping_targets.sql"])
        return pl.from_arrow(
            connection.sql(
                "select * from ping_targets order by name, ally_team, frame, cx, cz"
            ).to_arrow_table()
        )


def _cells_of(targets: pl.DataFrame, name: str, ally_team: int, frame: int) -> set[tuple[int, int]]:
    rows = targets.filter(
        (pl.col("name") == name) & (pl.col("ally_team") == ally_team) & (pl.col("frame") == frame)
    )
    return set(zip(rows["cx"].to_list(), rows["cz"].to_list(), strict=True))


def test_need_help_requires_threshold_ratio_window_and_neighbourhood(tmp_path):
    # Ally team 0 loses 1000 metal of buildings in cell (0, 0) at frame 1500
    # and enemy loses 500 metal in neighbour cell (1, 1) at frame 2400: exact 2:1 ratio
    # in cell (0, 0) and (0, 1)/(1, 0)/(1, 1), while cell (2, 2) only sees enemy's 500.
    # Also add an ally loss of 1000 at frame 900 (at the moment, not strictly after)
    # and one at frame 2701 (outside 900 + 1800) in cell (3, 3): neither may trigger.
    hurt = [
        (MATCH, 1500, 1, 0, 500.0, 500.0, "lost", "structure", 1000.0, False),
        (MATCH, 2400, 2, 1, 1500.0, 1500.0, "lost", "assault", 500.0, True),
        (MATCH, 900, 3, 0, 3500.0, 3500.0, "lost", "assault", 1500.0, True),
        (MATCH, 2701, 4, 0, 3500.0, 3500.0, "lost", "assault", 1500.0, True),
        # Damaged (not lost) must not count toward need_help.
        (MATCH, 1200, 5, 0, 3500.0, 500.0, "damaged", "assault", 2000.0, True),
    ]
    targets = _run_ping_targets(tmp_path, moments=[(900, 0), (900, 1)], hurt=hurt)

    # Cell (0, 0)'s 3x3 neighbourhood covers {(0, 0), (0, 1), (1, 0), (1, 1)} (clamped at edge).
    assert _cells_of(targets, "need_help", 0, 900) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert _cells_of(targets, "need_help", 1, 900) == set()


def test_need_help_suppresses_when_enemy_loses_more_than_half(tmp_path):
    hurt = [
        (MATCH, 1500, 1, 0, 1500.0, 1500.0, "lost", "assault", 1000.0, True),
        (MATCH, 1600, 2, 1, 1500.0, 1500.0, "lost", "assault", 501.0, True),
    ]
    targets = _run_ping_targets(tmp_path, moments=[(900, 0)], hurt=hurt)
    assert _cells_of(targets, "need_help", 0, 900) == set()


def test_enemy_weak_checks_army_loss_and_every_future_snapshot(tmp_path):
    # Frame 1805 (off-snapshot event): enemy lost 1000 metal of assault at 1805 in (1, 1).
    # That tank was still alive at snapshot 1800, which is before the moment and must NOT
    # disqualify enemy_weak at frame 1805.
    # Ally holds 1200 metal in (1, 1) from 0..4000; enemy has 600 metal (exact 0.5 share)
    # in (1, 1) from 1805..4000 -> stays weak, with its extractor there to attack.
    units = [
        (MATCH, 1, "mex", 1, 1500, 1500, 0, 0, None, False),
        (MATCH, 10, "tank", 1, 1500, 1500, 0, 0, 1805, True),
        (MATCH, 11, "tank", 1, 1500, 1500, 0, 0, 4000, True),
        (MATCH, 20, "tank", 0, 1500, 1500, 0, 0, 4000, True),
        (MATCH, 21, "tank", 0, 1500, 1500, 0, 0, 4000, True),
    ]
    hurt = [
        (MATCH, 1805, 10, 1, 1500.0, 1500.0, "lost", "assault", 1000.0, True),
        # Non-army losses (scout + defence) at (3, 3) must NOT qualify as enemy_weak.
        (MATCH, 1800, 30, 1, 3500.0, 3500.0, "lost", "scout", 1200.0, True),
        (MATCH, 1800, 31, 1, 3500.0, 3500.0, "lost", "defence", 1200.0, False),
    ]
    targets = _run_ping_targets(tmp_path, moments=[(1805, 0)], units=units, hurt=hurt)

    expected = {(cx, cz) for cx in (0, 1, 2) for cz in (0, 1, 2)}
    assert _cells_of(targets, "enemy_weak", 0, 1805) == expected


def test_enemy_weak_fails_if_enemy_reinforces_at_any_snapshot_in_window(tmp_path):
    # Enemy loses 1000 metal at frame 1500 in (1, 1); ally has 600 metal there.
    # An enemy reinforcement tank (600 metal > 0.5 * 600) is alive only across snapshot 2400,
    # then dies before 2550 -> one snapshot breaks `bool_and`, disqualifying (1, 1).
    units = [
        (MATCH, 1, "mex", 1, 1500, 1500, 0, 0, None, False),
        (MATCH, 20, "tank", 0, 1500, 1500, 0, 0, 4000, True),
        (MATCH, 11, "tank", 1, 1500, 1500, 2300, 2300, 2500, True),
    ]
    hurt = [(MATCH, 1500, 10, 1, 1500.0, 1500.0, "lost", "assault", 1000.0, True)]
    targets = _run_ping_targets(tmp_path, moments=[(1800, 0)], units=units, hurt=hurt)

    assert (1, 1) not in _cells_of(targets, "enemy_weak", 0, 1800)


def test_enemy_weak_fires_when_neither_side_has_army_left(tmp_path):
    units = [(MATCH, 1, "mex", 1, 500, 500, 0, 0, None, False)]
    hurt = [(MATCH, 1500, 10, 1, 500.0, 500.0, "lost", "assault", 1000.0, True)]
    targets = _run_ping_targets(tmp_path, moments=[(1800, 0)], units=units, hurt=hurt)

    assert _cells_of(targets, "enemy_weak", 0, 1800) == {(0, 0), (0, 1), (1, 0), (1, 1)}


@pytest.mark.parametrize(
    ("enemy_unit", "expected"),
    [
        pytest.param(None, set(), id="nothing-left"),
        pytest.param(("tank", 500, 500, 0, 0, None, True), set(), id="a-lone-attacker"),
        pytest.param(("mex", 500, 500, 0, 5000, None, False), set(), id="unfinished"),
        pytest.param(("mex", 500, 500, 0, 0, 1700, False), set(), id="already-destroyed"),
        pytest.param(("mex", 3500, 3500, 0, 0, None, False), set(), id="structure-elsewhere"),
        pytest.param(
            ("mex", 2500, 500, 0, 0, None, False), {(1, 0), (1, 1)}, id="structure-beside"
        ),
    ],
)
def test_enemy_weak_needs_an_enemy_structure_to_attack(tmp_path, enemy_unit, expected):
    # An attack worth 1000 broke on the allied base in (0, 0), which 1800 of army holds.
    units = [
        (MATCH, 1, "factory", 0, 500, 500, 0, 0, None, False),
        (MATCH, 2, "mex", 0, 1500, 500, 0, 0, None, False),
        *((MATCH, unit, "tank", 0, 500, 500, 0, 0, None, True) for unit in (20, 21, 22)),
    ]
    if enemy_unit is not None:
        units.append((MATCH, 30, enemy_unit[0], 1, *enemy_unit[1:]))
    hurt = [(MATCH, 1500, 10, 1, 500.0, 500.0, "lost", "assault", 1000.0, True)]
    targets = _run_ping_targets(tmp_path, moments=[(1800, 0)], units=units, hurt=hurt)

    assert _cells_of(targets, "enemy_weak", 0, 1800) == expected


def test_enemy_coming_detects_approaching_force_and_excludes_already_near(tmp_path):
    # Allied extractor at (500, 500).
    # Two enemy raiders (500 metal each = 1000 total) stand at (2500, 500) (cell (2, 0),
    # 2000 units away from mex) at frame 900, and reach (1200, 500) (700 <= 1000 units from mex)
    # at frame 1500 (within 60 s).
    # A third enemy tank (600 metal) at (800, 500) is ALREADY within 1000 units of the mex
    # at frame 900, and a fourth (600 metal) at (800, 500) only approaches an allied commander
    # (not extractor/factory/builder) at (500, 3500) -> neither counts.
    units = [
        (MATCH, 1, "mex", 0, 500, 500, 0, 0, None, False),
        # Unfinished factory at (3500, 500) must not count as economy until finished.
        (MATCH, 2, "factory", 0, 3500, 500, 0, 5000, None, False),
        (MATCH, 10, "raider", 1, 2500, 500, 0, 0, None, True),
        (MATCH, 11, "raider", 1, 2500, 500, 0, 0, None, True),
        # Already within 1000 of mex at frame 900 (distance 300): excluded.
        (MATCH, 12, "tank", 1, 800, 500, 0, 0, None, True),
        (MATCH, 13, "tank", 1, 800, 500, 0, 0, None, True),
        # Scout approaching mex must not count (not is_army).
        (MATCH, 14, "scout", 1, 500, 2500, 0, 0, None, True),
        # Enemy tanks arriving too late (frame 2850 > 900 + 1800) must not count.
        (MATCH, 15, "tank", 1, 2500, 2500, 0, 0, None, True),
        (MATCH, 16, "tank", 1, 2500, 2500, 0, 0, None, True),
    ]
    positions = [
        (MATCH, 10, 1500, 1200, 500, 100),
        (MATCH, 11, 1500, 1200, 500, 100),
        (MATCH, 14, 1500, 500, 1000, 100),
        (MATCH, 15, 2850, 1200, 500, 100),
        (MATCH, 16, 2850, 1200, 500, 100),
    ]
    targets = _run_ping_targets(tmp_path, moments=[(900, 0)], units=units, positions=positions)

    # Raiders stand at cell (2, 0) at frame 900; 3x3 neighbourhood is cx in {1,2,3}, cz in {0,1}.
    expected = {(cx, cz) for cx in (1, 2, 3) for cz in (0, 1)}
    assert _cells_of(targets, "enemy_coming", 0, 900) == expected


def test_enemy_coming_triggers_for_finished_factory_and_builder_but_not_commander(tmp_path):
    # Commander at (500, 500) is always present from base_units.
    # Enemy tanks approach only the commander -> must NOT trigger.
    # Second pair approaches a finished builder at (3500, 500) -> MUST trigger.
    # Third pair approaches a finished factory at (3500, 3800) -> MUST trigger.
    units = [
        (MATCH, 1, "builder", 0, 3500, 500, 0, 0, None, True),
        (MATCH, 2, "factory", 0, 3500, 3800, 0, 0, None, False),
        # Approaching commander at (500, 500) from (500, 2500): excluded.
        (MATCH, 10, "tank", 1, 500, 2500, 0, 0, None, True),
        (MATCH, 11, "tank", 1, 500, 2500, 0, 0, None, True),
        # Approaching builder at (3500, 500) from (3500, 2500): included (1300 > 1000 from factory).
        (MATCH, 12, "tank", 1, 3500, 2500, 0, 0, None, True),
        (MATCH, 13, "tank", 1, 3500, 2500, 0, 0, None, True),
        # Approaching finished factory at (3500, 3800) from (1500, 3800): included.
        (MATCH, 14, "tank", 1, 1500, 3800, 0, 0, None, True),
        (MATCH, 15, "tank", 1, 1500, 3800, 0, 0, None, True),
    ]
    positions = [
        (MATCH, 10, 1500, 500, 600, 100),
        (MATCH, 11, 1500, 500, 600, 100),
        (MATCH, 12, 1500, 3500, 1400, 100),
        (MATCH, 13, 1500, 3500, 1400, 100),
        (MATCH, 14, 1500, 2600, 3800, 100),
        (MATCH, 15, 1500, 2600, 3800, 100),
    ]
    targets = _run_ping_targets(tmp_path, moments=[(900, 0)], units=units, positions=positions)

    # Tanks 12-13 stand at (3, 2); tanks 14-15 stand at (1, 3).
    from_builder = {(cx, cz) for cx in (2, 3) for cz in (1, 2, 3)}
    from_factory = {(cx, cz) for cx in (0, 1, 2) for cz in (2, 3)}
    assert _cells_of(targets, "enemy_coming", 0, 900) == from_builder | from_factory


def test_enemy_coming_uses_actual_moment_frame_and_full_60s_deadline(tmp_path):
    # Off-snapshot decision frame 1150 (previous snapshot 1050, next 1200, deadline 2950).
    # 1. False-positive regression: tanks 10-11 entered reach of mex at (500, 500) at frame
    #    1140 (already near at 1150, not near at 1050) -> must NOT fire at 1150.
    # 2. False-negative regression: tanks 12-13 finished at frame 1100 at (3500, 2500) and
    #    enter reach of builder at (3500, 500) at frame 1170 -> MUST fire at 1150.
    # 3. Final-window boundary: tanks 14-15 stand at (500, 3500) at 1150 and reach mex at
    #    (500, 1500) at frame 2940 (before 1150 + 1800 = 2950, after snapshot 2850) -> MUST fire.
    units = [
        (MATCH, 1, "mex", 0, 500, 500, 0, 0, None, False),
        (MATCH, 2, "builder", 0, 3500, 500, 0, 0, None, True),
        (MATCH, 3, "mex", 0, 500, 1500, 0, 0, None, False),
        # Case 1: starts far at (2500, 500), arrives near mex at frame 1140.
        (MATCH, 10, "tank", 1, 2500, 500, 0, 0, None, True),
        (MATCH, 11, "tank", 1, 2500, 500, 0, 0, None, True),
        # Case 2: finished at frame 1100 at (3500, 2500), arrives near builder at frame 1170.
        (MATCH, 12, "tank", 1, 3500, 2500, 1000, 1100, None, True),
        (MATCH, 13, "tank", 1, 3500, 2500, 1000, 1100, None, True),
        # Case 3: far at (500, 3500) at 1150, arrives near mex 3 at frame 2940 (<= 2950).
        (MATCH, 14, "tank", 1, 500, 3500, 0, 0, None, True),
        (MATCH, 15, "tank", 1, 500, 3500, 0, 0, None, True),
    ]
    positions = [
        (MATCH, 10, 1140, 800, 500, 100),
        (MATCH, 11, 1140, 800, 500, 100),
        (MATCH, 12, 1170, 3500, 1200, 100),
        (MATCH, 13, 1170, 3500, 1200, 100),
        (MATCH, 14, 2940, 500, 2000, 100),
        (MATCH, 15, 2940, 500, 2000, 100),
    ]
    targets = _run_ping_targets(tmp_path, moments=[(1150, 0)], units=units, positions=positions)

    # Case 1 (at (0, 0) / (2, 0)) must NOT fire; Case 2 at (3, 2) and Case 3 at (0, 3) MUST fire.
    case2 = {(cx, cz) for cx in (2, 3) for cz in (1, 2, 3)}
    case3 = {(cx, cz) for cx in (0, 1) for cz in (2, 3)}
    assert _cells_of(targets, "enemy_coming", 0, 1150) == case2 | case3


def test_enemy_coming_is_independent_of_unrelated_decisions(tmp_path):
    # Enemy enters reach of mex at frame 1080 and leaves at 1170 (between snapshots 1050 and 1200).
    # Adding an opposing decision at frame 1110 must NOT change ally 0's target at frame 900.
    units = [
        (MATCH, 1, "mex", 0, 500, 500, 0, 0, None, False),
        (MATCH, 10, "tank", 1, 2500, 500, 0, 0, None, True),
        (MATCH, 11, "tank", 1, 2500, 500, 0, 0, None, True),
    ]
    positions = [
        (MATCH, 10, 1080, 800, 500, 100),
        (MATCH, 11, 1080, 800, 500, 100),
        (MATCH, 10, 1170, 2500, 500, 100),
        (MATCH, 11, 1170, 2500, 500, 100),
    ]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    alone = _run_ping_targets(tmp_path / "a", moments=[(900, 0)], units=units, positions=positions)
    with_other = _run_ping_targets(
        tmp_path / "b", moments=[(900, 0), (1110, 1)], units=units, positions=positions
    )
    assert _cells_of(alone, "enemy_coming", 0, 900) == set()
    assert _cells_of(with_other, "enemy_coming", 0, 900) == set()


def test_enemy_weak_catches_off_snapshot_reinforcement_at_deadline(tmp_path):
    # Decision at frame 1150 (deadline 2950): enemy lost 1000 metal at 1100 in (1, 1).
    # Ally holds 600 metal; enemy reinforcement (600 metal > 0.5 * 600) arrives at 2940
    # (after snapshot 2850, before exact deadline 2950) -> MUST suppress enemy_weak,
    # whereas arriving at 2960 (after deadline) MUST still emit enemy_weak.
    units = [
        (MATCH, 1, "mex", 1, 1500, 1500, 0, 0, None, False),
        (MATCH, 20, "tank", 0, 1500, 1500, 0, 0, 4000, True),
        (MATCH, 11, "tank", 1, 3500, 3500, 0, 0, 4000, True),
    ]
    hurt = [(MATCH, 1100, 10, 1, 1500.0, 1500.0, "lost", "assault", 1000.0, True)]
    (tmp_path / "before").mkdir()
    (tmp_path / "after").mkdir()
    suppressed = _run_ping_targets(
        tmp_path / "before",
        moments=[(1150, 0)],
        units=units,
        positions=[(MATCH, 11, 2940, 1500, 1500, 100)],
        hurt=hurt,
    )
    emitted = _run_ping_targets(
        tmp_path / "after",
        moments=[(1150, 0)],
        units=units,
        positions=[(MATCH, 11, 2960, 1500, 1500, 100)],
        hurt=hurt,
    )
    assert (1, 1) not in _cells_of(suppressed, "enemy_weak", 0, 1150)
    assert (1, 1) in _cells_of(emitted, "enemy_weak", 0, 1150)
