"""Tests for the answers to threats (`reason8.analysis.army.response_counts`)."""

import json
from pathlib import Path

import numpy as np
import polars as pl

from reason8.analysis import army
from reason8.context.entities import TIMELINES
from tests import synthetic

SECOND = army.SECOND


def test_commands_keep_unframed_orders_and_include_the_requested_last_frame(tmp_path):
    replay = "2026-11-01_00-00-00-000_Test Valley 1.0_2026.09.03"
    command = {"type": "cmd", "player": 0, "team": 0, "via": "COMMAND", "cmd": "STOP", "cmd_id": 0}
    selection = {"type": "select", "player": 0}
    last = army.SPAN_FRAMES
    document = synthetic.command_replay().doc
    document["meta"]["endFrame"] = last + 1
    document["events"] = [
        {**selection, "frame": None, "units": [1]},
        {**command, "frame": None},
        {**selection, "frame": last, "units": [2]},
        {**command, "frame": last},
        {**selection, "frame": last + 1, "units": [3]},
        {**command, "frame": last + 1},
    ]
    synthetic.write_tables(tmp_path, {replay: document})

    capped = army.read_commands(tmp_path, replay, until_frame=last)
    whole = army.read_commands(tmp_path, replay, until_frame=last + 1)
    assert capped.select("frame", "targets").rows() == [(None, [1]), (last, [2])]
    assert whole.select("frame", "targets").rows() == [(None, [1]), (last, [2]), (last + 1, [3])]


def orders(rows: list[dict]) -> dict[str, np.ndarray]:
    """Gestures of one player (team 1) in the arrays `response_counts` reads."""
    defaults = {
        "frame": 0,
        "team": 1,
        "n_army": 0,
        "n_builder": 0,
        "n_commander": 0,
        "n_factory": 0,
        "clicked": True,
        "target_x": np.nan,
        "target_z": np.nan,
        "units_x": np.nan,
        "units_z": np.nan,
        "command": "MOVE",
        "target_kind": "place",
        "build_class": "",
        "build_aa": False,
    }
    rows = sorted(
        ({**defaults, **row} for row in rows), key=lambda row: (row["team"], row["frame"])
    )
    found = {name: np.array([row[name] for row in rows]) for name in defaults}
    found["key"] = (found["team"].astype(np.int64) << 32) | found["frame"].astype(np.int64)
    return found


def test_answers_by_window_and_kind():
    threat = (1000.0, 1000.0)
    found = orders(
        [
            # army sent to the threat 3 s after it, by a click
            {
                "frame": 3 * SECOND,
                "n_army": 4,
                "target_x": 1100,
                "target_z": 1000,
                "units_x": 3000,
                "units_z": 3000,
            },
            # a builder near it moved away 20 s after
            {
                "frame": 20 * SECOND,
                "n_builder": 1,
                "target_x": 2500,
                "target_z": 1000,
                "units_x": 1050,
                "units_z": 1000,
            },
            # a defence ordered near it 40 s after, by a widget
            {
                "frame": 40 * SECOND,
                "n_builder": 1,
                "command": "BUILD",
                "build_class": "defence",
                "target_x": 900,
                "target_z": 1000,
                "clicked": False,
            },
            # an order in the frame of the threat is not an answer
            {"frame": 0, "n_army": 2, "target_x": 1000, "target_z": 1000},
            # too late
            {"frame": 61 * SECOND, "n_army": 2, "target_x": 1000, "target_z": 1000},
        ]
    )
    aa = np.zeros(found["frame"].size, bool)
    result = army.response_counts(found, 1, 0, *threat, aa)
    windows = dict(zip(army.WINDOWS_S, range(len(army.WINDOWS_S)), strict=True))
    assert result["army_toward"][windows[5]] == 1
    assert result["builder_away"][windows[15]] == 0
    assert result["builder_away"][windows[30]] == 1
    assert result["defence_near"][windows[30]] == 0
    assert result["defence_near"][windows[60]] == 1
    assert result["orders"][windows[60]] == 3
    assert result["answer_s"] == 3.0


def test_other_players_and_far_places_do_not_count():
    found = orders(
        [
            {"frame": 2 * SECOND, "team": 2, "n_army": 3, "target_x": 1000, "target_z": 1000},
            {
                "frame": 4 * SECOND,
                "n_army": 3,
                "target_x": 5000,
                "target_z": 5000,
                "units_x": 6000,
                "units_z": 6000,
            },
        ]
    )
    aa = np.zeros(found["frame"].size, bool)
    result = army.response_counts(found, 1, 0, 1000.0, 1000.0, aa)
    assert result["army"] == [1, 1, 1, 1]
    assert result["army_toward"] == [0, 0, 0, 0]
    assert result["answer_s"] is None


def test_a_unit_gone_without_a_destroyer_is_lost_only_when_an_enemy_hurt_it_before():
    def row(frame: int, unit_id: int, how: str, by_team: int) -> dict:
        return {"birth": 0, "frame": frame, "unit_id": unit_id, "how": how, "by_team": by_team}

    hurt = pl.DataFrame(
        [
            row(100, 1, "hit", 5),
            row(100 + 10 * SECOND, 1, "lost", -1),  # a crashed aircraft, shot just before
            row(200, 2, "hit", 5),
            row(200 + 40 * SECOND, 2, "lost", -1),  # hurt too long ago
            row(300, 3, "lost", -1),  # an extractor replaced by its upgrade
            row(400, 4, "lost", 6),  # destroyed by a named enemy
        ],
        schema_overrides={"by_team": pl.Int32},
    )
    found = army.lost_to_the_enemy(hurt)
    assert found.columns == hurt.columns
    lost = found.filter(pl.col("how") == "lost")
    assert dict(zip(lost["unit_id"], lost["by_team"], strict=True)) == {1: 5, 4: 6}
    assert found.filter(pl.col("how") == "hit").height == 2


LOSS_EXAMPLES = json.loads((Path(__file__).parents[1] / "models" / "army_losses.json").read_text())[
    "examples"
]


def test_the_army_table_counts_losses_as_the_examples_the_library_reads_alike():
    """tests/models/army_losses.json, which ai/native/test_army_state.cpp reads too: the
    state export names every destroyer, in sight of the team or not."""
    destroyed = 100 * SECOND
    by_team = {"enemy_in_sight": 2, "enemy_out_of_sight": 2, "teammate": 1, "none": -1}
    units = range(1, len(LOSS_EXAMPLES) + 1)
    tables = {
        name: pl.DataFrame([], schema=schema, orient="row") for name, schema in TIMELINES.items()
    }
    tables["units"] = pl.DataFrame(
        [(0, unit, "corak", 0, 0, 0, 0, 0, destroyed, True) for unit in units],
        schema=TIMELINES["units"],
        orient="row",
    )
    events = pl.DataFrame(
        [
            {
                "unit_id": unit,
                "team": 0,
                "frame": frame,
                "kind": kind,
                "by_team": by_team[example["destroyer"]] if kind == "destroyed" else -1,
                "reclaimed": kind == "destroyed" and example["weapon"] == "reclaim",
                "attacker": 8 if kind == "destroyed" and example["destroyer"] != "none" else -1,
                "x": 0,
                "z": 0,
            }
            for unit, example in zip(units, LOSS_EXAMPLES, strict=True)
            for frame, kind in [(0, "created"), (destroyed, "destroyed")]
        ]
    )
    hits = pl.DataFrame(
        [
            {
                "unit_id": unit,
                "frame": destroyed - example["hit_seconds_before"] * SECOND,
                "team": 0,
                "by_team": 2,
                "by_def": "corak",
                "by": 9,
                "x": 0,
                "z": 0,
            }
            for unit, example in zip(units, LOSS_EXAMPLES, strict=True)
            if example["hit_seconds_before"] is not None
        ]
    )
    game = army.Game(
        tables,
        {0: 0, 1: 0, 2: 1},
        {},
        ["corak"],
        [],
        pl.DataFrame(
            schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
        ),
        state={
            "events": events,
            "visibility": pl.DataFrame(
                schema={
                    "frame": pl.Int64,
                    "sense": pl.String,
                    "entered": pl.Boolean,
                    "unit_id": pl.Int64,
                    "ally_team": pl.Int64,
                }
            ),
        },
    )
    damage = pl.DataFrame(schema={"team": pl.Int32, "frame": pl.Int64, "by_team": pl.Int32})
    hurt = army.hurt_events(game, hits, events, damage, destroyed)
    lost = set(hurt.filter(pl.col("how") == "lost")["unit_id"].to_list())
    expected = {unit for unit, example in zip(units, LOSS_EXAMPLES, strict=True) if example["lost"]}
    assert {LOSS_EXAMPLES[unit - 1]["name"] for unit in lost} == {
        LOSS_EXAMPLES[unit - 1]["name"] for unit in expected
    }


def test_visible_enemies_lose_sight_between_position_samples():
    rows = {
        "units": [(0, 7, "corak", 0, 0, 0, 0, 0, None, True)],
        "places": [(0, 7, SECOND, 100, 200, 100, 100)],
        "sight": [(0, 7, 1, "los", 0, SECOND + 1)],
    }
    tables = {
        name: pl.DataFrame(rows.get(name, []), schema=schema, orient="row")
        for name, schema in TIMELINES.items()
    }
    events = pl.DataFrame({"unit_id": [7], "kind": ["created"], "frame": [0]})
    visibility = pl.DataFrame({"frame": [0, SECOND + 1], "entered": [True, False]}).with_columns(
        unit_id=7, ally_team=1, sense=pl.lit("los")
    )
    game = army.Game(
        tables,
        {0: 0, 1: 1},
        {},
        ["corak"],
        [],
        pl.DataFrame(
            schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
        ),
        state={"events": events, "visibility": visibility},
    )

    lives, x, z, los = game.visible_enemies(ally_team=1, frame=SECOND)
    np.testing.assert_array_equal(game.life_id[lives], [7])
    np.testing.assert_array_equal((x, z), [[100], [200]])
    np.testing.assert_array_equal(los, [True])
    after, *_ = game.visible_enemies(ally_team=1, frame=SECOND + 1)
    assert after.size == 0


def test_reused_id_resets_history_but_a_transfer_keeps_it():

    segments = [(0, 10, 0), (10, 20, 1), (20, 30, 0), (40, 50, 0)]
    rows = {
        "units": [
            (0, 7, "corak", team, 0, 0, start, 0, end, True) for start, end, team in segments
        ],
        "places": [
            (0, 7, frame, 0, 0, health, 100)
            for frame, health in [(5, 100), (15, 70), (25, 40), (45, 10)]
        ],
        "sight": [(0, 7, 2, "los", 5, 12), (0, 7, 2, "radar", 8, 14), (0, 7, 2, "los", 17, None)],
    }
    tables = {
        name: pl.DataFrame(rows.get(name, []), schema=schema, orient="row")
        for name, schema in TIMELINES.items()
    }
    events = pl.DataFrame(
        [
            {
                "unit_id": 7,
                "team": team,
                "frame": frame,
                "kind": kind,
                "by_team": -1,
                "reclaimed": False,
                "attacker": -1,
                "x": 0,
                "z": 0,
            }
            for frame, team, kind in [
                (0, 0, "created"),
                (10, 1, "given"),
                (20, 1, "destroyed"),
                (20, 0, "created"),
                (30, 0, "destroyed"),
                (40, 0, "created"),
                (50, 0, "destroyed"),
            ]
        ]
    )
    spots = pl.DataFrame(
        schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
    )
    visibility = pl.DataFrame(
        [
            (5, "los", True),
            (8, "radar", True),
            (12, "los", False),
            (14, "radar", False),
            (17, "los", True),
            (26, "los", True),
        ],
        schema=["frame", "sense", "entered"],
        orient="row",
    ).with_columns(unit_id=7, ally_team=2)
    game = army.Game(
        tables,
        {0: 0, 1: 0, 2: 1},
        {},
        ["corak"],
        [],
        spots,
        state={"events": events, "visibility": visibility},
    )
    assert game.target_seen(1, 2, 11) == "los"
    assert game.target_seen(1, 2, 12) == "radar"
    assert game.target_seen(1, 2, 16) == "seen_before"
    assert game.target_seen(2, 2, 25) == "never"
    assert game.target_seen(2, 2, 26) == "los"

    hits = pl.DataFrame(
        [
            {
                "unit_id": 7,
                "frame": frame,
                "team": 0,
                "by_team": 2,
                "by_def": "corak",
                "by": 8,
                "x": 0,
                "z": 0,
            }
            for frame in [6, 35, 50]
        ]
    )
    damage = pl.DataFrame({"team": [1, 0, 0], "frame": [13, 23, 43], "by_team": [2] * 3})
    hurt = army.hurt_events(game, hits, events, damage, 50)
    assert hurt.select("frame", "how", "team", "by_team").rows() == [
        (6, "hit", 0, 2),
        (13, "damaged", 1, 2),
        (20, "lost", 1, 2),
        (50, "hit", 0, 2),
        (50, "lost", 0, 2),
    ]

    without_damage = army.hurt_events(game, hits, events, damage.clear(), 50)
    assert without_damage.filter(pl.col("how") == "lost").select("frame", "team").rows() == [
        (20, 1),
        (50, 0),
    ]


def test_anti_air_ships_count_as_factory_aa_responses_and_in_report(capsys):
    from reason8.analysis import army_report
    from reason8.analysis import unit_classes as classes
    from reason8.game.unitdefs import UnitDef

    aa_ships = ("armaas", "corarch", "legnavyaaship", "leganavyaaship")
    weapon = {"aa": {"range": 850, "weapontype": "MissileLauncher"}}
    defs = {
        **{
            name: UnitDef(
                name,
                {
                    "speed": 60,
                    "movementclass": "BOAT4",
                    "customparams": {"unitgroup": "aa"},
                    "weapondefs": weapon,
                },
            )
            for name in aa_ships
        },
        "armroy": UnitDef("armroy", {"speed": 60, "movementclass": "BOAT4", "weapondefs": weapon}),
        "armrl": UnitDef("armrl", {"customparams": {"unitgroup": "aa"}, "weapondefs": weapon}),
    }
    class_table = pl.DataFrame(classes.class_rows(defs), schema=classes.SCHEMA)
    aa_defs = army.aa_unit_defs(class_table)
    assert set(aa_ships) <= aa_defs
    assert "armrl" in aa_defs
    assert "armroy" not in aa_defs

    tables = {
        name: pl.DataFrame([], schema=schema, orient="row") for name, schema in TIMELINES.items()
    }
    game = army.Game(
        tables,
        {0: 0, 1: 1},
        {},
        list(defs),
        [],
        pl.DataFrame(
            schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
        ),
        state={
            "events": pl.DataFrame(
                schema={"unit_id": pl.Int64, "kind": pl.String, "frame": pl.Int64}
            ),
            "visibility": pl.DataFrame(
                schema={
                    "frame": pl.Int64,
                    "sense": pl.String,
                    "entered": pl.Boolean,
                    "unit_id": pl.Int64,
                    "ally_team": pl.Int64,
                }
            ),
        },
    )
    threat_frame = 200 * SECOND
    episodes = pl.DataFrame(
        {
            "team": [0],
            "kind": ["front"],
            "frame": [threat_frame],
            "x": [1000.0],
            "z": [1000.0],
            "unit_class": ["naval"],
            "by_def": ["armbrawl"],
            "events": [1],
            "last_frame": [threat_frame],
            "lost": [0],
            "metal_lost": [0.0],
            "metal_max": [0.0],
        }
    )
    gestures = pl.DataFrame(
        [
            {
                "frame": threat_frame + (index + 1) * SECOND,
                "team": 0,
                "n_army": 0,
                "n_builder": 0,
                "n_commander": 0,
                "n_factory": 1,
                "origin": army.CLICKED,
                "target_x": None,
                "target_z": None,
                "units_x": 1000.0,
                "units_z": 1000.0,
                "command": "BUILD",
                "target_kind": "none",
                "build_class": classes.NAVAL,
                "unit": ship,
            }
            for index, ship in enumerate((*aa_ships, "armroy"))
        ]
    )
    responses = army.episode_responses(game, episodes, gestures, {0: 400 * SECOND}, aa_defs)
    row = responses.row(0, named=True)
    assert row["factory_army_60"] == 5
    assert row["factory_aa_60"] == 4
    assert row["defence_aa_60"] == 0
    assert row["c_factory_aa_60"] == 0

    report_frame = responses.with_columns(
        pl.lit(classes.AIR).alias("by_class"),
        pl.lit("mid").alias("skill_band"),
        pl.col("answer_s").cast(pl.Float64),
        pl.col("c_answer_s").cast(pl.Float64),
    )
    army_report.section_responses(report_frame)
    output = capsys.readouterr().out
    assert "| by aircraft" in output
    assert "100.0% / 0.0%" in output
