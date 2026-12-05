"""Tests for the answers to threats (`reason8.analysis.army.response_counts`)."""

import numpy as np
import polars as pl

from reason8.analysis import army

SECOND = army.SECOND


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
        return {"frame": frame, "unit_id": unit_id, "how": how, "by_team": by_team}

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
