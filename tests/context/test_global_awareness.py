"""Tests for player-level global map awareness scalars."""

import numpy as np
import pytest

from reason8.context.entities import ALLY, ENEMY, OWN
from reason8.context.global_awareness import GLOBAL_AWARENESS_NUMERIC, global_awareness_scalars


def _unit_view(rows: list[tuple[int, int, bool]]) -> dict[str, np.ndarray]:
    if not rows:
        return {
            "type": np.zeros(0, dtype=np.int16),
            "side": np.zeros(0, dtype=np.int8),
            "in_sight": np.zeros(0, dtype=bool),
        }
    return {
        "type": np.array([row[0] for row in rows], dtype=np.int16),
        "side": np.array([row[1] for row in rows], dtype=np.int8),
        "in_sight": np.array([row[2] for row in rows], dtype=bool),
    }


def test_global_awareness_scalars_empty_view():
    empty = _unit_view([])
    found = global_awareness_scalars(
        empty,
        np.array([True], dtype=bool),
        np.array([100.0], dtype=np.float32),
        np.array([False], dtype=bool),
        np.array([True], dtype=bool),
    )
    assert len(found) == len(GLOBAL_AWARENESS_NUMERIC) == 12
    assert found == (0.0,) * 12


def test_global_awareness_scalars_buckets_and_boundaries():
    # Types:
    # 0: light mobile (499.9m)
    # 1: heavy mobile boundary (500.0m)
    # 2: heavy mobile upper (2999.9m)
    # 3: t3 mobile boundary (3000.0m)
    # 4: flying unit (600.0m, moves=True, can_fly=True)
    # 5: armed static defense (440.0m, moves=False, armed=True)
    # 6: unarmed static structure (155.0m, moves=False, armed=False)
    type_moves = np.array([True, True, True, True, True, False, False], dtype=bool)
    type_costs = np.array([499.9, 500.0, 2999.9, 3000.0, 600.0, 440.0, 155.0], dtype=np.float32)
    type_can_fly = np.array([False, False, False, False, True, False, False], dtype=bool)
    type_armed = np.array([True, True, True, True, True, True, False], dtype=bool)

    view = _unit_view(
        [
            # Own units must be ignored completely
            (0, OWN, True),
            (3, OWN, True),
            (4, OWN, True),
            (5, OWN, True),
            # Seen enemies (in_sight=True)
            (0, ENEMY, True),  # light mobile (499.9)
            (1, ENEMY, True),  # heavy mobile (500.0)
            (2, ENEMY, True),  # heavy mobile (2999.9)
            (3, ENEMY, True),  # t3 mobile (3000.0)
            (4, ENEMY, True),  # air (600.0) - not counted in mobile_*
            (5, ENEMY, True),  # armed defense (440.0)
            (6, ENEMY, True),  # unarmed static (155.0) - counts in enemy_seen_metal only
            # Radar-only enemies (in_sight=False) - type may be out-of-range radar blip
            (7, ENEMY, False),
            (-1, ENEMY, False),
            # Allies
            (0, ALLY, True),  # light mobile (499.9) -> combat metal
            (1, ALLY, True),  # heavy mobile (500.0) -> combat metal
            (3, ALLY, True),  # t3 mobile (3000.0) -> combat metal
            (4, ALLY, True),  # air (600.0) -> combat metal (moves=True)
            (5, ALLY, True),  # armed static (440.0) -> combat metal
            (6, ALLY, True),  # unarmed static (155.0) -> NOT combat metal
        ]
    )

    result = dict(
        zip(
            GLOBAL_AWARENESS_NUMERIC,
            global_awareness_scalars(view, type_moves, type_costs, type_can_fly, type_armed),
            strict=True,
        )
    )
    assert result["enemy_seen_mobile_light"] == 1.0
    assert result["enemy_seen_mobile_heavy"] == 2.0
    assert result["enemy_seen_mobile_t3"] == 1.0
    assert result["enemy_seen_air"] == 1.0
    assert result["enemy_seen_defense"] == 1.0
    expected_enemy_metal = float(
        np.array([499.9, 500.0, 2999.9, 3000.0, 600.0, 440.0, 155.0], dtype=np.float32)
        .astype(np.float64)
        .sum()
    )
    assert abs(result["enemy_seen_metal"] - expected_enemy_metal) < 1e-4
    assert result["enemy_radar_count"] == 2.0

    assert result["ally_mobile_light"] == 1.0
    assert result["ally_mobile_heavy"] == 1.0
    assert result["ally_mobile_t3"] == 1.0
    assert result["ally_air"] == 1.0
    expected_ally_combat = float(
        np.array([499.9, 500.0, 3000.0, 600.0, 440.0], dtype=np.float32).astype(np.float64).sum()
    )
    assert abs(result["ally_combat_metal"] - expected_ally_combat) < 1e-4


def test_disguises_only_change_the_opponents_view(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from reason8.context import global_awareness

    monkeypatch.setattr(
        global_awareness,
        "game_unit_defs",
        lambda directory, version: {
            "cormaw": SimpleNamespace(fields={"decoyfor": "cordrag", "weapons": [1]}),
            "cordrag": SimpleNamespace(fields={}),
        },
    )
    names = ["cormaw", "cordrag"]
    apparent = global_awareness.visible_enemy_types(tmp_path, "test", names)
    flying, armed = global_awareness.unit_awareness_traits(tmp_path, "test", names)
    view = _unit_view([(0, ENEMY, True), (0, ALLY, True), (0, ENEMY, False)])
    values = global_awareness_scalars(
        view, np.array([False, False]), np.array([290, 8]), flying, armed, apparent
    )
    result = dict(zip(GLOBAL_AWARENESS_NUMERIC, values, strict=True))
    assert result["enemy_seen_defense"] == 0
    assert result["enemy_seen_metal"] == 8
    assert result["enemy_radar_count"] == 1
    assert result["ally_combat_metal"] == 290
    with pytest.raises(ValueError, match="missing disguise cordrag for cormaw"):
        global_awareness.visible_enemy_types(tmp_path, "test", ["cormaw"])


def test_strike_air_is_measured_from_the_builder_and_only_in_sight():
    from reason8.context.global_awareness import NO_STRIKE_AIR_DISTANCE, strike_air_scalars

    bomber, tank, decoy = 0, 1, 2
    rows = [
        (bomber, ENEMY, True, 1300.0, 400.0),  # 500 away
        (bomber, ENEMY, True, 3000.0, 0.0),  # just out of the near circle
        (decoy, ENEMY, True, 1000.0, 3500.0),  # looks like a bomber
        (tank, ENEMY, True, 1000.0, 10.0),
        (bomber, ENEMY, False, 1000.0, 20.0),
        (bomber, ALLY, True, 1000.0, 30.0),
        (bomber, OWN, True, 1000.0, 40.0),
        (-1, ENEMY, True, 1000.0, 50.0),
    ]
    view = _unit_view([row[:3] for row in rows])
    view["x"] = np.array([row[3] for row in rows], np.float32)
    view["z"] = np.array([row[4] for row in rows], np.float32)
    strike_air = np.array([True, False, False])
    apparent = np.array([bomber, tank, bomber])
    assert strike_air_scalars(view, (1000.0, 0.0), strike_air, apparent) == (500.0, 1.0, 3.0)
    assert strike_air_scalars(view, (1000.0, 0.0), np.zeros(3, bool), apparent) == (
        NO_STRIKE_AIR_DISTANCE,
        0.0,
        0.0,
    )


def test_strike_air_types_are_bombers_and_gunships(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from reason8.context import global_awareness

    def unit(group, flies=True):
        fields = {"canfly": flies, "customparams": {"unitgroup": group}}
        return SimpleNamespace(fields=fields)

    defs = {
        "armthund": unit("weapon"),
        "armfig": unit("aa"),
        "armatlas": unit("util"),
        "armdrone": unit("weapon"),
        "armpw": unit("weapon", flies=False),
        "armplain": SimpleNamespace(fields={"canfly": True}),
    }
    monkeypatch.setattr(global_awareness, "game_unit_defs", lambda directory, version: defs)
    found = global_awareness.strike_air_types(tmp_path, "strike", [*defs, "<radar>"])
    assert found.tolist() == [True, False, False, False, False, False, False]
