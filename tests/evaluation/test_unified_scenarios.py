"""Tests for the 7 unified-loop scripted BAR capability scenarios."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import pytest

from reason8.evaluation import scenario
from reason8.game.maps import Layout, SpawnPoint, decode_option, load_map_list
from reason8.game.unitdefs import game_unit_defs

UNIFIED_SCENARIO_NAMES = (
    "unified_artillery_vs_tanks",
    "unified_factory_repeat_queue",
    "unified_fighter_patrol_intercept",
    "unified_reclaim_wind_for_afus",
    "unified_rezbot_area_work",
    "unified_viewport_raid_alert",
    "unified_worker_retreat_under_fire",
)

SLICE_MAP_BOUNDS: dict[str, tuple[float, float]] = {
    "All That Glitters v2.2.3": (6144.0, 10240.0),
    "Rosetta 1.4.4": (10240.0, 8192.0),
    "Supreme Isthmus v2.1": (12288.0, 12288.0),
}

#: BAR unit footprint sizes (footprintx, footprintz) in 16-elmo cells and whether the unit flies.
KNOWN_UNIT_SPECS: dict[str, tuple[int, int, bool]] = {
    "armack": (2, 2, False),
    "armalab": (9, 9, False),
    "armaap": (9, 9, False),
    "armap": (9, 6, False),
    "armart": (3, 3, False),
    "armavp": (9, 9, False),
    "armbeamer": (2, 2, False),
    "armbull": (4, 4, False),
    "armca": (2, 2, True),
    "armck": (2, 2, False),
    "armcom": (3, 3, False),
    "armestor": (3, 3, False),
    "armfig": (2, 2, True),
    "armfus": (6, 5, False),
    "armham": (2, 2, False),
    "armhawk": (2, 2, True),
    "armlab": (6, 6, False),
    "armllt": (2, 2, False),
    "armmart": (3, 3, False),
    "armmex": (4, 4, False),
    "armmmkr": (4, 4, False),
    "armmoho": (4, 4, False),
    "armmstor": (4, 4, False),
    "armnanotc": (3, 3, False),
    "armpw": (2, 2, False),
    "armrad": (2, 2, False),
    "armrectr": (2, 2, False),
    "armrock": (2, 2, False),
    "armsolar": (5, 5, False),
    "armstump": (2, 2, False),
    "armvp": (6, 6, False),
    "armwar": (3, 3, False),
    "armwin": (3, 3, False),
    "coradvsol": (4, 4, False),
    "corak": (2, 2, False),
    "corck": (2, 2, False),
    "corcom": (3, 3, False),
    "corestor": (4, 4, False),
    "corgator": (2, 2, False),
    "corhurc": (4, 4, True),
    "corlab": (6, 6, False),
    "cormakr": (3, 3, False),
    "cormart": (3, 3, False),
    "cormoho": (4, 4, False),
    "cormstor": (4, 4, False),
    "cornanotc": (3, 3, False),
    "corrad": (2, 2, False),
    "corraid": (2, 2, False),
    "correap": (3, 3, False),
    "corshad": (3, 3, True),
    "corsolar": (5, 5, False),
    "corstorm": (2, 2, False),
    "corthud": (2, 2, False),
    "corveng": (2, 2, True),
    "corvp": (6, 6, False),
    "corwin": (3, 3, False),
}

CELL_HALF_ELMOS = 8.0
MIN_TEAM_SEPARATION_ELMOS = 650.0


def test_all_seven_unified_scenarios_exist_and_cover_slice_maps():
    found = tuple(sorted(path.stem for path in scenario.SCENARIO_DIR.glob("unified_*.toml")))
    assert found == UNIFIED_SCENARIO_NAMES
    maps_used = {scenario.load_scenario(name).map_name for name in UNIFIED_SCENARIO_NAMES}
    assert maps_used == set(SLICE_MAP_BOUNDS)


@pytest.mark.parametrize("name", UNIFIED_SCENARIO_NAMES)
def test_unified_scenario_loads_validates_coordinates_and_non_overlapping_units(name: str):
    loaded = scenario.load_scenario(name)
    assert scenario.load_scenario(name.replace("_", "-")) == loaded
    assert loaded.description.strip()
    assert loaded.layout == scenario.LAYOUT_8V8
    assert len(loaded.bot_teams) == 1
    assert dict(loaded.ai_options).get("share_builders") == "off"
    assert loaded.bot.seat is not None and loaded.enemy.seat is not None
    assert loaded.bot.seat // scenario.PLAYERS_PER_SIDE != (
        loaded.enemy.seat // scenario.PLAYERS_PER_SIDE
    )
    assert loaded.map_name in SLICE_MAP_BOUNDS
    max_x, max_z = SLICE_MAP_BOUNDS[loaded.map_name]

    for label, x, z in (
        ("bot.start", *loaded.bot.start),
        ("enemy.start", *loaded.enemy.start),
        *((f"order@{order.second}", order.x, order.z) for order in loaded.enemy.orders),
    ):
        assert 0.0 < x < max_x and 0.0 < z < max_z, f"{name}: {label} ({x}, {z}) out of bounds"

    placed: list[tuple[str, str, float, float, int, int, bool]] = []
    for side_label, team in (("bot", loaded.bot), ("enemy", loaded.enemy)):
        for unit_name, x, z in team.units:
            assert unit_name in KNOWN_UNIT_SPECS, f"{name}: unknown unit {unit_name!r}"
            fx, fz, can_fly = KNOWN_UNIT_SPECS[unit_name]
            margin_x = fx * CELL_HALF_ELMOS
            margin_z = fz * CELL_HALF_ELMOS
            assert margin_x <= x <= max_x - margin_x, f"{name}: {unit_name} x={x} out of bounds"
            assert margin_z <= z <= max_z - margin_z, f"{name}: {unit_name} z={z} out of bounds"
            placed.append((side_label, unit_name, x, z, fx, fz, can_fly))

    for index, first in enumerate(placed):
        side_a, name_a, ax, az, fx_a, fz_a, fly_a = first
        for second in placed[index + 1 :]:
            side_b, name_b, bx, bz, fx_b, fz_b, fly_b = second
            if fly_a == fly_b:
                min_dx = (fx_a + fx_b) * CELL_HALF_ELMOS
                min_dz = (fz_a + fz_b) * CELL_HALF_ELMOS
                assert abs(ax - bx) >= min_dx or abs(az - bz) >= min_dz, (
                    f"{name}: {side_a}:{name_a} ({ax}, {az}) overlaps "
                    f"{side_b}:{name_b} ({bx}, {bz})"
                )
            if side_a != side_b:
                distance = math.hypot(ax - bx, az - bz)
                assert distance > MIN_TEAM_SEPARATION_ELMOS, (
                    f"{name}: {name_a} and {name_b} start {distance:.1f} elmos apart"
                )

    layout = _map_layout_or_synthetic(loaded)
    seats = scenario.resolve_seats(loaded, map_layout=layout)
    assert seats.bot_team_ids == (loaded.bot.seat,)
    assert seats.enemy_team == loaded.enemy.seat
    script = scenario.scenario_script(
        loaded, game="BAR Test", ai="Reason8", seed=1, map_layout=layout
    )
    encoded = re.search(r"scenariooptions=([A-Za-z0-9_-]+);", script)
    assert encoded is not None
    loadout = decode_option(encoded[1])["unitloadout"]
    assert len(loadout) == len(loaded.bot.units) + len(loaded.enemy.units)

    setting = scenario.orders_setting(loaded, seats)
    assert setting
    for part in setting.split("|"):
        assert re.fullmatch(r"\d+,\d+,[a-z]+,-?[\d.]+,-?[\d.]+,[01]", part)


def test_unified_scenarios_match_installed_bar_unit_defs_and_map_metadata():
    bar_dir = _installed_bar_dir()
    if bar_dir is not None:
        try:
            unit_defs = game_unit_defs(bar_dir, "Beyond All Reason test-32018-ad135b9")
        except OSError, SystemExit:
            unit_defs = None
        if unit_defs is not None:
            for name in UNIFIED_SCENARIO_NAMES:
                loaded = scenario.load_scenario(name)
                scenario.check_units(loaded, unit_defs)
                for unit_name, _, _ in (*loaded.bot.units, *loaded.enemy.units):
                    ud = unit_defs[unit_name]
                    expected = (
                        int(ud.fields.get("footprintx", 2)),
                        int(ud.fields.get("footprintz", 2)),
                        bool(ud.fields.get("canfly")),
                    )
                    assert KNOWN_UNIT_SPECS[unit_name] == expected, (
                        f"{unit_name}: spec {KNOWN_UNIT_SPECS[unit_name]} != {expected}"
                    )

    maps = load_map_list()
    if maps:
        for name in UNIFIED_SCENARIO_NAMES:
            loaded = scenario.load_scenario(name)
            seats = scenario.resolve_seats(loaded)
            by_team = {slot.team_id: slot for slot in seats.starts}
            for team_id, team in (*seats.bot_teams, (seats.enemy_team, loaded.enemy)):
                slot = by_team[team_id]
                assert math.hypot(team.start[0] - slot.x, team.start[1] - slot.z) <= 1.0, (
                    f"{name}: seat {team_id} start {team.start} != ({slot.x}, {slot.z})"
                )


def test_unified_scenario_capability_setups():
    raid = scenario.load_scenario("unified_viewport_raid_alert")
    home_x, home_z = raid.bot.start
    distant_mexes = [
        (x, z)
        for unit, x, z in raid.bot.units
        if unit == "armmex" and math.hypot(x - home_x, z - home_z) >= 2000.0
    ]
    assert len(distant_mexes) >= 3
    assert any(
        math.hypot(order.x - home_x, order.z - home_z) >= 2000.0 for order in raid.enemy.orders
    )

    arty_tanks = scenario.load_scenario("unified_artillery_vs_tanks")
    bot_kinds = {unit for unit, _, _ in arty_tanks.bot.units}
    assert {"armbull", "armstump", "armmart", "armart"}.issubset(bot_kinds)

    rez = scenario.load_scenario("unified_rezbot_area_work")
    assert sum(1 for unit, _, _ in rez.bot.units if unit == "armrectr") >= 6
    assert min(order.second for order in rez.enemy.orders) <= 10.0

    reclaim_wind = scenario.load_scenario("unified_reclaim_wind_for_afus")
    assert sum(1 for unit, _, _ in reclaim_wind.bot.units if unit == "armwin") >= 20
    assert sum(1 for unit, _, _ in reclaim_wind.bot.units if unit == "armnanotc") >= 4
    assert any(unit == "armack" for unit, _, _ in reclaim_wind.bot.units)

    factory = scenario.load_scenario("unified_factory_repeat_queue")
    factory_kinds = {unit for unit, _, _ in factory.bot.units}
    assert {"corlab", "corvp", "cornanotc", "cormoho"}.issubset(factory_kinds)

    retreat = scenario.load_scenario("unified_worker_retreat_under_fire")
    assert any(unit == "armcom" for unit, _, _ in retreat.bot.units)
    assert sum(1 for unit, _, _ in retreat.bot.units if unit == "armck") >= 4
    assert min(order.second for order in retreat.enemy.orders) <= 15.0

    air = scenario.load_scenario("unified_fighter_patrol_intercept")
    assert sum(1 for unit, _, _ in air.bot.units if unit in {"armfig", "armhawk"}) >= 10
    assert sum(1 for unit, _, _ in air.enemy.units if unit in {"corshad", "corhurc"}) >= 8


def _installed_bar_dir() -> Path | None:
    candidate = Path(os.environ.get("REASON8_DATA_DIR", "data")) / "bar"
    return candidate if candidate.is_dir() else None


def _map_layout_or_synthetic(loaded: scenario.Scenario) -> Layout:
    maps = load_map_list()
    metadata = maps.get(loaded.map_name)
    if metadata is not None and metadata.start_positions is not None:
        layout = metadata.start_positions.layout_for(2, scenario.PLAYERS_PER_SIDE)
        if layout is not None:
            return layout
    side0 = tuple(
        SpawnPoint(id=f"P{index + 1}", x=500.0 + index * 300.0, z=1000.0, role="front")
        for index in range(scenario.PLAYERS_PER_SIDE)
    )
    side1 = tuple(
        SpawnPoint(id=f"P{index + 9}", x=500.0 + index * 300.0, z=7000.0, role="front")
        for index in range(scenario.PLAYERS_PER_SIDE)
    )
    return Layout(team_count=2, players_per_team=scenario.PLAYERS_PER_SIDE, sides=(side0, side1))
