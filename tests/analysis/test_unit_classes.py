"""Tests for the classes of unit types (`reason8.analysis.unit_classes`)."""

from pathlib import Path

import pytest

from reason8.analysis.unit_classes import class_rows, is_antiair, reaches_whole_map, unit_class
from reason8.game.package import game_packages
from reason8.game.unitdefs import UnitDef, game_unit_defs
from reason8.paths import data_dir, main_checkout

BENCHMARK_GAME = "Beyond All Reason test-32018-ad135b9"


def _cached_bar_dir() -> Path | None:
    candidates = [data_dir() / "bar"]
    checkout = main_checkout()
    if checkout is not None:
        candidates.append(checkout / "data" / "bar")
    for candidate in candidates:
        if candidate.is_dir() and game_packages(candidate, {BENCHMARK_GAME}):
            return candidate
    return None


def unit(**fields) -> UnitDef:
    return UnitDef("test", fields)


def weapon(range_: float, kind: str = "Cannon") -> dict:
    return {"main": {"range": range_, "weapontype": kind}}


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"speed": 40, "workertime": 300, "customparams": {"iscommander": True}}, "commander"),
        ({"workertime": 100, "buildoptions": ["armpw"]}, "factory"),
        ({"speed": 40, "workertime": 80, "buildoptions": ["armmex"]}, "builder"),
        ({"workertime": 200}, "builder"),
        ({"weapondefs": weapon(500)}, "defence"),
        ({}, "structure"),
        ({"speed": 300, "canfly": True, "transportcapacity": 1}, "air"),
        ({"speed": 50, "movementclass": "BOAT4", "weapondefs": weapon(400)}, "naval"),
        ({"speed": 50, "movementclass": "HOVER3", "weapondefs": weapon(400)}, "assault"),
        ({"speed": 130, "category": "GROUNDSCOUT", "weapondefs": weapon(100)}, "scout"),
        ({"speed": 40}, "support"),
        ({"speed": 40, "customparams": {"unitgroup": "aa"}, "weapondefs": weapon(800)}, "antiair"),
        ({"speed": 50, "weapondefs": weapon(710)}, "artillery"),
        ({"speed": 87, "weapondefs": weapon(180)}, "raider"),
        ({"speed": 45, "weapondefs": weapon(380)}, "assault"),
    ],
)
def test_classes(fields, expected):
    assert unit_class(unit(**fields))[0] == expected


def test_dummy_weapons_do_not_count():
    dummy = {"bogus_missile": {"range": 900, "weapontype": "Cannon"}}
    assert unit_class(unit(speed=40, weapondefs=dummy))[0] == "support"
    long_dummy = {**weapon(300), "bogus_missile": {"range": 900, "weapontype": "Cannon"}}
    assert unit_class(unit(speed=40, weapondefs=long_dummy))[0] == "assault"


@pytest.mark.parametrize(
    ("interceptor", "speed", "other_weapons", "expected_class", "expected_range"),
    [
        (1, 51, {}, "support", 0.0),
        (2, 51, {}, "support", 0.0),
        (1, 0, {}, "structure", 0.0),
        (1, 0, weapon(1600), "defence", 1600.0),
        (0, 51, {}, "artillery", 72000.0),
        ("0", 51, {}, "artillery", 72000.0),
    ],
)
def test_interceptors_do_not_count(
    interceptor, speed, other_weapons, expected_class, expected_range
):
    weapons = {"antimissile": {"interceptor": interceptor, "range": 72000}, **other_weapons}
    definition = unit(speed=speed, weapondefs=weapons)
    assert unit_class(definition) == (expected_class, None)
    assert class_rows({"test": definition})[0]["range"] == expected_range


@pytest.mark.parametrize(
    ("customparams", "targetable", "expected"),
    [
        ({"junotype": "base"}, None, True),
        ({"nuclear": 1}, 1, True),
        ({"nuclear": "1"}, True, True),
        # a tactical launcher's missile does nuclear damage but no anti-nuke stops it
        ({"nuclear": 1}, None, False),
        ({"nuclear": 0}, 1, False),
        ({}, 1, False),
        ({"junotype": "mini"}, None, False),
    ],
)
def test_weapons_that_strike_the_whole_map(customparams, targetable, expected):
    missile = {"range": 72000, "customparams": customparams}
    if targetable is not None:
        missile["targetable"] = targetable
    assert reaches_whole_map(unit(weapondefs={"missile": missile, **weapon(300)})) is expected


@pytest.mark.parametrize(
    ("fields", "detail"),
    [
        (
            {"customparams": {"unitgroup": "aa"}, "weapondefs": weapon(700, "MissileLauncher")},
            "fighter",
        ),
        ({"weapondefs": weapon(1280, "AircraftBomb")}, "bomber"),
        ({"weapondefs": weapon(400, "LaserCannon")}, "gunship"),
        ({}, "scout"),
    ],
)
def test_aircraft(fields, detail):
    assert unit_class(unit(speed=250, canfly=True, **fields)) == ("air", detail)


def test_anti_air_defence():
    found = unit_class(unit(customparams={"unitgroup": "aa"}, weapondefs=weapon(765)))
    assert found == ("defence", "aa")
    assert is_antiair(*found)


@pytest.mark.parametrize("name", ("armaas", "corarch", "legnavyaaship", "leganavyaaship"))
def test_anti_air_ships_keep_naval_class_with_aa_detail(name):
    ship = UnitDef(
        name,
        {
            "speed": 60,
            "movementclass": "BOAT4",
            "customparams": {"unitgroup": "aa"},
            "weapondefs": weapon(850, "MissileLauncher"),
        },
    )
    found = unit_class(ship)
    assert found == ("naval", "aa")
    assert is_antiair(*found)


def test_regular_and_unarmed_ships_are_not_anti_air():
    destroyer = unit(speed=60, movementclass="BOAT4", weapondefs=weapon(550))
    jammer_ship = unit(speed=55, movementclass="BOAT4", customparams={"unitgroup": "aa"})
    assert unit_class(destroyer) == ("naval", None)
    assert not is_antiair(*unit_class(destroyer))
    assert unit_class(jammer_ship) == ("naval", None)
    assert not is_antiair(*unit_class(jammer_ship))


def test_cached_bar_roster_classifies_all_four_aa_ships():
    bar_dir = _cached_bar_dir()
    if bar_dir is None:
        pytest.skip(f"{BENCHMARK_GAME} not installed locally")
    defs = game_unit_defs(bar_dir, BENCHMARK_GAME)
    assert len(defs) == 933
    naval_aa = {
        name for name, definition in defs.items() if unit_class(definition) == ("naval", "aa")
    }
    assert naval_aa == {"armaas", "corarch", "legnavyaaship", "leganavyaaship"}
    assert all(is_antiair(*unit_class(defs[name])) for name in naval_aa)
    for name in ("legvp", "legavp"):
        assert unit_class(defs[name]) == ("factory", None)
    assert unit_class(defs["legeconv"]) == ("structure", None)


def test_reuse_requires_the_same_rules_versions_and_unit_names(tmp_path, monkeypatch):
    import polars as pl

    from reason8.analysis import army, unit_classes

    policy = tmp_path / "policy"
    policy.mkdir()
    games = policy / "games.parquet"
    units = policy / "unit_types.parquet"
    pl.DataFrame({"game": ["new", "old"]}).write_parquet(games)
    pl.DataFrame({"unit_def": ["mobile"]}).write_parquet(units)
    monkeypatch.setattr(
        unit_classes, "game_unit_defs", lambda directory, version: {"mobile": unit(speed=51)}
    )
    path = army.prepare_classes(tmp_path, policy)
    assert pl.read_parquet(path)["class"].to_list() == ["support"]
    pl.DataFrame({"game": ["old", "new", "new"]}).write_parquet(games)
    assert army.prepare_classes(tmp_path, policy) == path
    pl.DataFrame({"game": ["old"]}).write_parquet(games)
    with pytest.raises(ValueError, match="classification rules"):
        army.prepare_classes(tmp_path, policy)
    army.prepare_classes(tmp_path, policy, refresh=True)
    pl.DataFrame({"unit_def": ["mobile", "tower"]}).write_parquet(units)
    with pytest.raises(ValueError, match="classification rules"):
        army.prepare_classes(tmp_path, policy)
    pl.read_parquet(path).write_parquet(path)
    with pytest.raises(ValueError, match="classes-only"):
        army.prepare_classes(tmp_path, policy)


def test_only_selected_unit_files_invalidate_cached_prices_and_classes(tmp_path):
    import gzip

    import polars as pl

    from reason8.analysis import army
    from tests.bot.test_build import write_rapid_package

    policy = tmp_path / "policy"
    policy.mkdir()
    pl.DataFrame({"game": ["Selected"]}).write_parquet(policy / "games.parquet")
    pl.DataFrame({"unit_def": ["mobile"]}).write_parquet(policy / "unit_types.parquet")
    content = tmp_path / "bar"
    write_rapid_package(
        content, "Selected", {"units/mobile.lua": b"return {mobile = {speed=51, metalcost=50}}"}
    )
    path = army.prepare_classes(tmp_path, policy)
    assert pl.read_parquet(path).select("class", "metal").row(0) == ("support", 50)

    (content / "packages" / "ffff.sdp").write_bytes(gzip.compress(b""))
    assert army.prepare_classes(tmp_path, policy) == path

    (pooled,) = (content / "pool").glob("*/*.gz")
    pooled.write_bytes(gzip.compress(b"return {mobile = {speed=0,  metalcost=90}}"))
    with pytest.raises(ValueError, match="classes-only"):
        army.prepare_classes(tmp_path, policy)
    with pytest.raises(ValueError, match="classes-only"):
        army.army_classes(tmp_path, policy)
    army.prepare_classes(tmp_path, policy, refresh=True)
    assert pl.read_parquet(path).select("class", "metal").row(0) == ("structure", 90)
