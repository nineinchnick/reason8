"""Tests for reading the game's unit files (no game needed)."""

from pathlib import Path

import pytest

from reason8.game.package import game_packages
from reason8.game.unitdefs import (
    LuaError,
    LuaRuntimeError,
    LuaSyntaxError,
    UnitDef,
    build_task,
    game_unit_defs,
    parse_unit_file,
    read_unit_defs,
)
from reason8.paths import data_dir, main_checkout

BENCHMARK_GAME = "Beyond All Reason test-32018-ad135b9"

SOLAR = """
-- a comment
return {
	armsolar = {
		buildtime = 2600,
		energystorage = 50,
		energyupkeep = -20,
		objectname = "Units/ARMSOLAR.s3o",
		yardmap = "yyoyy yoooy",
		customparams = {
			solar = true,
			unitgroup = 'energy',
		},
		featuredefs = { dead = { metal = 75, }, },
	},
}
"""

LEGION_VEHICLE_PLANT = """
return {{
	{name} = {{
		metalcost = {metal},
		workertime = {workertime},
		yardmap = [[h
    oo oo
    oe ee
    ]],
		buildoptions = {{ [1] = "{option}" }},
		customparams = {{ unitgroup = "{group}" }},
	}},
}}
"""

LEGION_CONVERTER = """
return {
	legeconv = {
		metalcost = 1,
		energycost = 1150,
		customparams = {
			energyconv_capacity = 70,
			energyconv_efficiency = 1 / 70,
		},
	},
}
"""


def _cached_bar_dir() -> Path | None:
    candidates = [data_dir() / "bar"]
    checkout = main_checkout()
    if checkout is not None:
        candidates.append(checkout / "data" / "bar")
    for candidate in candidates:
        if candidate.is_dir() and game_packages(candidate, {BENCHMARK_GAME}):
            return candidate
    return None


def test_parse_unit_file():
    units = parse_unit_file(SOLAR)
    assert list(units) == ["armsolar"]
    solar = units["armsolar"]
    assert solar["energyupkeep"] == -20 and solar["objectname"] == "Units/ARMSOLAR.s3o"
    assert solar["customparams"] == {"solar": True, "unitgroup": "energy"}
    assert solar["featuredefs"]["dead"]["metal"] == 75


def test_parse_lists_and_explicit_keys():
    units = parse_unit_file(
        'return { armlab = { buildoptions = { [1] = "armck", [2] = "armpw" }, '
        "sizes = { 1.5, 2e3, 0x10 }, --[[ block\ncomment ]] canmove = true } }"
    )
    assert units["armlab"]["buildoptions"] == ["armck", "armpw"]
    assert units["armlab"]["sizes"] == [1.5, 2000.0, 16]


def test_sparse_buildoptions_preserve_numeric_key_order():
    units = parse_unit_file(
        "return { armcom = { buildoptions = { "
        + ", ".join(f"[{index}] = 'u{index}'" for index in range(1, 28) if index != 19)
        + " } } }"
    )
    expected = [f"u{index}" for index in range(1, 28) if index != 19]
    assert UnitDef("armcom", units["armcom"]).build_options == expected


def test_parse_long_strings_and_division():
    units = parse_unit_file(
        """
-- [[comment]] 1 / 0
return {
	sample = {
		raw = [[line1\\n"quoted"]],
		leading_newline = [[
first
second]],
		leveled = [=[has [[inner]] brackets]=],
		ratio = 1 / 70,
		chained = 12 / 3 / 2,
		negative = -1 / 4,
	},
}
"""
    )
    sample = units["sample"]
    assert sample["raw"] == 'line1\\n"quoted"'
    assert sample["leading_newline"] == "first\nsecond"
    assert sample["leveled"] == "has [[inner]] brackets"
    assert sample["ratio"] == pytest.approx(1 / 70)
    assert sample["chained"] == pytest.approx(2.0)
    assert sample["negative"] == pytest.approx(-0.25)


def test_read_legion_vehicle_plants_and_converter():
    files = {
        "units/legion/labs/legvp.lua": LEGION_VEHICLE_PLANT.format(
            name="legvp", metal=570, workertime=150, option="legcv", group="builder"
        ).encode(),
        "units/legion/labs/legavp.lua": LEGION_VEHICLE_PLANT.format(
            name="legavp", metal=2500, workertime=600, option="legacv", group="buildert2"
        ).encode(),
        "units/legion/economy/legeconv.lua": LEGION_CONVERTER.encode(),
    }
    defs = read_unit_defs(files)
    assert set(defs) == {"legvp", "legavp", "legeconv"}
    assert defs["legvp"].number("metalcost") == 570
    assert build_task(defs["legvp"]) == "factory"
    assert defs["legvp"].build_options == ["legcv"]
    assert defs["legavp"].number("metalcost") == 2500
    assert build_task(defs["legavp"]) == "factory"
    assert defs["legavp"].build_options == ["legacv"]
    assert defs["legeconv"].number("metalcost") == 1
    assert defs["legeconv"].custom["energyconv_efficiency"] == pytest.approx(1 / 70)
    assert build_task(defs["legeconv"]) == "convert"


def test_parse_evaluates_pure_lua_arithmetic():
    units = parse_unit_file('return { armx = { cost = 1 + 2, ratio = "1" / 2 } }')
    assert units["armx"] == {"cost": 3, "ratio": 0.5}


def test_parse_rejects_non_finite_and_runtime_globals():
    with pytest.raises(LuaSyntaxError, match="non-finite"):
        parse_unit_file("return { armx = { ratio = 1 / 0 } }")
    with pytest.raises(LuaRuntimeError) as math_err:
        parse_unit_file("return { armx = { health = math.max(1, 2) } }")
    assert math_err.value.global_name == "math"
    assert math_err.value.global_access == "read"
    with pytest.raises(LuaRuntimeError) as scale_err:
        parse_unit_file("return { armx = { ratio = 1 / scale } }")
    assert scale_err.value.global_name == "scale"
    assert scale_err.value.global_access == "read"


def test_parse_rejects_malformed_unit_keys_values_and_case_duplicates():
    with pytest.raises(LuaSyntaxError, match=r"bad\.lua:.*non-empty string"):
        parse_unit_file("return { [2] = {} }", source="bad.lua")
    with pytest.raises(LuaSyntaxError, match=r"bad\.lua:.*must be a table"):
        parse_unit_file("return { armx = 42 }", source="bad.lua")
    with pytest.raises(LuaSyntaxError, match=r"bad\.lua:.*duplicate unit definition 'armx'"):
        parse_unit_file("return { ArmX = {}, armx = {} }", source="bad.lua")


def test_read_unit_defs_skips_runtime_lua_but_rejects_broken_files():
    files = {
        "units/armsolar.lua": SOLAR.encode(),
        "units/armassistdrone.lua": (
            b"return { armassistdrone = { buildtime = 100 * Spring.GetModOptions().scale } }"
        ),
        "units/other/evocom/comeffigy.lua": b"local lvlParams = {}\nreturn lvlParams",
    }
    defs = read_unit_defs(files)
    assert set(defs) == {"armsolar"}

    for name, content in (
        ("units/legion/syntax.lua", b"return { broken = "),
        ("units/legion/typo.lua", b"return { broken = { unitgroup = energy } }"),
        ("units/legion/write_math.lua", b"math = 2\nreturn { broken = { speed = math } }"),
        ("units/legion/inf.lua", b"return { broken = { ratio = 1 / 0 } }"),
        ("units/legion/scalar.lua", b"return 42"),
        ("units/legion/non_table.lua", b"return { broken = 42 }"),
        ("units/legion/bad_utf8.lua", b"-- \xff\nreturn {}"),
    ):
        with pytest.raises(LuaError, match=name.replace(".", r"\.")):
            read_unit_defs({**files, name: content})

    duplicate = {**files, "units/dup_solar.lua": b"return { ArmSolar = {} }"}
    with pytest.raises(LuaSyntaxError, match=r"units/dup_solar\.lua:.*units/armsolar\.lua"):
        read_unit_defs(duplicate)


def test_cached_bar_roster_parses_all_933_unit_definitions():
    bar_dir = _cached_bar_dir()
    if bar_dir is None:
        pytest.skip(f"{BENCHMARK_GAME} not installed locally")
    defs = game_unit_defs(bar_dir, BENCHMARK_GAME)
    assert len(defs) == 933
    missing_build_options = {
        (name, option)
        for name, definition in defs.items()
        for option in definition.build_options
        if option not in defs
    }
    assert missing_build_options == set()
    assert defs["legvp"].number("metalcost") == 570
    assert build_task(defs["legvp"]) == "factory"
    assert defs["legavp"].number("metalcost") == 2500
    assert build_task(defs["legavp"]) == "factory"
    assert defs["legeconv"].number("metalcost") == 1
    assert defs["legeconv"].custom["energyconv_efficiency"] == pytest.approx(1 / 70)
    assert build_task(defs["legeconv"]) == "convert"


def unit(**fields) -> UnitDef:
    return UnitDef("unit", fields)


def test_unit_def_number_rejects_non_numeric_values():
    sample = unit(metalcost=100, empty=None, flag=True, text="50", bad=float("nan"))
    assert sample.number("metalcost") == 100.0
    assert sample.number("missing") == 0.0
    assert sample.number("empty") == 0.0
    for key in ("flag", "text", "bad"):
        with pytest.raises(ValueError, match="not a finite number"):
            sample.number(key)


@pytest.mark.parametrize(
    ("fields", "task"),
    [
        ({"extractsmetal": 0.001}, "mex"),
        ({"buildoptions": ["armck"], "canmove": True, "workertime": 150}, "factory"),
        ({"workertime": 200, "builddistance": 400}, "nano"),
        ({"weapons": [{"def": "laser"}]}, "defence"),
        ({"customparams": {"energyconv_capacity": 70}}, "convert"),
        ({"windgenerator": 25}, "energy"),
        ({"energyupkeep": -20, "energystorage": 50}, "energy"),
        ({"energystorage": 6000}, "store"),
        ({"radardistance": 2100}, "radar"),
        ({"sonardistance": 900}, "sonar"),
        ({"health": 3000}, None),  # a wall
        ({"speed": 50, "buildoptions": ["armsolar"]}, None),  # a constructor
    ],
)
def test_build_task(fields, task):
    assert build_task(unit(**fields)) == task
