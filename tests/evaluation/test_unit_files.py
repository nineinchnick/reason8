"""The unit definitions the evaluation reports read (no game needed)."""

from pathlib import Path

import pytest

from reason8.evaluation.breakdown import unit_kind
from reason8.evaluation.unit_files import evaluation_unit_defs
from reason8.game import unitdefs
from reason8.game.unitdefs import parse_unit_file, read_unit_defs

VEHICLE_PLANT = """
return {{
	{name} = {{
		builder = true,
		metalcost = {metal},
		workertime = {work_rate},
		yardmap = [[h
    oo oo
    oe ee
    ]],
		buildoptions = {{ [1] = "{option}" }},
		customparams = {{ techlevel = {tier} }},
	}},
}}
"""
FILES = {
    "units/legvp.lua": VEHICLE_PLANT.format(
        name="legvp", metal=570, work_rate=150, option="legcv", tier=1
    ),
    "units/legavp.lua": VEHICLE_PLANT.format(
        name="legavp", metal=2500, work_rate=600, option="legacv", tier=2
    ),
    "units/legeconv.lua": """
return {
	legeconv = {
		metalcost = 1,
		customparams = { energyconv_capacity = 70, energyconv_efficiency = 1 / 70, },
	},
}
""",
    "units/armpw.lua": "return { armpw = { speed = 87, metalcost = 54, } }",
    "units/armcode.lua": "return { armcode = { health = 10 * Spring.GetModOptions().scale } }",
}


@pytest.fixture
def unit_defs(monkeypatch):
    files = {path: text.encode() for path, text in FILES.items()}
    monkeypatch.setattr(unitdefs, "find_game_package", lambda data_dir, game: Path("package"))
    monkeypatch.setattr(unitdefs, "read_package", lambda data_dir, package, prefix: files)
    return evaluation_unit_defs(Path("content"), "BAR test")


def test_legion_units_beyond_plain_literals_are_read(unit_defs):
    assert set(unit_defs) == {"legvp", "legavp", "legeconv", "armpw"}
    assert unit_kind(unit_defs["legvp"]) == ("factory", None)
    assert unit_kind(unit_defs["legavp"]) == ("factory", None)
    assert unit_defs["legavp"].number("metalcost") == 2500
    assert unit_defs["legavp"].custom["techlevel"] == 2
    assert unit_defs["legvp"].build_options == ["legcv"]
    assert unit_defs["legvp"].fields["yardmap"] == "h\n    oo oo\n    oe ee\n    "
    assert unit_kind(unit_defs["legeconv"]) == ("converter", None)
    assert unit_defs["legeconv"].custom["energyconv_efficiency"] == 1 / 70


def test_shared_parser_matches_evaluation_loader(unit_defs):
    files = {path: text.encode() for path, text in FILES.items()}
    assert set(read_unit_defs(files)) == set(unit_defs)


def test_comments_and_quoted_strings_stay_as_written():
    text = """
-- buildoptions = [[none]], ratio = 1 / 2,
--[[ yardmap = [=[old]=], ]]
return { armx = { name = "[[a]] = 1 / 2,", path = 'a\\\\b', tooltip = [==[say "a\\b"]==], } }
"""
    assert parse_unit_file(text)["armx"] == {
        "name": "[[a]] = 1 / 2,",
        "path": "a\\b",
        "tooltip": 'say "a\\b"',
    }
