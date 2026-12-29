"""What unit types count as in the evaluation reports, from BAR's own unit files."""

import pytest

from reason8.evaluation import diagnose_sql
from reason8.evaluation.breakdown import unit_kind
from reason8.evaluation.unit_roles import evaluation_kind, is_combat_fighter
from reason8.game.unitdefs import UnitDef

LASER = {"laser": {"weapontype": "BeamLaser"}}
INTERCEPTOR = {"amd_rocket": {"weapontype": "StarburstLauncher", "interceptor": 1}}
DRONES = {"leg_drone_controller": {"weapontype": "Cannon"}}
SELF_DESTRUCT_DUMMY = {"crawl_dummy": {"weapontype": "Melee"}}
MOVES = {"speed": 50, "metalcost": 100}
CANNOT_BUILD = {"builder": True, "canassist": False}
SHIP = {"movementclass": "BOAT5"}

UNITS = {
    name: UnitDef(name, fields)
    for name, fields in {
        # Fighters and what only looks like one.
        "armpw": MOVES | {"weapondefs": LASER},
        "armscab": MOVES | {"weapondefs": INTERCEPTOR},
        "cormabm": MOVES | {"weapondefs": INTERCEPTOR},
        "armatlas": MOVES | {"canfly": True},
        "armdfly": MOVES | {"canfly": True, "weapondefs": LASER},
        "armsjam": MOVES | SHIP,
        "raptor_land_kamikaze_basic_t2_v1": MOVES | {"kamikaze": True},
        # Units with a work rate that can neither build, assist nor resurrect.
        "armspid": MOVES | CANNOT_BUILD | {"workertime": 150, "weapondefs": LASER},
        "armspy": MOVES | CANNOT_BUILD | {"workertime": 50, "weapondefs": SELF_DESTRUCT_DUMMY},
        "corspy": MOVES | CANNOT_BUILD | {"workertime": 50, "weapondefs": SELF_DESTRUCT_DUMMY},
        "armcarry": MOVES | CANNOT_BUILD | SHIP | {"workertime": 1000, "weapondefs": INTERCEPTOR},
        "corcarry": MOVES | CANNOT_BUILD | SHIP | {"workertime": 1000, "weapondefs": INTERCEPTOR},
        "armantiship": MOVES
        | CANNOT_BUILD
        | SHIP
        | {"workertime": 1000, "weapondefs": INTERCEPTOR},
        "corantiship": MOVES
        | CANNOT_BUILD
        | SHIP
        | {"workertime": 1000, "weapondefs": INTERCEPTOR},
        "leganavyantinukecarrier": MOVES
        | SHIP
        | {"canassist": False, "workertime": 1000, "weapondefs": INTERCEPTOR | DRONES},
        "raptor_matriarch_basic": MOVES
        | {"builder": False, "workertime": 5000, "weapondefs": LASER},
        # Resurrection units: no build list and no assisting.
        "armrectr": MOVES | CANNOT_BUILD | {"workertime": 200, "canresurrect": True},
        "cornecro": MOVES | CANNOT_BUILD | {"workertime": 200, "canresurrect": True},
        "legrezbot": MOVES | CANNOT_BUILD | {"workertime": 200, "canresurrect": True},
        "armrecl": MOVES | CANNOT_BUILD | SHIP | {"workertime": 150, "canresurrect": True},
        "correcl": MOVES | CANNOT_BUILD | SHIP | {"workertime": 150, "canresurrect": True},
        # Units that build or assist.
        "armck": MOVES | {"builder": True, "workertime": 80, "buildoptions": ["armmex"]},
        "armdecom": MOVES
        | {"builder": True, "workertime": 300, "buildoptions": ["armmex"], "weapondefs": LASER},
        "armnanotc": {"metalcost": 200, "workertime": 200, "canassist": True},
        "armlab": {"metalcost": 500, "workertime": 150, "buildoptions": ["armpw"]},
    }.items()
}


@pytest.fixture(scope="module")
def unit_meta():
    table = diagnose_sql.build_unit_meta(UNITS)
    return {row["unit_def"]: row for row in table.iter_rows(named=True)}


@pytest.mark.parametrize(
    ("name", "category"),
    [
        ("armpw", "fighting_land"),
        ("armspid", "fighting_land"),
        ("armdfly", "fighting_air"),
        ("leganavyantinukecarrier", "fighting_sea"),
        ("raptor_matriarch_basic", "fighting_land"),
        ("raptor_land_kamikaze_basic_t2_v1", "fighting_land"),
        ("armatlas", "utility"),
        ("armsjam", "utility"),
        ("armscab", "utility"),
        ("cormabm", "utility"),
        ("armspy", "utility"),
        ("corspy", "utility"),
        ("armcarry", "utility"),
        ("corcarry", "utility"),
        ("armantiship", "utility"),
        ("corantiship", "utility"),
        ("armrectr", "build_con"),
        ("correcl", "build_con"),
        ("armck", "build_con"),
        ("armdecom", "build_con"),
        ("armnanotc", "build_turret"),
        ("armlab", "factory_t1"),
    ],
)
def test_units_are_filed_by_what_they_can_do(unit_meta, name, category):
    assert unit_meta[name]["category"] == category
    fights = category.startswith("fighting_")
    assert unit_meta[name]["is_fighter"] is fights
    assert is_combat_fighter(UNITS[name]) is fights


def test_the_kinds_training_reads_keep_their_meaning():
    """The army samples and the factory counts were made with these kinds."""
    assert unit_kind(UNITS["armspid"]) == ("builder", "land")
    assert unit_kind(UNITS["armscab"]) == ("fighter", "land")
    assert evaluation_kind(UNITS["armspid"]) == ("fighter", "land")
    assert evaluation_kind(UNITS["armscab"]) == ("scout", "land")
