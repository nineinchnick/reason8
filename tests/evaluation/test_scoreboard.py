"""How the scoreboard counts lost army metal, from small saved states without an engine."""

import polars as pl
import pytest

from reason8.evaluation import games, scoreboard
from reason8.game.unitdefs import UnitDef

OURS, THEIRS = 0, 1
END_FRAME = 18000
TYPES = pl.DataFrame(
    [
        ("tank", "assault", 100, "army", True),
        ("ship", "naval", 400, "sea", True),
        ("flea", "scout", 20, "army", True),
        ("plane", "air", 70, "air", True),
        ("jammer", "support", 90, "army", False),
        ("armcom", "commander", 500, "builders", False),
    ],
    schema=["unit_def", "class", "metal", "bucket", "combat_fighter"],
    orient="row",
).with_columns(health=100, extractor=False, static=False, tech=1)


MOVES = {"speed": 50, "metalcost": 100, "health": 100}
SHIP = MOVES | {"movementclass": "BOAT5"}
NO_BUILDER = {"builder": True, "canassist": False, "workertime": 150}
GUN = {"gun": {"weapontype": "Cannon", "range": 300}}
INTERCEPTOR = {"rocket": {"weapontype": "StarburstLauncher", "interceptor": 1}}
UNIT_DEFS = {
    name: UnitDef(name, fields)
    for name, fields in {
        "armpship": SHIP | {"weapondefs": GUN},
        "armspid": MOVES | NO_BUILDER | {"weapondefs": GUN},
        "leganavyantinukecarrier": SHIP
        | {"canassist": False, "workertime": 1000, "weapondefs": INTERCEPTOR | GUN},
        "armsjam": SHIP,
        "corsjam": SHIP,
        "leganavyradjamship": SHIP,
        "armcarry": SHIP | NO_BUILDER | {"weapondefs": INTERCEPTOR},
        "armscab": MOVES | {"weapondefs": INTERCEPTOR},
        "armrectr": MOVES | NO_BUILDER | {"canresurrect": True},
        "armfig": MOVES | {"canfly": True, "weapondefs": GUN},
        "armflea": MOVES | {"category": "SCOUT", "weapondefs": GUN},
    }.items()
}


@pytest.fixture
def installed_types(tmp_path, monkeypatch):
    """The scoreboard's own unit table of `UNIT_DEFS`."""
    monkeypatch.setattr(scoreboard, "evaluation_unit_defs", lambda data, game: UNIT_DEFS)
    monkeypatch.setattr(games, "find_game_package", lambda data, game: tmp_path / "package")
    monkeypatch.setattr(games, "file_sha256", lambda path: "package hash")
    identity = {"game": "BAR test", "game_package_sha256": "package hash"}
    return scoreboard.unit_table(tmp_path, identity)


@pytest.fixture
def score_losses(tmp_path):
    """Scores one game in which each given (unit type, team) is finished and destroyed."""

    def score(*losses, damage=(), unfinished=(), reclaimed=(), types=TYPES):
        fates = [
            *((unit_def, team, True, False) for unit_def, team in losses),
            *((unit_def, team, False, False) for unit_def, team in unfinished),
            *((unit_def, team, True, True) for unit_def, team in reclaimed),
        ]
        events = []
        for unit_id, (unit_def, team, is_finished, is_reclaimed) in enumerate(fates):
            events.append((0, "created", unit_id, unit_def, team, False))
            if is_finished:
                events.append((1, "finished", unit_id, unit_def, team, False))
            events.append((100, "destroyed", unit_id, unit_def, team, is_reclaimed))
        write(
            "events",
            events,
            {
                "frame": pl.Int64,
                "kind": pl.String,
                "unit_id": pl.Int64,
                "unit_def": pl.String,
                "team": pl.Int64,
                "reclaimed": pl.Boolean,
            },
            x=0,
            z=0,
        )
        write(
            "unit_damage",
            damage,
            {
                "frame": pl.Int64,
                "unit_def": pl.String,
                "team": pl.Int64,
                "attacker_team": pl.Int64,
                "damage": pl.Float64,
            },
        )
        health = {"frame": pl.Int64, "unit_id": pl.Int64, "health_pct": pl.Float64}
        write("units", [], health | {"build_pct": pl.Float64})
        write("positions", [], health)
        result = {
            "teams": [{"team": OURS, "ai": "Reason8"}, {"team": THEIRS, "ai": "BARb"}],
            "outcome": {"end_frame": END_FRAME},
        }
        scores = scoreboard.game_scores(tmp_path, result, types)
        return scoreboard.period_scores([{"map": "Map", "scores": scores}], "10")

    def write(name, rows, schema, **constants):
        table = pl.DataFrame(rows, schema=schema, orient="row")
        table.with_columns(**constants).write_parquet(tmp_path / f"state.{name}.parquet")

    return score


def test_the_army_kill_ratio_counts_scouts_we_lost(score_losses):
    lost = score_losses(("tank", THEIRS), ("tank", OURS), *[("flea", OURS)] * 5)
    assert lost["army_kill"] == 100 / 200


def test_the_army_kill_ratio_counts_scouts_we_killed(score_losses):
    lost = score_losses(("tank", OURS), ("tank", THEIRS), *[("flea", THEIRS)] * 5)
    assert lost["army_kill"] == 200 / 100


def test_ships_count_as_army_but_aircraft_support_and_commanders_do_not(score_losses):
    others = [(unit, OURS) for unit in ("plane", "jammer", "armcom")]
    lost = score_losses(("ship", THEIRS), ("tank", OURS), *others)
    assert lost["army_kill"] == 400 / 100


@pytest.mark.parametrize(
    ("unit_def", "is_army", "is_scout"),
    [
        ("armpship", True, False),
        ("armspid", True, False),
        ("leganavyantinukecarrier", True, False),
        ("armflea", False, True),
        ("armfig", False, False),
        ("armsjam", False, False),
        ("corsjam", False, False),
        ("leganavyradjamship", False, False),
        ("armcarry", False, False),
        ("armscab", False, False),
        ("armrectr", False, False),
    ],
)
def test_the_army_is_what_can_fight_on_the_ground_and_at_sea(
    score_losses, installed_types, unit_def, is_army, is_scout
):
    """One ship is lost on each side, and one more unit on ours."""
    ships = [("armpship", OURS), ("armpship", THEIRS)]
    damage = [
        (50, "armpship", THEIRS, OURS, 60.0),
        (50, "armpship", OURS, THEIRS, 60.0),
        (50, unit_def, OURS, THEIRS, 60.0),
    ]
    lost = score_losses(*ships, (unit_def, OURS), damage=damage, types=installed_types)
    assert lost["army_kill"] == (100 / 200 if is_army or is_scout else 1)
    assert lost["army_dmg"] == (60 / 120 if is_army else 1)


def test_unfinished_and_reclaimed_scouts_are_no_losses(score_losses):
    fight = [("tank", THEIRS), ("flea", OURS)]
    lost = score_losses(*fight, unfinished=[("flea", OURS)], reclaimed=[("flea", OURS)])
    assert lost["army_kill"] == 100 / 20


def test_scouts_leave_the_fighters_damage_measures_alone(score_losses):
    damage = [
        (50, "tank", OURS, THEIRS, 60.0),
        (50, "tank", THEIRS, OURS, 30.0),
        (50, "flea", OURS, THEIRS, 100.0),
    ]
    fight = [("tank", THEIRS), ("tank", OURS)]
    without_scouts = score_losses(*fight, damage=damage)
    with_scouts = score_losses(*fight, *[("flea", OURS)] * 5, damage=damage)
    assert with_scouts["army_kill"] < without_scouts["army_kill"]
    assert with_scouts["own_bars"] == without_scouts["own_bars"] == 60 / 100
    assert with_scouts["army_dmg"] == without_scouts["army_dmg"] == 30 / 60
