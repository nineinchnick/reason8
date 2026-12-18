"""Tests for who each death of the bot's own games counts for
(`reason8/army/own_games/sql/01_death_chains.sql`) and for the weapon table
(`reason8.army.own_games.chains`), on deaths labelled by hand.

Teams 0 and 1 are side 0, teams 2 and 3 side 1. Each death of `DEATHS` says what it
stands for; `EXPECTED` gives, by hand from the rules, whom each counts for.
"""

from types import SimpleNamespace

import polars as pl
import pytest

from reason8.army.own_games import chains, outcomes
from reason8.context import views_sql

ALLY = {0: 0, 1: 0, 2: 1, 3: 1}
#: Weapon numbers: a shot the engine names the shooter of, a wind turbine's explosion, an
#: artillery shell, a crawling bomb's blast, an aircraft's crash, a metal maker's and a
#: commander's explosion.
NAMED_SHOT, WIND, SHELL, BOMB, CRASH, MAKER, COMMANDER = 3, 5, 7, 9, 11, 13, 15
OWNERS = pl.DataFrame(
    [
        (NAMED_SHOT, "corak_gun", "corak", "shot", 8.0),
        (WIND, "windboom", "armwin", "explosion", 300.0),
        (WIND, "windboom", "armwin", "self_destruct", 300.0),
        (SHELL, "corlevlr_shell", "corlevlr", "shot", 24.0),
        (BOMB, "crawl_blast", "corroach", "self_destruct", 350.0),
        (CRASH, "aircraft_boom", "corhurc", "explosion", 200.0),
        (MAKER, "makerboom", "armmakr", "explosion", 100.0),
        (COMMANDER, "commanderboom", "corcom", "explosion", 300.0),
    ],
    schema=chains.OWNER_SCHEMA,
    orient="row",
)
WEAPONS = chains.Weapons(owners=OWNERS, bombs=pl.DataFrame({"unit_def": ["corroach"]}))
#: Every unit is owned by its team from frame 0 until its death, but aircraft 40, which
#: had a life before.
FORMER_LIFE = {"unit_id": 40, "life": 1, "team": 0, "from_frame": 0, "until_frame": 4000}
REBUILT_FROM = 4100


def died(frame, unit, unit_def, team, weapon, x, z, *, by_team=-1, attacker=-1, built=True):
    return {
        "frame": frame,
        "unit_id": unit,
        "unit_def": unit_def,
        "team": team,
        "attacker": attacker,
        "by_team": by_team,
        "weapon_def": weapon,
        "built": built,
        "reclaimed": weapon == -12,
        "x": float(x),
        "z": float(z),
    }


DEATHS = {
    # an enemy kills a wind turbine; its explosion kills a turbine next to it, whose
    # explosion kills a third unit out of the first's reach: both count for the enemy
    "enemy kill": died(100, 1, "armwin", 0, NAMED_SHOT, 0, 0, by_team=2, attacker=50),
    "chain, one step": died(103, 3, "armwin", 0, WIND, 300, 0),
    "chain, two steps": died(108, 4, "armpw", 0, WIND, 600, 0),
    # within reach of both turbines: the nearer in time is taken, and both are the enemy's
    "chain, two fit": died(105, 2, "armpw", 0, WIND, 10, 0),
    # our own turbine self-destructs: the enemy unit it kills is the enemy's loss to us,
    # ours stays uncounted
    "own self-destruct": died(200, 5, "armwin", 0, -10, 5000, 0),
    "enemy in own blast": died(202, 6, "corak", 2, WIND, 5100, 0),
    "own in own blast": died(203, 7, "armpw", 0, WIND, 5050, 0),
    # no turbine died near it before
    "no source": died(300, 8, "armpw", 0, WIND, 9000, 9000),
    # we kill an enemy artillery unit; its shell in flight lands after
    "shooter killed": died(400, 9, "corlevlr", 2, NAMED_SHOT, 2000, 2000, by_team=0),
    "shot after death": died(450, 10, "armpw", 0, SHELL, 2500, 2000),
    # a factory the enemy destroyed, and one we blew up, each with a unit being built,
    # whose death the engine writes before the factory's
    "built in it": died(500, 12, "armpw", 0, -15, 3000, 3000, built=False),
    "factory killed": died(500, 11, "armlab", 0, NAMED_SHOT, 3000, 3000, by_team=2),
    "built in own": died(600, 14, "armpw", 0, -15, 3500, 3000, built=False),
    "own factory": died(600, 13, "armlab", 0, -10, 3500, 3000),
    # aircraft crashing soon after an enemy hit, and in a long fall after an early one
    "crash, hit": died(700, 15, "armfig", 0, -8, 4000, 4000),
    "crash, long fall": died(2000, 16, "armfig", 0, -8, 4000, 4500),
    # an enemy crawling bomb detonates: spent by its side, and what it kills is our loss
    "bomb": died(900, 17, "corroach", 2, -17, 7000, 7000),
    "bomb's victim": died(901, 18, "armpw", 0, BOMB, 7050, 7000),
    # left to nobody
    "decay": died(1100, 19, "armpw", 0, -19, 100, 9000),
    "gadget": died(1100, 20, "armmex", 0, -21, 200, 9000),
    # an enemy turbine we destroy and one its owner blows up, both next to an enemy unit:
    # the nearer in time is its own side's, the other ours
    "we kill a turbine": died(1000, 21, "armwin", 2, NAMED_SHOT, 8000, 0, by_team=0),
    "it blows up another": died(1001, 22, "armwin", 2, -10, 8200, 0),
    "between the two": died(1003, 23, "corak", 2, WIND, 8100, 0),
    # a factory blown up by the explosion of the turbine it was building, which died with
    # it: each is the other's source, and neither chain begins anywhere. (A unit being
    # built does not explode; the export marks this one finished so that the chain has a
    # cycle to stop at.)
    "turbine being built": died(1200, 24, "armwin", 0, -15, 6000, 6000),
    "factory it blew up": died(1200, 25, "armlab", 0, WIND, 6000, 6000),
    # we shoot down an enemy bomber, which crashes into our metal makers and sets off one
    # after another: the enemy's aircraft is in the chain, so they are our loss in the fight
    "bomber shot down": died(3000, 30, "corhurc", 2, -8, 9000, 500),
    "field under the bomber": died(3001, 31, "armmakr", 0, CRASH, 9100, 500),
    "field next to it": died(3003, 32, "armmakr", 0, MAKER, 9180, 500),
    # we kill an enemy commander, whose blast takes our unit and theirs
    "commander we kill": died(
        3500, 33, "corcom", 2, NAMED_SHOT, 9000, 3000, by_team=0, attacker=81
    ),
    "ours in its blast": died(3501, 34, "armpw", 0, COMMANDER, 9100, 3000),
    "theirs in its blast": died(3501, 35, "corak", 3, COMMANDER, 8900, 3000),
    # an enemy aircraft nobody hit crashes: what it destroys of its own side counts for
    # nobody, what it destroys of ours is our loss
    "crash nobody hit": died(3800, 36, "corhurc", 2, -8, 12000, 0),
    "its side under it": died(3801, 37, "corak", 2, CRASH, 12050, 0),
    "our side under it": died(3801, 38, "armpw", 0, CRASH, 11950, 0),
    # an aircraft whose id an aircraft the enemy hit had before it
    "crash, a former life hit": died(4500, 40, "armfig", 0, -8, 13000, 0),
    # aircraft whose last damage written names several enemies: the one that did the most
    # damage then is credited, not the unit sent nor the lowest number; summed over its
    # rows; and of two that did as much, the lowest number
    "crash, tied hits": died(2500, 41, "armfig", 0, -8, 14000, 0),
    "crash, damage summed": died(2600, 42, "armfig", 0, -8, 14500, 0),
    "crash, tied damage": died(2700, 43, "armfig", 0, -8, 15000, 0),
    # two steps with a second fitting death: only the second step's changes the result
    "own blows up first": died(4999, 61, "armwin", 0, -10, 20000, 200),
    "enemy kill, nearest": died(
        5000, 60, "armwin", 0, NAMED_SHOT, 20000, 0, by_team=2, attacker=83
    ),
    "enemy kill, earlier": died(4998, 62, "armwin", 0, NAMED_SHOT, 20300, 100, by_team=2),
    "chained between": died(5001, 63, "armwin", 0, WIND, 20000, 100),
    "two ambiguous steps": died(5002, 64, "armpw", 0, WIND, 20150, 100),
    # three turbines near a fourth: the enemy's beyond the radius and its margin (though
    # within the 400 the step once took at least) and the enemy's unfinished do not fit;
    # our own self-destructed one does
    "far, the enemy's": died(5999, 70, "armwin", 0, NAMED_SHOT, 30380, 0, by_team=2),
    "unfinished, the enemy's": died(
        5999, 71, "armwin", 0, NAMED_SHOT, 30010, 0, by_team=2, built=False
    ),
    "near, our own": died(5997, 72, "armwin", 0, -10, 30048, 0),
    "competing sources": died(6000, 73, "armwin", 0, WIND, 30000, 0),
    # units whose ids earlier units of a builder that dies now had: the builder of one's
    # present life lives, and the other's present life had no builder
    "product, its builder alive": died(7100, 80, "armpw", 0, -15, 31000, 5000, built=False),
    "product of no builder": died(7100, 83, "armpw", 0, -15, 31000, 5100, built=False),
    "its former builder": died(7100, 81, "armlab", 0, NAMED_SHOT, 31000, 5000, by_team=2),
    # our turbine destroyed by our own fire: the enemy in its blast is the enemy's loss to
    # us, ours counts for nobody
    "own fire": died(8000, 90, "armwin", 0, NAMED_SHOT, 40000, 0, by_team=1, attacker=91),
    "enemy in its blast": died(8001, 92, "corak", 2, WIND, 40100, 0),
    "ours in that blast": died(8001, 93, "armpw", 0, WIND, 39900, 0),
}
#: Units built and their builders: unit, frame, builder (None for none).
BUILT_BY = [
    (12, 450, 11),
    (14, 550, 13),
    (24, 1150, 25),
    (80, 100, 81),
    (80, 7000, 82),
    (83, 50, 81),
    (83, 7000, None),
]
#: Damage: unit hit, its team, frame, attacker, its team, damage.
HITS = [
    # the enemy hit the first aircraft 50 frames before it crashed, and the second long
    # before; a teammate hit the second just before
    (15, 0, 650, 70, 2, 10.0),
    (16, 0, 800, 71, 2, 10.0),
    (16, 0, 1990, 72, 1, 10.0),
    (30, 2, 2950, 80, 0, 10.0),
    # the enemy hit aircraft 40 in its life before
    (40, 0, 3950, 82, 2, 10.0),
    # a fighter sent at the target (74) and a tower nobody sends (75), at the last frame
    # written; the fighter's earlier, larger hit does not decide it
    (41, 0, 2400, 74, 2, 100.0),
    (41, 0, 2480, 74, 2, 15.0),
    (41, 0, 2480, 75, 3, 40.0),
    (42, 0, 2580, 76, 2, 30.0),
    (42, 0, 2580, 77, 2, 20.0),
    (42, 0, 2580, 77, 2, 20.0),
    (43, 0, 2680, 79, 2, 25.0),
    (43, 0, 2680, 78, 3, 25.0),
]
#: name: (counted, the side it counts for, by a unit or an action of it, the unit
#: credited, when it acted, how its chain began, in how many links, counted by the root)
EXPECTED = {
    "enemy kill": (True, 1, "action", 50, 100, "named", 0, True),
    "chain, one step": (True, 1, "action", 50, 100, "named", 1, True),
    "chain, two steps": (True, 1, "action", 50, 100, "named", 2, True),
    "chain, two fit": (True, 1, "action", 50, 100, "named", 2, True),
    "own self-destruct": (False, None, None, None, None, "own order", 0, False),
    "enemy in own blast": (True, 0, "unit", 5, 200, "own order", 1, True),
    "own in own blast": (False, None, None, None, None, "own order", 1, False),
    "no source": (False, None, None, None, None, "explosion", 0, False),
    "shooter killed": (True, 0, "action", -1, 400, "named", 0, True),
    "shot after death": (True, 1, "action", 9, 400, "shot", 0, True),
    "built in it": (True, 1, "action", -1, 500, "named", 1, True),
    "factory killed": (True, 1, "action", -1, 500, "named", 0, True),
    "built in own": (False, None, None, None, None, "own order", 1, False),
    "own factory": (False, None, None, None, None, "own order", 0, False),
    "crash, hit": (True, 1, "action", 70, 650, "crash", 0, True),
    "crash, long fall": (False, None, None, None, None, "crash", 0, False),
    "bomb": (False, None, None, 17, 900, "bomb", 0, False),
    "bomb's victim": (True, 1, "unit", 17, 900, "bomb", 1, True),
    "decay": (False, None, None, None, None, "decay", 0, False),
    "gadget": (False, None, None, None, None, "lua", 0, False),
    "we kill a turbine": (True, 0, "action", -1, 1000, "named", 0, True),
    "it blows up another": (False, None, None, None, None, "own order", 0, False),
    "between the two": (False, None, None, None, None, "own order", 1, False),
    "turbine being built": (False, None, None, None, None, "explosion", 1, False),
    "factory it blew up": (False, None, None, None, None, "factory", 1, False),
    "bomber shot down": (True, 0, "action", 80, 2950, "crash", 0, True),
    "field under the bomber": (True, 1, "unit", 30, 3000, "crash", 1, False),
    "field next to it": (True, 1, "unit", 30, 3000, "crash", 2, False),
    "commander we kill": (True, 0, "action", 81, 3500, "named", 0, True),
    "ours in its blast": (True, 1, "unit", 33, 3500, "named", 1, False),
    "theirs in its blast": (True, 0, "action", 81, 3500, "named", 1, True),
    "crash nobody hit": (False, None, None, None, None, "crash", 0, False),
    "its side under it": (False, None, None, None, None, "crash", 1, False),
    "our side under it": (True, 1, "unit", 36, 3800, "crash", 1, False),
    "crash, a former life hit": (False, None, None, None, None, "crash", 0, False),
    "crash, tied hits": (True, 1, "action", 75, 2480, "crash", 0, True),
    "crash, damage summed": (True, 1, "action", 77, 2580, "crash", 0, True),
    "crash, tied damage": (True, 1, "action", 78, 2680, "crash", 0, True),
    "own blows up first": (False, None, None, None, None, "own order", 0, False),
    "enemy kill, nearest": (True, 1, "action", 83, 5000, "named", 0, True),
    "enemy kill, earlier": (True, 1, "action", -1, 4998, "named", 0, True),
    "chained between": (True, 1, "action", 83, 5000, "named", 1, True),
    "two ambiguous steps": (True, 1, "action", 83, 5000, "named", 2, True),
    "far, the enemy's": (True, 1, "action", -1, 5999, "named", 0, True),
    "unfinished, the enemy's": (True, 1, "action", -1, 5999, "named", 0, True),
    "near, our own": (False, None, None, None, None, "own order", 0, False),
    "competing sources": (False, None, None, None, None, "own order", 1, False),
    "product, its builder alive": (False, None, None, None, None, "factory", 0, False),
    "product of no builder": (False, None, None, None, None, "factory", 0, False),
    "its former builder": (True, 1, "action", -1, 7100, "named", 0, True),
    "own fire": (False, None, None, None, None, "named", 0, False),
    "enemy in its blast": (True, 0, "unit", 90, 8000, "named", 1, True),
    "ours in that blast": (False, None, None, None, None, "named", 1, False),
}
#: The deaths with a second fitting death at a step, with whether taking it at some step,
#: and at the first such step, would change whether they count.
AMBIGUOUS = {
    "chain, two fit": (False, False),
    "between the two": (True, True),
    "chained between": (True, True),
    "two ambiguous steps": (True, False),
}
#: Besides the deaths with a destroyer of the other side named, `Deaths.of` gave two to the
#: enemy that hurt them: "own in own blast", which the chains leave to nobody, and "chain,
#: one step", which they count as well.
HURT = ("own in own blast", "chain, one step")


def decided_names() -> list[str]:
    named = [
        name
        for name, death in DEATHS.items()
        if death["by_team"] >= 0 and ALLY[death["by_team"]] != ALLY[death["team"]]
    ]
    return [*named, *HURT]


def decided_deaths() -> pl.DataFrame:
    rows = []
    for name in decided_names():
        death = DEATHS[name]
        rows.append(
            {
                **{key: death[key] for key in ("frame", "unit_id", "unit_def", "team", "x", "z")},
                "ally": ALLY[death["team"]],
                "killer_ally": 1 - ALLY[death["team"]],
                "attacker": death["attacker"],
                "action_frame": death["frame"],
                "static": False,
                "extractor": False,
                "finished": True,
                "metal": 100.0 + death["unit_id"],
                "value": 100.0 + death["unit_id"],
            }
        )
    return pl.DataFrame(rows, schema=outcomes.DEATH_SCHEMA)


def ownership(destroyed: pl.DataFrame) -> pl.DataFrame:
    rows = [
        {
            "unit_id": row["unit_id"],
            "life": 1,
            "team": row["team"],
            "from_frame": 0,
            "until_frame": row["frame"],
        }
        for row in destroyed.iter_rows(named=True)
        if row["unit_id"] != FORMER_LIFE["unit_id"]
    ]
    rows += [
        FORMER_LIFE,
        {**FORMER_LIFE, "life": 2, "from_frame": REBUILT_FROM, "until_frame": 4500},
    ]
    return pl.DataFrame(rows).cast({"unit_id": pl.Int64, "team": pl.Int32})


@pytest.fixture(scope="module")
def chained(tmp_path_factory):
    return run_chains(tmp_path_factory.mktemp("chains"))


def run_chains(folder, hits=HITS):
    """The chain step on `DEATHS` with the damage `hits`: each death's cause by name, the
    deaths counted, the causes as the query gives them, and the tables it read."""
    destroyed = pl.DataFrame(
        [{"event_order": order, **death} for order, death in enumerate(DEATHS.values(), 1)],
        schema=outcomes.DESTROYED_SCHEMA,
    )
    hits = pl.DataFrame(
        hits,
        schema={
            "unit_id": pl.Int64,
            "team": pl.Int32,
            "frame": pl.Int64,
            "attacker": pl.Int64,
            "attacker_team": pl.Int32,
            "damage": pl.Float64,
        },
        orient="row",
    )
    costs = destroyed.select(
        "frame",
        "unit_id",
        "unit_def",
        pl.col("built").alias("finished"),
        pl.lit(False).alias("static"),
        pl.lit(False).alias("extractor"),
        (100.0 + pl.col("unit_id")).alias("metal"),
        (100.0 + pl.col("unit_id")).alias("value"),
    )
    tables = {
        "destroyed": destroyed,
        "built_by": pl.DataFrame(BUILT_BY, schema=outcomes.BUILT_BY_SCHEMA, orient="row"),
        "teams": pl.DataFrame({"team": list(ALLY), "ally_team": list(ALLY.values())}).cast(
            pl.Int32
        ),
        "weapon_owners": WEAPONS.owners,
        "crawling_bombs": WEAPONS.bombs,
        "damage": hits,
        "first_hits": hits.head(0),
        "ownership": ownership(destroyed),
        "deaths_of": decided_deaths(),
        "death_costs": costs,
    }
    with outcomes.connect(folder) as connection:
        for name, frame in tables.items():
            views_sql.table_of(connection, name, frame)
        outcomes.run(connection, "01_death_chains.sql")
        causes = outcomes.death_causes(connection)
        counted = outcomes.counted_deaths(connection)
    names = dict(enumerate(DEATHS, 1))
    return SimpleNamespace(
        causes={names[row["event_order"]]: row for row in causes.iter_rows(named=True)},
        counted=counted,
        frame=causes,
        tables=tables,
    )


def test_a_death_counts_when_its_chain_holds_a_unit_or_an_action_of_the_other_side(chained):
    causes = chained.causes
    columns = (
        "counted",
        "owner_ally",
        "credit_kind",
        "attacker",
        "action_frame",
        "start_cause",
        "links",
        "counted_by_root",
    )
    found = {name: tuple(row[column] for column in columns) for name, row in causes.items()}
    assert found == EXPECTED


def test_a_crash_is_credited_alike_whatever_the_order_of_the_damage_rows(tmp_path):
    reordered = run_chains(tmp_path, hits=list(reversed(HITS)))
    columns = ("counted", "owner_ally", "attacker", "action_frame")
    found = {
        name: tuple(row[column] for column in columns) for name, row in reordered.causes.items()
    }
    expected = {name: (row[0], row[1], row[3], row[4]) for name, row in EXPECTED.items()}
    assert found == expected


def test_the_fight_counts_what_the_root_rule_counts_and_the_other_sides_units(chained):
    causes = chained.causes
    newly = sorted(
        name for name, row in causes.items() if row["counted"] and not row["counted_by_root"]
    )
    assert newly == [
        "field next to it",
        "field under the bomber",
        "our side under it",
        "ours in its blast",
    ]
    assert not [name for name, row in causes.items() if row["counted_by_root"] > row["counted"]]


def test_only_a_detonated_bomb_is_spent(chained):
    causes = chained.causes
    assert sorted(name for name, row in causes.items() if row["spent"]) == ["bomb"]


def test_every_step_with_a_second_fitting_death_is_tried_in_turn(chained):
    causes = chained.causes
    found = {
        name: (row["flips"], row["flips_first"]) for name, row in causes.items() if row["ambiguous"]
    }
    assert found == AMBIGUOUS


def test_the_missions_count_named_deaths_as_decided_and_the_counted_chains(chained):
    counted = chained.counted
    expected = {
        DEATHS[name]["unit_id"]: EXPECTED[name][1]
        for name in DEATHS
        if EXPECTED[name][0] and DEATHS[name]["by_team"] < 0
    }
    expected |= {
        DEATHS[name]["unit_id"]: 1 - ALLY[DEATHS[name]["team"]] for name in decided_names()
    }
    expected.pop(DEATHS["own in own blast"]["unit_id"])  # the enemy's under `Deaths.of` only
    expected[DEATHS["bomb"]["unit_id"]] = None  # its side's loss, killed by nobody
    found = {row["unit_id"]: row["killer_ally"] for row in counted.iter_rows(named=True)}
    assert found == expected
    # "chain, one step", which `Deaths.of` decided too, counts once
    assert counted.height == len(expected)
    bomb = counted.row(by_predicate=pl.col("unit_id") == 17, named=True)
    assert (bomb["ally"], bomb["metal"], bomb["x"]) == (1, 117.0, 7000.0)
    shell = counted.row(by_predicate=pl.col("unit_id") == 10, named=True)
    assert (shell["attacker"], shell["frame"], shell["action_frame"]) == (9, 450, 400)


def test_the_weapon_table_names_each_numbers_unit_types():
    names = pl.DataFrame(
        {
            "weapon_def": [0, 1, 2, 3, 4],
            "name": ["WindBoom", "armpw_gun", "corsplit_rocket_split", "armpw_gun2", "blank"],
            "area_of_effect": [90.0, 8.0, 20.0, 8.0, 0.0],
        }
    )
    unit_weapons = pl.DataFrame(
        {
            "unit_def": ["armwin", "armwin", "armpw", "corsplit", "corsplit_x"],
            "role": ["explosion", "self_destruct", "shot", "shot", "shot"],
            "weapon": ["windboom", "windboom", "armpw_gun", "corsplit_rocket", "armpw_gun"],
        }
    )
    found = chains.weapon_owners(names, unit_weapons)
    # weapons 2 and 3 are listed by no type: each is the type's whose name and an
    # underscore it begins with, the longest such name; "blank" is nobody's
    assert found.select("weapon_def", "unit_def", "role", "reach").rows() == [
        (0, "armwin", "explosion", 90.0),
        (0, "armwin", "self_destruct", 90.0),
        (1, "armpw", "shot", 8.0),
        (1, "corsplit_x", "shot", 8.0),
        (2, "corsplit", "shot", 20.0),
        (3, "armpw", "shot", 8.0),
    ]


def test_a_game_version_without_a_weapon_table_says_how_to_write_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="own_games_weapons.py"):
        chains.read_weapons(tmp_path, "Beyond All Reason test-1", {})


def run_events() -> pl.DataFrame:
    """Two games' life events: corak shoots, armwin dies by its death explosion (weapon 5,
    no attacker named) and its neighbours after it, and two building types share the
    explosion weapon 6 the engine names their owners for."""
    rows = []

    def add(game, frame, kind, unit, unit_def, *, attacker=-1, weapon=-1, x=0.0):
        rows.append(
            {
                "game": game,
                "event_order": len(rows),
                "frame": frame,
                "kind": kind,
                "unit_id": unit,
                "unit_def": unit_def,
                "team": 0,
                "attacker": attacker,
                "weapon_def": weapon,
                "x": x,
                "z": 0.0,
            }
        )

    for game in ("a", "b"):
        add(game, 0, "created", 1, "corak")
        add(game, 0, "created", 2, "armllt")
        add(game, 0, "created", 3, "armhlt")
        for victim in range(10, 14):
            add(game, 0, "created", victim, "armpw", x=100.0 * victim)
        add(game, 100, "destroyed", 10, "armpw", attacker=1, weapon=3, x=1000.0)
        add(game, 100, "created", 20, "armwin", x=1100.0)
        add(game, 200, "destroyed", 20, "armwin", attacker=1, weapon=3, x=1100.0)
        add(game, 201, "destroyed", 11, "armpw", weapon=5, x=1150.0)
        add(game, 300, "destroyed", 12, "armpw", attacker=2, weapon=6, x=1200.0)
        add(game, 300, "destroyed", 13, "armpw", attacker=3, weapon=6, x=1300.0)
    return pl.DataFrame(rows, schema=chains.RUN_EVENT_SCHEMA)


def test_the_guess_from_the_games_is_checked_against_the_weapon_table(tmp_path):
    owners = pl.DataFrame(
        [
            (3, "corak_gun", "corak", "shot", 8.0),
            (5, "windboom", "armwin", "explosion", 90.0),
            (6, "smallbuildingexplosion", "armhlt", "explosion", 250.0),
            (6, "smallbuildingexplosion", "armllt", "explosion", 250.0),
            (7, "small", "armpw", "explosion", 20.0),
        ],
        schema=chains.OWNER_SCHEMA,
        orient="row",
    )
    weapons = chains.Weapons(owners=owners, bombs=pl.DataFrame(schema={"unit_def": pl.String}))
    with outcomes.connect(tmp_path) as connection:
        guessed = chains.weapon_roles(connection, run_events(), weapons)
    roles = {row["weapon_def"]: row for row in guessed.roles.iter_rows(named=True)}
    margin, least = outcomes.REACH_MARGIN, outcomes.NEIGHBOUR_REACH
    assert {
        number: (row["role"], row["owner_def"], row["name"]) for number, row in roles.items()
    } == {
        3: ("shot", "corak", None),
        5: ("explosion", None, "windboom"),
        6: ("explosion", None, "smallbuildingexplosion"),
    }
    # the guess reads twice the radius, the game files' ``areaofeffect``
    assert roles[5]["reach"] == max(least, 180.0 + margin)
    assert roles[6]["reach"] == 500.0 + margin
    agreement = chains.role_agreement(guessed, weapons)
    assert agreement.select("weapon_def", "same_role", "same_family").rows() == [
        (3, True, True),
        (5, True, True),
        (6, True, True),
    ]
    # a table that disagrees shows
    wrong = chains.Weapons(
        owners=owners.with_columns(
            pl.when(pl.col("weapon_def") == 5)
            .then(pl.lit("armmakr"))
            .otherwise(pl.col("unit_def"))
            .alias("unit_def")
        ),
        bombs=weapons.bombs,
    )
    changed = chains.role_agreement(guessed, wrong)
    assert changed.filter(~pl.col("same_family"))["weapon_def"].to_list() == [5]
