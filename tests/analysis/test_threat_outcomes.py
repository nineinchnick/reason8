"""Tests for what happened at a threat (`reason8.analysis.threat_outcomes`)."""

import numpy as np
import polars as pl
import pytest

from reason8.analysis import army as analysis
from reason8.analysis import threat_outcomes
from reason8.context.entities import TIMELINES
from reason8.headless.tables import TABLE_SCHEMAS

SPOTS = pl.DataFrame(
    schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
)
UNIT_CLASS = {
    "armsolar": ("structure", 150.0, False, False),
    "corak": ("raider", 50.0, True, False),
}


def game() -> analysis.Game:
    """Team 0's solar (1) at (0, 0), team 1's raider (2) at (100, 0) and another (3) far."""
    units = [
        {"unit_id": 1, "unit_def": "armsolar", "team": 0, "x": 0, "z": 0, "moves": False},
        {"unit_id": 2, "unit_def": "corak", "team": 1, "x": 100, "z": 0, "moves": True},
        {"unit_id": 3, "unit_def": "corak", "team": 1, "x": 5000, "z": 0, "moves": True},
    ]
    units = [
        {"match_id": 0, "from_frame": 0, "finished_frame": 0, "until_frame": None, **row}
        for row in units
    ]
    tables = {
        name: pl.DataFrame(units if name == "units" else [], schema=schema)
        for name, schema in TIMELINES.items()
    }
    return analysis.Game(
        tables,
        {0: 0, 1: 1},
        UNIT_CLASS,
        ["armsolar", "corak"],
        [],
        SPOTS,
        state={name: pl.DataFrame(schema=TABLE_SCHEMAS[name]) for name in ("events", "visibility")},
    )


def test_damage_taken_and_dealt_near_the_threat_in_its_span():
    events = pl.DataFrame(
        {"team": [0, 0], "kind": ["economy"] * 2, "run": [0, 0], "frame": [300, 600]}
        | {"x": [0.0, 0.0], "z": [0.0, 0.0]}
    )
    deaths = pl.DataFrame(
        schema={
            "frame": pl.Int64,
            "team": pl.Int64,
            "kind": pl.String,
            "static": pl.Boolean,
            "lost_value": pl.Float64,
            "x": pl.Float64,
            "z": pl.Float64,
            "killer": pl.Int64,
        }
    )
    damage = pl.DataFrame(
        {
            # the raider hits the solar, the team's side hits the raider back, a friendly
            # hit, a hit far away and one after the threat's span
            "frame": [330, 360, 390, 420, 2000],
            "unit_id": [1, 2, 1, 3, 1],
            "team": [0, 1, 0, 1, 0],
            "attacker_team": [1, 0, 0, 0, 1],
            "damage": [50.0, 20.0, 7.0, 9.0, 11.0],
        }
    )
    found = threat_outcomes.threat_rows(game(), events, deaths, 3000, damage)
    assert found.select("damage_taken", "damage_dealt").rows() == [(50.0, 20.0)]
    without = threat_outcomes.threat_rows(game(), events, deaths, 3000)
    assert without.select("damage_taken", "damage_dealt").rows() == [(None, None)]


#: Gaia's team in `side_game`: the state's team rows have it, `analysis.Game.teams` does not.
GAIA = 4
DEATH_SCHEMA = {
    "frame": pl.Int64,
    "team": pl.Int64,
    "kind": pl.String,
    "static": pl.Boolean,
    "lost_value": pl.Float64,
    "x": pl.Float64,
    "z": pl.Float64,
    "killer": pl.Int64,
}


def side_game() -> analysis.Game:
    """Teams 0 and 1 against teams 2 and 3, each with one unit near (0, 0)."""
    units = [
        {"unit_id": team + 1, "unit_def": "corak", "team": team, "x": 10 * team, "z": 0}
        | {"match_id": 0, "from_frame": 0, "finished_frame": 0, "until_frame": None}
        | {"moves": True}
        for team in range(4)
    ]
    return analysis.Game(
        {
            name: pl.DataFrame(units if name == "units" else [], schema=schema)
            for name, schema in TIMELINES.items()
        },
        {0: 0, 1: 0, 2: 1, 3: 1},
        UNIT_CLASS,
        ["armsolar", "corak"],
        [],
        SPOTS,
        state={name: pl.DataFrame(schema=TABLE_SCHEMAS[name]) for name in ("events", "visibility")},
    )


def threats_to(*teams: int) -> pl.DataFrame:
    """A threat to each of `teams` at (0, 0), at frame 300 only."""
    return pl.DataFrame(
        [
            {"team": team, "kind": "front", "run": 0, "frame": 300, "x": 0.0, "z": 0.0}
            for team in teams
        ],
        schema={"team": pl.Int64, "kind": pl.String, "run": pl.Int64, "frame": pl.Int64}
        | {"x": pl.Float64, "z": pl.Float64},
    )


def death(team: int, killer: int | None, value: float, **changed) -> dict:
    return {
        "frame": 330,
        "team": team,
        "kind": "raider",
        "static": False,
        "lost_value": value,
        "x": 0.0,
        "z": 0.0,
        "killer": killer,
    } | changed


def test_a_side_loses_what_all_its_teams_lose_to_the_enemy():
    deaths = pl.DataFrame(
        [
            death(0, 2, 100.0, kind="extractor", static=True),
            death(1, 3, 40.0, kind="extractor", static=True),
            death(1, 0, 1000.0),  # by a teammate
            death(1, 1, 2000.0),  # by its own team
            death(1, 2, 4000.0, x=5000.0),  # far from the threat
            death(1, 2, 8000.0, frame=2000),  # after its span
            death(2, 0, 30.0),
            death(3, 1, 7.0),
        ],
        schema=DEATH_SCHEMA,
    )
    found = threat_outcomes.threat_rows(side_game(), threats_to(0, 1, 2), deaths, 3000)
    ours, teammate, enemy = found.sort("team").iter_rows(named=True)
    assert (ours["lost_value"], ours["ally_lost_value"], ours["killed_value"]) == (100, 140, 37)
    assert (ours["structures_lost"], ours["extractors_lost"]) == (1, 1)
    # every threat of a side at one place counts the same losses and kills of the side
    assert (teammate["ally_lost_value"], teammate["killed_value"]) == (140, 37)
    # what one side loses is what the other kills
    assert (enemy["lost_value"], enemy["ally_lost_value"], enemy["killed_value"]) == (30, 37, 140)


def test_a_death_without_a_known_killer_is_a_loss_and_nobodys_kill():
    """`breakdown.enemy_deaths` names a killer for every death. Without one the deaths are
    still read as destroyed by the enemy."""
    deaths = pl.DataFrame([death(1, None, 5.0)], schema=DEATH_SCHEMA)
    found = threat_outcomes.threat_rows(side_game(), threats_to(0, 2), deaths, 3000)
    names = ("lost_value", "ally_lost_value", "killed_value")
    assert found.sort("team").select(names).rows() == [(0.0, 5.0, 0.0), (0.0, 0.0, 0.0)]


@pytest.mark.parametrize(
    ("attacker_team", "taken"),
    [(2, 50.0), (-1, 50.0), (None, 50.0), (GAIA, 0.0)],
    ids=["enemy", "unknown, -1", "unknown, null", "Gaia"],
)
def test_damage_by_an_unknown_attacker_is_the_enemys_and_by_gaia_nobodys(attacker_team, taken):
    damage = pl.DataFrame(
        {"frame": [330, 330], "unit_id": [1, 2], "team": [0, 1], "damage": [50.0, 50.0]}
    ).with_columns(pl.lit(attacker_team, pl.Int16).alias("attacker_team"))
    deaths = pl.DataFrame(schema=DEATH_SCHEMA)
    found = threat_outcomes.threat_rows(side_game(), threats_to(0), deaths, 3000, damage)
    names = ("damage_taken", "ally_damage_taken", "damage_dealt")
    assert found.select(names).rows() == [(taken, 2 * taken, 0.0)]


def test_a_side_takes_the_damage_all_its_teams_take_from_the_enemy():
    damage = pl.DataFrame(
        {
            # both teams hit by the enemy, a hit by a unit the engine no longer knew, one by a
            # teammate and one by the own team, one after the span, and the side's hits back
            "frame": [330, 330, 330, 330, 330, 2000, 330, 330],
            "unit_id": [1, 2, 2, 2, 2, 2, 3, 4],
            "team": [0, 1, 1, 1, 1, 1, 2, 3],
            "attacker_team": [2, 3, None, 0, 1, 2, 0, 1],
            "damage": [50.0, 20.0, 3.0, 700.0, 900.0, 1100.0, 8.0, 6.0],
        }
    )
    deaths = pl.DataFrame(schema=DEATH_SCHEMA)
    names = ("damage_taken", "ally_damage_taken", "damage_dealt")
    found = threat_outcomes.threat_rows(side_game(), threats_to(0, 2), deaths, 3000, damage)
    assert found.sort("team").select(names).rows() == [(50.0, 73.0, 14.0), (8.0, 14.0, 70.0)]
    without = threat_outcomes.threat_rows(side_game(), threats_to(0), deaths, 3000)
    assert without.select(names).rows() == [(None, None, None)]


@pytest.mark.parametrize("teams", [(), (0,)], ids=["no threat", "a quiet threat"])
def test_threats_without_losses_keep_every_column_and_type(teams):
    deaths = pl.DataFrame(schema=DEATH_SCHEMA)
    damage = pl.DataFrame(schema=TABLE_SCHEMAS["unit_damage"])
    found = threat_outcomes.threat_rows(side_game(), threats_to(*teams), deaths, 3000, damage)
    assert found.schema == pl.Schema(threat_outcomes.THREAT_SCHEMA)
    assert found.schema["ally_lost_value"] == pl.Float64
    assert found.schema["ally_damage_taken"] == pl.Float64
    names = ("lost_value", "ally_lost_value", "damage_taken", "ally_damage_taken")
    assert found.select(names).rows() == [(0.0, 0.0, 0.0, 0.0)] * len(teams)


def test_near_any_of_many_points_is_what_comparing_all_gives():
    random = np.random.default_rng(1)
    radius = 100.0
    xs, zs = np.round(random.random(300) * 40) * 50, np.round(random.random(300) * 40) * 50
    x, z = random.random(4000) * 2400 - 200, random.random(4000) * 2400 - 200
    # points at the radius of a place, some exactly, where a nearest distance cannot decide
    place = random.integers(0, 300, 1000)
    angle = random.random(1000) * 2 * np.pi
    x[:1000], z[:1000] = xs[place] + radius * np.cos(angle), zs[place] + radius * np.sin(angle)
    x[:500:2], z[:500:2] = xs[place[:500:2]] + radius, zs[place[:500:2]]
    x[-2:], z[-2:], xs[-1] = [np.nan, 5.0], [1.0, np.inf], np.nan
    assert x.size * xs.size > threat_outcomes.PAIRS_COMPARED

    found = threat_outcomes.near_any(x, z, xs, zs, radius)

    places = np.unique(np.stack([xs, zs], axis=1), axis=0)
    expected = threat_outcomes._compared(x, z, places, radius)
    np.testing.assert_array_equal(found, expected)
    assert expected[:500:2].all() and 0 < expected[1000:].sum() < 3000
    assert not found[-2:].any()
