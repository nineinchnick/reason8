"""Tests for what happened at a threat (`reason8.analysis.threat_outcomes`)."""

import numpy as np
import polars as pl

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
