"""Tests for `reason8 analysis player-objectives` (small frames made by hand; no data needed)."""

import numpy as np
import polars as pl
import pytest

from reason8.analysis import player_objectives as po
from reason8.analysis import player_objectives_report as report
from reason8.game.unitdefs import UnitDef

SECOND = 30  # frames


def unit(name, **fields):
    return UnitDef(name, fields)


def test_unit_facts_sort_units_into_the_gadgets_buckets_and_milestones():
    fusion = po.unit_facts(
        unit(
            "fus",
            metalcost=3000,
            energycost=18000,
            energymake=750,
            customparams={"unitgroup": "energy", "techlevel": 2},
        )
    )
    assert fusion["value"] == pytest.approx(3000 + 18000 / 60)
    assert fusion["bucket"] == "economy" and fusion["side"] == "eco"
    assert fusion["m_fusion"] and fusion["m_tech2"] and not fusion["m_afus"]
    lab = po.unit_facts(unit("lab", builder=True, workertime=100, buildoptions=["bot"]))
    assert lab["bucket"] == "factories" and not lab["m_nano"]
    turret = po.unit_facts(unit("turret", builder=True, workertime=200))
    assert turret["bucket"] == "builders" and turret["m_nano"]
    constructor = po.unit_facts(unit("con", builder=True, workertime=50, speed=40))
    assert constructor["bucket"] == "builders" and not constructor["m_nano"]
    plane = po.unit_facts(unit("plane", speed=200, canfly=True, weapons={1: {}}))
    assert plane["bucket"] == "air" and plane["m_air"] and plane["strike_class"] == "air"
    boat = po.unit_facts(unit("boat", speed=60, movementclass="BOAT3", weapons={1: {}}))
    assert boat["bucket"] == "sea" and boat["m_naval"]
    tower = po.unit_facts(unit("tower", weapons={1: {}}, customparams={"unitgroup": "weapon"}))
    assert tower["bucket"] == "defense" and tower["side"] == "mil"
    cannon = po.unit_facts(unit("cannon", customparams={"islrpc": True, "techlevel": 2}))
    assert (
        cannon["bucket"] == "strategic"
        and cannon["m_lrpc"]
        and cannon["strike_class"] == "artillery"
    )
    radar = po.unit_facts(unit("radar", radardistance=2000, customparams={"unitgroup": "util"}))
    assert radar["m_radar"] and radar["bucket"] == "utility"
    commander = po.unit_facts(
        unit("com", builder=True, workertime=300, speed=37, customparams={"iscommander": True})
    )
    assert commander["commander"] and commander["bucket"] == "builders"


def deaths(rows):
    """Enemy kills on team 1 by team 2: (second, side, value, killer class)."""
    return pl.DataFrame(
        [
            {
                "frame": second * SECOND,
                "team": 1,
                "side": side,
                "commander": False,
                "lost_value": value,
                "cause": "enemy",
                "killer": 2,
                "attacker_class": attacker,
                "attacker_nuke": False,
            }
            for second, side, value, attacker in rows
        ],
        schema_overrides={"team": pl.Int16, "killer": pl.Int16},
    )


def values(eco, mil):
    return pl.DataFrame(
        {"team": [1], "frame": [0], "eco_value": [eco], "mil_value": [mil]},
        schema_overrides={"team": pl.Int16},
    )


def test_strikes_join_kills_close_together_and_need_value_and_share():
    kills = deaths(
        [
            (100, "eco", 200, "ground"),
            (115, "eco", 200, "air"),  # 15 s later: the same strike, 400 in all
            (200, "mil", 250, "ground"),  # 85 s later: a strike of its own, under 300
        ]
    )
    marks = po._strikes(kills, values(eco=3000, mil=1000))
    strikes = [mark for mark in marks if mark["key"] == "eco_strike"]
    assert len(strikes) == 1 and strikes[0]["frame"] == 100 * SECOND
    assert strikes[0]["value"] == 400 and strikes[0]["share"] == pytest.approx(400 / 3000)
    assert not [mark for mark in marks if mark["key"] == "army_loss"]
    raids = [mark for mark in marks if mark["key"] == "raid"]
    assert len(raids) == 1 and raids[0]["team"] == 2 and raids[0]["victim"] == 1
    # the same losses against a much larger economy are no strike: under a tenth, under 4,000
    assert not po._strikes(kills, values(eco=10_000, mil=1000))


def test_logistic_fit_recovers_a_known_slope():
    rng = np.random.default_rng(1)
    features = rng.normal(size=(5000, 1))
    outcome = (rng.random(5000) < 1 / (1 + np.exp(-(0.5 + 2 * features[:, 0])))).astype(float)
    beta = report.fit_logistic(features, outcome)
    assert beta[0] == pytest.approx(0.5, abs=0.15) and beta[1] == pytest.approx(2, abs=0.2)
    errors = report.robust_errors(beta, features, outcome, np.arange(5000))
    assert 0 < errors[1] < 0.2


def test_auc_counts_ties_as_half():
    assert report.auc(np.array([0.1, 0.4, 0.4, 0.9]), np.array([0, 0, 1, 1])) == pytest.approx(
        0.875
    )
