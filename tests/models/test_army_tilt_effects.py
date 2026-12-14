"""The forward tilt's effects through the team-block constants, the noise, the stop
rule and the draws the library recorded."""

import json

import numpy as np
import polars as pl
import pytest

from reason8.army import tilt_effects
from reason8.army.tilt_effects import Interval


def _explore(games=40, effect=1.0, seed=0, levels=(0, 1, 2, 3)):
    """Player-blocks of explore games with a known effect of the highest β and a constant
    per team-block, and the tilts drawn."""
    generator = np.random.default_rng(seed)
    rows = []
    for game in range(games):
        for block in range(6):
            constant = generator.normal(0, 5)
            for team in range(8):
                beta = levels[int(generator.integers(0, len(levels)))]
                outcome = constant + effect * (beta == levels[-1]) + generator.normal(0, 1)
                rows.append(
                    {
                        "game": f"g{game}",
                        "team": team,
                        "ally_team": 0,
                        "block": block,
                        "beta": beta,
                        "probability": 1 / len(levels),
                        "extractors_change": outcome,
                        "ai": "Reason8",
                    }
                )
    blocks = pl.DataFrame(rows, schema_overrides={"team": pl.Int16})
    tilts = blocks.select("game", "team", "block", "beta", "probability")
    games_table = pl.DataFrame(
        {
            "game": [f"g{game}" for game in range(games) for _ in range(8)],
            "team": [team for _ in range(games) for team in range(8)],
            "ally_team": [0] * (games * 8),
            "neighbours": [
                [other for other in (team - 1, team + 1) if 0 <= other < 8]
                for _ in range(games)
                for team in range(8)
            ],
        },
        schema_overrides={"team": pl.Int16},
    )
    return blocks.drop("beta", "probability"), tilts, games_table


def test_effects_recover_the_effect_through_the_team_block_constants():
    blocks, tilts, games = _explore()

    rows = tilt_effects.with_tilts(blocks, tilts, games)
    found = tilt_effects.effects(rows)

    assert found["effect_3"] == pytest.approx(1.0, abs=0.15)
    assert found["effect_1"] == pytest.approx(0.0, abs=0.15)
    assert found["spillover"] == pytest.approx(0.0, abs=0.1)
    intervals = tilt_effects.resampled(rows, draws=50)
    assert intervals["effect_3"].low > 0.5
    assert intervals["effect_1"].low < 0 < intervals["effect_1"].high


def test_effects_take_the_levels_drawn():
    blocks, tilts, games = _explore(levels=(0, 3))

    intervals = tilt_effects.resampled(tilt_effects.with_tilts(blocks, tilts, games), draws=20)

    assert set(intervals) == {"effect_3", "spillover"}
    assert intervals["effect_3"].estimate == pytest.approx(1.0, abs=0.15)


def test_noise_measures_the_spread_after_the_constants():
    blocks, _, games = _explore(games=20, effect=0.0)

    measured = tilt_effects.noise(blocks, games, placebos=40)

    assert measured.raw_sigma > 4
    assert measured.sigma == pytest.approx(1.0, abs=0.1)
    assert measured.placebo_se == pytest.approx(measured.naive_se, rel=0.35)
    assert tilt_effects.games_needed(measured, effect=measured.placebo_se) == pytest.approx(
        20 * tilt_effects.Z_POWER**2
    )


@pytest.mark.parametrize(
    ("effect", "metal", "mechanics", "expected"),
    [
        (Interval(0.0, -0.08, 0.09), Interval(0.1, -0.1, 0.3), True, "fail"),
        (Interval(0.5, 0.2, 0.8), Interval(0.1, 0.01, 0.2), True, "pass"),
        (Interval(0.5, 0.2, 0.8), Interval(-0.1, -0.2, 0.0), True, "in between"),
        (Interval(0.5, 0.2, 0.8), Interval(0.1, 0.01, 0.2), None, "in between"),
        (Interval(0.1, -0.2, 0.4), Interval(0.1, 0.01, 0.2), True, "in between"),
    ],
)
def test_verdict(effect, metal, mechanics, expected):
    assert tilt_effects.verdict(effect, metal, mechanics) == expected


def test_verdict_takes_the_experiments_band():
    effect, metal = Interval(0.07, -0.06, 0.21), Interval(-0.08, -0.13, -0.03)
    assert tilt_effects.verdict(effect, metal, True) == "in between"
    assert tilt_effects.verdict(effect, metal, True, negligible=0.25) == "fail"


def test_drawn_tilts_from_the_decision_events(tmp_path):
    folder = tmp_path / "run" / "reason8" / "events"
    folder.mkdir(parents=True)
    lines = [
        {
            "v": 1,
            "frame": 2700,
            "team": 0,
            "ai": 0,
            "kind": "general_decision",
            "beta": 2.0,
            "beta_p": 0.25,
            "block": 0,
        },
        {
            "v": 1,
            "frame": 3600,
            "team": 0,
            "ai": 0,
            "kind": "general_decision",
            "beta": 2.0,
            "beta_p": 0.25,
            "block": 0,
        },
        {
            "v": 1,
            "frame": 900,
            "team": 1,
            "ai": 1,
            "kind": "general_decision",
            "beta": 0.0,
            "beta_p": 1.0,
            "block": -1,
        },
        {
            "v": 1,
            "frame": 8100,
            "team": 1,
            "ai": 1,
            "kind": "general_decision",
            "beta": 3.0,
            "beta_p": 0.25,
            "block": 1,
        },
    ]
    text = "\n".join(json.dumps(line) for line in lines) + '\n{"v": 1, "frame"'
    (folder / "2026-12-13_10-00-00_1_Reason8.jsonl").write_text(text)

    drawn = tilt_effects.drawn_tilts(tmp_path / "run")

    assert drawn.rows() == [(0, 0, 2.0, 0.25), (1, 1, 3.0, 0.25)]
