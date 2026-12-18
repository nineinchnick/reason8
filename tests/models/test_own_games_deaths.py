"""Tests for the units the enemy destroyed in the bot's own games
(`reason8.army.own_games.outcomes.game_deaths`): `reason8.army.outcomes.Deaths.of`
decides, and each death keeps its unit, its destroyer and how much of it was built."""

import polars as pl
import pytest

from reason8.army.outcomes import HIT_BEFORE
from reason8.army.own_games import outcomes

SIDES = {0: 0, 2: 1}
KINDS = pl.DataFrame(
    {
        "unit_def": ["armpw", "armmex", "armfig"],
        "kind": ["fighter", "extractor", "fighter"],
        "metal": [50.0, 50.0, 80.0],
        "value": [60.0, 58.0, 100.0],
        "static": [False, True, False],
    }
)
#: Units of team 0, each lost at frame 3000 and how: (unit, unit_def, finished, share
#: built, hurt before it in frames or None, destroyer named, destroying unit).
LOSSES = {
    "destroyed by a named unit": (1, "armpw", True, 1.0, None, 2, 51),
    "unnamed, hurt 29 s before": (2, "armpw", True, 1.0, 29 * 30, -1, None),
    "unnamed, hurt 31 s before": (3, "armpw", True, 1.0, 31 * 30, -1, None),
    "blown up by its owner, never hurt": (4, "armpw", True, 1.0, None, -1, None),
    "an aircraft crashing long after its last hit": (5, "armfig", True, 1.0, 40 * 30, -1, None),
    "an extractor lost half built": (6, "armmex", False, 0.5, None, 2, 52),
}


def hurt_rows(*, one_place: bool = False) -> pl.DataFrame:
    """The ``hurt`` rows of `LOSSES`, each unit lost at a place of its own, or all at one."""
    rows = []
    for index, (unit, _, _, _, hurt_before, by_team, by_unit) in enumerate(LOSSES.values()):
        x = 0.0 if one_place else 100.0 * index
        place = {"x": x, "z": 0.0, "team": 0, "unit_id": unit, "metal": 50.0}
        if hurt_before is not None:
            rows.append(
                {
                    **place,
                    "frame": 3000 - hurt_before,
                    "how": "hit",
                    "by_team": 2,
                    "by_unit": 60 + unit,
                }
            )
        rows.append({**place, "frame": 3000, "how": "lost", "by_team": by_team, "by_unit": by_unit})
    return pl.DataFrame(
        rows, schema_overrides={"by_unit": pl.Int64, "by_team": pl.Int32, "team": pl.Int32}
    )


def progress_rows() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "frame": 3000,
                "unit_id": unit,
                "unit_def": unit_def,
                "finished": finished,
                "lost_value": share * KINDS.filter(pl.col("unit_def") == unit_def)["value"][0],
            }
            for unit, unit_def, finished, share, *_ in LOSSES.values()
        ]
    )


@pytest.fixture
def deaths() -> dict[int, dict]:
    found = outcomes.game_deaths(hurt_rows(), progress_rows(), KINDS, SIDES)
    return {row["unit_id"]: row for row in found.iter_rows(named=True)}


def test_the_hit_window_is_the_army_tables():
    assert HIT_BEFORE == 30 * 30


def test_an_unnamed_loss_goes_to_the_enemy_that_hurt_it_within_30_s(deaths):
    assert sorted(deaths) == [1, 2, 6]
    assert (deaths[2]["killer_ally"], deaths[2]["attacker"]) == (1, 62)


def test_a_named_destroyer_keeps_its_unit(deaths):
    assert (deaths[1]["killer_ally"], deaths[1]["attacker"], deaths[1]["ally"]) == (1, 51, 0)


def test_a_unit_lost_unfinished_counts_for_its_share_built(deaths):
    half = deaths[6]
    assert (half["finished"], half["extractor"], half["static"]) == (False, True, True)
    assert (half["metal"], half["value"]) == pytest.approx((25.0, 29.0))
    assert (deaths[1]["finished"], deaths[1]["metal"]) == (True, 50.0)


def test_the_cost_lost_is_metal_apart_from_value_for_the_part_built():
    progress = pl.DataFrame(
        {
            "frame": [3000, 3000, 3000],
            "unit_id": [1, 6, 7],
            "unit_def": ["armpw", "armmex", "armmex"],
            "finished": [True, False, False],
            "lost_value": [60.0, 29.0, 0.0],
        }
    )
    found = outcomes.lost_cost(progress, KINDS).sort("unit_id")
    assert found.select("unit_id", "metal", "value").rows() == [
        (1, 50.0, 60.0),
        (6, 25.0, 29.0),
        (7, 0.0, 0.0),
    ]
    assert found["extractor"].to_list() == [False, True, True]


def test_deaths_on_one_frame_of_one_team_at_one_place_keep_their_own_units(deaths):
    # `Deaths.of` keeps neither the unit nor its destroyer: its deaths are matched to the
    # lost rows by frame, team and place, which here all share
    found = outcomes.game_deaths(hurt_rows(one_place=True), progress_rows(), KINDS, SIDES)
    same = {row["unit_id"]: row for row in found.iter_rows(named=True)}
    assert sorted(same) == sorted(deaths)
    for unit, row in same.items():
        assert (row["attacker"], row["metal"], row["finished"]) == (
            deaths[unit]["attacker"],
            deaths[unit]["metal"],
            deaths[unit]["finished"],
        )
