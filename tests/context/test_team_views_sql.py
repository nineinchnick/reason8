"""The views of a game's moments from SQL (`reason8.context.team_views_sql`) are those of
`GameEntities.at`, on a tiny game."""

import numpy as np
import polars as pl

from reason8.context import team_views_sql, views_sql
from reason8.context.entities import (
    DANGER_MEMORY,
    FEATURE_SCHEMA,
    PLACE_SCHEMA,
    RECLAIM_SCHEMA,
    TAKEN_ALLY,
    TAKEN_ENEMY,
    TAKEN_OWN,
    TIMELINES,
    UNIT_SCHEMA,
    WORK_SCHEMA,
    GameEntities,
)
from tests.context.test_army_views_sql import TEAMS, moments, other_timelines, sight, unit
from tests.context.test_army_views_sql import VOCABULARY as ARMY_VOCABULARY
from tests.context.test_army_views_sql import timelines as army_timelines

VOCABULARY = [*ARMY_VOCABULARY, "armmex", "cormex"]
EXTRACTORS = ["armmex", "cormex", "an extractor of tomorrow"]
#: The metal spots of the map, not in the order of their numbers: one each of team 0, of
#: its ally and of the enemy, one of team 0 and the enemy both, one the enemy has unseen,
#: one just too far from team 0's extractor and one just near enough.
SPOTS = pl.DataFrame(
    {
        "spot": [5, 0, 1, 2, 3, 4, 6],
        "x": [2000.0, 1010.0, 1490.0, 2000.0, 2500.0, 1000.0, 1000.0],
        "z": [2000.0, 205.0, 190.0, 210.0, 200.0, 281.0, 120.0],
        "metal": [1.5, 2.0, 2.0, 2.5, 1.0, 2.0, 2.0],
    },
    schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32},
)


def timelines() -> dict[str, pl.DataFrame]:
    """The tiny game of the army's views with what a team's view has besides: extractors
    on metal spots, features that are reclaimed, and builders at work."""
    tables = army_timelines()
    extractors = [
        unit(20, "armmex", 0, 1000, 200, False, finished=50, until=700),
        unit(21, "armmex", 1, 1500, 200, False, from_frame=40, finished=90),
        unit(22, "cormex", 2, 2000, 200, False, finished=None),  # seen at 300
        unit(23, "cormex", 2, 2500, 200, False),  # never seen
        unit(24, "cormex", 2, 1010, 210, False, from_frame=750),  # where team 0's was
        unit(25, "armmex", 0, 2040, 220, False, from_frame=320, until=400),  # beside 22
        unit(26, "a unit of tomorrow", 0, 60, 60, True),
        # built in part by the enemy; the id again, with no snapshot yet: not built at all
        unit(27, "corsolar", 2, 70, 70, False, finished=None, until=100),
        unit(27, "armsolar", 0, 80, 80, False, from_frame=120, finished=None),
    ]
    tables["units"] = pl.concat([tables["units"], pl.DataFrame(extractors, schema=UNIT_SCHEMA)])
    snapshot = {"unit_id": 27, "frame": 50, "x": 70, "z": 70, "health_pct": 80, "build_pct": 40}
    tables["places"] = pl.concat(
        [tables["places"], pl.DataFrame([{"match_id": 1, **snapshot}], schema=PLACE_SCHEMA)]
    )
    lines = [
        sight(22, 0, "radar", 100, 200),
        sight(22, 0, "los", 300, 310),
        sight(24, 0, "los", 760, None),
        sight(20, 1, "los", 600, 610),
    ]
    tables["sight"] = pl.concat(
        [tables["sight"], pl.DataFrame(lines, schema=tables["sight"].schema)]
    )

    def feature(feature_id, x, created, destroyed, metal, energy, resurrect_as=None):
        return {
            "match_id": 1,
            "feature_id": feature_id,
            "feature_def": "a feature",
            "x": x,
            "z": 2 * x,
            "created_frame": created,
            "destroyed_frame": destroyed,
            "metal": metal,
            "energy": energy,
            "resurrect_as": resurrect_as,
        }

    tables["features"] = pl.DataFrame(
        [
            feature(9, 300, 100, 500, 100.0, 0.0, "corak"),  # a wreck, reclaimed in part
            feature(2, 100, 0, None, 0.0, 50.0),  # a tree
            feature(5, 200, 0, 420, 10.1, 3.3, ""),  # reclaimed whole, and more
            feature(7, 400, 300, None, 20.0, 20.0, "a unit of tomorrow"),
            feature(8, 500, 610, 620, 1.0, 1.0, "armpw"),
        ],
        schema=FEATURE_SCHEMA,
    )

    def reclaim(feature_id, frame, metal, energy):
        return {
            "match_id": 1,
            "feature_id": feature_id,
            "team": 0,
            "from_frame": frame - 10,
            "frame": frame,
            "metal": metal,
            "energy": energy,
        }

    tables["reclaim"] = pl.DataFrame(
        [
            reclaim(9, 300, 25.3, 0.0),
            reclaim(9, 200, 30.1, 0.0),
            reclaim(9, 300, 10.7, 0.0),  # two stretches end at one frame
            reclaim(5, 110, 7.7, 1.1),
            reclaim(5, 150, 2.2, 1.1),
            reclaim(5, 400, 0.3, 1.2),
            reclaim(77, 100, 5.0, 5.0),  # of a feature the game does not have
            reclaim(9, 450, 0.1, 0.0),
            reclaim(7, 300, 4.5, 0.5),  # at the frame the feature appears
        ],
        schema=RECLAIM_SCHEMA,
    )

    def work(unit_id, frame, task):
        return {
            "match_id": 1,
            "unit_id": unit_id,
            "frame": frame,
            "task": task,
            "target_unit": None,
            "target_feature": None,
        }

    tables["work"] = pl.DataFrame(
        [
            work(1, 10, "build"),
            work(1, 200, "none"),
            work(1, 420, "resurrect"),
            work(2, 95, "reclaim"),
            work(9, 100, "repair"),  # before it was captured: the id's last line counts
            work(4, 150, "capture"),  # of the first unit with the id
            work(7, 0, "restore"),
        ],
        schema=WORK_SCHEMA,
    )
    return tables


def team_moments() -> list[tuple[int, int]]:
    more = {299, 300, 301, 319, 320, 321, 399, 400, 401, 419, 420, 421, 449, 450, 451}
    more |= {499, 500, 609, 610, 611, 619, 620, 699, 700, 749, 750, 759, 760, 761}
    frames = {frame for frame, _ in moments()} | more
    return [(frame, team) for frame in sorted(frames) for team in TEAMS]


def assert_views_equal(game: GameEntities, views: team_views_sql.GameViews) -> None:
    seen = {"units": 0, "features": 0, "taken": 0}
    for frame, team in team_moments():
        expected, found = game.at(frame, team), views.at(frame, team)
        for group in ("units", "features", "spots"):
            want, have = getattr(expected, group), getattr(found, group)
            assert set(have) == set(want), (group, frame, team)
            for name, values in want.items():
                where = (group, name, frame, team)
                assert have[name].dtype == values.dtype, where
                np.testing.assert_array_equal(have[name], values, err_msg=str(where))
        seen["units"] += expected.units["unit_id"].size
        seen["features"] += expected.features["feature_id"].size
        seen["taken"] += int((expected.spots["state"] > 0).sum())
    assert all(seen.values()), seen


def loaded(tables: dict[str, pl.DataFrame], match_id: int = 1, connection=None):
    connection = connection or views_sql.connect()
    team_views_sql.load_frames(
        connection,
        tables,
        TEAMS,
        SPOTS,
        team_moments(),
        VOCABULARY,
        EXTRACTORS,
        match_id=match_id,
        append=match_id > 1,
    )
    return connection


def test_sql_views_are_the_loaders_at_every_moment():
    game = GameEntities(timelines(), TEAMS, SPOTS, VOCABULARY, EXTRACTORS)
    connection = loaded(timelines())
    team_views_sql.run_queries(connection)
    assert_views_equal(game, team_views_sql.GameViews(connection, 1))


def test_two_games_in_one_run_do_not_mix():
    games = {1: timelines(), 2: other_timelines()}
    connection = views_sql.connect()
    for match_id, tables in games.items():
        loaded(tables, match_id, connection)
    team_views_sql.run_queries(connection)
    for match_id, tables in games.items():
        game = GameEntities(tables, TEAMS, SPOTS, VOCABULARY, EXTRACTORS)
        if match_id == 1:
            assert_views_equal(game, team_views_sql.GameViews(connection, match_id))
        else:
            views = team_views_sql.GameViews(connection, match_id)
            for frame, team in team_moments():
                expected, found = game.at(frame, team), views.at(frame, team)
                for name, values in expected.units.items():
                    np.testing.assert_array_equal(found.units[name], values)


def test_the_tiny_game_has_what_makes_a_view_hard():
    """The cases the comparison is meant to cover are in the game."""
    game = GameEntities(timelines(), TEAMS, SPOTS, VOCABULARY, EXTRACTORS)

    def spots(frame: int, team: int) -> dict[int, int]:
        view = game.at(frame, team).spots
        return dict(zip(view["spot"].tolist(), view["state"].tolist(), strict=True))

    assert spots(60, 0) == {0: TAKEN_OWN, 1: TAKEN_ALLY, 2: 0, 3: 0, 4: 0, 5: 0, 6: TAKEN_OWN}
    assert spots(60, 1)[0] == TAKEN_ALLY and spots(60, 1)[1] == TAKEN_OWN
    assert spots(299, 0)[2] == 0 and spots(300, 0)[2] == TAKEN_ENEMY  # once seen
    assert spots(350, 0)[2] == TAKEN_OWN and spots(350, 1)[2] == TAKEN_ALLY  # both on it
    assert spots(400, 0)[2] == TAKEN_ENEMY
    assert spots(755, 0)[0] == 0 and spots(760, 0)[0] == TAKEN_ENEMY
    features = game.at(410, 0).features
    left = dict(zip(features["feature_id"].tolist(), features["metal"].tolist(), strict=True))
    assert left[5] == 0.0 and 33.8 < left[9] < 34.0 and left[7] == 15.5
    units = game.at(430, 0).units
    task = dict(zip(units["unit_id"].tolist(), units["task"].tolist(), strict=True))
    assert task[1] == 4 and task[9] == 2 and task[3] == -1
    build = dict(zip(units["unit_id"].tolist(), units["build"].tolist(), strict=True))
    assert build[2] == 1.0 and build[27] == 0.0
    # the enemy's own view: units built in part, and one not begun by any snapshot
    partly = np.unique(game.at(160, 2).units["build"])
    np.testing.assert_allclose(partly, [0.0, 0.1, 0.3, 1.0])


def test_the_danger_at_a_spot_is_the_army_the_team_knows_near_it():
    # spots A, B and C along a line; the team (0, with ally 1) holds A, the enemy (2) C
    spots = pl.DataFrame(
        {"spot": [0, 1, 2], "x": [1000.0, 5000.0, 9000.0], "z": [1000.0] * 3, "metal": [2.0] * 3},
        schema=SPOTS.schema,
    )
    units = [
        unit(1, "armpw", 1, 1100, 1000, True),  # the ally's, near A
        unit(2, "corak", 2, 5200, 1000, True),  # in sight near B
        unit(3, "corak", 2, 5300, 1100, True),  # on radar only near B
        unit(4, "corak", 2, 900, 1000, True),  # seen near A until frame 100
        unit(5, "corsolar", 2, 5100, 1000, False),  # a structure: no army
        unit(6, "corak", 2, 1000, 1050, True, finished=None),  # not finished: no army
        unit(7, "corak", 2, 1000, 1200, True, until=50),  # seen destroyed: not remembered
        unit(8, "corak", 2, 6001, 1000, True),  # just too far from B
        unit(20, "armmex", 0, 1000, 1000, False),
        unit(21, "cormex", 2, 9000, 1000, False),
    ]
    lines = [
        sight(1, 0, "los", 0, None),
        sight(2, 0, "los", 0, None),
        sight(3, 0, "radar", 0, None),
        sight(4, 0, "los", 0, 100),
        sight(5, 0, "los", 0, None),
        sight(6, 0, "los", 0, None),
        sight(7, 0, "los", 0, None),  # the export ends no sight with a death
        sight(8, 0, "los", 0, None),
        sight(21, 0, "los", 0, None),
    ]
    tables = {
        name: pl.DataFrame(
            {"units": units, "sight": lines}.get(name, []), schema=schema, strict=False
        )
        for name, schema in TIMELINES.items()
    }
    late = 100 + DANGER_MEMORY
    connection = views_sql.connect()
    team_views_sql.load_frames(
        connection,
        tables,
        TEAMS,
        spots,
        [(1000, 0), (late, 0), (late + 1, 0), (1000, 2)],
        VOCABULARY,
        EXTRACTORS,
    )
    team_views_sql.run_queries(connection)
    views = team_views_sql.GameViews(connection, 1)
    danger = views.at(1000, 0).danger
    assert danger["enemies"].tolist() == [0, 2, 0]
    assert danger["remembered"].tolist() == [1, 0, 0]
    assert danger["allies"].tolist() == [1, 0, 0]
    np.testing.assert_allclose(danger["own_land"], [0, 4000, 8000])
    np.testing.assert_allclose(danger["enemy_land"], [8000, 4000, 0])
    assert views.at(late, 0).danger["remembered"].tolist() == [1, 0, 0]
    assert views.at(late + 1, 0).danger["remembered"].tolist() == [0, 0, 0]
    # the enemy sees none of the team: its own army near A and B, no land of its enemy's
    enemy = views.at(1000, 2).danger
    assert enemy["allies"].tolist() == [1, 2, 0] and enemy["enemies"].tolist() == [0, 0, 0]
    assert np.isnan(enemy["enemy_land"]).all()
    np.testing.assert_allclose(enemy["own_land"], [8000, 4000, 0])
