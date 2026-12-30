"""The views of a game's moments from SQL (`reason8.context.team_views_sql`) are those of
`GameEntities.at`, on a tiny game."""

import numpy as np
import polars as pl
import pytest

from reason8.context import army_views_sql, team_views_sql, views_sql
from reason8.context.entities import (
    BUILD_SCHEMA,
    COVERAGE_SCHEMA,
    FEATURE_SCHEMA,
    FREE,
    OWN,
    PLACE_SCHEMA,
    RECLAIM_SCHEMA,
    TAKEN_ALLY,
    TAKEN_ENEMY,
    TAKEN_OWN,
    UNIT_SCHEMA,
    WORK_SCHEMA,
    WORK_TASKS,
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
            work(9, 100, "repair"),  # before it was captured: does not carry into the new life
            work(4, 150, "capture"),  # of the first unit with the id: does not leak to the second
            work(7, 0, "restore"),
        ],
        schema=WORK_SCHEMA,
    )
    # build progress of snapshots: the second life of 27 (team 0's) is read from 150, not
    # from the first (the enemy's); the enemy's 22 and the unit 1, which moves, keep theirs
    tables["builds"] = pl.DataFrame(
        [(1, 27, 50, 40), (1, 27, 150, 30), (1, 21, 60, 20), (1, 22, 170, 55), (1, 1, 100, 50)],
        schema=BUILD_SCHEMA,
        orient="row",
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


@pytest.mark.parametrize("view", [team_views_sql, army_views_sql])
def test_enemy_identity_survives_reordered_sighting_columns(view):
    with loaded(timelines()) as connection:
        connection.execute((views_sql.SHARED_SQL / "lives.sql").read_text())
        connection.execute("""
            create temp table enemies_in_view as
            select 1 as match_id, 300 as frame, 0 as viewer_team, 'enemy' as side,
                   true as in_sight, 20 as from_frame, 77 as unit_id
        """)
        connection.execute((view.SQL_DIRECTORY / "units_in_view.sql").read_text())
        enemies = connection.execute(
            "select unit_id, from_frame from units_in_view where side = 'enemy'"
        ).fetchall()
        assert enemies == [(77, 20)]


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
    assert task[1] == 4 and task[9] == -1 and task[3] == -1
    build = dict(zip(units["unit_id"].tolist(), units["build"].tolist(), strict=True))
    assert build[2] == 1.0 and build[27] == np.float32(0.3) and build[1] == 1.0
    before = game.at(149, 0).units
    assert dict(zip(before["unit_id"].tolist(), before["build"].tolist(), strict=True))[27] == 0
    ally = game.at(80, 0).units
    assert dict(zip(ally["unit_id"].tolist(), ally["build"].tolist(), strict=True))[21] == (
        np.float32(0.2)
    )
    seen = game.at(300, 0).units
    enemy = dict(zip(seen["unit_id"].tolist(), seen["build"].tolist(), strict=True))[22]
    assert (
        enemy
        == GameEntities(
            {**timelines(), "builds": pl.DataFrame(schema=BUILD_SCHEMA)},
            TEAMS,
            SPOTS,
            VOCABULARY,
            EXTRACTORS,
        )
        .at(300, 0)
        .units["build"][seen["unit_id"] == 22][0]
    )
    own = game.at(300, 2).units
    assert own["build"][own["unit_id"] == 22][0] == np.float32(0.55)
    # the enemy's own view: units built in part, and one not begun by any snapshot
    partly = np.unique(game.at(160, 2).units["build"])
    np.testing.assert_allclose(partly, [0.0, 0.1, 0.3, 1.0])


def test_recycled_unit_id_does_not_leak_work_task_or_spot_sighting():
    """A recycled unit id does not inherit a dead builder's work task or an earlier life's
    fog-of-war sighting onto an unseen enemy extractor."""
    tables = timelines()
    # Unit 20 was team 0's extractor on spot 0 until frame 700 (and seen by ally team 1 at 600).
    # Recycle unit id 40: first a friendly unit in team 0's sight (0..100), then an unseen
    # enemy extractor on free spot 5 (2000, 2000) from frame 200 onward.
    recycled_units = pl.DataFrame(
        [
            unit(40, "armpw", 0, 100, 100, True, from_frame=0, finished=0, until=100),
            unit(40, "cormex", 2, 2000, 2000, False, from_frame=200, finished=250, until=None),
        ],
        schema=UNIT_SCHEMA,
    )
    tables["units"] = pl.concat([tables["units"], recycled_units])
    recycled_sight = pl.DataFrame(
        [sight(40, 0, "los", 0, 100)],
        schema=tables["sight"].schema,
    )
    tables["sight"] = pl.concat([tables["sight"], recycled_sight])

    game = GameEntities(tables, TEAMS, SPOTS, VOCABULARY, EXTRACTORS)
    check_moments = [(330, 0), (330, 2), (430, 0)]
    connection = views_sql.connect()
    team_views_sql.load_frames(
        connection, tables, TEAMS, SPOTS, check_moments, VOCABULARY, EXTRACTORS
    )
    team_views_sql.run_queries(connection)
    sql_game = team_views_sql.GameViews(connection, 1)

    for source in (game, sql_game):
        # Unit 4 had work(4, 150, "capture") in its first life (0..200); its recycled life
        # starts at 300 and must have task == -1 at frame 330.
        units_330 = source.at(330, 2).units
        task_4 = int(units_330["task"][units_330["unit_id"] == 4][0])
        assert task_4 == -1
        # Unit 40's earlier life was in team 0's sight, but the recycled enemy extractor at
        # (2000, 2000) on spot 5 was never sighted: spot 5 must remain free (0) for team 0.
        spots_330 = source.at(330, 0).spots
        spot_5 = int(spots_330["state"][spots_330["spot"] == 5][0])
        assert spot_5 == 0
        # Team 2 owns the extractor, so spot 5 is TAKEN_OWN for team 2.
        own_spots_330 = source.at(330, 2).spots
        assert int(own_spots_330["state"][own_spots_330["spot"] == 5][0]) == TAKEN_OWN


def test_a_view_has_the_tasks_of_the_teams_own_units_only():
    """The game does not tell a player what allies and enemies work on, in sight or not."""
    game = GameEntities(timelines(), TEAMS, SPOTS, VOCABULARY, EXTRACTORS)
    connection = loaded(timelines())
    team_views_sql.run_queries(connection)

    def tasks(source, frame: int, team: int) -> dict[int, str | None]:
        units = source.at(frame, team).units
        return {
            unit_id: None if task < 0 else WORK_TASKS[task]
            for unit_id, task in zip(units["unit_id"].tolist(), units["task"].tolist(), strict=True)
        }

    for source in (game, team_views_sql.GameViews(connection, 1)):
        # team 0 has 1, its ally 2, and the enemy's 7 in sight at 95, on radar only at 150
        assert tasks(source, 95, 0)[1] == "build"
        assert tasks(source, 95, 0)[2] is None
        assert tasks(source, 95, 0)[7] is None
        assert tasks(source, 150, 0)[7] is None
        # the owners know the same work
        assert tasks(source, 95, 1)[2] == "reclaim"
        assert tasks(source, 95, 1)[1] is None
        assert tasks(source, 95, 2)[7] == "restore"
        for frame, team in team_moments():
            units = source.at(frame, team).units
            assert (units["task"][units["side"] != OWN] == -1).all(), (frame, team)


def test_type_moves_of_scans_all_splits(tmp_path):
    """Rare structures that appear only in train/test splits are not defaulted to mobile."""
    from reason8.policy.samples import type_moves_of

    units_dir = tmp_path / "timelines" / "units"
    units_dir.mkdir(parents=True)
    pl.DataFrame([unit(1, "armpw", 0, 0, 0, True)], schema=UNIT_SCHEMA).write_parquet(
        units_dir / "validation.parquet"
    )
    pl.DataFrame([unit(2, "armfus", 0, 0, 0, False)], schema=UNIT_SCHEMA).write_parquet(
        units_dir / "train.parquet"
    )
    pl.DataFrame([unit(3, "corafus", 0, 0, 0, False)], schema=UNIT_SCHEMA).write_parquet(
        units_dir / "test.parquet"
    )
    result = type_moves_of(tmp_path, ["armpw", "armfus", "corafus", "unseen_unit"])
    assert result.tolist() == [True, False, False, True]


@pytest.mark.parametrize(
    ("lines", "lit", "at_death", "at_600"),
    [
        ([("los", 300, 310)], [450, 600], TAKEN_ENEMY, FREE),
        ([("los", 300, 310)], [], TAKEN_ENEMY, TAKEN_ENEMY),
        ([("los", 300, 501)], [], FREE, FREE),
        ([("los", 300, 310), ("radar", 500, 501)], [], FREE, FREE),
        ([("los", 300, 500)], [600], TAKEN_ENEMY, TAKEN_ENEMY),
        ([("los", 300, 310), ("los", 390, 451)], [600], TAKEN_ENEMY, TAKEN_ENEMY),
        ([("los", 300, 450)], [600], TAKEN_ENEMY, FREE),
        ([("los", 300, 310)], None, FREE, FREE),
    ],
    ids=[
        "seen-empty",
        "never-revisited",
        "seen-death",
        "radar-at-death",
        "left-at-death",
        "last-sight-too-recent",
        "one-snapshot",
        "legacy-without-grid",
    ],
)
def test_spot_follows_what_the_ally_team_saw(lines, lit, at_death, at_600):
    extractor = unit(40, "cormex", 2, 2000, 2000, False, from_frame=200, until=500)
    sightings = [sight(40, 0, *line) for line in lines]
    expected = {299: FREE, 300: TAKEN_ENEMY, 499: TAKEN_ENEMY, 500: at_death, 600: at_600}
    check_spot([extractor], sightings, lit, expected)


def test_spot_clears_when_coverage_lands_on_death_frame():
    extractor = unit(40, "cormex", 2, 2000, 2000, False, from_frame=200, until=600)
    sightings = [sight(40, 0, "los", 300, 310)]
    check_spot([extractor], sightings, [600], {599: TAKEN_ENEMY, 600: FREE})


def test_radar_alone_cannot_identify_an_extractor():
    extractor = unit(40, "cormex", 2, 2000, 2000, False, until=500)
    check_spot(
        [extractor], [sight(40, 0, "radar", 300, 501)], [], {300: FREE, 499: FREE, 500: FREE}
    )


def test_an_unseen_upgrade_does_not_reveal_the_old_extractors_death():
    # The coarse square was lit while the extractor still stood. The team never saw
    # the replacement or the old extractor's death, as on Rosetta.
    units = [
        unit(40, "cormex", 2, 2000, 2000, False, until=800),
        unit(41, "cormex", 2, 2000, 2000, False, from_frame=700, finished=800),
    ]
    check_spot(units, [sight(40, 0, "los", 300, 310)], [600], {600: TAKEN_ENEMY, 800: TAKEN_ENEMY})


@pytest.mark.parametrize(
    ("successor", "lines", "at_599", "at_600"),
    [
        (
            unit(40, "cormex", 1, 2000, 2000, False, from_frame=500, until=650),
            [],
            TAKEN_ALLY,
            TAKEN_ALLY,
        ),
        (unit(40, "armpw", 0, 100, 100, True, from_frame=600), [], TAKEN_ENEMY, FREE),
        (
            unit(40, "corak", 2, 100, 100, True, from_frame=550),
            [sight(40, 0, "radar", 560, 640), sight(40, 0, "los", 650, 700)],
            TAKEN_ENEMY,
            TAKEN_ENEMY,
        ),
    ],
    ids=["captured-then-lost", "friendly-reuse", "enemy-reuse-unseen-until-650"],
)
def test_the_old_mark_ends_when_the_team_recognises_the_id_again(successor, lines, at_599, at_600):
    extractor = unit(40, "cormex", 2, 2000, 2000, False, until=500)
    check_spot(
        [extractor, successor],
        [sight(40, 0, "los", 300, 310), *lines],
        [],
        {499: TAKEN_ENEMY, 599: at_599, 600: at_600, 650: FREE},
    )


@pytest.mark.parametrize(
    ("until", "lines", "lit", "expected"),
    [
        (
            700,
            [sight(40, 0, "los", 300, 310), sight(40, 0, "radar", 400, 701)],
            [600],
            {500: TAKEN_ENEMY, 600: TAKEN_ENEMY, 700: FREE},
        ),
        (
            700,
            [sight(40, 0, "los", 300, 310)],
            [600, 750],
            {500: TAKEN_ENEMY, 600: TAKEN_ENEMY, 700: TAKEN_ENEMY, 750: FREE},
        ),
        (
            None,
            [sight(40, 0, "los", 300, 310)],
            [600, 750],
            {500: TAKEN_ENEMY, 600: TAKEN_ENEMY, 750: TAKEN_ENEMY},
        ),
    ],
    ids=["seen-death", "unseen-death-then-lit", "survives-to-end"],
)
def test_a_transfer_between_enemies_does_not_end_the_extractor(until, lines, lit, expected):
    units = [
        unit(40, "cormex", 2, 2000, 2000, False, until=500),
        unit(40, "cormex", 3, 2000, 2000, False, from_frame=500, until=until),
    ]
    check_spot(units, lines, lit, expected)


def check_spot(units, sightings, lit, expected):
    tables = timelines()
    teams = {**TEAMS, 3: 1}
    for name, rows in (("units", units), ("sight", sightings)):
        tables[name] = pl.concat([tables[name], pl.DataFrame(rows, schema=tables[name].schema)])
    if lit is None:
        del tables["coverage"]
    else:
        # Square eight (three columns) holds spot 5. The other side sees it throughout.
        tables["coverage"] = pl.DataFrame(
            [
                (1, side, frame, 1000, 3, "008" if side or frame in lit else "000", "fff")
                for side in (0, 1)
                for frame in (300, 450, 600, 750)
            ],
            schema=COVERAGE_SCHEMA,
            orient="row",
        )
    game = GameEntities(tables, teams, SPOTS, VOCABULARY, EXTRACTORS)
    moments = [(frame, team) for frame in expected for team in (0, 1)]
    with views_sql.connect(memory_limit="1GB") as connection:
        team_views_sql.load_frames(
            connection, tables, teams, SPOTS, moments, VOCABULARY, EXTRACTORS
        )
        team_views_sql.run_queries(connection)
        for source in (game, team_views_sql.GameViews(connection, 1)):
            for frame, team in moments:
                spots = source.at(frame, team).spots
                state = expected[frame]
                if state == TAKEN_ALLY and team == 1:
                    state = TAKEN_OWN
                assert spots["state"][spots["spot"] == 5].item() == state, (source, frame, team)
