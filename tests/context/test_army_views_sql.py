"""The views of a game's moments from SQL (`reason8.context.army_views_sql`) are those of
`ArmyGame.at`, on a tiny game."""

import numpy as np
import polars as pl

from reason8.context import army_views_sql, views_sql
from reason8.context.army import SECOND
from reason8.context.army_loader import CLASS_INDEX, REMEMBER_MOBILE, ArmyGame
from reason8.context.entities import TIMELINES, GameEntities

VOCABULARY = ["armpw", "armsolar", "corak", "corsolar", "<radar>"]
TYPE_CLASS = np.array(
    [CLASS_INDEX[name] for name in ("assault", "structure", "raider", "structure", "other")],
    np.int16,
)
#: Teams 0 and 1 are allies, team 2 is their enemy.
TEAMS = {0: 0, 1: 0, 2: 1}
SPOTS = pl.DataFrame(
    schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
)
COVERAGE_COLUMNS, COVERAGE_CELL = 4, 256


def unit(unit_id, unit_def, team, x, z, moves, from_frame=0, finished=0, until=None):
    return {
        "match_id": 1,
        "unit_id": unit_id,
        "unit_def": unit_def,
        "team": team,
        "x": x,
        "z": z,
        "from_frame": from_frame,
        "finished_frame": finished,
        "until_frame": until,
        "moves": moves,
    }


def sight(unit_id, ally_team, sense, from_frame, until_frame):
    return {
        "match_id": 1,
        "unit_id": unit_id,
        "ally_team": ally_team,
        "sense": sense,
        "from_frame": from_frame,
        "until_frame": until_frame,
    }


def coverage(ally_team: int, frame: int, x: int, z: int) -> dict:
    """A sample of the coverage grid with only the square of a place in sight."""
    square = (z // COVERAGE_CELL) * COVERAGE_COLUMNS + x // COVERAGE_CELL
    bits = "".join("1" if index == square else "0" for index in range(COVERAGE_COLUMNS**2))
    return {
        "match_id": 1,
        "ally_team": ally_team,
        "frame": frame,
        "cell": COVERAGE_CELL,
        "columns": COVERAGE_COLUMNS,
        "los": f"{int(bits, 2):04x}",
    }


def timelines() -> dict[str, pl.DataFrame]:
    """A tiny game with what makes a view hard: a unit id used again by an enemy, a unit
    captured, a structure seen while it is built, enemies on radar only, seen again, and
    remembered, a structure seen on radar only, and a structure destroyed out of sight
    whose place is seen later."""
    units = [
        unit(1, "armpw", 0, 100, 100, True),
        unit(2, "armpw", 1, 120, 100, True, finished=30),
        unit(3, "armsolar", 0, 50, 50, False),
        unit(4, "armpw", 0, 140, 100, True, until=200),
        unit(4, "corak", 2, 800, 800, True, from_frame=300, finished=300),  # the id again
        unit(7, "corak", 2, 900, 900, True),
        unit(8, "corsolar", 2, 990, 990, False, until=600),
        unit(9, "corak", 2, 700, 300, True, until=250),
        unit(9, "corak", 0, 700, 300, True, from_frame=250),  # captured
        unit(10, "corsolar", 2, 600, 900, False, from_frame=100, finished=400),
        unit(11, "corak", 2, 300, 900, True, finished=None),  # never finished
        # a structure whose id a unit that moves has later: must keep moves=False in its own life
        unit(12, "corsolar", 2, 500, 500, False, until=150),
        unit(12, "armpw", 0, 100, 300, True, from_frame=180, finished=180),
        unit(13, "corsolar", 2, 400, 700, False),  # a structure seen on radar only
    ]

    def place(unit_id, frame, x, z, health_pct=None, build_pct=None):
        return {
            "match_id": 1,
            "unit_id": unit_id,
            "frame": frame,
            "x": x,
            "z": z,
            "health_pct": health_pct,
            "build_pct": build_pct,
        }

    places = [
        place(1, 0, 100, 100),
        place(1, 60, 125, 110),  # position at this frame supplies only the health
        place(4, 150, 160, 110, 90, 100),  # of the first unit with the id
        place(7, 0, 900, 900, 100, 100),
        place(7, 90, 700, 900, 100, 100),
        place(7, 150, 500, 900, 60, 100),
        place(9, 240, 650, 300, 50, 100),
        place(10, 100, 600, 900),
        place(10, 150, 600, 900, 40, 30),
        place(11, 60, 310, 900, 20, 10),
        place(11, 200, 305, 900, 50),  # the new snapshot has unknown build progress
    ]
    positions = [
        {"match_id": 1, "unit_id": unit_id, "frame": frame, "x": x, "z": z, "health_pct": pct}
        for unit_id, frame, x, z, pct in (
            (1, 30, 110, 100, 100),
            (1, 60, 120, 105, 80),
            (1, 600, 400, 400, None),
            (7, 90, 705, 905, 95),  # the frame of a place: the place is kept
            (7, 95, 690, 900, 80),
            (7, 420, 450, 880, 70),
            (4, 330, 780, 790, 100),
            (9, 260, 640, 310, 45),
        )
    ]
    health = [
        {"match_id": 1, "unit_id": unit_id, "frame": frame, "health_pct": pct}
        for unit_id, frame, pct in ((3, 0, 100), (3, 60, 70), (8, 0, 100), (8, 510, 55))
    ]
    lines = [
        # an ally team's own units are in its sight as well
        sight(1, 0, "los", 0, None),
        sight(3, 0, "los", 0, None),
        sight(7, 1, "los", 0, None),
        sight(7, 0, "los", 10, 100),
        sight(7, 0, "radar", 50, 160),
        sight(7, 0, "los", 400, 450),
        sight(8, 0, "radar", 10, 20),
        sight(8, 0, "los", 500, 520),
        sight(9, 0, "radar", 100, 130),
        sight(9, 0, "los", 110, 120),
        sight(10, 0, "los", 120, 300),
        sight(11, 0, "radar", 40, 80),
        sight(12, 0, "los", 20, 60),
        sight(4, 0, "los", 0, 200),  # its own unit, before an enemy has the id
        sight(4, 0, "radar", 310, 350),
        sight(1, 1, "los", 20, 70),
        sight(2, 1, "radar", 20, 90),
        sight(3, 1, "radar", 5, 15),
        sight(13, 0, "radar", 3800, 3810),
    ]
    tables = {
        "units": units,
        "places": places,
        "positions": positions,
        "health": health,
        "sight": lines,
        "coverage": [coverage(0, 580, 990, 990), coverage(0, 700, 990, 990)],
    }
    return {
        name: pl.DataFrame(tables.get(name, []), schema=schema)
        for name, schema in TIMELINES.items()
    }


def steps() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "unit_ids": [[1, 4], [1], [1], [2], None, [4]],
            "frame": [40, 80, 80, 90, 95, 400],
            "command": ["MOVE", "FIGHT", "RECLAIM", None, "MOVE", "PATROL"],
            "point_x": [500.0, 600.0, None, 10.0, 0.0, 20.0],
            "point_z": [500.0, 600.0, None, 10.0, 0.0, 20.0],
            "group_id": [0, 1, None, 2, 3, 4],
        },
        schema_overrides={"unit_ids": pl.List(pl.Int32), "group_id": pl.Int64},
    )


def hurt() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "team": [0, 0, 1, 2, 0],
            "frame": [50, 150, 60, 60, 1000],
            "unit_id": [3, 1, 2, 7, 1],
            "class": ["structure", "assault", "assault", "raider", "a class of tomorrow"],
            "x": [50.0, 100.0, 120.0, 900.0, 400.0],
            "z": [50.0, 100.0, 100.0, 900.0, 400.0],
            "how": ["hit", "damaged", "lost", "hit", "lost"],
            "moves": [False, True, True, True, True],
        },
        schema_overrides={"x": pl.Float32, "z": pl.Float32},
    )


def moments() -> list[tuple[int, int]]:
    """Every team at the frames around each change of the game and some between."""
    turning = [0, 10, 20, 30, 40, 50, 60, 80, 90, 95, 100, 110, 120, 130, 150, 160, 200, 250]
    turning += [260, 300, 310, 330, 350, 400, 420, 450, 500, 510, 520, 580, 600, 700, 1000]
    turning += [100 + REMEMBER_MOBILE, 160 + REMEMBER_MOBILE, 450 + REMEMBER_MOBILE]
    turning += [3810, 3810 + REMEMBER_MOBILE]
    frames = {frame + shift for frame in turning for shift in (-1, 0, 1)} - {-1}
    frames |= set(range(5, 200 * SECOND, 97))
    return [(frame, team) for frame in sorted(frames) for team in TEAMS]


def sorted_rows(fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The entities of a group in one order: by every field, the unit first."""
    names = ["unit_id", *sorted(name for name in fields if name != "unit_id")]
    order = np.lexsort([np.nan_to_num(fields[name], nan=-1.0) for name in reversed(names)])
    return {name: fields[name][order] for name in names}


def other_timelines() -> dict[str, pl.DataFrame]:
    """The tiny game changed in every timeline, for a second game with the same unit ids:
    what one game's rows say must not show in the other's views."""
    found = timelines()
    found["sight"] = found["sight"].with_columns(
        pl.col("from_frame") + 7, pl.col("until_frame") + 7
    )
    found["units"] = found["units"].with_columns(
        pl.when(pl.col("unit_id") == 12).then(~pl.col("moves")).otherwise("moves").alias("moves")
    )
    found["places"] = found["places"].with_columns(pl.col("x") + 3, pl.col("health_pct") - 5)
    found["positions"] = found["positions"].with_columns(pl.col("z") + 4, pl.col("frame") + 2)
    found["health"] = found["health"].with_columns(pl.col("health_pct") - 10)
    found["coverage"] = found["coverage"].with_columns(pl.col("frame") + 40)
    return found


def other_steps() -> pl.DataFrame:
    return steps().with_columns(pl.col("frame") + 3, pl.col("point_x") + 50)


def other_hurt() -> pl.DataFrame:
    return hurt().with_columns(pl.col("frame") + 3, pl.col("x") + 50)


def assert_views_equal(game: ArmyGame, views: dict[str, pl.DataFrame], match_id: int) -> None:
    """The views of `match_id` from SQL are `game`'s at every moment, field by field."""
    by_moment = {
        group: rows.filter(pl.col("match_id") == match_id).partition_by(
            "frame", "team", as_dict=True
        )
        for group, rows in views.items()
    }
    entities = dict.fromkeys(army_views_sql.GROUPS, 0)
    for frame, team in moments():
        expected = game.at(frame, team)
        for group in army_views_sql.GROUPS:
            wanted = sorted_rows(getattr(expected, group))
            rows = by_moment[group].get((frame, team))
            if rows is None:
                assert wanted["unit_id"].size == 0, (group, frame, team)
                continue
            found = sorted_rows({name: rows[name].to_numpy() for name in wanted})
            for name, values in wanted.items():
                assert found[name].dtype == values.dtype, (group, name)
                np.testing.assert_array_equal(found[name], values, f"{group}.{name} at {frame}")
            entities[group] += wanted["unit_id"].size
    # the game shows something of every group, so the comparison is of more than nothing
    assert all(entities.values()), entities


def sql_views(connection) -> dict[str, pl.DataFrame]:
    return {
        group: pl.from_arrow(table)
        for group, table in army_views_sql.moment_views(connection).items()
    }


def test_sql_views_are_the_loaders_at_every_moment():
    game = ArmyGame(
        GameEntities(timelines(), TEAMS, SPOTS, VOCABULARY, []), steps(), hurt(), TYPE_CLASS
    )
    connection = views_sql.connect()
    army_views_sql.load_frames(
        connection, timelines(), TEAMS, steps(), hurt(), moments(), VOCABULARY, TYPE_CLASS
    )
    assert_views_equal(game, sql_views(connection), 1)


def test_two_games_in_one_run_do_not_mix():
    games = {
        1: (timelines(), steps(), hurt()),
        2: (other_timelines(), other_steps(), other_hurt()),
    }
    connection = views_sql.connect()
    for match_id, (tables, game_steps, game_hurt) in games.items():
        army_views_sql.load_frames(
            connection,
            tables,
            TEAMS,
            game_steps,
            game_hurt,
            moments(),
            VOCABULARY,
            TYPE_CLASS,
            match_id=match_id,
            append=match_id > 1,
        )
    views = sql_views(connection)
    for match_id, (tables, game_steps, game_hurt) in games.items():
        game = ArmyGame(
            GameEntities(tables, TEAMS, SPOTS, VOCABULARY, []), game_steps, game_hurt, TYPE_CLASS
        )
        assert_views_equal(game, views, match_id)


def test_the_tiny_game_shows_what_it_is_meant_to():
    game = ArmyGame(
        GameEntities(timelines(), TEAMS, SPOTS, VOCABULARY, []), steps(), hurt(), TYPE_CLASS
    )
    connection = views_sql.connect()
    army_views_sql.load_frames(
        connection, timelines(), TEAMS, steps(), hurt(), moments(), VOCABULARY, TYPE_CLASS
    )
    army_views_sql.moment_views(connection)

    def units(group: str, frame: int, team: int) -> list[int]:
        rows = connection.execute(
            f"select unit_id from view_{group} where frame = ? and team = ? order by unit_id",
            [frame, team],
        ).fetchall()
        return [unit_id for (unit_id,) in rows]

    assert units("army", 60, 0) == [1, 4]
    assert units("allies", 60, 0) == [2]
    assert units("enemies", 59, 0) == [7, 11, 12]
    assert units("enemies", 330, 0) == [4]  # the id an own unit had before
    assert units("army", 330, 0) == [1, 9, 12]  # with the captured unit
    # the raider is forgotten after two minutes, the structure once its place is seen
    assert 7 in units("remembered", 450 + REMEMBER_MOBILE, 0)
    assert 7 not in units("remembered", 451 + REMEMBER_MOBILE, 0)
    # a structure seen on radar only is a blip: forgotten as the raider is
    assert 13 in units("remembered", 3810 + REMEMBER_MOBILE, 0)
    assert 13 not in units("remembered", 3811 + REMEMBER_MOBILE, 0)
    assert 8 in units("remembered", 699, 0)
    assert 8 not in units("remembered", 700, 0)
    assert game.at(700, 0).remembered["unit_id"].tolist() == units("remembered", 700, 0)


def test_a_game_read_moment_by_moment_lists_entities_as_the_loader_does():
    game = ArmyGame(
        GameEntities(timelines(), TEAMS, SPOTS, VOCABULARY, []), steps(), hurt(), TYPE_CLASS
    )
    connection = views_sql.connect()
    army_views_sql.load_frames(
        connection, timelines(), TEAMS, steps(), hurt(), moments(), VOCABULARY, TYPE_CLASS
    )
    army_views_sql.run_queries(connection)
    views = army_views_sql.GameViews(connection, 1)
    for frame, team in moments():
        expected, found = game.at(frame, team), views.at(frame, team)
        for group in army_views_sql.GROUPS:
            for name, values in getattr(expected, group).items():
                rows = getattr(found, group)[name]
                assert rows.dtype == values.dtype, (group, name)
                np.testing.assert_array_equal(rows, values, f"{group}.{name} at {frame}")


def test_recycled_unit_id_does_not_leak_moves_orders_or_sightings():
    """Recycled unit ids must not leak future-life moves, dead-unit army orders/groups, or
    prior-life fog-of-war sightings in either ArmyGame or army_views_sql."""
    tables = timelines()
    # Add a recycled own army unit (id 15): first life gets an order at frame 40 and dies at
    # 100; second life starts at 200 with no order yet.
    extra_units = pl.DataFrame(
        [
            unit(15, "armpw", 0, 150, 150, True, from_frame=0, finished=0, until=100),
            unit(15, "armpw", 0, 160, 160, True, from_frame=200, finished=200, until=None),
        ],
        schema=tables["units"].schema,
    )
    tables["units"] = pl.concat([tables["units"], extra_units])
    extra_steps = pl.concat(
        [
            steps(),
            pl.DataFrame(
                {
                    "unit_ids": [[15]],
                    "frame": [40],
                    "command": ["ATTACK"],
                    "point_x": [300.0],
                    "point_z": [300.0],
                    "group_id": [7],
                },
                schema=steps().schema,
            ),
        ]
    )
    check_moments = [(40, 0), (250, 0), (360, 0)]
    game = ArmyGame(
        GameEntities(tables, TEAMS, SPOTS, VOCABULARY, []), extra_steps, hurt(), TYPE_CLASS
    )
    connection = views_sql.connect()
    army_views_sql.load_frames(
        connection, tables, TEAMS, extra_steps, hurt(), check_moments, VOCABULARY, TYPE_CLASS
    )
    army_views_sql.run_queries(connection)
    sql_game = army_views_sql.GameViews(connection, 1)

    for source in (game, sql_game):
        # 1. moves: unit 12 is an enemy corsolar (moves=False) in sight at frame 40; its id is
        # recycled as a mobile armpw at frame 180, which must not leak into frame 40.
        enemies_40 = source.at(40, 0).enemies
        idx_12 = int(np.nonzero(enemies_40["unit_id"] == 12)[0][0])
        assert bool(enemies_40["in_sight"][idx_12]) is True
        assert bool(enemies_40["moves"][idx_12]) is False

        # 2. army order/group: unit 15's second life (from_frame=200) must not inherit the
        # ATTACK order / group 7 from its first life (frame 40).
        army_250 = source.at(250, 0).army
        idx_15 = int(np.nonzero(army_250["unit_id"] == 15)[0][0])
        assert int(army_250["order"][idx_15]) == -1
        assert int(army_250["order_age"][idx_15]) == -1
        assert int(army_250["group"][idx_15]) == -1
        assert np.isnan(army_250["order_x"][idx_15]) and np.isnan(army_250["order_z"][idx_15])

        # 3. fog-of-war first_sightings: unit 4 was team 0's own unit in sight (0..200), then
        # recycled as an enemy corak (from_frame=300) seen only on radar (310..350). At frame
        # 360 (remembered), team 0 must NOT know its type or class.
        rem_360 = source.at(360, 0).remembered
        idx_4 = int(np.nonzero(rem_360["unit_id"] == 4)[0][0])
        assert int(rem_360["type"][idx_4]) == VOCABULARY.index("<radar>")
        assert int(rem_360["class"][idx_4]) == -1


def test_remembered_radar_blips_stay_stationary_across_frames():
    """A remembered enemy last seen on radar only keeps its radar-error position from when
    it was last seen, rather than teleporting every RADAR_ERROR_FRAMES."""
    from reason8.context.army_loader import RADAR_ERROR_FRAMES

    tables = timelines()
    # Unit 11 is an enemy corak seen on radar 40..80 and remembered for REMEMBER_MOBILE frames.
    check_frames = [100, 100 + RADAR_ERROR_FRAMES, 100 + 2 * RADAR_ERROR_FRAMES]
    check_moments = [(frame, 0) for frame in check_frames]
    game = ArmyGame(GameEntities(tables, TEAMS, SPOTS, VOCABULARY, []), steps(), hurt(), TYPE_CLASS)
    connection = views_sql.connect()
    army_views_sql.load_frames(
        connection, tables, TEAMS, steps(), hurt(), check_moments, VOCABULARY, TYPE_CLASS
    )
    army_views_sql.run_queries(connection)
    sql_game = army_views_sql.GameViews(connection, 1)

    for source in (game, sql_game):
        positions = []
        for frame in check_frames:
            rem = source.at(frame, 0).remembered
            idx_11 = int(np.nonzero(rem["unit_id"] == 11)[0][0])
            positions.append((float(rem["x"][idx_11]), float(rem["z"][idx_11])))
        assert positions[0] == positions[1] == positions[2]
        assert positions[0] != (310.0, 900.0)


def test_radar_does_not_move_a_remembered_structure_the_team_had_in_sight():
    """A structure once in sight is remembered where it stands, also when radar alone showed
    it last. Radar's error moves a structure never in sight, and a raider seen before."""
    tables = timelines()
    structure, raider, unseen = 14, 7, 13
    standing = unit(structure, "corsolar", 2, 800, 200, False)
    contacts = [sight(structure, 0, "los", 20, 60), sight(structure, 0, "radar", 100, 160)]
    tables["units"] = pl.concat(
        [tables["units"], pl.DataFrame([standing], schema=TIMELINES["units"])]
    )
    tables["sight"] = pl.concat(
        [tables["sight"], pl.DataFrame(contacts, schema=TIMELINES["sight"])]
    )
    before_radar, after_radar, later = 80, 200, 3900
    check_moments = [(frame, 0) for frame in (before_radar, after_radar, later)]
    game = ArmyGame(GameEntities(tables, TEAMS, SPOTS, VOCABULARY, []), steps(), hurt(), TYPE_CLASS)
    connection = views_sql.connect()
    army_views_sql.load_frames(
        connection, tables, TEAMS, steps(), hurt(), check_moments, VOCABULARY, TYPE_CLASS
    )
    army_views_sql.run_queries(connection)

    for source in (game, army_views_sql.GameViews(connection, 1)):

        def place(frame: int, unit_id: int, source=source) -> tuple[float, float]:
            remembered = source.at(frame, 0).remembered
            (at,) = np.nonzero(remembered["unit_id"] == unit_id)[0]
            return float(remembered["x"][at]), float(remembered["z"][at])

        for frame in (before_radar, after_radar, later):
            assert place(frame, structure) == (800, 200)
        assert place(after_radar, raider) != (500, 900)
        assert place(later, unseen) != (400, 700)
