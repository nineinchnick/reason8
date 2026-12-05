"""The entities of the army samples from SQL (`reason8.army.sample_entities`) are those
`samples.entity_fields` makes of the loader's view, on a tiny game."""

import numpy as np
import polars as pl

from reason8.army import sample_entities, samples
from reason8.context import army_views_sql, views_sql
from reason8.context.army_loader import CLASS_INDEX, ArmyGame
from reason8.context.entities import GameEntities
from tests.context.test_army_views_sql import (
    SPOTS,
    TEAMS,
    VOCABULARY,
    hurt,
    moments,
    steps,
    timelines,
)

#: The tiny game's first unit type is a scout here, so that some gestures are of scouts.
TYPE_CLASS = np.array(
    [CLASS_INDEX[name] for name in ("scout", "structure", "raider", "structure", "other")],
    np.int16,
)
#: Few enough of each group that the tiny game's moments are cut.
LIMITS = {"army": 2, "enemies": 2, "hurt": 2, "remembered": 1, "allies": 1, "threats": 2}
#: The open threats of every moment, the most recent first; a third is beyond the limit.
#: Only the two hurt events of `game_hurt` are as far from them as each other.
PLACES = [(333.5, 777.25), (123.75, 456.5), (900.0, 900.0)]


def game_steps() -> pl.DataFrame:
    """The tiny game's steps and two more, so that team 0's army has two kept groups."""
    more = pl.DataFrame(
        {
            "unit_ids": [[12], [1, 9]],
            "frame": [300, 310],
            "command": ["MOVE", "FIGHT"],
            "point_x": [100.0, None],
            "point_z": [100.0, None],
            "group_id": [5, 7],
        },
        schema=steps().schema,
    )
    return pl.concat([steps(), more])


def game_hurt() -> pl.DataFrame:
    """The tiny game's hurt events and one unit hurt twice at one place, with no other event
    near in time: two entities as near as each other, kept in the order of the events."""
    more = pl.DataFrame(
        {
            "team": [0, 0],
            "frame": [2002, 2000],
            "unit_id": [1, 1],
            "class": ["scout", "scout"],
            "x": [410.0, 410.0],
            "z": [420.0, 420.0],
            "how": ["lost", "hit"],
            "moves": [True, True],
        },
        schema=hurt().schema,
    )
    return pl.concat([hurt(), more])


def moment_frames() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """The tiny game's moments with an index, their threats, and gestures at one of them."""
    rows = [(1, team, index, frame) for index, (frame, team) in enumerate(moments())]
    moment_rows = pl.DataFrame(
        rows,
        schema={"match_id": pl.Int64, "team": pl.Int32, "moment_index": pl.Int32}
        | {"frame": pl.Int32},
        orient="row",
    )
    threats = pl.DataFrame(
        [
            (1, team, index, number, x, z)
            for _, team, index, _ in rows
            for number, (x, z) in enumerate(PLACES)
        ],
        schema={"match_id": pl.Int64, "team": pl.Int32, "moment_index": pl.Int32}
        | {"threat_number": pl.Int32, "x": pl.Float32, "z": pl.Float32},
        orient="row",
    )
    at_330 = next(index for _, team, index, frame in rows if (frame, team) == (330, 0))
    # team 0's army at 330: the scouts 1 and 12, and the captured raider 9
    gestures = [[1], [1, 12], [1, 9], [9], [77], []]
    answers = pl.DataFrame(
        [(1, 0, at_330, position, units) for position, units in enumerate(gestures)],
        schema={"match_id": pl.Int64, "team": pl.Int32, "moment_index": pl.Int32}
        | {"position": pl.Int32, "unit_ids": pl.List(pl.Int32)},
        orient="row",
    )
    return moment_rows, threats, answers


def connection_with_samples():
    connection = views_sql.connect()
    army_views_sql.load_frames(
        connection, timelines(), TEAMS, game_steps(), game_hurt(), moments(), VOCABULARY, TYPE_CLASS
    )
    army_views_sql.run_queries(connection)
    sample_entities.set_settings(
        connection,
        LIMITS,
        max_kept_groups=1,
        scout_class=samples.SCOUT_CLASS,
        frames_per_second=samples.SECOND,
        remembered_age_frames=samples.SECOND * samples.REMEMBERED_AGE_UNIT,
    )
    sample_entities.load_frames(connection, *moment_frames())
    sample_entities.run_queries(connection)
    return connection


def test_sql_entities_are_those_made_of_the_loaders_view(monkeypatch):
    for group, limit in LIMITS.items():
        monkeypatch.setattr(samples, f"MAX_{group.upper()}", limit)
    monkeypatch.setattr(samples, "MAX_KEPT_GROUPS", 1)
    game = ArmyGame(
        GameEntities(timelines(), TEAMS, SPOTS, VOCABULARY, []),
        game_steps(),
        game_hurt(),
        TYPE_CLASS,
    )
    found = sample_entities.GameEntities(connection_with_samples(), 1, samples.ENTITY_COLUMNS)
    centre = PLACES[0]
    near = np.array(PLACES[: LIMITS["threats"]], np.float64)
    entities = cut = 0
    for frame, team in moments():
        view = game.at(frame, team)
        wanted = samples.entity_fields(view, centre, near)
        rows = found.at(frame, team)
        for group, columns in samples.ENTITY_COLUMNS.items():
            for name in columns:
                values = wanted[group][name]
                assert rows[group][name].dtype == values.dtype, (group, name)
                np.testing.assert_array_equal(
                    rows[group][name], values, f"{group}.{name} at {frame} of team {team}"
                )
            entities += wanted[group]["dx"].size
            cut += getattr(view, group)["unit_id"].size > LIMITS[group]
    # the comparison is of more than nothing, and of groups that were cut
    assert entities > 1000 and cut > 100, (entities, cut)


def test_gestures_of_scouts_alone():
    found = sample_entities.GameEntities(connection_with_samples(), 1, samples.ENTITY_COLUMNS)
    # of [1], [1, 12], [1, 9], [9], [77] and none: the first two are of scouts alone
    assert sorted(position for _, _, position in found.scouts) == [0, 1]
