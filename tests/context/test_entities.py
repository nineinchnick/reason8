"""Tests for the entity timelines (`reason8.context.entities`) of state format 8."""

import numpy as np
import polars as pl

from reason8.context import entities
from reason8.context.entities import TIMELINES, GameEntities

SPOTS = pl.DataFrame(
    schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
)
VOCABULARY = ["armpw", "armsolar", "<radar>"]


def tables(positions=(), health=()) -> dict[str, pl.DataFrame]:
    """Team 0 with a bot (1) snapshot at frames 0 and 150, and a solar (2) finished at 30
    whose id is used again by a second solar from frame 400."""
    units = [
        {"unit_id": 1, "unit_def": "armpw", "from_frame": 0, "finished_frame": 0}
        | {"until_frame": None, "x": 100, "z": 100, "moves": True},
        {"unit_id": 2, "unit_def": "armsolar", "from_frame": 0, "finished_frame": 30}
        | {"until_frame": 300, "x": 50, "z": 50, "moves": False},
        {"unit_id": 2, "unit_def": "armsolar", "from_frame": 400, "finished_frame": 430}
        | {"until_frame": None, "x": 60, "z": 60, "moves": False},
    ]
    units = [{"match_id": 1, "team": 0, **row} for row in units]
    places = [
        {"match_id": 1, "unit_id": 1, "frame": frame, "x": x, "z": 100}
        | {"health_pct": health_pct, "build_pct": 100}
        for frame, x, health_pct in ((0, 100, 100), (150, 400, 90))
    ]
    rows = {
        "units": units,
        "places": places,
        "positions": [
            {"match_id": 1, "unit_id": 1, "frame": frame, "x": x, "z": 100, "health_pct": hp}
            for frame, x, hp in positions
        ],
        "health": [
            {"match_id": 1, "unit_id": 2, "frame": frame, "health_pct": hp} for frame, hp in health
        ],
    }
    return {
        name: pl.DataFrame(rows.get(name, []), schema=schema) for name, schema in TIMELINES.items()
    }


def unit(view, unit_id):
    index = int(np.nonzero(view.units["unit_id"] == unit_id)[0][0])
    return {name: values[index] for name, values in view.units.items()}


def test_without_positions_units_are_where_the_last_snapshot_saw_them():
    game = GameEntities(tables(), {0: 0}, SPOTS, VOCABULARY, [])
    bot = unit(game.at(200, 0), 1)
    assert (bot["x"], bot["place_age"], round(float(bot["health"]), 2)) == (400, 50, 0.9)
    assert np.isnan(unit(game.at(200, 0), 2)["health"])  # format 7: a structure's is unknown


def test_positions_and_structure_health_of_format_8():
    found = tables(
        positions=((30, 160, 100), (180, 460, 70), (210, 520, 60)),
        health=((30, 100), (100, 40), (130, 100), (460, 25)),
    )
    game = GameEntities(found, {0: 0}, SPOTS, VOCABULARY, [])
    bot = unit(game.at(200, 0), 1)
    # the position of frame 180 is later than the snapshot of 150
    assert (bot["x"], bot["place_age"], round(float(bot["health"]), 2)) == (460, 20, 0.7)
    # at 150 the snapshot and its health are the latest
    bot = unit(game.at(150, 0), 1)
    assert (bot["x"], round(float(bot["health"]), 2)) == (400, 0.9)
    assert round(float(unit(game.at(110, 0), 2)["health"]), 2) == 0.4
    assert unit(game.at(200, 0), 2)["health"] == 1.0
    # the second solar does not take the first's lines; its own come from frame 460
    assert np.isnan(unit(game.at(440, 0), 2)["health"])
    assert unit(game.at(470, 0), 2)["health"] == 0.25


def test_health_rows_put_full_health_at_the_finish_of_format_8_structures():
    units = pl.DataFrame(
        {
            "replay": ["a", "a", "b"],
            "unit_id": [1, 2, 3],
            "finished_frame": [30, 40, 50],
            "moves": [False, True, False],
        },
        schema_overrides={"unit_id": pl.Int32, "finished_frame": pl.Int32},
    )
    health = pl.DataFrame(
        {"replay": ["a"], "frame": [30], "unit_id": [1], "health_pct": [80]},
        schema_overrides={"frame": pl.Int32, "unit_id": pl.Int32, "health_pct": pl.Int16},
    )
    versions = pl.DataFrame({"replay": ["a", "b"], "version": [8, 7]})
    rows = entities.health_rows(health, units, versions)
    # replay b is of format 7: nothing; the line of the finishing frame wins
    assert rows.select("replay", "unit_id", "frame", "health_pct").rows() == [("a", 1, 30, 80)]


def test_sighted_since_reads_the_coverage_grid():
    found = tables()
    found["coverage"] = pl.DataFrame(
        {"match_id": [1, 1], "ally_team": [0, 0], "frame": [150, 300]}
        | {"cell": [100, 100], "columns": [4, 4], "los": ["82", "00"], "radar": ["00", "00"]},
        schema=TIMELINES["coverage"],
    )
    game = GameEntities(found, {0: 0}, SPOTS, VOCABULARY, [])
    x = np.array([50.0, 50.0, 250.0, 150.0])
    z = np.array([50.0, 50.0, 150.0, 50.0])
    since = np.array([100, 150, 100, 100])
    # squares 0 and 6 (row 1, column 2) were in sight at 150, nothing at 300
    assert game.sighted_since(0, x, z, since, 400).tolist() == [True, False, True, False]
    assert game.sighted_since(0, x, z, since, 140).tolist() == [False] * 4
    assert game.sighted_since(1, x, z, since, 400).tolist() == [False] * 4


def test_a_unit_given_on_twice_in_one_frame_has_no_life_with_the_middle_owner():
    events = pl.DataFrame(
        {
            "replay": ["a"] * 4,
            "frame": [0, 10, 50, 50],
            "kind": ["created", "finished", "given", "given"],
            "unit_id": [5] * 4,
            "unit_def": ["armfido"] * 4,
            "team": [1, 1, 2, 3],
            "x": [0] * 4,
            "z": [0] * 4,
        }
    )
    moving = pl.DataFrame({"replay": ["a"], "unit_def": ["armfido"], "moves": [True]})
    rows = entities.unit_rows(events, moving)
    assert rows.select("team", "from_frame", "until_frame").rows() == [(1, 0, 50), (3, 50, None)]


def test_a_policy_table_with_positions_gives_entities_of_format_8(tmp_path):
    assert entities.state_format(tmp_path) == 7  # no positions timeline: format 7
    folder = tmp_path / "timelines" / "positions"
    folder.mkdir(parents=True)
    pl.DataFrame(schema=TIMELINES["positions"]).write_parquet(folder / "train.parquet")
    assert entities.state_format(tmp_path) == 7  # games of format 7 leave it empty
    tables(positions=((30, 160, 100),))["positions"].write_parquet(folder / "train.parquet")
    assert entities.state_format(tmp_path) == 8


def test_among_is_membership_by_a_table_of_the_unit_ids():
    sight = [
        {"match_id": 1, "unit_id": unit_id, "ally_team": 1, "sense": "los"}
        | {"from_frame": 0, "until_frame": None}
        for unit_id in (2, 9)
    ]
    found = tables() | {"sight": pl.DataFrame(sight, schema=TIMELINES["sight"])}
    game = GameEntities(found, {0: 0}, SPOTS, VOCABULARY, [])
    for members in ([], [9], [2, 1], [1, 2, 9, 9]):
        members = np.array(members, np.int32)
        for ids in (game.unit_id, game.sight_unit, game.unit_id[:0]):
            np.testing.assert_array_equal(game.among(ids, members), np.isin(ids, members))
    # ids too far apart for a table are looked up as before
    game._id_span = entities.ID_TABLE + 1
    assert game.among(game.unit_id, np.array([2], np.int32)).tolist() == [False, True, True]


def test_units_at_are_the_units_of_the_whole_view():
    game = GameEntities(tables(positions=[(120, 300, 80)]), {0: 0}, SPOTS, VOCABULARY, [])
    for frame in (0, 200, 450):
        whole, units = game.at(frame, 0).units, game.units_at(frame, 0)
        assert list(units) == list(whole)
        for name, values in whole.items():
            np.testing.assert_array_equal(units[name], values, err_msg=name)


def test_a_unit_enters_sight_at_one_place_a_frame():
    lines = [
        (95, 5, 0, "los", True, 1000, 2000),
        (95, 5, 0, "los", True, 990, 2100),  # twice in one frame: the first by place
        (95, 5, 1, "los", True, 1000, 2000),
        (90, 5, 0, "radar", True, 700, 800),
        (99, 5, 0, "los", False, 1100, 2000),
        (120, 5, 0, "los", True, 1500, 2500),
        (95, 6, 0, "los", True, 0, 30),
    ]
    columns = ["frame", "unit_id", "ally_team", "sense", "entered", "x", "z"]
    expected = [
        (5, 0, False, 90, 700, 800),
        (5, 0, True, 95, 990, 2100),
        (5, 0, True, 120, 1500, 2500),
        (5, 1, True, 95, 1000, 2000),
        (6, 0, True, 95, 0, 30),
    ]
    for order in (lines, lines[::-1]):
        found = entities.entry_rows(pl.DataFrame(order, schema=columns, orient="row"))
        assert found.rows() == expected
