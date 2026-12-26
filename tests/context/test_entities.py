"""Tests for the entity timelines (`reason8.context.entities`) of state format 8."""

import numpy as np
import polars as pl
import pytest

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


def sight_of(visibility, events, *, snapshots=(), coverage=()):
    """`sight_rows` for viewers of ally teams 0 (team 0) and 1 (teams 1 and 2)."""
    replay = pl.lit("r").alias("replay")
    visibility, events = (rows.cast({"unit_id": pl.Int32}) for rows in (visibility, events))
    for name in ("team", "from_team", "x", "z"):
        if name not in events.columns:
            events = events.with_columns(pl.lit(None, pl.Int32).alias(name))
    return entities.sight_rows(
        visibility,
        events,
        pl.DataFrame({"team": [0, 1, 2], "ally_team": [0, 1, 1]}).with_columns(replay),
        pl.DataFrame(
            list(snapshots),
            schema=dict.fromkeys(("unit_id", "frame", "x", "z"), pl.Int32),
            orient="row",
        ).with_columns(replay),
        pl.DataFrame(
            [(0, frame, 100, 4, los, radar) for frame, los, radar in coverage],
            schema=dict.fromkeys(("ally_team", "frame", "cell", "columns"), pl.Int32)
            | {"los": pl.String, "radar": pl.String},
            orient="row",
        ).with_columns(replay),
    )


def test_a_stretch_of_sight_ends_with_the_unit():
    lines = [
        (1, "los", True, 10),
        (1, "los", False, 20),
        (1, "los", True, 30),  # destroyed in sight at 40: the export writes no leaving
        (1, "radar", True, 5),
        (1, "los", True, 100),  # a new unit under the id
        (1, "los", False, 110),
        (2, "los", True, 10),
        (2, "los", False, 40),  # leaves sight in the frame it is destroyed
        (2, "radar", True, 10),
        (3, "los", True, 40),  # comes into sight in the frame it is destroyed
        (4, "los", True, 10),
    ]
    visibility = pl.DataFrame(
        lines, schema=["unit_id", "sense", "entered", "frame"], orient="row"
    ).with_columns(replay=pl.lit("r"), ally_team=pl.lit(0))
    events = pl.DataFrame(
        [(1, "created", 0), (1, "destroyed", 40), (1, "created", 90)]
        + [(2, "destroyed", 40), (3, "destroyed", 40)],
        schema=["unit_id", "kind", "frame"],
        orient="row",
    ).with_columns(replay=pl.lit("r"))
    found = sight_of(visibility, events)
    assert found.sort("unit_id", "sense", "from_frame").select(
        "unit_id", "sense", "from_frame", "until_frame"
    ).rows() == [
        (1, "los", 10, 20),
        (1, "los", 30, 41),
        (1, "los", 100, 110),
        (1, "radar", 5, 41),
        (2, "los", 10, 40),
        (2, "radar", 10, 41),
        (3, "los", 40, 41),
        (4, "los", 10, None),
    ]


@pytest.mark.parametrize(
    ("given", "lines", "snapshots", "coverage", "found"),
    [
        pytest.param(
            [(200, 1, 0)],
            [(True, 10), (True, 400), (False, 500)],
            [],
            [(150, "80", "00"), (300, "80", "00")],
            [(10, 200), (400, 500)],
            id="to the viewer: until then, and again once told",
        ),
        pytest.param(
            [(200, 1, 2)],
            [(True, 10), (False, 700)],
            [],
            [(300, "80", "00"), (450, "00", "00"), (600, "80", "00")],
            [(10, 700)],
            id="between enemies, in sight at the next sample",
        ),
        pytest.param(
            [(200, 1, 2)],
            [(True, 10)],
            [],
            [(150, "80", "00"), (300, "00", "80"), (450, "00", "00")],
            [(10, 200)],
            id="between enemies, out of sight",
        ),
        pytest.param(
            [(200, 1, 2), (320, 2, 1), (620, 1, 2)],
            [(True, 10), (False, 1000)],
            [],
            [(300, "00", "00"), (450, "00", "00"), (600, "80", "00"), (750, "00", "00")]
            + [(900, "80", "00")],
            [(10, 200), (600, 620), (900, 1000)],
            id="between enemies three times, back twice",
        ),
        pytest.param(
            [(200, 1, 2)],
            [(True, 10)],
            [(1, 300, 210, 110)],
            [(300, "02", "00")],
            [(10, None)],
            id="between enemies, in sight where it walked",
        ),
        pytest.param(
            [(200, 1, 2)],
            [(True, 10), (False, 290)],
            [],
            [(150, "00", "00"), (300, "00", "00")],
            [(10, 290)],
            id="between enemies, left before a sample",
        ),
        pytest.param(
            [(200, 1, 2)], [(True, 10)], [], [], [(10, None)], id="between enemies, without a grid"
        ),
        pytest.param(
            [(200, 1, 0), (200, 0, 2)],
            [(True, 10)],
            [],
            [(300, "00", "00")],
            [(10, 200)],
            id="through the viewer in one frame",
        ),
    ],
)
def test_a_stretch_of_sight_across_a_change_of_hands(given, lines, snapshots, coverage, found):
    visibility = pl.DataFrame(
        lines, schema={"entered": pl.Boolean, "frame": pl.Int32}, orient="row"
    ).with_columns(replay=pl.lit("r"), unit_id=pl.lit(1), ally_team=pl.lit(0), sense=pl.lit("los"))
    events = pl.DataFrame(
        [(1, "given", *row, 50, 50) for row in given],
        schema=["unit_id", "kind", "frame", "from_team", "team", "x", "z"],
        orient="row",
    ).with_columns(replay=pl.lit("r"))
    rows = sight_of(visibility, events, snapshots=snapshots, coverage=coverage)
    assert rows.select("from_frame", "until_frame").rows() == found


@pytest.mark.parametrize(
    ("place", "lit", "dark"),
    [
        # a grid of 4 x 2 squares of 100 map units: a digit a row
        pytest.param((50, 200), "08", "f7", id="below the last row"),
        pytest.param((400, 50), "10", "ef", id="right of the last column"),
        pytest.param((450, 250), "01", "fe", id="past the corner"),
        pytest.param((-20, -20), "80", "7f", id="before the first square"),
    ],
)
def test_a_unit_off_the_map_is_seen_in_the_square_at_its_edge(place, lit, dark):
    visibility = pl.DataFrame(
        [("los", True, 10)], schema=["sense", "entered", "frame"], orient="row"
    ).with_columns(replay=pl.lit("r"), unit_id=pl.lit(1), ally_team=pl.lit(0))
    events = pl.DataFrame(
        [(1, "given", 200, 1, 2, *place)],
        schema=["unit_id", "kind", "frame", "from_team", "team", "x", "z"],
        orient="row",
    ).with_columns(replay=pl.lit("r"))
    for grid, until in ((lit, None), (dark, 200)):
        rows = sight_of(visibility, events, coverage=[(300, grid, "00")])
        assert rows["until_frame"].to_list() == [until]


def test_a_unit_on_radar_across_a_change_of_hands_is_there_while_the_grid_has_it():
    visibility = pl.DataFrame(
        [("los", True, 10), ("radar", True, 5)], schema=["sense", "entered", "frame"], orient="row"
    ).with_columns(replay=pl.lit("r"), unit_id=pl.lit(1), ally_team=pl.lit(0))
    events = pl.DataFrame(
        [(1, "given", 200, 1, 2, 50, 50)],
        schema=["unit_id", "kind", "frame", "from_team", "team", "x", "z"],
        orient="row",
    ).with_columns(replay=pl.lit("r"))
    rows = sight_of(visibility, events, coverage=[(300, "00", "80")])
    assert rows.select("sense", "from_frame", "until_frame").rows() == [
        ("radar", 5, None),
        ("los", 10, 200),
    ]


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
