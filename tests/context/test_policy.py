"""Tests for the policy table: targets, places, batches, entity timelines and the loader, on
the made-up game of the decision table's tests."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from reason8.context import entities, policy, strategy
from reason8.context.policy_loader import PolicyDataset, pad
from reason8.game.metal_spots import SPOT_SCHEMA
from reason8.headless import tables
from tests.context import test_table as decision
from tests.synthetic import write_tables

REPLAY = decision.REPLAY
FEATURE = 5


def more_state_tables() -> dict[str, pl.DataFrame]:
    """The tables of state format 7 the decision table's made-up game lacks."""
    schemas = tables.TABLE_SCHEMAS
    snapshots = [
        {"replay": REPLAY, "frame": frame, "unit_id": 1, "unit_def": "armcom", "team": 0}
        | {"x": x, "z": 100, "health_pct": 90, "build_pct": 100}
        for frame, x in ((0, 100), (90, 400))
    ] + [
        {"replay": REPLAY, "frame": 90, "unit_id": 11, "unit_def": "armmex", "team": 1}
        | {"x": 1100, "z": 100, "health_pct": 40, "build_pct": 40}
    ]
    features = [
        {
            "replay": REPLAY,
            "feature_id": FEATURE,
            "feature_def": "armcom_dead",
            "x": 600,
            "z": 600,
            "created_frame": 0,
            "metal": 50.0,
            "energy": 0.0,
            "resurrect_as": "armcom",
            "destroyed_frame": 170,
        }
    ]
    reclaim = [
        {"replay": REPLAY, "frame": 140, "feature_id": FEATURE, "team": 0, "from_frame": 110}
        | {"metal": 20.0, "energy": 0.0}
    ]
    visibility = [
        {"replay": REPLAY, "frame": frame, "unit_id": 3, "ally_team": 0, "sense": sense}
        | {"entered": entered, "x": 300, "z": 300}
        for frame, entered in ((50, True), (140, False))
        for sense in ("los", "radar")
    ]
    work = [
        {"replay": REPLAY, "frame": 41, "unit_id": 1, "team": 0, "task": "build"}
        | {"target_unit": 10, "target_feature": None}
    ]
    return {
        "units": pl.DataFrame(snapshots, schema=schemas["units"]),
        "features": pl.DataFrame(features, schema=schemas["features"]),
        "reclaim": pl.DataFrame(reclaim, schema=schemas["reclaim"]),
        "visibility": pl.DataFrame(visibility, schema=schemas["visibility"]),
        "work": pl.DataFrame(work, schema=schemas["work"]),
    }


def write_replay_tables(directory):
    """The decision table's commands, and a job on a unit and one on a feature."""

    def select(frame, player, units):
        return {"frame": frame, "type": "select", "player": player, "units": units}

    def command(frame, player, name, params, unit=None, opts=()):
        record = {
            "frame": frame,
            "type": "cmd",
            "player": player,
            "via": "COMMAND",
            "team": player,
            "cmd": name,
            "cmd_id": -1 if name == "BUILD" else 1,
            "params": list(params),
        }
        return record | ({"unit": unit} if unit else {}) | ({"opts": list(opts)} if opts else {})

    events = [
        {"frame": 0, "type": "start"},
        select(0, 0, [1]),
        command(0, 0, "BUILD", [1000, 0, 100, 0], "armmex"),
        command(0, 0, "BUILD", [1100, 0, 100, 1], "armmex", ["shift"]),
        select(10, 1, [2]),
        command(30, 1, "BUILD", [1000, 0, 100, 0], "armmex"),
        select(50, 0, [20]),
        command(60, 0, "BUILD", [], "armpw"),
        command(61, 0, "BUILD", [], "armpw", ["right"]),
        command(65, 0, "REPEAT", [1.0]),
        select(70, 0, [20, 1]),
        command(75, 0, "REPEAT", [0.0]),
        select(80, 0, [1]),
        command(90, 0, "RECLAIM", [500.0, 0.0, 500.0, 200.0]),
        command(100, 0, "REPAIR", [11.0]),
        command(110, 0, "RECLAIM", [32000.0 + FEATURE]),
        command(121, 0, "BUILD", [1400, 0, 100, 0], "armmex"),
        select(130, 0, [13]),
        command(140, 0, "GUARD", [1.0]),
        select(145, 0, [1]),
        command(151, 0, "BUILD", [1500, 0, 100, 0], "armlab"),
    ]
    players = [
        {"playerId": team, "teamId": team, "allyTeamId": 0 if team < 2 else 1} for team in range(3)
    ]
    document = {
        "format": "reason8.replay/1",
        "meta": {"map": "Test Valley 1.0", "game": decision.GAME, "serverMatchId": "7"},
        "allyTeams": [],
        "players": players,
        "ais": [],
        "modoptions": {},
        "events": events,
    }
    return write_tables(directory, {REPLAY: document})


SPOTS = pl.DataFrame(
    [
        {"map": "Test Valley 1.0", "spot": 0, "x": 1000.0, "z": 100.0},
        {"map": "Test Valley 1.0", "spot": 1, "x": 1200.0, "z": 100.0},
        {"map": "Test Valley 1.0", "spot": 2, "x": 1400.0, "z": 100.0},
    ],
    schema=SPOT_SCHEMA,
).with_columns(pl.lit(20, dtype=pl.Int32).alias("squares"), pl.lit(1.0).alias("metal"))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("policy")
    decision.write_source(tmp_path / "source", {7: "train"})
    decision.write_state_tables(tmp_path / "state")
    stem = tmp_path / "state" / "date=2026-11-01" / REPLAY
    for name, frame in more_state_tables().items():
        frame.write_parquet(tables.table_path(stem, name))
    write_replay_tables(tmp_path / "tables")
    sample = pl.DataFrame(
        {
            "match_id": [7],
            "replay_file_name": [REPLAY + ".sdfz"],
            "map": ["Test Valley 1.0"],
            "split": ["train"],
        }
    )
    decision.table.build_table(
        tmp_path / "context",
        sample,
        source=tmp_path / "source",
        states=tmp_path / "state",
        tables=tmp_path / "tables",
        types=decision.builder_types(),
        map_list=decision.MAP_LIST,
        log=lambda _: None,
    )
    manifest = policy.build_policy_table(
        tmp_path / "policy",
        decisions=tmp_path / "context",
        source=tmp_path / "source",
        states=tmp_path / "state",
        tables=tmp_path / "tables",
        content=tmp_path / "no content",
        workers=1,
        spots=SPOTS,
        extractors=["armmex", "cormex"],
        log=lambda _: None,
    )
    return tmp_path, manifest


def order_rows(orders: list[dict]) -> pl.DataFrame:
    """One player's `orders`, by default to add a unit to one factory."""
    defaults = {"kind": "factory", "answer": "armpw", "units": [20], "shift": False}
    return pl.DataFrame(
        [
            {"match_id": 7, "player_slot": 0, "decision_index": index, "builder_index": 0}
            | defaults
            | order
            for index, order in enumerate(orders)
        ],
        schema_overrides={"answer": pl.String},
    ).rename({"units": "command_units"})


def batches_of(orders: list[dict]) -> list[tuple[int, int, int]]:
    """The batch, its size and the place in it of one player's `orders`."""
    found = policy.with_batches(order_rows(orders)).sort("decision_index")
    return found.select("batch_index", "batch_size", "in_batch").rows()


def test_clicks_in_a_factory_during_one_look_are_a_batch():
    look = policy.FACTORY_LOOK_FRAMES
    clicks = [
        {"frame": 100},
        {"frame": 105, "answer": "armck"},
        {"frame": 105 + look},  # each click is measured from the one before it
        {"frame": 106 + 2 * look},  # a frame too late
    ]
    assert batches_of(clicks) == [(0, 3, 0), (0, 3, 1), (0, 3, 2), (1, 1, 0)]


@pytest.mark.parametrize(
    "between",
    [
        {"units": [21]},
        {"kind": "job", "answer": "reclaim", "units": [1]},
        {"answer": None},  # takes units out of the queue
    ],
    ids=["another factory", "a builder", "a removal"],
)
def test_another_order_ends_the_look_at_a_factory(between):
    clicks = [{"frame": 100}, {"frame": 105} | between, {"frame": 110}]
    assert batches_of(clicks) == [(0, 1, 0), (1, 1, 0), (2, 1, 0)]


def test_a_removal_ends_the_look_at_a_factory_within_a_frame():
    clicks = [{"frame": 100}, {"frame": 100, "answer": None}, {"frame": 100}]
    assert batches_of(clicks) == [(0, 1, 0), (1, 1, 0), (2, 1, 0)]


def test_batches_follow_the_stream_whatever_the_order_of_the_rows():
    clicks = [{"frame": 100 + 5 * index} for index in range(40)]
    rows = order_rows(clicks).sample(fraction=1.0, shuffle=True, seed=1)
    found = policy.with_batches(rows)
    assert found["decision_index"].to_list() == rows["decision_index"].to_list()
    assert found["in_batch"].to_list() == found["decision_index"].to_list()
    assert found["batch_size"].unique().to_list() == [40]


def test_only_a_drag_batches_the_orders_of_a_builder():
    wind = {"kind": "structure", "answer": "armwin", "units": [1], "shift": True}
    drag = [wind | {"frame": 100}] * 3
    next_click = [wind | {"frame": 105}]
    jobs = [{"kind": "job", "answer": "repair", "units": [1], "frame": f} for f in (110, 115)]
    assert batches_of(drag + next_click + jobs) == [
        (0, 3, 0),
        (0, 3, 1),
        (0, 3, 2),
        (1, 1, 0),
        (2, 1, 0),
        (3, 1, 0),
    ]


def test_rows_have_the_decision_tables_keys(built):
    tmp_path, manifest = built
    rows = pl.read_parquet(tmp_path / "policy" / "train.parquet")
    context = pl.read_parquet(tmp_path / "context" / "train.parquet")
    assert_frame_equal(
        rows.select(policy.ROW_KEY), context.select(policy.ROW_KEY), check_exact=True
    )
    assert rows["answer"].to_list() == context["answer"].to_list()
    assert manifest["counts"]["decisions"] == {"train": rows.height, "validation": 0, "test": 0}


def test_places_spots_and_targets(built):
    tmp_path, _ = built
    rows = pl.read_parquet(tmp_path / "policy" / "train.parquet").filter(pl.col("player_slot") == 0)
    by_frame = {row["frame"]: row for row in rows.iter_rows(named=True)}
    first = rows.filter(pl.col("frame") == 0)
    assert first.select("place_x", "place_z", "facing", "shift").rows() == [
        (1000.0, 100.0, 0, False),
        (1100.0, 100.0, 1, True),
    ]
    # on spot 0; the second is 100 from it, too far for any spot
    assert first["spot"].to_list() == [0, None]
    assert first["spot_distance"].to_list() == pytest.approx([0.0, 100.0])
    # one batch of two orders, one queue
    assert first.select("batch_size", "in_batch", "queue_index").rows() == [(2, 0, 0), (2, 1, 0)]

    area = by_frame[90]
    assert (area["target_status"], area["area_radius"], area["place_x"]) == ("area", 200.0, 500.0)
    # an ally's extractor being built: assist, last seen in the snapshot of frame 90
    assist = by_frame[100]
    assert (assist["job"], assist["target_status"], assist["target_def"]) == (
        "assist",
        "ally",
        "armmex",
    )
    assert (assist["target_x"], assist["target_finished"]) == (1100.0, False)
    feature = by_frame[110]
    assert (feature["target_status"], feature["target_feature"]) == ("feature", FEATURE)
    assert (feature["target_x"], feature["feature_metal"]) == (600.0, 50.0)
    assert all(rows.filter(pl.col("kind") == "job")["target_resolved"])
    # the commander as of the snapshot of frame 90
    late = by_frame[121]
    assert (late["builder_x"], late["builder_z"], late["builder_place_age"]) == (400, 100, 30)
    assert by_frame[0]["builder_place_age"] == 0


def test_repeat_switches_go_to_every_selected_unit(built):
    tmp_path, _ = built
    found = pl.read_parquet(tmp_path / "policy" / "timelines" / policy.REPEATS / "train.parquet")
    assert found.schema == pl.Schema(policy.REPEAT_SCHEMA)
    assert found.rows() == [
        (7, 20, 65, 9, True),
        (7, 20, 75, 11, False),
        (7, 1, 75, 11, False),
    ]


def test_strategies(built):
    tmp_path, manifest = built
    strategies = pl.read_parquet(tmp_path / "policy" / "strategies.parquet")
    player = strategies.filter(pl.col("player_slot") == 0).row(0, named=True)
    assert player["opening"][:2] == ["mex", "mex"]
    assert player["factories"] == ["lab"]
    # the made-up game's state ends at frame 180, before minute 5
    assert player["counts_5"] is None
    roles = manifest["strategy"]["roles"]
    rows = pl.read_parquet(tmp_path / "policy" / "train.parquet")
    units = pl.read_parquet(tmp_path / "policy" / "timelines" / "units" / "train.parquet")
    counted = strategy.strategy_rows(rows, units, ["armlab"], roles)
    player = counted.filter(pl.col("player_slot") == 0).row(0, named=True)
    assert len(player["counts_5"]) == len(roles)
    # finished: the commander and the lab; the extractors were never finished or are gone
    assert player["counts_5"][roles.index("com")] == 1
    assert player["counts_5"][roles.index("lab")] == 1


def test_loader_rebuilds_the_entities_at_a_frame(built):
    tmp_path, _ = built
    dataset = PolicyDataset(tmp_path / "policy", "train")
    assert dataset.match_ids == [7]
    game = dataset.game(7)

    view = game.at(100, 0)
    units = {unit_id: index for index, unit_id in enumerate(view.units["unit_id"].tolist())}
    # own commander and lab, the ally's commander and extractor being built, and the enemy
    # commander in sight; not the enemy's extractor, which no one saw
    assert set(units) == {1, 2, 3, 10, 11, 20}
    commander = units[1]
    assert (view.units["x"][commander], view.units["place_age"][commander]) == (400, 10)
    assert view.units["health"][commander] == pytest.approx(0.9)
    assert view.units["task"][commander] == entities.WORK_TASKS.index("build")
    ally_mex = units[11]
    assert view.units["side"][ally_mex] == entities.ALLY
    assert view.units["build"][ally_mex] == pytest.approx(0.4)
    assert not view.units["finished"][ally_mex]
    assert view.units["side"][units[3]] == entities.ENEMY and view.units["in_sight"][units[3]]
    assert np.isnan(view.units["health"][units[20]])  # a finished structure
    # spot 0 has the team's extractor 10, spot 1 the enemy's unseen one
    assert view.spots["state"].tolist() == [entities.TAKEN_OWN, entities.FREE, entities.FREE]
    assert view.features["metal"].tolist() == [50.0]

    later = game.at(150, 0)
    ids = later.units["unit_id"].tolist()
    assert 3 not in ids  # out of sight since 140
    assert 10 not in ids  # destroyed at 150
    assert 11 in ids and later.units["side"][ids.index(11)] == entities.OWN  # given at 130
    assert later.features["metal"].tolist() == [30.0]  # 20 reclaimed by 140

    batch = pad([view, later], centres=[(400.0, 100.0), None], max_units=3)
    assert batch["units_x"].shape == (2, 3)
    assert batch["units_mask"].all()
    # the nearest units to the builder first
    assert batch["units_unit_id"][0].tolist()[0] == 1
    assert batch["spots_mask"].shape == (2, 3)
    assert batch["features_mask"].tolist() == [[True], [True]]
