"""Tests for the samples of the neural policy: places as anchors and cells, order kinds."""

import numpy as np
import polars as pl

from reason8.context.entities import BUILD_SCHEMA
from reason8.context.table import state_stem
from reason8.headless import tables
from reason8.policy import samples


def test_a_place_is_labelled_with_its_nearest_anchor_and_cell():
    anchors_x = np.array([0.0, 1000.0, 300.0])
    anchors_z = np.array([0.0, 0.0, 300.0])
    valid = np.array([True, True, True])
    anchor, cell = samples.place_label((310.0, 250.0), anchors_x, anchors_z, valid)
    assert anchor == 2
    offset_x, offset_z = samples.cell_centre(np.array(cell))
    assert abs(anchors_x[anchor] + offset_x - 310.0) <= samples.CELL / 2
    assert abs(anchors_z[anchor] + offset_z - 250.0) <= samples.CELL / 2


def test_a_place_out_of_every_grid_has_no_label():
    far = samples.HALF_GRID + 1.0
    found = samples.place_label((far, 0.0), np.array([0.0]), np.array([0.0]), np.array([True]))
    assert found == (-1, -1)
    hidden = samples.place_label((10.0, 0.0), np.array([0.0]), np.array([0.0]), np.array([False]))
    assert hidden == (-1, -1)


def test_cells_cover_the_grid_around_the_anchor():
    cells = np.arange(samples.GRID * samples.GRID)
    offset_x, offset_z = samples.cell_centre(cells)
    assert offset_x.min() == -samples.HALF_GRID + samples.CELL / 2
    assert offset_z.max() == samples.HALF_GRID - samples.CELL / 2
    for cell in (0, 37, cells[-1]):
        x, z = samples.cell_centre(np.array(cell))
        assert samples.place_label((x, z), np.zeros(1), np.zeros(1), np.ones(1, bool)) == (0, cell)


def test_order_kinds():
    extractors = {"armmex"}
    job = {
        "kind": "job",
        "answer": "assist",
        "job": "assist",
        "job_command": "REPAIR",
        "job_target": "unit",
        "target_resolved": True,
        "target_feature": None,
    }
    assert samples.order_kind(job, extractors) == samples.ASSIST_BUILD
    assert samples.order_kind(job | {"job_command": "GUARD"}, extractors) == samples.GUARD
    reclaim = job | {"job": "reclaim", "job_command": "RECLAIM", "target_feature": 5}
    assert samples.order_kind(reclaim, extractors) == samples.RECLAIM_FEATURE
    assert samples.order_kind(job | {"job_target": "area"}, extractors) == samples.AREA_JOB
    assert samples.order_kind(job | {"target_resolved": False}, extractors) == (
        samples.UNRESOLVED_JOB
    )
    structure = {"kind": "structure", "answer": "armmex"}
    assert samples.order_kind(structure, extractors) == samples.EXTRACTOR
    assert samples.order_kind(structure | {"answer": "armsolar"}, extractors) == samples.STRUCTURE
    assert samples.order_kind({"kind": "factory", "answer": "armpw"}, extractors) == (
        samples.FACTORY
    )


def test_a_chunk_is_there_whole_or_not_at_all(tmp_path):
    out = tmp_path / "train" / "part-0000"
    # what a machine going down left: the folder of a chunk half written
    left = out.with_name(out.name + samples.WRITING)
    left.mkdir(parents=True)
    (left / f"{samples.LAST_ARRAY}.npy").write_bytes(b"")
    assert not samples.complete(left)
    assert not samples.complete(out)

    samples.write_part(out, {samples.LAST_ARRAY: np.arange(3)}, {"note": "three\n"})

    assert samples.complete(out)
    assert not left.exists()
    assert np.load(out / f"{samples.LAST_ARRAY}.npy").tolist() == [0, 1, 2]
    assert (out / "note").read_text() == "three\n"
    # written again, it replaces what was there
    samples.write_part(out, {samples.LAST_ARRAY: np.arange(2)})
    assert sorted(path.name for path in out.iterdir()) == [f"{samples.LAST_ARRAY}.npy"]


def test_builds_are_the_structures_snapshots_seen_with_health(tmp_path):
    replay = "2026-11-01_10-00-00-000_map_engine"
    policy, states = tmp_path / "policy", tmp_path / "states"
    (policy / "timelines" / "units").mkdir(parents=True)
    pl.DataFrame({"match_id": [7, 8], "replay": [replay, "another"]}).write_parquet(
        policy / "games.parquet"
    )
    # unit 1 is a structure, unit 2 moves, unit 3 is a structure of another game
    pl.DataFrame(
        {"match_id": [7, 7, 8], "unit_id": [1, 2, 3], "moves": [False, True, False]}
    ).write_parquet(policy / "timelines" / "units" / "validation.parquet")
    path = tables.table_path(state_stem(states, replay), "units")
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        {
            "unit_id": [1, 1, 1, 2, 3],
            "frame": [150, 300, 450, 150, 150],
            "health_pct": [10, None, 30, 50, 60],
            "build_pct": [5, 50, None, 20, 70],
        }
    ).write_parquet(path)
    found = samples.game_builds(policy, states, "validation", [7])
    assert found.schema == pl.Schema(BUILD_SCHEMA)
    # the reading without health is of a radar contact; a missing percentage counts as 0
    assert found.rows() == [(7, 1, 150, 5), (7, 1, 450, 0)]


def test_a_samples_orders_are_its_batch_from_its_step_on():
    def order(slot, batch, place):
        return {"player_slot": slot, "batch_index": batch, "in_batch": place}

    rows = [order(0, 0, 0), order(0, 0, 1), order(0, 0, 2), order(0, 1, 0), order(1, 1, 1)]
    assert list(samples.batch_rows(rows, 0)) == [0, 1, 2]
    assert list(samples.batch_rows(rows, 1)) == [1, 2]
    assert list(samples.batch_rows(rows, 3)) == [3]  # the next player's batch is not its
    assert list(samples.batch_rows(rows, 4)) == [4]
    long = [order(0, 0, place) for place in range(samples.SEQUENCE + 3)]
    assert list(samples.batch_rows(long, 2)) == list(range(2, 2 + samples.SEQUENCE))


def test_a_factory_samples_orders_are_its_visits_steps_from_it_on():
    def order(batch, place, size, visit=None):
        return {
            "batch_index": batch,
            "in_batch": place,
            "batch_size": size,
            "visit": visit,
            "player_slot": 0,
        }

    # a builder's batch of three, then a visit of three steps with a builder's order between
    rows = [
        order(0, 0, 3),
        order(0, 1, 3),
        order(0, 2, 3),
        order(1, 0, 1, 5),
        order(2, 0, 1),
        order(3, 0, 1, 5),
        order(4, 0, 1, 5),
    ]
    visits = samples.rows_of_visits(rows)
    assert visits == {5: [3, 5, 6]}
    assert samples.sample_batch(rows, 0, visits) == ([0, 1, 2], 2)
    assert samples.sample_batch(rows, 1, visits) == ([1, 2], 2)
    # the visit's steps are one batch, whatever the player did between them
    assert samples.sample_batch(rows, 3, visits) == ([3, 5, 6], 6)
    assert samples.sample_batch(rows, 5, visits) == ([5, 6], 6)
    long = [order(place, 0, 1, 9) for place in range(samples.SEQUENCE + 2)]
    batch, last = samples.sample_batch(long, 0, samples.rows_of_visits(long))
    assert len(batch) == samples.SEQUENCE and last not in batch  # it goes on past the sample


def test_a_visits_steps_that_queue_units_share_its_id():
    from reason8.policy import factory_visits

    def row(decision, frame, answer, count, builder=7, kind="factory"):
        return {
            "match_id": 1,
            "player_slot": 0,
            "decision_index": decision,
            "frame": frame,
            "answer": answer,
            "count": count,
            "builder_id": builder,
            "kind": kind,
        }

    orders = pl.DataFrame(
        [
            row(0, 100, "armpw", 1),
            row(1, 102, "armpw", 1),  # a quick click of the same step
            row(2, 200, "armrock", 5),
            row(3, 250, "armck", 1, builder=3, kind="structure"),
            row(4, 900, "armpw", 1),  # a visit of its own: 10 s after the last touch
        ]
    )
    snapshot = factory_visits.Snapshot([], False, -1.0)
    moments = {
        1: factory_visits.GameMoments(
            [
                factory_visits.Visit(1, 7, 0, 100, 200, snapshot, True, (0, 0)),
                factory_visits.Visit(1, 7, 0, 900, 900, snapshot, True, (0, 4)),
            ],
            [],
            {},
        )
    }
    found = samples.with_visits(orders, moments).sort("decision_index")["visit"].to_list()
    assert found[0] == found[2] and found[0] is not None
    assert found[1] is None and found[3] is None
    assert found[4] is not None and found[4] != found[0]
