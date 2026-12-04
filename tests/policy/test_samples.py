"""Tests for the samples of the neural policy: places as anchors and cells, order kinds."""

import numpy as np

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
