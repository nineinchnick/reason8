import numpy as np
import polars as pl

from reason8.bot import control_inputs, events


def test_same_values_within_tolerance():
    assert control_inputs.same(1000.0, 1000.1)
    assert not control_inputs.same(1000.0, 1000.2)
    assert control_inputs.same(0.0, 0.0005)
    assert not control_inputs.same(0.0, 0.002)
    assert control_inputs.same(float("nan"), float("nan"))
    assert not control_inputs.same(float("nan"), 0.0)


def test_compare_rows_counts_moments_and_inputs():
    names = ("start", "moved")
    found = control_inputs.compare_rows(
        [
            (6, [0.1, 1.0], np.array([0.1, 1.0])),
            (12, [0.2, 1.0], np.array([0.2, 0.0])),
            (18, [0.3, 0.0], None),
        ],
        names,
    )
    assert found == {
        "compared": 2,
        "mismatches": 1,
        "by_input": {"moved": 1},
        "examples": [{"frame": 12, "logged_built": {"moved": (1.0, 0.0)}}],
        "not_built": 1,
    }


def move_inputs(frame, candidates, sums, missing, rows):
    return events.make(
        "control_move_inputs",
        frame,
        team=0,
        candidates=candidates,
        sums=sums,
        missing=missing,
        rows=rows,
    )


def test_compare_selection_checks_candidates_sums_and_rows():
    built = pl.DataFrame({"unit_id": [4, 7], "a": [1.0, 2.0], "b": [None, 5.0]})
    logged = move_inputs(30, [4, 7], [3.0, 5.0], [0, 1], [{"unit": 7, "row": [2.0, 5.0]}])
    wrong = move_inputs(36, [4], [3.0, 6.0], [0, 0], [{"unit": 4, "row": [1.0, 0.0]}])
    found = control_inputs.compare_selection(
        [
            (30, logged, built, "move"),
            (36, wrong, built, "move"),
            (42, logged, built, "fight"),
            (48, logged, built.clear(), "move"),
        ],
        ("a", "b"),
    )
    assert found["compared"] == 2
    assert found["fights"] == 1
    assert found["not_built"] == 1
    assert found["mismatches"] == 1
    assert found["by_input"] == {"candidates": 1, "sum:b": 1, "missing:b": 1, "b": 1}


def test_compare_destination_reads_the_grid_cells():
    features = np.zeros((1, len(control_inputs.DESTINATION_FEATURES)), np.float32)
    group = np.arange(len(control_inputs.GROUP), dtype=np.float32)
    grid = np.zeros((11, 32, 32), np.uint8)
    grid[6, 2, 3] = 2
    logged = events.make(
        "control_move_inputs",
        30,
        team=0,
        group=group.tolist(),
        features=features.ravel().tolist(),
        grid=[[6, 2, 3, 2]],
    )
    found = control_inputs.compare_destination_moments([(30, logged, group, features, grid)])
    assert found["compared"] == 1 and found["mismatches"] == 0
    moved = grid.copy()
    moved[6, 2, 3], moved[6, 2, 4] = 0, 2
    found = control_inputs.compare_destination_moments([(30, logged, group, features, moved)])
    assert found["by_input"] == {"grid:6": 1}
