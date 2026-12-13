"""What can be seen at the frame before a MOVE, including unfinished units."""

import json

import numpy as np
import polars as pl
import pytest

from reason8.army.orders import FORMAT
from tools import army_visibility


@pytest.fixture
def maps(tmp_path, monkeypatch):
    monkeypatch.setenv("REASON8_DATA_DIR", str(tmp_path))
    orders = tmp_path / "orders"
    policy = tmp_path / "datasets" / "policy"
    (orders / "train").mkdir(parents=True)
    policy.mkdir(parents=True)
    source = {"name": "policy", "built_at": "same build"}
    (policy / "manifest.json").write_text(json.dumps(source))
    (orders / "manifest.json").write_text(json.dumps({"format": FORMAT, "policy_table": source}))
    pl.DataFrame({"match_id": [1], "split": ["train"]}).write_parquet(orders / "games.parquet")
    pl.DataFrame(
        {"team": [0, 1, 2], "ally_team": [0, 0, 1], "map_x": 320, "map_z": 640, "match_id": 1}
    ).write_parquet(orders / "teams.parquet")

    def build(steps, units, positions, sight):
        def rows(values, columns):
            return pl.DataFrame(values, schema=columns.split(), orient="row")

        packets = rows(steps, "player_slot step_frame").with_columns(
            match_id=1, command=pl.lit("MOVE")
        )
        packets.write_parquet(orders / "train" / "1.parquet")
        timelines = {
            "units": rows(units, "unit_id team from_frame until_frame moves x z").with_columns(
                unit_def=pl.lit("unit"), finished_frame=pl.lit(None, pl.Int32)
            ),
            "positions": rows(positions, "unit_id frame x z"),
            "sight": rows(sight, "unit_id ally_team sense from_frame until_frame"),
        }
        for name, table in timelines.items():
            folder = policy / "timelines" / name
            folder.mkdir(parents=True)
            table.with_columns(match_id=1).write_parquet(folder / "train.parquet")

        army_visibility.build(orders, tmp_path / "maps")
        with np.load(tmp_path / "maps" / "1.npz") as archive:
            grid = archive["grid"]
            assert grid.dtype == np.uint8 and grid.shape == (len(steps), 6, 32, 32)
            assert list(zip(archive["player_slot"], archive["frame"], strict=True)) == sorted(steps)
            return grid

    return build


def test_sight_needs_a_fresh_sample_for_mobiles_but_only_a_site_for_structures(maps):
    grid = maps(
        steps=[(0, frame) for frame in range(10, 15)],
        units=[(1, 2, 0, None, True, 0, 0), (2, 2, 0, None, False, 320, -1)],
        positions=[(1, 8, 10, 20), (1, 11, 39, 81), (1, 12, 50, 60)],
        sight=[
            (1, 0, "radar", 0, None),
            (1, 0, "los", 7, 9),
            (1, 0, "los", 10, 13),
            (2, 0, "los", 10, 13),
        ],
    )
    expected = np.zeros_like(grid)
    expected[1:4, 5, 0, 31] = 1
    expected[2, 4, 4, 3] = 1
    expected[3, 4, 3, 5] = 1
    np.testing.assert_array_equal(grid, expected)


def test_same_frame_views_follow_ownership_and_reset_samples_at_transfer(maps):
    grid = maps(
        steps=[(1, 11), (0, 11), (1, 10), (0, 10), (0, 12), (0, 13)],
        units=[
            (1, 0, 0, 10, True, 0, 0),
            (1, 1, 10, 11, True, 50, 60),
            (1, 2, 11, None, True, 70, 80),
            *[(unit, 1, 0, None, False, -1, 640) for unit in range(2, 258)],
        ],
        positions=[(1, 9, 20, 20), (1, 12, 90, 100)],
        sight=[(1, 0, "los", 0, None)],
    )
    expected = np.zeros_like(grid)
    expected[:4, 3, 31, 0] = 255
    expected[4:, 1, 31, 0] = 255
    expected[0, 0, 1, 2] = expected[4, 2, 1, 2] = 1
    expected[1, 2, 3, 5] = expected[5, 0, 3, 5] = 1
    # The uninterrupted sight line cannot carry a sample into the enemy life.
    expected[3, 4, 5, 9] = 1
    np.testing.assert_array_equal(grid, expected)


def test_first_move_frames_include_ambiguous_orders_and_exclude_held_updates():
    packets = pl.DataFrame(
        {
            "match_id": 1,
            "player_slot": 0,
            "frame": [0, 1, 2, 4, 5, 35999, 36000],
            "step_frame": [0, 1, 1, 4, 5, 35999, 36000],
            "command": ["MOVE"] * 4 + ["STOP", "MOVE", "MOVE"],
            "params": [[0.0] * 6] * 7,
            "selection_size": 2,
        }
    )
    assert army_visibility.moments(packets)["state_frame"].to_list() == [0, 3, 35998]
