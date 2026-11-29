"""Tests for `reason8 bot export-factory-counts` (no game or dataset needed)."""

import polars as pl

from reason8.bot import factory_counts

KINDS = pl.DataFrame(
    {
        "unit": ["armpw", "armck", "armflea"],
        "kind": ["fighter", "builder", "scout"],
        "domain": ["land", "land", "land"],
    }
)


def test_attribute_gives_each_unit_to_the_row_that_queued_it():
    orders = pl.DataFrame(
        {
            "replay": ["g"] * 6,
            "split": ["train"] * 6,
            "builder_id": [7, 7, 7, 7, 7, 8],
            "unit": ["armpw", "armpw", "armpw", "armpw", "armck", "armpw"],
            # a shift-click, a burst of two clicks, a removal of one, an armck; factory 8
            "count": [5, 1, 1, -1, 1, 1],
            "frame": [100, 110, 111, 120, 200, 5000],
            "repeat": [False] * 6,
        }
    )
    created = pl.DataFrame(
        {
            "replay": ["g"] * 9,
            "frame": [150, 300, 400, 500, 600, 700, 800, 250, 9000],
            "unit": ["armpw"] * 7 + ["armck", "armpw"],
            "builder": [7] * 8 + [8],
        }
    )
    rows, unattributed = factory_counts.attribute(orders, created)
    # the five of the shift-click first, then the burst's first click (its second was
    # removed); the seventh Peewee had nothing queued: a factory on repeat
    assert rows["made"].to_list() == [5, 1, 0, 1, 1]
    assert rows["end"].to_list() == [9000] * 5
    assert unattributed["frame"].to_list() == [800]


def test_a_factory_that_is_gone_takes_its_queue_with_it():
    orders = pl.DataFrame(
        {
            "replay": ["g"],
            "split": ["train"],
            "builder_id": [7],
            "unit": ["armpw"],
            "count": [5],
            "frame": [100],
            "repeat": [False],
        }
    )
    created = pl.DataFrame(
        {"replay": ["g"] * 2, "frame": [150, 900], "unit": ["armpw"] * 2, "builder": [7, 7]}
    )
    # factory 7 dies at 500; at 900 a new factory got its id and starts a Peewee
    gone = pl.DataFrame({"replay": ["g"], "frame": [500], "builder": [7]})
    rows, unattributed = factory_counts.attribute(orders, created, gone)
    assert rows["made"].to_list() == [1]
    assert unattributed["frame"].to_list() == [900]


def test_units_per_order_falls_back_to_the_class():
    rows = 300
    made = pl.DataFrame(
        {
            "replay": ["g"] * (rows + 3),
            "split": ["train"] * (rows + 3),
            "builder_id": [1] * (rows + 3),
            "unit": ["armpw"] * rows + ["armflea"] * 3,
            "count": [5] * rows + [20] * 3,
            "frame": [30 * 60] * rows + [30 * 60] * 3,
            "end": [30 * 1200] * (rows + 3),
            "made": [4] * rows + [20] * 3,
        }
    )
    table = factory_counts.units_per_order(made, KINDS)
    # Peewees have their own mean in the first phase; the other phases have no orders: 1
    assert table["armpw"] == [4.0, 1.0, 1.0, 1.0]
    # three Fleas are too few for their own mean or their class's: the phase's
    assert table["armflea"][0] == round((rows * 4 + 3 * 20) / (rows + 3), 2)


def test_held_out_check_draws_the_table_for_the_players_rows():
    rows = pl.DataFrame(
        {
            "replay": ["g", "g", "h"],
            "split": ["test", "test", "train"],
            "unit": ["armpw", "armck", "armpw"],
            "frame": [300, 300, 300],
            "made": [4, 1, 9],
            "repeat": [False, False, False],
        }
    )
    unattributed = pl.DataFrame({"replay": ["g"], "frame": [400], "unit": ["armflea"]})
    table = {"armpw": [3.0, 3.0, 3.0, 3.0], "armck": [1.0, 1.0, 1.0, 1.0]}
    check = factory_counts.held_out_check(rows, unattributed, KINDS, table)
    assert check["made_by_players"] == {"builder": 0.167, "fighter": 0.667, "scout": 0.167}
    assert check["predicted"] == {"builder": 0.25, "fighter": 0.75, "scout": 0.0}
    assert check["units_of_no_row"] == 0.167 and check["rows"] == 2


def test_counts_text():
    text = factory_counts.counts_text(
        {"phases_until_seconds": [300, 600], "units_per_order": {"armpw": [2.0, 6.04]}}
    )
    assert text.splitlines()[2:] == ["phases 300 600", "armpw 2.0 6.04"]
