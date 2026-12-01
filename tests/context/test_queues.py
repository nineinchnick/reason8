"""Tests for the comparison of orders with units' queues (`reason8.context.queues`)."""

import polars as pl

from reason8.context import queues

ORDER = pl.Struct({"command": pl.Int32, "params": pl.List(pl.Int32)})


def test_took_finds_the_first_queue_change_that_adds_the_command():
    lines = pl.DataFrame(
        {
            "unit_id": [5, 5, 6, 7],
            "frame": [101, 400, 100, 101],
            "orders": [
                [{"command": -30, "params": [1]}],
                [{"command": 40, "params": [2]}],
                [{"command": 40, "params": [3]}],
                [{"command": 90, "params": [4]}],
            ],
        },
        schema={"unit_id": pl.Int32, "frame": pl.Int32, "orders": pl.List(ORDER)},
    )
    changes = queues.queue_changes(lines)
    orders = pl.DataFrame(
        {"unit": [5, 5, 6, 7], "frame": [100, 100, 100, 100], "command_id": [-30, 40, -30, 40]}
    ).with_columns(pl.col("frame").alias("until"))
    found = queues.took(orders, "unit", "until", changes).sort("unit", "command_id")
    # unit 5 took the build order at once and the repair 300 frames later; unit 6's
    # queue changed to another order, unit 7's too
    assert found.select("unit", "command_id", "in_queue", "changed").rows() == [
        (5, -30, True, True),
        (5, 40, False, True),
        (6, -30, False, True),
        (7, 40, False, True),
    ]
    missed = found.filter(~pl.col("in_queue")).sort("unit")
    assert queues.took_later(missed, "unit", changes).to_list() == [True, False, False]
