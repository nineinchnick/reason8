"""Tests for the factory orders' targets: how many units an order queued, and repeat."""

import polars as pl

from reason8.policy import factory_queue

KEYS = ["match_id", "player_slot", "decision_index"]


def _orders(rows):
    columns = [
        "decision_index",
        "frame",
        "kind",
        "answer",
        "unit",
        "count",
        "builder_id",
        "batch_index",
    ]
    return pl.DataFrame(
        [dict(zip(columns, row, strict=True)) for row in rows],
        schema={
            "decision_index": pl.Int32,
            "frame": pl.Int32,
            "kind": pl.String,
            "answer": pl.String,
            "unit": pl.String,
            "count": pl.Int32,
            "builder_id": pl.Int32,
            "batch_index": pl.Int32,
        },
    ).with_columns(pl.lit(1, pl.Int64).alias("match_id"), pl.lit(0, pl.Int32).alias("player_slot"))


ORDERS = _orders(
    [
        # a click of one tick and a shift-click in the same frame, a quick click after
        # them, and five taken off at once again: the step queued 2
        (0, 100, "factory", "armpw", "armpw", 1, 7, 0),
        (1, 100, "factory", "armpw", "armpw", 5, 7, 0),
        (2, 104, "factory", "armpw", "armpw", 1, 7, 1),
        (3, 130, "factory", None, "armpw", -5, 7, 2),
        # a ctrl-click, taken off much later: not a correction of the click
        (4, 200, "factory", "armrock", "armrock", 20, 7, 3),
        (5, 900, "factory", None, "armrock", -20, 7, 4),
        # a structure of a construction unit: no factory targets
        (6, 1000, "structure", "armsolar", "armsolar", 1, 3, 5),
        # the same factory id in a later life
        (7, 6000, "factory", "armpw", "armpw", 1, 7, 6),
    ]
)


def test_quantity_buckets():
    units = [0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 49, 50, 100, 300]
    found = factory_queue.quantity_bucket(units).tolist()
    assert found == [-1, 0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7]
    assert len(factory_queue.UNITS) == len(factory_queue.BOUNDS)
    for bound, units_played in zip(factory_queue.BOUNDS, factory_queue.UNITS, strict=True):
        assert factory_queue.quantity_bucket([units_played]).item() == (
            factory_queue.BOUNDS.index(bound)
        )


def test_steps_start_at_a_new_answer_or_after_a_pause():
    starts = factory_queue.step_starts(ORDERS)
    assert starts["decision_index"].to_list() == [0, 4, 6, 7]
    assert starts["step_idx"].to_list() == [0, 1, 2, 3]


def test_a_step_counts_each_unit_once_over_its_orders():
    found = factory_queue.order_quantities(ORDERS, factory_queue.step_starts(ORDERS))
    units = dict(zip(found["decision_index"].to_list(), found["units"].to_list(), strict=True))
    # the first order its own unit, the batch's last its five, the later click's one, less
    # the five taken off
    assert units == {0: 1, 1: 1, 4: 20, 7: 1}


def test_repeat_is_the_factorys_setting_just_after_the_order_in_its_life():
    repeats = pl.DataFrame(
        {"match_id": [1, 1], "frame": [260, 300], "unit_id": [7, 9], "on": [True, False]},
        schema={"match_id": pl.Int64, "frame": pl.Int32, "unit_id": pl.Int32, "on": pl.Boolean},
    )
    lives = pl.DataFrame(
        {"match_id": [1, 1, 1], "unit_id": [7, 7, 3], "from_frame": [0, 5000, 0]},
        schema={"match_id": pl.Int64, "unit_id": pl.Int32, "from_frame": pl.Int32},
    )
    found = factory_queue.order_repeats(ORDERS, repeats, lives)
    on = dict(zip(found["decision_index"].to_list(), found["repeat"].to_list(), strict=True))
    # switched on 160 frames after the first step: too late for it, in time for the second
    assert on[0] is False and on[1] is False
    assert on[4] is True
    assert on[7] is False  # a new life of the id starts off
    assert 6 not in on


def test_only_factory_orders_have_targets():
    repeats = pl.DataFrame(
        schema={"match_id": pl.Int64, "frame": pl.Int32, "unit_id": pl.Int32, "on": pl.Boolean}
    )
    lives = pl.DataFrame(
        {"match_id": [1], "unit_id": [7], "from_frame": [0]},
        schema={"match_id": pl.Int64, "unit_id": pl.Int32, "from_frame": pl.Int32},
    )
    found = factory_queue.with_targets(
        ORDERS, factory_queue.step_starts(ORDERS), repeats, lives
    ).sort("decision_index")
    assert found["quantity"].to_list() == [0, 0, -1, -1, 6, -1, -1, 0]
    assert found["repeat"].to_list() == [0, 0, -1, -1, 0, -1, -1, 0]
    assert found.height == ORDERS.height
