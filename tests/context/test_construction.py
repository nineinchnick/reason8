"""Player commands stay separate from the work the engine does to carry them out."""

import polars as pl
import pytest

from reason8.context.construction import Constructor, command_frames, decision_frames
from reason8.replays.tables import INTERNAL, SHIFT

GAME = pl.DataFrame(
    {
        "teams": [[{"team": i, "ai": i == 2, "gaia": i == 3} for i in range(4)]],
        "unit_defs": [
            [
                {
                    "name": name,
                    "unit_def_id": code,
                    "can_move": True,
                    "static": static,
                    "build_options": options,
                }
                for name, code, static, options in (
                    ("commander", 1, False, [3]),
                    ("constructor", 2, False, [3]),
                    ("turret", 3, True, []),
                    ("factory", 4, True, [2]),
                    ("scout", 5, False, []),
                )
            ]
        ],
    }
)


def order(
    frame,
    seq,
    units,
    *,
    team=0,
    player=0,
    command="MOVE",
    options=0,
    via="COMMAND",
    inserted=False,
    params=(120.0, 0.0, 240.0),
):
    return (
        dict(
            replay="game",
            frame=frame,
            team=team,
            player=player,
            seq=seq,
            via=via,
            units=None,
            command=command,
            command_id={"BUILD": -3, "MOVE": 10, "GUARD": 25}[command],
            options=options,
            params=list(params),
            inserted=inserted,
        ),
        dict(replay="game", player=player, seq=seq - 1, units=units),
    )


def read(*orders, extra=(), end_frame=500):
    commands, selections = zip(*orders, strict=True)
    events = pl.DataFrame(
        [
            (0, "finished", 0, None, 1, "commander"),
            (5, "finished", 0, None, 2, "constructor"),
            (0, "finished", 0, None, 3, "factory"),
            (0, "finished", 0, None, 4, "scout"),
            *extra,
        ],
        schema=["frame", "kind", "team", "from_team", "unit_id", "unit_def"],
        orient="row",
    )
    return list(
        command_frames(
            pl.LazyFrame(commands),
            pl.LazyFrame(selections),
            events.lazy(),
            GAME,
            end_frame=end_frame,
        )
    )


def test_move_and_later_placement_are_distinct_even_with_intervening_orders():
    first, other, later = read(
        order(10, 2, [2, 1], params=(12.0, 9.0, 24.0, 100.0, 8.0, 200.0)),
        order(11, 4, [4]),
        order(87, 8, [1, 2], command="BUILD", options=SHIFT),
        order(87, 6, [2, 1], command="BUILD", params=(50.0, 0.0, 60.0)),
    )
    assert first.orders[0].action == "move"
    assert first.orders[0].target == (12.0, 24.0)
    assert first.orders[0].selection == (1, 2)
    assert other.orders[0].action == "other"
    assert other.orders[0].constructors == ()
    assert [o.constructors for o in later.orders] == [first.orders[0].constructors] * 2
    assert [(o.action, o.target, o.shift) for o in later.orders] == [
        ("place", (50.0, 60.0), False),
        ("place", (120.0, 240.0), True),
    ]


def test_use_previous_frame_for_completion_transfer_loss_and_reused_id():
    frames = read(
        order(5, 2, [2]),
        order(6, 4, [2]),
        order(7, 6, [2], team=1, player=1),
        order(8, 8, [2], team=1, player=1),
        order(9, 10, [2]),
        order(11, 12, [2]),
        extra=[
            (6, "given", 1, 0, 2, "constructor"),
            (7, "destroyed", 1, None, 2, "constructor"),
            (10, "finished", 0, None, 2, "constructor"),
        ],
    )
    assert [f.orders[0].action for f in frames] == [
        "other",
        "move",
        "move",
        "other",
        "other",
        "move",
    ]
    assert frames[1].orders[0].constructors == frames[2].orders[0].constructors
    assert frames[-1].orders[0].constructors != frames[1].orders[0].constructors
    assert frames[0].available == frames[4].available


def test_same_frame_transfers_keep_event_order_and_original_completion():
    before, during, after, other = read(
        order(0, 2, [1]),
        order(8, 4, [1, 2]),
        order(9, 6, [1, 2]),
        order(9, 8, [1], team=1, player=1),
        extra=[
            (8, "given", 1, 0, 1, "commander"),
            (8, "finished", 0, None, 7, "constructor"),
            (8, "given", 0, 1, 1, "commander"),
            (8, "given", 1, 0, 7, "constructor"),
            (8, "destroyed", 1, None, 7, "constructor"),
        ],
    )
    assert before.available == other.available == ()
    commander = Constructor(1, 0, "commander")
    builder = Constructor(2, 5, "constructor")
    assert during.available == (commander, builder)
    assert after.available == (builder, commander)
    assert after.orders[0].constructors == (commander, builder)


def test_giving_an_unfinished_unit_cannot_revive_a_previous_life():
    before, waiting, complete = read(
        order(8, 2, [2]),
        order(9, 4, [2], team=1, player=1),
        order(10, 6, [2], team=1, player=1),
        extra=[
            (8, "destroyed", 0, None, 2, "constructor"),
            (8, "created", 0, None, 2, "commander"),
            (8, "given", 1, 0, 2, "commander"),
            (9, "finished", 1, None, 2, "commander"),
        ],
    )
    assert before.orders[0].constructors == (Constructor(2, 5, "constructor"),)
    assert waiting.available == ()
    assert complete.available == (Constructor(2, 9, "commander"),)


def test_duplicate_transfer_cannot_change_when_a_constructor_joined_the_team():
    (frame,) = read(
        order(10, 2, [1, 2], team=1, player=1),
        extra=[
            (8, "given", 1, 0, 2, "constructor"),
            (8, "given", 1, 0, 1, "commander"),
            (8, "given", 1, 0, 2, "constructor"),
        ],
    )
    assert frame.available == (Constructor(2, 5, "constructor"), Constructor(1, 0, "commander"))


def test_repeated_finish_updates_the_identity_in_place_even_across_a_transfer():
    before, after = read(
        order(8, 2, [1]),
        order(9, 4, [1], team=1, player=1),
        extra=[
            (7, "finished", 0, None, 1, "commander"),
            (8, "given", 1, 0, 1, "commander"),
        ],
    )
    assert before.available == (Constructor(1, 7, "commander"), Constructor(2, 5, "constructor"))
    assert after.available == before.orders[0].constructors == (Constructor(1, 7, "commander"),)


@pytest.mark.parametrize(
    "units,kwargs",
    [
        ([1, 4], {}),
        ([3], {}),
        ([1], {"inserted": True}),
        ([1], {"options": INTERNAL}),
        ([1], {"command": "GUARD"}),
        ([1], {"params": (1.0,)}),
        ([1], {"params": (float("nan"), 0.0, 2.0)}),
        ([1], {"params": (None, 0.0, 2.0)}),
    ],
)
def test_no_move_label_for_mixed_groups_factories_edits_jobs_or_bad_sites(units, kwargs):
    (frame,) = read(order(8, 2, units, **kwargs))
    assert frame.orders[0].action == "other"
    assert frame.orders[0].target is None


def test_filter_widgets_shared_control_ai_and_commands_outside_window():
    frames = read(
        order(2, 2, [1], via="AICOMMAND"),
        order(3, 4, [1], team=2),
        order(4, 6, [1], team=3),
        order(5, 8, [1], team=1, player=1),
        order(6, 10, [1], team=1, player=2),
        order(8, 12, [1]),
        order(9, 14, [1], player=3),
        end_frame=9,
    )
    assert [(f.team, f.frame) for f in frames] == [(0, 8)]


def test_move_remains_an_answer_without_a_future_placement():
    move = order(20, 2, [2], options=SHIFT)
    (alone,) = read(move)
    followed, _ = read(move, order(30, 4, [2], command="BUILD"))
    assert alone == followed
    assert alone.orders[0].action == "move" and alone.orders[0].shift


def test_a_direct_build_does_not_invent_a_move_to_the_site():
    (frame,) = read(order(20, 2, [1], command="BUILD"))
    assert [command.action for command in frame.orders] == ["place"]


def test_unshifted_corrections_use_only_the_final_point_and_original_state():
    raw = read(
        order(1, 2, [1], params=(10.0, 0.0, 20.0)),
        order(7, 4, [1], params=(30.0, 0.0, 40.0)),
        order(13, 6, [1], params=(50.0, 0.0, 60.0)),
        order(20, 8, [1], params=(70.0, 0.0, 80.0)),
    )
    first, later = decision_frames(raw)
    assert first.frame == 1 and first.orders[0].seq == 2
    assert first.available == raw[0].available != raw[1].available
    assert first.orders[0].target == (50.0, 60.0)
    assert raw[0].orders[0].target == (10.0, 20.0)
    assert later == raw[-1]


def test_shift_keeps_each_waypoint_and_interrupts_replacement():
    raw = read(
        order(10, 2, [2]),
        order(11, 4, [2], options=SHIFT, params=(10.0, 0.0, 20.0)),
        order(11, 6, [2], options=SHIFT, params=(30.0, 0.0, 40.0)),
        order(12, 8, [2], options=SHIFT, params=(50.0, 0.0, 60.0)),
        order(13, 10, [2], params=(70.0, 0.0, 80.0)),
    )
    assert list(decision_frames(raw)) == raw


def test_a_same_frame_placement_stays_after_a_move_correction():
    raw = read(
        order(10, 2, [1]),
        order(10, 4, [1], params=(3.0, 0.0, 5.0)),
        order(11, 6, [1], params=(7.0, 0.0, 9.0)),
        order(11, 8, [1], command="BUILD"),
        order(12, 10, [1]),
    )
    a, b, c = decision_frames(raw)
    assert [o.target for o in a.orders] == [(7.0, 9.0)]
    assert [o.action for o in b.orders] == ["place"]
    assert c == raw[-1]
