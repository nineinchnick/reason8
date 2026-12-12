"""Only the earlier player's orders can tell the forecast what might happen next."""

from reason8.context.construction import CommandFrame, Constructor, PlayerCommand
from tools.forecast_moves import END, GAP, examples

COMMANDER = Constructor(1, 0, "commander")
GROUP = (Constructor(2, 0, "constructor"), Constructor(3, 0, "constructor"))


def event(frame, recipients, action="move", team=0):
    command, code = {"move": ("MOVE", 10), "place": ("BUILD", -3), "other": ("GUARD", 25)}[action]
    order = PlayerCommand(
        frame,
        command,
        code,
        tuple(unit.unit_id for unit in recipients),
        recipients,
        False,
        action,
        (50.0, 60.0) if action != "other" else None,
    )
    return CommandFrame(frame, team, team, (COMMANDER, *GROUP), (order,))


def test_same_inputs_before_switch_repeat_and_no_further_orders():
    prior = event(10, (COMMANDER,))
    switched = [prior, event(20, GROUP), event(30, GROUP, "place")]
    repeated = [prior, event(25, (COMMANDER,))]
    inputs, changed, built = next(examples(switched))
    assert changed and built
    assert next(examples(repeated)) == next(examples([prior])) == (inputs, False, False)


def test_another_team_cannot_interrupt_a_sequence_but_same_player_can():
    start = [event(10, (COMMANDER,)), event(20, GROUP)]
    build = event(40, GROUP, "place")
    assert next(examples([*start, event(30, (), "other", team=1), build]))[1:] == (True, True)
    assert next(examples([*start, event(30, (), "other"), build]))[1:] == (True, False)
    assert next(examples([*start, event(40, GROUP[:1], "place")]))[1:] == (True, False)


def test_horizon_boundaries_and_last_twenty_seconds():
    start = END - 2 * GAP - 1
    frames = [event(start, (COMMANDER,)), event(start + GAP, GROUP), event(END - 1, GROUP, "place")]
    result = list(examples(frames))
    assert len(result) == 1 and result[0][1:] == (True, True)
    assert next(examples([frames[0], event(start + GAP + 1, GROUP)]))[1:] == (False, False)
    assert next(examples([frames[0], frames[1], event(END, GROUP, "place")]))[1:] == (True, False)


def test_held_move_counts_once_without_revealing_the_later_updates():
    prior = event(10, (COMMANDER,))
    first, placement = event(20, GROUP), event(60, GROUP, "place")
    plain = list(examples([prior, first, placement]))
    held = list(examples([prior, first, event(26, GROUP), event(32, GROUP), placement]))
    assert held == plain
    assert held[0][1:] == (True, True)


def test_group_shift_or_other_order_breaks_a_run_but_another_team_does_not():
    from dataclasses import replace

    from reason8.context.construction import decision_frames

    first = event(10, GROUP)
    shifted = replace(first, frame=13, orders=(replace(first.orders[0], shift=True),))
    mixed = replace(first, frame=15, orders=event(15, (), "other").orders + shifted.orders)
    frames = [
        first,
        event(11, (), "other", team=1),
        event(12, GROUP),
        shifted,
        event(14, GROUP),
        mixed,
        event(16, GROUP),
        event(17, (COMMANDER,)),
        event(18, GROUP),
        event(19, (), "other"),
        event(20, GROUP),
        event(27, GROUP),
    ]
    assert [m.frame for m in decision_frames(frames)] == [
        10,
        11,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        27,
    ]
