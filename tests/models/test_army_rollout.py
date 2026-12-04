"""Tests for the measures of the army model's rollout (`reason8.army.rollout`)."""

import pytest

from reason8.army import rollout, samples


def test_an_answer_of_another_kind_soon_after_the_last_turns_a_unit():
    turns = rollout.Turns()
    second = samples.SECOND
    assert turns.add((0, 7), samples.SEND, 100) == {"again": False, "turned": False}
    # the same kind again is no turn
    assert turns.add((0, 7), samples.SEND, 100 + 3 * second) == {"again": True, "turned": False}
    assert turns.add((0, 7), samples.PULL_BACK, 100 + 5 * second) == {
        "again": True,
        "turned": True,
    }
    # too long after the last one, and another unit, start anew
    late = 100 + 5 * second + rollout.FLIP_WITHIN + 1
    assert turns.add((0, 7), samples.SEND, late) == {"again": False, "turned": False}
    assert turns.add((0, 8), samples.PULL_BACK, late) == {"again": False, "turned": False}


def _row(who, match_id, passed=False, again=False, turned=False):
    return {
        "match_id": match_id,
        "player_slot": 0,
        "who": who,
        "passed": passed,
        "again": again,
        "turned": turned,
    }


def test_steadiness_counts_silent_moments_and_turned_unit_orders():
    rows = [
        # four moments: the model answered one, the player two
        _row("moment", 1, passed=True, again=True),
        _row("moment", 1, again=True),
        _row("moment", 2),
        _row("moment", 2),
        # the model's unit orders: two of four to a unit answered just before, one a turn
        _row("model", 1, again=True, turned=True),
        _row("model", 1, again=True),
        _row("model", 2),
        _row("model", 2),
        _row("player", 1, again=True, turned=True),
        _row("player", 2),
    ]
    model = rollout.steadiness(rows, "model", rounds=20)
    assert model["moments"] == 4 and model["unit orders"] == 4
    assert model["moments without an answer"][0] == pytest.approx(0.75)
    assert model["to a unit answered within 7 s"][0] == pytest.approx(0.5)
    assert model["turning it to another kind within 7 s"][0] == pytest.approx(0.25)
    player = rollout.steadiness(rows, "player", rounds=20)
    assert player["moments without an answer"][0] == pytest.approx(0.5)
    assert player["turning it to another kind within 7 s"][0] == pytest.approx(0.5)
    assert rollout.steadiness([], "model") == {}
