"""Tests for when players come back to a busy factory, and what they do there."""

from reason8.policy import factory_visits as visits

ORDER, REPEAT, CREATED, GONE = 0, 1, 2, 3


def _play(events, end=3000):
    return visits.play_back(1, 7, events, end)


def test_a_visit_after_a_pause_takes_units_off_and_polls_fill_the_busy_time():
    found, polls, touched = _play(
        [
            (100, ORDER, "armpw", 5, 0, 1),
            (400, CREATED, "armpw", 0, -1, -1),
            (700, CREATED, "armpw", 0, -1, -1),
            (1000, ORDER, "armpw", -2, 0, 2),  # back after 30 s: two of the three off
            (1200, CREATED, "armpw", 0, -1, -1),  # the last one: the factory is idle
        ]
    )
    assert [(visit.start, visit.adds, visit.first_add) for visit in found] == [
        (100, True, (0, 1)),
        (1000, False, None),
    ]
    back = found[1]
    assert back.before.slots == [("armpw", 3)] and back.before.since == 30.0
    assert back.removed == {"armpw": 2}
    # two of the three taken off: some, of the bucket of 2
    assert visits.remove_classes(back.before, back.removed)[:2] == [2, visits.NONE]
    # every 10 s after the last order while busy; none once the queue is empty
    assert [(poll.frame, poll.before.since, poll.before.slots) for poll in polls] == [
        (400, 10.0, [("armpw", 4)]),
        (700, 20.0, [("armpw", 3)]),
    ]
    assert touched[(0, 1)].slots == [] and touched[(0, 2)].slots == [("armpw", 3)]


def test_units_queued_and_taken_off_in_one_visit_are_a_corrected_click():
    found, _, _ = _play(
        [
            (100, ORDER, "armpw", 1, 0, 1),
            (500, ORDER, "corak", 20, 0, 2),
            (520, ORDER, "corak", -20, 0, 3),
            (530, ORDER, "armpw", -1, 0, 4),  # one off what was there before
        ]
    )
    assert found[1].removed == {"armpw": 1}
    assert visits.remove_classes(found[1].before, found[1].removed)[0] == visits.REMOVE_ALL


def test_a_factory_on_repeat_keeps_its_queue_and_a_new_life_starts_empty():
    found, polls, _ = _play(
        [
            (100, ORDER, "armpw", 1, 0, 1),
            (110, REPEAT, None, 1, -1, -1),  # sent to the selection: the owner's
            (130, ORDER, "armrock", 1, 0, 2),
            (500, CREATED, "armpw", 0, -1, -1),
            (900, CREATED, "armrock", 0, -1, -1),
            (1300, GONE, None, 0, -1, -1),
            (1500, ORDER, "armflea", 1, 2, 3),
        ],
        end=1600,
    )
    assert len(found) == 2 and found[0].player_slot == 0 and found[0].repeat_after
    # the units built go to the back: the queue keeps both types, rotated
    assert [poll.before.slots for poll in polls if poll.frame < 1300][-1] == [
        ("armpw", 1),
        ("armrock", 1),
    ]
    assert all(poll.before.repeat for poll in polls if poll.frame < 1300)
    # destroyed: no polls after it, and the next owner's first visit finds it empty
    assert not any(1300 <= poll.frame < 1500 for poll in polls)
    assert found[1].before.slots == [] and not found[1].before.repeat
    assert found[1].before.since == -1.0 and not found[1].before.busy


def test_a_visit_that_only_switches_repeat_off_says_so():
    found, _, _ = _play(
        [
            (100, ORDER, "armpw", 5, 0, 1),
            (110, REPEAT, None, 1, -1, -1),
            (400, CREATED, "armpw", 0, -1, -1),
            (2000, REPEAT, None, 0, -1, -1),  # back after a minute: repeat off, nothing else
        ]
    )
    back = found[1]
    assert back.before.busy and back.before.repeat and not back.adds
    assert not back.repeat_after and not back.removed


def test_a_visit_stands_for_the_poll_whose_window_it_falls_in():
    assert visits.on_grid(30.0) == 30.0
    assert visits.on_grid(31.5) == 40.0
    assert visits.on_grid(-1.0) == -1.0


def test_one_poll_in_ten_is_kept_the_same_each_time():
    kept = [visits.kept_poll(5, 7, frame) for frame in range(0, 300_000, 300)]
    assert 0.07 < sum(kept) / len(kept) < 0.13
    assert kept == [visits.kept_poll(5, 7, frame) for frame in range(0, 300_000, 300)]


def test_queue_arrays_fold_the_queue_and_leave_other_builders_empty():
    snapshot = visits.Snapshot([("armpw", 3), ("nothere", 1)], True, 12.5)
    arrays = visits.queue_arrays([snapshot, None], ["armpw", "armrock", "<unknown>"])
    assert arrays["queue_what"][0, :3].tolist() == [0, 2, visits.NONE]
    assert arrays["queue_units"][0, :2].tolist() == [3, 1]
    assert arrays["factory_repeat"].tolist() == [1, 0]
    assert arrays["factory_since"].tolist() == [12.5, -1.0]
    assert (arrays["queue_what"][1] == visits.NONE).all()
