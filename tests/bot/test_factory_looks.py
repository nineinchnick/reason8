"""Tests for the checks of the library's records of its looks at factories."""

import hashlib

import pytest

from reason8.bot import events, factory_looks, policy_inputs
from reason8.policy import export

CHECK = {"unit": 7, "x": 10, "z": 20.5, "p": 0.25, "changes": True}
QUEUE = {
    "unit": 7,
    "running": True,
    "answers": ["armpw", "armck"],
    "p_replace": 0,
    "replaces": False,
    "taken_out": 0,
    "p_repeat": 0.5,
    "repeat": True,
    "was_repeat": False,
}
EVERY_ANSWER = set(factory_looks.QUEUE_ANSWERS)
FACTORY_POLICY = export.FACTORY_VECTORS.with_name("policy_factory_vectors.r8onnx")


def _record(kind, fields, **changed):
    return events.make(kind, team=0, frame=31, **(fields | changed))


def test_records_that_hold_have_no_error():
    only_repeat = dict.fromkeys(("p_replace", "replaces", "taken_out"))
    for event, answers in [
        (_record("factory_check", CHECK), EVERY_ANSWER),
        (_record("factory_queue", QUEUE), EVERY_ANSWER),
        (_record("factory_queue", QUEUE, **only_repeat), {"change", "repeat"}),
    ]:
        assert factory_looks.record_error(event, answers, ["armpw", "armck"]) is None
        assert factory_looks.record_error(event) is None  # an older log says no answers


@pytest.mark.parametrize(
    ("kind", "changed", "error"),
    [
        ("factory_check", {"p": None}, "no p"),
        ("factory_check", {"p": "0.5"}, "p '0.5'"),
        ("factory_check", {"p": float("nan")}, "p nan"),
        ("factory_check", {"p": 1.5}, "p 1.5"),
        ("factory_check", {"changes": None}, "no changes"),
        ("factory_check", {"x": None}, "no x"),
        ("factory_queue", {"answers": []}, "no answers"),
        ("factory_queue", {"answers": None}, "no answers"),
        ("factory_queue", {"answers": ["armpw", "corak"]}, "unknown answer 'corak'"),
        ("factory_queue", {"answers": [["armpw"]]}, "unknown answer ['armpw']"),
        ("factory_queue", {"p_replace": None}, "no p_replace"),
        ("factory_queue", {"p_repeat": "often"}, "p_repeat 'often'"),
        ("factory_queue", {"taken_out": None}, "no taken_out"),
        ("factory_queue", {"taken_out": "3"}, "taken_out '3'"),
        ("factory_queue", {"taken_out": 2.5}, "taken_out 2.5"),
        ("factory_queue", {"was_repeat": None}, "no was_repeat"),
        ("factory_queue", {"running": None}, "no running"),
    ],
)
def test_a_malformed_record_is_an_error_and_not_a_crash(kind, changed, error):
    event = _record(kind, CHECK if kind == "factory_check" else QUEUE, **changed)
    entities = {"centre": [100, 100], "units": [], "features": [], "spots": []}
    names = export.read_header(FACTORY_POLICY)["inputs"]["answers"]
    assert error in factory_looks.record_error(event, EVERY_ANSWER, ["armpw", "armck"])

    found = policy_inputs.compare_queue_answers(
        [
            _record("inputs", {"unit": 7, "inputs": {"time_s": 12.5}}),
            _record("entities", {"unit": 7} | entities),
            _record("factory_check", CHECK),
            _record("factory_queue", QUEUE, answers=names[3:4]),
            event,
        ],
        FACTORY_POLICY,
    )
    assert {answer: row["looks"] for answer, row in found.items()} == dict.fromkeys(EVERY_ANSWER, 1)


def test_an_answer_the_policy_does_not_give_is_an_error():
    check, queue = _record("factory_check", CHECK), _record("factory_queue", QUEUE)
    assert "does not give" in factory_looks.record_error(check, {"replace"})
    assert "about replace" in factory_looks.record_error(queue, {"change", "repeat"})


def test_errors_name_the_frame_and_the_factory():
    model = events.make("model", role="policy", queue_answers=sorted(EVERY_ANSWER))
    told, silent = (
        events.make("order", team=0, frame=frame, unit=7, builder_kind="factory", command="build")
        for frame in (31, 61)
    )
    check, queue = _record("factory_check", CHECK), _record("factory_queue", QUEUE)
    assert policy_inputs.queue_record_errors([model, check, queue, told]) == []
    broken = _record("factory_check", CHECK, p=None)
    assert policy_inputs.queue_record_errors([model, queue, told, silent, broken, broken]) == [
        "frame 31: unit 7: factory_check has no p (and 1 more)",
        "frame 61: unit 7: ordered units without factory_queue",
    ]
    broken_units = [
        _record("factory_check", CHECK, unit=[7]),
        _record("factory_queue", QUEUE, unit=[7]),
        events.make("order", team=0, frame=31, unit=[7], builder_kind="factory", command="build"),
    ]
    assert policy_inputs.queue_record_errors([model, *broken_units]) == [
        "frame 31: unit [7]: factory_check has unit [7]",
        "frame 31: unit [7]: factory_queue has unit [7]",
        "frame 31: unit [7]: ordered units without factory_queue",
    ]
    # a policy without the answers says nothing of its queues
    assert policy_inputs.queue_record_errors([told, silent]) == []


def test_a_running_factorys_queue_changes_at_a_check_only():
    model = events.make("model", role="policy", queue_answers=sorted(EVERY_ANSWER))
    check, queue = _record("factory_check", CHECK), _record("factory_queue", QUEUE)
    unchecked = ["frame 31: unit 7: a running factory's queue changed without a factory_check"]
    assert policy_inputs.queue_record_errors([model, check, queue]) == []
    assert policy_inputs.queue_record_errors([model, queue]) == unchecked
    left_alone = _record("factory_check", CHECK, changes=False)
    assert policy_inputs.queue_record_errors([model, left_alone, queue]) == unchecked
    another = _record("factory_check", CHECK, unit=8)
    assert policy_inputs.queue_record_errors([model, another, queue]) == unchecked
    # an idle factory gets orders without a check
    assert (
        policy_inputs.queue_record_errors([model, _record("factory_queue", QUEUE, running=False)])
        == []
    )


def test_answers_are_computed_again_for_the_teams_that_played_the_file():
    """The answers of another policy may not even be among this one's."""
    names = export.read_header(FACTORY_POLICY)["inputs"]["answers"]

    def played(sha256, answer):
        return [
            events.make("model", role="policy", queue_answers=sorted(EVERY_ANSWER), sha256=sha256),
            _record("inputs", {"unit": 7, "inputs": {"time_s": 12.5}}),
            _record("entities", {"unit": 7, "centre": [1, 1], "units": [], "features": []}),
            _record("factory_check", CHECK),
            _record("factory_queue", QUEUE, answers=[answer]),
            _record(
                "batch_follows",
                {"unit": 7, "position": 2, "follows": answer, "dx": 0, "dz": 0, "stop": 0.5},
            ),
        ]

    file_hash = hashlib.sha256(FACTORY_POLICY.read_bytes()).hexdigest()
    by_team = {0: played(file_hash, names[3]), 1: played("0" * 64, "another policy's unit")}
    found = policy_inputs.compare_answers(by_team, FACTORY_POLICY)
    assert found["policy_stops_by_team"].keys() == {0}
    assert found["queue_answers_by_team"].keys() == {0}
    assert found["queue_answers_by_team"][0]["change"]["looks"] == 1
