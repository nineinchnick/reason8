"""What `reason8 bot check` finds wrong with the builders' records before it compares them."""

import math
from dataclasses import replace

import pytest

from reason8.bot import builder_records, events

TEAM = 2
UNIT_ROW = [7, 0, 0, -1, 0, 0, 100, 100, 15, 15]
OPTIONS = {"log_inputs": "on"}


def decided(frame: int, *, unit: int = 7, again: bool = False) -> events.Event:
    chosen = {"builder_kind": "commander", "outcome": "model_chose", "answer": "armmex"}
    return events.make("decision", frame, TEAM, unit=unit, again=again, **chosen)


def logged(frame: int, *, entities: bool) -> list[events.Event]:
    builder = {"unit": 7, "unit_def": "armcom", "builder_kind": "commander"}
    inputs = {"metal": 4.5, "role": None}
    lines = [events.make("inputs", frame, TEAM, **builder, inputs=inputs)]
    if entities:
        row = {"centre": [100, 100.5], "units": [UNIT_ROW], "features": [], "spots": []}
        lines.append(events.make("entities", frame, TEAM, unit=7, **row))
    return lines


def batch(frame: int, position: int) -> list[events.Event]:
    follows = {"follows": "armmex", "dx": 8, "dz": 0, "placed": True, "stop": 0.25, "ends": False}
    return [
        events.make("batch_follows", frame, TEAM, unit=7, position=position, **follows),
        events.make("batch_choice", frame, TEAM, unit=7, position=position, answer="armmex"),
    ]


def game(decisions: int = 33, *, options: dict | None = OPTIONS) -> list[events.Event]:
    """A team that decides once a second. The first decision and the 33rd have entities, and
    the first alone goes on to a batch of three orders."""
    lines = [
        events.make("start", -1, TEAM, options=options),
        events.make("model", -1, TEAM, role="policy"),
        events.make("notice", -1, TEAM, code="inputs_on"),
    ]
    for index in range(decisions):
        frame = 30 * index
        lines += [decided(frame), decided(frame, again=True)]
        if index % 4 == 0:
            lines += logged(frame, entities=index % 32 == 0)
        if index == 0:
            lines += batch(frame, 2) + batch(frame, 3)
    return lines


def without(lines: list[events.Event], kind: str, **fields) -> list[events.Event]:
    return [
        line
        for line in lines
        if line.kind != kind or any(getattr(line, name) != value for name, value in fields.items())
    ]


def missing(lines: list[events.Event]) -> list[str]:
    return builder_records.missing({TEAM: lines})


@pytest.mark.parametrize("decisions", [0, 1, 4, 5, 32, 33])
def test_a_game_with_all_its_records_misses_none(decisions):
    assert missing(game(decisions)) == []
    assert builder_records.malformed({TEAM: game(decisions)}) == []


def test_a_game_whose_decisions_had_no_later_order_misses_no_batch():
    assert missing(without(without(game(), "batch_follows"), "batch_choice")) == []


@pytest.mark.parametrize(
    ("lines", "problem"),
    [
        pytest.param(
            without(without(game(), "inputs"), "entities"),
            "0 of 33 decisions have their inputs, not 9",
            id="no inputs at all",
        ),
        pytest.param(
            without(game(), "inputs", frame=120), "8 of 33 decisions", id="one record of inputs"
        ),
        pytest.param(
            without(game(), "entities", frame=960),
            "1 of 33 decisions have their entities, not 2",
            id="one record of entities",
        ),
        pytest.param(
            without(game(), "inputs", frame=0),
            "1 decisions have entities without inputs",
            id="the inputs of a batch",
        ),
        pytest.param(
            without(game(), "entities", frame=0),
            "1 batches without the entities they were decided from",
            id="the entities of a batch",
        ),
        pytest.param(
            without(game(), "batch_follows"),
            "2 orders of batches without what they follow",
            id="every stop of a batch",
        ),
        pytest.param(
            without(game(), "batch_follows", position=3),
            "1 orders of batches without what they follow",
            id="one stop of a batch",
        ),
    ],
)
def test_a_missing_record_is_reported(lines, problem):
    assert any(problem in found for found in missing(lines))


@pytest.mark.parametrize(
    ("options", "notice", "reported"),
    [
        pytest.param({"log_inputs": "off"}, "inputs_off", False, id="logs none"),
        pytest.param(None, "inputs_off", False, id="logs none, its options unknown"),
        pytest.param(OPTIONS, "inputs_off", True, id="asked for them, says it logs none"),
        pytest.param({"log_inputs": "off"}, "other", True, id="does not say that it logs none"),
    ],
)
def test_only_a_team_that_says_so_may_log_no_inputs(options, notice, reported):
    lines = [
        events.make("start", -1, TEAM, options=options),
        events.make("model", -1, TEAM, role="policy"),
        events.make("notice", -1, TEAM, code=notice),
        decided(0),
    ]
    assert bool(missing(lines)) is reported


def test_a_team_without_a_policy_has_no_inputs_to_log():
    assert missing([decided(0), decided(30)]) == []


@pytest.mark.parametrize(
    ("kind", "fields", "problem"),
    [
        ("inputs", {"unit": True}, "the unit is True"),
        ("inputs", {"inputs": None}, "the inputs are None"),
        ("inputs", {"inputs": {"metal": True}}, "the input metal is True"),
        ("inputs", {"inputs": {"metal": math.nan}}, "the input metal is nan"),
        ("inputs", {"inputs": {"metal": [1]}}, "the input metal is [1]"),
        ("entities", {"centre": [True, 1]}, "the centre is [True, 1]"),
        ("entities", {"units": [[*UNIT_ROW[:-1], True]]}, "the units are not lists of 10"),
        ("entities", {"units": [UNIT_ROW[:-1]]}, "the units are not lists of 10"),
        ("entities", {"features": None}, "the features are not lists of 6"),
        ("entities", {"spots": [[0, 1, 2, None, 1]]}, "the spots are not lists of 5"),
        ("batch_follows", {"position": True}, "order True follows 'armmex'"),
        ("batch_follows", {"dx": True}, "the order before is at True, 0"),
        ("batch_follows", {"placed": 1}, "placed 1"),
        ("batch_follows", {"stop": True}, "the chance to stop is True"),
        ("batch_follows", {"stop": 1.5}, "the chance to stop is 1.5"),
        ("decision", {"unit": None}, "the unit is None"),
        ("decision", {"outcome": "guessed"}, "the outcome is 'guessed'"),
        ("decision", {"builder_kind": None}, "the builder_kind is None"),
        ("decision", {"answer": None}, "the model chose no answer"),
        ("batch_choice", {"position": [2]}, "the position in the batch is [2]"),
    ],
)
def test_a_record_that_cannot_be_compared_is_reported(kind, fields, problem):
    line = replace(next(line for line in game() if line.kind == kind), **fields)
    (found,) = builder_records.malformed({TEAM: [line]})
    assert problem in found


@pytest.mark.parametrize("junk", [None, True, "7", 7.0, [7], {"id": 7}])
@pytest.mark.parametrize(
    ("kind", "name"),
    [(kind, "unit") for kind in ("decision", "inputs", "entities")]
    + [
        (kind, name)
        for kind in ("batch_follows", "batch_choice", "batch_ended")
        for name in ("unit", "position")
    ],
)
def test_a_damaged_order_is_reported_and_never_stops_the_check(kind, name, junk):
    ended = events.make("batch_ended", 0, TEAM, unit=7, position=3)
    lines = [
        replace(line, **{name: junk}) if line.kind == kind else line for line in [*game(), ended]
    ]
    assert builder_records.malformed({TEAM: lines})
    assert missing(lines) == []
