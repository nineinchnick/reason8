import math

import pytest

from reason8.bot import events, model_inputs
from reason8.context import inputs_and_answers
from reason8.game import maps

TYPES = ["mex", "win", "lab", "com", "other"]


def small_definition() -> inputs_and_answers.InputsAndAnswers:
    """A definition of the inputs and answers: only its inputs and builders matter here."""
    features = [
        {"name": name, "group": "history", "type": "categorical", "categories": categories}
        for name, categories in (
            ("faction", ["Armada", "Cortex"]),
            ("map", ["Some Map v1"]),
            ("position", ["P1", "P2"]),
            ("role", ["front", "tech"]),
            ("previous_1", ["<start>", "armmex", "armwin"]),
            ("builder_kind", ["commander", "factory"]),
            ("builder_role", ["com", "lab"]),
            ("builder_previous", ["<start>", "armmex", "armwin"]),
        )
    ]
    numbers = [
        "step_idx",
        "decision_index",
        *[f"ordered_{name}" for name in (*TYPES, *model_inputs.JOBS)],
        "builder_moves",
        "builder_build_power",
        "time_s",
        *model_inputs.ECONOMY,
        *[f"own_{state}_{name}" for name in TYPES for state in ("done", "building")],
        "team_build_power",
        "idle_build_power",
        *[f"{kind}_build_power_{each}" for kind in ("team", "idle") for each in model_inputs.KINDS],
        "skill",
    ]
    features += [{"name": name, "group": "x", "type": "numeric"} for name in numbers]
    return inputs_and_answers.from_document(
        {
            "format": inputs_and_answers.FORMAT,
            "name": "small",
            "answers": ["armmex", "<unknown>"],
            "unknown": "<unknown>",
            "inputs": features,
            "skill_quantiles": {},
            "builders": {
                "armcom": {
                    "kind": "commander",
                    "moves": True,
                    "build_power": 300.0,
                    "answers": [0],
                },
                "armlab": {"kind": "factory", "moves": False, "build_power": 100.0, "answers": []},
            },
        }
    )


def test_parse_inputs():
    assert model_inputs.parse_inputs("map=Some Map v1; role=?; metal=12.5") == {
        "map": "Some Map v1",
        "role": None,
        "metal": 12.5,
    }


def test_history_follows_the_orders_the_library_records():
    lines = [
        "frame 10: armcom 1 commander: model chose armmex 0.90; 1 of 2 possible",
        "frame 10: armcom 1 commander: inputs step_idx=?",
        # a run: the same answer at most 6 frames later is one step
        "frame 16: armcom 1 commander: model chose armmex 0.90; 1 of 2 possible",
        # not carried out in its frame: no order
        "frame 40: armcom 1 commander: model chose assist 0.50; 1 of 2 possible",
        "frame 40: armcom 1 commander: cannot carry out assist: BARb has no assist task; "
        "left to BARb",
        "frame 50: armcom 1 commander: BARb ordered armwin",
        # ended unfinished a frame later: it was given, and counts
        "frame 60: armcom 1 commander: model chose armlab 0.50; 1 of 2 possible",
        "frame 61: armcom 1 commander: cannot carry out armlab: its task ended unfinished; "
        "left to BARb",
        "frame 70: armcom 1 commander: model chose armmex 0.90; 1 of 2 possible",
        "frame 70: armcom 1 commander: inputs step_idx=3",
    ]
    first, last = model_inputs.logged_decisions(lines)
    assert first["history"].inputs(1, TYPES)["step_idx"] == 0
    history = last["history"].inputs(1, TYPES)
    assert history["decision_index"] == 4  # armmex, armmex, armwin, armlab
    assert history["step_idx"] == 3
    assert history["previous_1"] == "armlab" and history["builder_previous"] == "armlab"
    assert history["ordered_mex"] == 2 and history["ordered_lab"] == 1
    assert history["ordered_assist"] == 0
    assert model_inputs._orders(lines) == [(10, 1), (16, 1), (50, 1), (60, 1), (70, 1)]


COMMANDER = {"unit": 100, "unit_def": "armcom", "builder_kind": "commander"}
CONSTRUCTOR = {"unit": 101, "unit_def": "armck", "builder_kind": "construction"}


def event(kind: str, frame: int, **fields) -> events.Event:
    """A record as an event file has it: it names its AI, as an engine log's does not."""
    return events.make(kind, frame, team=0, ai=0, **fields)


def chose(frame: int, builder: dict, answer: str) -> events.Event:
    return event("decision", frame, **builder, answer=answer, outcome="model_chose", again=False)


def test_history_has_each_order_from_when_it_is_given():
    log = [
        chose(10, COMMANDER, "armmex"),
        event("order", 10, **COMMANDER, answer="armmex", position=1, command="build"),
        event("order", 10, **COMMANDER, answer="armwin", position=2, command="build"),
        event("order", 10, **COMMANDER, answer="reclaim_unit", position=3, command="reclaim_unit"),
        # its target went away
        event("queued_left_out", 10, unit=100, answer="armwin", position=2),
        # another builder in the same frame already sees them
        chose(10, CONSTRUCTOR, "armlab"),
        event("inputs", 10, **CONSTRUCTOR, inputs={}),
        event("order", 10, **CONSTRUCTOR, answer="armlab", position=1, command="build"),
        # an order that ended at once was given all the same
        event("not_carried_out", 12, **CONSTRUCTOR, answer="armlab", then="decided_again"),
        event("barb_ordered", 20, **CONSTRUCTOR, answer="armsolar"),
        # nothing new: the commander's orders are in the history already
        event("carried_out", 40, **COMMANDER, answer="armmex", chosen_frame=10, queued=False),
        event("order_wait", 45, **CONSTRUCTOR, frames=150),
        chose(50, CONSTRUCTOR, "armwin"),
        event("inputs", 50, **CONSTRUCTOR, inputs={}),
    ]
    same_frame, later = (
        decision["history"].inputs(101, TYPES) for decision in model_inputs.logged_decisions(log)
    )
    assert same_frame["decision_index"] == 2 and same_frame["previous_1"] == "reclaim"
    assert same_frame["ordered_mex"] == 1 and same_frame["ordered_reclaim"] == 1
    assert same_frame["ordered_win"] == 0 and same_frame["builder_previous"] == "<start>"
    assert later["decision_index"] == 4 and later["step_idx"] == 4
    assert later["previous_1"] == later["builder_previous"] == "armsolar"
    assert later["ordered_lab"] == 1


def batch(frame: int, builder: dict, *answers: str) -> list[events.Event]:
    return [
        event("order", frame, **builder, answer=answer, position=position)
        for position, answer in enumerate(answers, start=1)
    ]


def history_after(log: list[events.Event]) -> dict:
    """The history inputs of the constructor, which decides after `log`."""
    decided = [chose(90, CONSTRUCTOR, "armlab"), event("inputs", 90, **CONSTRUCTOR, inputs={})]
    *_, last = model_inputs.logged_decisions([*log, *decided])
    return last["history"].inputs(101, TYPES)


def test_a_batch_whose_first_order_was_not_sent_is_not_in_the_history():
    earlier = batch(10, COMMANDER, "armmex", "armwin")
    others = batch(40, CONSTRUCTOR, "armsolar", "armmex")
    not_sent = event("batch_not_sent", 40, unit=100, answer="repair")
    history = history_after(
        [*earlier, *others, *batch(40, COMMANDER, "repair", "armlab", "armlab"), not_sent]
    )
    assert history["decision_index"] == 4 and history["previous_1"] == "armmex"
    assert history["ordered_repair"] == 0 and history["ordered_lab"] == 0
    assert history["ordered_mex"] == 2 and history["ordered_win"] == 1

    # an order without an `order` record is not sent: the batch before it was
    on_fight = event("tower_on_fight", 40, **COMMANDER)
    assert history_after([*earlier, on_fight, not_sent])["decision_index"] == 2


@pytest.mark.parametrize(
    ("position", "steps", "previous"),
    [
        (2, 3, "repair"),  # armmex, reclaim, repair
        (3, 2, "repair"),  # armmex, repair twice in a row
        (4, 3, "reclaim"),  # armmex, repair, reclaim
        (None, 3, "reclaim"),  # an older library's: the last of those alike
    ],
)
def test_a_queued_order_left_out_is_the_one_of_its_position(position, steps, previous):
    orders = batch(10, COMMANDER, "armmex", "repair", "reclaim", "repair")
    answer = "reclaim" if position == 3 else "repair"
    left_out = event("queued_left_out", 10, unit=100, answer=answer, position=position)
    history = history_after([*orders, left_out])
    assert (history["decision_index"], history["step_idx"]) == (3, steps)
    assert history["previous_1"] == previous


def test_two_queued_orders_left_out_without_positions_are_two_orders():
    orders = batch(10, COMMANDER, "armmex", "repair", "repair")
    left_out = event("queued_left_out", 10, unit=100, answer="repair")
    assert history_after([*orders, left_out, left_out])["decision_index"] == 1


def test_an_event_file_without_orders_has_no_history():
    idle = [chose(10, COMMANDER, "stay_idle"), event("order_wait", 10, **COMMANDER, frames=900)]
    assert history_after(idle)["decision_index"] == 0


def test_an_order_without_a_position_is_the_first():
    order = event("order", 10, **COMMANDER, answer="armmex")
    not_sent = event("batch_not_sent", 10, unit=100, answer="armmex")
    assert history_after([order])["decision_index"] == 1
    assert history_after([order, not_sent])["decision_index"] == 0


@pytest.mark.parametrize("kind", ["order", "queued_left_out"])
@pytest.mark.parametrize("position", [True, 0, -1, 2.0, "2"])
def test_a_damaged_position_is_refused(kind, position):
    damaged = event(kind, 10, unit=100, answer="armmex", position=position)
    with pytest.raises(ValueError, match=f"position .* of unit 100's {kind} is not a whole"):
        history_after([damaged])


def resources(frame: int, metal: float, sent_and_shares: bool = False) -> dict:
    row = [0, metal, 1000, 2.5, 1.0, 900, 1000, 20, 5]
    if sent_and_shares:  # state format 8 adds what was sent, received and wasted, and more
        row += [0, 0, 0.0, 0, 0, 0, 0.0, 0, 0.99, 0.95, 0, 0]
    return {"t": "r", "f": frame, "teams": [row]}


def test_compare_finds_what_differs():
    records = [
        {"t": "header", "unitdefs": {"1": "armcom", "2": "armlab", "3": "armmex"}},
        {"t": "created", "f": 0, "u": 100, "d": 1, "team": 0, "x": 10, "z": 10},
        {"t": "finished", "f": 0, "u": 100, "d": 1, "team": 0},
        resources(0, 1000),
        {"t": "idle", "f": 5, "u": 100, "d": 1, "team": 0},
        {"t": "created", "f": 20, "u": 101, "d": 3, "team": 0, "x": 0, "z": 0},
        resources(30, 980, sent_and_shares=True),
        {"t": "created", "f": 31, "u": 102, "d": 3, "team": 0, "x": 0, "z": 0},
        resources(60, 950),
    ]
    economy = "metal=980; metal_storage=1000; metal_income=2.5; metal_expense=1; energy=900; "
    economy += "energy_storage=1000; energy_income=20; energy_expense=5"
    logged = (
        "frame 31: armcom 100 commander: inputs faction=Armada; map=Some Map v1; position=P1; "
        "role=front; previous_1=<start>; builder_kind=commander; builder_role=com; "
        "builder_previous=<start>; builder_moves=1; builder_build_power=300; time_s=1.03333333; "
        f"{economy}; own_done_com=1; own_building_mex=1; team_build_power=300; "
        "team_build_power_commander=300; idle_build_power=300; idle_build_power_commander=300; "
        "skill=43.9"
    )
    lines = ["frame 31: armcom 100 commander: model chose armmex 0.90; 1 of 2 possible", logged]
    layout = maps.Layout(2, 8, ((maps.SpawnPoint(id="P1", x=0, z=0, role="front"),),))
    map_list = {"Some Map v1": maps.MapMetadata(maps.StartPositions((layout,)), None, {})}
    definition = small_definition()
    result = model_inputs.compare(
        lines, records, 0, definition, map_name="Some Map v1", map_list=map_list
    )
    assert result["start"] == {
        "map": "Some Map v1",
        "faction": "Armada",
        "position": "P1",
        "role": "front",
    }
    assert result["decisions_logged"] == 1 and result["rows_equal"] == 1
    assert result["inputs_differing"] == {} and result["skill"] == [43.9]

    # one more extractor under construction than the export had before frame 31
    wrong = [lines[0], logged.replace("own_building_mex=1", "own_building_mex=2")]
    result = model_inputs.compare(
        wrong, records, 0, definition, map_name="Some Map v1", map_list=map_list
    )
    assert result["rows_equal"] == 0 and result["inputs_differing"] == {"own_building_mex": 1}
    assert result["largest_difference"] == {"own_building_mex": 1.0}
    assert math.isclose(result["examples"]["own_building_mex"][0]["expected"], 1.0)


@pytest.mark.parametrize(
    ("given_again", "decided", "idle_power"),
    [
        (None, 200, 300.0),  # the shot's idle line alone: idle until the next order
        (151, 200, 0.0),
        (151, 151, 300.0),  # busy only after the frame, as in the library
    ],
)
def test_a_commander_whose_order_is_given_again_is_busy(given_again, decided, idle_power):
    """A D-gun shot ends in an idle line in the middle of an order. The library gives the
    order again without a new decision."""
    records = [
        {"t": "header", "unitdefs": {"1": "armcom", "2": "armlab"}},
        {"t": "created", "f": 0, "u": 100, "d": 1, "team": 0, "x": 10, "z": 10},
        {"t": "finished", "f": 0, "u": 100, "d": 1, "team": 0},
        {"t": "idle", "f": 5, "u": 100, "d": 1, "team": 0},
        {"t": "idle", "f": 150, "u": 100, "d": 1, "team": 0},
    ]
    lab = {"unit": 101, "unit_def": "armlab", "builder_kind": "factory"}
    log = [
        chose(31, COMMANDER, "armmex"),
        event("order", 31, **COMMANDER, answer="armmex", position=1, command="build"),
        event("carried_out", 61, **COMMANDER, answer="armmex", chosen_frame=31),
        chose(decided, lab, "armck"),
        event("inputs", decided, **lab, inputs={"idle_build_power": idle_power}),
    ]
    if given_again is not None:
        log.insert(3, event("given_again", given_again, **COMMANDER))

    (decision,) = model_inputs.logged_decisions(log)
    history = decision["history"].inputs(100, TYPES)
    assert history["decision_index"] == 1 and history["ordered_mex"] == 1

    result = model_inputs.compare(log, records, 0, small_definition())
    assert "idle_build_power" not in result["inputs_differing"]
