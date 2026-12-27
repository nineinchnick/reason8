"""The builders' decisions as the event file gives them, checked before they are counted and
their inputs, units and stops are compared: a damaged record would stop the check, and a
missing one pass as nothing to compare."""

from __future__ import annotations

import reprlib
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from reason8.bot.events import Event, is_number, is_whole
from reason8.bot.next_order import OUTCOME_NAMES

#: With ``log_inputs=on`` the library logs the inputs and the entities of every so many of a
#: team's decisions, from the first (``ai/native/NextOrder.cpp``).
LOGGED_EVERY = {"inputs": 4, "entities": 32}
#: How many numbers an ``entities`` record has of each.
ENTITY_NUMBERS = {"units": 10, "features": 6, "spots": 5}


#: The records that are counted or compared, each with the texts it cannot do without.
READ = {
    "decision": ("builder_kind", "outcome"),
    "inputs": ("unit_def", "builder_kind"),
    "entities": (),
    "batch_follows": (),
    "batch_choice": (),
    "batch_ended": (),
    "order": ("builder_kind", "answer"),
    "order_wait": (),
    "placed_again": (),
    "carried_out": ("answer",),
    "fell_back": ("builder_kind", "answer"),
    "not_carried_out": ("answer", "reason"),
    "order_ended": ("answer", "end"),
}
TEXTS = (
    *("unit_def", "builder_kind", "answer", "outcome", "reason", "end"),
    *("command", "code", "why"),
)
FLAGS = ("again", "queued")
#: How an order's place was chosen when it has a rank among the policy's.
RANKED = ("policy", "policy_cell")


def malformed(lines_by_team: Mapping[int, Sequence[Event]]) -> list[str]:
    """The records the counts and the comparisons read and could not use."""
    return [found for lines in lines_by_team.values() for line in lines if (found := damage(line))]


def damage(line: Event) -> str | None:
    """What is wrong with a record that is counted or compared, None for a sound one."""
    problem = _problem(line) if line.kind in READ else None
    if problem is None:
        return None
    return f"builders of team {line.team}: {line.kind} at frame {line.frame}: {problem}"


def missing(lines_by_team: Mapping[int, Sequence[Event]]) -> list[str]:
    """The records a team that logs its policy's inputs should have and has not. Those of a
    team with `malformed` ones cannot be told apart, so none are counted."""
    return [
        f"builders of team {team}: {problem}"
        for team, lines in lines_by_team.items()
        if _logs_inputs(lines) and not malformed({team: lines})
        for problem in _missing(lines)
    ]


def _problem(line: Event) -> str | None:
    if not is_whole(line.unit):
        return f"the unit is {line.unit!r}"
    fields = line.fields()
    for name in TEXTS:
        text = fields.get(name)
        if not isinstance(text, str) and (text is not None or name in READ[line.kind]):
            return f"the {name} is {text!r}"
    for name in FLAGS:
        if name in fields and not isinstance(fields[name], bool):
            return f"{name} is {fields[name]!r}"
    match line.kind:
        case "inputs":
            return _inputs_problem(line)
        case "entities":
            return _entities_problem(line)
        case "batch_follows":
            return _batch_problem(line)
        case "batch_choice" | "batch_ended" if not is_whole(line.position):
            return f"the position in the batch is {line.position!r}"
        case "decision" if line.outcome not in OUTCOME_NAMES:
            return f"the outcome is {line.outcome!r}"
        case "decision" if line.outcome == "model_chose" and line.answer is None:
            return "the model chose no answer"
        case "carried_out" if not (line.chosen_frame is None or is_whole(line.chosen_frame)):
            return f"the frame it was chosen at is {line.chosen_frame!r}"
        case "order" if not (line.position is None or _is_count(line.position)):
            return f"the position in the batch is {line.position!r}"
        case "order":
            return _place_problem(line.place)
    return None


def _place_problem(place: Any) -> str | None:
    if place is None:
        return None
    if not isinstance(place, Mapping):
        return f"the place is {place!r}"
    for name in ("by", "pick", "what"):
        if not isinstance(text := place.get(name), str | None):
            return f"the place's {name} is {text!r}"
    rank = place.get("rank")
    if not _is_count(rank) and (rank is not None or place.get("by") in RANKED):
        return f"the place's rank is {rank!r}"
    return None


def _inputs_problem(line: Event) -> str | None:
    if not isinstance(line.inputs, Mapping):
        return f"the inputs are {reprlib.repr(line.inputs)}"
    for name, value in line.inputs.items():
        if not (value is None or isinstance(value, str) or is_number(value)):
            return f"the input {name} is {reprlib.repr(value)}"
    return None


def _entities_problem(line: Event) -> str | None:
    if not _are_numbers(line.centre, 2):
        return f"the centre is {reprlib.repr(line.centre)}"
    for name, size in ENTITY_NUMBERS.items():
        rows = getattr(line, name)
        if not isinstance(rows, list) or not all(_are_numbers(row, size) for row in rows):
            return f"the {name} are not lists of {size} numbers"
    return None


def _batch_problem(line: Event) -> str | None:
    if not is_whole(line.position) or line.position < 2 or not isinstance(line.follows, str):
        return f"order {line.position!r} follows {line.follows!r}"
    if not is_whole(line.dx) or not is_whole(line.dz) or not isinstance(line.placed, bool):
        return f"the order before is at {line.dx!r}, {line.dz!r}, placed {line.placed!r}"
    if not is_number(line.stop) or not 0 <= line.stop <= 1:
        return f"the chance to stop is {line.stop!r}"
    return None


def _is_count(value: Any) -> bool:
    return is_whole(value) and value > 0


def _are_numbers(values: Any, count: int) -> bool:
    return isinstance(values, list) and len(values) == count and all(map(is_number, values))


def _logs_inputs(lines: Sequence[Event]) -> bool:
    """Whether the team plays a policy and does not say that it logs no inputs. One started
    with ``log_inputs=on`` that says so all the same has to have them."""
    if any(line.kind in ("inputs", "entities", "batch_follows") for line in lines):
        return True
    started = [line.options for line in lines if line.kind == "start"]
    asked = any(isinstance(known, Mapping) and known.get("log_inputs") == "on" for known in started)
    off = any(line.kind == "notice" and line.code == "inputs_off" for line in lines)
    plays_policy = any(line.kind == "model" and line.role == "policy" for line in lines)
    return plays_policy and (asked or not off)


def _missing(lines: Sequence[Event]) -> list[str]:
    decided = {
        (line.frame, line.unit) for line in lines if line.kind == "decision" and not line.again
    }
    logged = {
        kind: {(line.frame, line.unit) for line in lines if line.kind == kind}
        for kind in LOGGED_EVERY
    }
    problems = [
        f"{len(logged[kind])} of {len(decided)} decisions have their {kind}, not "
        f"{-(-len(decided) // every)}"
        for kind, every in LOGGED_EVERY.items()
        if len(logged[kind]) != -(-len(decided) // every)
    ]
    entities = logged["entities"]
    if alone := entities - logged["inputs"]:
        problems.append(f"{len(alone)} decisions have entities without inputs")
    follows = _batch_orders(lines, ("batch_follows",))
    if unlogged := {(frame, unit) for frame, unit, _ in follows} - entities:
        problems.append(f"{len(unlogged)} batches without the entities they were decided from")
    # a decision without a later order had no batch: none is missing
    chosen = {
        order
        for order in _batch_orders(lines, ("batch_choice", "batch_ended"))
        if order[:2] in entities
    }
    if unexplained := chosen - follows:
        problems.append(f"{len(unexplained)} orders of batches without what they follow")
    return problems


def _batch_orders(lines: Sequence[Event], kinds: Collection[str]) -> set[tuple[int, int, int]]:
    return {(line.frame, line.unit, line.position) for line in lines if line.kind in kinds}
