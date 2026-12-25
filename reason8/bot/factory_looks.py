"""What the library says it did at its looks at factories (its ``factory_check`` and
``factory_queue`` records), checked before anything is counted or computed from it.

A record that does not hold what the team's policy answers is an error of the check, as is a
look the library should have written and did not: a library that wrote none of them would
otherwise pass for one that agrees.
"""

from __future__ import annotations

import bisect
from collections.abc import Collection, Iterable, Sequence
from typing import Any

from reason8.bot.events import Event
from reason8.context import factory_state

#: What a policy can answer about a factory's queue, as its file's outputs are named.
CHANGE, REPLACE, REPEAT = QUEUE_ANSWERS = ("change", "replace", "repeat")
KINDS = ("factory_check", "factory_queue")
#: A check may come this long after it was due. Its visit counts from the frame the commands
#: reach the factory, which the library and the replay tell a few frames apart: 283 checks of
#: a game came up to 27 frames early and none late.
LATE_CHECK_FRAMES = 30


def record_error(
    event: Event,
    policy_answers: Collection[str] | None = None,
    orders: Collection[str] | None = None,
) -> str | None:
    """What is wrong with a ``factory_check`` or ``factory_queue`` record, or None. With the
    team's `policy_answers` (of `QUEUE_ANSWERS`), it has the fields of those and no others;
    without, an answer it has any field of has them all. `orders`, if given, are the answers
    the policy knows."""
    wrong = _wrong_fields(event, policy_answers, orders)
    return f"{event.kind} has {', '.join(wrong)}" if wrong else None


def _wrong_fields(
    event: Event, policy_answers: Collection[str] | None, orders: Collection[str] | None
) -> list[str]:
    if event.kind == "factory_check":
        fields = {
            "unit": _is_whole(event.unit),
            "x": _is_number(event.x),
            "z": _is_number(event.z),
            "p": _is_probability(event.p),
            "changes": isinstance(event.changes, bool),
        }
        wrong = _named(event, fields)
        if policy_answers is not None and CHANGE not in policy_answers:
            wrong.append("an answer its policy does not give")
        return wrong
    wrong = _named(
        event, {"unit": _is_whole(event.unit), "running": isinstance(event.running, bool)}
    )
    given = event.answers
    if not isinstance(given, (list, tuple)) or not given:
        wrong.append("no answers")
    elif unknown := [
        name
        for name in given
        if not isinstance(name, str) or (orders is not None and name not in orders)
    ]:
        wrong.append(f"the unknown answer {unknown[0]!r}")
    by_answer = {
        REPLACE: {
            "p_replace": _is_probability(event.p_replace),
            "replaces": isinstance(event.replaces, bool),
            "taken_out": _is_whole(event.taken_out),
        },
        REPEAT: {
            "p_repeat": _is_probability(event.p_repeat),
            "repeat": isinstance(event.repeat, bool),
            "was_repeat": isinstance(event.was_repeat, bool),
        },
    }
    for answer, fields in by_answer.items():
        has_any = any(getattr(event, name) is not None for name in fields)
        if policy_answers is None and not has_any:
            continue
        if policy_answers is None or answer in policy_answers:
            wrong += _named(event, fields)
        elif has_any:
            wrong.append(f"an answer about {answer}, which its policy does not give")
    return wrong


def _named(event: Event, fields: dict[str, bool]) -> list[str]:
    return [
        f"no {name}" if (value := getattr(event, name)) is None else f"{name} {value!r}"
        for name, holds in fields.items()
        if not holds
    ]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_probability(value: Any) -> bool:
    return _is_number(value) and 0 <= value <= 1


def record_errors(
    records: Sequence[Event],
    policy_answers: Collection[str] | None,
    orders: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """The ``frame``, ``unit`` and ``error`` of each look that is malformed (`record_error`),
    of each running factory whose queue changed without a check that says so, and of each
    factory given units to build with no word of what became of its queue."""
    looks = [event for event in records if event.kind in KINDS]
    errors = [
        {"frame": event.frame, "unit": event.unit, "error": error}
        for event in looks
        if (error := record_error(event, policy_answers, orders)) is not None
    ]
    # a malformed unit is an error above, and is no key
    looks = [event for event in looks if _is_whole(event.unit)]
    queues = [event for event in looks if event.kind == "factory_queue"]
    if CHANGE in (policy_answers or ()):
        changing = {
            (event.frame, event.unit)
            for event in looks
            if event.kind == "factory_check" and event.changes is not False
        }
        errors += [
            {
                "frame": event.frame,
                "unit": event.unit,
                "error": "a running factory's queue changed without a factory_check",
            }
            for event in queues
            if event.running is True and (event.frame, event.unit) not in changing
        ]
    if not {REPLACE, REPEAT} & set(policy_answers or ()):
        return _by_frame(errors)
    told = {(event.frame, event.unit) for event in queues}
    errors += [
        {"frame": event.frame, "unit": event.unit, "error": "ordered units without factory_queue"}
        for event in records
        if event.kind == "order"
        and event.builder_kind == "factory"
        and event.command == "build"
        and (event.position or 1) == 1
        and not (_is_whole(event.unit) and (event.frame, event.unit) in told)
    ]
    return _by_frame(errors)


def _by_frame(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(errors, key=lambda error: error["frame"])


def compare_checks(
    records: Iterable[Event], timeline: factory_state.FactoryTimeline, team: int, last_frame: int
) -> dict[str, Any]:
    """Whether the library looked at every factory of `team` that was on repeat with a queue
    when it had to: `factory_state.IDLE_START_OFFSET` after the last visit in the replay, then
    every `factory_state.IDLE_INTERVAL`, up to the team's `last_frame` in the event file.

    The library changes the queue of such a factory at a check only, so every check due before
    the visit that ends a stretch has to be there. Where the event file ends, one may still
    have been to come."""
    checks: dict[int, list[int]] = {}
    for event in records:
        if event.kind == "factory_check" and _is_whole(event.unit):
            checks.setdefault(event.unit, []).append(event.frame)
    due_checks = 0
    missed = []
    for stretch in timeline.repeating_intervals:
        if stretch.team != team:
            continue
        frames = checks.get(stretch.unit_id, [])
        cut_off = stretch.end_frame >= last_frame
        end = last_frame - LATE_CHECK_FRAMES if cut_off else stretch.end_frame
        seen = stretch.start_frame
        due = seen + factory_state.IDLE_START_OFFSET
        while due <= end:
            due_checks += 1
            following = bisect.bisect_right(frames, seen)
            latest = min(due + LATE_CHECK_FRAMES, stretch.end_frame)
            if following < len(frames) and frames[following] <= latest:
                seen = frames[following]
            else:
                missed.append({"frame": due, "unit": stretch.unit_id})
                seen = due
            due = seen + factory_state.IDLE_INTERVAL
    return {
        "due": due_checks,
        "missed": len(missed),
        "first_missed": min(missed, key=lambda check: check["frame"]) if missed else None,
    }
