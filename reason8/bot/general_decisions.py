"""The general's decisions as the event file gives them, checked before they are used: a file
can be cut short or damaged, and `reason8 bot check` has to say what is wrong with it."""

from __future__ import annotations

import reprlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from reason8.army import general
from reason8.bot.events import Event, is_number, is_whole
from reason8.bot.general_inputs import decode

#: The lists of enemies on a ``general_inputs`` line: how many whole numbers a unit has, and
#: from which on they are flags. Older logs do not say whether a remembered type is known.
UNIT_LISTS = (("enemies", (5,), 3), ("remembered", (6, 7), 4))
#: The comparison with the state keeps frames, units and places in 32 bits.
LARGEST = 2**31 - 1


def malformed(lines_by_team: Mapping[int, Sequence[Event]]) -> list[str]:
    """The records the comparison with the state reads and could not use."""
    return [
        f"general of team {team}: {line.kind} at {_when(line)}: {problem}"
        for team, lines in lines_by_team.items()
        for line in lines
        if line.kind in ("general_decision", "general_inputs", "ping")
        and (problem := _problem(line))
    ]


def _when(line: Event) -> str:
    return f"frame {line.frame}" if line.kind == "ping" else f"moment {line.moment!r}"


def _problem(line: Event) -> str | None:
    if line.kind == "ping":
        at_place = all(is_number(value) and abs(value) <= LARGEST for value in (line.x, line.z))
        return None if at_place else f"the place is {line.x!r}, {line.z!r}"
    if not is_frame(line.moment):
        return "the moment is no frame"
    if line.kind == "general_inputs":
        if not _is_grid(line.grid):
            return "the grid is not a number per channel and cell"
        return _units_problem(line)
    if not isinstance(line.tick, bool):
        return f"the tick is {line.tick!r}"
    kinds = line.kinds or []
    if not isinstance(kinds, list) or not all(isinstance(kind, str) for kind in kinds):
        return f"the kinds are {kinds!r}"
    return None


def _units_problem(line: Event) -> str | None:
    if line.enemies is None and line.remembered is None:  # a log from before they were listed
        return None
    for name, sizes, first_flag in UNIT_LISTS:
        units = getattr(line, name)
        if not isinstance(units, list):
            return f"{name} is {reprlib.repr(units)}, not a list"
        for unit in units:
            if not _is_unit(unit, sizes, first_flag):
                return f"{name} holds {reprlib.repr(unit)}, not a unit"
    return None


def _is_unit(unit: Any, sizes: tuple[int, ...], first_flag: int) -> bool:
    return (
        isinstance(unit, list)
        and len(unit) in sizes
        and all(is_whole(value) and abs(value) <= LARGEST for value in unit)
        and all(value in (0, 1) for value in unit[first_flag:])
    )


def _is_grid(grid: Any) -> bool:
    try:
        return decode(grid).size == len(general.CHANNELS) * general.CELLS
    except TypeError, ValueError:  # not text, or cut within a number or its base64
        return False


def grids_by_moment(lines: Sequence[Event]) -> dict[int, Any]:
    """The logged inputs of the decisions, without those of no usable moment."""
    return {
        line.moment: line.grid
        for line in lines
        if line.kind == "general_inputs" and is_frame(line.moment)
    }


def classes_problem(decision: Event) -> str | None:
    """What keeps the classes of a decision from being read by name, None when nothing does."""
    if not isinstance(decision.classes, list):
        return f"the classes are {decision.classes!r}, not a list"
    names = [item.get("class") if isinstance(item, Mapping) else None for item in decision.classes]
    unknown = [name for name in names if name not in general.PLACED_CLASSES]
    if unknown:
        return f"a class is {unknown[0]!r}, not one the general places"
    if len(set(names)) < len(names):
        return f"a class is there twice among {names}"
    return None


def finite_array(values: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    """`values` as an array, None unless they are finite numbers of `shape`: the library
    writes a number that is not finite as null."""
    if _has_bool(values):  # which NumPy would take for a number among others
        return None
    try:
        array = np.asarray(values)
    except ValueError:  # lists of different lengths
        return None
    if array.shape != shape or array.dtype.kind not in "iuf":
        return None
    array = array.astype(np.float64)
    return array if np.isfinite(array).all() else None


def _has_bool(values: Any) -> bool:
    if not isinstance(values, list):
        return isinstance(values, bool)
    kinds = set(map(type, values))
    return bool in kinds or (list in kinds and any(map(_has_bool, values)))


def is_frame(value: Any) -> bool:
    return is_whole(value) and 0 <= value <= LARGEST
