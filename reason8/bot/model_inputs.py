"""The decision table's inputs as the library computed them in a game, checked against the
state export of the same game.

With the neural policy (``reason8/policy.r8onnx`` in the AI folder) our library logs the
vector of the decision table's inputs it gives the policy for every fourth decision of a
team, from the first (``LogInputs`` in ``ai/native/NextOrder.cpp``): every name, every
number but zero, ``?`` for a missing one::

    Reason8 next order: team 2: frame 913: armck 1234 construction: inputs faction=Armada;
    map=Supreme Isthmus v2.1; position=P3; role=front; step_idx=7; ...

`compare` computes the same inputs again from what `reason8 bot check` has besides the log,
as the decision table defines them (``docs/reference/context-dataset.md``), and
counts where the two differ:

- the economy: the last resource line of the state export before the decision's frame
  (the table's ``state_frame``), as the export wrote it;
- the team's units, finished and under construction, by type: the export's ``created``,
  ``finished``, ``given`` and ``destroyed`` lines before that frame;
- the build power of the team's finished builders by kind, and of the idle ones: the
  build power and kind of each builder type from the definition's ``builders``, and a
  builder idle from its export ``idle`` line until the bot's next order to it in the log
  (the model's when it was given, whether or not it was then carried out) or until the
  library gave its order again after a D-gun shot (``given_again``);
- the builder: its kind, whether it moves and its build power from ``builders``, its
  type from its name;
- the order history: the bot's orders in the log (the model's from when they were given,
  whatever became of them, and BARb's), counted and cut into steps as the table does;
- the start: the faction of the team's commander, the replay's map, and the start
  position nearest to the commander's start in the map list's layout for two teams of
  eight, with its role;
- the time: the frame over 30.

Skill is chosen, not computed, and is only reported. The inputs compared, their kinds and
the builders' facts are those of the definition of the inputs and answers the models share
(`reason8.context.inputs_and_answers`); both rows are encoded as it encodes them
(`Input.encode`) and compared too.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from reason8.bot import engine_log, events
from reason8.bot.events import Event
from reason8.context.inputs_and_answers import CATEGORICAL, InputsAndAnswers

MISSING = "?"
START = "<start>"
OTHER = "other"
STEP_FRAMES = 6
JOBS = ("assist", "reclaim", "repair", "resurrect")
KINDS = ("commander", "factory", "construction", "tower", "other")
ECONOMY = (
    "metal",
    "metal_storage",
    "metal_income",
    "metal_expense",
    "energy",
    "energy_storage",
    "energy_income",
    "energy_expense",
)
FACTIONS = {"arm": "Armada", "cor": "Cortex", "leg": "Legion"}
#: The usual metal spots, and with them the bot's start positions, come from games of two
#: teams of this many players (`reason8.bot.build.TEAM_SIZE`).
TEAM_SIZE = 8
#: The records that begin a unit's batch of orders or tell which of its orders were not sent.
BATCH_KINDS = frozenset(
    {"order", "order_wait", "tower_on_fight", "queued_left_out", "batch_not_sent"}
)
#: Numbers closer than this are the same (the log writes 9 significant digits).
TOLERANCE = 1e-4


def unit_type(unit: str) -> str:
    return unit[3:] if unit[:3] in FACTIONS else unit


def parse_inputs(text: str) -> dict[str, Any]:  # the engine log's inputs line
    """The ``name=value; ...`` part of an inputs line: numbers as floats, names as text,
    None for a missing input."""
    inputs: dict[str, Any] = {}
    for part in text.split("; "):
        name, _, value = part.partition("=")
        if value == MISSING:
            inputs[name] = None
            continue
        try:
            inputs[name] = float(value)
        except ValueError:
            inputs[name] = value
    return inputs


class History:
    """The bot's orders so far, as the library counts them (``OrderHistory`` in
    ``ai/native/ModelInputs.h``), computed again from the log."""

    def __init__(self) -> None:
        self.orders = 0
        self.steps = 0
        self.last: tuple[str, int] | None = None
        self.previous_step = START
        self.by_answer: Counter[str] = Counter()
        self.builder_previous: dict[int, str] = {}

    def record(self, unit_id: int, answer: str, frame: int) -> None:
        if answer == "reclaim_unit":  # the table has both reclaims under one name
            answer = "reclaim"
        if not (self.last and self.last[0] == answer and frame - self.last[1] <= STEP_FRAMES):
            self.steps += 1
            self.previous_step = answer
        self.last = (answer, frame)
        self.orders += 1
        self.by_answer[answer] += 1
        self.builder_previous[unit_id] = answer

    def inputs(self, unit_id: int, types: Sequence[str]) -> dict[str, Any]:
        ordered: Counter[str] = Counter()
        for answer, count in self.by_answer.items():
            if answer in JOBS:
                ordered[answer] += count
            else:
                kind = unit_type(answer)
                ordered[kind if kind in types else OTHER] += count
        return {
            "step_idx": float(self.steps),
            "decision_index": float(self.orders),
            "previous_1": self.previous_step,
            "builder_previous": self.builder_previous.get(unit_id, START),
            **{f"ordered_{name}": float(ordered[name]) for name in (*types, *JOBS)},
        }


def _records(items: Iterable[Event | str]) -> list[Event]:
    """The records of the next order among `items`: records, or a team's ``Reason8 next
    order`` lines of an engine log."""
    found = engine_log.records(items, engine_log.next_order)
    return [event for event in found if event.kind in events.NEXT_ORDER_KINDS]


def _decided(event: Event) -> bool:
    """The model chose an order, at the first draw of a decision."""
    return event.kind == "decision" and event.outcome == "model_chose" and not event.again


def _left_to_barb(event: Event) -> bool:
    return event.kind == "decision" and event.outcome in (
        "below_threshold",
        "nothing_possible",
        "no_answers",
    )


def logged_decisions(items: Iterable[Event | str]) -> list[dict]:
    """The logged inputs of one team's decisions (its records, or its ``Reason8 next order:
    team N:`` lines without that prefix), each with the history the bot's orders before it
    give."""
    history = History()
    snapshot: tuple[int, History] | None = None
    decisions = []
    for event, order in _with_history(_records(items)):
        if order is not None:
            history.record(*order)
        if event is None:
            continue
        if event.kind == "inputs":
            decisions.append(
                {
                    "frame": event.frame,
                    "unit": event.unit_def,
                    "unit_id": event.unit,
                    "kind": event.builder_kind,
                    "logged": events.numbers(event.inputs),
                    "history": snapshot[1] if snapshot and snapshot[0] == event.unit else None,
                }
            )
        elif _decided(event) or _left_to_barb(event):
            snapshot = (event.unit, _copy(history))
    return decisions


def _with_history(
    records: list[Event],
) -> Iterator[tuple[Event | None, tuple[int, str, int] | None]]:
    """Each record with the order that enters the library's history with it, as (unit,
    answer, frame), or None: the model's orders as they are given (``RecordGiven`` in
    ``ai/native/NextOrder.cpp``), and BARb's. For a library that wrote no ``order`` records,
    the orders `_with_orders` finds.

    The library writes a batch's orders before it sends them, and then the ones it did not
    send. Older libraries did not write that the first order was not sent: they sent none
    of the batch, which counts here as given."""
    if _wrote_no_orders(records):
        yield from _with_orders(records)
        return
    not_sent = _not_sent(records)
    for index, event in enumerate(records):
        given = event.kind == "order" and index not in not_sent
        if given or event.kind == "barb_ordered":
            yield event, (event.unit, event.answer, event.frame)
        else:
            yield event, None


def _wrote_no_orders(records: Sequence[Event]) -> bool:
    """Whether the library that logged `records` is older than the ``order`` records. Every
    library with an event file writes them, so a file without one is of a team that gave no
    order. Only its records name the AI (`reason8.bot.engine_log` gives -1)."""
    return all(event.ai < 0 and event.kind != "order" for event in records)


def _not_sent(records: Sequence[Event]) -> set[int]:
    """The indices of the ``order`` records in `records` whose orders were never sent."""
    not_sent: set[int] = set()
    batches: defaultdict[int, dict[int, int]] = defaultdict(dict)
    for index, event in enumerate(records):
        batch = batches[event.unit] if event.kind in BATCH_KINDS else {}  # position -> index
        match event.kind:
            case "order":
                position = _batch_position(event)
                if position == 1:
                    batch.clear()
                batch[position] = index
            case "order_wait" | "tower_on_fight":  # the unit's next order, without an ``order``
                batch.clear()
            case "batch_not_sent":
                not_sent.update(batch.values())
            case "queued_left_out" if event.position is not None:
                left_out = batch.get(_batch_position(event))
                if left_out is not None:
                    not_sent.add(left_out)
            case "queued_left_out":  # an older library's: which of two alike is not known
                alike = [
                    queued
                    for position, queued in batch.items()
                    if position > 1
                    and records[queued].answer == event.answer
                    and queued not in not_sent
                ]
                not_sent.update(alike[-1:])
    return not_sent


def _batch_position(event: Event) -> int:
    """The position in its batch of the order an event tells of: 1, the first, when it has
    none, as `reason8.bot.next_order` reads it. Raises ValueError for one that is no
    position."""
    if event.position is None:
        return 1
    # `type` rather than `isinstance`: JSON's true is no position
    if type(event.position) is not int or event.position < 1:
        raise ValueError(
            f"frame {event.frame}: the position {event.position!r} of unit {event.unit}'s "
            f"{event.kind} is not a whole number from 1"
        )
    return event.position


def _with_orders(
    records: list[Event],
) -> Iterator[tuple[Event | None, tuple[int, str, int] | None]]:
    """Each record with the order of the bot that the library records just before it, as
    (unit, answer, frame), or None. BARb's orders are recorded at once.

    The model's are given at the next decision, BARb order or frame, unless the script
    reports in the same frame that they could not be given (``Failed`` in
    ``ai/native/NextOrder.cpp``): what makes a builder busy."""
    pending: tuple[int, str, int] | None = None
    for event in records:
        order = None
        framed = event.frame >= 0
        later = framed and pending is not None and event.frame > pending[2]
        if pending is not None and (later or _decided(event) or event.kind == "barb_ordered"):
            order, pending = pending, None
        if _decided(event):
            pending = (event.unit, event.answer, event.frame)
        elif event.kind == "barb_ordered":
            if order is not None:
                yield event, order  # the model's pending order first
                order = None
            yield event, (event.unit, event.answer, event.frame)
            continue
        elif (
            event.kind == "not_carried_out"
            and event.then == "left_to_BARb"
            and pending
            and pending[0] == event.unit
            and pending[2] == event.frame
        ):
            pending = None
        yield event, order
    if pending is not None:
        yield None, pending  # given at the end of the log


def _copy(history: History) -> History:
    copy = History()
    copy.orders, copy.steps, copy.last = history.orders, history.steps, history.last
    copy.previous_step = history.previous_step
    copy.by_answer = Counter(history.by_answer)
    copy.builder_previous = dict(history.builder_previous)
    return copy


class GameState:
    """One team's state from the state export, read forward in frame order: the
    resources of the last line, the units by id and which of them are idle."""

    def __init__(self, records: Sequence[dict], team: int) -> None:
        self.records = [record for record in records if record.get("t") != "header"]
        header = next((record for record in records if record.get("t") == "header"), {})
        self.names: dict[str, str] = header.get("unitdefs", {})
        self.team = team
        self.position = 0
        self.resources: list | None = None
        self.units: dict[int, tuple[str, bool]] = {}  # id -> (name, finished)
        self.idle: set[int] = set()

    def advance(self, before_frame: int) -> None:
        """Apply every record of a frame before `before_frame`."""
        while self.position < len(self.records):
            record = self.records[self.position]
            if record.get("f", 0) >= before_frame:
                return
            self.position += 1
            self._apply(record)

    def _apply(self, record: dict) -> None:
        kind = record["t"]
        if kind == "r":
            row = next((row for row in record["teams"] if row[0] == self.team), None)
            if row is not None:
                self.resources = row
            return
        if kind not in ("created", "finished", "given", "destroyed", "idle"):
            return
        unit_id = record["u"]
        name = self.names.get(str(record.get("d")), str(record.get("d")))
        ours = record.get("team") == self.team
        if kind == "created" and ours:
            self.units[unit_id] = (name, False)
        elif kind == "finished" and unit_id in self.units:
            self.units[unit_id] = (self.units[unit_id][0], True)
        elif kind == "given":
            if ours:
                self.units[unit_id] = (name, True)
            else:
                self.units.pop(unit_id, None)
                self.idle.discard(unit_id)
        elif kind == "destroyed":
            self.units.pop(unit_id, None)
            self.idle.discard(unit_id)
        elif kind == "idle" and ours:
            self.idle.add(unit_id)


def expected_inputs(
    decision: dict,
    state: GameState,
    definition: InputsAndAnswers,
    types: Sequence[str],
    start: Mapping[str, Any],
) -> dict[str, Any]:
    """The inputs of one logged decision as the decision table would have them."""
    frame = decision["frame"]
    state.advance(frame)  # the table's state frame is the frame before the order
    expected: dict[str, Any] = {**start, "time_s": frame / 30}
    if decision["history"] is not None:
        expected |= decision["history"].inputs(decision["unit_id"], types)
    builder = definition.builders.get(decision["unit"])
    expected["builder_kind"] = decision["kind"] if builder is None else builder["kind"]
    expected["builder_role"] = unit_type(decision["unit"])
    if builder is not None:
        expected["builder_moves"] = float(builder["moves"])
        expected["builder_build_power"] = float(builder["build_power"])
    if state.resources is not None:
        # the line's first numbers after the team; later state formats add more after them
        economy = state.resources[1 : 1 + len(ECONOMY)]
        expected |= {name: float(value) for name, value in zip(ECONOMY, economy, strict=True)}
    done = Counter({name: 0 for name in types})
    building = Counter({name: 0 for name in types})
    team_power = dict.fromkeys(KINDS, 0.0)
    idle_power = dict.fromkeys(KINDS, 0.0)
    for unit_id, (name, finished) in state.units.items():
        kind = unit_type(name)
        kind = kind if kind in types else OTHER
        if not finished:
            building[kind] += 1
            continue
        done[kind] += 1
        entry = definition.builders.get(name)
        if entry is not None and entry["build_power"] > 0:
            team_power[entry["kind"]] += entry["build_power"]
            if unit_id in state.idle:
                idle_power[entry["kind"]] += entry["build_power"]
    for name in types:
        expected[f"own_done_{name}"] = float(done[name])
        expected[f"own_building_{name}"] = float(building[name])
    expected["team_build_power"] = sum(team_power.values())
    expected["idle_build_power"] = sum(idle_power.values())
    for kind in KINDS:
        expected[f"team_build_power_{kind}"] = team_power[kind]
        expected[f"idle_build_power_{kind}"] = idle_power[kind]
    return expected


def start_of(
    records: Sequence[dict],
    team: int,
    definition: InputsAndAnswers,
    map_name: str | None,
    map_list: Mapping | None,
) -> dict[str, Any]:
    """Faction, map, position and role of a team as the table finds them: the faction of
    its commander, and the start position nearest to where the commander was created, in
    the map list's layout for two teams of `TEAM_SIZE`, with its role."""
    names = next((r for r in records if r.get("t") == "header"), {}).get("unitdefs", {})
    found: dict[str, Any] = {"map": map_name}
    start = None
    for record in records:
        if record.get("t") == "created" and record.get("team") == team:
            name = names.get(str(record.get("d")), "")
            if definition.builders.get(name, {}).get("kind") == "commander":
                found["faction"] = FACTIONS.get(name[:3])
                start = (record["x"], record["z"])
                break
    metadata = (map_list or {}).get(map_name)
    layout = (
        metadata.start_positions.layout_for(2, TEAM_SIZE)
        if metadata is not None and metadata.start_positions is not None
        else None
    )
    if layout is not None and start is not None:
        point = min(
            (point for side in layout.sides for point in side),
            key=lambda point: (point.x - start[0]) ** 2 + (point.z - start[1]) ** 2,
        )
        found["position"], found["role"] = point.id, point.role
    return found


def same(logged: Any, expected: Any) -> bool:
    if isinstance(logged, float) and isinstance(expected, float):
        return math.isclose(logged, expected, rel_tol=TOLERANCE, abs_tol=TOLERANCE)
    return logged == expected


def compare(
    lines: Sequence[Event | str],
    records: Sequence[dict],
    team: int,
    definition: InputsAndAnswers,
    *,
    map_name: str | None = None,
    map_list: Mapping | None = None,
) -> dict:
    """How one team's logged inputs differ from the inputs computed again (see the module).

    `lines` are the team's records (or its ``Reason8 next order`` messages without their
    ``team N:`` prefix), in the order written; `records` the state file's records
    (`read_records` with snapshots, for the resource lines); `map_name` the replay's map."""
    decisions = logged_decisions(lines)
    types = [
        feature.name.removeprefix("own_done_")
        for feature in definition.inputs
        if feature.name.startswith("own_done_")
    ]
    state = GameState(records, team)
    team_start = start_of(records, team, definition, map_name, map_list)
    # the bot's orders make its builders busy, as the library applies them
    busy = sorted(_orders(lines))
    differing: Counter[str] = Counter()
    largest: dict[str, float] = {}
    examples: dict[str, list] = {}
    rows_equal = 0
    compared = 0
    skill: set[float] = set()
    for decision in decisions:
        while busy and busy[0][0] < decision["frame"]:
            state.advance(busy[0][0] + 1)
            state.idle.discard(busy.pop(0)[1])
        expected = expected_inputs(decision, state, definition, types, team_start)
        logged = decision["logged"]
        if isinstance(logged.get("skill"), float):
            skill.add(logged["skill"])
        compared += 1
        row_logged = definition.encode(
            {name: logged.get(name, 0.0) for name in _names(definition)} | _missing(logged)
        )
        row_expected = definition.encode(
            {
                name: logged.get("skill") if name == "skill" else expected.get(name)
                for name in _names(definition)
            }
        )
        equal = True
        for feature, left, right in zip(definition.inputs, row_logged, row_expected, strict=True):
            if feature.name == "skill" or (math.isnan(left) and math.isnan(right)) or left == right:
                continue
            equal = False
            name = feature.name
            differing[name] += 1
            value = (
                logged.get(name, 0.0 if feature.type != CATEGORICAL else None),
                expected.get(name),
            )
            if feature.type != CATEGORICAL and None not in value:
                largest[name] = max(largest.get(name, 0.0), abs(value[0] - value[1]))
            examples.setdefault(name, [])
            if len(examples[name]) < 3:
                examples[name].append(
                    {"frame": decision["frame"], "logged": value[0], "expected": value[1]}
                )
        rows_equal += equal
    return {
        "decisions_logged": compared,
        "rows_equal": rows_equal,
        "inputs_differing": dict(differing.most_common()),
        "largest_difference": {name: round(value, 4) for name, value in sorted(largest.items())},
        "examples": examples,
        "skill": sorted(skill),
        "start": team_start,
    }


#: The inputs of the order history a check fails on, and the largest share of a game's
#: decisions in which one may differ. Both sides count the same orders: 0 in a sound game.
HISTORY = ("step_idx", "previous_1")
HISTORY_LIMIT = 0.01
#: The same for the team's resources. The most in 98 games was 1.03%, of the energy income.
ECONOMY_LIMIT = 0.05


def errors(reports: Mapping[int, Mapping[str, Any]]) -> list[str]:
    """What a game's check fails on, from its teams' `compare`. One library plays every team,
    so the shares are over all of them. The other inputs are only reported: finished
    aircraft differ in up to 13% of a healthy game's decisions."""
    decisions = sum(report["decisions_logged"] for report in reports.values())
    differing: Counter[str] = Counter()
    for report in reports.values():
        differing.update(report["inputs_differing"])
    return [
        f"model input {name} differs in {differing[name]} of {decisions} decisions, "
        f"over {limit:.0%}"
        for names, limit in ((HISTORY, HISTORY_LIMIT), (ECONOMY, ECONOMY_LIMIT))
        for name in names
        if differing[name] > limit * decisions
    ]


def _names(definition: InputsAndAnswers) -> list[str]:
    return definition.names


def _missing(logged: Mapping[str, Any]) -> dict[str, Any]:
    return {name: None for name, value in logged.items() if value is None}


def _orders(items: Iterable[Event | str]) -> list[tuple[int, int]]:
    """(frame, unit) of every order of the bot that the library records, and of every order
    it gave again: the builder works again, on an order the history already has."""
    records = _records(items)
    given = [(order[2], order[0]) for _, order in _with_orders(records) if order is not None]
    return given + [(event.frame, event.unit) for event in records if event.kind == "given_again"]
