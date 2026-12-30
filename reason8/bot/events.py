"""What our library did in a game, as typed records: read from its event file, or, for a game
without one, from the engine log.

The library writes one JSON object per line to ``reason8/events/<UTC start>_<pid>_<AI>.jsonl``
in the engine's writable data directory (a headless run's folder), one file per game for
all the AIs of the library in the process (``ai/native/Events.h``; the schema is
``docs/reference/event-file.md``). Every line has the header ``v``, ``frame``, ``team``,
``ai`` and ``kind``, then the fields of its kind (`KINDS`). An archived game's file can be
gzipped (``.jsonl.gz``).

`read_file` reads a file into records of the class of their kind (`RECORDS`): a field that
the line leaves out is None, and one this reader does not know is recorded in
`unknown_fields`. A line of a kind it does not know, one of a newer schema version than
`SCHEMA_VERSION`, and one that is damaged or was cut off by a crash are skipped and
counted, so that the library and the reader can change independently; `reason8 bot check`
fails a game with any of them, or with a file that does not name its AI. `load` gives one
game's records the same way whatever their source: the event file when the game has one,
else the engine log through `reason8.bot.engine_log`, whose parsers make the same records
from the text lines of libraries that wrote no file.
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import math
import re
import sys
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

#: The schema version this reader knows: lines of a newer one are skipped.
SCHEMA_VERSION = 1
#: The state format of a model whose ``model`` record names none: units that move placed
#: by the 5 s snapshots, no health of finished structures.
SNAPSHOT_STATE_FORMAT = 7
#: Where the library writes its files, under the engine's writable data directory.
DIRECTORY = Path("reason8") / "events"
SUFFIX = ".jsonl"
#: The ending of an event file that was gzipped to archive its game.
GZIP_SUFFIX = f"{SUFFIX}.gz"
#: The library's own list (``REASON8_EVENT_KINDS``), which a test checks this one against.
NATIVE_HEADER = Path(__file__).resolve().parents[2] / "ai" / "native" / "Events.h"

GOVERNOR_COUNTERS = (
    "seen",
    "sent_at_once",
    "sent_later",
    "deferred",
    "collapsed",
    "withdrawn",
    "expired",
    "dropped",
    "failed",
    "actions",
    "worst_delay",
    "held",
)

#: Every kind of line and its fields, as the library writes them.
KINDS: dict[str, tuple[str, ...]] = {
    "file": ("schema", "short_name", "engine", "built_for", "started", "pid", "cap_bytes"),
    "start": ("short_name", "engine", "built_for", "options"),
    "notice": ("code", "text"),
    "model": (
        "role",
        "name",
        "file",
        "sha256",
        "bytes",
        "read_seconds",
        "megabytes",
        "weights",
        "answers",
        "inputs",
        "skill",
        "skill_source",
        "batch_cap",
        "metal_spots",
        "first_spot_metal",
        "reaction_band",
        "state_format",
        "map_awareness",
    ),
    "factory_counts": ("file", "unit_types"),
    "start_position": ("map", "x", "z", "position", "role", "usual_spots", "distance", "reach"),
    "governor_mode": ("mode", "band", "revision", "control"),
    "governor_minute": (
        "minute",
        "part",
        *GOVERNOR_COUNTERS,
        "action_frames",
        "by_recipient",
    ),
    "governor_total": (
        *GOVERNOR_COUNTERS,
        "by_topic",
        "not_governed",
    ),
    "state": (
        "wind",
        "metal",
        "metal_storage",
        "metal_income",
        "metal_expense",
        "energy",
        "energy_storage",
        "energy_income",
        "energy_expense",
        "standing",
    ),
    "reaction_wait": ("unit", "frames"),
    "contact": ("contact_frame", "what"),
    "decision": (
        "unit",
        "unit_def",
        "builder_kind",
        "x",
        "z",
        "again",
        "outcome",
        "answer",
        "p",
        "candidates",
        "possible",
        "answers",
        "top",
        "held_back",
    ),
    "batch_choice": ("unit", "unit_def", "builder_kind", "position", "outcome", "answer", "p"),
    "batch_follows": ("unit", "position", "follows", "dx", "dz", "placed", "stop", "ends"),
    "batch_ended": ("unit", "position", "answer", "why", "reason"),
    "not_carried_out": ("unit", "unit_def", "builder_kind", "answer", "reason", "code", "then"),
    "not_tried": ("unit", "answer", "draws"),
    "fell_back": ("unit", "unit_def", "builder_kind", "answer", "p", "tried", "possible"),
    "order": (
        "unit",
        "unit_def",
        "builder_kind",
        "answer",
        "position",
        "command",
        "built",
        "units",
        "x",
        "z",
        "target",
        "spot",
        "place",
    ),
    "order_wait": ("unit", "unit_def", "builder_kind", "frames"),
    "tower_on_fight": ("unit", "unit_def", "builder_kind"),
    "rezbot_woken": ("unit", "unit_def", "builder_kind"),
    "queued_left_out": ("unit", "answer", "position"),
    "batch_not_sent": ("unit", "answer"),
    "carried_out": ("unit", "unit_def", "builder_kind", "answer", "chosen_frame", "queued"),
    "order_ended": ("unit", "unit_def", "builder_kind", "answer", "end", "lasted"),
    "placed_again": (
        "unit",
        "unit_def",
        "builder_kind",
        "answer",
        "attempt",
        "attempts",
        "refused_x",
        "refused_z",
        "x",
        "z",
        "place",
    ),
    "not_placed_again": ("unit", "answer", "reason", "code"),
    "given_again": ("unit", "unit_def", "builder_kind"),
    "barb_ordered": ("unit", "unit_def", "builder_kind", "answer"),
    "stands_nowhere": ("unit_def",),
    "inputs": ("unit", "unit_def", "builder_kind", "inputs"),
    "entities": ("unit", "unit_def", "builder_kind", "centre", "units", "features", "spots"),
    "decision_times": (
        "final",
        "decisions",
        "median_ms",
        "p99_ms",
        "max_ms",
        "frames",
        "frame_median_ms",
        "frame_p99_ms",
        "frame_max_ms",
        "search_places",
        "search_ms",
        "empty_ring_places",
        "empty_ring_ms",
        "search_refused",
        "searches_skipped",
    ),
    "policy_times": ("gather_ms", "network_ms", "decisions"),
    "slow_decision": (
        "unit",
        "unit_def",
        "builder_kind",
        "ms",
        "ended_ms",
        "decided_ms",
        "prepared_ms",
        "fell_back_ms",
        "batched_ms",
        "given_ms",
        "search_ms",
        "search_places",
        "write_ms",
        "draws",
        "answer",
    ),
    "army_base": ("x", "z"),
    "threat_begins": ("threat", "threat_kind", "first_frame", "x", "z", "reaction_s"),
    "threat_over": ("threat", "threat_kind", "decisions", "answers"),
    "gesture": ("open", "threats", "position", "answer", "drawn", "probabilities", "threat", "ms"),
    "army_inputs": (
        "centre",
        "moment",
        "threats",
        "base",
        "has_vector",
        "vector_age",
        "numeric",
        "categorical",
        "army",
        "enemies",
        "hurt",
        "remembered",
        "allies",
    ),
    "answer_waits": ("threat", "answer", "until"),
    "answer_given": (
        "threat",
        "threat_kind",
        "members",
        "answer",
        "units",
        "x",
        "z",
        "command",
        "decided_frame",
        "after_frames",
        "unreachable",
        "skipped",
        "moved",
    ),
    "answer_not_given": ("threat", "answer", "skipped"),
    "hand_back": ("threat", "threat_kind", "units", "why", "gone", "with_barb"),
    "hand_over": ("threat", "threat_kind", "units", "to"),
    "army_times": ("mean_ms", "max_ms", "decisions"),
    "army_totals": (
        "threats",
        "moments",
        "moments_by_event",
        "group_events",
        "gestures",
        "passed",
        "handed_over",
        "taken",
        "handed_back",
        "gone",
        "taken_by_barb",
        "held_at_end",
        "mean_ms",
        "max_ms",
        "steps",
    ),
    "army_control": ("mode",),
    "control_taken_late": ("unit", "unit_def", "task_type", "withdrawn"),
    "control_left": ("unit", "unit_def", "task_type"),
    "control_foreign": ("unit", "topic", "order"),
    "control_gesture": ("command", "queued", "orders", "given", "unreachable"),
    "control_minute": (
        "minute",
        "part",
        "units",
        "taken",
        "left",
        "gone",
        "withdrawn",
        "foreign_orders",
        "foreign_settings",
        "move_failed",
    ),
    "control_totals": (
        "taken",
        "left",
        "gone",
        "held_at_end",
        "withdrawn",
        "foreign_orders",
        "foreign_settings",
        "move_failed",
        "gestures",
        "orders_given",
    ),
    "general_models": (
        "folder",
        "manifest_sha256",
        "general_sha256",
        "starts",
        "across_team",
        "across_spot",
        "retreat_cut",
        "retreat_cut_source",
        "log_inputs",
        "push_cut",
    ),
    "general_explore": (
        "mode",
        "seed",
        "strengths",
        "block_frames",
        "first_frame",
        "end_frame",
    ),
    "general_decision": (
        "moment",
        "tick",
        "kinds",
        "army_metal",
        "army_units",
        "explore_block",
        "explore_control",
        "explore_draw",
        "push_chance",
        "push_last",
        "push_target",
        "push_x",
        "push_z",
        "classes",
        "orders",
        "kept",
        "on_the_way",
        "reassigned",
        "first_orders",
        "sent_elsewhere",
        "sent_again",
        "sent",
        "held",
        "ms",
    ),
    "general_inputs": (
        "moment",
        "grid",
        "enemies",
        "remembered",
    ),
    "general_gesture_resolved": (
        "decision",
        "gesture",
        "held",
        "sent_later",
        "replaced",
        "gone",
    ),
    "general_minute": (
        "minute",
        "units",
        "metal_own_half",
        "metal_middle",
        "metal_enemy_half",
        "class_units",
        "class_metal_own_half",
        "class_metal_middle",
        "class_metal_enemy_half",
        "never_ordered",
        "never_placed",
        "idle_60s",
        "decisions",
        "ticks",
        "events",
        "gestures",
        "orders",
        "sent_at_once",
        "held",
        "sent_later",
        "replaced",
        "reassigned",
        "first_orders",
        "sent_elsewhere",
        "sent_again",
        "mean_ms",
        "max_ms",
        "slow",
    ),
    "general_times": (
        "decisions",
        "mean_ms",
        "median_ms",
        "p99_ms",
        "max_ms",
        "slow",
        "gestures",
        "orders",
        "sent_at_once",
        "held",
        "sent_later",
        "replaced",
        "reassigned",
        "first_orders",
        "sent_elsewhere",
        "sent_again",
    ),
    "general_retreats": (
        "started",
        "returned",
        "lost",
        "failed",
        "at_end",
        "unit_seconds",
        "trigger",
        "cut",
        "checks",
        "rated",
        "mean_ms",
        "max_ms",
    ),
    "general_retreat_inputs": ("moment", "unit", "risk", "inputs"),
    "general_threat": ("moment", "threat_frame", "own", "x", "z", "metal", "enemies"),
    "structure_forgotten": (
        "moment",
        "unit",
        "unit_def",
        "x",
        "z",
        "until",
        "half",
        "under_water",
        "ground",
        "sonar",
        "cell",
        "cells",
    ),
    "slow_retreat": (
        "ms",
        "units_ms",
        "neighbours_ms",
        "rate_ms",
        "log_ms",
        "orders_ms",
        "units",
        "rated",
        "neighbours",
        "sent",
    ),
    "pings_state": ("on", "text"),
    "ping": ("ping", "label", "x", "z"),
    "ping_held_back": ("ping", "limit", "x", "z"),
    "general_ping_eval": (
        "moment",
        "probs",
        "cells",
        "ping",
        "cell",
        "p",
        "limit",
        "label",
        "x",
        "z",
    ),
    "tech_role": ("position", "x", "z", "distance", "was"),
    "unit_given": ("unit_kind", "unit", "unit_def", "to", "to_role", "paid", "made", "given"),
    "unit_not_given": ("unit_kind", "unit", "unit_def", "to", "gives_up"),
    "payment_sent": ("unit_kind", "unit_def", "to", "to_role", "metal", "stored"),
    "payment_not_sent": ("unit_kind", "unit_def", "to", "metal"),
    "payment_seen": ("unit_kind", "payer", "by", "sent", "received", "price"),
    "unified_model": (
        "tag",
        "sha256",
        "difficulty",
        "skill",
        "temperature",
        "cap_1s",
        "cap_10s",
        "cap_60s_opening",
        "cap_60s",
        "cap_5m",
    ),
    "unified_decision": (
        "action",
        "shift",
        "keeps_selection",
        "units",
        "camera_x",
        "camera_z",
        "camera_distance",
        "camera_jumped",
        "x",
        "z",
        "radius",
        "built",
        "target",
        "orders",
        "given",
        "nothing",
        "decision_ms",
    ),
    "unified_times": (
        "decisions",
        "empty",
        "orders",
        "refused",
        "pauses",
        "failed_runs",
        "median_ms",
        "p99_ms",
        "max_ms",
    ),
    "release": ("lines", "bytes", "flushes", "write_ms", "emit_ms", "dropped"),
    "capped": ("bytes",),
}

#: Kinds only older libraries logged, in engine logs or historical event files.
LEGACY_KINDS: dict[str, tuple[str, ...]] = {
    "opening_over": ("factories", "extractors"),
    "helps_build": ("unit",),
    "on_spot": ("unit", "spot"),
    "model_orders_ended": ("reason", "detail"),
    "fight_over": ("fight", "threat", "threat_kind", "seconds", "big", "tally"),
    "ping_totals": ("pings", "held_back", "fights", "big"),
}
#: Fields only older libraries logged, of kinds that are still logged: whether the general
#: read every minute after the eighteenth as the eighteenth, and the pings that a fixed rule
#: sent about a fight.
LEGACY_FIELDS: dict[str, tuple[str, ...]] = {
    "general_models": ("clamp_game_time",),
    "general_decision": ("clamped",),
    "general_times": ("clamped",),
    "general_minute": ("clamped",),
    "ping": ("fight", "threat", "threat_kind", "after_s", "tally"),
    "ping_held_back": ("fight", "threat", "threat_kind", "tally"),
}

#: The kinds of the builders' next orders: what an older library logged as
#: ``Reason8 next order:``.
NEXT_ORDER_KINDS = frozenset(
    {
        "model",
        "factory_counts",
        "start_position",
        "contact",
        "decision",
        "batch_choice",
        "batch_follows",
        "batch_ended",
        "not_carried_out",
        "not_tried",
        "fell_back",
        "order",
        "order_wait",
        "tower_on_fight",
        "rezbot_woken",
        "opening_over",
        "queued_left_out",
        "batch_not_sent",
        "carried_out",
        "order_ended",
        "placed_again",
        "not_placed_again",
        "given_again",
        "barb_ordered",
        "stands_nowhere",
        "inputs",
        "entities",
        "decision_times",
        "policy_times",
        "slow_decision",
        "helps_build",
        "on_spot",
        "model_orders_ended",
    }
)
#: The kinds of the pings to the team: what an older library logged as ``Reason8 pings:``.
PING_KINDS = frozenset(
    {"pings_state", "ping", "ping_held_back", "general_ping_eval", "fight_over", "ping_totals"}
)
#: The kinds of the army's answers: what an older library logged as ``Reason8 army:``.
ARMY_KINDS = frozenset(
    {
        "army_base",
        "threat_begins",
        "threat_over",
        "gesture",
        "army_inputs",
        "answer_waits",
        "answer_given",
        "answer_not_given",
        "hand_back",
        "hand_over",
        "army_times",
        "army_totals",
        "notice",
    }
)


@dataclass(frozen=True, slots=True)
class Event:
    """One line: where in the game and whose. The class of its kind adds the fields."""

    kind: str
    frame: int
    team: int
    ai: int

    def fields(self) -> dict[str, Any]:
        """The fields of its kind, None for those the line left out."""
        return {
            item.name: getattr(self, item.name)
            for item in dataclasses.fields(self)
            if item.name not in HEADER
        }


HEADER = ("kind", "frame", "team", "ai")


def _record_class(kind: str, names: tuple[str, ...]) -> type[Event]:
    return dataclasses.make_dataclass(
        "".join(part.title() for part in kind.split("_")),
        [(name, Any, field(default=None)) for name in names],
        bases=(Event,),
        frozen=True,
        slots=True,
    )


#: The fields a record of every kind can have.
_FIELDS: dict[str, tuple[str, ...]] = {
    kind: names + LEGACY_FIELDS.get(kind, ()) for kind, names in {**KINDS, **LEGACY_KINDS}.items()
}
#: The record class of every kind.
RECORDS: dict[str, type[Event]] = {
    kind: _record_class(kind, names) for kind, names in _FIELDS.items()
}


def make(kind: str, frame: int = -1, team: int = -1, ai: int = -1, **fields: Any) -> Event:
    """A record of `kind`; fields its kind does not have are left out."""
    names = _FIELDS[kind]
    return RECORDS[kind](
        kind=kind,
        frame=frame,
        team=team,
        ai=ai,
        **{name: value for name, value in fields.items() if name in names},
    )


def once_key(kind: str, fields: Mapping) -> tuple | None:
    """What a team writes one record of kind `kind` for, or None when it may write many.
    A reader that keeps the last record would let a second one hide the first."""
    match kind:
        # the library writes a second one as the unified player takes over
        case "governor_mode" if fields.get("control") == "player":
            return kind, "player"
        case "start" | "governor_mode" | "governor_total":
            return (kind,)
        case "control_totals" | "general_times" | "general_retreats":
            return (kind,)
        case "unified_model" | "unified_times":
            return (kind,)
        case "decision_times" if fields.get("final"):
            return (kind,)
        # the engine log has the action frames of a minute in a record of their own
        case "governor_minute" if fields.get("seen") is not None:
            return kind, fields.get("minute")
    return None


def parse_line(text: str) -> Event | None:
    """One line's record; None for a kind this reader does not know. Raises ValueError for
    a line that `parse_record` does not take."""
    return _event(parse_record(text))


class NewerSchema(ValueError):
    """A line of a schema version this reader does not know."""


def parse_record(text: str) -> dict[str, Any]:
    """One line's object with a whole header: what every reader of an event file takes for
    a record. Raises ValueError for any other line, NewerSchema for one of a newer
    schema."""
    record = json.loads(text)
    if not isinstance(record, dict):
        raise ValueError("not a JSON object")
    # `type` rather than `isinstance`: JSON's true is no team and no frame
    version = record.get("v")
    if type(version) is int and version > SCHEMA_VERSION:
        raise NewerSchema(f"of the newer schema version {version}")
    for name in ("v", "frame", "team", "ai"):
        if type(record.get(name)) is not int:
            raise ValueError(f"the {name} {record.get(name)!r} is not a whole number")
    if version < 1:
        raise ValueError(f"the schema version {version} is unknown")
    if not isinstance(record.get("kind"), str):
        raise ValueError("no kind")
    return record


def _event(record: Mapping) -> Event | None:
    if record["kind"] not in RECORDS:
        return None
    fields = {name: value for name, value in record.items() if name not in ("v", *HEADER)}
    return make(*(record[name] for name in HEADER), **fields)


@dataclass
class EventFile:
    """What one file held, and what of it this reader could not use."""

    path: Path
    events: list[Event] = field(default_factory=list)
    unknown_kinds: Counter = field(default_factory=Counter)
    unknown_fields: Counter = field(default_factory=Counter)
    newer_lines: int = 0  # of a newer schema version, skipped
    bad_lines: int = 0  # not JSON, or without a whole header: a line cut off by a crash
    capped: bool = False  # the library stopped at its size cap

    @property
    def short_name(self) -> str | None:
        first = next((event for event in self.events if event.kind == "file"), None)
        name = first.short_name if first is not None else None
        return name if isinstance(name, str) else None

    @property
    def nameless(self) -> int:
        """1 for a file that does not say whose it is: an empty, damaged or newer one."""
        return int(self.short_name is None)


def read_file(path: Path) -> EventFile:
    """Every record of an event file, plain or gzipped, in the order written."""
    found = EventFile(path)
    opened = gzip.open if path.name.endswith(GZIP_SUFFIX) else open
    try:
        with opened(path, "rb") as lines:
            for raw_line in lines:
                try:
                    text = raw_line.decode("utf-8")
                except UnicodeDecodeError:
                    found.bad_lines += 1
                    continue
                _add_line(found, text)
    except EOFError, gzip.BadGzipFile, zlib.error:
        found.bad_lines += 1  # an archive cut short or damaged: the rest is lost
    return found


def read_text_lines(path: Path) -> Iterator[str]:
    """The lines of an event file as written, plain or gzipped."""
    opened = gzip.open if path.name.endswith(GZIP_SUFFIX) else open
    with opened(path, "rt", encoding="utf-8") as lines:
        yield from lines


def _add_line(found: EventFile, text: str) -> None:
    if not text.strip():
        return
    try:
        record = parse_record(text)
    except NewerSchema:
        found.newer_lines += 1
        return
    except ValueError:
        found.bad_lines += 1
        return
    event = _event(record)
    if event is None:
        found.unknown_kinds[record["kind"]] += 1
        return
    known = _FIELDS[event.kind]
    for name in record:
        if name not in known and name not in ("v", *HEADER):
            found.unknown_fields[f"{event.kind}.{name}"] += 1
    found.capped = found.capped or event.kind == "capped"
    found.events.append(event)


def unread(found: EventFile | GameEvents) -> list[str]:
    """What of the lines of an event file, or of a game's files, this reader did not take."""
    problems = []
    if found.nameless:
        problems.append(f"{found.nameless} files do not name the AI that wrote them")
    if found.bad_lines:
        problems.append(f"{found.bad_lines} lines are damaged or cut off")
    if found.newer_lines:
        problems.append(f"{found.newer_lines} lines are of a newer schema than this check knows")
    if found.unknown_kinds:
        problems.append(f"this check does not know the kinds {dict(found.unknown_kinds)}")
    if found.unknown_fields:
        problems.append(f"this check does not know the fields {dict(found.unknown_fields)}")
    return problems


def write_file(path: Path, events: Iterable[Event]) -> None:
    """Records as an event file, as the library writes it: for tests and fixtures."""
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for event in events:
            line = {"v": SCHEMA_VERSION, "frame": event.frame, "team": event.team, "ai": event.ai}
            line["kind"] = event.kind
            line |= {name: value for name, value in event.fields().items() if value is not None}
            file.write(json.dumps(line, separators=(",", ":")) + "\n")


#: The UTC time a game started, as the engine names its demos
#: (``2026-12-01_09-12-02-251_<map>_<engine>.sdfz``) and the library its event files
#: (``2026-12-01_09-12-01_<pid>_<AI>.jsonl``).
START_TIME = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")
TIME_FORMAT = "%Y-%m-%d_%H-%M-%S"
#: A game's event file starts within this many seconds of its replay.
MATCH_SECONDS = 600
#: The libraries of one game start within this many seconds of each other.
LIBRARY_START_SECONDS = 60


def started(path: Path) -> datetime | None:
    """When the game of an event file or a replay started, from its name."""
    match = START_TIME.match(path.name)
    return datetime.strptime(match.group(1), TIME_FORMAT) if match else None


def event_files(write_dir: Path) -> list[Path]:
    """The event files in an engine's writable data directory, oldest first. Of a file and
    its gzipped copy only the file counts, so that no game is read twice."""
    directory = write_dir / DIRECTORY
    if not directory.is_dir():
        return []
    plain = set(directory.glob(f"*{SUFFIX}"))
    gzipped = {
        path for path in directory.glob(f"*{GZIP_SUFFIX}") if path.with_suffix("") not in plain
    }
    return sorted(plain | gzipped)


def process_of(path: Path) -> str:
    """The process id a file's name holds after its start time."""
    parts = path.name.split("_", 3)
    return parts[2] if len(parts) == 4 else path.name


def find(write_dir: Path, replay: Path | None = None) -> list[Path]:
    """The event files of the game in `write_dir`: all of them when they are of one game
    (a headless run's folder; one file per library, so two builds in one game give two),
    else those of the game whose files started nearest the replay's start, within
    `MATCH_SECONDS`. The files of one game share a process and start within
    `LIBRARY_START_SECONDS` of each other: each library names its file when it starts."""
    files = event_files(write_dir)
    if len(_games(files)) <= 1:
        return files
    replay_time = started(replay) if replay is not None else None
    if replay_time is None:
        return []
    timed = [(path, start) for path in files if (start := started(path)) is not None]
    if not timed:
        return []
    nearest, start = min(timed, key=lambda item: abs((item[1] - replay_time).total_seconds()))
    if abs((start - replay_time).total_seconds()) > MATCH_SECONDS:
        return []
    return next(game for game in _games(files) if nearest in game)


def _games(files: list[Path]) -> list[list[Path]]:
    """`files` (oldest first) parted into games: a file joins the last game of its process
    when it started within `LIBRARY_START_SECONDS` of that game's first file."""
    games: list[list[Path]] = []
    last_of_process: dict[str, list[Path]] = {}
    for path in files:
        start = started(path)
        game = last_of_process.get(process_of(path))
        first = started(game[0]) if game else None
        if (
            game is None
            or start is None
            or first is None
            or ((start - first).total_seconds() > LIBRARY_START_SECONDS)
        ):
            game = []
            games.append(game)
            last_of_process[process_of(path)] = game
        game.append(path)
    return games


@dataclass
class GameEvents:
    """One game's records of our library, in the order it wrote them, and where they came
    from: ``events`` (its event files) or ``engine log`` (the text lines of a library that
    wrote none)."""

    source: str
    paths: list[Path]
    events: list[Event]
    unknown_kinds: Counter = field(default_factory=Counter)
    unknown_fields: Counter = field(default_factory=Counter)
    newer_lines: int = 0
    bad_lines: int = 0
    capped: bool = False
    nameless: int = 0  # files that do not say whose they are

    @property
    def without_file(self) -> bool:
        """A game whose library writes events but wrote no file (``event_file=off``, or a
        folder it could not write): its engine log holds only the library's summaries."""
        return self.source == "engine log" and self._notice("no_event_file")

    @property
    def summaries_only(self) -> bool:
        """Records read from the engine log of a library that reports through its event
        file: the log holds only summaries, whether or not the game has the file."""
        return self.source == "engine log" and (
            self._notice("no_event_file") or self._notice("event_file")
        )

    def _notice(self, code: str) -> bool:
        return any(event.kind == "notice" and event.code == code for event in self.events)

    def of_team(self, team: int) -> list[Event]:
        return [event for event in self.events if event.team == team]

    def by_team(self) -> dict[int, list[Event]]:
        teams: dict[int, list[Event]] = {}
        for event in self.events:
            if event.team >= 0:
                teams.setdefault(event.team, []).append(event)
        return dict(sorted(teams.items()))

    def of_kind(self, *kinds: str) -> Iterator[Event]:
        return (event for event in self.events if event.kind in kinds)

    def summary(self) -> dict[str, Any]:
        """Where the records came from and what could not be read: for a check's output."""
        return {
            "source": self.source,
            "files": [path.name for path in self.paths],
            "events": len(self.events),
            "unknown_kinds": dict(self.unknown_kinds),
            "unknown_fields": dict(self.unknown_fields),
            "newer_lines": self.newer_lines,
            "bad_lines": self.bad_lines,
            "nameless": self.nameless,
            "capped": self.capped,
        }


def from_files(paths: Iterable[Path], short_names: Iterable[str] = ()) -> GameEvents:
    """The records of a game's event files, those of files by other AIs (`short_names`,
    when given) left out. A file that names no AI is kept: it may be one of them."""
    names = set(short_names)
    game = GameEvents("events", [], [])
    for path in paths:
        found = read_file(path)
        if names and found.short_name not in names and not found.nameless:
            continue
        game.paths.append(path)
        game.events += found.events
        game.unknown_kinds += found.unknown_kinds
        game.unknown_fields += found.unknown_fields
        game.newer_lines += found.newer_lines
        game.bad_lines += found.bad_lines
        game.nameless += found.nameless
        game.capped = game.capped or found.capped
    return game


def load(
    infolog: Path,
    short_names: Iterable[str] = (),
    *,
    teams: set[int] | None = None,
    replay: Path | None = None,
    event_paths: Iterable[Path] | None = None,
    engine_log: bool = False,
) -> GameEvents:
    """One game's records: from its event files (`event_paths`, else those found next to
    `infolog`, in the engine's writable data directory) when there are any, else from the
    engine log `infolog` (`reason8.bot.engine_log`); with `engine_log` from the engine log
    whatever there is. `short_names` are the AI's names, in the files and in the log;
    `teams`, when given, keeps the records of those teams (and those of no team)."""
    from reason8.bot import engine_log as log_parsers

    names = tuple(short_names)
    game = None
    if not engine_log:
        paths = list(event_paths) if event_paths is not None else find(infolog.parent, replay)
        if paths:
            game = from_files(paths, names)
            if not game.paths:
                game = None
    if game is None:
        game = GameEvents("engine log", [infolog], log_parsers.read(infolog, names))
    if teams is not None:
        game.events = [event for event in game.events if event.team < 0 or event.team in teams]
    return game


def state_format(events: Iterable[Any], role: str) -> int:
    """The state format of the entities the library gave a team's model of `role`
    (``policy`` or ``army``), from its ``model`` record among `events`; format 7, the 5 s
    snapshots, when no record says, as before a model's file named its format."""
    for event in events:
        if isinstance(event, Event) and event.kind == "model" and event.role == role:
            if event.state_format is not None:
                return int(event.state_format)
    return SNAPSHOT_STATE_FORMAT


def explores(event: Event) -> bool:
    """Whether a line tells of the general's random shifts (``general_explore=blocks``): the
    line that starts them, or a decision with any of their fields."""
    if event.kind != "general_decision":
        return event.kind == "general_explore"
    fields = (event.explore_block, event.explore_control, event.explore_draw)
    classes = event.classes if isinstance(event.classes, list) else []  # a damaged line's
    return any(value is not None for value in fields) or any(
        isinstance(item, Mapping) and "planned" in item for item in classes
    )


def numbers(values: Mapping[str, Any]) -> dict[str, Any]:
    """A mapping's JSON numbers as floats (a whole number reads back as an int), names and
    None as they are."""
    return {
        name: float(value)
        if isinstance(value, int | float) and not isinstance(value, bool)
        else value
        for name, value in values.items()
    }


def is_number(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and abs(value) <= sys.float_info.max
    )


def is_whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_number(value: object) -> bool:
    """True for finite ints and floats, excluding booleans and whole numbers no float holds.
    JSON readers take NaN and infinity too."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def same_value(actual: object, wanted: str | float) -> bool:
    """Whether a logged value is the asked one: the library writes a number with decimals."""
    if actual == wanted:
        return True
    try:
        return math.isclose(float(actual), float(wanted), abs_tol=1e-6)
    except OverflowError, TypeError, ValueError:
        return False
