"""The records of `reason8.bot.events` from the engine log of a game whose library wrote no
event file: an older build, a game from another machine, or one with the AI option
``event_file=off``.

Each text line our library and scripts logged (``Reason8 next order: team N: ...``,
``Reason8 army: ...``, ``Reason8 governor: ...``, ``Reason8 library: ...``,
``Reason8 bot: ...``) becomes the record the event file has for it, with the fields the
text gives; the others are None. Numbers come back as the text rounded them. The lines of
every wording the library has used are read, older ones included; a line no parser knows is
skipped.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from reason8.bot.events import Event, make

#: The name the engine prefixes an AI's lines with when it was built under another short
#: name before the log said so (`reason8.bot.check`).
LOGGED_NAME = "Reason8"
TEAM_LINE = re.compile(r"(Reason8 [a-z ]+): team (-?\d+): (.*)$")
FRAME = re.compile(r"frame (\d+): ")
SECOND = 30

# --- the next order (NextOrder.cpp, next_order.as)
WHO = r"frame (\d+): (\w+) (\d+) (\w+)"  # frame, unit type, unit id, builder kind
DECIDED = re.compile(
    WHO + r": (drawn again: )?(model chose|below threshold|nothing possible|no answers)"
    r"(?:,? (?:best )?(\w+) ([\d.]+))?"
    r"(?:; (\d+) of (\d+) possible of (\d+) at 10% or more)?"
)
NOT_CARRIED_OUT = re.compile(
    WHO + r": cannot carry out (\w+): (.*); "
    r"(left to BARb|drawn again|waits|decided again|falls back|the next one falls back)$"
)
FALLBACK = re.compile(WHO + r": falls back to (\w+) ([\d.]+), .*?(\d+) of (\d+) possible$")
NOT_TRIED = re.compile(r"frame (\d+): \w+ (\d+)(?: \w+)?: (\w+) not tried after (\d+) answers")
NOT_PLACED_AGAIN = re.compile(
    r"frame (\d+): \w+ (\d+)(?: \w+)?: (\w+) not placed again: (.*?)(?:; tried again next frame)?$"
)
ON_SPOT = re.compile(r"frame (\d+): \w+ (\d+): \w+ on (usual spot|BARb's metal spot)")
GAVE = re.compile(
    WHO
    + r": gave (\w+): (build|help build|repair|reclaim unit|reclaim|resurrect|guard)"
    + r"(?: (\w+))?, (.*)$"
)
QUEUED = re.compile(
    WHO
    + r": queued (\w+): (build|help build|repair|reclaim unit|reclaim|resurrect|guard)"
    + r"(?: (\w+))?, (.*); order (\d+) of the batch$"
)
ORDER_END = re.compile(WHO + r": (\w+) ended ([a-z ]+) after (\d+) frames$")
WAITS = re.compile(WHO + r": waits (\d+) s, then the model decides again$")
PLACED_AGAIN = re.compile(
    WHO
    + r": (\w+) placed again, attempt (\d+) of (\d+): nothing started at (-?\d+) (-?\d+); now (.*)$"
)
PLACED_AGAIN_OLD = re.compile(WHO + r": (\w+) placed again, ")
MODEL = re.compile(r"model (\S+) \((.*)")
MODEL_POLICY = re.compile(r": (\d+) weights, (\d+) answers, (\d+) inputs")
MODEL_READ = re.compile(r", read in ([\d.e+-]+) s, ([\d.e+-]+) MB")
MODEL_SKILL = re.compile(r"; skill ([-\d.e+]+) \((.*?)\)")
MODEL_NO_SKILL = re.compile(r"; skill (is no input of this model|missing)")
MODEL_BATCH = re.compile(r"; batches of at most (\d+)")
POSITION = re.compile(
    r"map '(.*)', start (-?\d+) (-?\d+): position (\S+) \(start .*?\), (?:role (\S+), )?"
    r"(\d+) usual metal spots(?:, (\d+) from this start; those within (\d+))?"
)
INPUTS = re.compile(WHO + r": inputs ?(.*)$")
ENTITIES = re.compile(WHO + r": entities at (\S+) (\S+); units(.*); features(.*); spots(.*)$")
BARB_ORDERED = re.compile(WHO + r": BARb ordered (\S+)$")
CARRIED_OUT = re.compile(WHO + r": carried out (\S+), (chosen|queued) at frame (\d+)$")
BATCH_CHOICE = re.compile(
    WHO + r": order (\d+) of the batch: (?:then (\S+) ([\d.]+)|none, ([a-z ]+))$"
)
BATCH_FOLLOWS = re.compile(
    WHO + r": order (\d+) of the batch follows (\S+) at (-?\d+) (-?\d+) "
    r"\((placed|no place)\), whose stop is ([\d.]+)(; the batch ends)?"
)
BATCH_NOT_GIVEN = re.compile(
    r"frame (\d+): \w+ (\d+)(?: \w+)?: order (\d+) of the batch, (\S+), cannot be given: (.*); "
    r"the batch ends$"
)
BATCH_GUARD = re.compile(
    r"frame (\d+): \w+ (\d+)(?: \w+)?: order (\d+) of the batch, (\S+), is a guard"
)
QUEUED_LEFT_OUT = re.compile(r"frame (\d+): \w+ (\d+)(?: \w+)?: queued (\S+) left out: ")
POLICY_TIME = re.compile(
    r"the policy's decisions take ([\d.e+-]+) ms to gather the inputs and ([\d.e+-]+) ms in "
    r"the network, a mean of (\d+)"
)
DECISION_TIMES = re.compile(
    r"the whole decisions take (?:median ([\d.e+-]+) ms, p99 ([\d.e+-]+) ms, max ([\d.e+-]+) ms"
    r"|none) over (\d+); the decisions of a frame (?:median ([\d.e+-]+) ms, p99 ([\d.e+-]+) ms, "
    r"max ([\d.e+-]+) ms|none) over (\d+) frames"
)
ON_FIGHT = re.compile(WHO + r": on fight next to its own place")
WOKEN = re.compile(WHO + r": something entered its reach")
OPENING_OVER = re.compile(
    r"the opening is over at frame (\d+): (\d+) factories and (\d+) extractors"
)
HELPS_BUILD = re.compile(r"frame (\d+): \w+ (\d+): \w+: helps build ")
ENDED = re.compile(r"model orders ended at frame (\d+), (\w+): (.*); BARb takes over")
CONTACT = re.compile(r"first contact at frame (\d+), (.*); the model goes on$")
STANDS_NOWHERE = re.compile(r"(\w+) can stand nowhere on this map")
FACTORY_COUNTS = re.compile(r"factory orders make .* from (\S+): (\d+) unit types")
#: How the place or target of an order was chosen, at the end of a "gave" or "queued" line.
POLICY_PICK = re.compile(
    r"the policy's choice (\d+), p ([\d.]+), of (\d+) it sees of (\d+) (target|spot)s?"
)
NEAREST_UNSEEN = re.compile(r"the nearest of (\d+) (target|spot)s?, none of which the policy sees")
POLICY_CELL = re.compile(r"the policy's place (\d+), p ([\d.]+)")
SITE_NEAR_POLICY = re.compile(r"(?:near|further from) the policy's place, after (\d+) cells")
AT = re.compile(r" at (-?\d+) (-?\d+)")
#: Why an order could not be given when the library's budget of site search refused a
#: search for it (ai/native/NextOrder.cpp): not that there is no site.
SEARCH_REFUSED = "the site search budget of this decision or frame is used up"
UNFINISHED = "its task ended unfinished"
#: The reasons the library gives for an order that ended within a second (OrderBook.h).
AT_ONCE = ("its task ended at once", "its order ended at once")

# --- the army (ArmyAnswers.cpp)
ARMY_BEGINS = re.compile(
    r"frame (\d+): threat (\d+) (\w+) begins at frame (\d+) at (\S+) (\S+); reaction (\S+) s"
)
ARMY_OVER = re.compile(r"frame (\d+): threat (\d+) (\w+) over: (\d+) decisions, (\d+) answers")
ARMY_DECIDED = re.compile(
    r"frame (\d+): moment of (\d+) threats \(([^)]*)\): gesture (\d+) decided (\w+) \((.*)\)"
    r"(?: for threat (\d+))? in (\S+) ms"
)
ARMY_GIVEN = re.compile(
    r"frame (?P<frame>\d+): threat (?P<threat>\d+) (?P<threat_kind>\w+)"
    r"(?: \(with (?P<joined>[\d,]+)\))?: (?P<verb>sends|pulls back|moves in place) "
    r"\d+ units \((?P<units>[\d,]*)\) to (?P<x>\S+) (?P<z>\S+) by (?P<command>move|attack-move), "
    r"decided at frame (?P<decided_frame>\d+), (?P<after_frames>\d+) frames after the threat began"
    r"(?:; (?P<unreachable>\d+) to the nearest place they reach)?"
    r"(?:; (?P<skipped>\d+) not taken)?"
    r"(?:; (?P<moved>\d+) from another answer)?"
)
ARMY_WAITS = re.compile(
    r"frame (\d+): threat (\d+): (\w+) waits for the reaction until frame (\d+)"
)
ARMY_NOT_GIVEN = re.compile(r"frame (\d+): threat (\d+): (\w+) given to no unit: (\d+) could not")
HANDED_OVER = re.compile(r"frame (\d+): threat (\d+) (\w+): hands over (\d+) units to threat (\d+)")
HANDED_BACK = re.compile(
    r"frame (\d+): threat (\d+) (\w+): hands back (\d+) units \(([^)]*)\)"
    r"(?:; (\d+) gone)?(?:; (\d+) already with BARb)?"
)
ARMY_BASE = re.compile(r"frame (\d+): the base is where the commander starts, at (\S+) (\S+)")
ARMY_TIMES = re.compile(r"decisions take (\S+) ms on average, (\S+) ms at most, of (\d+)")
TOTALS = re.compile(
    r"totals: threats (?P<threats>[^;]*);"
    r"(?: moments (?P<moments>\d+)(?: \((?P<by_event>\d+) sooner for an event; "
    r"(?P<group_events>\d+) answering groups' events\))?;)?"
    r" (?:gestures|decisions) (?P<gestures>[^;]*);"
    r"(?: units from another answer (?P<passed>\d+), handed over (?P<handed_over>\d+);)?"
    r" units taken (?P<taken>\d+), handed back (?P<handed_back>\d+), gone (?P<gone>\d+), "
    r"taken back by BARb (?P<by_barb>\d+), held at the end (?P<held>\d+)"
    r"(?:; decisions took (?P<mean>\S+) ms on average, (?P<max>\S+) ms at most)?"
    r"(?:; (?P<steps>\d+) army steps)?"
)
ARMY_MODEL = re.compile(r"model (\S+) \(the army model\)(?:.*?: (\d+) weights)?")
ARMY_INPUTS = re.compile(
    r"frame (\d+): moment: inputs at (\S+) (\S+); moment ([^;]*); threats([^;]*); "
    r"base (\S+) (\S+); vector (\d) (\S+)([^;]*); army([^;]*); enemies([^;]*); hurt([^;]*); "
    r"remembered([^;]*); allies(.*)$"
)
VERBS = {"sends": "send", "pulls back": "pull_back", "moves in place": "in_place"}
#: What the army's notices say after their reason, which the event file leaves out.
KEEPS_ARMY = (
    ": BARb's military manager keeps the army",
    "; BARb's military manager keeps the army",
    ": the bot's own controller has the army",
)

# --- the governor and the library (Governor.cpp)
TALLY_FIELDS = (
    "seen",
    "sent at once",
    "sent later",
    "deferred",
    "collapsed",
    "withdrawn",
    "expired",
    "dropped",
    "failed",
    "actions",
    "worst delay",
    "held",
)
MINUTE = re.compile(r"minute (\d+)( \(part\))?: (.*)")
MINUTE_FRAMES = re.compile(r"minute (\d+)( \(part\))? action frames:(.*)")
TOTAL = re.compile(r"total to frame (-?\d+): (.*)")
MODE = re.compile(r"mode (\w+), band (\S+)")
BUILT_FOR = re.compile(r"built for engine (\S+), running in engine (\S*)")
BY_TOPIC = re.compile(r"commands by topic:(.*), not governed (\d+)")

# --- the scripts (state.as, reaction.as)
STATE = re.compile(
    r"state at frame (\d+): wind (\S+), metal (\S+) of (\S+) \+(\S+) -(\S+), "
    r"energy (\S+) of (\S+) \+(\S+) -(\S+), standing ?(.*)"
)
WAIT = re.compile(r"unit (\d+) idle, answering in (\d+) s")


def _int(text: str | None) -> int | None:
    return int(text) if text is not None else None


def _float(text: str | None) -> float | None:
    return float(text) if text is not None else None


def _code(text: str) -> str:
    return text.replace(" ", "_")


def _who(match: re.Match) -> dict[str, Any]:
    return {"unit": int(match.group(3)), "unit_def": match.group(2), "builder_kind": match.group(4)}


def parse_tally(text: str) -> dict[str, int]:
    """``seen 89, sent at once 49, ..., worst delay 58 frames, held 0`` as fields."""
    tally = {}
    for part in text.split(", "):
        match = re.fullmatch(r"([a-z ]+?) (-?\d+)(?: frames)?", part)
        if match and match.group(1) in TALLY_FIELDS:
            tally[match.group(1).replace(" ", "_")] = int(match.group(2))
    return tally


def place_facts(text: str) -> dict[str, Any]:
    """How a "gave" or "queued" line says the place or target was chosen, as the event
    file's ``place``."""
    place: dict[str, Any] = {}
    if text.startswith("usual spot"):
        place["what"] = "usual_spot"
    elif text.startswith("metal spot"):
        place["what"] = "metal_spot"
    elif text.startswith("geothermal vent"):
        place["what"] = "geothermal_vent"
    elif text.startswith("in the factory"):
        place["what"] = "factory"
    elif text.startswith(("a free site", "a cell near")):
        place["what"] = "site"
    if pick := POLICY_PICK.search(text):
        place |= {
            "by": "policy",
            "pick": pick.group(5),
            "rank": int(pick.group(1)),
            "p": float(pick.group(2)),
            "seen": int(pick.group(3)),
            "candidates": int(pick.group(4)),
        }
    elif unseen := NEAREST_UNSEEN.search(text):
        place |= {
            "by": "nearest_unseen",
            "pick": unseen.group(2),
            "seen": 0,
            "candidates": int(unseen.group(1)),
        }
    elif cell := POLICY_CELL.search(text):
        place |= {"by": "policy_cell", "pick": "site", "rank": int(cell.group(1))}
        place["p"] = float(cell.group(2))
    elif near := SITE_NEAR_POLICY.search(text):
        place |= {"by": "site_near_policy", "pick": "site", "cells": int(near.group(1))}
    elif "the policy's" in text:
        place["by"] = "nearest_to_policy_place"
    return place


def _order(match: re.Match, position: int) -> dict[str, Any]:
    at = AT.search(match.group(8))
    return {
        **_who(match),
        "answer": match.group(5),
        "position": position,
        "command": _code(match.group(6)),
        "built": match.group(7) if match.group(6) == "build" else None,
        "x": float(at.group(1)) if at else None,
        "z": float(at.group(2)) if at else None,
        "place": place_facts(match.group(8)),
    }


def next_order(team: int, text: str) -> Event | None:
    """A ``Reason8 next order: team N:`` line's record."""

    def event(kind: str, frame: int | str = -1, **fields: Any) -> Event:
        return make(kind, int(frame), team, -1, **fields)

    if match := ON_FIGHT.match(text):
        return event("tower_on_fight", match.group(1), **_who(match))
    if match := WOKEN.match(text):
        return event("rezbot_woken", match.group(1), **_who(match))
    if match := OPENING_OVER.match(text):
        return event(
            "opening_over",
            match.group(1),
            factories=int(match.group(2)),
            extractors=int(match.group(3)),
        )
    if text.startswith("the inputs of decisions are not logged"):
        return event("notice", code="inputs_off", text=text)
    if text.startswith("the inputs of every few decisions are logged"):
        return event("notice", code="inputs_on", text=text)
    if match := INPUTS.match(text):
        from reason8.bot.model_inputs import parse_inputs

        return event("inputs", match.group(1), **_who(match), inputs=parse_inputs(match.group(5)))
    if match := ENTITIES.match(text):
        return event(
            "entities",
            match.group(1),
            **_who(match),
            centre=[float(match.group(5)), float(match.group(6))],
            units=[[int(value) for value in item.split(":")] for item in match.group(7).split()],
            features=[
                [
                    int(values[0]),
                    int(values[1]),
                    int(values[2]),
                    float(values[3]),
                    float(values[4]),
                    int(values[5]),
                ]
                for values in (item.split(":") for item in match.group(8).split())
            ],
            spots=[
                [int(values[0]), int(values[1]), int(values[2]), float(values[3]), int(values[4])]
                for values in (item.split(":") for item in match.group(9).split())
            ],
        )
    if match := BARB_ORDERED.match(text):
        return event("barb_ordered", match.group(1), **_who(match), answer=match.group(5))
    if match := CARRIED_OUT.match(text):
        return event(
            "carried_out",
            match.group(1),
            **_who(match),
            answer=match.group(5),
            chosen_frame=int(match.group(7)),
            queued=match.group(6) == "queued",
        )
    if match := HELPS_BUILD.match(text):
        return event("helps_build", match.group(1), unit=int(match.group(2)))
    if match := QUEUED.match(text):
        fields = _order(match, int(match.group(9)))
        return event("order", match.group(1), **fields)
    if match := BATCH_FOLLOWS.match(text):
        return event(
            "batch_follows",
            match.group(1),
            unit=int(match.group(3)),
            position=int(match.group(5)),
            follows=match.group(6),
            dx=int(match.group(7)),
            dz=int(match.group(8)),
            placed=match.group(9) == "placed",
            stop=float(match.group(10)),
            ends=match.group(11) is not None,
        )
    if match := BATCH_CHOICE.match(text):
        chosen = match.group(6) is not None
        return event(
            "batch_choice",
            match.group(1),
            **_who(match),
            position=int(match.group(5)),
            outcome="model_chose" if chosen else _code(match.group(8)),
            answer=match.group(6),
            p=_float(match.group(7)),
        )
    if match := BATCH_NOT_GIVEN.match(text):
        return event(
            "batch_ended",
            match.group(1),
            unit=int(match.group(2)),
            position=int(match.group(3)),
            answer=match.group(4),
            why="not_given",
            reason=match.group(5),
        )
    if match := BATCH_GUARD.match(text):
        return event(
            "batch_ended",
            match.group(1),
            unit=int(match.group(2)),
            position=int(match.group(3)),
            answer=match.group(4),
            why="guard",
        )
    if match := QUEUED_LEFT_OUT.match(text):
        return event(
            "queued_left_out", match.group(1), unit=int(match.group(2)), answer=match.group(3)
        )
    if match := POLICY_TIME.search(text):
        return event(
            "policy_times",
            gather_ms=float(match.group(1)),
            network_ms=float(match.group(2)),
            decisions=int(match.group(3)),
        )
    if match := DECISION_TIMES.search(text):
        return event(
            "decision_times",
            final=False,
            decisions=int(match.group(4)),
            median_ms=_float(match.group(1)),
            p99_ms=_float(match.group(2)),
            max_ms=_float(match.group(3)),
            frames=int(match.group(8)),
            frame_median_ms=_float(match.group(5)),
            frame_p99_ms=_float(match.group(6)),
            frame_max_ms=_float(match.group(7)),
        )
    if match := GAVE.match(text):
        return event("order", match.group(1), **_order(match, 1))
    if match := ORDER_END.match(text):
        return event(
            "order_ended",
            match.group(1),
            **_who(match),
            answer=match.group(5),
            end=_code(match.group(6)),
            lasted=int(match.group(7)),
        )
    if match := NOT_PLACED_AGAIN.match(text):
        reason = match.group(4)
        return event(
            "not_placed_again",
            match.group(1),
            unit=int(match.group(2)),
            answer=match.group(3),
            reason=reason,
            code="search_refused" if reason == SEARCH_REFUSED else "refused",
        )
    if match := FALLBACK.match(text):
        return event(
            "fell_back",
            match.group(1),
            **_who(match),
            answer=match.group(5),
            p=float(match.group(6)),
            tried=int(match.group(7)),
            possible=int(match.group(8)),
        )
    if match := NOT_TRIED.match(text):
        return event(
            "not_tried",
            match.group(1),
            unit=int(match.group(2)),
            answer=match.group(3),
            draws=int(match.group(4)),
        )
    if match := WAITS.match(text):
        return event(
            "order_wait", match.group(1), **_who(match), frames=int(match.group(5)) * SECOND
        )
    if match := PLACED_AGAIN.match(text):
        at = AT.search(match.group(10))
        return event(
            "placed_again",
            match.group(1),
            **_who(match),
            answer=match.group(5),
            attempt=int(match.group(6)),
            attempts=int(match.group(7)),
            refused_x=float(match.group(8)),
            refused_z=float(match.group(9)),
            x=float(at.group(1)) if at else None,
            z=float(at.group(2)) if at else None,
            place=place_facts(match.group(10)),
        )
    if match := PLACED_AGAIN_OLD.match(text):
        return event("placed_again", match.group(1), **_who(match), answer=match.group(5))
    if match := DECIDED.match(text):
        return event(
            "decision",
            match.group(1),
            **_who(match),
            again=match.group(5) is not None,
            outcome=_code(match.group(6)),
            answer=match.group(7),
            p=_float(match.group(8)),
            candidates=_int(match.group(9)),
            possible=_int(match.group(10)),
            answers=_int(match.group(11)),
        )
    if match := NOT_CARRIED_OUT.match(text):
        reason = match.group(6)
        if reason == SEARCH_REFUSED:
            code = "search_refused"
        elif reason == UNFINISHED:
            code = "unfinished"
        elif reason.startswith(AT_ONCE):
            code = "ended_at_once"
        else:
            code = "refused"
        return event(
            "not_carried_out",
            match.group(1),
            **_who(match),
            answer=match.group(5),
            reason=reason,
            code=code,
            then=_code(match.group(7)),
        )
    if match := ON_SPOT.match(text):
        return event("on_spot", match.group(1), unit=int(match.group(2)), spot=match.group(3))
    if match := MODEL.match(text):
        return _model(team, match.group(1), text)
    if match := POSITION.search(text):
        return event(
            "start_position",
            map=match.group(1),
            x=float(match.group(2)),
            z=float(match.group(3)),
            position=match.group(4),
            role=match.group(5),
            usual_spots=int(match.group(6)),
            distance=_int(match.group(7)),
            reach=_int(match.group(8)),
        )
    if match := CONTACT.match(text):
        return event(
            "contact", match.group(1), contact_frame=int(match.group(1)), what=match.group(2)
        )
    if match := ENDED.match(text):
        return event(
            "model_orders_ended", match.group(1), reason=match.group(2), detail=match.group(3)
        )
    if match := STANDS_NOWHERE.match(text):
        return event("stands_nowhere", unit_def=match.group(1))
    if match := FACTORY_COUNTS.match(text):
        return event("factory_counts", file=match.group(1), unit_types=int(match.group(2)))
    if text.startswith(("no policy in the AI's folder", "no model in the AI's folder")):
        return event("notice", code="no_model", text=text)
    if text.startswith("cannot read reason8/policy"):
        return event("notice", code="policy_unreadable", text=text)
    return None


def _model(team: int, name: str, text: str) -> Event:
    """The model line of the next order: the policy's."""
    fields: dict[str, Any] = {"name": name}
    if "(the neural policy)" in text:
        fields["role"] = "policy"
    if found := MODEL_POLICY.search(text):
        fields |= {"weights": int(found.group(1)), "answers": int(found.group(2))}
        fields["inputs"] = int(found.group(3))
    if read := MODEL_READ.search(text):
        fields["read_seconds"], fields["megabytes"] = float(read.group(1)), float(read.group(2))
    if skill := MODEL_SKILL.search(text):
        fields["skill"], fields["skill_source"] = float(skill.group(1)), skill.group(2)
    elif skill := MODEL_NO_SKILL.search(text):
        fields["skill_source"] = "missing" if skill.group(1) == "missing" else "not an input"
    if batch := MODEL_BATCH.search(text):
        fields["batch_cap"] = int(batch.group(1))
    return make("model", -1, team, -1, **fields)


def _army_rows(text: str) -> list[list[int]]:
    return [[int(value) for value in item.split(":")] for item in text.split()]


def army(team: int, text: str) -> Event | None:
    """A ``Reason8 army: team N:`` line's record."""

    def event(kind: str, frame: int | str = -1, **fields: Any) -> Event:
        return make(kind, int(frame), team, -1, **fields)

    if match := ARMY_MODEL.match(text):
        return event("model", role="army", name=match.group(1), weights=_int(match.group(2)))
    for code, start in (
        ("army_off", "off "),
        ("army_missing", "no army model"),
        ("army_unreadable", "cannot read"),
    ):
        if text.startswith(start):
            for suffix in KEEPS_ARMY:
                text = text.removesuffix(suffix)
            return event("notice", code=code, text=text)
    if text.startswith("no reaction delays"):
        return event("notice", code="no_reaction_delays", text=text)
    if match := ARMY_BEGINS.match(text):
        return event(
            "threat_begins",
            match.group(1),
            threat=int(match.group(2)),
            threat_kind=match.group(3),
            first_frame=int(match.group(4)),
            x=float(match.group(5)),
            z=float(match.group(6)),
            reaction_s=float(match.group(7)),
        )
    if match := ARMY_OVER.match(text):
        return event(
            "threat_over",
            match.group(1),
            threat=int(match.group(2)),
            threat_kind=match.group(3),
            decisions=int(match.group(4)),
            answers=int(match.group(5)),
        )
    if match := ARMY_DECIDED.match(text):
        threats = []
        for item in match.group(3).split(","):
            if item:
                threat, _, slot = item.partition("/")
                threats.append([int(threat), int(slot) if slot else len(threats)])
        probabilities = {}
        parts = match.group(6).split()
        for name, value in zip(parts[::2], parts[1::2], strict=False):
            probabilities[name] = float(value)
        return event(
            "gesture",
            match.group(1),
            open=int(match.group(2)),
            threats=threats,
            position=int(match.group(4)),
            answer=match.group(5),
            probabilities=probabilities,
            threat=_int(match.group(7)),
            ms=float(match.group(8)),
        )
    if match := ARMY_GIVEN.match(text):
        lead = int(match["threat"])
        return event(
            "answer_given",
            match["frame"],
            threat=lead,
            threat_kind=match["threat_kind"],
            members=[lead] + [int(item) for item in (match["joined"] or "").split(",") if item],
            answer=VERBS[match["verb"]],
            units=[int(item) for item in match["units"].split(",") if item],
            x=float(match["x"]),
            z=float(match["z"]),
            command=_code(match["command"].replace("-", " ")),
            decided_frame=int(match["decided_frame"]),
            after_frames=int(match["after_frames"]),
            unreachable=int(match["unreachable"] or 0),
            skipped=int(match["skipped"] or 0),
            moved=int(match["moved"] or 0),
        )
    if match := ARMY_WAITS.match(text):
        return event(
            "answer_waits",
            match.group(1),
            threat=int(match.group(2)),
            answer=match.group(3),
            until=int(match.group(4)),
        )
    if match := ARMY_NOT_GIVEN.match(text):
        return event(
            "answer_not_given",
            match.group(1),
            threat=int(match.group(2)),
            answer=match.group(3),
            skipped=int(match.group(4)),
        )
    if match := HANDED_BACK.match(text):
        return event(
            "hand_back",
            match.group(1),
            threat=int(match.group(2)),
            threat_kind=match.group(3),
            units=int(match.group(4)),
            why=match.group(5),
            gone=int(match.group(6) or 0),
            with_barb=int(match.group(7) or 0),
        )
    if match := HANDED_OVER.match(text):
        return event(
            "hand_over",
            match.group(1),
            threat=int(match.group(2)),
            threat_kind=match.group(3),
            units=int(match.group(4)),
            to=int(match.group(5)),
        )
    if match := ARMY_BASE.match(text):
        return event("army_base", match.group(1), x=float(match.group(2)), z=float(match.group(3)))
    if match := ARMY_INPUTS.match(text):
        threats = []
        for item in match.group(5).split():
            values = item.split(":")
            threats.append(
                [int(values[0]), int(values[1]), int(values[2]), *map(float, values[3:])]
            )
        return event(
            "army_inputs",
            match.group(1),
            centre=[float(match.group(2)), float(match.group(3))],
            moment=[float(value) for value in match.group(4).split()],
            threats=threats,
            base=[int(match.group(6)), int(match.group(7))],
            has_vector=match.group(8) == "1",
            vector_age=float(match.group(9)),
            categorical=[int(value) for value in match.group(10).split()],
            army=_army_rows(match.group(11)),
            enemies=_army_rows(match.group(12)),
            hurt=_army_rows(match.group(13)),
            remembered=_army_rows(match.group(14)),
            allies=_army_rows(match.group(15)),
        )
    if match := TOTALS.search(text):
        threats = dict(part.split("=") for part in match["threats"].split())
        gestures = dict(part.split("=") for part in match["gestures"].split())
        return event(
            "army_totals",
            threats={kind: int(count) for kind, count in threats.items()},
            moments=_int(match["moments"]),
            moments_by_event=_int(match["by_event"]),
            group_events=_int(match["group_events"]),
            gestures={answer: int(count) for answer, count in gestures.items()},
            passed=_int(match["passed"]),
            handed_over=_int(match["handed_over"]),
            taken=int(match["taken"]),
            handed_back=int(match["handed_back"]),
            gone=int(match["gone"]),
            taken_by_barb=int(match["by_barb"]),
            held_at_end=int(match["held"]),
            mean_ms=_float(match["mean"]),
            max_ms=_float(match["max"]),
            steps=_int(match["steps"]),
        )
    if match := ARMY_TIMES.match(text):
        return event(
            "army_times",
            mean_ms=float(match.group(1)),
            max_ms=float(match.group(2)),
            decisions=int(match.group(3)),
        )
    return None


# --- the pings to the team. Only logs of older libraries hold these lines: a fixed rule that
# pinged about fights wrote them.
PINGED = re.compile(
    r'frame (\d+): (need_help|held|lost) "([^"]*)" at (\S+) (\S+) for fight (\d+) of threat (\d+) '
    r"(\w+), (\S+) s after it began"
)
HELD_BACK_HELP = re.compile(
    r"frame (\d+): held back (need_help) for fight (\d+) of threat (\d+) (\w+) \((\w+)\)"
)
HELD_BACK = re.compile(
    r"frame (\d+): held back (need_help|held|lost) \((\w+)\) at (\S+) (\S+) for fight (\d+) of "
    r"threat (\d+) (\w+),"
)
FIGHT_OVER = re.compile(
    r"frame (\d+): fight (\d+) of threat (\d+) (\w+) over after (\S+) s: .*?(; big)?$"
)
PING_TOTALS = re.compile(r"totals: pings (.*); held back (.*); fights over (\d+), big (\d+)")


def general(team: int, text: str) -> Event | None:
    match = re.fullmatch(
        r"totals: (\d+) decisions, (\d+) gestures of (\d+) orders "
        r"\((\d+) held by the governor, (\d+) of them replaced before they were sent\); "
        r"slowest decision ([\d.]+) ms",
        text,
    )
    if not match:
        return None
    return make(
        "general_times",
        team=team,
        decisions=int(match[1]),
        gestures=int(match[2]),
        orders=int(match[3]),
        held=int(match[4]),
        replaced=int(match[5]),
        max_ms=float(match[6]),
    )


def _pairs(text: str) -> dict[str, int]:
    return {name: int(value) for name, value in (item.split("=") for item in text.split())}


def pings(team: int, text: str) -> Event | None:
    """A ``Reason8 pings: team N:`` line's record."""

    def event(kind: str, frame: int | str = -1, **fields: Any) -> Event:
        return make(kind, int(frame), team, -1, **fields)

    if text.startswith(("on:", "off")):
        return event("pings_state", on=text.startswith("on:"), text=text)
    if match := PINGED.match(text):
        return event(
            "ping",
            match.group(1),
            ping=match.group(2),
            label=match.group(3),
            x=float(match.group(4)),
            z=float(match.group(5)),
            fight=int(match.group(6)),
            threat=int(match.group(7)),
            threat_kind=match.group(8),
            after_s=float(match.group(9)),
        )
    if match := HELD_BACK_HELP.match(text):
        return event(
            "ping_held_back",
            match.group(1),
            ping=match.group(2),
            fight=int(match.group(3)),
            threat=int(match.group(4)),
            threat_kind=match.group(5),
            limit=match.group(6),
        )
    if match := HELD_BACK.match(text):
        return event(
            "ping_held_back",
            match.group(1),
            ping=match.group(2),
            limit=match.group(3),
            x=float(match.group(4)),
            z=float(match.group(5)),
            fight=int(match.group(6)),
            threat=int(match.group(7)),
            threat_kind=match.group(8),
        )
    if match := FIGHT_OVER.match(text):
        return event(
            "fight_over",
            match.group(1),
            fight=int(match.group(2)),
            threat=int(match.group(3)),
            threat_kind=match.group(4),
            seconds=float(match.group(5)),
            big=match.group(6) is not None,
        )
    if match := PING_TOTALS.match(text):
        return event(
            "ping_totals",
            pings=_pairs(match.group(1)),
            held_back=_pairs(match.group(2)),
            fights=int(match.group(3)),
            big=int(match.group(4)),
        )
    return None


def governor(team: int, text: str) -> Event | None:
    """A ``Reason8 governor: team N:`` line's record. A minute's tally and its action
    frames are two lines, so two records of ``governor_minute``: one with the tally, one
    with ``action_frames``."""
    if match := MODE.fullmatch(text):
        return make("governor_mode", -1, team, mode=match.group(1), band=match.group(2))
    if match := MINUTE_FRAMES.fullmatch(text):
        return make(
            "governor_minute",
            -1,
            team,
            minute=int(match.group(1)),
            part=match.group(2) is not None,
            action_frames=[int(frame) for frame in match.group(3).split()],
        )
    if match := MINUTE.fullmatch(text):
        return make(
            "governor_minute",
            -1,
            team,
            minute=int(match.group(1)),
            part=match.group(2) is not None,
            **parse_tally(match.group(3)),
        )
    if match := TOTAL.fullmatch(text):
        return make("governor_total", int(match.group(1)), team, **parse_tally(match.group(2)))
    return None


def library(team: int, text: str) -> Event | None:
    """A ``Reason8 library: team N:`` line's record."""
    if match := BUILT_FOR.search(text):
        return make("start", -1, team, built_for=match.group(1), engine=match.group(2))
    if text.startswith("engine mismatch"):
        return make("notice", -1, team, code="engine_mismatch", text=text)
    if text.startswith("no event file"):
        return make("notice", -1, team, code="no_event_file", text=text)
    if text.startswith("events to "):
        return make("notice", -1, team, code="event_file", text=text)
    return None


def bot(team: int, text: str) -> Event | None:
    """A ``Reason8 bot: team N:`` line's record: the live state, a reaction delay."""
    if match := STATE.fullmatch(text.strip()):
        names = (
            "wind",
            "metal",
            "metal_storage",
            "metal_income",
            "metal_expense",
            "energy",
            "energy_storage",
            "energy_income",
            "energy_expense",
        )
        standing = {}
        for part in match.group(11).split(", "):
            if part.strip():
                name, count = part.rsplit(" ", 1)
                standing[name] = int(count)
        return make(
            "state",
            int(match.group(1)),
            team,
            **dict(zip(names, (float(value) for value in match.groups()[1:10]), strict=True)),
            standing=standing,
        )
    if match := WAIT.fullmatch(text):
        return make(
            "reaction_wait", -1, team, unit=int(match.group(1)), frames=int(match.group(2)) * SECOND
        )
    return None


PARSERS: dict[str, Callable[[int, str], Event | None]] = {
    "Reason8 next order": next_order,
    "Reason8 army": army,
    "Reason8 army general": general,
    "Reason8 pings": pings,
    "Reason8 governor": governor,
    "Reason8 library": library,
    "Reason8 bot": bot,
}


def line_event(message: str) -> Event | None:
    """One message of the AI (after the engine's prefix) as a record, or None."""
    match = TEAM_LINE.match(message)
    if match is None or match.group(1) not in PARSERS:
        return None
    return PARSERS[match.group(1)](int(match.group(2)), match.group(3).rstrip())


def ai_messages(infolog: Path, short_names: Iterable[str] = ()) -> Iterable[str]:
    """The messages of the AI in the engine log: the lines under one of its names (or, for an
    AI built under another short name before its log said so, `LOGGED_NAME`), without the
    engine's prefix. Without names, the lines of every AI."""
    short_names = tuple(short_names)
    names = sorted({*short_names, LOGGED_NAME}) if short_names else []
    pattern = "|".join(map(re.escape, names)) if names else "[^>]*?"
    prefix = re.compile(rf"Skirmish AI <({pattern})-[^>]*>: (.*)")
    with infolog.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            if "Reason8 " not in line:
                continue
            if match := prefix.search(line):
                yield match.group(2).rstrip()


def records(
    items: Iterable[Event | str], parser: Callable[[int, str], Event | None]
) -> list[Event]:
    """Records as they are, and text lines of one subsystem (after ``team N:``) as the
    records `parser` makes of them: what the comparisons take, from either source."""
    found = []
    for item in items:
        if isinstance(item, str):
            if (event := parser(-1, item)) is not None:
                found.append(event)
        else:
            found.append(item)
    return found


def read(infolog: Path, short_names: Iterable[str] = ()) -> list[Event]:
    """The records of every line of the AI's library and scripts in an engine log."""
    if not infolog.is_file():
        return []
    found = []
    for message in ai_messages(infolog, short_names):
        if (event := line_event(message)) is not None:
            found.append(event)
    return found
