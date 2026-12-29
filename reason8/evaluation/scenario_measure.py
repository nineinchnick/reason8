"""Measure a scripted scenario game from its state export and event file."""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path

from reason8.bot import events as bot_events
from reason8.game.unitdefs import UnitDef
from reason8.headless.state import read_records

BOT_TEAM, ENEMY_TEAM = 0, 1
FRAMES_PER_SECOND = 30

#: The measures of a game, in the order they are printed, and what each one is.
MEASURES = {
    "extractors_lost": "the bot's extractors destroyed",
    "extractors_end": "its extractors standing at the end",
    "extractors_mean": "its extractors standing, averaged over the game's time",
    "structures_lost": "its structures destroyed, extractors among them",
    "fighters_lost": "its army units destroyed",
    "builders_lost": "its builders destroyed, the commander among them",
    "commander_lost": "1 when its commander was destroyed",
    "commander_health": "its commander's lowest health, in percent (0 when destroyed)",
    "lost_value": "the value of its finished units destroyed (metal + energy / 60)",
    "enemy_killed": "the enemy's units destroyed",
    "killed_value": "their value",
    "damage_dealt": "the damage the bot's units did to the enemy's",
    "damage_taken": "the damage the enemy's units did to the bot's",
    "metal_income": "the bot's metal income at the end, per second",
    "seen_s": "the game second the bot first had an enemy unit in sight or on radar",
    "first_hurt_s": "the second the enemy first damaged a unit of the bot",
    "first_loss_s": "the second the bot first lost a unit",
    "fighters_hit_s": "the second an army unit of the bot first damaged an enemy unit",
    "threats": "the threats the bot's library opened",
    "first_threat_s": "the second its first threat began",
    "answers": "the orders its army model gave (send, pull back, move in place)",
    "first_answer_s": "the second its army model first gave one",
    "sends": "of them, the times it sent units to a threat",
    "first_send_s": "the second its army model first sent units to a threat",
    "units_sent": "the army units its first send ordered",
}


def unit_value(unit: UnitDef | None) -> float:
    """A unit's value as `reason8 eval fights` counts it: metal plus a sixtieth of energy."""
    return unit.number("metalcost") + unit.number("energycost") / 60 if unit else 0.0


def measure(
    state_path: Path, events: Sequence[bot_events.Event], unit_defs: Mapping[str, UnitDef]
) -> dict[str, float | None]:
    """The measures of one game (`MEASURES`) from its state file and the records of the
    bot's event file. A time is None when the thing did not happen."""
    names: dict[int, str] = {}
    static: set[int] = set()
    builders: set[int] = set()
    counts = dict.fromkeys(
        (
            "extractors_lost",
            "structures_lost",
            "fighters_lost",
            "builders_lost",
            "commander_lost",
            "lost_value",
            "enemy_killed",
            "killed_value",
            "damage_dealt",
            "damage_taken",
        ),
        0.0,
    )
    first: dict[str, float | None] = dict.fromkeys(
        ("seen_s", "first_hurt_s", "first_loss_s", "fighters_hit_s")
    )
    metal_income = None
    extractors: set[int] = set()  # the bot's finished extractors standing
    extractor_frames, extractors_since, last_frame = 0, 0, 0
    commanders: set[int] = set()
    commander_health: float | None = None

    for record in read_records(state_path, snapshots=True):
        kind = record["t"]
        last_frame = max(last_frame, record.get("f", 0))
        if record.get("team") == BOT_TEAM and kind in ("finished", "destroyed"):
            unit = unit_defs.get(names.get(record["d"], ""))
            if unit is not None and unit.number("extractsmetal") > 0:
                extractor_frames += len(extractors) * (record["f"] - extractors_since)
                extractors_since = record["f"]
                if kind == "finished":
                    extractors.add(record["u"])
                else:
                    extractors.discard(record["u"])
            if unit is not None and bool(unit.custom.get("iscommander")):
                commanders.add(record["u"])
                if kind == "destroyed":
                    commander_health = 0.0
        if kind == "header":
            names = {int(unit_def_id): name for unit_def_id, name in record["unitdefs"].items()}
            static = set(record.get("static", ()))
            builders = set(record.get("builders", ()))
        elif kind == "destroyed" and record.get("built") and not record.get("reclaimed"):
            unit = unit_defs.get(names.get(record["d"], ""))
            if record["team"] == ENEMY_TEAM:
                counts["enemy_killed"] += 1
                counts["killed_value"] += unit_value(unit)
            elif record["team"] == BOT_TEAM:
                _record_first(first, "first_loss_s", record["f"])
                counts["lost_value"] += unit_value(unit)
                if record["d"] in static:
                    counts["structures_lost"] += 1
                    if unit is not None and unit.number("extractsmetal") > 0:
                        counts["extractors_lost"] += 1
                elif record["d"] in builders:
                    counts["builders_lost"] += 1
                    if unit is not None and bool(unit.custom.get("iscommander")):
                        counts["commander_lost"] = 1
                else:
                    counts["fighters_lost"] += 1
        elif kind == "dmg":
            for _, _, team, _, attacker_def, attacker_team, _, damage, _ in record["rows"]:
                if team == BOT_TEAM and attacker_team == ENEMY_TEAM:
                    counts["damage_taken"] += damage
                    _record_first(first, "first_hurt_s", record["f"])
                elif team == ENEMY_TEAM and attacker_team == BOT_TEAM:
                    counts["damage_dealt"] += damage
                    if attacker_def not in static and attacker_def not in builders:
                        _record_first(first, "fighters_hit_s", record["f"])
        elif kind in ("los", "radar") and record["ally"] == BOT_TEAM and record["in"]:
            _record_first(first, "seen_s", record["f"])
        elif kind == "p":
            for unit_id, _, _, health in record["units"]:
                if unit_id in commanders and health is not None:
                    commander_health = min(
                        health, 100.0 if commander_health is None else commander_health
                    )
        elif kind == "r":
            for row in record["teams"]:
                if row[0] == BOT_TEAM:
                    metal_income = round(float(row[3]), 2)
    extractor_frames += len(extractors) * (last_frame - extractors_since)

    threats = [event for event in events if event.kind == "threat_begins"]
    answers = [event for event in events if event.kind == "answer_given"]
    sends = [event for event in answers if event.answer == "send"]
    measures: dict[str, float | None] = {
        **{name: round(value, 1) for name, value in counts.items()},
        "extractors_end": len(extractors),
        "extractors_mean": round(extractor_frames / last_frame, 2) if last_frame else None,
        "commander_health": commander_health,
        "metal_income": metal_income,
        **first,
        "threats": len(threats),
        "first_threat_s": _first_second(threats),
        "answers": len(answers),
        "first_answer_s": _first_second(answers),
        "sends": len(sends),
        "first_send_s": _first_second(sends),
        "units_sent": len(min(sends, key=lambda event: event.frame).units or []) if sends else 0,
    }
    return {name: measures[name] for name in MEASURES}


def spread(results: Sequence[dict]) -> dict[str, dict]:
    """Per measure over the games that went through: in how many it has a value, and the
    mean, standard deviation, least and most of those values."""
    table = {}
    for name in MEASURES:
        values = [
            result["measures"][name]
            for result in results
            if result.get("ok") and result["measures"].get(name) is not None
        ]
        table[name] = {
            "games": len(values),
            "mean": round(statistics.fmean(values), 2) if values else None,
            "sd": round(statistics.stdev(values), 2) if len(values) > 1 else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
    return table


def _record_first(first: dict[str, float | None], name: str, frame: int) -> None:
    if first[name] is None:
        first[name] = round(frame / FRAMES_PER_SECOND, 1)


def _first_second(found: Sequence[bot_events.Event]) -> float | None:
    return round(min(event.frame for event in found) / FRAMES_PER_SECOND, 1) if found else None
