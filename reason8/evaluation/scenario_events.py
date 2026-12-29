"""Load and verify scripted scenario event files and engine logs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from reason8.bot import events as bot_events
from reason8.bot.check import FAILED_ARMY_NOTICES

#: The AI option that says who commands the army, and its value for BARb's military manager.
ARMY_CONTROL, BARB_CONTROL = "army_control", "barb"
DEFAULT_AI = "Reason8"
UNPROVEN = "nothing shows that the controller asked for had the army"
_DEFAULT_BOT_TEAM = 0


def load_events(game_dir: Path, ai: str) -> bot_events.GameEvents:
    """Load the bot's event records for a completed scenario game."""
    return bot_events.load(game_dir / "run" / "infolog.txt", (ai,), teams={_DEFAULT_BOT_TEAM})


def with_army_check(result: Mapping, records: bot_events.GameEvents) -> dict:
    """The result with its `army_problems`, failed when it has any: a game where BARb had the
    army in place of the controller asked for is a game of another bot."""
    problems = army_problems(records, result.get("options", {}))
    return {**result, "army_problems": problems, "ok": result["ok"] and not problems}


def army_problems(records: bot_events.GameEvents, options: Mapping[str, str]) -> list[str]:
    """Why the game does not show that the controller the AI option ``army_control`` asked for
    had the army. `options` are those the game was started with; the event file also has the
    build's defaults."""
    failures = [
        event.text for event in records.of_kind("notice") if event.code in FAILED_ARMY_NOTICES
    ]
    if failures:
        return failures
    recorded = [event.options or {} for event in records.of_kind("start")]
    asked = next(
        (chosen[ARMY_CONTROL] for chosen in (options, *recorded) if ARMY_CONTROL in chosen), None
    )
    played = army_commander(records)
    if asked is not None and (asked or BARB_CONTROL) == played:
        return []
    if records.summaries_only:
        # the engine log names neither the build's default nor the bot's own controller
        return [f"{UNPROVEN}: the game has no event file"]
    if asked is None:  # an AI without the option
        return []
    return [f"{UNPROVEN}: army_control={asked} was asked for, the records show {played}"]


def army_commander(records: bot_events.GameEvents) -> str:
    """The value of ``army_control`` that played. The library reports every controller that
    takes the army, so the army of a game without such a report was BARb's."""
    for event in records.events:
        if event.kind == "army_control":
            return event.mode
        if event.kind == "model" and event.role == "army":
            return "threats"
    return BARB_CONTROL


def god_mode_on(infolog: Path) -> bool:
    """Whether the engine turned god mode on for the host, by its line in the engine log."""
    with infolog.open(encoding="utf-8", errors="replace") as file:
        return any("[GodModeAction] god-mode enabled (all teams)" in line for line in file)


def orders_given(infolog: Path) -> int:
    """How many of the scenario's orders the widget gave to at least one unit, by its lines
    in the engine log."""
    with infolog.open(encoding="utf-8", errors="replace") as file:
        return sum("[R8] scenario order: " in line and ", 0 units, " not in line for line in file)
