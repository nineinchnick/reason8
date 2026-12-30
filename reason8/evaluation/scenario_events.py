"""Load and verify scripted scenario event files, governor checks, and engine logs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from reason8.bot import budget, unified_player
from reason8.bot import events as bot_events
from reason8.bot.check import FAILED_ARMY_NOTICES
from reason8.bot.events import is_finite_number

#: The AI option that says who commands the army, and its value for BARb's military manager.
ARMY_CONTROL, BARB_CONTROL = "army_control", "barb"
#: Who has the army when the unified player plays the whole team, whatever `ARMY_CONTROL` says.
UNIFIED_CONTROL = "unified"
DEFAULT_AI = "Reason8"
#: Stock AIs ship without our library, so they have no army_control option and write no records.
STOCK_AIS = frozenset(
    {
        "BARb",
        "CircuitAI",
        "NullAI",
        "SimpleAI",
        "SimpleConstructorAI",
        "SimpleDefenderAI",
        "ScavengersAI",
        "RaptorsAI",
    }
)
UNPROVEN = "nothing shows that the controller asked for had the army"

_DEFAULT_BOT_TEAM = 0
_GOVERNOR_EVENT_KINDS = frozenset({"start", "governor_mode", "governor_total", "governor_minute"})
_NON_ENFORCING_BUDGET_MODES = frozenset({"off", "count"})
_MAX_MS_KINDS = frozenset(
    {
        "general_times",
        "general_minute",
        "general_retreats",
        "decision_times",
        "army_times",
        "army_totals",
        "unified_times",
    }
)
_EVENT_MS_KINDS = frozenset(
    {
        "general_decision",
        "slow_decision",
        "slow_retreat",
        "gesture",
    }
)
#: What each record calls the time of its own decision.
_EVENT_MS_FIELDS = dict.fromkeys(_EVENT_MS_KINDS, "ms") | {"unified_decision": "decision_ms"}
_FAILED_NOTICES = FAILED_ARMY_NOTICES | unified_player.FAILED_NOTICES
_SUMMARY_ONLY_NOTICE_CODES = ("no_event_file", "event_file")


def load_events(
    game_dir: Path, ai: str, teams: Iterable[int] | None = None
) -> bot_events.GameEvents:
    """Load the bot's event records for the selected teams of a scenario game."""
    selected = {_DEFAULT_BOT_TEAM} if teams is None else set(teams)
    return bot_events.load(game_dir / "run" / "infolog.txt", (ai,), teams=selected)


def event_problems(records: bot_events.GameEvents) -> list[str]:
    """Why a game's event records are incomplete or unreadable."""
    problems = bot_events.unread(records)
    if records.capped:
        problems.append("the event file hit its size cap")
    return problems


def events_are_complete(records: bot_events.GameEvents) -> bool:
    """Whether the event file was read completely without caps, parse errors, or newer records."""
    return not (
        records.capped
        or records.bad_lines
        or records.newer_lines
        or records.nameless
        or records.unknown_kinds
        or records.unknown_fields
    )


def with_army_check(
    result: Mapping, records: bot_events.GameEvents, teams: Iterable[int] | None = None
) -> dict:
    """The result with its `army_problems`, failed when it has any: a game where BARb had the
    army in place of the controller asked for is a game of another bot."""
    problems = army_problems(
        records, result.get("options", {}), teams=teams, ai=result.get("ai", DEFAULT_AI)
    )
    return {**result, "army_problems": problems, "ok": result["ok"] and not problems}


def army_problems(
    records: bot_events.GameEvents,
    options: Mapping[str, str],
    teams: Iterable[int] | None = None,
    *,
    ai: str = DEFAULT_AI,
) -> list[str]:
    """Why the game does not show that the controller the AI option ``army_control`` asked for
    had the army. `options` are those the game was started with; the event file also has the
    build's defaults."""
    failures = [event.text for event in records.of_kind("notice") if event.code in _FAILED_NOTICES]
    if failures:
        return failures
    selected = sorted(set(teams)) if teams is not None else []
    require_evidence = ai not in STOCK_AIS or records.source == "events" or bool(records.events)
    groups: list[tuple[int | None, bot_events.GameEvents]] = [(None, records)]
    if selected:
        groups = [
            (team, bot_events.GameEvents(records.source, records.paths, records.of_team(team)))
            for team in selected
        ]
    problems: list[str] = []
    controllers: dict[int, str] = {}
    prefix_team = len(selected) > 1
    for team, group in groups:
        summaries_only = records.summaries_only or group.summaries_only
        found, controller = _single_army_problems(
            group,
            options,
            ai=ai,
            summaries_only=summaries_only,
            require_evidence=require_evidence,
        )
        if found:
            problems.extend(
                f"team {team}: {problem}" if prefix_team else problem for problem in found
            )
            continue
        if team is not None and controller is not None:
            controllers[team] = controller
    if not problems and len(set(controllers.values())) > 1:
        summary = ", ".join(f"team {team}={mode}" for team, mode in sorted(controllers.items()))
        problems.append(f"{UNPROVEN}: active seats disagreed on army_control ({summary})")
    return problems


def army_commander(records: bot_events.GameEvents) -> str:
    """The value of ``army_control`` that played, or `UNIFIED_CONTROL`. The library reports
    every controller that takes the army, so the army of a game without such a report was
    BARb's."""
    if any(records.of_kind("unified_model")):
        return UNIFIED_CONTROL
    for event in records.events:
        if event.kind == "army_control" and isinstance(event.mode, str):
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


def governor_ok(
    events: Sequence[bot_events.Event],
    bot_teams: frozenset[int],
    *,
    expected_mode: str | None = None,
) -> float | None:
    """Whether every active bot seat enforced ``command_budget=defer`` within budget windows.

    Returns ``1.0`` only when effective mode is ``"defer"`` and all seats pass window checks,
    ``None`` when effective mode is ``"off"`` or ``"count"`` (no window enforcement) or absent,
    and ``0.0`` when ``"defer"`` fails or seats/options disagree on mode.
    """
    if not bot_teams:
        return None
    bot_only = [event for event in events if event.team in bot_teams]
    seen_once: set[tuple[int, tuple]] = set()
    declared_modes: set[str] = set()
    for event in bot_only:
        if event.kind not in _GOVERNOR_EVENT_KINDS:
            continue
        key = bot_events.once_key(event.kind, event.fields())
        if key is not None:
            team_key = (event.team, key)
            if team_key in seen_once:
                return 0.0
            seen_once.add(team_key)
        if (
            event.kind == "start"
            and isinstance(event.options, Mapping)
            and "command_budget" in event.options
        ):
            declared_modes.add(str(event.options["command_budget"]))

    mode = expected_mode
    if (mode is not None and declared_modes - {mode}) or (mode is None and len(declared_modes) > 1):
        return 0.0
    if mode is None:
        mode = next(iter(declared_modes), None)

    checked = budget.governor_events(bot_only)
    if not checked:
        if mode is None or mode in _NON_ENFORCING_BUDGET_MODES:
            return None
        return 0.0

    if mode is None:
        observed_modes = {checked[team].get("mode") for team in bot_teams if team in checked}
        if len(observed_modes) != 1:
            return 0.0
        mode = next(iter(observed_modes))
    if mode is None or budget.mode_problems(checked, bot_teams, mode):
        return 0.0
    if mode in _NON_ENFORCING_BUDGET_MODES:
        return None
    if mode != "defer":
        return 0.0

    for team in sorted(bot_teams):
        info = checked.get(team)
        if not info or not info.get("ok"):
            return 0.0
        windows = info.get("windows")
        if not isinstance(windows, Mapping) or windows.get("ok") is not True:
            return 0.0
    return 1.0


def max_decision_ms(events: Sequence[bot_events.Event], bot_teams: frozenset[int]) -> float | None:
    """Slowest logged decision duration (ms) across the selected bot teams."""
    durations: list[float] = []
    for event in events:
        if bot_teams and event.team not in bot_teams:
            continue
        duration_ms = _event_duration_ms(event)
        if duration_ms is not None:
            durations.append(duration_ms)
    return round(max(durations), 2) if durations else None


def general_decisions(
    events: Sequence[bot_events.Event],
    bot_teams: frozenset[int],
    *,
    options: Mapping[str, str] | None = None,
    events_complete: bool = True,
) -> int | None:
    """Sum of army general decisions across active bot seats, or None if events are incomplete."""
    if not events_complete or not bot_teams or any(event.kind == "capped" for event in events):
        return None
    global_summary_only = any(
        event.kind == "notice" and event.team < 0 and event.code in _SUMMARY_ONLY_NOTICE_CODES
        for event in events
    )
    requested_general = options is not None and options.get(ARMY_CONTROL) == "general"
    total_decisions = 0
    for team in sorted(bot_teams):
        team_events = [event for event in events if event.team == team]
        team_decisions = _team_general_decisions(
            team_events,
            global_summary_only=global_summary_only,
            requested_general=requested_general,
        )
        if team_decisions is None:
            return None
        total_decisions += team_decisions
    return total_decisions


def _event_duration_ms(event: bot_events.Event) -> float | None:
    if event.kind in _MAX_MS_KINDS:
        raw_duration = getattr(event, "max_ms", None)
        return float(raw_duration) if is_finite_number(raw_duration) else None
    if (field := _EVENT_MS_FIELDS.get(event.kind)) is not None:
        raw_duration = getattr(event, field, None)
        return float(raw_duration) if is_finite_number(raw_duration) else None
    return None


def _team_general_decisions(
    team_events: Sequence[bot_events.Event],
    *,
    global_summary_only: bool,
    requested_general: bool,
) -> int | None:
    summary_events = [event for event in team_events if event.kind == "general_times"]
    if not team_events or len(summary_events) > 1:
        return None
    if any(event.kind == "unified_model" for event in team_events):
        return sum(event.kind == "general_decision" for event in team_events)
    minute_events = [event for event in team_events if event.kind == "general_minute"]
    if any(
        not bot_events.is_whole(event.decisions) or event.decisions < 0 for event in minute_events
    ):
        return None
    direct_decisions = sum(event.kind == "general_decision" for event in team_events)
    if summary_events:
        raw_decisions = summary_events[0].decisions
        if not bot_events.is_whole(raw_decisions) or raw_decisions < 0:
            return None
        return max(direct_decisions, int(raw_decisions))
    summary_only = global_summary_only or any(
        event.kind == "notice" and event.code in _SUMMARY_ONLY_NOTICE_CODES for event in team_events
    )
    if direct_decisions > 0 and not summary_only:
        return direct_decisions
    if minute_events:
        return sum(int(event.decisions) for event in minute_events)
    uses_general = requested_general or any(
        (event.kind == "army_control" and event.mode == "general")
        or (
            event.kind == "start"
            and isinstance(event.options, Mapping)
            and event.options.get(ARMY_CONTROL) == "general"
        )
        for event in team_events
    )
    if (
        not uses_general
        and not summary_only
        and any(event.kind == "start" for event in team_events)
    ):
        return 0
    return None


def _single_army_problems(
    records: bot_events.GameEvents,
    options: Mapping[str, str],
    *,
    ai: str = DEFAULT_AI,
    summaries_only: bool,
    require_evidence: bool = False,
) -> tuple[list[str], str | None]:
    recorded_starts = [event.options or {} for event in records.of_kind("start")]
    recorded_controllers = [
        (start_options[ARMY_CONTROL] or BARB_CONTROL)
        for start_options in recorded_starts
        if ARMY_CONTROL in start_options
    ]
    requested_controller = (
        (options[ARMY_CONTROL] or BARB_CONTROL) if ARMY_CONTROL in options else None
    )
    if len(set(recorded_controllers)) > 1:
        return [f"{UNPROVEN}: conflicting army_control start records {recorded_controllers}"], None
    if (
        requested_controller is not None
        and recorded_controllers
        and requested_controller != recorded_controllers[0]
    ):
        message = (
            f"{UNPROVEN}: army_control={requested_controller} was asked for, "
            f"start record shows {recorded_controllers[0]}"
        )
        return [message], None
    asked = (
        requested_controller
        if requested_controller is not None
        else (recorded_controllers[0] if recorded_controllers else None)
    )
    observed_modes = {
        event.mode
        for event in records.events
        if event.kind == "army_control" and isinstance(event.mode, str)
    }
    if any(event.kind == "model" and event.role == "army" for event in records.events):
        observed_modes.add("threats")
    played = army_commander(records)
    if played == UNIFIED_CONTROL:
        observed_modes.add(UNIFIED_CONTROL)
    if len(observed_modes) > 1:
        return [f"{UNPROVEN}: conflicting army_control records {sorted(observed_modes)}"], None
    recorded_unified = [
        start_options["unified_player"]
        for start_options in recorded_starts
        if "unified_player" in start_options
    ]
    requested_unified = options.get("unified_player")
    if len(set(recorded_unified)) > 1:
        return [f"{UNPROVEN}: conflicting unified_player start records {recorded_unified}"], None
    if (
        requested_unified is not None
        and recorded_unified
        and requested_unified != recorded_unified[0]
    ):
        message = (
            f"{UNPROVEN}: unified_player={requested_unified} was asked for, "
            f"start record shows {recorded_unified[0]}"
        )
        return [message], None
    asked_unified = (
        requested_unified
        if requested_unified is not None
        else (recorded_unified[0] if recorded_unified else None)
    )
    if asked_unified == "on" and played != UNIFIED_CONTROL:
        return [f"{UNPROVEN}: unified_player=on was asked for, the records show {played}"], None
    if asked_unified == "off" and played == UNIFIED_CONTROL:
        return [f"{UNPROVEN}: unified_player=off was asked for, the records show {played}"], None
    if played == UNIFIED_CONTROL and requested_controller is None:
        asked = UNIFIED_CONTROL  # the start record's army_control is a default without effect
    must_have_records = require_evidence or ai not in STOCK_AIS
    if must_have_records and not records.events:
        return [f"{UNPROVEN}: no records for this seat"], None
    if asked is not None and asked != played:
        if summaries_only and asked == "general":
            return [f"{UNPROVEN}: the game has no event file"], None
        return [f"{UNPROVEN}: army_control={asked} was asked for, the records show {played}"], None
    if summaries_only:
        if asked is None:
            return [f"{UNPROVEN}: the game has no event file"], None
        return [], played
    if (
        must_have_records
        and records.source == "events"
        and not recorded_starts
        and played == BARB_CONTROL
    ):
        return [f"{UNPROVEN}: no start record for this seat"], None
    if asked is None and not records.events and ai in STOCK_AIS:
        return [], None
    return [], played
