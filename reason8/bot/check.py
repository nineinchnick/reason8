"""Check from a replay, the bot's event file and the engine log that the model decided the
bot's orders.

    uv run reason8 bot check RUN/demos/GAME.sdfz \\
        --infolog RUN/infolog.txt [--state STATE.jsonl [--inputs INPUTS.json]]

What the library did is read from the game's event file, found next to the engine log
(``reason8/events/`` in the run's folder; --events names the files), or, for a game whose
library wrote none, from the engine log (`reason8.bot.events.load`); ``log.source`` says
which, and --engine-log reads the engine log even when there is a file. A game whose library
wrote no file (the AI option ``event_file=off``) has only summaries in its engine log: every
check that reads the records then says "not checked: this game has no event file", and
none of them fails for it, unless --state, --policy, --general or --max-decision-ms asked
for a comparison that needs those records. Every team played by
the AI (--ai, by short name) in the replay is checked in these ways:

Model: the model decides the next order of every idle builder of
  the bot for the whole game (ADR 0007). Its log says, per team, how often an
  idle builder needed an order and what came of it
  (`reason8.bot.next_order.summary`): an order the model chose and that was
  carried out, chosen but not carried out, no answer of at least 5%, nothing
  the builder could carry out, or no answer at all; how many orders ended at
  once (the builder idle again, or decided for again, within a second); by
  kind of answer, of builder and by game minute, how many orders the model
  chose, carried out, ended at once and left to BARb; where extractors went;
  how long the first AI of the process took to read the model; when the
  team's first contact was. The team passes when the model decided orders for
  it. With --state, the decision table's inputs the library logged are compared
  with those the state export gives (`reason8.bot.model_inputs`), as the
  definition of the inputs and answers the models share names them (--inputs,
  by default the one in the data directory's models/).

The AI is found in the replay by its short name (--ai), and in the event file and the log
by its short name or, for an AI built under another short name before the log said so, as
Reason8; then only the records about its teams in the replay count.

Log size: `log_size_by_team` counts, per team, the AI's lines about it and their
  bytes, and the bytes per game minute up to the last frame they name.

Waits: `reaction_waits_by_team` in the log part counts, per team,
  the reaction delays its idle factories and builders waited out (ADR 0004):
  how many, the seconds in all and the longest. Units standing idle show here. A team
  that never waited in 50 decisions, unless it played with reaction_delays off, and one
  that waited with them off are errors. So are a wait of no frames, a start record that does
  not say what was asked for, and an army model that says otherwise of its own delays.

Army: with an army model (ADR 0006), per team and in all, the threats seen by kind,
  the model's decisions and the answers given by kind, units sent, the time from a
  threat's first event to the first answer, the share of threats sent to and of those
  pulled back, units handed back to BARb's manager, and any unit never returned
  (`reason8.bot.army_answers`); a team whose army model could not be read is an error.
  With --state, the threats and inputs the library logged are compared with the army
  table built from the state export and the replay of the same game
  (`reason8.bot.army_inputs`).

Army general: --max-decision-ms limits both placement and retreat checks per team.
  With army_control=general and --state, the moments the general decided at
  and the inputs it logged are compared with the ones its training's queries build from
  the state export (`reason8.bot.general_inputs`): per channel, the moments where a cell
  differs and the share of the channel's values that differ. Sightings, hurt units and
  threats are found by the library as the game goes and by the queries from the export's
  samples, and radar blips stand off by different errors, so a channel is an error only
  beyond its group's limit (`general_inputs.beyond_tolerance`), in metal or counts: 10%
  of its values for own and allied units and buildings, 80% for what the export samples,
  in more than 5% of the moments, and 15% of the moments for the flags of one moment.
  Unit positions and threats are judged over the game's team-moments instead, big
  threats over those in which either side has one (`general_inputs.kind_errors`), and
  the notes count the moments each accepted kind of
  difference differs in (`general_inputs.kind_notes`). A library that remembers too
  many of the dead buildings the queries forgot is an error too
  (`general_inputs.memory_errors`). Non-finite inputs, a team
  without a matching grid and differences on other channels the queries leave empty
  always fail. `general_inputs_lean` tells how far the inputs in metal and the facts the
  network makes of its inputs lean one way over the game: more than 2.5% of a channel's
  total or 0.03 of a fact's spread is an error, but for those known to lean further
  (`reason8.bot.general_bias`).
  With general_explore=blocks, every draw and, with log_inputs on, every shifted plan
  is made again from the game's seed (`reason8.bot.general_explore`). One that differs
  by more than 0.0001, a decision without its inputs with log_inputs on, and teams with
  different seeds are errors.
  A general that also decides the player's pushes (``push`` in its manifest) has to be told
  the start of the last tick's push at every decision. With --general and log_inputs on, its
  file is run again on every decision's inputs, and another chance, target, share or choice
  of a team ping than the library's is an error (`reason8.bot.general_push`). So are teams
  that played other files or another cut than their teammates or the folder, and a decision
  that is missing or lacks its inputs. `general_push_by_team` tells how each team pushed.
  `general_push_agreement` tells, of the pushes at the 30 s ticks where two or more teammates
  pushed, how many were at the same start, next to all the decisions made at those ticks.
  A general that does not push is held to the folder's files by their hashes too.
  Its learned retreat is checked in every game (`reason8.bot.general_retreat`): the cut in
  force follows from the AI options, a team that rates hit units writes its totals, and with
  log_inputs on every unit it rated is logged with a risk. With --general the cut is compared
  with the manifest's too, and the trees are evaluated again on every logged row: a risk off
  by more than 0.0001 is an error.

Unified player: with the unified player (ADR 0006), per team the decisions by action, the
  ones that gave no command and why, and the network's times (`reason8.bot.unified_player`).
  --max-decision-ms limits its slowest decision. A command that waited for the budget, a
  decision of another model, an unknown action, missing or damaged records of the governor or
  of the totals and a network that could not be read or run are errors. The team passes when
  the network made a decision.

Pings: per team and in all, the map pings the bot gave its team about big fights,
  by kind, per game minute and in the busiest minute, the pings the rule wanted and
  the limits held back, and the fights that were over and big
  (`reason8.bot.team_pings`); pings with the option off are an error.

Inputs: the comparisons with --state, --model and --policy need the full inputs the
  library logs only with the AI option log_inputs on, as evaluation games and
  `reason8 bot game` set it; a log without them says so in `notes` and compares nothing,
  which fails with --policy. So does a record that a team which logs them lacks. A damaged
  record of a decision or of its order is an error in every check, and is not counted
  (`reason8.bot.builder_records`).
  The entities the library gave the policy and the army model are compared with the
  export's as the state format each model was trained on places them, which the model's
  record names (`reason8.bot.events.state_format`); --policy-table names the policy
  table whose unit types number the models' inputs, when it is not the table of the
  models the bot plays today.

Live state: the state lines the scripts log every 30 s of game
  time, counted per team; with --state compared with the state export
  (`reason8.bot.live_state`).

Log: whether the AI loaded, which version and scripts, and script
  errors, from the engine log. An AI that fails to load or compile does not stop the game:
  its team stands still. With our BARb library (`reason8 bot build`), also the command
  governor of each team (`reason8.bot.budget`): that the library was built for
  the engine it ran in, that every command the AI gave was sent, replaced by a
  newer order to the same unit, withdrawn on unit loss, expired, or still held
  at the end (none dropped), and that the actions it sent kept every window
  of the budget of ADR 0004. A governor that was off passes, unless --governor
  names the mode the game was meant to be played in.

Budget in the replay (always): each team's commands in the replay, counted as
  actions the way a player's are, and the most in each window of the budget.
  Replay actions and windows are diagnostic. The replay can split a batch across frames
  or join commands sent in different frames. It also lacks the finish times of units.
  The current budget compares replay commands with successful sends instead. A forced
  shutdown can leave the last sends in transit (`budget.check_replay`).

Prints one JSON object. The exit code is non-zero when the model decided no
order for a team, no team was played by the AI, or ``log.errors`` names a problem: the AI
did not load cleanly, a record or answer is wrong, or --state or --policy found the builders'
inputs or stops further from the export or the policy's file than a sound game's
(`reason8.bot.policy_inputs.errors`, `stop_errors`, `reason8.bot.model_inputs.errors`).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from reason8.analysis.apm import ActionCounter
from reason8.bot import (
    army_answers,
    budget,
    builder_records,
    events,
    live_state,
    model_inputs,
    next_order,
    policy_inputs,
    team_pings,
    unified_player,
)
from reason8.bot.events import Event
from reason8.context import inputs_and_answers
from reason8.game.maps import load_map_list
from reason8.headless.state import read_records
from reason8.replays.parse import default_parser, parse_replay
from reason8.replays.replay import Replay

# What CircuitAI logs when an AngelScript file fails to load, compile or run
SCRIPT_ERRORS = (
    "Script: Fix compilation errors!",
    "Script: Unable to add section!",
    "Script: Unrecoverable error",
    " : ERR ",
    "Exception:",
    "is missing!",
)
# What the engine logs when it cannot load the AI at all. The game still runs,
# and the AI's team stands still.
ENGINE_ERRORS = ("[FetchSkirmishAILibrary]", "[StoreSkirmishAILibInfo]")
# The engine prefixes an AI's log lines with the `name` of its AIInfo.lua, not its short
# name. `reason8 bot build --short-name` sets both; an AI built before it did logs as
# Reason8 whatever its short name.
LOGGED_NAME = "Reason8"
# A line of one of our scripts or of our library about one team: "Reason8 ...: team N: ".
TEAM_LINE = re.compile(r"Reason8 [a-z ]+: team (\d+): ")


def replay_budget(replay: Replay, team: int, band: str = budget.DEFAULT_BAND) -> dict:
    """One team's commands in the replay, counted as actions, against the band's windows."""
    counter = ActionCounter()
    commands = 0
    for event in replay.events:
        if event.get("type") == "cmd" and event.get("team") == team:
            commands += 1
            counter.event(event)
    return {
        "commands": commands,
        "actions": len(counter.frames),
        "windows": budget.windows_kept(counter.frames, band),
    }


# The side of a unit, from the prefix of its name.
SIDE_OF_PREFIX = {"arm": "armada", "cor": "cortex", "leg": "legion"}


def ordered_side(replay: Replay, team: int) -> str | None:
    """The side of the first unit the team ordered, or None when it ordered nothing."""
    for order in replay.build_orders(team=team):
        if side := SIDE_OF_PREFIX.get((order.unit or "")[:3]):
            return side
    return None


def check_replay(
    replay: Replay,
    ai_short_name: str,
    model_orders: Mapping[int, Mapping] | None = None,
    unified: Mapping[int, Mapping] | None = None,
) -> list[dict]:
    """One result per team that the AI played. A team in `model_orders` (the
    `reason8.bot.next_order.summary` of its log) had the model decide its builders' next
    orders: it matches when the model decided some. A team in `unified` (the
    `reason8.bot.unified_player.summary` of its log) had the unified player decide all of
    them, and matches when that made a decision.

    A lobby that leaves an AI's faction on random writes ``Random`` into the replay, and the
    game picks the side at the start. The side of the first unit the team ordered is then
    used."""
    results = []
    for ai in sorted(replay.ais, key=lambda ai: ai["teamId"]):
        if ai.get("shortName") != ai_short_name:
            continue
        side = (ai.get("faction") or "").lower()
        if side not in SIDE_OF_PREFIX.values():
            side = ordered_side(replay, ai["teamId"]) or side
        result = {"team": ai["teamId"], "side": side, "version_in_replay": ai.get("version")}
        result["replay_budget"] = replay_budget(replay, ai["teamId"])
        if isinstance(model_orders, str):  # not checked, and why
            result["next_order"] = model_orders
            result["matches"] = None  # no evidence either way
            results.append(result)
            continue
        if found := (unified or {}).get(ai["teamId"]):
            result["next_order"] = None
            result["matches"] = found["decisions"] > 0
            results.append(result)
            continue
        team_orders = (model_orders or {}).get(ai["teamId"])
        result["next_order"] = dict(team_orders) if team_orders else None
        result["matches"] = bool(team_orders) and team_orders["idle_builders"] > 0
        if not result["matches"]:
            result["error"] = "the model decided no order for this team"
        results.append(result)
    return results


#: What the check says when a comparison was asked for and the library logged no inputs.
NO_INPUTS = (
    "the AI ran with the option log_inputs off (the default outside evaluation games), so "
    "the log has no inputs or entities of the builders' decisions and no inputs of the army's; "
    "they were not compared with the state export"
)
FRAME = re.compile(r"\bframe (\d+)\b")
FRAMES_PER_MINUTE = 30 * 60


def count_size(sizes: dict[int, dict], team: int, line: str, message: str) -> None:
    """Add one of the AI's lines about `team` (`line` as the log has it) to the team's log
    size, and the last game frame its messages name."""
    size = sizes.setdefault(team, {"lines": 0, "bytes": 0, "last_frame": 0})
    size["lines"] += 1
    size["bytes"] += len(line.encode("utf-8"))
    if frame := FRAME.search(message):
        size["last_frame"] = max(size["last_frame"], int(frame.group(1)))


def log_size_summary(size: Mapping) -> dict:
    """A team's log size, with the bytes per game minute up to the last frame named."""
    minutes = size["last_frame"] / FRAMES_PER_MINUTE
    return {
        **size,
        "bytes_per_minute": round(size["bytes"] / minutes) if minutes else None,
    }


def count_wait(waits: dict[int, dict], event: Event) -> None:
    """Add an idle unit waiting out its reaction delay to its team's waits: how many there
    were, their total and the longest, in whole seconds. A bot whose units stand idle shows
    here, which the orders alone do not tell."""
    seconds = event.frames // live_state.SECOND
    counts = waits.setdefault(event.team, {"waits": 0, "seconds": 0, "longest_seconds": 0})
    counts["waits"] += 1
    counts["seconds"] += seconds
    counts["longest_seconds"] = max(counts["longest_seconds"], seconds)


SCHEDULED_QUIT = re.compile(r"Adding debug command, (\d+), quitforce$")
FORCED_QUIT = re.compile(r"\[f=(\d+)\] Executing debugcommand, quitforce$")


def check_loading(infolog: Path, ai_short_name: str, teams_played: set[int] | None = None) -> dict:
    """Loaded version and scripts of the AI, and its errors, from the engine log: what only
    the engine and the scripts' loader write there.

    The AI's lines are those under its short name or, for an AI built under another short
    name before its log said so, under `LOGGED_NAME`. With `teams_played` (the teams the
    replay gives the AI) only the lines of our scripts and library about those teams are
    counted, so that two variants in one game are told apart."""
    names = sorted({ai_short_name, LOGGED_NAME})
    prefix = re.compile(rf"Skirmish AI <({'|'.join(map(re.escape, names))})-([^>]*)>: (.*)")
    versions: set[str] = set()
    scripts: list[str] = []
    errors: list[str] = []
    log_size: dict[int, dict] = {}
    scheduled_quit = quit_frame = None
    with infolog.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if any(needle in line for needle in ENGINE_ERRORS):
                errors.append(line.split("] ", 1)[-1].strip()[:300])
            if "quitforce" in line:
                if planned := SCHEDULED_QUIT.search(line):
                    scheduled_quit = int(planned[1])
                if (quit := FORCED_QUIT.search(line)) and int(quit[1]) == scheduled_quit:
                    quit_frame = scheduled_quit
            match = prefix.search(line)
            if not match:
                continue
            message = match.group(3).rstrip()
            team_of_line = TEAM_LINE.match(message)
            if (
                teams_played is not None
                and team_of_line
                and int(team_of_line.group(1)) not in teams_played
            ):
                continue
            versions.add(match.group(2))
            if team_of_line:
                count_size(log_size, int(team_of_line.group(1)), line, message)
            if message.startswith("Load script: "):
                scripts.append(message.removeprefix("Load script: "))
            if any(needle in message for needle in SCRIPT_ERRORS):
                errors.append(message[:300])
    if not scripts:
        errors.append(f"the log has no script loaded by {ai_short_name}")
    return {
        "versions_loaded": sorted(versions),
        "forced_quit_frame": quit_frame,
        "scripts_loaded": sorted(set(scripts)),
        # the engine log's lines of our library and scripts per team: what a person reads
        "log_size_by_team": {
            team: log_size_summary(size) for team, size in sorted(log_size.items())
        },
        "errors": errors,
    }


def check_infolog(
    infolog: Path,
    ai_short_name: str,
    teams_played: set[int] | None = None,
    game: events.GameEvents | None = None,
    max_decision_ms: float | None = None,
) -> dict:
    """`check_loading` of the engine log and `check_events` of the game's records (`game`,
    by default those `reason8.bot.events.load` finds for the engine log), together."""
    if game is None:
        game = events.load(infolog, (ai_short_name, LOGGED_NAME), teams=teams_played)
    log = check_loading(infolog, ai_short_name, teams_played)
    if reason := not_checked(game):
        return {"source": game.summary(), **log, **dict.fromkeys(RECORD_CHECKS, reason)}
    found = check_events(game, max_decision_ms=max_decision_ms)
    log["errors"] += found.pop("errors")
    return {"source": game.summary(), **log, **found}


#: What a check says it could not check for a game whose library wrote no event file
#: (``event_file=off``): its engine log holds only summaries, so a missing fact there is no
#: evidence, and such a check does not fail.
NOT_CHECKED = "not checked: this game has no event file"
#: The same for the engine log of a game that has its event file (--engine-log).
SUMMARIES_ONLY = (
    "not checked: read from the engine log, which holds only summaries; the game's event file "
    "has the rest"
)


def not_checked(game: events.GameEvents) -> str | None:
    """Why the checks that read the library's records are not made, or None when they are:
    the records come from an engine log that holds only the library's summaries."""
    if game.without_file:
        return NOT_CHECKED
    if game.summaries_only:
        return SUMMARIES_ONLY
    return None


#: The checks that read the library's records.
RECORD_CHECKS = (
    "governor_by_team",
    "live_state_by_team",
    "reaction_waits_by_team",
    "next_order_by_team",
    "army_by_team",
    "army",
    "pings_by_team",
    "pings",
    "control_by_team",
    "general_times_by_team",
    "general_retreats_by_team",
    "unified_times_by_team",
    "unified_player_by_team",
)

#: The fields of the bot's own army control at the end of a game (``control_totals``).
CONTROL_TOTALS = events.KINDS["control_totals"]
#: Notices that leave the army without its controller (or without its answers) for the
#: rest of the game, or for one decision (``general_failed``, until the third in a row), or
#: the general without a part of the map or without its pings.
FAILED_ARMY_NOTICES = frozenset(
    {
        "army_control_unknown",
        "army_missing",
        "army_unreadable",
        "general_missing",
        "general_unknown",
        "general_unreadable",
        "general_no_start",
        "general_no_start_spots",
        "general_ground_mismatch",
        "general_no_ground",
        "general_no_spots",
        "general_no_front",
        "general_pings_failed",
        "general_failed",
        "general_retreat_unreadable",
        "general_retreat_unknown",
        "general_explore_unknown",
    }
)


def control_problems(team: int, totals: Mapping) -> list[str]:
    """What makes a game with the bot's own army control invalid: a unit that left the control
    task, or an order to one of its units that the controller did not give."""
    problems = []
    if totals["left"]:
        problems.append(f"army control of team {team}: {totals['left']} units left the task")
    if totals["foreign_orders"]:
        problems.append(
            f"army control of team {team}: {totals['foreign_orders']} orders to its units "
            "from elsewhere"
        )
    return problems


def unread_lines(game: events.GameEvents) -> list[str]:
    """What the game's event files hold that no check has read."""
    return [f"the event file is not read whole: {problem}" for problem in events.unread(game)]


def repeated_records(records: Iterable[Event]) -> list[str]:
    """The records a team wrote again of what it writes once (`events.once_key`)."""
    written = Counter(
        (event.team, key)
        for event in records
        if (key := events.once_key(event.kind, event.fields())) is not None
    )
    return [
        f"team {team}: {count} {' '.join(map(str, key))} records, not one"
        for (team, key), count in written.items()
        if count > 1
    ]


def slowest_decision_problems(event: events.Event, limit_ms: float | None) -> list[str]:
    """Whether the slowest decision of a record of times kept the limit. Nothing compares
    with a NaN, so a time that is no number is a problem of its own; older logs of the
    general have none."""
    slowest, what = event.max_ms, f"{event.kind} of team {event.team}: slowest decision took"
    if slowest is None and event.kind != "unified_times":
        return []
    if not events.is_finite_number(slowest) or slowest < 0:
        return [f"{what} {slowest!r}, no time"]
    if limit_ms is not None and slowest > limit_ms:
        return [f"{what} {slowest:.1f} ms (limit {limit_ms:.1f} ms)"]
    return []


def check_events(game: events.GameEvents, max_decision_ms: float | None = None) -> dict:
    """What the library did, per team, from its records (`reason8.bot.events`): the
    governor, the live state, the reaction delays waited out, the model's orders and the
    army's answers, with the errors among them."""
    errors = unread_lines(game) + repeated_records(game.events)
    state_lines: dict[int, list[dict]] = {}
    model_teams: dict[int, dict] = {}
    army_teams: dict[int, dict] = {}
    ping_teams: dict[int, dict] = {}
    waits: dict[int, dict] = {}
    no_waits: Counter[int] = Counter()
    control: dict[int, dict] = {}
    control_teams: set[int] = set()
    timings = {"general_times": {}, "general_retreats": {}, "unified_times": {}}
    for event in game.events:
        if damage := builder_records.damage(event):
            errors.append(damage)
            continue
        if event.team < 0:
            continue
        army_model = event.kind == "model" and event.role == "army"
        if event.kind in events.NEXT_ORDER_KINDS and not army_model:
            next_order.count_event(model_teams, event)
        if event.kind in events.ARMY_KINDS or army_model:
            army_answers.count_event(army_teams, event)
        if event.kind in events.PING_KINDS:
            team_pings.count_event(ping_teams, event)
        if event.kind == "notice" and event.code in FAILED_ARMY_NOTICES:
            errors.append(f"army of team {event.team}: {event.text}"[:300])
        if event.kind == "notice" and event.code in unified_player.FAILED_NOTICES:
            errors.append(f"unified player of team {event.team}: {event.text}"[:300])
        if event.kind == "state":
            state_lines.setdefault(event.team, []).append(live_state.from_event(event))
        if event.kind == "reaction_wait":
            if events.is_whole(event.frames) and event.frames > 0:
                count_wait(waits, event)
            else:
                no_waits[event.team] += 1
        if event.kind == "control_totals":
            control[event.team] = {name: getattr(event, name) for name in CONTROL_TOTALS}
        if event.kind == "army_control":
            control_teams.add(event.team)
        if event.kind in timings:
            timings[event.kind][event.team] = event.fields()
            errors += slowest_decision_problems(event, max_decision_ms)
    army = {team: army_answers.summary(counts) for team, counts in sorted(army_teams.items())}
    for team, found in army.items():
        if found["never_returned"]:
            errors.append(f"army of team {team}: {found['never_returned']} units never returned")
    for team in sorted(control_teams - control.keys()):
        errors.append(f"army control of team {team}: no totals: the AI did not end cleanly")
    for team, totals in sorted(control.items()):
        errors += control_problems(team, totals)
    pings = {team: team_pings.summary(counts) for team, counts in sorted(ping_teams.items())}
    for team, found in pings.items():
        errors += team_pings.problems(team, found)
    governor = budget.governor_events(game.events)
    for team, checked in governor.items():
        errors += [f"governor of team {team}: {problem}" for problem in checked["problems"]]
    unified = {
        team: found
        for team, records in sorted(game.by_team().items())
        if (found := unified_player.summary(records)) is not None
    }
    for team, found in unified.items():
        errors += [
            f"unified player of team {team}: {problem}"
            for problem in unified_player.problems(found, governor.get(team))
        ]
    if game.capped:
        errors.append("the event file reached its size cap: the counts end there")
    next_order_by_team = {
        team: next_order.summary(counts) for team, counts in sorted(model_teams.items())
    }
    decided = {team: found["idle_builders"] for team, found in next_order_by_team.items()}
    errors += [
        f"team {team}: {count} reaction waits are no whole number of frames above 0"
        for team, count in sorted(no_waits.items())
    ]
    errors += wait_problems(game, decided, waits)
    if max_decision_ms is not None:
        for team, found in next_order_by_team.items():
            slow = found["slow_decisions"]
            if slow["max_ms"] is not None and slow["max_ms"] > max_decision_ms:
                errors.append(
                    f"next order of team {team}: slowest decision took "
                    f"{slow['max_ms']:.1f} ms ({slow['count']} slow decisions, "
                    f"limit {max_decision_ms:.1f} ms)"
                )
    return {
        "governor_by_team": governor,
        "live_state_by_team": dict(sorted(state_lines.items())),
        "reaction_waits_by_team": dict(sorted(waits.items())),
        "next_order_by_team": next_order_by_team,
        "army_by_team": army,
        "army": army_answers.total(army) if army else None,
        "errors": errors,
        "notes": [],
        "pings_by_team": pings,
        "pings": team_pings.total(pings) if pings else None,
        "control_by_team": dict(sorted(control.items())),
        "unified_player_by_team": unified,
        **{f"{kind}_by_team": dict(sorted(teams.items())) for kind, teams in timings.items()},
        # teams whose AI said it logs no inputs (the AI option log_inputs off)
        "inputs_off_teams": sorted(
            {
                event.team
                for event in game.events
                if event.kind == "notice" and event.code == "inputs_off"
            }
        ),
    }


#: The builders' decisions of a team after which it must have waited out a reaction delay. In
#: 272 saved team-games the first wait came after 22 at most, and all had 16 waits or more.
DECISIONS_WITH_A_WAIT = 50


def wait_problems(
    game: events.GameEvents, decided: Mapping[int, int], waits: Mapping[int, Mapping]
) -> list[str]:
    """The teams whose waits do not show the reaction delays they were started with: only
    the option in the start record says what was asked for, only the waits that it was
    played. `decided` are the builders' decisions by team. The engine log has no options, so
    a game read from it is not judged."""
    if game.source != "events":
        return []
    options = {event.team: event.options for event in game.events if event.kind == "start"}
    problems = [
        f"team {team}: no start record says whether its reaction delays were on"
        for team, decisions in sorted(decided.items())
        if team not in options and decisions >= DECISIONS_WITH_A_WAIT
    ]
    for team, asked in sorted(options.items()):
        # as the library reads the option (ai/native/LiveState.cpp): on unless it says off
        delays = asked.get("reaction_delays", "on") if isinstance(asked, Mapping) else None
        if not isinstance(delays, str):
            problems.append(f"team {team}: its start record has no readable reaction_delays")
            continue
        waited = waits.get(team, {}).get("waits", 0)
        decisions = decided.get(team, 0)
        if delays != "off" and not waited and decisions >= DECISIONS_WITH_A_WAIT:
            problems.append(
                f"team {team}: no unit waited out a reaction delay in {decisions} "
                "decisions, with the delays on"
            )
        if delays == "off" and waited:
            problems.append(
                f"team {team}: {waited} units waited out a reaction delay, with the delays off"
            )
        problems += army_wait_problems(team, game.of_team(team), delayed=delays != "off")
    return problems


def army_wait_problems(team: int, records: Iterable[Event], *, delayed: bool) -> list[str]:
    """Whether the army model says it answers threats at once (`no_reaction_delays`) when it
    should not, or does not say so when it should. Only a team that loaded one says it."""
    records = list(records)
    at_once = any(
        event.kind == "notice" and event.code == "no_reaction_delays" for event in records
    )
    if delayed and at_once:
        return [f"team {team}: its army answers without reaction delays, with the delays on"]
    has_army_model = any(event.kind == "model" and event.role == "army" for event in records)
    if not delayed and has_army_model and not at_once:
        return [f"team {team}: its army answers with reaction delays, with the delays off"]
    return []


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("replay", type=Path, help="the recorded game (.sdfz)")
    parser.add_argument("--ai", default="Reason8", help="short name of the AI to check")
    parser.add_argument("--infolog", type=Path, required=True, help="the run's infolog.txt")
    parser.add_argument(
        "--events",
        type=Path,
        nargs="+",
        help="the game's event files (default: those in reason8/events/ next to --infolog)",
    )
    parser.add_argument(
        "--engine-log",
        action="store_true",
        help="read what the library did from the engine log even when the game has event "
        "files (to compare the two)",
    )
    parser.add_argument(
        "--state",
        type=Path,
        help="state file of the replay (reason8 headless run --snapshots --out). Fail if the "
        "policy’s logged inputs or units disagree with the replay beyond a sound game’s",
    )
    parser.add_argument("--parser", type=Path, help="sdfz-demo-parser binary")
    parser.add_argument(
        "--inputs",
        type=Path,
        help="with --state: the definition of the inputs and answers the policy reads "
        f"(default: <models>/{inputs_and_answers.RELATIVE_PATH})",
    )
    parser.add_argument(
        "--policy-table",
        type=Path,
        help="with --state: the policy table whose unit types number the inputs of the "
        "policy and the army model the AI played (default: the current policy table, "
        "<data dir>/datasets/policy_v2)",
    )
    parser.add_argument(
        "--general",
        type=Path,
        help="the army general's folder the AI played (its reason8/army_general folder). With "
        "--state: the unit kinds the library read and the channels its network reads "
        "(default: the kinds from the game's unit files, every channel compared). For a "
        "general that decides pushes: its answers to the logged inputs are computed again. "
        "For a learned retreat: the risks of the logged units, and the cut of its manifest",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        help="the policy file the AI played (.r8onnx): compute again the stop answers of "
        "the batches of the decisions whose inputs the library logged",
    )
    parser.add_argument(
        "--max-decision-ms",
        type=float,
        default=None,
        help="fail when a builder slow_decision (logged at >= 50 ms), army placement, "
        "retreat check or decision of the unified player exceeds this many milliseconds",
    )
    parser.add_argument(
        "--governor",
        choices=budget.GOVERNOR_MODES,
        help="the mode of the command governor every team has to have played (the AI option "
        "command_budget): without it a game played with no budget passes",
    )


def unread_comparisons(args: argparse.Namespace, reason: str) -> list[str]:
    """An error for each comparison asked for that `reason` kept from being made: a check
    that was asked for and not made has not passed."""
    asked = {
        "--state": args.state,
        "--policy": args.policy,
        "--general": args.general,
        "--governor": args.governor,
        "--max-decision-ms": args.max_decision_ms,
    }
    return [f"{option}: {reason}" for option, value in asked.items() if value is not None]


def general_problems(by_team: Mapping, bundle: Path | None) -> list[str]:
    """What keeps the general's logged inputs from being compared with the state: damaged
    records, or a folder that is not a general's."""
    from reason8.bot import general_decisions, general_inputs

    problems = general_decisions.malformed(by_team)
    folder = general_inputs.bundle_problem(bundle) if bundle else None
    return problems + ([folder] if folder else [])


def run(args: argparse.Namespace) -> int:
    document, _ = parse_replay(args.parser or default_parser(), args.replay)
    played = {ai["teamId"] for ai in Replay(document).ais if ai.get("shortName") == args.ai}
    game = events.load(
        args.infolog,
        (args.ai, LOGGED_NAME),
        teams=played,
        replay=args.replay,
        event_paths=args.events,
        engine_log=args.engine_log,
    )
    log = check_infolog(args.infolog, args.ai, played, game, max_decision_ms=args.max_decision_ms)
    reason = not_checked(game)
    teams = check_replay(
        Replay(document),
        args.ai,
        model_orders=log["next_order_by_team"],
        unified=None if reason else log["unified_player_by_team"],
    )
    by_team = {} if reason else game.by_team()
    if reason:
        requested = {
            "army_inputs_by_team": args.state,
            "general_inputs_by_team": args.state,
            "model_inputs_by_team": args.state,
            "policy_stops_by_team": args.policy,
            "policy_inputs_by_team": args.state,
        }
        log |= {name: reason for name, wanted in requested.items() if wanted}
        log["errors"] += unread_comparisons(args, reason)
    else:
        records = list(read_records(args.state, snapshots=True)) if args.state else []
        errors, notes = budget.check_replay(
            log["governor_by_team"],
            Replay(document).events,
            by_team,
            quit_frame=log.get("forced_quit_frame"),
            state=records,
        )
        log["errors"].extend(errors)
        log["notes"].extend(notes)
        if args.governor:
            log["errors"] += budget.mode_problems(log["governor_by_team"], played, args.governor)
    if args.state and any(event.kind == "army_inputs" for event in game.events):
        from reason8.bot import army_inputs

        log["army_inputs_by_team"] = army_inputs.compare_game(
            by_team, args.state, args.replay, policy_dir=args.policy_table
        )
    general_logged = any(event.kind == "general_inputs" for event in game.events)
    unusable = general_problems(by_team, args.general) if args.state and general_logged else []
    if unusable:
        log["errors"].extend(unusable)
        log["general_inputs_by_team"] = f"not checked: {unusable[0]}"
    elif args.state and not reason and general_logged:
        from reason8.bot import general_bias, general_inputs

        log["general_inputs_by_team"] = general_inputs.compare_game(
            by_team, args.state, Replay(document).meta.get("map"), bundle=args.general
        )
        for team, report in log["general_inputs_by_team"].items():
            log["errors"].extend(general_inputs.comparison_errors(team, report["inputs"]))
        inputs = {team: report["inputs"] for team, report in log["general_inputs_by_team"].items()}
        log["errors"].extend(general_inputs.kind_errors(inputs))
        log["notes"].extend(general_inputs.kind_notes(inputs))
        log["errors"].extend(general_inputs.memory_errors(log["general_inputs_by_team"]))
        log["notes"].extend(general_inputs.memory_notes(log["general_inputs_by_team"]))
        log["errors"].extend(general_inputs.class_errors(log["general_inputs_by_team"]))
        log["notes"].extend(general_inputs.library_memory_notes(log["general_inputs_by_team"]))
        lean = general_bias.over_game(
            [report.pop("signed") for report in log["general_inputs_by_team"].values()]
        )
        log["general_inputs_lean"] = lean
        log["errors"].extend(general_bias.errors(lean))
        log["notes"].extend(general_bias.notes(lean, with_network=args.general is not None))
    if not reason:
        from reason8.bot import general_explore

        explored = general_explore.compare_game(by_team)
        if explored:
            log["general_explore_by_team"] = explored
            log["errors"].extend(general_explore.errors(explored))

        from reason8.bot import general_push

        pushed = general_push.compare_game(by_team, args.general)
        if pushed:
            log["general_push_by_team"] = pushed
            log["general_push_agreement"] = general_push.agreement(
                by_team, {ai["teamId"]: ai["allyTeamId"] for ai in Replay(document).ais}
            )
            log["errors"].extend(general_push.errors(pushed))
        elif args.general:
            log["errors"].extend(general_push.identity_errors(by_team, args.general))

        from reason8.bot import general_retreat

        retreated = general_retreat.compare_game(by_team, args.general)
        if retreated:
            log["general_retreat_by_team"] = retreated
            log["errors"].extend(general_retreat.errors(retreated))
    definition_path = args.inputs or inputs_and_answers.default_path()
    builders = by_team if args.state or args.policy else {}
    log["errors"].extend(builder_records.missing(builders))
    if builder_records.malformed(builders):  # `check_events` has reported them
        builders = {}
    if args.state and not reason and not definition_path.is_file():
        undefined = f"no definition of the inputs at {definition_path}"
        log["model_inputs_by_team"] = f"not checked: {undefined}"
        if any(event.kind == "inputs" for lines in builders.values() for event in lines):
            log["errors"].append(f"--state: {undefined}")
    elif args.state and not reason:
        definition = inputs_and_answers.load(definition_path)
        map_name = Replay(document).meta.get("map")
        map_list = load_map_list()
        log["model_inputs_by_team"] = {
            team: model_inputs.compare(
                team_events,
                records,
                team,
                definition,
                map_name=map_name,
                map_list=map_list,
            )
            for team, team_events in builders.items()
            if any(event.kind == "inputs" for event in team_events)
        }
        log["errors"].extend(model_inputs.errors(log["model_inputs_by_team"]))
    if args.policy and not reason:
        log["policy_stops_by_team"] = {
            team: policy_inputs.compare_stops(team_events, args.policy)
            for team, team_events in builders.items()
            if any(event.kind == "batch_follows" for event in team_events)
        }
        log["errors"].extend(policy_inputs.stop_errors(log["policy_stops_by_team"]))
    if (args.state or args.policy) and not reason and log["inputs_off_teams"]:
        log["notes"].append(f"teams {log['inputs_off_teams']}: {NO_INPUTS}")
        if args.policy:
            log["errors"].append(f"--policy: teams {log['inputs_off_teams']} logged no inputs")
    if args.state and not reason:
        log["policy_inputs_by_team"] = policy_inputs.compare_game(
            builders,
            args.state,
            Replay(document),
            policy_dir=args.policy_table,
            policy_file=args.policy,
        )
        log["errors"].extend(policy_inputs.errors(log["policy_inputs_by_team"]))
        for team, report in log["policy_inputs_by_team"].items():
            differences = report.get("global_awareness_scalars", {}).get("first_mismatch", {})
            if differences:
                log["errors"].append(
                    f"team {team} map inputs disagree with replay: {', '.join(differences)}"
                )
    state_lines = log.pop("live_state_by_team")
    if isinstance(state_lines, str):
        log["live_state_by_team"] = state_lines
    elif args.state:
        log["live_state_by_team"] = {
            team: live_state.compare(lines, read_records(args.state, snapshots=True), team)
            for team, lines in state_lines.items()
        }
    else:
        log["live_state_lines"] = {team: len(lines) for team, lines in state_lines.items()}
    # a check fails only on evidence: a team not checked (None) does not fail
    ok = bool(teams) and all(team["matches"] is not False for team in teams) and not log["errors"]
    print(json.dumps({"teams": teams, "log": log, "ok": ok}, indent=1))
    return 0 if ok else 1
