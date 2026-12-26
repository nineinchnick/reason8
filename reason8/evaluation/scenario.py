"""Play a scripted scenario: a short game from a fixed situation, and what the bot did in it.

Usage::

    # the raid on the extractors: 10 games (seeds 1 to 10), one at a time
    uv run reason8 eval scenario raid_on_extractors --data-dir data/bar \\
        --game "Beyond All Reason test-32018-ad135b9" \\
        --engine-dir data/bar/engine-variants/reason8 \\
        --ai-option army_control=threats --out data/eval/scenarios/raid-army-on
    # every scenario of the repo, each into its own folder of --out
    uv run reason8 eval scenario all ... --out data/eval/scenarios/army-on
    # the games of a folder played before, measured again from their files
    uv run reason8 eval scenario raid_on_extractors ... --measure-again \\
        --out data/eval/scenarios/raid-army-on

The games that judge the bot (`reason8 eval games`, ADR 0003) show a raid or a push a few
times each, at moments of their own. A scenario shows one situation every time: the bot
finds itself with a base and units, and an enemy group does what the scenario says. It is a
check to run next to those games, not in place of them: it says whether the bot defended,
not whether it plays well.

**A scenario is a file** (``reason8/evaluation/scenarios/<name>.toml``, or any path): the
map, the game time, and for the bot's team and the enemy's the faction, the start point and
every unit with its place; for the enemy also its orders. Adding a scenario is adding a
file.

**How the situation is set up.** The game has single-player scenarios of its own, and its
"Scenario Loadout" gadget places the units a start script lists in the mod option
``scenariooptions`` before the first frame, in place of the commanders; this command writes
that option. The bot's team is played by the evaluated AI, which learns of its units through
the engine's interface for AIs as in any game and sees the enemy only by its own sight and
radar. No AI plays the enemy's team (the engine's NullAI holds it): the host, a spectator,
gives its units their orders with the widget ``reason8_scenario_orders.lua``, which a
spectator may do only in the engine's god mode, so the start script turns cheats and god
mode on in its first frames (the game's ``debugcommands`` mod option). Every scenario game
runs that way, and its ``result.json`` says so (``god_mode``); only the host uses it, and
only for those orders. The host also writes the state export, as in `reason8 eval games`.

**What is measured**, per game, from the state export and the bot's event file
(`MEASURES`): what the bot lost and killed, when it first saw and first hit the enemy, and
whether and when its army model answered. Each game's folder keeps its start script, engine
log, replay, state file and event file, and ``result.json``; only a game with matching inputs
can be resumed. The table printed at the end has each measure's mean and spread over the
selected games: the spread between games of one setup is what a difference between two
builds has to beat, and `reason8 eval scenario-compare` says whether two folders differ.
The seed does not make two games alike (the bot draws its orders anew in every game), so a
comparison is 10 games a build, whatever their seeds.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import statistics
import threading
import time
import tomllib
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from reason8.bot import events as bot_events
from reason8.bot.check import FAILED_ARMY_NOTICES
from reason8.bot.game import FRAMES_PER_MINUTE, SIDES, ai_fields, ai_options, parse_options
from reason8.evaluation.games import (
    _sha256,
    available_gigabytes,
    installed_content,
    parse_seeds,
    verified_result,
)
from reason8.game.maps import encode_option
from reason8.game.unitdefs import UnitDef, game_unit_defs
from reason8.headless import run as headless_run
from reason8.headless.state import read_records

SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"
ORDERS_WIDGET = headless_run.STATE_WIDGET.with_name("reason8_scenario_orders.lua")
ORDERS_SETTING = "Reason8ScenarioOrders"
STATE_NAME = "state.jsonl.gz"
RESULT_NAME = "result.json"
SELECTION_NAME = "selection.json"
RESULT_FIELDS = ("scenario", "game", "seed", "ai", "options")
SPEED = 100
WORKER_THREADS = 1
SNAPSHOT_SECONDS = 5
SPREAD_NAME = "spread.json"
#: In place of a scenario's name: every scenario of the repo.
ALL = "all"
BOT_TEAM, ENEMY_TEAM = 0, 1
ORDER_KINDS = ("move", "fight", "patrol")
FRAMES_PER_SECOND = 30
#: The frames the start script turns cheats and god mode on at. The engine carries the two
#: commands out a second later (frame 30 in every game played), and an order given before
#: that is refused, so the first order comes no sooner than `FIRST_ORDER_SECOND`.
CHEAT_FRAME, GOD_MODE_FRAME = 1, 2
FIRST_ORDER_SECOND = 2

#: The AI option that says who commands the army, and its value for BARb's military manager.
ARMY_CONTROL, BARB_CONTROL = "army_control", "barb"
UNPROVEN = "nothing shows that the controller asked for had the army"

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


@dataclass(frozen=True)
class Order:
    """An order to every unit a team has at `second`: to `x`, `z`, in place of what the
    units were doing or (`queued`) after it."""

    second: float
    kind: str
    x: float
    z: float
    queued: bool


@dataclass(frozen=True)
class ScenarioTeam:
    side: str
    start: tuple[float, float]
    units: tuple[tuple[str, float, float], ...]  # unit type, x, z
    orders: tuple[Order, ...] = ()


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    map_name: str
    minutes: float
    bot: ScenarioTeam
    enemy: ScenarioTeam

    @property
    def frames(self) -> int:
        return round(self.minutes * FRAMES_PER_MINUTE)


class ScenarioError(ValueError):
    """A scenario file that cannot be played, and why."""


def _place(value: object, what: str) -> tuple[float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(number, int | float) for number in value)
    ):
        raise ScenarioError(f"{what}: expected [x, z], got {value!r}")
    return float(value[0]), float(value[1])


def _team(document: object, what: str) -> ScenarioTeam:
    if not isinstance(document, dict):
        raise ScenarioError(f"no [{what}] section")
    side = document.get("side")
    if side not in SIDES:
        raise ScenarioError(f"{what}.side: expected one of {', '.join(SIDES)}, got {side!r}")
    units = []
    for unit in document.get("units", []):
        if not isinstance(unit, list) or len(unit) != 3 or not isinstance(unit[0], str):
            raise ScenarioError(f'{what}.units: expected ["unit type", x, z], got {unit!r}')
        units.append((unit[0].lower(), *_place(unit[1:], f"{what}.units {unit[0]}")))
    if not units:
        raise ScenarioError(f"{what}.units is empty")
    orders = []
    for order in document.get("orders", []):
        kind, second, path = order.get("order"), order.get("second"), order.get("path")
        if kind not in ORDER_KINDS:
            raise ScenarioError(f"{what}.orders: order is one of {', '.join(ORDER_KINDS)}")
        if not isinstance(second, int | float) or second < FIRST_ORDER_SECOND:
            raise ScenarioError(
                f"{what}.orders: second must be a number of at least {FIRST_ORDER_SECOND}"
            )
        if not isinstance(path, list) or not path:
            raise ScenarioError(f"{what}.orders: path is a list of [x, z] places")
        for index, place in enumerate(path):
            x, z = _place(place, f"{what}.orders path")
            orders.append(Order(float(second), kind, x, z, queued=index > 0))
    return ScenarioTeam(
        side, _place(document.get("start"), f"{what}.start"), tuple(units), tuple(orders)
    )


def parse_scenario(name: str, text: str) -> Scenario:
    """The scenario of a file's text; `ScenarioError` says what is wrong with it."""
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ScenarioError(str(error)) from error
    map_name, minutes = document.get("map"), document.get("minutes")
    if not isinstance(map_name, str) or not map_name:
        raise ScenarioError("map: the map's name is missing")
    if not isinstance(minutes, int | float) or minutes <= 0:
        raise ScenarioError("minutes: the game time is missing")
    scenario = Scenario(
        name=name,
        description=str(document.get("description", "")),
        map_name=map_name,
        minutes=float(minutes),
        bot=_team(document.get("bot"), "bot"),
        enemy=_team(document.get("enemy"), "enemy"),
    )
    if scenario.bot.orders:
        raise ScenarioError("bot.orders: the bot gives its own orders")
    late = [order.second for order in scenario.enemy.orders if order.second >= minutes * 60]
    if late:
        raise ScenarioError(f"enemy.orders: second {late[0]:g} is after the game's end")
    return scenario


def load_scenario(name_or_path: str) -> Scenario:
    """A scenario by the name of its file in `SCENARIO_DIR`, or by path."""
    path = Path(name_or_path)
    if not path.is_file():
        path = SCENARIO_DIR / f"{name_or_path.replace('-', '_')}.toml"
    if not path.is_file():
        known = ", ".join(sorted(found.stem for found in SCENARIO_DIR.glob("*.toml")))
        raise SystemExit(f"no scenario {name_or_path!r}; there are: {known}")
    try:
        return parse_scenario(path.stem, path.read_text(encoding="utf-8"))
    except ScenarioError as error:
        raise SystemExit(f"{path}: {error}") from error


def check_units(scenario: Scenario, unit_defs: Mapping[str, UnitDef]) -> None:
    """Stop when the scenario names a unit type the game version does not have: the game's
    gadget would leave it out and the game would be another situation."""
    unknown = sorted(
        {
            name
            for team in (scenario.bot, scenario.enemy)
            for name, _, _ in team.units
            if name not in unit_defs
        }
    )
    if unknown:
        raise SystemExit(f"{scenario.name}: the game has no unit type {', '.join(unknown)}")


def unit_loadout(scenario: Scenario) -> list[dict]:
    """The scenario's units as the game's "Scenario Loadout" gadget reads them."""
    return [
        {"name": name, "x": x, "y": 0, "z": z, "rot": 0, "team": team}
        for team, scenario_team in ((BOT_TEAM, scenario.bot), (ENEMY_TEAM, scenario.enemy))
        for name, x, z in scenario_team.units
    ]


def orders_setting(scenario: Scenario) -> str:
    """The enemy's orders as the orders widget reads them from its setting."""
    return "|".join(
        f"{round(order.second * FRAMES_PER_SECOND)},{ENEMY_TEAM},{order.kind},"
        f"{order.x:g},{order.z:g},{int(order.queued)}"
        for order in scenario.enemy.orders
    )


def scenario_script(
    scenario: Scenario,
    *,
    game: str,
    ai: str,
    seed: int,
    options: Mapping[str, str] | None = None,
) -> str:
    """The start script: the evaluated AI's team with the scenario's units, the enemy's team
    held by NullAI, and a spectating host in god mode."""
    teams = []
    for team, scenario_team in ((BOT_TEAM, scenario.bot), (ENEMY_TEAM, scenario.enemy)):
        teams.append(
            f"\t[TEAM{team}] {{ Side={scenario_team.side}; Handicap=0; AllyTeam={team}; "
            f"TeamLeader=0; StartPosX={round(scenario_team.start[0])}; "
            f"StartPosZ={round(scenario_team.start[1])}; }}"
        )
    debug_commands = "|".join(
        [
            f"{CHEAT_FRAME}:cheat 1",
            f"{GOD_MODE_FRAME}:godmode 3",
            f"{scenario.frames}:quitforce",
        ]
    )
    return "\n".join(
        [
            "[GAME]",
            "{",
            f"\tMapName={scenario.map_name};",
            f"\tGameType={game};",
            "\tGameStartDelay=0;",
            "\tStartPosType=3;",
            "\tRecordDemo=1;",
            "\tMyPlayerName=Reason8Runner;",
            "\tIsHost=1;",
            f"\tFixedRNGSeed={seed};",
            "\tNumPlayers=1;",
            "\tNumUsers=1;",
            "\tHostIP=127.0.0.1;",
            "\tHostPort=0;",
            "\t[MODOPTIONS]",
            "\t{",
            "\t\tdeathmode=neverend;",
            f"\t\tscenariooptions={encode_option({'unitloadout': unit_loadout(scenario)})};",
            f"\t\tdebugcommands={debug_commands};",
            "\t}",
            "\t[ALLYTEAM0] { NumAllies=0; }",
            "\t[ALLYTEAM1] { NumAllies=0; }",
            *teams,
            f"\t[AI{BOT_TEAM}] {{ Host=0; IsFromDemo=0; Name={ai}; {ai_fields(ai)} "
            f"Team={BOT_TEAM};{ai_options(options or {})} }}",
            f"\t[AI{ENEMY_TEAM}] {{ Host=0; IsFromDemo=0; Name=Scripted; ShortName=NullAI; "
            f"Version=0.1; Team={ENEMY_TEAM}; }}",
            "\t[PLAYER0] { IsFromDemo=0; Name=Reason8Runner; Team=0; Spectator=1; Rank=0; }",
            "}",
            "",
        ]
    )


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

    def is_extractor(unit_def_id: int) -> bool:
        unit = unit_defs.get(names.get(unit_def_id, ""))
        return unit is not None and unit.number("extractsmetal") > 0

    def is_commander(unit_def_id: int) -> bool:
        unit = unit_defs.get(names.get(unit_def_id, ""))
        return unit is not None and bool(unit.custom.get("iscommander"))

    def extractors_change(frame: int, unit_id: int, standing: bool) -> None:
        nonlocal extractor_frames, extractors_since
        extractor_frames += len(extractors) * (frame - extractors_since)
        extractors_since = frame
        (extractors.add if standing else extractors.discard)(unit_id)

    def happened(name: str, frame: int) -> None:
        if first[name] is None:
            first[name] = round(frame / FRAMES_PER_SECOND, 1)

    for record in read_records(state_path, snapshots=True):
        kind = record["t"]
        last_frame = max(last_frame, record.get("f", 0))
        if record.get("team") == BOT_TEAM and kind in ("finished", "destroyed"):
            if is_extractor(record["d"]):
                extractors_change(record["f"], record["u"], kind == "finished")
            if is_commander(record["d"]):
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
                happened("first_loss_s", record["f"])
                counts["lost_value"] += unit_value(unit)
                if record["d"] in static:
                    counts["structures_lost"] += 1
                    if unit is not None and unit.number("extractsmetal") > 0:
                        counts["extractors_lost"] += 1
                elif record["d"] in builders:
                    counts["builders_lost"] += 1
                    if is_commander(record["d"]):
                        counts["commander_lost"] = 1
                else:
                    counts["fighters_lost"] += 1
        elif kind == "dmg":
            for _, _, team, _, attacker_def, attacker_team, _, damage, _ in record["rows"]:
                if team == BOT_TEAM and attacker_team == ENEMY_TEAM:
                    counts["damage_taken"] += damage
                    happened("first_hurt_s", record["f"])
                elif team == ENEMY_TEAM and attacker_team == BOT_TEAM:
                    counts["damage_dealt"] += damage
                    if attacker_def not in static and attacker_def not in builders:
                        happened("fighters_hit_s", record["f"])
        elif kind in ("los", "radar") and record["ally"] == BOT_TEAM and record["in"]:
            happened("seen_s", record["f"])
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
    extractors_change(last_frame, -1, False)

    threats = [event for event in events if event.kind == "threat_begins"]
    answers = [event for event in events if event.kind == "answer_given"]
    sends = [event for event in answers if event.answer == "send"]

    def second_of(found: Sequence[bot_events.Event]) -> float | None:
        return round(min(event.frame for event in found) / FRAMES_PER_SECOND, 1) if found else None

    measures: dict[str, float | None] = {
        **{name: round(value, 1) for name, value in counts.items()},
        "extractors_end": len(extractors),
        "extractors_mean": round(extractor_frames / last_frame, 2) if last_frame else None,
        "commander_health": commander_health,
        "metal_income": metal_income,
        **first,
        "threats": len(threats),
        "first_threat_s": second_of(threats),
        "answers": len(answers),
        "first_answer_s": second_of(answers),
        "sends": len(sends),
        "first_send_s": second_of(sends),
        "units_sent": len(min(sends, key=lambda event: event.frame).units or []) if sends else 0,
    }
    return {name: measures[name] for name in MEASURES}


@dataclass(frozen=True, kw_only=True)
class ScenarioGame:
    folder: Path
    script: str
    request: headless_run.LaunchRequest
    identity: dict
    existing: dict | None


def play_game(
    scenario: Scenario,
    task: ScenarioGame,
    *,
    data_dir: Path,
    engine_dir: Path,
    unit_defs: Mapping[str, UnitDef],
    measure_again: bool,
) -> dict:
    """Play one game of the scenario, or measure a verified game from its saved files."""
    game_dir = task.folder
    identity = task.identity
    ai = identity["ai"]
    result_path = game_dir / RESULT_NAME
    run_dir = game_dir / "run"
    if task.existing is not None:
        result = task.existing
        if measure_again and "measures" in result:
            records = load_events(game_dir, ai)
            result["measures"] = measure(game_dir / STATE_NAME, records.events, unit_defs)
            result = with_army_check(result, records)
            _write_json_atomic(result_path, result)
        return result

    def check_install():
        content = _content(engine_dir, data_dir, identity["version"], scenario.map_name, ai)
        if content != identity["content"]:
            raise SystemExit(f"Installed files changed for {game_dir}. Use a fresh output.")

    check_install()
    game_dir.mkdir(parents=True, exist_ok=True)
    script = game_dir / "script.txt"
    script.write_text(task.script, encoding="utf-8")
    state = game_dir / "state.jsonl"
    played = headless_run.play(task.request)
    check_install()
    result = {key: identity[key] for key in RESULT_FIELDS}
    result.update(identity=identity, run=played)
    ok = played["exit_code"] == 0 and not played["timed_out"]
    ok = ok and played["frames"] >= scenario.frames - 1 and state.is_file()
    result["ok"] = ok
    if state.is_file():
        with state.open("rb") as source, gzip.open(game_dir / STATE_NAME, "wb") as target:
            shutil.copyfileobj(source, target)
        state.unlink()
    if ok:
        records = load_events(game_dir, ai)
        result["events"] = records.summary()
        # the game ran with cheats and god mode on, for the host's orders to the enemy only
        result["god_mode"] = god_mode_on(run_dir / "infolog.txt")
        result["orders_given"] = orders_given(run_dir / "infolog.txt")
        result["measures"] = measure(game_dir / STATE_NAME, records.events, unit_defs)
        # a scenario whose orders did not reach the enemy is another situation
        result["ok"] = result["god_mode"] and result["orders_given"] == len(scenario.enemy.orders)
        result = with_army_check(result, records)
    shutil.rmtree(run_dir / "cache", ignore_errors=True)
    _write_json_atomic(result_path, result)
    return result


def load_events(game_dir: Path, ai: str) -> bot_events.GameEvents:
    return bot_events.load(game_dir / "run" / "infolog.txt", (ai,), teams={BOT_TEAM})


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


def _write_json_atomic(path: Path, payload: Mapping) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def god_mode_on(infolog: Path) -> bool:
    """Whether the engine turned god mode on for the host, by its line in the engine log."""
    with infolog.open(encoding="utf-8", errors="replace") as file:
        return any("[GodModeAction] god-mode enabled (all teams)" in line for line in file)


def orders_given(infolog: Path) -> int:
    """How many of the scenario's orders the widget gave to at least one unit, by its lines
    in the engine log."""
    given = 0
    with infolog.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if "[R8] scenario order: " in line and ", 0 units, " not in line:
                given += 1
    return given


def collect(out_dir: Path) -> list[dict]:
    """Read the last completed selection, including its failed games."""
    selection = out_dir / SELECTION_NAME
    if not selection.exists():
        # Historical comparisons predate selections and can only report the whole folder.
        results = {
            path.parent: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(out_dir.glob(f"*/{RESULT_NAME}"))
        }
        if any("identity" in result for result in results.values()):
            raise SystemExit(f"Missing {selection}. Finish the scenario run before comparing.")
        return [_army_checked(folder, result) for folder, result in results.items()]

    try:
        games = json.loads(selection.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot read {selection}: {error}") from error
    if not isinstance(games, dict) or not games:
        raise SystemExit(f"Invalid game selection in {selection}")
    results = []
    for name, identity in games.items():
        if (
            not isinstance(identity, dict)
            or not set(RESULT_FIELDS).issubset(identity)
            or identity["game"] != name
            or not name
            or Path(name).name != name
            or name == ".."
        ):
            raise SystemExit(f"Invalid game {name!r} in {selection}")
        result = _saved_game(out_dir / name, identity)
        if result is None:
            raise SystemExit(f"Missing selected game {out_dir / name}")
        results.append(result)
    return results


def _saved_game(folder: Path, identity: dict) -> dict | None:
    result = verified_result(
        folder,
        identity,
        fields=RESULT_FIELDS,
        measurements="measures",
    )
    return None if result is None else _army_checked(folder, result)


def _army_checked(folder: Path, result: dict) -> dict:
    """A saved result, checked now when it was written before the runner checked who had the
    army."""
    if not result.get("ok") or "army_problems" in result:
        return result
    if not (folder / "run" / "infolog.txt").is_file():
        problems = [f"{UNPROVEN}: the game's engine log is gone"]
        return {**result, "army_problems": problems, "ok": False}
    # the first results held neither the AI nor its options
    return with_army_check(result, load_events(folder, result.get("ai", "Reason8")))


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


def spread_text(table: Mapping[str, Mapping]) -> str:
    def cell(value: float | None) -> str:
        return "-" if value is None else f"{value:g}"

    lines = [f"{'measure':<16} {'games':>5} {'mean':>9} {'sd':>8} {'min':>8} {'max':>8}"]
    for name, row in table.items():
        lines.append(
            f"{name:<16} {row['games']:>5} {cell(row['mean']):>9} {cell(row['sd']):>8} "
            f"{cell(row['min']):>8} {cell(row['max']):>8}"
        )
    return "\n".join(lines)


def scenario_names() -> list[str]:
    """The scenarios of the repo, by name."""
    return sorted(path.stem for path in SCENARIO_DIR.glob("*.toml"))


def wait_for_memory(gigabytes: float, log=print, sleep=time.sleep) -> None:
    """Wait until `gigabytes` of memory are available: a game takes over 5 GB, and one that
    starts without them slows every other program of the machine."""
    told = False
    while (available := available_gigabytes()) is not None and available < gigabytes:
        if not told:
            log(
                f"waiting: {available:.1f} GB of memory available, {gigabytes:g} wanted", flush=True
            )
            told = True
        sleep(30)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "scenario",
        help=f"a scenario's name (reason8/evaluation/scenarios), a file, or '{ALL}' for every "
        "scenario of the repo, each into its own folder of --out",
    )
    parser.add_argument("--data-dir", required=True, help="content dir (reason8 headless setup)")
    parser.add_argument("--game", required=True, help="installed game version, by name")
    parser.add_argument("--engine-dir", help="engine with the AI installed (reason8 bot build)")
    parser.add_argument("--ai", default="Reason8", help="the AI that plays the bot's team")
    parser.add_argument(
        "--seeds",
        default="10",
        help="10 (1 to 10, the default: the games of a comparison), 5-12 or 1,4,9",
    )
    parser.add_argument("--repeats", type=int, default=1, help="games per seed")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="games at a time (default 1; ~5-6 GB of RAM each)",
    )
    parser.add_argument("--timeout", type=float, default=900, help="seconds per game")
    parser.add_argument(
        "--free-memory",
        type=float,
        default=8,
        metavar="GB",
        help="wait before each game until this much memory is available (default 8)",
    )
    parser.add_argument(
        "--measure-again",
        action="store_true",
        help="measure the games played before again from their files (after a new measure)",
    )
    parser.add_argument(
        "--ai-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="an option of the AI, e.g. army_control=barb (repeatable). The general does not "
        "know one team against one: with army_control=general the games fail",
    )
    parser.add_argument("--out", type=Path, required=True, help="folder of the games")


def play_scenario(
    scenario: Scenario, out_dir: Path, args: argparse.Namespace, unit_defs: Mapping[str, UnitDef]
) -> list[str]:
    """Play the games of one scenario into `out_dir`, print its table and return the names
    of the games that failed."""
    data_dir = Path(args.data_dir).resolve()
    engine_dir = (
        Path(args.engine_dir).resolve()
        if args.engine_dir
        else headless_run.find_engine(data_dir, None)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = max(1, getattr(args, "jobs", 1))
    tasks = _prepare_games(scenario, out_dir, args, data_dir=data_dir, engine_dir=engine_dir)
    memory_lock = threading.Lock()
    print_lock = threading.Lock()

    def one(task: ScenarioGame) -> dict:
        if task.existing is None:
            with memory_lock:
                wait_for_memory(args.free_memory)
        result = play_game(
            scenario,
            task,
            data_dir=data_dir,
            engine_dir=engine_dir,
            unit_defs=unit_defs,
            measure_again=args.measure_again,
        )
        run_facts = result["run"]
        with print_lock:
            print(
                f"{scenario.name} {result['game']} {'ok' if result['ok'] else 'FAILED'}: "
                f"{run_facts.get('wall_seconds')} s, {run_facts.get('peak_rss_mb')} MB",
                *(f"  army control: {problem}" for problem in result.get("army_problems", ())),
                sep="\n",
                flush=True,
            )
        return result

    if jobs == 1:
        played = [one(task) for task in tasks]
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            played = list(pool.map(one, tasks))
    failed = [f"{scenario.name} {result['game']}" for result in played if not result["ok"]]
    _write_json_atomic(
        out_dir / SELECTION_NAME, {task.folder.name: task.identity for task in tasks}
    )
    table = spread(played)
    _write_json_atomic(out_dir / SPREAD_NAME, table)
    print(f"{scenario.name}: {sum(1 for result in played if result.get('ok'))} games")
    print(spread_text(table))
    return failed


def _prepare_games(
    scenario: Scenario, out_dir: Path, args: argparse.Namespace, *, data_dir: Path, engine_dir: Path
) -> list[ScenarioGame]:
    parsed = parse_options(args.ai_option, engine_dir=engine_dir, ai=args.ai)
    options = dict(sorted(parsed.items()))
    seeds = parse_seeds(args.seeds)
    if not seeds or len(set(seeds)) != len(seeds) or args.repeats < 1:
        raise SystemExit("Select distinct seeds and at least one game per seed.")
    content = _content(engine_dir, data_dir, args.game, scenario.map_name, args.ai)
    tasks = []
    for seed in seeds:
        script = scenario_script(scenario, game=args.game, ai=args.ai, seed=seed, options=options)
        for repeat in range(1, args.repeats + 1):
            folder = out_dir / f"{seed:03d}-{repeat}"
            request = headless_run.prepare(
                folder / "script.txt",
                script=script,
                data_dir=data_dir,
                engine_dir=engine_dir,
                run_dir=folder / "run",
                out=folder / "state.jsonl",
                timeout=args.timeout,
                speed=SPEED,
                threads=WORKER_THREADS,
                snapshots=True,
                snapshot_seconds=SNAPSHOT_SECONDS,
                extra_widgets=(ORDERS_WIDGET,),
                overrides=((ORDERS_SETTING, orders_setting(scenario)),),
            )
            identity = {
                "scenario": scenario.name,
                "game": folder.name,
                "seed": seed,
                "ai": args.ai,
                "options": options,
                "version": args.game,
                "map": scenario.map_name,
                **request.game_identity(),
                "content": content,
            }
            tasks.append(
                ScenarioGame(
                    folder=folder,
                    script=script,
                    request=request,
                    identity=identity,
                    existing=_saved_game(folder, identity),
                )
            )
    return tasks


def _content(engine_dir: Path, data_dir: Path, game: str, map_name: str, ai: str) -> dict:
    return {
        **installed_content(engine_dir, data_dir, game, map_name, (ai, "NullAI")),
        "orders_widget_sha256": _sha256(ORDERS_WIDGET),
    }


def run(args: argparse.Namespace) -> int:
    unit_defs = game_unit_defs(Path(args.data_dir).resolve(), args.game)
    if args.scenario == ALL:
        scenarios = [(load_scenario(name), args.out / name) for name in scenario_names()]
    else:
        scenarios = [(load_scenario(args.scenario), args.out)]
    for scenario, _ in scenarios:
        check_units(scenario, unit_defs)
    failed = []
    for scenario, out_dir in scenarios:
        failed += play_scenario(scenario, out_dir, args, unit_defs)
    if failed:
        print("failed: " + ", ".join(failed))
    return 1 if failed else 0
