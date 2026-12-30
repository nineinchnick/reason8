"""Play a scripted scenario: a short game from a fixed situation, and what the bot did in it.

Usage::

    # an 8v8 general scenario (army_control=general runs unmodified)
    uv run reason8 eval scenario raid_land_extractors --data-dir data/bar \\
        --game "Beyond All Reason test-32018-ad135b9" \\
        --engine-dir data/bar/engine-variants/reason8 \\
        --out data/eval/scenarios/raid-land
    # every scenario of the repo (or --layout 8v8 / 1v1), each into its own folder of --out
    uv run reason8 eval scenario all ... --out data/eval/scenarios/army-on
    # the games of a folder played before, measured again from their files
    uv run reason8 eval scenario raid_on_extractors ... --measure-again \\
        --out data/eval/scenarios/raid-army-on

A scenario shows one fixed situation every time: the bot starts with a base and units, and
an enemy group executes scripted orders. It complements `reason8 eval games` (ADR 0003) by
isolating specific fights rather than measuring full-game strength.

**A scenario file** (``reason8/evaluation/scenarios/<name>.toml``, or any path) sets the
map, game minutes, optional ``layout`` (``"8v8"`` default for the passive-seat scaffold that
lets ``army_control=general`` load unmodified, or ``"1v1"`` for legacy single-seat drills),
optional ``[ai_options]`` defaults, the bot team(s) (``[bot]`` or ``[[bots]]``) and
``[enemy]`` with faction, start point, optional 8v8 ``seat`` index, units and enemy orders.
When ``seat`` is set in an 8v8 scenario, the map's recommended 8v8 start spot sets
``StartPosX``/``StartPosZ`` in the start script; ``start`` is used for nearest-seat
resolution when ``seat`` is omitted (and sets ``StartPosX``/``StartPosZ`` in ``1v1``).

**Setup.** `scenario_layout` parses scenario files, resolves 8v8/1v1 seats, and builds the
start script. Active bot seats run the evaluated AI; the enemy seat and any unused ``8v8``
seats run ``NullAI`` (zero units for passive seats). The spectating host enables cheats and
god mode via ``debugcommands`` so ``reason8_scenario_orders.lua`` can issue the enemy's
scripted orders, and writes the state export as in `reason8 eval games`.

**Scoring.** `scenario_measure`, `scenario_events`, and `scenario_report` compute per-game
`MEASURES`, verify army control and governor checks, and print summary tables. Each game
folder keeps its start script, engine log, replay, state export, event file, and
``result.json``; only matching inputs can be resumed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from reason8.bot.game import menu_option_entries, parse_options, played_installation
from reason8.evaluation.games import (
    _sha256,
    available_gigabytes,
    installed_content,
    parse_seeds,
    verified_result,
)
from reason8.evaluation.scenario_events import (
    ARMY_CONTROL,
    BARB_CONTROL,
    DEFAULT_AI,
    STOCK_AIS,
    UNPROVEN,
    army_commander,
    army_problems,
    event_problems,
    events_are_complete,
    god_mode_on,
    load_events,
    orders_given,
    with_army_check,
)
from reason8.evaluation.scenario_layout import (
    CHEAT_FRAME,
    DEFAULT_LAYOUT,
    FIRST_ORDER_SECOND,
    GOD_MODE_FRAME,
    LAYOUT_1V1,
    LAYOUT_8V8,
    LAYOUTS,
    ORDER_KINDS,
    PLAYERS_PER_SIDE,
    TEAMS_PER_GAME,
    Order,
    ResolvedSeats,
    Scenario,
    ScenarioError,
    ScenarioTeam,
    StartSlot,
    orders_setting,
    parse_scenario,
    resolve_seats,
    scenario_script,
    unit_loadout,
)
from reason8.evaluation.scenario_measure import (
    BOT_TEAM,
    ENEMY_TEAM,
    FRAMES_PER_SECOND,
    measure,
    spread,
    state_problems,
    unit_value,
)
from reason8.evaluation.scenario_report import (
    MEASURE_SPECS,
    MEASURES,
    MeasureSpec,
    StartContext,
    spread_text,
)
from reason8.evaluation.unit_files import evaluation_unit_defs
from reason8.evaluation.unit_roles import builder_build_power, is_combat_fighter
from reason8.game.unitdefs import UnitDef
from reason8.headless import run as headless_run
from reason8.lua import decode_lua_bytes

__all__ = [
    "ALL",
    "ARMY_CONTROL",
    "BARB_CONTROL",
    "BOT_TEAM",
    "CHEAT_FRAME",
    "DEFAULT_AI",
    "DEFAULT_LAYOUT",
    "ENEMY_TEAM",
    "FIRST_ORDER_SECOND",
    "FRAMES_PER_SECOND",
    "GOD_MODE_FRAME",
    "LAYOUTS",
    "LAYOUT_1V1",
    "LAYOUT_8V8",
    "MEASURES",
    "MEASURE_SPECS",
    "ORDERS_SETTING",
    "ORDERS_WIDGET",
    "ORDER_KINDS",
    "PLAYERS_PER_SIDE",
    "RESULT_FIELDS",
    "RESULT_NAME",
    "SCENARIO_DIR",
    "SELECTION_NAME",
    "SNAPSHOT_SECONDS",
    "SPEED",
    "SPREAD_NAME",
    "STATE_NAME",
    "TEAMS_PER_GAME",
    "UNPROVEN",
    "WORKER_THREADS",
    "MeasureSpec",
    "Order",
    "ResolvedSeats",
    "Scenario",
    "ScenarioError",
    "ScenarioGame",
    "ScenarioTeam",
    "StartContext",
    "StartSlot",
    "add_arguments",
    "army_commander",
    "army_problems",
    "check_units",
    "collect",
    "god_mode_on",
    "load_events",
    "load_scenario",
    "measure",
    "orders_given",
    "orders_setting",
    "parse_scenario",
    "play_game",
    "play_scenario",
    "resolve_seats",
    "run",
    "scenario_names",
    "scenario_script",
    "spread",
    "spread_text",
    "unit_loadout",
    "unit_value",
    "wait_for_memory",
    "with_army_check",
]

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
#: In place of a scenario's name: every scenario of the repo (filtered by --layout).
ALL = "all"


@dataclass(frozen=True, kw_only=True)
class ScenarioGame:
    folder: Path
    script: str
    request: headless_run.LaunchRequest
    identity: dict
    existing: dict | None
    seats: ResolvedSeats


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
            for team in (*scenario.bot_teams, scenario.enemy)
            for name, _, _ in team.units
            if name not in unit_defs
        }
    )
    if unknown:
        raise SystemExit(f"{scenario.name}: the game has no unit type {', '.join(unknown)}")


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
    seats = task.seats
    result_path = game_dir / RESULT_NAME
    run_dir = game_dir / "run"

    if task.existing is not None:
        result = task.existing
        if measure_again and (
            "measures" in result
            or ((game_dir / STATE_NAME).is_file() and _play_ok(scenario, result))
        ):
            result = _measure_saved_game(
                game_dir,
                result,
                scenario=scenario,
                seats=seats,
                unit_defs=unit_defs,
                options=result.get("options", {}),
                record_events_summary="events" in result,
            )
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
    if scenario.layout == LAYOUT_8V8:
        result["bot_teams"] = list(seats.bot_team_ids)
        result["enemy_team"] = seats.enemy_team
        result["bot_ally"] = seats.bot_ally_team
    has_state = state.is_file()
    if not has_state:
        result["missing_state"] = True
    ok = played["exit_code"] == 0 and not played["timed_out"]
    ok = ok and played["frames"] >= scenario.frames - 1 and has_state
    result["ok"] = ok
    if has_state:
        with state.open("rb") as source, gzip.open(game_dir / STATE_NAME, "wb") as target:
            shutil.copyfileobj(source, target)
        state.unlink()
    if ok:
        result["god_mode"] = god_mode_on(run_dir / "infolog.txt")
        result["orders_given"] = orders_given(run_dir / "infolog.txt")
        result["ok"] = result["god_mode"] and result["orders_given"] == len(scenario.enemy.orders)
        result = _measure_saved_game(
            game_dir,
            result,
            scenario=scenario,
            seats=seats,
            unit_defs=unit_defs,
            options=identity["options"],
            record_events_summary=True,
        )
    shutil.rmtree(run_dir / "cache", ignore_errors=True)
    _write_json_atomic(result_path, result)
    return result


def collect(out_dir: Path) -> list[dict]:
    """Read the last completed selection, including its failed games."""
    selection = out_dir / SELECTION_NAME
    if not selection.exists():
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
        "matching scenario of the repo, each into its own folder of --out",
    )
    parser.add_argument("--data-dir", required=True, help="content dir (reason8 headless setup)")
    parser.add_argument("--game", required=True, help="installed game version, by name")
    parser.add_argument("--engine-dir", help="engine with the AI installed (reason8 bot build)")
    parser.add_argument("--ai", default="Reason8", help="the AI that plays the bot's team")
    parser.add_argument(
        "--layout",
        choices=(LAYOUT_8V8, LAYOUT_1V1, ALL),
        default=None,
        help="which layouts to include when scenario is 'all' ('8v8', '1v1', or 'all'; "
        "default: '8v8' when army_control=general is requested, else 'all')",
    )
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
        help="an option of the AI, e.g. army_control=general (repeatable). Scenarios default to "
        "layout = '8v8' so army_control=general runs unmodified; legacy '1v1' scenarios still "
        "fail with army_control=general",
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
        reasons = _failure_reasons(scenario, result)
        with print_lock:
            print(
                f"{scenario.name} {result['game']} {'ok' if result['ok'] else 'FAILED'}: "
                f"{run_facts.get('wall_seconds')} s, {run_facts.get('peak_rss_mb')} MB",
                *(f"  {reason}" for reason in reasons),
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
    context = _start_context(scenario, unit_defs)
    ok_count = sum(1 for result in played if result.get("ok"))
    options = tasks[0].identity["options"] if tasks else {}
    effective_army = _effective_army_control(options, engine_dir=engine_dir, ai=args.ai)
    print(_scenario_summary_header(scenario, played, context))
    print(
        spread_text(
            table,
            played_games=len(played),
            ok_games=ok_count,
            general_requested=(effective_army == "general"),
            start_context=context,
        )
    )
    return failed


def run(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).resolve()
    engine_dir = (
        Path(args.engine_dir).resolve()
        if args.engine_dir
        else headless_run.find_engine(data_dir, None)
    )
    unit_defs = evaluation_unit_defs(data_dir, args.game)
    scenarios = _select_scenarios(args, engine_dir=engine_dir)
    seeds = parse_seeds(args.seeds)
    if not seeds or len(set(seeds)) != len(seeds) or args.repeats < 1:
        raise SystemExit("Select distinct seeds and at least one game per seed.")
    for scenario, _ in scenarios:
        check_units(scenario, unit_defs)
        try:
            resolve_seats(scenario)
        except ScenarioError as error:
            raise SystemExit(f"{scenario.name}: {error}") from error
        _parse_scenario_options(scenario, args.ai_option, engine_dir=engine_dir, ai=args.ai)
    failed = []
    for scenario, out_dir in scenarios:
        failed += play_scenario(scenario, out_dir, args, unit_defs)
    if failed:
        print("failed: " + ", ".join(failed))
    return 1 if failed else 0


def _select_scenarios(args: argparse.Namespace, *, engine_dir: Path) -> list[tuple[Scenario, Path]]:
    if args.scenario != ALL:
        return [(load_scenario(args.scenario), args.out)]
    layout_filter = args.layout
    if layout_filter is None:
        requested = _requested_army_control(args.ai_option)
        effective = (
            requested
            if requested is not None
            else _installed_default_army_control(engine_dir, args.ai)
        )
        layout_filter = LAYOUT_8V8 if effective == "general" else ALL
    selected: list[tuple[Scenario, Path]] = []
    for name in scenario_names():
        loaded = load_scenario(name)
        if layout_filter == ALL or loaded.layout == layout_filter:
            selected.append((loaded, args.out / name))
    if not selected:
        raise SystemExit(f"no scenarios match layout {layout_filter!r}")
    return selected


def _requested_army_control(raw_options: Sequence[str]) -> str | None:
    controller: str | None = None
    for entry in raw_options:
        key, sep, value = entry.partition("=")
        if sep and key == ARMY_CONTROL:
            controller = value
    return controller


def _installed_default_army_control(engine_dir: Path, ai: str) -> str | None:
    if ai in STOCK_AIS:
        return None
    try:
        _, folder = played_installation(engine_dir, ai)
    except OSError, SystemExit:
        return None
    menu_path = folder / "AIOptions.lua"
    if not menu_path.is_file():
        return None
    source = str(menu_path)
    entries = menu_option_entries(
        decode_lua_bytes(menu_path.read_bytes(), source=source), source=source
    )
    entry = entries.get(ARMY_CONTROL)
    if entry is None:
        return None
    default_value = entry.get("def")
    return default_value if isinstance(default_value, str) else None


def _effective_army_control(options: Mapping[str, str], *, engine_dir: Path, ai: str) -> str | None:
    if ARMY_CONTROL in options:
        return options[ARMY_CONTROL]
    return _installed_default_army_control(engine_dir, ai)


def _parse_scenario_options(
    scenario: Scenario,
    cli_options: Sequence[str],
    *,
    engine_dir: Path,
    ai: str,
) -> dict[str, str]:
    raw_options = [f"{key}={value}" for key, value in scenario.ai_options] + list(cli_options)
    parsed = parse_options(raw_options, engine_dir=engine_dir, ai=ai)
    return dict(sorted(parsed.items()))


def _play_ok(scenario: Scenario, result: Mapping) -> bool:
    """Whether the saved play checks (engine run, state presence, god mode, enemy orders) passed."""
    run_facts = result.get("run", {})
    if run_facts.get("exit_code") not in (None, 0):
        return False
    if run_facts.get("timed_out"):
        return False
    frames = run_facts.get("frames")
    if frames is not None and frames < scenario.frames - 1:
        return False
    if result.get("missing_state"):
        return False
    if result.get("god_mode") is False:
        return False
    given = result.get("orders_given")
    if given is not None and given != len(scenario.enemy.orders):
        return False
    return True


def _measure_saved_game(
    game_dir: Path,
    result: Mapping,
    *,
    scenario: Scenario,
    seats: ResolvedSeats,
    unit_defs: Mapping[str, UnitDef],
    options: Mapping[str, str],
    record_events_summary: bool = False,
) -> dict:
    updated = dict(result)
    play_ok = _play_ok(scenario, updated)
    bot_teams = set(seats.bot_team_ids)
    records = load_events(game_dir, updated.get("ai", DEFAULT_AI), teams=bot_teams)
    if record_events_summary:
        updated["events"] = records.summary()
    event_errors = event_problems(records)
    updated["event_problems"] = event_errors
    errors = state_problems(game_dir / STATE_NAME, min_frame=scenario.frames - 1)
    updated["state_problems"] = errors
    updated["ok"] = play_ok and not errors and not event_errors
    if errors:
        return with_army_check(updated, records, teams=bot_teams)
    updated["measures"] = measure(
        game_dir / STATE_NAME,
        records.events,
        unit_defs,
        bot_teams=seats.bot_team_ids,
        enemy_teams=(seats.enemy_team,),
        bot_ally=seats.bot_ally_team,
        options=options,
        events_complete=events_are_complete(records),
    )
    return with_army_check(updated, records, teams=bot_teams)


def _failure_reasons(scenario: Scenario, result: Mapping) -> list[str]:
    if result.get("ok"):
        return []
    reasons: list[str] = []
    run_facts = result.get("run", {})
    exit_code = run_facts.get("exit_code")
    if exit_code is not None and exit_code != 0:
        reasons.append(f"exit code {exit_code}")
    if run_facts.get("timed_out"):
        reasons.append("timed out")
    frames = run_facts.get("frames")
    target_frame = scenario.frames - 1
    if frames is not None and frames < target_frame:
        reasons.append(f"ended early at frame {frames} < {target_frame}")
    if result.get("missing_state"):
        reasons.append("missing state export")
    if result.get("god_mode") is False:
        reasons.append("god mode off")
    given = result.get("orders_given")
    expected_orders = len(scenario.enemy.orders)
    if given is not None and given != expected_orders:
        reasons.append(f"orders given {given} != {expected_orders}")
    reasons.extend(f"state export: {problem}" for problem in result.get("state_problems", ()))
    reasons.extend(f"events: {problem}" for problem in result.get("event_problems", ()))
    reasons.extend(f"army control: {problem}" for problem in result.get("army_problems", ()))
    return reasons


def _start_context(scenario: Scenario, unit_defs: Mapping[str, UnitDef]) -> StartContext:
    bot_fighting_metal = round(
        sum(
            unit.number("metalcost")
            for team in scenario.bot_teams
            for name, _, _ in team.units
            if (unit := unit_defs.get(name)) is not None and is_combat_fighter(unit)
        )
    )
    bot_build_power = round(
        sum(
            builder_build_power(unit)
            for team in scenario.bot_teams
            for name, _, _ in team.units
            if (unit := unit_defs.get(name)) is not None
        )
    )
    bot_extractors = sum(
        1
        for team in scenario.bot_teams
        for name, _, _ in team.units
        if (unit := unit_defs.get(name)) is not None and unit.number("extractsmetal") > 0
    )
    enemy_fighting_metal = round(
        sum(
            unit.number("metalcost")
            for name, _, _ in scenario.enemy.units
            if (unit := unit_defs.get(name)) is not None and is_combat_fighter(unit)
        )
    )
    enemy_has_commander = any(
        bool(unit.custom.get("iscommander"))
        for name, _, _ in scenario.enemy.units
        if (unit := unit_defs.get(name)) is not None
    )
    bot_has_commander = any(
        bool(unit.custom.get("iscommander"))
        for team in scenario.bot_teams
        for name, _, _ in team.units
        if (unit := unit_defs.get(name)) is not None
    )
    return StartContext(
        minutes=scenario.minutes,
        bot_seats=len(scenario.bot_teams),
        bot_fighting_metal=bot_fighting_metal,
        bot_build_power=bot_build_power,
        bot_extractors=bot_extractors,
        enemy_fighting_metal=enemy_fighting_metal,
        enemy_has_commander=enemy_has_commander,
        bot_has_commander=bot_has_commander,
    )


def _scenario_summary_header(
    scenario: Scenario, played: Sequence[Mapping], context: StartContext
) -> str:
    ok_games = sum(1 for result in played if result.get("ok"))
    seat_word = "seat" if context.bot_seats == 1 else "seats"
    extractor_word = "extractor" if context.bot_extractors == 1 else "extractors"
    enemy_commander = " + commander" if context.enemy_has_commander else ""
    return (
        f"{scenario.name}: {ok_games}/{len(played)} games ok "
        f"({context.minutes:g} min; start: {context.bot_seats} bot {seat_word}, "
        f"{context.bot_fighting_metal:,} metal fighting army, {context.bot_build_power:,} BP, "
        f"{context.bot_extractors} {extractor_word}; "
        f"enemy: {context.enemy_fighting_metal:,} metal fighters{enemy_commander})"
    )


def _write_json_atomic(path: Path, payload: Mapping) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    tmp_path.replace(path)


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
    teams = set(result.get("bot_teams") or (BOT_TEAM,))
    return with_army_check(
        result, load_events(folder, result.get("ai", DEFAULT_AI), teams=teams), teams=teams
    )


def _prepare_games(
    scenario: Scenario, out_dir: Path, args: argparse.Namespace, *, data_dir: Path, engine_dir: Path
) -> list[ScenarioGame]:
    options = _parse_scenario_options(scenario, args.ai_option, engine_dir=engine_dir, ai=args.ai)
    seeds = parse_seeds(args.seeds)
    if not seeds or len(set(seeds)) != len(seeds) or args.repeats < 1:
        raise SystemExit("Select distinct seeds and at least one game per seed.")
    try:
        seats = resolve_seats(scenario)
    except ScenarioError as error:
        raise SystemExit(f"{scenario.name}: {error}") from error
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
                overrides=((ORDERS_SETTING, orders_setting(scenario, seats)),),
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
                    seats=seats,
                )
            )
    return tasks


def _content(engine_dir: Path, data_dir: Path, game: str, map_name: str, ai: str) -> dict:
    return {
        **installed_content(engine_dir, data_dir, game, map_name, (ai, "NullAI")),
        "orders_widget_sha256": _sha256(ORDERS_WIDGET),
    }
