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
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from reason8.bot.game import parse_options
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
    UNPROVEN,
    army_commander,
    army_problems,
    god_mode_on,
    load_events,
    orders_given,
    with_army_check,
)
from reason8.evaluation.scenario_layout import (
    CHEAT_FRAME,
    FIRST_ORDER_SECOND,
    GOD_MODE_FRAME,
    ORDER_KINDS,
    Order,
    Scenario,
    ScenarioError,
    ScenarioTeam,
    orders_setting,
    parse_scenario,
    scenario_script,
    unit_loadout,
)
from reason8.evaluation.scenario_measure import (
    BOT_TEAM,
    ENEMY_TEAM,
    FRAMES_PER_SECOND,
    MEASURES,
    measure,
    spread,
    unit_value,
)
from reason8.evaluation.scenario_report import spread_text
from reason8.game.unitdefs import UnitDef, game_unit_defs
from reason8.headless import run as headless_run

__all__ = [
    "ALL",
    "ARMY_CONTROL",
    "BARB_CONTROL",
    "BOT_TEAM",
    "CHEAT_FRAME",
    "DEFAULT_AI",
    "ENEMY_TEAM",
    "FIRST_ORDER_SECOND",
    "FRAMES_PER_SECOND",
    "GOD_MODE_FRAME",
    "MEASURES",
    "ORDERS_SETTING",
    "ORDERS_WIDGET",
    "ORDER_KINDS",
    "RESULT_FIELDS",
    "RESULT_NAME",
    "SCENARIO_DIR",
    "SELECTION_NAME",
    "SNAPSHOT_SECONDS",
    "SPEED",
    "SPREAD_NAME",
    "STATE_NAME",
    "UNPROVEN",
    "WORKER_THREADS",
    "Order",
    "Scenario",
    "ScenarioError",
    "ScenarioGame",
    "ScenarioTeam",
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
#: In place of a scenario's name: every scenario of the repo.
ALL = "all"


@dataclass(frozen=True, kw_only=True)
class ScenarioGame:
    folder: Path
    script: str
    request: headless_run.LaunchRequest
    identity: dict
    existing: dict | None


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
    # the first results held neither the AI nor its options
    return with_army_check(result, load_events(folder, result.get("ai", DEFAULT_AI)))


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
