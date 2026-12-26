"""Play evaluation games headlessly, many at a time, and measure each team's economy.

Usage::

    # Reason8 against stock BARb, 10 seeds, each played twice with the AIs swapped
    uv run reason8 eval games --data-dir data/bar --game "Beyond All Reason test-32018-ad135b9" \\
        --engine-dir data/bar/engine-variants/reason8 --seeds 10 --jobs 6 \\
        --out data/eval/reason8-vs-barb
    # the A/A test: stock BARb against itself, the same way
    uv run reason8 eval games ... --ai BARb --out data/eval/barb-vs-barb

The bot is judged in the game: its economy at 10:00 and at 20:00 must be at least that of
stock BARb at the same position, so a game runs to 20:30 by default. A game is two teams
of 8 AIs on the map's recommended positions (`reason8.bot.game`). Every seed is played
twice: in game ``a`` the evaluated AI
(`--ai`) is the first ally team, with the first side (Armada), and the opponent
(`--opponent`) the second; in game ``b`` they swap. So at every position and with every
faction each AI plays once per seed, and the two games of a seed compare the AIs on the same
spot with the same faction. BARb seeds its own random numbers from the clock, so the two
games are not otherwise the same; the A/A test measures how much that alone moves the
numbers.

The host spectates with the state export widget (`reason8 headless run --snapshots`): a
snapshot of every team's resources and units every 5 game seconds, and every hit between
the sides. Each team's opening ends at its first contact (`reason8.openings.contact`,
ADR 0015), or with the 8-minute opening window when it has none. At the last snapshot
before that, the team's measures are:

``metal_income``, ``energy_income``
    per second, as the engine reports them;
``built_metal``, ``built_energy``
    the metal and energy cost of the team's finished units (the value of what it has built);
``units``
    how many finished units it has.

One row per team goes to ``<out>/teams.parquet`` (`reason8 eval report` compares them). A
game is reused only when its saved inputs match the request and the installed files.
Each game's folder keeps its start script, engine log, replay and state file, and the
state's Parquet tables (`reason8.headless.tables`).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import threading
import time
import zlib
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import cache
from itertools import zip_longest
from pathlib import Path

import polars as pl

from reason8.bot import library
from reason8.bot.game import (
    DEATHMODES,
    FRAMES_PER_MINUTE,
    parse_options,
    team_game_layout,
    team_game_script,
    team_positions,
)
from reason8.data.matches import DEFAULT_MAPS
from reason8.game.maps import Layout
from reason8.game.metal_spots import archive_name
from reason8.game.package import find_game_package
from reason8.game.unitdefs import UnitDef, game_unit_defs
from reason8.headless import run as headless_run
from reason8.headless import tables
from reason8.headless.state import (
    EndRecordError,
    check_end_records,
    read_lines,
    read_records,
)
from reason8.openings.contact import first_contact, read_fights
from reason8.openings.extract import OPENING_SECONDS

DEFAULT_MAP = DEFAULT_MAPS[0]
DEFAULT_MINUTES = 20.5
DEFAULT_TIMEOUT = 3000.0
#: Defaults for ``--full-game``: 50 game minutes is long enough for most 8v8 matches to end
#: under ``deathmode=com`` while capping stalled games; 5400 s (90 min) wall-clock accommodates
#: late unit counts.
FULL_GAME_MINUTES = 50.0
FULL_GAME_TIMEOUT = 5400.0
GAMES = ("a", "b")
STATE_NAME = "state.jsonl.gz"
RESULT_NAME = "result.json"
TEAMS_NAME = "teams.parquet"
SELECTION_NAME = "games.json"
#: The most processes that read saved games' exports at once, one game each.
EXPORT_WORKERS = 8
SPEED = 100
SNAPSHOT_SECONDS = 5
WORKER_THREADS = 1
WINDOW_FRAMES = OPENING_SECONDS * 30
TEAM_SCHEMA = {
    "map": pl.String,
    "seed": pl.Int32,
    "game": pl.String,
    "team": pl.Int32,
    "ally_team": pl.Int32,
    "ai": pl.String,
    "faction": pl.String,
    "position": pl.String,
    "contact_frame": pl.Int32,  # empty: no contact in the game
    "measured_frame": pl.Int32,  # the snapshot the measures come from
    "metal_income": pl.Float64,
    "energy_income": pl.Float64,
    "built_metal": pl.Float64,
    "built_energy": pl.Float64,
    "units": pl.Int32,
}


SKIRMISH_AI_DIR = Path("AI") / "Skirmish"
AI_INFO_NAME = "AIInfo.lua"
_AI_FIELD = re.compile(
    r"""key\s*=\s*['"](shortName|version)['"]\s*,\s*value\s*=\s*['"]([^'"]+)['"]"""
)


def _ai_folders(engine_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Recoil discovers AIInfo.lua only at <short name>/<version>/ below Skirmish."""
    found: dict[str, list[tuple[str, Path]]] = {}
    for info_path in (engine_dir / SKIRMISH_AI_DIR).glob(f"*/*/{AI_INFO_NAME}"):
        if info_path.is_file():
            content = info_path.read_text(encoding="utf-8", errors="replace")
            info = dict(_AI_FIELD.findall(content))
            if "shortName" in info and "version" in info:
                found.setdefault(info["shortName"], []).append((info["version"], info_path.parent))
    return found


def installed_ais(engine_dir: Path) -> set[str]:
    """Skirmish AI short names installed under this engine."""
    return set(_ai_folders(engine_dir))


def require_installed_ais(engine_dir: Path, names: Iterable[str]) -> None:
    """Verify every AI in `names` is installed in `engine_dir`, or fail before launching games."""
    available = installed_ais(engine_dir)
    missing = [name for name in dict.fromkeys(names) if name not in available]
    if not missing:
        return
    skirmish_dir = engine_dir / SKIRMISH_AI_DIR
    installed_text = ", ".join(sorted(available)) if available else "(none)"
    message = (
        f"Skirmish AI(s) not installed in {engine_dir} ({skirmish_dir}): "
        f"{', '.join(missing)}. "
        f"Installed AIs: {installed_text}. "
        "Recoil would otherwise silently fall back to NullAI."
    )
    if "BARbLimited" in missing:
        message += (
            " Install BARbLimited with: "
            "reason8 bot build --limits-only --short-name BARbLimited "
            f"--skirmish-dir {skirmish_dir}"
        )
    raise FileNotFoundError(message)


def map_slug(map_name: str) -> str:
    """Filesystem-safe slug of a map name for nested multi-map game folders."""
    return re.sub(r"[^a-z0-9]+", "-", map_name.lower()).strip("-")


def resolve_maps(
    map_arg: str | Sequence[str] | None = None, maps_arg: str | None = None
) -> list[str]:
    """Resolve ``--map`` (single or repeatable) and ``--maps`` (``all`` or comma-separated)
    into a deduplicated list of map names, defaulting to `DEFAULT_MAP`."""
    selected: list[str] = []
    if maps_arg:
        if maps_arg.strip().lower() == "all":
            selected.extend(DEFAULT_MAPS)
        else:
            selected.extend(part.strip() for part in maps_arg.split(",") if part.strip())
    if map_arg:
        if isinstance(map_arg, str):
            selected.append(map_arg)
        else:
            selected.extend(map_arg)
    if not selected:
        return [DEFAULT_MAP]
    return list(dict.fromkeys(selected))


def resolve_timing(
    minutes: float | None, timeout: float | None, *, full_game: bool = False
) -> tuple[float, float]:
    """Resolve ``--minutes`` and ``--timeout`` using full-game defaults when requested."""
    resolved_minutes = (
        minutes if minutes is not None else (FULL_GAME_MINUTES if full_game else DEFAULT_MINUTES)
    )
    resolved_timeout = (
        timeout if timeout is not None else (FULL_GAME_TIMEOUT if full_game else DEFAULT_TIMEOUT)
    )
    return resolved_minutes, resolved_timeout


@dataclass(frozen=True)
class GameSpec:
    seed: int
    game: str  # "a" or "b"
    ais: tuple[str, str]  # by ally team
    sides: tuple[str, str]
    map_name: str | None = None
    nested: bool = False

    @property
    def name(self) -> str:
        base = f"{self.seed:03d}-{self.game}"
        if self.nested and self.map_name:
            return f"{map_slug(self.map_name)}/{base}"
        return base


def game_specs(
    seeds: Sequence[int],
    ai: str,
    opponent: str,
    sides: tuple[str, str],
    maps: Sequence[str] | None = None,
) -> list[GameSpec]:
    """Two games per seed (per map when `maps` is given), the AIs swapped between ally teams.
    A single map uses the flat ``<seed:03d>-<game>`` layout; multiple maps nest under
    ``<map-slug>/<seed:03d>-<game>``."""
    if maps is None:
        return [
            GameSpec(seed, game, (ai, opponent) if game == "a" else (opponent, ai), sides)
            for seed in seeds
            for game in GAMES
        ]
    nested = len(maps) > 1
    return [
        GameSpec(
            seed,
            game,
            (ai, opponent) if game == "a" else (opponent, ai),
            sides,
            map_name=map_name,
            nested=nested,
        )
        for map_name in maps
        for seed in seeds
        for game in GAMES
    ]


def resolve_winner_ai(winning_ally_teams: Sequence[int], ais: Sequence[str]) -> str:
    """Map winning ally team ids to the winning AI short name, or ``"draw"`` when empty
    or shared across multiple ally teams."""
    if len(winning_ally_teams) == 1:
        ally_team = winning_ally_teams[0]
        if 0 <= ally_team < len(ais):
            return ais[ally_team]
    return "draw"


def read_outcome(state_path: Path, ais: Sequence[str] | None = None) -> dict | None:
    """Read the ``{"t": "end", ...}`` record from `state_path`, or from its converted
    Parquet ``game`` table when present.

    Returns ``None`` when the file is missing, unreadable, or has no end record that says
    how the game ended.
    """
    try:
        end = _read_end(_state_source(state_path))
    except EndRecordError:
        return None
    return None if end is None else _outcome(end, ais)


def _read_end(source: Path) -> dict | None:
    """The end record of a state file, or what its converted ``game`` table keeps of it;
    None when there is none to read. Raises EndRecordError for one that cannot be right."""
    if source.suffix == ".parquet":
        try:
            rows = pl.read_parquet(source)
        except OSError, pl.exceptions.PolarsError:
            return None
        if rows.height != 1:
            raise EndRecordError(f"{rows.height} rows in the game table, not one")
        row = rows.row(0, named=True)
        if not row.get("complete"):
            return None
        ends = [
            {
                "f": row.get("last_frame"),
                "reason": row.get("end_reason"),
                "winners": row.get("winners"),
            }
        ]
    else:
        if not source.is_file():
            return None
        try:
            # every line, as the conversion reads them, so that both refuse the same ones
            ends = [
                record
                for record in read_lines(source, snapshots=True)
                if isinstance(record, dict) and record.get("t") == "end"
            ]
        except OSError, EOFError, zlib.error, UnicodeDecodeError:
            return None
    check_end_records(ends)
    return ends[0] if ends else None


def _outcome(end: Mapping, ais: Sequence[str] | None) -> dict:
    winners = end["winners"]
    if ais is not None:
        winner_ai: str | None = resolve_winner_ai(winners, ais)
    else:
        winner_ai = "draw" if len(winners) != 1 else None
    return {
        "end_reason": end.get("reason"),
        "end_frame": end["f"],
        "winning_ally_teams": winners,
        "winner_ai": winner_ai,
    }


def export_problems(
    entries: Sequence[tuple[Path, Mapping]], *, max_workers: int = EXPORT_WORKERS
) -> Generator[str | None]:
    """`export_problem` of each (game folder, result) of `entries`, in their order.

    Several games are read at once, each in a process of its own, as parsing a state holds
    the interpreter lock. Closing the generator cancels the pending checks where possible:
    those already queued to a process still run.
    """
    workers = min(len(entries), os.process_cpu_count() or 1, max_workers)
    if workers <= 1:
        yield from (export_problem(game_dir, result) for game_dir, result in entries)
        return
    # spawned, since a fork would copy the locks held by the threads polars starts
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context) as pool:
        yield from pool.map(export_problem, *zip(*entries, strict=True))


def export_problem(game_dir: Path, result: Mapping) -> str | None:
    """Why a saved game cannot be counted, or None: it ended as no game can, or its export
    is gone, cannot be read or ends otherwise than the saved `result` says."""
    if problem := end_problem(result):
        return problem
    state_path = game_dir / STATE_NAME
    # the lines as written and the tables converted from them, whichever are kept
    exports = [
        path for path in (state_path, tables.table_path(state_path, "game")) if path.is_file()
    ]
    if not exports:
        return f"the export is gone: no {STATE_NAME} and no tables of it"
    for export in exports:
        try:
            end = _read_end(export)
        except EndRecordError as error:
            return f"{export.name}: {error}"
        if end is None:
            return f"{export.name} cannot be read or has no end record"
        if _outcome(end, result["identity"]["ais"]) != result["outcome"]:
            return f"{export.name} ends otherwise than {RESULT_NAME} says"
    return None


def end_problem(result: Mapping) -> str | None:
    """Why a game's result cannot be counted by how it ended, or None.

    The rules end a game at or before its time cap (``gameover``). A game that reaches the
    cap has no winner, and the exporter records ``shutdown``, as the engine quits, or
    ``maxframe``, its own limit. Before the cap, those two mean that something cut the game
    short.
    """
    outcome = result.get("outcome")
    if outcome is None:
        return "the export has no end record"
    cap = result["identity"]["frames"]
    reason, frame = outcome["end_reason"], outcome["end_frame"]
    winners = outcome["winning_ally_teams"]
    if not set(winners) <= set(range(len(result["identity"]["ais"]))):
        return f"the winners {winners} name an ally team that did not play"
    match reason:
        case "gameover":
            if frame < 0:
                return f"game over at the negative frame {frame}"
            if frame > cap:
                return f"game over at frame {frame}, after the cap at frame {cap}"
        case "shutdown" | "maxframe":
            if frame != cap:
                return f"{reason} at frame {frame}, not at the cap at frame {cap}"
            if winners:
                return f"{reason} at the cap names the winners {winners}"
        case _:
            return f"unknown end reason {reason!r}"
    simulated = result["run"].get("frames")
    if simulated is None or simulated < frame:
        return f"the engine ran to frame {simulated}, but the export ends at frame {frame}"
    return None


def result_paths(out_dir: Path, *, filename: str = RESULT_NAME) -> list[Path]:
    """The requested file of each selected game, or both historical layouts without a selection."""
    selection = out_dir / SELECTION_NAME
    if selection.is_file():
        names = json.loads(selection.read_text(encoding="utf-8"))
        return [out_dir / name / filename for name in names]
    found = list(out_dir.glob(f"*/{filename}")) + list(out_dir.glob(f"*/*/{filename}"))
    return sorted(found)


def _state_source(state_path: Path) -> Path:
    """Prefer the converted Parquet tables next to a `.jsonl[.gz]` state file when present."""
    if state_path.suffix == ".parquet":
        return state_path
    name = state_path.name
    if name.endswith(".jsonl.gz"):
        stem = state_path.with_name(name[: -len(".jsonl.gz")])
    elif name.endswith(".jsonl"):
        stem = state_path.with_suffix("")
    else:
        return state_path
    required = ("game", "resources", "units", "events")
    if all(tables.table_path(stem, table_name).is_file() for table_name in required):
        return tables.table_path(stem, "game")
    return state_path


def _measures_from_snapshots(
    contact: Mapping[int, int | None],
    names: Mapping[str, str],
    snapshots: Sequence[dict],
    unit_defs: Mapping[str, UnitDef],
    *,
    window_frames: int = WINDOW_FRAMES,
    at_frame: int | None = None,
) -> dict[int, dict]:
    measures = {}
    for team, contact_frame in contact.items():
        if at_frame is not None:
            end = at_frame
        elif contact_frame is not None:
            end = min(contact_frame, window_frames)
        else:
            end = window_frames
        before = [snapshot for snapshot in snapshots if snapshot["f"] <= end]
        if not before:
            continue
        snapshot = before[-1]
        resources = next((row for row in snapshot["teams"] if row[0] == team), None)
        if resources is None:
            continue
        built_metal = built_energy = 0.0
        units = 0
        for _, unit_def_id, unit_team, _, _, _, build_percent in snapshot["units"]:
            if unit_team != team or build_percent < 100:
                continue
            unit = unit_defs.get(names.get(str(unit_def_id), ""))
            units += 1
            if unit is not None:
                built_metal += unit.number("metalcost")
                built_energy += unit.number("energycost")
        measures[team] = {
            "contact_frame": contact_frame,
            "measured_frame": snapshot["f"],
            "metal_income": float(resources[3]),
            "energy_income": float(resources[7]),
            "built_metal": built_metal,
            "built_energy": built_energy,
            "units": units,
        }
    return measures


def team_measures(
    state_path: Path,
    unit_defs: Mapping[str, UnitDef],
    window_frames: int = WINDOW_FRAMES,
    at_frame: int | None = None,
) -> dict[int, dict]:
    """Per team: its first contact and its economy at the last snapshot before its opening
    ends (first contact, or the opening window), or before `at_frame` for every team."""
    source = _state_source(state_path)
    contact = first_contact(read_fights(source))
    names: dict[str, str] = {}
    snapshots: list[dict] = []
    for record in read_records(source, snapshots=True):
        if record["t"] == "header":
            names = record["unitdefs"]
        elif record["t"] == "s":
            snapshots.append(record)
    return _measures_from_snapshots(
        contact,
        names,
        snapshots,
        unit_defs,
        window_frames=window_frames,
        at_frame=at_frame,
    )


def team_measures_at(
    state_path: Path,
    unit_defs: Mapping[str, UnitDef],
    at_frames: Sequence[int],
) -> dict[int, dict[int, dict]]:
    """Measure every team at all requested `at_frames` in a single read of the game's state."""
    unique_frames = list(dict.fromkeys(at_frames))
    if not unique_frames:
        return {}
    source = _state_source(state_path)
    contact = first_contact(read_fights(source))
    names: dict[str, str] = {}
    snapshots: list[dict] = []
    for record in read_records(source, snapshots=True):
        if record["t"] == "header":
            names = record["unitdefs"]
        elif record["t"] == "s":
            snapshots.append(record)
    return {
        frame: _measures_from_snapshots(contact, names, snapshots, unit_defs, at_frame=frame)
        for frame in unique_frames
    }


def _sha256(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        raise SystemExit(f"Cannot verify {path}. Check the installed files. {error}") from error


def _ai_files(folder: Path, digest: Callable[[Path], str]) -> dict[str, str]:
    """Hash the files the AI can load, including linked scripts and models."""
    files = {}
    for path in sorted(folder.iterdir()):
        if path.is_dir():
            for name, value in _ai_files(path, digest).items():
                files[f"{path.name}/{name}"] = value
        elif path.name != "reason8_build.json":
            files[path.name] = digest(path)
    return files


def installed_ai(engine_dir: Path, name: str) -> tuple[str, Path]:
    """The version and folder of the AI that a game started by its short name plays."""
    matches = _ai_folders(engine_dir).get(name, [])
    # The start script pins stock BARb to stable. Other names must be unambiguous.
    if name == "BARb":
        matches = [entry for entry in matches if entry[0] == "stable"]
    if len(matches) != 1:
        raise SystemExit(
            f"Cannot identify a unique {name} installation in {engine_dir}. "
            "Check --engine-dir and AIInfo.lua."
        )
    return matches[0]


def installed_content(
    engine_dir: Path,
    data_dir: Path,
    game: str,
    map_name: str,
    ais: tuple[str, str],
    digest: Callable[[Path], str] = _sha256,
) -> dict:
    executable = headless_run.headless_executable(engine_dir)
    if executable is None:
        raise SystemExit(f"No headless engine in {engine_dir}. Check --engine-dir.")
    platform = library.WINDOWS if executable.suffix == ".exe" else library.LINUX
    bots = {}
    for name in dict.fromkeys(ais):
        version, folder = installed_ai(engine_dir, name)
        files = _ai_files(folder, digest)
        if library.LIBRARY_NAMES[platform] not in files:
            raise SystemExit(f"Missing native library for {name} in {folder}. Check --engine-dir.")
        bots[name] = {"version": version, "files_sha256": files}
    return {
        "engine_sha256": digest(executable),
        "game_package_sha256": digest(find_game_package(data_dir, game)),
        "map_sha256": digest(data_dir / "maps" / archive_name(map_name)),
        "widget_sha256": digest(headless_run.STATE_WIDGET),
        "bots": bots,
    }


@dataclass(frozen=True, kw_only=True)
class GameInputs:
    layout: Layout
    script: str
    request: headless_run.LaunchRequest
    identity: dict


def _game_inputs(
    spec: GameSpec,
    *,
    map_name: str,
    game: str,
    minutes: float,
    timeout: float,
    options: Mapping[str, str] | None,
    full_game: bool,
    deathmode: str | None,
    content: dict,
    game_dir: Path,
    data_dir: Path,
    engine_dir: Path,
    threads: int,
) -> GameInputs:
    layout = team_game_layout(map_name)
    frames = round(minutes * FRAMES_PER_MINUTE)
    mode = deathmode or ("com" if full_game else "neverend")
    evaluated = 0 if spec.game == GAMES[0] else 1
    ordered_options = dict(sorted((options or {}).items()))
    script = team_game_script(
        map_name=map_name,
        game=game,
        layout=layout,
        ais=spec.ais,
        sides=spec.sides,
        seed=spec.seed,
        frames=frames,
        options=ordered_options,
        options_ally_team=evaluated,
        full_game=full_game,
        deathmode=mode,
    )
    request = headless_run.prepare(
        game_dir / "script.txt",
        script=script,
        data_dir=data_dir,
        engine_dir=engine_dir,
        run_dir=game_dir / "run",
        out=game_dir / "state.jsonl",
        timeout=timeout,
        speed=SPEED,
        threads=threads,
        snapshots=True,
        snapshot_seconds=SNAPSHOT_SECONDS,
    )
    identity = {
        "game": game,
        "map": map_name,
        "seed": spec.seed,
        "side": spec.game,
        "ais": list(spec.ais),
        "sides": list(spec.sides),
        "options": [ordered_options if index == evaluated else {} for index in range(2)],
        "frames": frames,
        "full_game": full_game,
        "deathmode": mode,
        **request.game_identity(),
        **content,
    }
    return GameInputs(layout=layout, script=script, request=request, identity=identity)


def verified_result(
    game_dir: Path, identity: dict, *, fields: Sequence[str], measurements: str
) -> dict | None:
    result_path = game_dir / RESULT_NAME
    if not game_dir.exists() or (game_dir.is_dir() and not any(game_dir.iterdir())):
        return None
    advice = "Use a fresh output directory or move the old game aside."
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot verify {result_path} ({error}). {advice}") from error
    saved = result.get("identity") if isinstance(result, dict) else None
    if not isinstance(saved, dict):
        raise SystemExit(f"No verified identity in {result_path}. {advice}")
    if saved != identity:
        changed = sorted(
            key for key in saved.keys() | identity.keys() if saved.get(key) != identity.get(key)
        )
        raise SystemExit(
            f"Cannot resume {game_dir}. Changed inputs: {', '.join(changed)}. {advice}"
        )
    if (
        any(result.get(key) != identity[key] for key in fields)
        or not isinstance(result.get("run"), dict)
        or not isinstance(result.get("ok"), bool)
        or (result["ok"] and not result.get(measurements))
    ):
        raise SystemExit(f"Inconsistent result in {result_path}. {advice}")
    return result


def _resume(game_dir: Path, identity: dict) -> dict | None:
    result = _saved_result(game_dir, identity)
    if result is not None:
        _refuse_unbacked({game_dir: result})
    return result


def _saved_result(game_dir: Path, identity: dict) -> dict | None:
    return verified_result(game_dir, identity, fields=("map", "seed", "ais"), measurements="teams")


def _refuse_unbacked(saved: Mapping[Path, dict]) -> None:
    """Exit at the first game, in the order of `saved`, that counted and whose export no
    longer backs it."""
    counted = [(game_dir, result) for game_dir, result in saved.items() if result["ok"]]
    with closing(export_problems(counted)) as problems:
        for (game_dir, _), problem in zip(counted, problems, strict=True):
            if problem:
                raise SystemExit(
                    f"Cannot resume {game_dir}: {problem}. "
                    "Use a fresh output directory or move the old game aside."
                )


def play_game(
    spec: GameSpec,
    *,
    out_dir: Path,
    map_name: str,
    game: str,
    data_dir: Path,
    engine_dir: Path | None,
    minutes: float,
    timeout: float,
    unit_defs: Mapping[str, UnitDef],
    options: Mapping[str, str] | None = None,
    full_game: bool = False,
    deathmode: str | None = None,
    expected_content: dict | None = None,
    threads: int = WORKER_THREADS,
) -> dict:
    """Play one game (unless it was played) and measure its teams. `options` are AI options
    of the evaluated AI, whichever ally team it plays in this game."""
    engine_dir = engine_dir or headless_run.find_engine(data_dir, None)
    content = installed_content(engine_dir, data_dir, game, map_name, spec.ais)
    if expected_content is not None and content != expected_content:
        raise SystemExit(f"Installed files changed before playing {spec.name}. Use a fresh output.")
    game_dir = out_dir / spec.name
    inputs = _game_inputs(
        spec,
        game_dir=game_dir,
        data_dir=data_dir,
        engine_dir=engine_dir,
        map_name=map_name,
        game=game,
        minutes=minutes,
        timeout=timeout,
        options=options,
        full_game=full_game,
        deathmode=deathmode,
        content=content,
        threads=threads,
    )
    result_path = game_dir / RESULT_NAME
    existing = _resume(game_dir, inputs.identity)
    if existing is not None:
        return existing
    game_dir.mkdir(parents=True, exist_ok=True)
    script = game_dir / "script.txt"
    script.write_text(inputs.script, encoding="utf-8")
    state = game_dir / "state.jsonl"
    played = headless_run.play(inputs.request)
    if content != installed_content(engine_dir, data_dir, game, map_name, spec.ais):
        raise SystemExit(f"Installed files changed while playing {game_dir}. Use a fresh output.")
    result: dict = {
        "identity": inputs.identity,
        "game": spec.name,
        "map": map_name,
        "seed": spec.seed,
        "ais": list(spec.ais),
        "run": played,
    }
    if full_game:
        result["full_game"] = True
    unconverted = None
    if state.is_file():
        with state.open("rb") as source, gzip.open(game_dir / STATE_NAME, "wb") as target:
            shutil.copyfileobj(source, target)
        state.unlink()
        try:
            tables.convert(game_dir / STATE_NAME)
        except EndRecordError as error:
            unconverted = str(error)
        else:
            measures = team_measures(game_dir / STATE_NAME, unit_defs)
            teams = []
            for team, (ally_team, position) in enumerate(team_positions(inputs.layout)):
                if team in measures:
                    teams.append(
                        {
                            "map": map_name,
                            "seed": spec.seed,
                            "game": spec.game,
                            "team": team,
                            "ally_team": ally_team,
                            "ai": spec.ais[ally_team],
                            "faction": spec.sides[ally_team],
                            "position": position,
                            **measures[team],
                        }
                    )
            result["teams"] = teams
            outcome = read_outcome(game_dir / STATE_NAME, ais=spec.ais)
            if outcome is not None:
                result["outcome"] = outcome
    shutil.rmtree(game_dir / "run" / "cache", ignore_errors=True)
    ok = played["exit_code"] == 0 and not played["timed_out"] and not played["desyncs"]
    if problem := unconverted or end_problem(result):
        result["end_problem"] = problem
    result["ok"] = ok and bool(result.get("teams")) and problem is None
    result_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def measure_again_many(
    out_dir: Path, unit_defs: Mapping[str, UnitDef], at_frames: Sequence[int]
) -> dict[int, pl.DataFrame]:
    """The team rows of the selected games, measured at every frame in `at_frames`
    with a single read of each game's state (preferring Parquet tables when present)."""
    unique_frames = list(dict.fromkeys(at_frames))
    rows_by_frame: dict[int, list[dict]] = {frame: [] for frame in unique_frames}
    if not unique_frames:
        return {}
    for result_path in result_paths(out_dir):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not result.get("ok"):
            continue
        map_name = result.get("map")
        by_frame = team_measures_at(result_path.parent / STATE_NAME, unit_defs, unique_frames)
        for frame in unique_frames:
            measures = by_frame[frame]
            for team in result["teams"]:
                if team["team"] in measures:
                    row = {**team, **measures[team["team"]]}
                    if "map" not in row:
                        row["map"] = map_name
                    rows_by_frame[frame].append(row)
    return {
        frame: pl.DataFrame(rows_by_frame[frame], schema=TEAM_SCHEMA) for frame in unique_frames
    }


def measure_again(out_dir: Path, unit_defs: Mapping[str, UnitDef], at_frame: int) -> pl.DataFrame:
    """The team rows of the selected games, measured again from the kept state
    files at the same frame for every team."""
    return measure_again_many(out_dir, unit_defs, [at_frame])[at_frame]


def collect(out_dir: Path) -> pl.DataFrame:
    """The team rows of the selected games in `out_dir`."""
    rows = []
    for result_path in result_paths(out_dir):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("ok"):
            map_name = result.get("map")
            for team in result["teams"]:
                row = dict(team)
                if "map" not in row:
                    row["map"] = map_name
                rows.append(row)
    return pl.DataFrame(rows, schema=TEAM_SCHEMA)


def parse_seeds(text: str) -> list[int]:
    """``30`` (seeds 1 to 30), ``5-12`` or ``1,4,9``."""
    if "," in text:
        return [int(part) for part in text.split(",")]
    if "-" in text:
        first, last = text.split("-")
        return list(range(int(first), int(last) + 1))
    return list(range(1, int(text) + 1))


def available_gigabytes() -> float | None:
    """The memory the system says is available, or None where it does not say (not Linux)."""
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    return None


def wait_for_memory(gigabytes: float, log=print, sleep=time.sleep, available=None) -> None:
    """Wait until `gigabytes` of memory are available before starting another headless game."""
    if gigabytes <= 0:
        return
    check = available_gigabytes if available is None else available
    told = False
    while (free := check()) is not None and free < gigabytes:
        if not told:
            log(f"waiting: {free:.1f} GB of memory available, {gigabytes:g} wanted", flush=True)
            told = True
        sleep(30)


@dataclass(frozen=True)
class CompareTask:
    """One scheduled game, labelled by arm for an interleaved comparison."""

    label: str  # "A", "B" or "" for a single run
    spec: GameSpec
    out_dir: Path
    engine_dir: Path | None
    options: Mapping[str, str]


def interleave_tasks(
    tasks_a: Sequence[CompareTask], tasks_b: Sequence[CompareTask]
) -> list[CompareTask]:
    """Alternate baseline (A) and candidate (B) tasks so both experience the same host load."""
    scheduled: list[CompareTask] = []
    for task_a, task_b in zip_longest(tasks_a, tasks_b):
        if task_a is not None:
            scheduled.append(task_a)
        if task_b is not None:
            scheduled.append(task_b)
    return scheduled


def _add_shared_game_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", required=True, help="content dir (reason8 headless setup)")
    parser.add_argument("--game", required=True, help="installed game version, by name")
    parser.add_argument("--engine-dir", help="engine with the AIs installed (reason8 bot build)")
    parser.add_argument(
        "--map",
        action="append",
        default=None,
        help=f"map name, repeatable (default: {DEFAULT_MAP})",
    )
    parser.add_argument(
        "--maps",
        default=None,
        help="map preset ('all' for the 3 training maps) or comma-separated map names",
    )
    parser.add_argument("--opponent", default="BARb", help="the AI it is compared with")
    parser.add_argument("--sides", nargs=2, default=("Armada", "Cortex"))
    parser.add_argument(
        "--seeds",
        default="10",
        help="10 (1 to 10, the default: 20 games, ADR 0003), 5-12 or 1,4,9",
    )
    parser.add_argument(
        "--minutes",
        type=float,
        default=None,
        help=(
            f"game time of each game (default {DEFAULT_MINUTES:g}, "
            f"or {FULL_GAME_MINUTES:g} with --full-game)"
        ),
    )
    parser.add_argument("--jobs", type=int, default=6, help="games at a time (about 6 GB each)")
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=(
            f"seconds per game (default {DEFAULT_TIMEOUT:g}, "
            f"or {FULL_GAME_TIMEOUT:g} with --full-game)"
        ),
    )
    parser.add_argument(
        "--full-game",
        action="store_true",
        default=False,
        help=(
            "use deathmode=com (BAR's ranked replay victory rule: commander ends) "
            f"instead of deathmode=neverend (defaults: {FULL_GAME_MINUTES:g} min cap, "
            f"{FULL_GAME_TIMEOUT:g} s timeout)"
        ),
    )
    parser.add_argument(
        "--deathmode",
        choices=DEATHMODES,
        default=None,
        help="override BAR deathmode (default: com with --full-game, neverend otherwise)",
    )
    parser.add_argument(
        "--free-memory",
        type=float,
        default=8,
        metavar="GB",
        help="wait before each game until this much memory is available (default 8)",
    )
    add_threads_argument(parser)


def add_threads_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--threads",
        type=_thread_count,
        default=WORKER_THREADS,
        help=(
            "threads each engine simulates with, its main thread included "
            f"(default {WORKER_THREADS}); use the same number for the runs you compare"
        ),
    )


def _thread_count(text: str) -> int:
    # The engine reads 0 as its own default, one thread per processor, which is far slower.
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError("use at least 1 thread")
    return count


def add_arguments(parser: argparse.ArgumentParser) -> None:
    _add_shared_game_arguments(parser)
    parser.add_argument("--ai", default="Reason8", help="the AI evaluated")
    parser.add_argument(
        "--ai-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="an option of the evaluated AI, e.g. reaction_delays=off (repeatable)",
    )
    parser.add_argument("--out", type=Path, required=True, help="folder of the games")


def add_compare_arguments(parser: argparse.ArgumentParser) -> None:
    _add_shared_game_arguments(parser)
    parser.add_argument("--ai-a", default="Reason8", help="evaluated AI for baseline A")
    parser.add_argument("--engine-dir-a", help="engine dir for baseline A (default: --engine-dir)")
    parser.add_argument(
        "--ai-option-a",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="AI option for baseline A (repeatable)",
    )
    parser.add_argument("--out-a", type=Path, required=True, help="folder for baseline A games")
    parser.add_argument("--ai-b", default="Reason8", help="evaluated AI for candidate B")
    parser.add_argument("--engine-dir-b", help="engine dir for candidate B (default: --engine-dir)")
    parser.add_argument(
        "--ai-option-b",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="AI option for candidate B (repeatable)",
    )
    parser.add_argument("--out-b", type=Path, required=True, help="folder for candidate B games")


def run(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir).resolve()
    engine_dir = (
        Path(args.engine_dir).resolve()
        if args.engine_dir
        else headless_run.find_engine(data_dir, None)
    )
    require_installed_ais(engine_dir, (args.ai, args.opponent))
    maps = resolve_maps(getattr(args, "map", None), getattr(args, "maps", None))
    specs = game_specs(
        parse_seeds(args.seeds), args.ai, args.opponent, tuple(args.sides), maps=maps
    )
    options = parse_options(args.ai_option)
    tasks = [CompareTask("", spec, args.out, engine_dir, options) for spec in specs]
    return _run_tasks(args, data_dir, tasks)


def run_compare(args: argparse.Namespace) -> int:
    """Play baseline (A) and candidate (B) games interleaved in one pool to eliminate load drift."""
    data_dir = Path(args.data_dir).resolve()
    first, second = args.out_a.resolve(), args.out_b.resolve()
    if first.is_relative_to(second) or second.is_relative_to(first):
        raise SystemExit("--out-a and --out-b overlap. Choose separate output directories.")
    shared_engine = Path(args.engine_dir).resolve() if args.engine_dir else None
    engine_a = Path(args.engine_dir_a).resolve() if args.engine_dir_a else shared_engine
    engine_b = Path(args.engine_dir_b).resolve() if args.engine_dir_b else shared_engine
    if engine_a is None or engine_b is None:
        default_engine = headless_run.find_engine(data_dir, None)
        engine_a = engine_a or default_engine
        engine_b = engine_b or default_engine
    require_installed_ais(engine_a, (args.ai_a, args.opponent))
    require_installed_ais(engine_b, (args.ai_b, args.opponent))
    seeds = parse_seeds(args.seeds)
    sides = tuple(args.sides)
    maps = resolve_maps(getattr(args, "map", None), getattr(args, "maps", None))
    options_a = parse_options(args.ai_option_a)
    options_b = parse_options(args.ai_option_b)

    tasks_a = [
        CompareTask("A", spec, args.out_a, engine_a, options_a)
        for spec in game_specs(seeds, args.ai_a, args.opponent, sides, maps=maps)
    ]
    tasks_b = [
        CompareTask("B", spec, args.out_b, engine_b, options_b)
        for spec in game_specs(seeds, args.ai_b, args.opponent, sides, maps=maps)
    ]
    return _run_tasks(args, data_dir, interleave_tasks(tasks_a, tasks_b))


def _run_tasks(args: argparse.Namespace, data_dir: Path, scheduled: Sequence[CompareTask]) -> int:
    """Check all requested games in every output before launching any of them."""
    if not scheduled:
        raise SystemExit("Select at least one seed.")
    full_game = getattr(args, "full_game", False)
    deathmode = getattr(args, "deathmode", None)
    minutes, timeout = resolve_timing(args.minutes, args.timeout, full_game=full_game)
    timing = dict(minutes=minutes, timeout=timeout, full_game=full_game, deathmode=deathmode)
    # Share file reads during preflight only. A worker checks the install again around play.
    digest = cache(_sha256)
    content_by_game = {}
    resumed = {}
    try:
        for task in scheduled:
            spec = task.spec
            game_dir = (task.out_dir / spec.name).resolve()
            if game_dir in content_by_game:
                raise SystemExit(f"Multiple games target {game_dir}. Check --seeds and --map.")
            content = installed_content(
                task.engine_dir, data_dir, args.game, spec.map_name, spec.ais, digest
            )
            content_by_game[game_dir] = content
            inputs = _game_inputs(
                spec,
                game_dir=game_dir,
                data_dir=data_dir,
                engine_dir=task.engine_dir,
                map_name=spec.map_name,
                game=args.game,
                options=task.options,
                content=content,
                threads=args.threads,
                **timing,
            )
            existing = _saved_result(game_dir, inputs.identity)
            if existing is not None:
                resumed[game_dir] = existing
    except Exception, SystemExit:
        _refuse_unbacked(resumed)  # an earlier game's export is what stops the run
        raise
    _refuse_unbacked(resumed)

    unit_defs = game_unit_defs(data_dir, args.game)
    memory_lock = threading.Lock()
    print_lock = threading.Lock()

    def one(task: CompareTask) -> tuple[CompareTask, dict]:
        game_dir = (task.out_dir / task.spec.name).resolve()
        if game_dir in resumed:
            result = resumed[game_dir]
        else:
            with memory_lock:
                wait_for_memory(getattr(args, "free_memory", 8))
            result = play_game(
                task.spec,
                out_dir=task.out_dir,
                map_name=task.spec.map_name,
                game=args.game,
                data_dir=data_dir,
                engine_dir=task.engine_dir,
                unit_defs=unit_defs,
                options=task.options,
                expected_content=content_by_game[game_dir],
                threads=args.threads,
                **timing,
            )
        run_facts = result["run"]
        prefix = f"[{task.label}] " if task.label else ""
        with print_lock:
            print(
                f"{prefix}{task.spec.name} {'ok' if result['ok'] else 'FAILED'}: "
                f"{run_facts.get('wall_seconds')} s, {run_facts.get('peak_rss_mb')} MB"
                + (f", {result['end_problem']}" if "end_problem" in result else ""),
                flush=True,
            )
        return task, result

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        outcomes = list(pool.map(one, scheduled))

    failed: list[str] = []
    for label, out_dir in {task.label: task.out_dir for task in scheduled}.items():
        results = [result for task, result in outcomes if task.label == label]
        names = [task.spec.name for task in scheduled if task.label == label]
        (out_dir / SELECTION_NAME).write_text(json.dumps(names, indent=1) + "\n", encoding="utf-8")
        teams = collect(out_dir)
        teams.write_parquet(out_dir / TEAMS_NAME)
        arm_failed = [result["game"] for result in results if not result["ok"]]
        failed.extend(f"{label}:{name}" if label else name for name in arm_failed)
        prefix = f"[{label}] " if label else ""
        print(
            f"{prefix}{len(results) - len(arm_failed)} of {len(results)} games ok; "
            f"{teams.height} team rows ({out_dir})"
        )
    if failed:
        print("failed: " + " ".join(failed))
    return 1 if failed else 0
