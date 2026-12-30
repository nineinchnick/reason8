"""Play both slots and faction orders per map and seed. Queue one game per job
with --host, using a matching installation on the submitter and the worker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import shutil
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from reason8 import paths
from reason8.army.general_export import RETREAT_KEYS, verify_retreat_bundle
from reason8.bot import build, installed_ais
from reason8.evaluation import games
from reason8.jobs import add, queue, stage
from reason8.jobs import hosts as job_hosts

FACTIONS = (("Armada", "Cortex"), ("Cortex", "Armada"))
# what a build with a general and its retreat trees plays by default (ai/Reason8/AIOptions.lua)
DEFAULT_OPTIONS = (
    "army_control=general",
    "general_retreat=learned",
    "general_retreat_cut=0.50",
    "team_pings=on",
    "command_budget=defer",
    "reaction_delays=on",
)
PLAN = "benchmark.json"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="installed game and maps (default: REASON8_BAR_DIR or <data>/bar)",
    )
    parser.add_argument("--engine-dir", type=Path, required=True, help="engine with both AIs")
    parser.add_argument("--game", required=True, help="installed game version")
    parser.add_argument("--out", type=Path, required=True, help="fresh folder under data for jobs")
    parser.add_argument("--seeds", default="111-111", help="count, first-last or comma list")
    parser.add_argument("--maps", default="all", help="all or comma-separated names")
    parser.add_argument("--opponent", default="BARb")
    parser.add_argument("--ai-option", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--full-game", action="store_true", help="commander victory")
    parser.add_argument("--minutes", type=float, help="game length or full-game cap")
    games.add_threads_argument(parser)
    parser.add_argument(
        "--host",
        action="append",
        default=[],
        help="queue on this host instead of playing locally (repeat for multiple hosts)",
    )
    parser.add_argument("--host-data-dir", type=Path, help="game and maps path on the worker")
    parser.add_argument("--host-engine-dir", type=Path, help="matching engine path on the worker")
    parser.add_argument("--priority", choices=queue.PRIORITIES, default=queue.DEFAULT_PRIORITY)
    parser.add_argument("--dry-run", action="store_true", help="print the plan without writing it")
    parser.add_argument("--index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--expected", help=argparse.SUPPRESS)
    parser.add_argument("--staged-engine", action="store_true", help=argparse.SUPPRESS)


def run(args: argparse.Namespace) -> int:
    specs = starts(args.seeds, args.maps, args.opponent)
    minutes, timeout = games.resolve_timing(args.minutes, None, full_game=args.full_game)
    if not math.isfinite(minutes) or minutes <= 0 or args.opponent == "Reason8":
        raise SystemExit("Choose a positive duration and a different opponent.")
    engine_path = args.engine_dir.expanduser()
    if args.staged_engine and not engine_path.is_absolute():
        engine_path = paths.data_dir() / engine_path
    engine = engine_path.resolve()
    data = (args.data_dir or default_data_dir()).expanduser().resolve()
    options = games.parse_options(
        [*default_options(engine), *args.ai_option], engine_dir=engine, ai="Reason8"
    )
    if args.index is not None:
        specs = [specs[args.index]]
    content = installed_content_by_map(engine, data, args.game, specs)
    try:
        plan = build_plan(
            args.game,
            minutes=minutes,
            full_game=args.full_game,
            options=options,
            engine=engine,
            specs=specs,
            content_by_map=content,
        )
    except KeyError as error:
        raise SystemExit(f"{engine}: missing benchmark file {error}") from error
    if args.index is not None:
        if fingerprint(content[specs[0].map_name]) != args.expected:
            raise SystemExit("Installed files differ from the submitted benchmark plan.")
        args.out = paths.data_dir() / args.out
    jobs = []
    if args.host:
        if args.host_engine_dir is None and args.out.expanduser().resolve().is_relative_to(engine):
            raise SystemExit("--out cannot be inside --engine-dir when staging the engine")
        jobs = job_arguments(args, plan["starts"], engine=engine)
        plan["jobs"] = [shlex.join(["reason8", "jobs", "add", *job]) for job in jobs]
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    parsed_jobs = []
    if jobs:
        parser = argparse.ArgumentParser()
        add.add_arguments(parser)
        parsed_jobs = [parser.parse_args(job) for job in jobs]
        root = queue.default_root()
        configured = job_hosts.load_hosts(root / "hosts.toml")
        for parsed in parsed_jobs:
            add.validate_hosts(configured, parsed)
            add.make_jobs(parsed, parsed.commit, 0.0)
    if args.index is None:
        write_plan(args.out / PLAN, plan)
    if parsed_jobs:
        for parsed in parsed_jobs:
            add.run(parsed)
        return 0

    return play(
        args,
        specs,
        data=data,
        engine=engine,
        options=options,
        minutes=minutes,
        timeout=timeout,
        content=content,
    )


def default_options(engine: Path) -> tuple[str, ...]:
    """`DEFAULT_OPTIONS`, without the learned retreat when the installed general has no trees
    for it: asking for them would fail every game."""
    _, folder = installed_ais.played_installation(engine, "Reason8")
    manifest = folder / build.ARMY_GENERAL / build.ARMY_GENERAL_MANIFEST
    if not manifest.is_file():
        raise SystemExit(f"{engine}: missing benchmark file {manifest}")
    if build.holds_learned_retreat(manifest.read_bytes()):
        return DEFAULT_OPTIONS
    return tuple(
        "general_retreat=off" if option == "general_retreat=learned" else option
        for option in DEFAULT_OPTIONS
    )


def installed_general(engine: Path) -> dict:
    """What the installed general's manifest sets for its teams, which the scoreboard
    holds them to: the cut of its learned retreat, when a game names no other, and the
    last frame it was trained on, None for a general trained on whole games."""
    _, folder = installed_ais.played_installation(engine, "Reason8")
    manifest = folder / build.ARMY_GENERAL / build.ARMY_GENERAL_MANIFEST
    held = json.loads(manifest.read_bytes())
    retreat = held.get("retreat", {})
    settings = {
        "retreat_cut": retreat.get("cut"),
        "last_frame": held.get("settings", {}).get("last_frame"),
    }
    files = (retreat.get(key, {}).get("file", f"retreat_{key}.json") for key in RETREAT_KEYS)
    if "workers" in retreat or any((manifest.parent / name).is_file() for name in files):
        retreat = verify_retreat_bundle(manifest.parent)
    if "workers" in retreat:
        settings["worker_retreat_mode"] = "live" if (folder / build.POLICY).is_file() else "shadow"
        settings["worker_retreat_cuts"] = retreat["workers"]["cuts"]
    return settings


def write_plan(path: Path, plan: dict) -> None:
    text = json.dumps(plan, indent=2) + "\n"
    # Submitting a queued plan twice would play its games twice. A local run just goes on.
    if "jobs" not in plan and path.is_file() and path.read_text() == text:
        return
    if path.parent.exists() and any(path.parent.iterdir()):
        raise SystemExit(f"{path.parent}: use a fresh output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def installed_content_by_map(
    engine: Path,
    data: Path,
    game: str,
    specs: Sequence[games.GameSpec],
) -> dict[str, dict[str, Any]]:
    """Compute installed content hashes once per unique map across `specs`."""
    digest = cache(games.file_sha256)
    content_by_map: dict[str, dict[str, Any]] = {}
    for spec in specs:
        if spec.map_name is None:
            raise ValueError(f"GameSpec {spec.name} is missing map_name")
        if spec.map_name not in content_by_map:
            content_by_map[spec.map_name] = games.installed_content(
                engine, data, game, spec.map_name, spec.ais, digest
            )
    return content_by_map


def build_plan(
    game: str,
    *,
    minutes: float,
    full_game: bool,
    options: Mapping[str, str],
    engine: Path,
    specs: Sequence[games.GameSpec],
    content_by_map: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the `benchmark.json` plan dict shared by benchmark and screen runs."""
    if not specs:
        raise ValueError("Cannot build a plan with no starts.")
    first_map = specs[0].map_name
    assert first_map is not None
    general = installed_general(engine)
    return {
        "game": game,
        "minutes": minutes,
        "full_game": full_game,
        "options": dict(options),
        "general": general,
        "sha256": build_hashes(content_by_map[first_map], general=general),
        "starts": [
            {"key": start_key(spec), "content": fingerprint(content_by_map[spec.map_name])}
            for spec in specs
            if spec.map_name is not None
        ],
    }


def play_slot(
    spec: games.GameSpec,
    *,
    raw_slot: Path,
    failed_slot: Path,
    data_dir: Path,
    engine_dir: Path,
    game: str,
    minutes: float,
    timeout: float,
    options: Mapping[str, str],
    unit_defs: Mapping[str, Any],
    expected_content: Mapping[str, Any],
    full_game: bool,
    threads: int,
    before_launch: Callable[[], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Play one start into `.partial`, then commit it to `raw_slot` or `failed_slot`."""
    raw_slot.parent.mkdir(parents=True, exist_ok=True)
    # A preempted attempt must not leave a half-written game at the collection path. It
    # is killed without a chance to clean up, so the next attempt has to find its folder.
    partial_slot = raw_slot.with_name(f"{raw_slot.name}.partial")
    shutil.rmtree(partial_slot, ignore_errors=True)
    played_before = raw_slot.exists()
    if not played_before:
        if before_launch is not None:
            before_launch()
        partial_slot.mkdir()
    result = games.play_game(
        spec,
        out_dir=raw_slot if played_before else partial_slot,
        map_name=spec.map_name,
        game=game,
        data_dir=data_dir,
        engine_dir=engine_dir,
        minutes=minutes,
        timeout=timeout,
        unit_defs=unit_defs,
        options=options,
        full_game=full_game,
        expected_content=dict(expected_content),
        threads=threads,
    )
    folder = raw_slot
    if not played_before:
        if not result.get("ok"):
            # The next attempt reuses a result at `raw_slot`, so a failed one there would
            # fail every retry.
            folder = failed_slot
            shutil.rmtree(folder, ignore_errors=True)
            folder.parent.mkdir(parents=True, exist_ok=True)
        partial_slot.rename(folder)
    return folder, result


def play(args, specs, *, data, engine, options, minutes, timeout, content) -> int:
    definitions = games.game_unit_defs(data, args.game)
    for index, spec in enumerate(specs):
        out = args.out if args.index is not None else args.out / "raw" / f"{index:02}"
        failed = out.parent.parent / "failed" / out.name
        folder, result = play_slot(
            spec,
            raw_slot=out,
            failed_slot=failed,
            data_dir=data,
            engine_dir=engine,
            game=args.game,
            minutes=minutes,
            timeout=timeout,
            options=options,
            unit_defs=definitions,
            expected_content=content[spec.map_name],
            full_game=args.full_game,
            threads=args.threads,
        )
        print(f"{folder}: {spec.name} {'ok' if result['ok'] else 'failed'}", flush=True)
        if not result["ok"]:
            return 1
    return 0


def starts(seeds: str, maps: str, opponent: str) -> list[games.GameSpec]:
    selected = games.resolve_maps(maps_arg=maps)
    numbers = games.parse_seeds(seeds)
    if not numbers or len(set(numbers)) != len(numbers):
        raise SystemExit("Choose at least one seed and do not repeat seeds.")
    specs = [
        spec
        for sides in FACTIONS
        for spec in games.game_specs(numbers, "Reason8", opponent, sides, maps=selected)
    ]
    # Keep the interleaved order of the saved 48-start benchmark.
    return sorted(
        specs,
        key=lambda s: (
            s.seed,
            (s.game == "b") ^ (s.sides[0] == "Cortex") ^ (selected.index(s.map_name) % 2),
            s.sides[0],
            s.map_name,
        ),
    )


def start_key(spec: games.GameSpec) -> list:
    return [spec.map_name, spec.seed, *spec.ais, *spec.sides]


def build_hashes(content: dict, *, general: Mapping | None = None) -> dict:
    """The installed files a game attests, by role. A general is its network and its manifest,
    which names the tables and trees it plays with."""
    files = content["bots"]["Reason8"]["files_sha256"]
    library = next((name for name in games.library.LIBRARY_NAMES.values() if name in files), None)
    if library is None:
        raise KeyError("Reason8 library")
    hashes = {
        "engine": content["engine_sha256"],
        "library": files[library],
        "general": files["reason8/army_general/general.onnx"],
        "general_manifest": files["reason8/army_general/manifest.json"],
    }
    if build.POLICY in files or not general or general.get("worker_retreat_mode") != "shadow":
        hashes["policy"] = files[build.POLICY]
    return hashes


def fingerprint(content: dict) -> str:
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def default_data_dir() -> Path:
    if configured := os.environ.get("REASON8_BAR_DIR"):
        return Path(configured)
    return paths.data_dir() / "bar"


def staged_engine_target(engine: Path) -> tuple[str, str]:
    try:
        digest, _ = stage.manifest_digest(engine)
    except stage.StageSourceMissing as error:
        raise SystemExit(str(error)) from error
    return f"staged/engines/{engine.name}-{digest[:12]}", digest


def job_arguments(
    args: argparse.Namespace,
    planned: list[dict],
    *,
    engine: Path,
) -> list[list[str]]:
    try:
        target = args.out.resolve().relative_to(paths.data_dir().resolve())
    except ValueError as error:
        raise SystemExit(f"--host needs --out under {paths.data_dir()}") from error
    if not target.parts:
        raise SystemExit("Choose a subdirectory for --out.")
    commit = add.resolve_commit("HEAD")
    hosts = list(dict.fromkeys(args.host))
    host_flags = [flag for host in hosts for flag in ("--host", host)]
    command = ["reason8", "eval", "benchmark"]
    if args.host_data_dir is not None:
        command.extend(["--data-dir", str(args.host_data_dir)])
    stage_flags: list[str] = []
    if args.host_engine_dir is not None:
        command.extend(["--engine-dir", str(args.host_engine_dir)])
    else:
        staged, digest = staged_engine_target(engine)
        command.extend(["--engine-dir", staged, "--staged-engine"])
        stage_flags = ["--stage-verified", str(engine), staged, digest]
    command.extend(
        [
            "--game",
            args.game,
            "--seeds",
            args.seeds,
            "--maps",
            args.maps,
            "--opponent",
            args.opponent,
            "--threads",
            str(args.threads),
        ]
    )
    if args.full_game:
        command.append("--full-game")
    if args.minutes is not None:
        command.extend(["--minutes", str(args.minutes)])
    for option in args.ai_option:
        command.extend(["--ai-option", option])
    jobs = []
    for index, start in enumerate(planned):
        folder = str(target / "raw" / f"{index:02}")
        worker = [*command, "--index", str(index), "--expected", start["content"], "--out", folder]
        jobs.append(
            [
                *host_flags,
                "--priority",
                args.priority,
                "--commit",
                commit,
                "--name",
                f"benchmark-{args.out.name}-{index:02}",
                "--no-samples",
                "--engines",
                "1",
                "--threads",
                str(args.threads + 1),  # the bots and the engine's other threads take the rest
                "--memory-gb",
                "8",
                *stage_flags,
                "--collect",
                folder,
                folder,
                shlex.join(worker),
            ]
        )
    return jobs
