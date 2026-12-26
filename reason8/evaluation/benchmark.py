"""Play both slots and faction orders per map and seed. Queue one game per job
with --host, using a matching installation on the submitter and the worker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
import shutil
from functools import cache
from pathlib import Path

from reason8 import paths
from reason8.bot import build
from reason8.evaluation import games
from reason8.jobs import add, queue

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
    parser.add_argument("--data-dir", type=Path, required=True, help="installed game and maps")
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
    parser.add_argument("--host", help="queue on this host instead of playing locally")
    parser.add_argument("--host-data-dir", type=Path, help="game and maps path on the worker")
    parser.add_argument("--host-engine-dir", type=Path, help="matching engine path on the worker")
    parser.add_argument("--priority", choices=queue.PRIORITIES, default=queue.DEFAULT_PRIORITY)
    parser.add_argument("--dry-run", action="store_true", help="print the plan without writing it")
    parser.add_argument("--index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--expected", help=argparse.SUPPRESS)


def run(args: argparse.Namespace) -> int:
    specs = starts(args.seeds, args.maps, args.opponent)
    minutes, timeout = games.resolve_timing(args.minutes, None, full_game=args.full_game)
    if not math.isfinite(minutes) or minutes <= 0 or args.opponent == "Reason8":
        raise SystemExit("Choose a positive duration and a different opponent.")
    engine = args.engine_dir.expanduser().resolve()
    data = args.data_dir.expanduser().resolve()
    options = games.parse_options([*default_options(engine), *args.ai_option])
    digest = cache(games._sha256)
    content = {}
    if args.index is not None:
        specs = [specs[args.index]]
    for spec in specs:
        if spec.map_name not in content:
            content[spec.map_name] = games.installed_content(
                engine, data, args.game, spec.map_name, spec.ais, digest
            )
    try:
        hashes = build_hashes(content[specs[0].map_name])
    except KeyError as error:
        raise SystemExit(f"{engine}: missing benchmark file {error}") from error
    if args.index is not None:
        if fingerprint(content[specs[0].map_name]) != args.expected:
            raise SystemExit("Installed files differ from the submitted benchmark plan.")
        args.out = paths.data_dir() / args.out
    plan = {
        "game": args.game,
        "minutes": minutes,
        "full_game": args.full_game,
        "options": options,
        "sha256": hashes,
        "starts": [
            {"key": start_key(spec), "content": fingerprint(content[spec.map_name])}
            for spec in specs
        ],
    }
    jobs = []
    if args.host:
        jobs = job_arguments(args, plan["starts"])
        plan["jobs"] = [shlex.join(["reason8", "jobs", "add", *job]) for job in jobs]
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if args.index is None:
        write_plan(args.out / PLAN, plan)
    if jobs:
        parser = argparse.ArgumentParser()
        add.add_arguments(parser)
        for job in jobs:
            add.run(parser.parse_args(job))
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
    _, folder = games.installed_ai(engine, "Reason8")
    manifest = folder / build.ARMY_GENERAL / build.ARMY_GENERAL_MANIFEST
    if not manifest.is_file():
        raise SystemExit(f"{engine}: missing benchmark file {manifest}")
    if build.holds_learned_retreat(manifest.read_bytes()):
        return DEFAULT_OPTIONS
    return tuple(
        "general_retreat=off" if option == "general_retreat=learned" else option
        for option in DEFAULT_OPTIONS
    )


def write_plan(path: Path, plan: dict) -> None:
    text = json.dumps(plan, indent=2) + "\n"
    # Submitting a queued plan twice would play its games twice. A local run just goes on.
    if "jobs" not in plan and path.is_file() and path.read_text() == text:
        return
    if path.parent.exists() and any(path.parent.iterdir()):
        raise SystemExit(f"{path.parent}: use a fresh output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def play(args, specs, *, data, engine, options, minutes, timeout, content) -> int:
    definitions = games.game_unit_defs(data, args.game)
    for index, spec in enumerate(specs):
        out = args.out if args.index is not None else args.out / "raw" / f"{index:02}"
        out.parent.mkdir(parents=True, exist_ok=True)
        # A preempted attempt must not leave a half-written game at the collection path. It
        # is killed without a chance to clean up, so the next attempt has to find its folder.
        stage = out.with_name(f"{out.name}.partial")
        shutil.rmtree(stage, ignore_errors=True)
        played_before = out.exists()
        if not played_before:
            stage.mkdir()
        result = games.play_game(
            spec,
            out_dir=out if played_before else stage,
            map_name=spec.map_name,
            game=args.game,
            data_dir=data,
            engine_dir=engine,
            minutes=minutes,
            timeout=timeout,
            unit_defs=definitions,
            options=options,
            full_game=args.full_game,
            expected_content=content[spec.map_name],
            threads=args.threads,
        )
        folder = out
        if not played_before:
            if not result["ok"]:
                # The next attempt reuses a result at `out`, so a failed one there would
                # fail every retry.
                folder = out.parent.parent / "failed" / out.name
                shutil.rmtree(folder, ignore_errors=True)
                folder.parent.mkdir(exist_ok=True)
            stage.rename(folder)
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


def build_hashes(content: dict) -> dict:
    files = content["bots"]["Reason8"]["files_sha256"]
    library = next((name for name in games.library.LIBRARY_NAMES.values() if name in files), None)
    if library is None:
        raise KeyError("Reason8 library")
    return {
        "engine": content["engine_sha256"],
        "library": files[library],
        "policy": files["reason8/policy.r8onnx"],
        "general": files["reason8/army_general/general.onnx"],
    }


def fingerprint(content: dict) -> str:
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def job_arguments(args: argparse.Namespace, planned: list[dict]) -> list[list[str]]:
    try:
        target = args.out.resolve().relative_to(paths.data_dir().resolve())
    except ValueError as error:
        raise SystemExit(f"--host needs --out under {paths.data_dir()}") from error
    if not target.parts:
        raise SystemExit("Choose a subdirectory for --out.")
    commit = add.resolve_commit("HEAD")
    command = [
        "reason8",
        "eval",
        "benchmark",
        "--data-dir",
        str(args.host_data_dir or args.data_dir.expanduser().resolve()),
        "--engine-dir",
        str(args.host_engine_dir or args.engine_dir.expanduser().resolve()),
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
                "--host",
                args.host,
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
                "--collect",
                folder,
                folder,
                shlex.join(worker),
            ]
        )
    return jobs
