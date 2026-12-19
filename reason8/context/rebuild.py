"""Rebuild the tables and sample caches from the re-simulated games with one command.

Usage::

    uv run reason8 context rebuild            # all five steps, in order
    uv run reason8 context rebuild --only policy   # stop before the army's steps
    uv run reason8 context rebuild --memory 24 --workers 8
    uv run reason8 context rebuild --sample games.parquet --suffix=-sample   # a trial

The steps, each built from the ones before: the decision table (`reason8.context.table`,
context_v4), the policy table (`reason8.context.policy`, policy_v2), the neural policy's
samples (`reason8.policy.samples`), the army table (`reason8.context.army`, army_v5) and
the army model's samples (`reason8.army.samples`). Before reuse the rebuild checks
the inputs and calculation that produced them. Use a fresh suffix for changed inputs.

``--memory`` is what the processes of a step may take together, in GB: the steps that join
games in several processes run as many as fit in it by the peak one was measured to take
(`PEAK_GB`), at most ``--workers``; where one chunk of games takes far more than the others
(`LARGEST_GB`), as many as fit beside that one. The command's own process joins the
decision table when only one process fits. For a hard bound, run the command under a memory
limit of the system, such as ``systemd-run --user --scope -p MemoryMax=24G``: the limit
counts the files the steps have just written too, so it is reached without harm.

The decision table keeps the unit roles of the definition of the inputs and answers the
policy's samples take their vector from (``--inputs``, `reason8.context.inputs_and_answers`),
and adds those the whole games need: the samples read the definition's columns from it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl

from reason8.analysis import army as army_analysis
from reason8.army import samples as army_samples
from reason8.context import army, inputs_and_answers, policy
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import MARKER, check_chunk, complete, fingerprint, finish, stale
from reason8.context.sample import description_path, sample_file
from reason8.game.maps import map_list_path
from reason8.game.metal_spots import archive_name
from reason8.game.package import game_packages, read_package
from reason8.game.unitdefs import UNITS_PREFIX
from reason8.headless import tables as state_tables
from reason8.openings import clean
from reason8.openings import dataset as openings
from reason8.paths import data_dir, partition
from reason8.policy import samples as policy_samples
from reason8.replays import tables as replay_tables

#: The most memory a worker of each step took on whole games, in GB, with the default
#: chunk sizes (docs/research/tables-of-format-8.md): measured on 60 games, for the policy
#: table on the heaviest chunks of the 2,986 games but one, for the army samples on their
#: chunks with the most moments and the most builder orders, and for the policy samples on
#: a chunk of 25 training games.
PEAK_GB = {
    "decisions": 3.5,
    "policy": 4.5,
    "policy samples": 3.7,
    "army": 1.2,
    "army samples": 2.5,
}
#: What the one heaviest chunk of a step took, where it is far above `PEAK_GB`: the policy
#: table's memory grows with a chunk's rows, and one chunk of 10 games of the 2,986 has
#: 1.34 million rows where the next has 0.6 million and the median 0.25 million.
LARGEST_GB = {"policy": 14.0}


def workers_for(step: str, memory_gb: float, most: int) -> int:
    """The processes of `step` that fit in `memory_gb`, at least one and at most `most`:
    each with the step's usual peak, and one of them with its heaviest chunk."""
    peak = PEAK_GB[step]
    spare = LARGEST_GB.get(step, peak) - peak
    return max(1, min(most, math.floor((memory_gb - spare) / peak)))


def names(suffix: str) -> dict[str, Path]:
    """Where each step writes, with `suffix` after every name (e.g. ``-sample``)."""
    return {
        "decisions": decision_table.dataset_dir(decision_table.NAME + suffix),
        "policy": policy.dataset_dir(policy.NAME + suffix),
        "policy samples": policy_samples.cache_dir(policy_samples.NAME + suffix),
        "army": army.dataset_dir(army.NAME + suffix),
        "army samples": army_samples.cache_dir(army_samples.NAME + suffix),
    }


def rebuild_policy(args: argparse.Namespace, log) -> None:
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    found = names(args.suffix)
    decisions, tables, cache = found["decisions"], found["policy"], found["policy samples"]
    sample = pl.read_parquet(args.sample)
    if args.numbering_from is not None and not (args.numbering_from / "manifest.json").is_file():
        # before any record is written: an unfinished record of a missing numbering would
        # refuse the retry once the folder is found
        raise FileNotFoundError(
            f"--numbering-from {args.numbering_from}: no manifest.json of an earlier sample "
            "folder there"
        )
    inputs = decision_inputs(args, sample)
    if complete(decisions, inputs, table=True):
        log(f"{decisions} is complete")
    else:
        workers = workers_for("decisions", args.memory, args.workers)
        log(f"building {decisions} with {workers} processes")
        decision_table.build_table(
            decisions,
            sample,
            source=openings.dataset_dir(),
            states=args.state_dir,
            sample_path=args.sample,
            keep_roles=inputs_and_answers.load(args.inputs).roles,
            roles_of_earlier=earlier_inputs(args.numbering_from).get("roles"),
            games_per_chunk=decision_table.GAMES_PER_CHUNK,
            workers=workers,
            log=log,
        )
        finish(decisions, decision_inputs(args, sample))
    inputs = policy_inputs(decisions, args.state_dir, sample, args.numbering_from)
    if complete(tables, inputs, table=True):
        log(f"{tables} is complete")
    else:
        for chunk in tables.with_name(tables.name + ".building").glob("parts/part-*"):
            if not chunk.name.endswith(".tmp"):
                check_chunk(chunk)
        workers = workers_for("policy", args.memory, args.workers)
        log(f"building {tables} with {workers} processes")
        policy.build_policy_table(
            tables,
            decisions=decisions,
            source=openings.dataset_dir(),
            states=args.state_dir,
            tables=replay_tables.tables_dir(),
            content=data_dir() / "bar",
            workers=workers,
            log=log,
            **numbering_first(args.numbering_from),
        )
        finish(tables, policy_inputs(decisions, args.state_dir, sample, args.numbering_from))
    inputs = policy_sample_inputs(tables, args.state_dir)
    steps = data_dir() / "scratch" / f"{cache.name}-steps"
    if complete(cache, inputs, table=False):
        policy_samples.check_player_selection(tables, cache)
        log(f"{cache} is complete")
    else:
        _check_samples(cache)
        workers = workers_for("policy samples", args.memory, args.workers)
        log(f"writing {cache} with {workers} processes (steps in {steps})")
        policy_samples.prepare(
            decisions,
            tables,
            args.inputs,
            cache,
            workers,
            steps_dir=steps,
            verified_chunks=True,
            log=log,
            states=args.state_dir,
            numbered_as=args.numbering_from,
        )
        finish(cache, policy_sample_inputs(tables, args.state_dir))


def rebuild_army(args: argparse.Namespace, log) -> None:
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    found = names(args.suffix)
    decisions, tables = found["decisions"], found["policy"]
    out, cache = found["army"], found["army samples"]
    classes = army_analysis.prepare_classes(data_dir(), tables)
    inputs = army_inputs(tables, classes)
    if complete(out, inputs, table=True):
        log(f"{out} is complete")
    else:
        for chunk in out.with_name(out.name + ".building").glob("parts/*"):
            if chunk.name.endswith(".tmp"):
                continue
            check_chunk(chunk)
            failed = chunk / "failed.json"
            if not failed.is_file() or json.loads(failed.read_text()) != []:
                raise stale(chunk, "incomplete army chunk")
            for path in chunk.glob("*.parquet"):
                pl.read_parquet_schema(path)
        workers = workers_for("army", args.memory, args.workers)
        log(f"building {out} with {workers} processes")
        army.build(out, data=data_dir(), policy_dir=tables, workers=workers, log=log)
        finish(out, army_inputs(tables, classes))
    inputs = sample_inputs("army samples", out)
    if complete(cache, inputs, table=False):
        log(f"{cache} is complete")
    else:
        _check_samples(cache)
        workers = workers_for("army samples", args.memory, args.workers)
        log(f"writing {cache} with {workers} processes")
        army_samples.prepare(out, decisions, cache, workers, log=log)
        finish(cache, sample_inputs("army samples", out))


def _check_samples(cache: Path) -> None:
    for chunk in cache.glob("*/part-*"):
        if not chunk.name.endswith(policy_samples.WRITING):
            check_chunk(chunk)


def decision_inputs(args: argparse.Namespace, sample: pl.DataFrame) -> dict[str, str]:
    root = Path(__file__).parents[2]
    source = openings.dataset_dir()
    content = data_dir() / "bar"
    replays = sample["replay_file_name"].str.strip_suffix(".sdfz")
    days = {partition(name) for name in replays}
    return {
        "code": _code("decisions"),
        "dependencies": fingerprint([root / "uv.lock"], contents=True, base=root),
        "sample": fingerprint([args.sample, description_path(args.sample)], contents=True),
        "definition": fingerprint(
            [args.inputs or inputs_and_answers.default_path()], contents=True
        ),
        "openings": fingerprint(
            [
                source / "manifest.json",
                *(source / f"{split}.parquet" for split, _ in openings.SPLITS),
            ]
        ),
        "state": _state(args.state_dir, replays, ("game", "events", "resources")),
        "replays": fingerprint(
            path for day in days for path in (replay_tables.tables_dir() / day).glob("*.parquet")
        ),
        "maps": fingerprint([map_list_path()], contents=True),
        "packages": _unit_files(content, decision_table.game_states(args.state_dir, replays)),
        **numbering_record(args.numbering_from),
    }


def _unit_files(content: Path, states: pl.DataFrame) -> str:
    packages = game_packages(content, set(states["game"].drop_nulls()))
    digest = hashlib.sha256()
    for game, package in sorted(packages.items()):
        files = read_package(content, package, UNITS_PREFIX)
        for name, contents in sorted(files.items()):
            if name.lower().endswith(".lua"):
                digest.update(json.dumps([game, name]).encode())
                digest.update(hashlib.sha256(contents).digest())
    return digest.hexdigest()


def earlier_inputs(earlier: Path | None) -> dict[str, Any]:
    """The inputs of the samples in the folder `earlier`, which a later build numbers its
    own as; none without it."""
    if earlier is None:
        return {}
    return json.loads((earlier / "manifest.json").read_text())["inputs"]


def numbering_record(earlier: Path | None) -> dict[str, str]:
    """What a build numbered as the sample folder `earlier` records of it, so that a
    resumed build notices another one; nothing for a build without one, whose records stay
    as they were."""
    if earlier is None:
        return {}
    return {"numbering": fingerprint([earlier / "manifest.json"], contents=True)}


def numbering_first(earlier: Path | None) -> dict[str, list[str]]:
    """What the policy table numbers first to number its samples as those of the sample
    folder `earlier`."""
    inputs = earlier_inputs(earlier)
    if not inputs:
        return {}
    return {"unit_types_first": inputs["unit_types"], "extractors_first": inputs["extractors"]}


def policy_inputs(
    decisions: Path, states: Path, sample: pl.DataFrame, numbering_from: Path | None = None
) -> dict[str, str]:
    return {
        "code": _code("policy"),
        "decisions": fingerprint([decisions / MARKER], contents=True),
        "state": _state(
            states,
            sample["replay_file_name"].str.strip_suffix(".sdfz"),
            (
                "features",
                "units",
                "positions",
                "reclaim",
                "visibility",
                "work",
                "health",
                "coverage",
            ),
        ),
        "maps": fingerprint(
            data_dir() / "bar" / "maps" / archive_name(name) for name in set(sample["map"])
        ),
        **numbering_record(numbering_from),
    }


def army_inputs(tables: Path, classes: Path) -> dict[str, str]:
    games = pl.read_parquet(tables / "games.parquet", columns=["replay"])
    return {
        "code": _code("army"),
        "classes": fingerprint([classes], contents=True),
        "policy": fingerprint([tables / MARKER], contents=True),
        "games": fingerprint([clean.dataset_dir() / clean.GAMES_FILE], contents=True),
        "state": _state(
            decision_table.state_dir(),
            games["replay"],
            ("hits", "events", "damage", "visibility", *army.OUTCOME_TABLES),
        ),
    }


def policy_sample_inputs(tables: Path, states: Path) -> dict[str, str]:
    """`sample_inputs` of the policy samples, with the state tables they read first: the
    builders' queues for their idle stretches and the hits for what killed a unit."""
    games = pl.read_parquet(tables / "games.parquet", columns=["replay"])
    return {
        **sample_inputs("policy samples", tables),
        "state": _state(states, games["replay"], ("queues", "hits")),
    }


def sample_inputs(step: str, table: Path) -> dict[str, str]:
    files = [clean.dataset_dir() / clean.GAMES_FILE]
    if step == "policy samples":
        files.append(clean.dataset_dir() / clean.PLAYERS_FILE)
    return {
        "code": _code(step),
        "table": fingerprint([table / MARKER], contents=True),
        "selection": fingerprint(files, contents=True),
    }


def _state(directory: Path, replays: pl.Series, tables: tuple[str, ...]) -> str:
    return fingerprint(
        state_tables.table_path(decision_table.state_stem(directory, name), table)
        for name in replays
        for table in tables
    )


# A change to one sample writer need not invalidate hours of table joins. Each
# step inherits the earlier steps' code and data through their completion records.
_CODE = {
    "decisions": (
        "context/rebuild.py",
        "context/rebuild_cache.py",
        "context/table.py",
        "context/sample.py",
        "context/inputs_and_answers.py",
        "context/builders.py",
        "game/maps.py",
        "game/positions.py",
        "game/package.py",
        "game/unitdefs.py",
        "game/versions.py",
        "headless/state.py",
        "headless/tables.py",
        "openings/dataset.py",
        "openings/extract.py",
        "paths.py",
        "replays/replay.py",
        "replays/tables.py",
    ),
    "policy": (
        "context/policy.py",
        "context/entities.py",
        "context/strategy.py",
        "game/metal_spots.py",
    ),
    "policy samples": (
        "policy/samples.py",
        "policy/sample_scalars_sql.py",
        "policy/memory_views_sql.py",
        "policy/sql/*.sql",
        "analysis/unit_classes.py",
        "context/army_loader.py",
        "context/army_views_sql.py",
        "context/sql/army_views/*.sql",
        "context/builder_measure.py",
        "context/measure.py",
        "context/factory_state.py",
        "context/global_awareness.py",
        "context/policy_loader.py",
        "context/team_views_sql.py",
        "context/views_sql.py",
        "context/sql/shared/*.sql",
        "context/sql/team_views/*.sql",
        "models/ngram.py",
        "openings/clean.py",
    ),
    "army": (
        "context/army.py",
        "analysis/army.py",
        "analysis/threat_outcomes.py",
        "analysis/player_objectives.py",
        "analysis/unit_classes.py",
        "evaluation/breakdown.py",
        "openings/clean.py",
    ),
    "army samples": (
        "army/samples.py",
        "army/sample_entities.py",
        "army/sql/sample_entities/*.sql",
        "context/army_loader.py",
        "context/army_views_sql.py",
        "context/policy_loader.py",
        "context/views_sql.py",
        "context/sql/shared/*.sql",
        "context/sql/army_views/*.sql",
        "policy/samples.py",
    ),
}


def _code(step: str) -> str:
    root = Path(__file__).parents[1]
    return fingerprint(
        (path for pattern in _CODE[step] for path in root.glob(pattern)), contents=True, base=root
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--only",
        choices=("policy",),
        help="stop after the policy's samples, before the army table and its samples",
    )
    parser.add_argument(
        "--memory", type=float, default=16, help="GB the steps' processes may take (default 16)"
    )
    parser.add_argument("--workers", type=int, default=8, help="the most processes of a step")
    parser.add_argument("--sample", type=Path, default=sample_file(), help="the games")
    parser.add_argument("--state-dir", type=Path, default=decision_table.state_dir())
    parser.add_argument(
        "--inputs",
        type=Path,
        default=None,
        help="the definition of the inputs and answers the models share "
        f"(default: <models>/{inputs_and_answers.RELATIVE_PATH})",
    )
    parser.add_argument(
        "--suffix", default="", help="added to every output's name, e.g. -sample for a trial"
    )
    parser.add_argument(
        "--numbering-from",
        type=Path,
        default=None,
        help="an earlier folder of policy samples: number the new ones as its samples, so "
        "that training reads both as one set (for games re-simulated after it was built)",
    )


def run(args: argparse.Namespace) -> int:
    started = time.monotonic()

    def log(message: str) -> None:
        print(f"[{time.monotonic() - started:7.0f} s] {message}", file=sys.stderr, flush=True)

    rebuild_policy(args, log)
    if args.only != "policy":
        rebuild_army(args, log)
    log("done")
    return 0
