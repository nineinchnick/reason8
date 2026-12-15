"""Rebuild the tables and sample caches from the re-simulated games with one command.

Usage::

    uv run reason8 context rebuild            # all five steps, in order
    uv run reason8 context rebuild --only policy   # stop before the army's steps
    uv run reason8 context rebuild --memory 24 --workers 8
    uv run reason8 context rebuild --sample games.parquet --suffix=-sample   # a trial

The steps, each built from the ones before: the decision table (`reason8.context.table`,
context_v4), the policy table (`reason8.context.policy`, policy_v2), the neural policy's
samples (`reason8.policy.samples`), the army table (`reason8.context.army`, army_v5) and
the army model's samples (`reason8.army.samples`). The rebuild skips steps with a complete
manifest. Before skipping the policy samples it also checks the player selection.
Each step keeps the chunks it wrote so a stopped rebuild can resume. After a change to
the army table alone, remove its outputs and the same command builds only them.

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
import math
import os
import sys
import time
from pathlib import Path

import polars as pl

from reason8.army import samples as army_samples
from reason8.context import army, inputs_and_answers, policy
from reason8.context import table as decision_table
from reason8.context.sample import sample_file
from reason8.openings import dataset as openings
from reason8.paths import data_dir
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


def complete(directory: Path) -> bool:
    return (directory / "manifest.json").is_file()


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
    if complete(decisions):
        log(f"{decisions} is complete")
    else:
        workers = workers_for("decisions", args.memory, args.workers)
        log(f"building {decisions} with {workers} processes")
        decision_table.build_table(
            decisions,
            pl.read_parquet(args.sample),
            source=openings.dataset_dir(),
            states=args.state_dir,
            sample_path=args.sample,
            keep_roles=inputs_and_answers.load(args.inputs).roles,
            games_per_chunk=decision_table.GAMES_PER_CHUNK,
            workers=workers,
            log=log,
        )
    if complete(tables):
        log(f"{tables} is complete")
    else:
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
        )
    if complete(cache):
        policy_samples.check_player_selection(tables, cache)
        log(f"{cache} is complete")
    else:
        workers = workers_for("policy samples", args.memory, args.workers)
        steps = data_dir() / "scratch" / f"{cache.name}-steps"
        log(f"writing {cache} with {workers} processes (steps in {steps})")
        policy_samples.prepare(
            decisions,
            tables,
            args.inputs,
            cache,
            workers,
            steps_dir=steps,
            log=log,
            states=args.state_dir,
        )


def rebuild_army(args: argparse.Namespace, log) -> None:
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    found = names(args.suffix)
    decisions, tables = found["decisions"], found["policy"]
    out, cache = found["army"], found["army samples"]
    if complete(out):
        log(f"{out} is complete")
    else:
        workers = workers_for("army", args.memory, args.workers)
        log(f"building {out} with {workers} processes")
        army.build(out, data=data_dir(), policy_dir=tables, workers=workers, log=log)
    if complete(cache):
        log(f"{cache} is complete")
    else:
        workers = workers_for("army samples", args.memory, args.workers)
        log(f"writing {cache} with {workers} processes")
        army_samples.prepare(out, decisions, cache, workers, log=log)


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


def run(args: argparse.Namespace) -> int:
    started = time.monotonic()

    def log(message: str) -> None:
        print(f"[{time.monotonic() - started:7.0f} s] {message}", file=sys.stderr, flush=True)

    rebuild_policy(args, log)
    if args.only != "policy":
        rebuild_army(args, log)
    log("done")
    return 0
