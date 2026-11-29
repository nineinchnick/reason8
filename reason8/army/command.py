"""Prepare the samples of, train and score the army model of ADR 0017.

Usage::

    uv run reason8 army prepare                  # -> data/cache/army_samples_v1/

`prepare` turns every decision point of the army table into fixed-size arrays
(`reason8.army.samples`), with the team's vector from the decision table; a stopped run
goes on where it stopped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from reason8.army import samples
from reason8.context import army
from reason8.context.table import dataset_dir as decision_table_dir


def add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="action", required=True)
    preparer = commands.add_parser("prepare", help="write the samples the army model learns from")
    preparer.add_argument("--table", type=Path, default=army.dataset_dir())
    preparer.add_argument("--decision-table", type=Path, default=decision_table_dir())
    preparer.add_argument("--out", type=Path, default=samples.cache_dir())
    preparer.add_argument("--workers", type=int, default=samples.WORKERS)
    preparer.add_argument("--games-per-chunk", type=int, default=samples.GAMES_PER_CHUNK)
    preparer.add_argument("--split", action="append", choices=samples.SPLITS, default=None)


def run(args: argparse.Namespace) -> int:
    if args.action == "prepare":
        manifest = samples.prepare(
            args.table,
            args.decision_table,
            args.out,
            args.workers,
            args.games_per_chunk,
            tuple(args.split or samples.SPLITS),
        )
        print(f"{args.out}: {manifest['samples']}, {manifest['seconds']:.0f} s")
        return 0
    raise ValueError(args.action)
