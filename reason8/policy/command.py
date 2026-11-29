"""Prepare the samples of the neural policy of ADR 0006.

Usage::

    uv run reason8 policy prepare                 # tables -> data/cache/policy_samples_v1/

`prepare` turns every decision step of the decision table (``context_v3``) and the policy
table (``policy_v1``) into fixed-size arrays (`reason8.policy.samples`), with the inputs
of the trees' file, and scores the trees on the held-out steps.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from reason8.context.policy import dataset_dir as policy_dir
from reason8.context.table import dataset_dir
from reason8.models.ngram import models_dir
from reason8.policy import samples

TREES = Path("whole_game") / "builder_v2.json"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="action", required=True)
    preparer = commands.add_parser("prepare", help="write the samples the policy learns from")
    preparer.add_argument("--table", type=Path, default=dataset_dir())
    preparer.add_argument("--policy-table", type=Path, default=policy_dir())
    preparer.add_argument("--trees", type=Path, default=models_dir() / TREES)
    preparer.add_argument("--out", type=Path, default=samples.cache_dir())
    preparer.add_argument("--workers", type=int, default=6)
    preparer.add_argument("--games-per-chunk", type=int, default=samples.GAMES_PER_CHUNK)
    preparer.add_argument(
        "--steps", type=Path, default=None, help="resume a run from its steps directory"
    )


def run(args: argparse.Namespace) -> int:
    if args.action == "prepare":
        manifest = samples.prepare(
            args.table,
            args.policy_table,
            args.trees,
            args.out,
            args.workers,
            args.games_per_chunk,
            args.steps,
        )
        print(f"{args.out}: {manifest['samples']}, {manifest['seconds']:.0f} s")
        return 0
    return 2
