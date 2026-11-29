"""Prepare the samples of, train and score the neural policy of ADR 0006.

Usage::

    uv run reason8 policy prepare                 # tables -> data/cache/policy_samples_v1/
    uv run reason8 policy train                   # -> data/models/neural_policy_v1.pt
    uv run reason8 policy train --no-entities --name neural_policy_v1_no_entities
    uv run reason8 policy score data/models/neural_policy_v1.pt ... --split validation

`prepare` turns every decision step of the decision table (``context_v3``) and the policy
table (``policy_v1``) into fixed-size arrays (`reason8.policy.samples`), with the inputs
of the trees' file, and scores the trees on the held-out steps. `train` fits the network
(`reason8.policy.network`) by imitation on the training split and keeps the weights at
the end of its schedule (`reason8.policy.training`). `score` scores model files on a
split with the protocol of ADR 0016 against the trees and the nearest-candidate baselines
(`reason8.policy.scoring`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from reason8.context.policy import dataset_dir as policy_dir
from reason8.context.table import dataset_dir
from reason8.models.ngram import models_dir
from reason8.policy import samples

TREES = Path("whole_game") / "builder_v2.json"
NAME = "neural_policy_v1"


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

    trainer = commands.add_parser("train", help="train the policy by imitation")
    trainer.add_argument("--samples", type=Path, default=samples.cache_dir())
    trainer.add_argument("--out", type=Path, default=models_dir())
    trainer.add_argument("--name", default=NAME)
    trainer.add_argument("--epochs", type=float, default=None)
    trainer.add_argument("--batch", type=int, default=None)
    trainer.add_argument("--learning-rate", type=float, default=None)
    trainer.add_argument("--training-games", type=int, default=None)
    trainer.add_argument("--no-entities", action="store_true")
    trainer.add_argument("--no-strategy", action="store_true")
    trainer.add_argument("--seed", type=int, default=None)

    scorer = commands.add_parser("score", help="score policy files on held-out games")
    scorer.add_argument("models", type=Path, nargs="+")
    scorer.add_argument("--samples", type=Path, default=samples.cache_dir())
    scorer.add_argument("--split", default="validation", choices=["validation", "test"])
    scorer.add_argument("--rounds", type=int, default=1000)
    scorer.add_argument("--out", type=Path, default=None)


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
    if args.action == "train":
        from reason8.policy import training

        config = training.Config(name=args.name)
        for option, field in (
            ("epochs", "epochs"),
            ("batch", "batch"),
            ("learning_rate", "learning_rate"),
            ("training_games", "training_games"),
            ("seed", "seed"),
        ):
            value = getattr(args, option)
            if value is not None:
                setattr(config, field, value)
        config.use_entities = not args.no_entities
        config.use_strategy = not args.no_strategy
        path = training.train(args.samples, args.out, config)
        print(path)
        return 0
    from reason8.policy import scoring

    text = scoring.score(args.samples, args.models, args.split, args.rounds)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0
