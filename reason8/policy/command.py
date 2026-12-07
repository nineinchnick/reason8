"""Prepare the samples of, train and score the neural policy of ADR 0006.

Usage::

    uv run reason8 policy prepare                 # tables -> data/cache/policy_samples_v6/
    uv run reason8 policy factory-queue           # policy_samples_v4 -> policy_samples_v6
    uv run reason8 policy train                   # policy_samples_v6 -> neural_policy_v2.pt
    uv run reason8 policy train --no-entities --name neural_policy_v2_no_entities
    uv run reason8 policy score data/models/neural_policy_v2.pt ... --split validation
    uv run reason8 policy export data/models/neural_policy_v2_no_strategy.pt
    uv run reason8 policy vectors                 # tests/models/policy_vectors.json
    uv run reason8 policy vectors --model data/models/neural_policy_v2_no_strategy.pt
    uv run reason8 policy rollout data/models/neural_policy_v2_no_strategy.pt
    uv run reason8 policy draws data/models/neural_policy_v2_no_strategy.pt

`prepare` turns every decision step of the decision table (``context_v4``) and the policy
table (``policy_v2``) into fixed-size arrays (`reason8.policy.samples`), with the inputs
of the inputs and answers the models share (`reason8.context.inputs_and_answers`), and
the build progress of structures from the state tables, and how many units each factory
order queued and whether repeat was on from the replay tables
(`reason8.policy.factory_queue`). `factory-queue` makes the same samples from
``policy_samples_v4``, which lacks only the factory orders' targets, by linking its arrays
and adding those (`reason8.policy.factory_queue_cache`). `train`
fits the network
(`reason8.policy.network`) by imitation on the training split and keeps the weights at
the end of its schedule (`reason8.policy.training`). `score` scores model files on a
split with the protocol of ADR 0016 against the first of them and the nearest-candidate
baselines
(`reason8.policy.scoring`). `export` writes a model file to the file the bot's library
reads, `vectors` the test vectors the library is checked with (`reason8.policy.export`).
`rollout` decides the batches of held-out steps as the library does, from the policy's own
earlier orders, and sets them beside the players' (`reason8.policy.rollout`). `draws` sets
rules for which answers the library draws among beside each other on the steps of the first
minutes, against what players did (`reason8.policy.draws`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from reason8.context import inputs_and_answers
from reason8.context.policy import dataset_dir as policy_dir
from reason8.context.table import dataset_dir
from reason8.models.ngram import models_dir
from reason8.policy import samples

NAME = "neural_policy_v2"
INPUTS_HELP = (
    "the definition of the inputs and answers the models share "
    f"(default: <models>/{inputs_and_answers.RELATIVE_PATH})"
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="action", required=True)
    preparer = commands.add_parser("prepare", help="write the samples the policy learns from")
    preparer.add_argument("--table", type=Path, default=dataset_dir())
    preparer.add_argument("--policy-table", type=Path, default=policy_dir())
    preparer.add_argument("--inputs", type=Path, default=None, help=INPUTS_HELP)
    preparer.add_argument("--out", type=Path, default=samples.cache_dir())
    preparer.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="the state tables the policy table was built from, for the build progress of "
        "structures (default: <data dir>/state-v8)",
    )
    preparer.add_argument(
        "--replay-tables",
        type=Path,
        default=None,
        help="the replay tables, for the factories' repeat commands (default: <data dir>/tables)",
    )
    preparer.add_argument("--workers", type=int, default=6)
    preparer.add_argument("--games-per-chunk", type=int, default=samples.GAMES_PER_CHUNK)
    preparer.add_argument(
        "--steps", type=Path, default=None, help="resume a run from its steps directory"
    )
    preparer.add_argument(
        "--late-share",
        type=float,
        default=samples.LATE_SHARE,
        help="the share of the training steps after 20:00 kept "
        f"(default: {samples.LATE_SHARE}; 1 keeps all)",
    )
    preparer.add_argument(
        "--sql-threads",
        type=int,
        default=samples.SQL_THREADS,
        help="DuckDB's threads in each worker, for what the teams had at the steps",
    )
    preparer.add_argument(
        "--sql-memory", default=samples.SQL_MEMORY, help="DuckDB's memory in each worker"
    )

    queue = commands.add_parser(
        "factory-queue", help="add the factory orders' targets to samples written without them"
    )
    queue.add_argument("--source", type=Path, default=samples.cache_dir("policy_samples_v4"))
    queue.add_argument("--out", type=Path, default=samples.cache_dir())
    queue.add_argument("--policy-table", type=Path, default=policy_dir())
    queue.add_argument("--replay-tables", type=Path, default=None)
    queue.add_argument("--workers", type=int, default=3)
    queue.add_argument(
        "--split", action="append", choices=["train", "validation", "test"], default=None
    )
    queue.add_argument(
        "--chunks", type=int, default=None, help="only this many chunks of each split (a test)"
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
    trainer.add_argument(
        "--width", type=float, default=None, help="every hidden size of the network, times this"
    )
    trainer.add_argument("--seed", type=int, default=None)

    scorer = commands.add_parser("score", help="score policy files on held-out games")
    scorer.add_argument("models", type=Path, nargs="+")
    scorer.add_argument("--samples", type=Path, default=samples.cache_dir())
    scorer.add_argument("--split", default="validation", choices=["validation", "test"])
    scorer.add_argument("--rounds", type=int, default=1000)
    scorer.add_argument("--out", type=Path, default=None)

    exporter = commands.add_parser("export", help="write a policy for the bot's library")
    exporter.add_argument("model", type=Path)
    exporter.add_argument("--samples", type=Path, default=samples.cache_dir())
    exporter.add_argument("--inputs", type=Path, default=None, help=INPUTS_HELP)
    exporter.add_argument("--out", type=Path, default=None, help="default: next to the model")

    vectors = commands.add_parser("vectors", help="write test vectors for the library")
    vectors.add_argument(
        "--model", type=Path, default=None, help="a trained policy (default: a small random one)"
    )
    vectors.add_argument("--samples", type=Path, default=samples.cache_dir())
    vectors.add_argument("--inputs", type=Path, default=None, help=INPUTS_HELP)
    vectors.add_argument("--out", type=Path, default=None)
    vectors.add_argument("--decisions", type=int, default=None)

    roller = commands.add_parser("rollout", help="batches from the policy's own orders")
    roller.add_argument("model", type=Path)
    roller.add_argument("--samples", type=Path, default=samples.cache_dir())
    roller.add_argument("--split", default="validation", choices=["validation", "test"])
    roller.add_argument("--parts", type=int, default=4, help="chunks of the split")
    roller.add_argument("--steps", type=int, default=60000)
    roller.add_argument("--seed", type=int, default=0)
    roller.add_argument("--out", type=Path, default=None)

    drawer = commands.add_parser("draws", help="rules of the draw in the opening")
    drawer.add_argument("model", type=Path)
    drawer.add_argument("--samples", type=Path, default=samples.cache_dir())
    drawer.add_argument("--split", default="validation", choices=["validation", "test"])
    drawer.add_argument("--minutes", type=float, default=8.0)
    drawer.add_argument("--out", type=Path, default=None)


def run(args: argparse.Namespace) -> int:
    if args.action == "prepare":
        manifest = samples.prepare(
            args.table,
            args.policy_table,
            args.inputs,
            args.out,
            args.workers,
            args.games_per_chunk,
            args.steps,
            args.late_share,
            sql_threads=args.sql_threads,
            sql_memory=args.sql_memory,
            states=args.state_dir,
            replay_dir=args.replay_tables,
        )
        print(f"{args.out}: {manifest['samples']}, {manifest['seconds']:.0f} s")
        return 0
    if args.action == "factory-queue":
        from reason8.policy import factory_queue_cache

        found = factory_queue_cache.add_targets(
            args.source,
            args.out,
            args.policy_table,
            args.replay_tables,
            args.workers,
            tuple(args.split or ("train", "validation", "test")),
            args.chunks,
        )
        print(f"{args.out}: {found['samples']}, {found['seconds']:.0f} s")
        return 0
    if args.action == "train":
        from reason8.policy import training

        config = training.Config(name=args.name)
        for option, field in (
            ("epochs", "epochs"),
            ("batch", "batch"),
            ("learning_rate", "learning_rate"),
            ("training_games", "training_games"),
            ("width", "width"),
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
    if args.action in ("rollout", "draws"):
        import json

        if args.action == "rollout":
            from reason8.policy import rollout

            found = rollout.run(
                args.model, args.samples, args.split, args.parts, args.steps, args.seed
            )
        else:
            from reason8.policy import draws

            found = draws.run(args.model, args.samples, args.split, args.minutes)
        text = json.dumps(found, indent=1)
        print(text)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text + "\n")
        return 0
    if args.action in ("export", "vectors"):
        import json

        from reason8.policy import export

        if args.action == "export":
            out = args.out or args.model.with_suffix(export.SUFFIX)
            print(json.dumps(export.export(args.model, args.samples, out, args.inputs), indent=1))
            return 0
        if args.model is None:
            out = args.out or export.VECTORS
        else:
            out = args.out or args.model.with_suffix(".vectors.json")
        found = export.write_vectors(out, args.model, args.samples, args.inputs, args.decisions)
        print(json.dumps(found, indent=1))
        return 0 if export.check_vectors(out) else 1
    from reason8.policy import scoring

    text = scoring.score(args.samples, args.models, args.split, args.rounds)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0
