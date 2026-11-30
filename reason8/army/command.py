"""Prepare the samples of, train and score the army model of ADR 0017.

Usage::

    uv run reason8 army prepare                  # -> data/cache/army_samples_v1/
    uv run reason8 army train                    # -> data/models/army_v1.pt
    uv run reason8 army train --without enemies --name army_v1_no_enemies
    uv run reason8 army train --epochs 16 --patience 4 --name army_v1_converged
    uv run reason8 army score data/models/army_v1.pt ... --split validation
    uv run reason8 army rollout data/models/army_v1.pt --threshold 0.29 --tune-chunk 2
    uv run reason8 army export data/models/army_v1_converged.pt   # -> .r8army next to it
    uv run reason8 army vectors                  # tests/models/army_vectors.json
    uv run reason8 army vectors --model data/models/army_v1_converged.pt
    uv run reason8 army reactions                # -> ai/Reason8/army_reactions.json

`prepare` turns every decision point of the army table into fixed-size arrays
(`reason8.army.samples`), with the team's vector from the decision table; a stopped run
goes on where it stopped. `train` fits the network (`reason8.army.network`) by imitation
on the training split (`reason8.army.training`), optionally without some inputs or
stopping early. `score` scores model files on a split with the protocol of ADR 0016, on
the rows and with the measures of the rules in docs/research/army-baselines.md, and
several models against the first (`reason8.army.scoring`). `rollout` decides held-out
threats from start to end, feeding the model its own earlier orders, with the answer
drawn, the most likely, or a send above thresholds (given, or tuned to the players' rate
on a chunk apart), and sets how often and how soon it sends and pulls back beside the
players (`reason8.army.rollout`). `export` writes a model to the file the bot's library
reads, `vectors` the test vectors the library is checked with (`reason8.army.export`), and
`reactions` the players' times to their first answer to a threat, which the bot draws its
reaction delay from (`reason8.army.reactions`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from reason8.army import samples
from reason8.context import army
from reason8.context.table import dataset_dir as decision_table_dir
from reason8.models.ngram import models_dir

NAME = "army_v1"
#: The trees' file whose skill quantiles the army model's file records: the model shares
#: the builders' team vector.
TREES = "whole_game/builder_v2.json"
#: What a model can be trained without: groups of entities, and the threat's events and
#: the enemy seen near it among the threat's features (`network.THREAT_EVENTS`).
LEAVE_OUT = ("enemies", "remembered", "hurt", "threat_events")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="action", required=True)
    preparer = commands.add_parser("prepare", help="write the samples the army model learns from")
    preparer.add_argument("--table", type=Path, default=army.dataset_dir())
    preparer.add_argument("--decision-table", type=Path, default=decision_table_dir())
    preparer.add_argument("--out", type=Path, default=samples.cache_dir())
    preparer.add_argument("--workers", type=int, default=samples.WORKERS)
    preparer.add_argument("--games-per-chunk", type=int, default=samples.GAMES_PER_CHUNK)
    preparer.add_argument("--split", action="append", choices=samples.SPLITS, default=None)

    trainer = commands.add_parser("train", help="train the army model by imitation")
    trainer.add_argument("--samples", type=Path, default=samples.cache_dir())
    trainer.add_argument("--out", type=Path, default=models_dir())
    trainer.add_argument("--name", default=NAME)
    trainer.add_argument("--epochs", type=float, default=None)
    trainer.add_argument("--batch", type=int, default=None)
    trainer.add_argument("--learning-rate", type=float, default=None)
    trainer.add_argument("--training-games", type=int, default=None)
    trainer.add_argument("--without", action="append", choices=LEAVE_OUT, default=[])
    trainer.add_argument("--seed", type=int, default=None)
    trainer.add_argument(
        "--patience",
        type=int,
        default=None,
        help="stop after this many evaluations without a lower answer loss; keep the best",
    )
    trainer.add_argument("--validation-parts", type=int, default=None)

    scorer = commands.add_parser("score", help="score army models on held-out games")
    scorer.add_argument("models", type=Path, nargs="+")
    scorer.add_argument("--samples", type=Path, default=samples.cache_dir())
    scorer.add_argument("--table", type=Path, default=army.dataset_dir())
    scorer.add_argument("--split", default="validation", choices=["validation", "test"])
    scorer.add_argument("--rounds", type=int, default=1000)
    scorer.add_argument("--send-threshold", type=float, default=None)
    scorer.add_argument("--pull-back-threshold", type=float, default=None)
    scorer.add_argument("--out", type=Path, default=None)

    roller = commands.add_parser("rollout", help="decide held-out threats from the model's orders")
    roller.add_argument("model", type=Path)
    roller.add_argument("--table", type=Path, default=army.dataset_dir())
    roller.add_argument("--samples", type=Path, default=samples.cache_dir())
    roller.add_argument("--split", default="validation", choices=["validation", "test"])
    roller.add_argument("--games", type=int, default=50)
    roller.add_argument("--seed", type=int, default=0)
    roller.add_argument(
        "--threshold",
        type=float,
        action="append",
        default=[],
        help="also decide a send whenever its probability passes this",
    )
    roller.add_argument(
        "--tune-chunk",
        type=int,
        default=None,
        help="also roll out the threshold that sends as often as players, tuned on this chunk",
    )
    roller.add_argument("--tune-games", type=int, default=10)
    roller.add_argument(
        "--against",
        type=Path,
        default=None,
        help="the threats of another model's rollout (.threats.parquet) to compare with",
    )
    roller.add_argument("--out", type=Path, default=None)

    exporter = commands.add_parser("export", help="write an army model for the bot's library")
    exporter.add_argument("model", type=Path)
    exporter.add_argument("--samples", type=Path, default=samples.cache_dir())
    exporter.add_argument("--trees", type=Path, default=models_dir() / TREES)
    exporter.add_argument("--out", type=Path, default=None, help="default: next to the model")

    vectors = commands.add_parser("vectors", help="write test vectors for the library")
    vectors.add_argument("--model", type=Path, default=None, help="default: a small random network")
    vectors.add_argument("--samples", type=Path, default=samples.cache_dir())
    vectors.add_argument("--trees", type=Path, default=models_dir() / TREES)
    vectors.add_argument("--out", type=Path, default=None)
    vectors.add_argument("--decisions", type=int, default=None)

    reacter = commands.add_parser(
        "reactions", help="players' times to their first answer to a threat, for the bot"
    )
    reacter.add_argument("--table", type=Path, default=army.dataset_dir())
    reacter.add_argument("--out", type=Path, default=None)


def _write(text: str, out: Path | None) -> None:
    print(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")


def run(args: argparse.Namespace) -> int:
    if args.action in ("export", "vectors"):
        from reason8.army import export

        if args.action == "export":
            out = args.out or args.model.with_suffix(export.SUFFIX)
            print(json.dumps(export.export(args.model, args.samples, args.trees, out), indent=1))
            return 0
        if args.model is None:
            out = args.out or export.VECTORS
        else:
            out = args.out or args.model.with_suffix(".vectors.json")
        found = export.write_vectors(out, args.model, args.samples, args.trees, args.decisions)
        print(json.dumps(found, indent=1))
        return 0 if export.check_vectors(out) else 1
    if args.action == "reactions":
        from reason8.army import reactions

        out = args.out or reactions.default_path()
        print(json.dumps(reactions.write(args.table, out), indent=1))
        return 0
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
    if args.action == "train":
        from reason8.army import training

        config = training.Config(name=args.name)
        for option in (
            "epochs",
            "batch",
            "learning_rate",
            "training_games",
            "seed",
            "patience",
            "validation_parts",
        ):
            value = getattr(args, option)
            if value is not None:
                setattr(config, option, value)
        for group in args.without:
            setattr(config, f"use_{group}", False)
        print(training.train(args.samples, args.out, config))
        return 0
    if args.action == "rollout":
        from reason8.army import rollout

        found = rollout.run(
            args.model,
            args.table,
            args.samples,
            args.split,
            args.games,
            args.seed,
            [*rollout.MODES, *args.threshold],
            args.tune_chunk,
            args.tune_games,
        )
        rolled = found.pop("threats")
        if args.out is not None:
            rollout.save_threats(rolled, args.out.with_suffix(".threats.parquet"))
        if args.against is not None:
            other = rollout.load_threats(args.against)
            found["against"] = {
                "file": args.against.name,
                **{
                    mode: rollout.paired(other[mode], threats)
                    for mode, threats in rolled.items()
                    if mode in other
                },
            }
        _write(json.dumps(found, indent=1), args.out)
        return 0
    from reason8.army import scoring

    text = scoring.score(
        args.samples,
        args.table,
        args.models,
        args.split,
        args.rounds,
        args.send_threshold,
        args.pull_back_threshold,
    )
    _write(text, args.out)
    return 0
