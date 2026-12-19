"""Prepare the samples of, train and score the neural policy of ADR 0006.

Usage::

    uv run reason8 policy prepare                 # tables -> data/cache/policy_samples_v6/
    uv run reason8 policy train                   # -> data/models/neural_policy_v2.pt
    uv run reason8 policy train --no-entities --name neural_policy_v2_no_entities
    uv run reason8 policy score data/models/neural_policy_v2.pt ... --split validation
    uv run reason8 policy export data/models/neural_policy_v4_attention_stage2_opt1_v4.pt
    uv run reason8 policy vectors                 # tests/models/policy_vectors.json
    uv run reason8 policy vectors --attention     # tests/models/policy_attention_vectors.json
    uv run reason8 policy vectors --model data/models/neural_policy_v4_attention_stage2_opt1_v4.pt
    uv run reason8 policy rollout data/models/neural_policy_v4_attention_stage2_opt1_v4.pt
    uv run reason8 policy draws data/models/neural_policy_v4_attention_stage2_opt1_v4.pt

`prepare` turns every decision step of the decision table (``context_v4``) and the policy
table (``policy_v2``) into fixed-size arrays (`reason8.policy.samples`), with the inputs
of the inputs and answers the models share (`reason8.context.inputs_and_answers`), and
the build progress of structures from the state tables. `train`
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
from reason8.policy import looks, samples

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
    preparer.add_argument(
        "--out",
        type=Path,
        help=f"output folder (default: {samples.NAME}, {samples.LOOK_NAME} for --rows looks)",
    )
    preparer.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="the state tables the policy table was built from, for the build progress of "
        "structures (default: <data dir>/state-v8)",
    )
    preparer.add_argument(
        "--clean-games",
        type=Path,
        default=None,
        help="prepare clean players from header-valid, state-checked games "
        "(default: <data dir>/datasets/clean_games)",
    )
    preparer.add_argument(
        "--games",
        type=Path,
        default=None,
        help="a file of the match ids to prepare, one a line (default: every game)",
    )
    preparer.add_argument(
        "--rows",
        choices=samples.ROWS,
        default=samples.ALL_ROWS,
        help="every step, or only the looks at idle units, to be read beside a folder of "
        f"every step of the same games (default: {samples.ALL_ROWS})",
    )
    preparer.add_argument(
        "--keep-one-look-in",
        type=_positive_int,
        default=looks.LOOK_KEEP_ONE_IN,
        help="with --rows looks: write one look in this many, each weighing as many; 1 "
        f"writes every look, to follow stretches look by look (default: {looks.LOOK_KEEP_ONE_IN})",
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

    trainer = commands.add_parser("train", help="train the policy by imitation")
    trainer.add_argument(
        "--samples",
        type=Path,
        action="append",
        help=f"a sample folder (default {samples.NAME}); repeat it to read several as one "
        "set: games re-simulated later come as a folder of their own",
    )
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
    trainer.add_argument(
        "--entity-size", type=int, default=None, help="the size of an entity's encoding"
    )
    trainer.add_argument(
        "--attention-layers",
        type=int,
        default=None,
        help="layers of attention between the entities (default: 0, none)",
    )
    trainer.add_argument("--attention-heads", type=int, default=None)
    trainer.add_argument(
        "--attention-nearest",
        type=int,
        default=None,
        help="only this many entities, the nearest to the builder, attend (default: 0, all)",
    )
    trainer.add_argument(
        "--attention-spots",
        type=int,
        default=None,
        help="of the entities that attend, at least this many metal spots, the nearest",
    )
    trainer.add_argument(
        "--patience",
        type=int,
        default=None,
        help="stop after this many evaluations without a lower validation answer loss",
    )
    trainer.add_argument(
        "--compile",
        action="store_true",
        help="compile the network with torch.compile during training",
    )
    trainer.add_argument(
        "--loss-weighting",
        choices=("uniform", "frequency", "sqrt"),
        default=None,
        help="how to weight per-head losses (default: uniform)",
    )
    trainer.add_argument(
        "--scaled-pointers",
        action="store_true",
        help="scale pointer dot products by 1/sqrt(query_dim)",
    )
    trainer.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing model file of the same name",
    )
    trainer.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="initialise weights from an existing policy checkpoint for fine-tuning",
    )
    trainer.add_argument(
        "--kl-weight",
        type=float,
        default=None,
        help="forward KL anchor weight toward --init-from on masked answer logits (default: 0.0)",
    )
    trainer.add_argument(
        "--outcome-weights",
        action="store_true",
        help="weight training samples by position-normalised match outcomes",
    )
    trainer.add_argument(
        "--action-weights",
        action="store_true",
        help="weight training orders by action leverage (clicks, factories, defences, T2)",
    )
    trainer.add_argument(
        "--objectives-dir",
        type=Path,
        default=None,
        help="directory holding players.parquet, minutes.parquet and unit_types.parquet",
    )
    for option, hidden in (
        ("--dropout", "of the numbers into and out of the torso and of each entity"),
        ("--attention-dropout", "of what each layer of attention adds to an entity"),
        ("--entity-dropout", "of the entities, from attention and their group's summary"),
        ("--group-dropout", "of the samples, all entities of a group"),
    ):
        trainer.add_argument(
            option, type=float, default=None, help=f"share hidden in training: {hidden}"
        )
    trainer.add_argument(
        "--facing-weight",
        type=float,
        default=None,
        help="how much the facing of buildings counts in the loss (default 1)",
    )
    trainer.add_argument("--seed", type=int, default=None)
    trainer.add_argument(
        "--arm",
        choices=("shipped", "answers", "leave-apart", "new"),
        default=None,
        help="the inputs and answers of the samples to learn from: those the shipped policy "
        "had, those with the newest answers, those with 'leave it' decided apart from the "
        "order, or those and what the newest samples add (default: leave-apart, the arm of "
        f"the full training, for {samples.NAME}; everything in older samples)",
    )

    scorer = commands.add_parser("score", help="score policy files on held-out games")
    scorer.add_argument("models", type=Path, nargs="+")
    scorer.add_argument(
        "--samples",
        type=Path,
        action="append",
        help=f"a sample folder (default {samples.NAME}); repeat it to read several as one "
        "set: games re-simulated later come as a folder of their own",
    )
    scorer.add_argument("--split", default="validation", choices=["validation", "test"])
    scorer.add_argument("--rounds", type=int, default=1000)
    scorer.add_argument("--out", type=Path, default=None)

    exporter = commands.add_parser("export", help="write a policy for the bot's library")
    exporter.add_argument("model", type=Path)
    exporter.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="samples directory for the model's inputs (default: recorded in the checkpoint)",
    )
    exporter.add_argument("--inputs", type=Path, default=None, help=INPUTS_HELP)
    exporter.add_argument(
        "--looks",
        type=Path,
        action="append",
        default=None,
        help="a folder of looks to take players' looks from, repeatable "
        "(default: the training's folders of looks)",
    )
    exporter.add_argument("--out", type=Path, default=None, help="default: next to the model")

    vectors = commands.add_parser("vectors", help="write test vectors for the library")
    vectors.add_argument(
        "--model", type=Path, default=None, help="a trained policy (default: a small random one)"
    )
    vectors.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="samples directory for --model (default: recorded in the checkpoint)",
    )
    vectors.add_argument("--inputs", type=Path, default=None, help=INPUTS_HELP)
    vectors.add_argument("--out", type=Path, default=None)
    vectors.add_argument("--decisions", type=int, default=None)
    vectors.add_argument(
        "--attention",
        action="store_true",
        help="without --model: a small network whose entities attend to each other",
    )

    roller = commands.add_parser("rollout", help="batches from the policy's own orders")
    roller.add_argument("model", type=Path)
    roller.add_argument("--samples", type=Path, default=samples.cache_dir())
    roller.add_argument("--split", default="validation", choices=["validation", "test"])
    roller.add_argument("--parts", type=int, default=4, help="chunks of the split")
    roller.add_argument("--steps", type=int, default=60000)
    roller.add_argument("--seed", type=int, default=0)
    roller.add_argument(
        "--device",
        default=None,
        help="device for rollout (default: cuda if available, else cpu)",
    )
    roller.add_argument("--out", type=Path, default=None)

    drawer = commands.add_parser("draws", help="rules of the draw in the opening")
    drawer.add_argument("model", type=Path)
    drawer.add_argument("--samples", type=Path, default=samples.cache_dir())
    drawer.add_argument("--split", default="validation", choices=["validation", "test"])
    drawer.add_argument("--minutes", type=float, default=8.0)
    drawer.add_argument("--out", type=Path, default=None)


def run(args: argparse.Namespace) -> int:
    if args.action == "prepare":
        default = samples.LOOK_NAME if args.rows == samples.LOOK_ROWS else samples.NAME
        out = args.out or samples.cache_dir(default)
        manifest = samples.prepare(
            args.table,
            args.policy_table,
            args.inputs,
            out,
            args.workers,
            args.games_per_chunk,
            args.steps,
            args.late_share,
            sql_threads=args.sql_threads,
            sql_memory=args.sql_memory,
            states=args.state_dir,
            clean_games=args.clean_games,
            games=(
                {int(line) for line in args.games.read_text().split()}
                if args.games is not None
                else None
            ),
            rows=args.rows,
            look_keep_one_in=args.keep_one_look_in,
        )
        print(f"{out}: {manifest['samples']}, {manifest['seconds']:.0f} s")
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
            ("entity_size", "entity"),
            ("attention_layers", "attention_layers"),
            ("attention_heads", "attention_heads"),
            ("attention_nearest", "attention_nearest"),
            ("attention_spots", "attention_spots"),
            ("patience", "patience"),
            ("loss_weighting", "loss_weighting"),
            ("kl_weight", "kl_weight"),
            ("seed", "seed"),
            ("arm", "arm"),
            ("dropout", "dropout"),
            ("attention_dropout", "attention_dropout"),
            ("entity_dropout", "entity_dropout"),
            ("group_dropout", "group_dropout"),
            ("facing_weight", "facing_weight"),
        ):
            value = getattr(args, option)
            if value is not None:
                setattr(config, field, value)
        if args.init_from is not None:
            config.init_from = str(args.init_from)
        if args.objectives_dir is not None:
            config.objectives_dir = str(args.objectives_dir)
        config.outcome_weights = args.outcome_weights
        config.action_weights = args.action_weights
        config.use_entities = not args.no_entities
        config.use_strategy = not args.no_strategy
        config.compile = args.compile
        config.scaled_pointers = args.scaled_pointers
        folders = args.samples or [samples.cache_dir()]
        path = training.train(folders, args.out, config, overwrite=args.overwrite)
        print(path)
        return 0
    if args.action in ("rollout", "draws"):
        import json

        if args.action == "rollout":
            from reason8.policy import rollout

            found = rollout.run(
                args.model,
                args.samples,
                args.split,
                args.parts,
                args.steps,
                args.seed,
                device=args.device,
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
            print(
                json.dumps(
                    export.export(args.model, args.samples, out, args.inputs, args.looks),
                    indent=1,
                )
            )
            return 0
        if args.model is None:
            out = args.out or (export.ATTENTION_VECTORS if args.attention else export.VECTORS)
        else:
            out = args.out or args.model.with_suffix(".vectors.json")
        found = export.write_vectors(
            out, args.model, args.samples, args.inputs, args.decisions, args.attention
        )
        print(json.dumps(found, indent=1))
        return 0 if export.check_vectors(out) else 1
    from reason8.policy import scoring

    folders = args.samples or [samples.cache_dir()]
    text = scoring.score(folders, args.models, args.split, args.rounds)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result
