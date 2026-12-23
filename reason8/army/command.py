"""Prepare the samples of, train and score the army model of ADR 0006.

Usage::

    uv run reason8 army orders --matches 11455093 --out data/scratch/orders
    uv run reason8 army prepare                  # -> data/cache/army_samples_v6/
    uv run reason8 army train                    # -> data/models/army_v6.pt
    uv run reason8 army train --without enemies --name army_v5_no_enemies
    uv run reason8 army score data/models/army_v6.pt ... --split validation
    uv run reason8 army rollout data/models/army_v6.pt --out rollout.json
    uv run reason8 army export data/models/army_v6.pt   # -> .r8army next to it
    uv run reason8 army export-general RUN --packed PACKED --out DIR
    uv run reason8 army vectors                  # tests/models/army_vectors.json
    uv run reason8 army vectors --model data/models/army_v6.pt
    uv run reason8 army reactions                # -> ai/Reason8/army_reactions.json
    uv run reason8 army outcomes                 # -> data/datasets/army_v5_outcomes/
    uv run reason8 army outcome-scores --samples data/cache/army_samples_v6_uncleaned

`prepare` turns every moment of the army table into fixed-size arrays, one sample per
gesture and one for "nothing more" (`reason8.army.samples`), with the team's vector from
the decision table; a stopped run goes on where it stopped. `train` fits the network
(`reason8.army.network`) by imitation on the training split (`reason8.army.training`),
optionally without some groups of entities or stopping early. `score` scores model files
on a split with the protocol of ADR 0016 against rules fitted on the training split
(`reason8.army.scoring`). `rollout` decides the moments of held-out games from start to
end, feeding the model its own earlier orders, with the answer drawn or the most likely,
and sets how often and how soon it sends and pulls back beside the players and, with
`--against`, beside another rollout on the same threats (`reason8.army.rollout`).
`export` writes a model to the file the bot's library reads, `vectors` the test vectors
the library is checked with (`reason8.army.export`), and `reactions` the players' times to
their first answer to a threat, which the bot draws its reaction delay from
(`reason8.army.reactions`). `export-general` writes the folder of files of an army general,
the model that places the whole army, from its training run (`reason8.army.general_export`).
`orders` writes the army orders of some matches, whether or not a threat was open
(`reason8.army.orders`). `outcomes` writes how the fight went after every moment of the
army table: what the player's side destroyed and lost at the open threats
(`reason8.army.outcomes`). `outcome-scores` measures on test games how much of that can be
told from the state at the moment and from the state with the player's answer, and sets
answered moments beside those left alone (`reason8.army.outcome_scores`); it wants samples
of every gesture.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, fields
from pathlib import Path

from reason8.army import general_export, samples
from reason8.context import army, inputs_and_answers
from reason8.context.table import dataset_dir as decision_table_dir
from reason8.models.ngram import models_dir

NAME = "army_v6"
#: The army model's file records the skill quantiles of the definition of the inputs and
#: answers (`reason8.context.inputs_and_answers`): the model shares the builders' vector.
INPUTS_HELP = (
    "the definition of the inputs and answers the models share "
    f"(default: <models>/{inputs_and_answers.RELATIVE_PATH})"
)


@dataclass(kw_only=True)
class GroupOptions:
    use_enemies: bool = True
    use_remembered: bool = True
    use_hurt: bool = True

    def excluded_groups(self) -> set[str]:
        return {group for group, flag in GROUP_FLAGS.items() if not getattr(self, flag)}

    def group_flags(self) -> dict[str, bool]:
        return {flag: getattr(self, flag) for flag in GROUP_FLAGS.values()}


#: The groups of entities a model can be trained without.
GROUP_FLAGS = {field.name.removeprefix("use_"): field.name for field in fields(GroupOptions)}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="action", required=True)
    orders = commands.add_parser(
        "orders", help="extract player army orders independently of threats"
    )
    orders.add_argument("--table", type=Path, default=army.dataset_dir())
    orders.add_argument("--matches", type=int, nargs="+", required=True)
    orders.add_argument("--out", type=Path, required=True)

    preparer = commands.add_parser("prepare", help="write the samples the army model learns from")
    preparer.add_argument("--table", type=Path, default=army.dataset_dir())
    preparer.add_argument("--decision-table", type=Path, default=decision_table_dir())
    preparer.add_argument(
        "--clean-games",
        type=Path,
        default=None,
        help="the clean-games table: only its clean games are prepared "
        "(default: <data dir>/datasets/clean_games)",
    )
    preparer.add_argument("--out", type=Path, default=None)
    preparer.add_argument("--workers", type=int, default=samples.WORKERS)
    preparer.add_argument("--games-per-chunk", type=int, default=samples.GAMES_PER_CHUNK)
    preparer.add_argument("--split", action="append", choices=samples.SPLITS, default=None)
    preparer.add_argument(
        "--targets",
        choices=samples.TARGETS,
        default=samples.TARGETS[0],
        help="clean (the default): without the gestures that only pass by a threat; all: "
        f"every gesture, to compare with, into {samples.NAME}{samples.UNCLEANED}",
    )
    preparer.add_argument(
        "--share",
        type=float,
        default=1.0,
        help="this share of every split's games, for a trial (with --out)",
    )
    preparer.add_argument(
        "--sql-threads",
        type=int,
        default=samples.SQL_THREADS,
        help="DuckDB's threads in each worker, for what the teams knew at the moments",
    )
    preparer.add_argument(
        "--sql-memory", default=samples.SQL_MEMORY, help="DuckDB's memory in each worker"
    )

    trainer = commands.add_parser("train", help="train the army model by imitation")
    trainer.add_argument("--samples", type=Path, default=samples.cache_dir())
    trainer.add_argument("--out", type=Path, default=models_dir())
    trainer.add_argument("--name", default=NAME)
    trainer.add_argument("--epochs", type=float, default=None)
    trainer.add_argument("--batch", type=int, default=None)
    trainer.add_argument("--learning-rate", type=float, default=None)
    trainer.add_argument("--training-games", type=int, default=None)
    trainer.add_argument("--without", action="append", choices=GROUP_FLAGS, default=[])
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
    scorer.add_argument("--split", default="validation", choices=["validation", "test"])
    scorer.add_argument("--rounds", type=int, default=1000)
    scorer.add_argument("--out", type=Path, default=None)

    roller = commands.add_parser("rollout", help="decide held-out moments from the model's orders")
    roller.add_argument("model", type=Path)
    roller.add_argument("--table", type=Path, default=army.dataset_dir())
    roller.add_argument("--samples", type=Path, default=samples.cache_dir())
    roller.add_argument("--split", default="validation", choices=["validation", "test"])
    roller.add_argument("--games", type=int, default=50)
    roller.add_argument("--seed", type=int, default=0)
    roller.add_argument(
        "--against",
        type=Path,
        default=None,
        help="the threats of another rollout (.threats.parquet) to compare with",
    )
    roller.add_argument("--out", type=Path, default=None)

    exporter = commands.add_parser("export", help="write an army model for the bot's library")
    exporter.add_argument("model", type=Path)
    exporter.add_argument("--samples", type=Path, default=samples.cache_dir())
    exporter.add_argument("--inputs", type=Path, default=None, help=INPUTS_HELP)
    exporter.add_argument("--out", type=Path, default=None, help="default: next to the model")

    general_exporter = commands.add_parser(
        "export-general",
        help="export an army general bundle with optional retreat bundling and verification",
    )
    general_export.add_arguments(general_exporter)

    vectors = commands.add_parser("vectors", help="write test vectors for the library")
    vectors.add_argument("--model", type=Path, default=None, help="default: a small random network")
    vectors.add_argument("--samples", type=Path, default=samples.cache_dir())
    vectors.add_argument("--inputs", type=Path, default=None, help=INPUTS_HELP)
    vectors.add_argument("--out", type=Path, default=None)
    vectors.add_argument("--decisions", type=int, default=None)

    reacter = commands.add_parser(
        "reactions", help="players' times to their first answer to a threat, for the bot"
    )
    reacter.add_argument("--table", type=Path, default=army.dataset_dir())
    reacter.add_argument("--out", type=Path, default=None)

    outcomes = commands.add_parser(
        "outcomes", help="how the fight went after every moment of the army table"
    )
    outcomes.add_argument("--table", type=Path, default=army.dataset_dir())
    outcomes.add_argument("--out", type=Path, default=None)
    outcomes.add_argument("--workers", type=int, default=2, help="processes at once")
    outcomes.add_argument("--split", action="append", choices=samples.SPLITS, default=None)
    outcomes.add_argument("--games", type=int, default=None, help="of each split, for a try")

    outcome_scores = commands.add_parser(
        "outcome-scores", help="how much of the fights' outcomes the state and the answer tell"
    )
    outcome_scores.add_argument("--table", type=Path, default=army.dataset_dir())
    outcome_scores.add_argument(
        "--samples", type=Path, default=samples.cache_dir(samples.name_of(samples.TARGETS[1]))
    )
    outcome_scores.add_argument("--outcomes", type=Path, default=None)
    outcome_scores.add_argument(
        "--training-parts", type=int, default=None, help="chunks of the training samples"
    )
    outcome_scores.add_argument("--validation-parts", type=int, default=4)
    outcome_scores.add_argument("--test-parts", type=int, default=None)
    outcome_scores.add_argument("--threads", type=int, default=4)
    outcome_scores.add_argument("--rounds", type=int, default=500)
    outcome_scores.add_argument(
        "--kept", type=Path, default=None, help="keep each fit's predictions here, to go on"
    )
    outcome_scores.add_argument("--out", type=Path, default=None)


def _write(text: str, out: Path | None) -> None:
    print(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")


def run(args: argparse.Namespace) -> int:
    if args.action == "orders":
        from reason8.army import orders

        print(json.dumps(orders.prepare(args.table, args.matches, args.out), indent=2))
        return 0
    if args.action == "export-general":
        return general_export.run(args)
    if args.action in ("export", "vectors"):
        from reason8.army import export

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
    if args.action == "reactions":
        from reason8.army import reactions

        out = args.out or reactions.default_path()
        print(json.dumps(reactions.write(args.table, out), indent=1))
        return 0
    if args.action == "outcomes":
        from reason8.army import outcomes

        out = args.out or outcomes.default_dir()
        found = outcomes.build(
            args.table,
            out,
            workers=args.workers,
            splits=tuple(args.split or samples.SPLITS),
            games=args.games,
        )
        print(f"{out}: {found}")
        return 0
    if args.action == "outcome-scores":
        from reason8.army import outcome_scores, outcomes

        if samples.targets_of(args.samples) != samples.TARGETS[1]:
            raise SystemExit(f"{args.samples} does not hold the samples of every gesture")
        text = outcome_scores.measure(
            args.samples,
            args.outcomes or outcomes.default_dir(),
            args.table,
            args.training_parts,
            args.validation_parts,
            args.test_parts,
            args.threads,
            args.rounds,
            args.kept,
        )
        _write(text, args.out)
        return 0
    if args.action == "prepare":
        if args.share < 1.0 and args.out is None:
            raise SystemExit("--share needs --out: a trial's samples get a name of their own")
        out = args.out or samples.cache_dir(samples.name_of(args.targets))
        manifest = samples.prepare(
            args.table,
            args.decision_table,
            out,
            args.workers,
            args.games_per_chunk,
            tuple(args.split or samples.SPLITS),
            targets=args.targets,
            share=args.share,
            sql_threads=args.sql_threads,
            sql_memory=args.sql_memory,
            clean_games=args.clean_games,
        )
        print(
            f"{out}: {manifest['samples']}, gestures {manifest['gestures']}, "
            f"{manifest['seconds']:.0f} s"
        )
        return 0
    if args.action == "train":
        from reason8.army import training

        config = training.Config(
            name=args.name, **{GROUP_FLAGS[group]: False for group in args.without}
        )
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
        print(training.train(args.samples, args.out, config))
        return 0
    if args.action == "rollout":
        from reason8.army import rollout

        found = rollout.run(args.model, args.table, args.samples, args.split, args.games, args.seed)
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

    _write(scoring.score(args.samples, args.models, args.split, args.rounds), args.out)
    return 0
