"""Run one candidate step from the queue, pinned to its submitted inputs."""

from __future__ import annotations

import argparse

from reason8.workflow import cache, candidate, plan, publication
from reason8.workflow.records import Action


def add_arguments(parser: argparse.ArgumentParser) -> None:
    plan.add_arguments(parser)
    parser.add_argument("stage")
    parser.add_argument("--expected", required=True, help="input fingerprint from the run")


def run(args: argparse.Namespace) -> int:
    if not args.candidate:
        raise SystemExit("a queued step requires --candidate")
    if args.stage in candidate.TRAINING_STAGES and not args.train:
        raise SystemExit(f"running {args.stage} requires --train")
    made = plan.planned(args, cache.Progress(), refresh=False)
    if made.failed:
        print(plan.render(made, seconds=0), flush=True)
        return 1
    for step in made.steps:
        if step.name != args.stage or step.product is None:
            continue
        for before in step.product.depends:
            if made.decisions[before].action is not Action.REUSE:
                raise SystemExit(f"{step.name} needs a completed {before}")
        try:
            return 0 if publication.build_and_publish(step, args.expected) else 1
        except (OSError, ValueError) as error:
            raise SystemExit(f"{step.name}: {error}") from error
    raise SystemExit(f"unknown candidate step {args.stage}")
