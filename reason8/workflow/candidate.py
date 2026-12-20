"""Connect the training and export steps to the tables of one build."""

from __future__ import annotations

import argparse
from pathlib import Path

from reason8.context import rebuild
from reason8.paths import data_dir
from reason8.workflow import publication
from reason8.workflow.product import Product, Stage
from reason8.workflow.steps import Fixed, Measured, Step

TRAINING_STAGES = (
    Stage.BUILDER_STAGE1,
    Stage.BUILDER_STAGE2,
    Stage.ARMY_FIT,
    Stage.ARMY_MODEL,
)


def candidate_name(value: str) -> str:
    if not value or value in (".", "..") or Path(value).name != value:
        raise argparse.ArgumentTypeError("name one candidate, without a directory")
    return value


def declared(args: argparse.Namespace, before: list[Step]) -> list[Step]:
    root = data_dir().absolute() / "candidates" / args.candidate
    previous = {step.name: step for step in before}
    options = [
        f"--candidate={args.candidate}",
        f"--suffix={args.suffix}",
        f"--sample={args.sample.absolute()}",
        f"--state-dir={args.state_dir.absolute()}",
        f"--memory={args.memory}",
        f"--workers={args.workers}",
    ]
    if getattr(args, "train", False):
        options.append("--train")
    reuse_code = getattr(args, "reuse_across_code_changes", False)
    if reuse_code:
        options.append("--reuse-across-code-changes")
    if args.inputs:
        options.append(f"--inputs={args.inputs.absolute()}")
    if args.host:
        options.append(f"--host={args.host}")
    steps = []
    for product in recipes(args, root=root, clean=previous[Stage.CLEAN_GAMES].output):
        if product.name in previous:
            raise ValueError(f"duplicate workflow step {product.name}")
        step = publication.declared(
            product,
            root=root,
            previous=previous,
            options=tuple(options),
            reuse_across_code_changes=reuse_code,
        )
        steps.append(step)
        previous[step.name] = step
    return steps


def recipes(args: argparse.Namespace, *, root: Path, clean: Path) -> list[Product]:
    from reason8.workflow import army_products, builder_products, install_bot

    tables = rebuild.names(args.suffix)
    return [
        *builder_products.declared(root=root, tables=tables, inputs=args.inputs),
        *army_products.declared(
            root=root, tables=tables, state_dir=args.state_dir.absolute(), clean=clean
        ),
        health(root),
        *install_bot.declared(root=root, tables=tables | {"state": args.state_dir}),
    ]


def health(root: Path) -> Product:
    return Product(
        name=Stage.HEALTH,
        commands=(
            (
                "reason8.workflow.health",
                "--policy",
                str(root / Stage.BUILDER_STAGE1 / "model.pt"),
                "--policy",
                str(root / Stage.BUILDER_STAGE2 / "model.pt"),
                "--army",
                str(root / Stage.ARMY_FIT),
                "--retreat",
                str(root / Stage.ARMY_MODEL / "model/retreat_report.json"),
                "--out",
                str(root / f"{Stage.HEALTH}.building/health.md"),
            ),
        ),
        depends=(Stage.BUILDER_STAGE1, Stage.BUILDER_STAGE2, Stage.ARMY_FIT, Stage.ARMY_MODEL),
        required=("health.md",),
        measured=Measured(
            sources=("CPU report from saved builder, army and retreat checkpoints",),
            minutes=Fixed(0.9 / 60),
            processes=1,
            size_gb=Fixed(0.00001),
            peak_disk_gb=Fixed(0.00002),
            main_process_gb=1,
        ),
    )
