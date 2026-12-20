"""Train the builders' policy in two stages and export it with checked vectors."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from reason8 import cli
from reason8.context import inputs_and_answers, policy
from reason8.policy import outcomes
from reason8.workflow.product import Product, Stage
from reason8.workflow.steps import Fixed, Measured, PerGames


def declared(*, root: Path, tables: dict[str, Path], inputs: Path | None = None) -> list[Product]:
    samples = tables["policy samples"].absolute()
    objectives = outcomes.objectives_dir().absolute()
    inputs = (inputs or inputs_and_answers.default_path()).absolute()
    train = (
        "reason8.cli",
        "policy",
        "train",
        f"--samples={samples}",
        "--name=model",
        "--batch=1024",
        "--no-strategy",
        "--entity-size=64",
        "--attention-layers=2",
        "--attention-heads=4",
        "--attention-nearest=96",
        "--attention-spots=24",
    )
    training_files = ("model.pt", "runs.jsonl")
    stage1 = Stage.BUILDER_STAGE1
    stage2 = Stage.BUILDER_STAGE2
    export = Stage.BUILDER_EXPORT
    return [
        Product(
            name=stage1,
            resume_from="model.checkpoint.pt",
            commands=(
                (
                    *train,
                    f"--out={root / stage1}.building",
                    "--epochs=10",
                    "--seed=1",
                    "--learning-rate=0.001",
                    "--loss-weighting=uniform",
                ),
            ),
            depends=(Stage.SAMPLES,),
            required=training_files,
            gpu=True,
            measured=_training_cost("neural_policy_v4_attention_seed1", minutes=75.52),
        ),
        Product(
            name=stage2,
            resume_from="model.checkpoint.pt",
            commands=(
                (
                    *train,
                    f"--out={root / stage2}.building",
                    f"--init-from={root / stage1 / 'model.pt'}",
                    "--epochs=2",
                    "--seed=0",
                    "--learning-rate=0.0003",
                    "--loss-weighting=sqrt",
                    "--kl-weight=0.05",
                    "--outcome-weights",
                    "--action-weights",
                    f"--objectives-dir={objectives}",
                ),
            ),
            depends=(stage1, Stage.SAMPLES),
            inputs=tuple(
                objectives / name
                for name in ("players.parquet", "minutes.parquet", "unit_types.parquet")
            ),
            required=training_files,
            gpu=True,
            measured=_training_cost("neural_policy_v4_attention_stage2_opt1_v4", minutes=11.71),
        ),
        Product(
            name=export,
            commands=(
                (
                    "reason8.workflow.builder_products",
                    f"--model={root / stage2 / 'model.pt'}",
                    f"--samples={samples}",
                    f"--policy-table={tables['policy'].absolute()}",
                    f"--inputs={inputs}",
                    f"--out={root / export}.building",
                ),
            ),
            depends=(stage2, Stage.SAMPLES, Stage.POLICY),
            inputs=(inputs,),
            required=("model.r8onnx", "model.vectors.json"),
            # /usr/bin/time -v on policy_samples_v4 reported 7.35 s on two cores
            # and 1,180,660 KiB peak RAM. Reserve the rounded decimal GB in GiB
            # for RAM and disk (docs/reference/workflows.md#build-estimates).
            # The bundle and vectors took 5,528,358 bytes plus 2,707,566 for model.pt.
            measured=Measured(
                sources=("builder export, 64 saved v4 decisions (7.35 s, 1.13 GiB peak RAM)",),
                minutes=Fixed(7.35 / 60),
                processes=1,
                main_process_gb=1.21,
                size_gb=Fixed(0.0056),
                peak_disk_gb=Fixed(0.0083),  # includes the temporary checkpoint
            ),
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a candidate policy and check its vectors")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--policy-table", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    # Export looks up the state format by the table name in the samples.
    manifest = args.samples / "manifest.json"
    table = policy.dataset_dir(json.loads(manifest.read_text())["policy_table"]).absolute()
    if table != args.policy_table:
        parser.error(f"{manifest} names {table}, expected {args.policy_table}")

    # Vectors also exports the bundle beside the checkpoint. Keep the published stage intact.
    checkpoint = args.out / "model.pt"
    shutil.copyfile(args.model, checkpoint)
    try:
        return cli.main(
            [
                "policy",
                "vectors",
                f"--model={checkpoint}",
                f"--samples={args.samples}",
                f"--inputs={args.inputs}",
                f"--out={args.out / 'model.vectors.json'}",
            ]
        )
    finally:
        checkpoint.unlink()


def _training_cost(model: str, *, minutes: float) -> Measured:
    # The v6 jobs reserved RAM for four parts at a time and cached validation batches.
    # Neither stage compiles the model or writes a separate sample cache.
    # Each model with its ledger fit in 2.8 MB. Allow 4 MB per copy with metadata.
    # A checkpoint holds the current weights, two best copies and two Adam moments.
    # The old checkpoint stays until its temporary replacement is complete.
    model_gb = 0.004
    return Measured(
        sources=(
            f"{model} training time on 2,986 games",
            "builder RAM and disk allowances from v6 training, 2026-12-20",
        ),
        minutes=PerGames(minutes, 2986),
        processes=2,
        main_process_gb=18,
        size_gb=Fixed(model_gb),
        peak_disk_gb=Fixed(2 * 5 * model_gb),
    )


if __name__ == "__main__":
    raise SystemExit(main())
