"""The chain from the clean, re-simulated games to the bot folder: the steps in order.

Each step is declared by the package that makes it (`reason8.workflow.steps`); the chain
lists them in the order they run and attaches what a measured run of each took. The first
five after clean games are the steps of ``reason8 context rebuild``, whose ``rebuild.json``
records say what each was made from (`reason8.workflow.rebuild_steps`); the workflow
writes clean games' record. A named candidate continues from the policy table and its
samples. The army general builds its own examples directly from the game state.
"""

from __future__ import annotations

import argparse
import dataclasses

import polars as pl

from reason8.context import rebuild
from reason8.context import table as decision_table
from reason8.openings import clean_games_step
from reason8.paths import data_dir
from reason8.workflow import candidate, rebuild_steps
from reason8.workflow.steps import Fixed, Measured, PerGames, Step, shown

_FULL_REBUILD = "the rebuild of 2,986 games, docs/research/tables-of-format-8.md"


MEASURED = {
    # It checks every game of its table, not only the sample's, and writes a new table
    # beside the old one before it replaces it.
    "clean games": Measured(
        sources=("disk: the clean games table of 42,904 games on 2026-12-18",),
        size_gb=Fixed(0.003),
    ),
    "decisions": Measured(
        sources=(_FULL_REBUILD,),
        minutes=PerGames(26, 2986),
        processes=5,
        size_gb=PerGames(2.2, 2986),
    ),
    # The size and the peak come from the 5,520 games built on 2026-12-18: the table's parts
    # stay on disk while its split files are written.
    "policy": Measured(
        sources=(_FULL_REBUILD, "disk: the policy table of 5,520 games on 2026-12-18"),
        minutes=PerGames(15, 2986),
        processes=6,
        size_gb=PerGames(31, 5520),
        peak_disk_gb=PerGames(58, 5520),
    ),
    # Sample steps publish one chunk at a time in the final folder, so they hold no copy;
    # the policy samples keep their saved steps (0.5 GB) in data/scratch until they are done.
    "policy samples": Measured(
        sources=(_FULL_REBUILD,),
        minutes=PerGames(44, 2986),
        processes=6,
        size_gb=PerGames(81, 2986),
        peak_disk_gb=PerGames(81, 2986),
        main_process_gb=4.7,
        scratch_gb=PerGames(0.5, 2986),
    ),
    "army": Measured(
        sources=(_FULL_REBUILD,),
        minutes=PerGames(72, 2986),
        processes=6,
        size_gb=PerGames(5.7, 2986),
        main_process_gb=3.2,
    ),
    "army samples": Measured(
        sources=(_FULL_REBUILD,),
        minutes=PerGames(146, 2986),
        processes=4,
        size_gb=PerGames(22, 2986),
        peak_disk_gb=PerGames(22, 2986),
    ),
}


def chain(args: argparse.Namespace, sample: pl.DataFrame) -> list[Step]:
    """The steps in the order they run, for the options of ``context rebuild`` `args` and
    the games of `sample`, each with what a measured run of it took."""
    steps = [
        clean_games_step.declared(args.state_dir, decision_table.state_dir()),
        *rebuild_steps.declared(args, sample),
    ]
    if getattr(args, "candidate", None):
        steps = [
            step
            for step in steps
            if not step.keeps_record or step.name not in rebuild.LEFT_OUT["policy"]
        ]
        steps.extend(candidate.declared(args, steps))
    else:
        steps.extend(_untracked(args))
    return [
        dataclasses.replace(step, measured=MEASURED[step.name]) if step.name in MEASURED else step
        for step in steps
    ]


def _untracked(args: argparse.Namespace) -> list[Step]:
    """The steps after the samples, which record no inputs yet."""
    data = data_dir()
    clean = shown(data / "datasets" / "clean_games")
    models = shown(data / "models")
    tables = {name: shown(path) for name, path in rebuild.names(args.suffix).items()}
    return [
        Step(
            name="builders' trainings",
            command="reason8 policy train, then policy train --init-from (stage 2)",
            reads={"samples": (tables["policy samples"],)},
            writes=(f"{models}/<name>.pt",),
            after=("policy samples",),
        ),
        Step(
            name="army trainings",
            command="tools.army_general_data, tools.army_general_train pack and fit; "
            "tools.learned_retreat_data, tools.learned_retreat_train",
            reads={
                "policy": (tables["policy"],),
                "games": (clean,),
                "state": (shown(args.state_dir),),
            },
            writes=(f"{models}/army_general_<name>/",),
            after=("policy",),
        ),
        Step(
            name="health report",
            command=f"reason8 workflow health --policy {models}/<name>.pt "
            f"--army {models}/army_general_<name>/ --retreat {models}/army_general_<name>/ "
            "--out <report>.md",
            reads={"models": (f"{models}/<name>.pt", f"{models}/army_general_<name>/")},
            writes=(),
            after=("builders' trainings", "army trainings"),
        ),
        Step(
            name="exports",
            title="exports and test vectors",
            command="reason8 policy export, policy vectors --model; tools.export_army_general; "
            "reason8 bot export-reactions, export-factory-counts, export-next-order",
            reads={
                "models": (f"{models}/<name>.pt", f"{models}/army_general_<name>/"),
                "samples": (tables["policy samples"],),
                "decisions": (tables["decisions"],),
                "reactions": ("reactions/idle.parquet",),
                "openings": ("datasets/openings_v2",),
            },
            writes=(
                f"{models}/<name>.r8onnx",
                f"{models}/<name>.vectors.json",
                "tests/models/*_vectors.json",
                f"{models}/army_general_<name>/ (general.onnx, vectors.json)",
                "ai/Reason8/*.json",
            ),
            after=("builders' trainings", "army trainings"),
        ),
        Step(
            name="bot build",
            command="reason8 bot build",
            reads={
                "model": (f"{models}/<name>.r8onnx",),
                "bot": ("ai/Reason8", "ai/native", "bar"),
            },
            writes=("<engine copy>/AI/Skirmish/Reason8/",),
            after=("exports",),
        ),
    ]
