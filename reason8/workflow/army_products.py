"""Build the v4 general and its retreat trees on the candidate's clean policy games.

The frozen general and retreat used different historic game lists. A candidate
uses the current policy splits for both, with whole games for the general.
"""

from pathlib import Path

import polars as pl

from reason8.context.table import state_stem
from reason8.game.package import game_packages
from reason8.headless import tables as state_tables
from reason8.paths import data_dir
from reason8.workflow import army_estimates
from reason8.workflow.product import Product, Stage

_GENERAL_SPLITS = ("train", "validation")


def declared(*, root: Path, tables: dict[str, Path], state_dir: Path, clean: Path) -> list[Product]:
    examples = Stage.ARMY_DATA
    pack = Stage.ARMY_PACK
    fit = Stage.ARMY_FIT
    export = Stage.ARMY_EXPORT
    retreat = Stage.RETREAT_DATA
    model = Stage.ARMY_MODEL
    policy = f"--policy={tables['policy'].absolute()}"
    states = state_dir.absolute()
    general_inputs, retreat_inputs = _additional_inputs(tables["policy"], clean, states)
    selection = (policy, "--policy-games", f"--state={states}")
    general_files = (
        "model/manifest.json",
        "model/general.onnx",
        "model/maps.json",
        "model/unit_classes.json",
        "model/vectors.json",
    )
    return [
        Product(
            name=examples,
            # Shapes publish atomically after unit kinds. Earlier stops can
            # leave a partial kinds file, but no finished game to preserve.
            resume_from="structure_shapes.parquet",
            commands=tuple(
                (
                    "tools.army_general_data",
                    f"{root / examples}.building",
                    "--whole-games",
                    f"--split={split}",
                    f"--from-state={clean.absolute()}",
                    *selection,
                )
                for split in _GENERAL_SPLITS
            ),
            depends=(Stage.POLICY, Stage.CLEAN_GAMES),
            inputs=general_inputs,
            required=("unit_kinds.parquet", "structure_shapes.parquet"),
            measured=army_estimates.EXTRACT_GENERAL,
        ),
        Product(
            name=pack,
            commands=(
                (
                    "tools.army_general_train",
                    "pack",
                    str(root / examples),
                    f"{root / pack}.building",
                    policy,
                    "--placed-classes=9",
                    "--last-losing-minute=18",
                ),
            ),
            depends=(examples, Stage.POLICY),
            required=("pack.json", "train/moments.parquet", "heldout/moments.parquet"),
            measured=army_estimates.PACK_GENERAL,
        ),
        Product(
            name=fit,
            resume_from="state.pt",
            commands=(
                (
                    "tools.army_general_train",
                    "fit",
                    str(root / pack),
                    f"{root / fit}.building",
                    "--width=128",
                    "--blocks=10",
                    "--steps=24032",
                    "--checks=8",
                    "--seed=0",
                    "--emd=0.9",
                    "--home=0.3",
                    "--without=heading",
                    "--births=0.5",
                    "--late-share=0.39",
                    f"--checkpoint={root / fit}.building/state.pt",
                ),
            ),
            depends=(pack,),
            required=("model.pt", "history.json", "state.pt"),
            gpu=True,
            measured=army_estimates.FIT_GENERAL,
        ),
        Product(
            name=export,
            commands=(
                (
                    "tools.export_army_general",
                    f"{root / export}.building/model",
                    f"--run={root / fit}",
                    f"--packed={root / pack}",
                    f"--unit-classes={root / examples / 'unit_kinds.parquet'}",
                    policy,
                ),
            ),
            depends=(fit, pack, examples, Stage.POLICY),
            required=general_files,
            measured=army_estimates.EXPORT_GENERAL,
        ),
        Product(
            name=retreat,
            resume_from="players-all/extract.json",
            commands=(
                (
                    "tools.learned_retreat_data",
                    "players",
                    f"{root / retreat}.building/players-all",
                    f"--clean-games={clean.absolute() / 'games.parquet'}",
                    f"--spill={root / retreat}.building/spill",
                    *selection,
                ),
            ),
            depends=(Stage.POLICY, Stage.CLEAN_GAMES),
            inputs=retreat_inputs,
            required=(
                "players-all/extract.json",
                "players-all/games.parquet",
                "players-all/teams.parquet",
                "players-all/unit_classes.parquet",
                "players-all/seconds-0000.parquet",
            ),
            measured=army_estimates.EXTRACT_RETREAT,
        ),
        Product(
            name=model,
            commands=(
                (
                    "tools.learned_retreat_train",
                    str(root / retreat),
                    f"--general={root / export / 'model'}",
                    f"--out={root / model}.building/model",
                    f"--published={root / model / 'model'}",
                    f"--spill={root / model}.building/spill",
                    policy,
                ),
            ),
            depends=(retreat, export, Stage.POLICY),
            required=(
                *general_files,
                "model/retreat_trees.json",
                "model/retreat_units.json",
                "model/retreat_report.json",
            ),
            gpu=True,
            measured=army_estimates.FIT_RETREAT,
        ),
    ]


def _additional_inputs(
    policy_dir: Path, clean: Path, states: Path
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    # The workflow plans again after building the upstream tables.
    if not (policy_dir / "games.parquet").is_file() or not (clean / "games.parquet").is_file():
        return (), ()

    keys = ["match_id", "replay", "map", "split"]
    games = pl.read_parquet(policy_dir / "games.parquet", columns=[*keys, "game"])
    checked = (
        pl.read_parquet(clean / "games.parquet")
        .filter("clean", "state_checked")
        .with_columns(replay=pl.col("replay_file_name").str.strip_suffix(".sdfz"))
    )
    selected = games.join(checked, on=keys, how="semi")
    # The decision record covers the replay days and unit definitions. Structure
    # shapes also depend on the models named in each policy version's package.
    packages = game_packages(data_dir().absolute() / "bar", set(games["game"]))
    general = sorted(set(packages.values()))
    retreat = []
    # clean games records answering/unit_classes.parquet. The general records
    # every state table, including those it reads only for provenance.
    recorded = {"game", "events", "resources"}  # decisions
    recorded.update(  # policy
        ("features", "units", "positions", "reclaim", "visibility", "work", "health", "coverage")
    )
    extra = sorted(set(state_tables.TABLES) - recorded)
    for replay, split in selected.select("replay", "split").sort("replay").iter_rows():
        stem = state_stem(states, replay)
        if split in _GENERAL_SPLITS:
            general.extend(state_tables.table_path(stem, name) for name in extra)
        retreat.extend(
            state_tables.table_path(stem, name) for name in ("unit_damage", "army_queues")
        )
    return tuple(general), tuple(retreat)
