"""Export the bot's tables and install a candidate in its own engine copy."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from reason8.bot import build, library
from reason8.context.table import state_dir
from reason8.game.maps import map_list_path
from reason8.game.package import find_game_package
from reason8.headless.run import find_engine
from reason8.openings.dataset import dataset_dir
from reason8.paths import data_dir
from reason8.workflow.product import Product, Stage
from reason8.workflow.steps import Fixed, Measured, PerGames

_EXPORTS = (build.REACTIONS_NAME, build.FACTORY_COUNTS_NAME, build.NEXT_ORDER_NAME)


def declared(*, root: Path, tables: dict[str, Path]) -> list[Product]:
    root = root.absolute()
    bar = data_dir().absolute() / "bar"
    game = json.loads((build.DEFAULT_SOURCE / build.BASE_NAME).read_text())["game"]
    tag, _ = library.script_defaults()
    engine = find_engine(bar, tag)
    executable = engine / "spring-headless"
    if library.engine_platform(engine) == library.LINUX and not os.access(executable, os.X_OK):
        raise SystemExit(f"cannot execute candidate engine {executable}")
    # Rapid's package index identifies the pooled files by their content hashes.
    package = find_game_package(bar, game)
    openings = dataset_dir().absolute()
    idle = data_dir().absolute() / "reactions" / "idle.parquet"
    state = tables.get("state", state_dir()).absolute()
    exports = root / f"{Stage.BOT_EXPORTS}.building"
    return [
        Product(
            name=Stage.BOT_EXPORTS,
            depends=(Stage.DECISIONS,),
            commands=(
                (
                    "reason8.cli",
                    "bot",
                    "export-reactions",
                    f"--reactions={idle}",
                    f"--out={exports / build.REACTIONS_NAME}",
                ),
                (
                    "reason8.cli",
                    "bot",
                    "export-factory-counts",
                    f"--context={tables['decisions'].absolute()}",
                    f"--state={state}",
                    f"--game-data={bar}",
                    f"--game={game}",
                    f"--out={exports / build.FACTORY_COUNTS_NAME}",
                ),
                (
                    "reason8.cli",
                    "bot",
                    "export-next-order",
                    f"--data-dir={bar}",
                    f"--game={game}",
                    f"--dataset={openings}",
                    f"--out-dir={exports}",
                ),
            ),
            # The decisions record already tracks the sampled games' state events.
            inputs=(
                package,
                idle,
                openings / "games.parquet",
                openings / "openings.parquet",
                openings / "train.parquet",
            ),
            required=_EXPORTS,
            measured=Measured(
                sources=(
                    "bot tables, 2,986 games (35.31 s, 10.01 GiB peak RAM, four threads), "
                    "RAM allowance scaled to 5,520 games",
                    "three shipped JSON tables in ai/Reason8 (108 KiB)",
                ),
                # Only factory counts reads the sample. Reactions and openings read
                # the same two datasets at every sample size.
                minutes=_ExportMinutes(23.50 / 60, 2986, fixed_minutes=(0.17 + 11.64) / 60),
                processes=4,
                # The queue takes one RAM allowance. Scale the factory counts peak by
                # the ratio of factory decisions in context_v4-v6 and context_v4
                # (6.54 / 3.23 million) and round up.
                main_process_gb=21,
                # The tables aggregate by unit, phase and position. Allow twice their
                # footprint, rounded up, for variation and the record. No scratch copy.
                size_gb=Fixed(0.00025),
                peak_disk_gb=Fixed(0.00025),
            ),
        ),
        Product(
            name=Stage.BOT,
            depends=(Stage.BUILDER_EXPORT, Stage.ARMY_MODEL, Stage.HEALTH, Stage.BOT_EXPORTS),
            commands=(
                (
                    "reason8.workflow.install_bot",
                    f"--data-dir={bar}",
                    f"--game={game}",
                    f"--engine={tag}",
                    f"--exports={root / Stage.BOT_EXPORTS}",
                    f"--policy={root / Stage.BUILDER_EXPORT / 'model.r8onnx'}",
                    f"--army-general={root / Stage.ARMY_MODEL / 'model'}",
                    f"--army-model={build.NO_MODEL}",
                    f"--engine-copy={root / f'{Stage.BOT}.building'}",
                ),
            ),
            inputs=(package, engine, map_list_path().absolute()),
            required=_installed_files(engine),
            measured=Measured(
                sources=(
                    "first native build on four cores (5 to 7 min, docs/reference/in-game.md), "
                    "9 GiB RAM reserved",
                    "Linux engine copy (0.17 GiB) and temporary compile cache (2.21 GiB)",
                ),
                minutes=Fixed(7),
                processes=4,
                main_process_gb=9,
                # Only the engine survives publication. Allow twice the combined size
                # for downloads, unpacking, compilation and the temporary AI source.
                size_gb=Fixed(0.2),
                peak_disk_gb=Fixed(5),
            ),
        ),
    ]


@dataclass(frozen=True, kw_only=True)
class _ExportMinutes(PerGames):
    fixed_minutes: float

    def scaled(self, games: int) -> float:
        return super().scaled(games) + self.fixed_minutes


def _installed_files(engine: Path) -> tuple[str, ...]:
    short_name, version = build.ai_identity((build.DEFAULT_SOURCE / "AIInfo.lua").read_text())
    ai = f"AI/Skirmish/{short_name}/{version}"
    platform = library.engine_platform(engine)
    return (
        "spring-headless.exe" if platform == library.WINDOWS else "spring-headless",
        f"{ai}/{library.LIBRARY_NAMES[platform]}",
        f"{ai}/{library.RUNTIME_LIBRARY_NAMES[platform]}",
        f"{ai}/{build.MANIFEST_NAME}",
        f"{ai}/{build.POLICY}",
        f"{ai}/{build.FACTORY_COUNTS}",
        f"{ai}/{build.ARMY_GENERAL}/{build.ARMY_GENERAL_MANIFEST}",
        f"{ai}/{build.ARMY_GENERAL}/general.onnx",
        f"{ai}/{build.ARMY_GENERAL}/maps.json",
        f"{ai}/{build.ARMY_GENERAL}/unit_classes.json",
        f"{ai}/{build.ARMY_GENERAL}/retreat_trees.json",
        f"{ai}/{build.ARMY_GENERAL}/retreat_units.json",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    build.add_arguments(parser)
    parser.add_argument("--exports", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.engine_copy:
        parser.error("a candidate needs its own --engine-copy")
    work = Path(args.engine_copy)
    if not work.is_dir() or work.is_symlink() or work.name != "bot.building" or any(work.iterdir()):
        parser.error(f"expected an empty candidate engine directory at {work}")

    # bot build preserves symlinks in the engine copy. Do not install through one.
    engine = find_engine(Path(args.data_dir), args.engine)
    short_name, _ = build.ai_identity((build.DEFAULT_SOURCE / "AIInfo.lua").read_text())
    skirmish = engine / "AI" / "Skirmish"
    for path in (engine / "AI", skirmish, skirmish / (args.short_name or short_name)):
        if path.is_symlink():
            parser.error(f"cannot install through an engine link at {path}")

    with TemporaryDirectory(dir=work) as temporary:
        source = shutil.copytree(build.DEFAULT_SOURCE, Path(temporary) / "Reason8")
        for name in _EXPORTS:
            shutil.copyfile(args.exports / name, source / name)
        args.source = source
        args.library_cache = Path(temporary) / "native"
        facts = build.build(args)

    # Publication renames the entire engine copy after this command returns.
    manifest = Path(facts.pop("ai_dir")) / build.MANIFEST_NAME
    facts["engine_dir"] = str(work.with_name("bot"))
    manifest.write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
