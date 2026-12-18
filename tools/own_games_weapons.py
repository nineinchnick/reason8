"""Write the weapon table of a game version: what each weapon number of its state export is.

Usage::

    uv run python tools/own_games_weapons.py GAME [--engine-dir DIR]

Loads the game once in the headless engine, two teams held by NullAI on Supreme Isthmus,
with ``reason8_weapon_names.lua``, which writes the table and quits before the first
frame, and copies its two files to `reason8.army.own_games.chains.weapon_folder`, where
the scoring reads them (`chains.read_weapons`). The map does not matter: the weapons are
the game's.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from reason8 import cli
from reason8.army.own_games import chains
from reason8.paths import data_dir

MAP = "Supreme Isthmus v2.1"
NULL_AI = "ShortName=NullAI; Version=0.1;"
FRAMES = 300
SCRIPT = Path(__file__).parents[1] / "reason8" / "headless" / "startscripts" / "ai_vs_ai.txt"
WIDGET = Path(__file__).parents[1] / "reason8" / "headless" / "widgets" / "reason8_weapon_names.lua"


def main(game: str, engine_dir: Path | None) -> None:
    data = data_dir()
    folder = chains.weapon_folder(data / "bar", game)
    scratch = data / "scratch" / "weapon-tables"
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as run_dir:
        arguments = [
            "headless",
            "run",
            str(SCRIPT),
            "--data-dir",
            str(data / "bar"),
            "--widget",
            str(WIDGET),
            "--keep",
            "--run-dir",
            run_dir,
            "--timeout",
            "300",
            *("--var", f"MAP={MAP}", "--var", f"GAME={game}", "--var", "SEED=1"),
            *("--var", f"FRAMES={FRAMES}", "--var", f"AI0={NULL_AI}", "--var", f"AI1={NULL_AI}"),
            *(("--engine-dir", str(engine_dir)) if engine_dir else ()),
        ]
        if cli.main(arguments):
            raise SystemExit(f"the engine run for {game}'s weapons failed, in {run_dir}")
        written = Path(run_dir) / "LuaUI" / "Config"
        folder.mkdir(parents=True, exist_ok=True)
        for name in (chains.NAMES_FILE, chains.UNIT_WEAPONS_FILE):
            if not (written / name).is_file():
                raise SystemExit(f"the engine wrote no {name} for {game} in {run_dir}")
            shutil.copyfile(written / name, folder / name)
    print(f"wrote {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("game")
    parser.add_argument("--engine-dir", type=Path)
    parsed = parser.parse_args()
    main(parsed.game, parsed.engine_dir)
