"""Export a full-game general with the baseline's learned retreat for clamp_game_time=off."""

import argparse
import json
import shutil
from pathlib import Path

import torch

from reason8.army.general_data import HORIZONS
from reason8.bot.build import army_general_files
from tools import export_army_general
from tools.full_game_general import LAST_FRAME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--memory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True)
    export_army_general.export(args.out, args.run, args.packed, memory=args.memory)
    path = args.out / "manifest.json"
    manifest = json.loads(path.read_text())
    # The native format checks the legacy clamp setting even when the game option is off.
    manifest["training_settings"] = {
        **manifest["settings"],
        "last_frame": LAST_FRAME,
        "end_frame": LAST_FRAME + HORIZONS[-1],
    }
    retreat = json.loads((args.baseline / "manifest.json").read_text())["retreat"]
    for key in ("trees", "units"):
        shutil.copyfile(args.baseline / retreat[key]["file"], args.out / retreat[key]["file"])
    manifest["retreat"] = {**retreat, "cut": 0.80}
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    army_general_files(args.out)
    print(export_army_general.check(args.out))


if __name__ == "__main__":
    main()
