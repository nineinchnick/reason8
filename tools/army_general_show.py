"""Print the scores of runs of the army's general side by side (``scores.json``).

uv run python -m tools.army_general_show RUN... --split heldout --horizon 60s
"""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--horizon", default="60s")
    parser.add_argument("--scope", default="moved")
    arguments = parser.parse_args(argv)
    fields = ["moments", "stay", "visible", "hidden", "home", "visible_vs_stay", "hidden_vs_stay"]
    fields += ["enemy_actual", "enemy_now", "enemy_visible", "enemy_hidden", "enemy_home"]
    for run in arguments.runs:
        scores = json.loads((run / "scores.json").read_text())[arguments.split]
        print(f"{run.name} {arguments.scope} {arguments.horizon}")
        print("group".ljust(16) + "".join(name[:13].rjust(14) for name in fields))
        for group, entry in scores[arguments.scope][arguments.horizon].items():
            values = [entry.get(name) for name in fields]
            cells = [
                "-" if value is None else f"{value:.3f}" if abs(value) < 10 else f"{value:.0f}"
                for value in values
            ]
            print(group.ljust(16) + "".join(cell.rjust(14) for cell in cells))
        print("scouts", scores["scouts"])


if __name__ == "__main__":
    main()
