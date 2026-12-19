"""Measure how far each unit type's middle lies from its base and write
`reason8/bot/unit_middles.json`, which `reason8 bot check` reads.

    uv run python tools/unit_middles.py ENGINE_DIR OUT_DIR

Plays one 10-minute game, Reason8 with the general against BARb on Supreme Isthmus,
seed 1, with the widget `tools/widgets/reason8_unit_middles.lua` on the spectating host.
The widget reads both points of every unit at every position line of the state export;
the gap of a type is the larger horizontal difference, at most over the game. ENGINE_DIR
is an engine copy with Reason8 built in (`reason8 bot build --engine-copy`).
"""

import argparse
import json
import math
from pathlib import Path

from reason8.bot.general_inputs import UNIT_MIDDLES
from reason8.evaluation import games
from reason8.headless import run as headless_run

WIDGET = Path(__file__).parent / "widgets" / "reason8_unit_middles.lua"
MAP = "Supreme Isthmus v2.1"
GAME = "Beyond All Reason test-32018-ad135b9"
DATA = Path("data/bar")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    arguments = parser.parse_args()
    played = play(arguments.engine_dir, arguments.out_dir)
    gaps = read_gaps(played / "run" / "infolog.txt")
    if not gaps:
        raise SystemExit(f"the game in {played} wrote no gaps: {UNIT_MIDDLES} is kept")
    UNIT_MIDDLES.write_text(json.dumps({"description": describe(), "gaps": gaps}, indent=1) + "\n")


def play(engine_dir: Path, out_dir: Path) -> Path:
    """The game's folder, played with the widget installed."""
    play_with_widget = headless_run.play

    def with_widget(args):
        args.widget = [str(WIDGET)]
        return play_with_widget(args)

    headless_run.play = with_widget
    spec = games.game_specs([1], "Reason8", "BARb", ("Armada", "Cortex"))[0]
    games.require_installed_ais(engine_dir, spec.ais)
    result = games.play_game(
        spec,
        out_dir=out_dir,
        map_name=MAP,
        game=GAME,
        data_dir=DATA,
        engine_dir=engine_dir,
        minutes=10,
        timeout=1800,
        unit_defs=games.game_unit_defs(DATA, GAME),
        options={"army_control": "general", "general_retreat": "learned"},
    )
    if not result["ok"]:
        raise SystemExit(f"the game in {out_dir} failed: {result['run']}")
    return out_dir / spec.name


def read_gaps(infolog: Path) -> dict[str, float]:
    """Each type's gap at the widget's last report, rounded up to 0.01 map units. The widget
    prints a rounded number, so the gap is taken as up to half its last digit more."""
    last: dict[str, tuple[int, float]] = {}
    for line in infolog.read_text(errors="replace").splitlines():
        if "[R8MID]" not in line:
            continue
        frame, name, _, _, _, largest, _ = line.split("[R8MID]")[1].split()
        if int(frame) >= last.get(name, (0, 0.0))[0]:
            last[name] = (int(frame), float(largest) + _half_last_digit(largest))
    return {name: math.ceil(gap * 100) / 100 for name, (_, gap) in sorted(last.items())}


def _half_last_digit(printed: str) -> float:
    _, _, decimals = printed.partition(".")
    return 0.5 * 10 ** -len(decimals)


def describe() -> str:
    return (
        "How far each unit type's middle point (the AI interface's Unit_getPos) lay from"
        " its base point (the state export's Spring.GetUnitPosition), the larger of the"
        f" two horizontal axes, at most over every position line of one game: {MAP}, seed"
        f" 1, 10 minutes, Reason8 against BARb, game {GAME}. Rounded up to 0.01 map units"
        " from the widget's printed number, taken as up to half its last digit larger."
        " Written by tools/unit_middles.py."
    )


if __name__ == "__main__":
    main()
