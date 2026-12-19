"""Measure how far each structure's middle stands from its base, for the library's table.

The engine's interface for AIs gives a unit's place as the middle of its body
(``Unit_getPos``), where the state export and the samples have its base. A structure
stands still and its middle is a fixed point of its body, so the library puts it back on
its base with one offset per unit type, turned by the structure's facing. This plays one
headless game in which the game's "Scenario Loadout" gadget places every structure type
of the game in each of the four facings, logs base and middle with
``tools/structure_middles.lua`` and writes the offsets in the body's own axes:

    uv run python -m tools.structure_middles --data-dir data/bar \\
        --game "Beyond All Reason test-32018-ad135b9" \\
        --out data/scratch/structure-middles

It writes ``ai/Reason8/reason8/structure_middles.txt`` (``--table``), which the build
copies into the AI's folder. Run it again after a game version that changes models or
collision volumes. The game takes about a minute and 5.5 GB.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from reason8.game.maps import encode_option
from reason8.game.unitdefs import game_unit_defs
from reason8.headless import run as headless_run
from reason8.paths import REPO_ROOT

WIDGET = Path(__file__).with_name("structure_middles.lua")
TABLE = REPO_ROOT / "ai" / "Reason8" / "reason8" / "structure_middles.txt"
MAP = "Supreme Isthmus v2.1"
#: The gadget's rotations of south, east, north and west, the engine's facings 0 to 3.
ROTATIONS = (0, 16384, 32767, -16384)
#: A cell of the grid the structures stand on: wider than the widest footprint (18
#: squares of 8), so that none is pushed aside by another.
CELL = 160
GRID_START = 400
QUIT_FRAME = 660
#: The map's animals, which the unit definitions list as standing still but which walk.
WILDLIFE = "critter_"
#: The frame whose middles the table takes; the widget logs a later one too.
MEASURED_FRAME = 60
#: How far, in map units, the offsets of one type's four facings may differ.
FACING_TOLERANCE = 0.05
#: How far, in map units, a middle must move between the logged frames to be reported.
MIDDLE_MOVED = 0.5
#: Offsets smaller than this are left out of the table: they are the base.
LEAST_OFFSET = 0.01

LINE = re.compile(
    r"\[R8\] middle (\d+) (\S+) (-?\d+) (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) (-?[\d.]+)\s*$"
)

type Offset = tuple[float, float]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--game", required=True)
    parser.add_argument("--engine-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="the game's folder")
    parser.add_argument("--table", type=Path, default=TABLE)
    args = parser.parse_args(argv)

    unit_defs = game_unit_defs(args.data_dir.resolve(), args.game)
    structures = sorted(
        name for name, unit in unit_defs.items() if unit.is_static and not name.startswith(WILDLIFE)
    )
    run_dir = args.out / "run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    script = args.out / "script.txt"
    script.write_text(start_script(structures, game=args.game), encoding="utf-8")
    played = headless_run.play(
        argparse.Namespace(
            data_dir=str(args.data_dir),
            engine_dir=str(args.engine_dir) if args.engine_dir else None,
            run_dir=str(run_dir),
            keep=True,
            speed=100,
            threads=1,
            timeout=900,
            widget=[str(WIDGET)],
            set=[],
            var=[],
            snapshots=False,
            snapshot_seconds=5,
            max_frame=0,
            out=None,
            target=str(script),
        )
    )
    lines = (run_dir / "infolog.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    measured = read_middles(lines)
    offsets, report = body_offsets(measured, structures)
    report["run"] = {key: played[key] for key in ("exit_code", "timed_out", "frames")}
    args.table.write_text(table_text(offsets, game=args.game), encoding="utf-8")
    print(json.dumps(report, indent=2))
    # types the game creates only in other modes (raptors, scavengers) are not measured
    return 1 if report["facings_disagree"] else 0


def start_script(structures: Iterable[str], *, game: str) -> str:
    """A game of two teams no AI plays, the first with every structure in every facing."""
    loadout = []
    places = ((structure, rotation) for structure in structures for rotation in ROTATIONS)
    columns = 40
    for index, (structure, rotation) in enumerate(places):
        row, column = divmod(index, columns)
        loadout.append(
            {
                "name": structure,
                "x": GRID_START + column * CELL,
                "y": 0,
                "z": GRID_START + row * CELL,
                "rot": rotation,
                "team": 0,
            }
        )
    teams = [
        f"\t[TEAM{team}] {{ Side=Armada; Handicap=0; AllyTeam={team}; TeamLeader=0; }}"
        for team in (0, 1)
    ]
    ais = [
        f"\t[AI{team}] {{ Host=0; IsFromDemo=0; Name=Null{team}; ShortName=NullAI; "
        f"Version=0.1; Team={team}; }}"
        for team in (0, 1)
    ]
    return "\n".join(
        [
            "[GAME]",
            "{",
            f"\tMapName={MAP};",
            f"\tGameType={game};",
            "\tGameStartDelay=0;",
            "\tStartPosType=3;",
            "\tMyPlayerName=Reason8Runner;",
            "\tIsHost=1;",
            "\tNumPlayers=1;",
            "\tNumUsers=1;",
            "\tHostIP=127.0.0.1;",
            "\tHostPort=0;",
            "\t[MODOPTIONS]",
            "\t{",
            "\t\tdeathmode=neverend;",
            # Legion is a faction players can pick, but the game has its units only with it
            "\t\texperimentallegionfaction=1;",
            f"\t\tscenariooptions={encode_option({'unitloadout': loadout})};",
            f"\t\tdebugcommands={QUIT_FRAME}:quitforce;",
            "\t}",
            "\t[ALLYTEAM0] { NumAllies=0; }",
            "\t[ALLYTEAM1] { NumAllies=0; }",
            *teams,
            *ais,
            "\t[PLAYER0] { IsFromDemo=0; Name=Reason8Runner; Team=0; Spectator=1; Rank=0; }",
            "}",
            "",
        ]
    )


def read_middles(lines: Iterable[str]) -> dict[int, list[tuple[str, int, Offset]]]:
    """Per logged frame: (unit type, facing, middle less base in the map's axes)."""
    measured: dict[int, list[tuple[str, int, Offset]]] = defaultdict(list)
    for line in lines:
        match = LINE.search(line)
        if match is None:
            continue
        frame, name, facing = int(match[1]), match[2], int(match[3])
        base_x, base_z, middle_x, middle_z = (float(match[n]) for n in range(4, 8))
        measured[frame].append((name, facing, (middle_x - base_x, middle_z - base_z)))
    return measured


def in_body_axes(offset: Offset, facing: int) -> Offset:
    """The map's offset in the body's axes (right, front), as the engine turns them: its
    front is south, east, north or west, and its right is (-front z, front x)."""
    front_x, front_z = ((0, 1), (1, 0), (0, -1), (-1, 0))[facing]
    right_x, right_z = -front_z, front_x
    dx, dz = offset
    return dx * right_x + dz * right_z, dx * front_x + dz * front_z


def body_offsets(
    measured: Mapping[int, Sequence[tuple[str, int, Offset]]], structures: Sequence[str]
) -> tuple[dict[str, Offset], dict]:
    """The offset of each type in the body's axes, and what the measurement shows."""
    placed = set(structures)
    by_type: dict[str, list[Offset]] = defaultdict(list)
    for name, facing, offset in measured.get(MEASURED_FRAME, []):
        if name in placed and 0 <= facing < len(ROTATIONS):
            by_type[name].append(in_body_axes(offset, facing))
    offsets: dict[str, Offset] = {}
    disagree = []
    for name, found in sorted(by_type.items()):
        right = sum(x for x, _ in found) / len(found)
        front = sum(z for _, z in found) / len(found)
        spread = max(math.dist((x, z), (right, front)) for x, z in found)
        # a unit some structures place next to themselves comes once per such structure
        if len(found) < len(ROTATIONS) or spread > FACING_TOLERANCE:
            disagree.append({"type": name, "facings": len(found), "spread": round(spread, 3)})
        offsets[name] = (right, front)
    later = {
        (name, facing): offset
        for frame, rows in measured.items()
        if frame != MEASURED_FRAME
        for name, facing, offset in rows
    }
    moved = sorted(
        {
            name
            for name, facing, offset in measured.get(MEASURED_FRAME, [])
            if name in placed
            and (name, facing) in later
            and math.dist(later[(name, facing)], offset) > MIDDLE_MOVED
        }
    )
    sizes = [math.hypot(*offset) for offset in offsets.values()]
    return offsets, {
        "types": len(structures),
        "measured": len(offsets),
        "not_measured": sorted(set(structures) - set(offsets)),
        "facings_disagree": disagree,
        "with_offset": sum(size >= LEAST_OFFSET for size in sizes),
        "largest_offset": round(max(sizes, default=0), 3),
        "middle_moved_later": moved,
    }


def table_text(offsets: Mapping[str, Offset], *, game: str) -> str:
    """The table as ai/native/StructureMiddles.h reads it."""
    rows = [
        f"{name} {right:.3f} {front:.3f}"
        for name, (right, front) in sorted(offsets.items())
        if math.hypot(right, front) >= LEAST_OFFSET
    ]
    return "\n".join(
        [
            "# Where each structure's middle stands from its base, in map units, along the",
            "# body's right and front: tools/structure_middles.py, measured in",
            f"# {game}. Types not listed have their middle on their base.",
            *rows,
            "",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
