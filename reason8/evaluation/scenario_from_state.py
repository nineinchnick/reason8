"""Write a scenario from the state of one of the bot's games at a minute.

Usage::

    # the base team 4 had at 11:00 of an evaluation game, and as the enemy the army of
    # teams 12 and 13 then, as much of it as the bot's own army is worth, attacking at 45 s
    uv run reason8 eval scenario-from-state data/eval/<run>/001-a/state.jsonl.gz \\
        --data-dir data/bar --team 4 --minute 11 \\
        --enemy-team 12 --enemy-team 13 --enemy-at 6900 4900 \\
        --enemy-path 5720,6184 4595,7440 --enemy-second 45 --minutes 5 \\
        --description "A push on the bot's front at a mid-game army size" \\
        --out reason8/evaluation/scenarios/push_on_front.toml

A base of the middle of a game is too large to write by hand, so this takes one from a game
the bot played (`reason8 eval games` keeps each game's state): every finished unit `--team`
has at `--minute`, structures where they were built and the others where they stand. The
result is a scenario file like any other (`reason8 eval scenario`), to be edited by hand
where the situation should differ.

The enemy is an army of units, not a base: the fighters `--enemy-team` (repeatable) has at
that minute, oldest first, until they are worth `--enemy-value` (by default what the bot's
own fighters are worth: metal plus a sixtieth of energy), set down in a block around
`--enemy-at` and sent along `--enemy-path` with fight orders at `--enemy-second`.

What a scenario does not carry over from the game: the units' health and the ones under
construction, the team's stock of metal and energy (it starts with the game's opening
stock), wrecks, what the units were doing, and the allies. The bot's team becomes team 0,
alone against the enemy.

Only games of AIs are taken: a state file of a replay (its header says so) is refused,
since a scenario file is committed and players' games are not ours to publish.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from reason8.evaluation.scenario import (
    FIRST_ORDER_SECOND,
    ORDER_KINDS,
    ScenarioError,
    parse_scenario,
    unit_value,
)
from reason8.game.unitdefs import UnitDef, game_unit_defs
from reason8.headless.state import read_records

FRAMES_PER_MINUTE = 30 * 60
#: Map units between the enemy's units in their block.
ENEMY_SPACING = 48
#: The faction of a unit type, by the start of its name.
SIDE_OF_PREFIX = {"arm": "Armada", "cor": "Cortex", "leg": "Legion"}


@dataclass
class StateUnit:
    unit_id: int
    name: str
    team: int
    x: float
    z: float
    created_frame: int
    static: bool
    builder: bool
    finished: bool = False

    @property
    def fighter(self) -> bool:
        return not self.static and not self.builder


@dataclass
class StateAt:
    """A game's state at a frame: its map and game version, and every unit standing."""

    map_name: str
    game: str
    units: dict[int, StateUnit] = field(default_factory=dict)
    first_unit: dict[int, StateUnit] = field(default_factory=dict)  # by team: its commander

    def of_team(self, team: int) -> list[StateUnit]:
        """The team's finished units, structures first, then by type and place."""
        units = [unit for unit in self.units.values() if unit.team == team and unit.finished]
        return sorted(units, key=lambda unit: (not unit.static, unit.name, unit.x, unit.z))


def state_at(state_path: Path, frame: int) -> StateAt:
    """The state of a game at `frame`, from its state file."""
    names: dict[int, str] = {}
    static: set[int] = set()
    builders: set[int] = set()
    state: StateAt | None = None
    # with the snapshots: the position lines are among them
    for record in read_records(state_path, snapshots=True):
        kind = record["t"]
        if kind == "header":
            if record.get("replay"):
                raise SystemExit(
                    f"{state_path.name} is the state of a replay: scenarios are made from "
                    "games of AIs only"
                )
            names = {int(unit_def_id): name for unit_def_id, name in record["unitdefs"].items()}
            static = set(record.get("static", ()))
            builders = set(record.get("builders", ()))
            state = StateAt(record["map"], record["game"])
            continue
        if state is None:
            continue
        if record.get("f", 0) > frame:
            break  # the lines are in the order of their frames
        if kind == "created":
            unit = StateUnit(
                record["u"],
                names.get(record["d"], ""),
                record["team"],
                record["x"],
                record["z"],
                record["f"],
                record["d"] in static,
                record["d"] in builders,
            )
            state.units[unit.unit_id] = unit
            state.first_unit.setdefault(unit.team, unit)
        elif kind == "finished" and record["u"] in state.units:
            state.units[record["u"]].finished = True
        elif kind == "given" and record["u"] in state.units:
            state.units[record["u"]].team = record["team"]
        elif kind == "destroyed":
            state.units.pop(record["u"], None)
        elif kind == "p":
            for unit_id, x, z, *_ in record["units"]:
                if unit_id in state.units:
                    state.units[unit_id].x, state.units[unit_id].z = x, z
    if state is None:
        raise SystemExit(f"{state_path.name} has no header")
    return state


def side_of(units: Sequence[StateUnit], what: str) -> str:
    for unit in units:
        if unit.name[:3] in SIDE_OF_PREFIX:
            return SIDE_OF_PREFIX[unit.name[:3]]
    raise SystemExit(f"{what} has no unit of a known faction")


def enemy_army(
    state: StateAt, teams: Sequence[int], value: float, unit_defs: Mapping[str, UnitDef]
) -> list[StateUnit]:
    """The fighters of `teams`, oldest first, until they are worth `value`."""
    fighters = sorted(
        (
            unit
            for unit in state.units.values()
            if unit.team in teams and unit.finished and unit.fighter
        ),
        key=lambda unit: (unit.created_frame, unit.unit_id),
    )
    army, worth = [], 0.0
    for unit in fighters:
        if worth >= value:
            break
        army.append(unit)
        worth += unit_value(unit_defs.get(unit.name))
    return army


def block(count: int, centre: tuple[float, float]) -> list[tuple[float, float]]:
    """`count` places in rows around `centre`, `ENEMY_SPACING` apart."""
    columns = max(1, math.ceil(math.sqrt(count)))
    rows = math.ceil(count / columns)
    return [
        (
            round(centre[0] + (index % columns - (columns - 1) / 2) * ENEMY_SPACING),
            round(centre[1] + (index // columns - (rows - 1) / 2) * ENEMY_SPACING),
        )
        for index in range(count)
    ]


def _units_text(units: Sequence[tuple[str, float, float]]) -> list[str]:
    return ["units = [", *(f'    ["{name}", {x:g}, {z:g}],' for name, x, z in units), "]"]


def scenario_text(
    *,
    description: str,
    comment: Sequence[str],
    map_name: str,
    minutes: float,
    bot_side: str,
    bot_start: tuple[float, float],
    bot_units: Sequence[tuple[str, float, float]],
    enemy_side: str,
    enemy_start: tuple[float, float],
    enemy_units: Sequence[tuple[str, float, float]],
    order: str,
    second: float,
    path: Sequence[tuple[float, float]],
) -> str:
    """The text of a scenario file."""
    places = ", ".join(f"[{x:g}, {z:g}]" for x, z in path)
    return "\n".join(
        [
            *(f"# {line}".rstrip() for line in comment),
            "",
            f"description = {json.dumps(description)}",
            f'map = "{map_name}"',
            f"minutes = {minutes:g}",
            "",
            "[bot]",
            f'side = "{bot_side}"',
            f"start = [{bot_start[0]:g}, {bot_start[1]:g}]",
            *_units_text(bot_units),
            "",
            "[enemy]",
            f'side = "{enemy_side}"',
            f"start = [{enemy_start[0]:g}, {enemy_start[1]:g}]",
            *_units_text(enemy_units),
            "",
            "[[enemy.orders]]",
            f"second = {second:g}",
            f'order = "{order}"',
            f"path = [{places}]",
            "",
        ]
    )


def _path_place(text: str) -> tuple[float, float]:
    try:
        x, z = text.split(",")
        return float(x), float(z)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Z, got {text!r}") from None


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("state", type=Path, help="the state file of a game of AIs")
    parser.add_argument("--data-dir", required=True, help="content dir, for the unit types")
    parser.add_argument("--team", type=int, required=True, help="the team whose base is taken")
    parser.add_argument("--minute", type=float, required=True, help="the game minute taken")
    parser.add_argument(
        "--enemy-team",
        type=int,
        action="append",
        required=True,
        help="a team whose fighters at that minute are the enemy's army (repeatable)",
    )
    parser.add_argument(
        "--enemy-value",
        type=float,
        help="how much of that army is taken, by value (default: the bot's own fighters')",
    )
    parser.add_argument(
        "--enemy-at", type=float, nargs=2, required=True, metavar=("X", "Z"), help="its place"
    )
    parser.add_argument(
        "--enemy-path",
        type=_path_place,
        nargs="+",
        required=True,
        metavar="X,Z",
        help="the places it is sent to, one after the other",
    )
    parser.add_argument("--enemy-order", choices=ORDER_KINDS, default="fight")
    parser.add_argument(
        "--enemy-second", type=float, default=45, help="the game second it is sent at"
    )
    parser.add_argument("--minutes", type=float, default=5, help="the scenario's game time")
    parser.add_argument("--description", required=True, help="the scenario in a sentence")
    parser.add_argument("--out", type=Path, required=True, help="the scenario file to write")


def run(args: argparse.Namespace) -> int:
    state = state_at(args.state, round(args.minute * FRAMES_PER_MINUTE))
    unit_defs = game_unit_defs(Path(args.data_dir).resolve(), state.game)
    bot_units = state.of_team(args.team)
    if not bot_units or args.team not in state.first_unit:
        raise SystemExit(f"team {args.team} has no finished unit at minute {args.minute:g}")
    if args.enemy_second < FIRST_ORDER_SECOND:
        raise SystemExit(f"--enemy-second must be at least {FIRST_ORDER_SECOND}")
    own_value = sum(unit_value(unit_defs.get(unit.name)) for unit in bot_units if unit.fighter)
    wanted = own_value if args.enemy_value is None else args.enemy_value
    army = enemy_army(state, args.enemy_team, wanted, unit_defs)
    if not army:
        raise SystemExit("the enemy teams have no fighters at that minute")
    army_value = sum(unit_value(unit_defs.get(unit.name)) for unit in army)
    commander = state.first_unit[args.team]
    enemy_commander = state.first_unit[args.enemy_team[0]]
    fighters = sum(1 for unit in bot_units if unit.fighter)
    structures = sum(1 for unit in bot_units if unit.static)
    text = scenario_text(
        description=args.description,
        comment=[
            f"{args.description}.",
            "",
            f"Written by `reason8 eval scenario-from-state` from minute {args.minute:g} of a",
            "game between AIs.",
            f"The bot's team: {len(bot_units)} units, {structures} of them structures and",
            f"{fighters} fighters worth {own_value:,.0f}. The enemy: {len(army)} fighters",
            f"worth {army_value:,.0f}, sent at {args.enemy_second:g} s.",
        ],
        map_name=state.map_name,
        minutes=args.minutes,
        bot_side=side_of(bot_units, f"team {args.team}"),
        bot_start=(commander.x, commander.z),
        bot_units=[(unit.name, unit.x, unit.z) for unit in bot_units],
        enemy_side=side_of(army, "the enemy's army"),
        enemy_start=(enemy_commander.x, enemy_commander.z),
        enemy_units=[
            (unit.name, x, z)
            for unit, (x, z) in zip(army, block(len(army), tuple(args.enemy_at)), strict=True)
        ],
        order=args.enemy_order,
        second=args.enemy_second,
        path=args.enemy_path,
    )
    try:
        parse_scenario(args.out.stem, text)
    except ScenarioError as error:
        raise SystemExit(f"the scenario would not play: {error}") from error
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(
        f"{args.out}: {len(bot_units)} units of team {args.team} ({fighters} fighters worth "
        f"{own_value:,.0f}) against {len(army)} fighters worth {army_value:,.0f}"
    )
    return 0
