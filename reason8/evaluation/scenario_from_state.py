"""Write a scenario from the state of one of the bot's games at a minute.

Usage::

    # the base team 4 had at 11:00 of an evaluation game, and as the enemy the army of
    # teams 12 and 13 then, as much of it as the bot's own army is worth, attacking at 45 s
    uv run reason8 eval scenario-from-state data/eval/<run>/001-a/state.jsonl.gz \\
        --data-dir data/bar --team 4 --minute 11 --layout 1v1 \\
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
stock), wrecks, what the units were doing, and unselected allies. In the default 8v8
layout (with optional ``--extra-team``) the active seat(s) stay in their 8v8 slots while
unused seats hold passive ``NullAI``; when ``seat`` is set in an 8v8 scenario, the map's
recommended 8v8 start spot sets ``StartPosX``/``StartPosZ`` (while ``start`` is kept for
nearest-seat resolution if ``seat`` is omitted, or for ``--layout 1v1``).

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
    DEFAULT_LAYOUT,
    FIRST_ORDER_SECOND,
    LAYOUT_8V8,
    LAYOUTS,
    ORDER_KINDS,
    ScenarioError,
    parse_scenario,
    unit_value,
)
from reason8.evaluation.scenario_measure import POSITION_RECORD, SNAPSHOT_RECORD
from reason8.evaluation.unit_files import evaluation_unit_defs
from reason8.evaluation.unit_roles import is_combat_fighter
from reason8.game.unitdefs import UnitDef
from reason8.headless.state import read_records

FRAMES_PER_MINUTE = 30 * 60
#: Map units (elmos) between the enemy's units in their block.
ENEMY_SPACING_ELMOS = 48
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
    finished: bool = False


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


@dataclass(frozen=True, kw_only=True)
class ExtractedTeam:
    """A team extracted from a state export, ready to render into a scenario section."""

    seat: int | None
    side: str
    start: tuple[float, float]
    units: tuple[tuple[str, float, float], ...]


def state_at(state_path: Path, frame: int) -> StateAt:
    """The state of a game at `frame`, from its state file."""
    names: dict[int, str] = {}
    static: set[int] = set()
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
            state = StateAt(record["map"], record["game"])
            continue
        if state is None:
            continue
        if record.get("f", 0) > frame:
            break  # the lines are in the order of their frames
        match kind:
            case "created":
                unit = StateUnit(
                    unit_id=record["u"],
                    name=names.get(record["d"], ""),
                    team=record["team"],
                    x=record["x"],
                    z=record["z"],
                    created_frame=record["f"],
                    static=record["d"] in static,
                )
                state.units[unit.unit_id] = unit
                state.first_unit.setdefault(unit.team, unit)
            case "finished" if record["u"] in state.units:
                state.units[record["u"]].finished = True
            case "given" if record["u"] in state.units:
                state.units[record["u"]].team = record["team"]
            case "destroyed":
                state.units.pop(record["u"], None)
            case _ if kind == SNAPSHOT_RECORD:
                for unit_id, _unit_def_id, _team, x, z, *_ in record["units"]:
                    if unit_id in state.units:
                        state.units[unit_id].x, state.units[unit_id].z = x, z
            case _ if kind == POSITION_RECORD:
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
            if unit.team in teams and unit.finished and is_fighter(unit, unit_defs)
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


def is_fighter(unit: StateUnit, unit_defs: Mapping[str, UnitDef]) -> bool:
    definition = unit_defs.get(unit.name)
    return definition is not None and is_combat_fighter(definition)


def block(count: int, centre: tuple[float, float]) -> list[tuple[float, float]]:
    """`count` places in rows around `centre`, `ENEMY_SPACING_ELMOS` apart."""
    columns = max(1, math.ceil(math.sqrt(count)))
    rows = math.ceil(count / columns)
    return [
        (
            round(centre[0] + (index % columns - (columns - 1) / 2) * ENEMY_SPACING_ELMOS),
            round(centre[1] + (index // columns - (rows - 1) / 2) * ENEMY_SPACING_ELMOS),
        )
        for index in range(count)
    ]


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
    layout: str = DEFAULT_LAYOUT,
    bot_seat: int | None = None,
    extra_bots: Sequence[ExtractedTeam] = (),
    enemy_seat: int | None = None,
) -> str:
    """The text of a scenario file.

    In 8v8 scenarios where ``seat`` is set, the map's recommended 8v8 start spot sets
    ``StartPosX``/``StartPosZ`` in the start script; ``start`` is written for nearest-seat
    fallback (if ``seat`` is later removed) and for ``1v1`` scenarios.
    """
    places = ", ".join(f"[{x:g}, {z:g}]" for x, z in path)
    header = [
        *(f"# {line}".rstrip() for line in comment),
        "",
        f"description = {json.dumps(description)}",
        f'map = "{map_name}"',
        f"minutes = {minutes:g}",
    ]
    if layout != DEFAULT_LAYOUT:
        header.append(f'layout = "{layout}"')

    primary = ExtractedTeam(seat=bot_seat, side=bot_side, start=bot_start, units=tuple(bot_units))
    bot_heading = "[[bots]]" if extra_bots else "[bot]"
    bot_sections = [
        line for team in (primary, *extra_bots) for line in _team_section(bot_heading, team)
    ]
    enemy = ExtractedTeam(
        seat=enemy_seat, side=enemy_side, start=enemy_start, units=tuple(enemy_units)
    )
    enemy_section = [
        *_team_section("[enemy]", enemy),
        "",
        "[[enemy.orders]]",
        f"second = {second:g}",
        f'order = "{order}"',
        f"path = [{places}]",
        "",
    ]
    return "\n".join([*header, *bot_sections, *enemy_section])


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("state", type=Path, help="the state file of a game of AIs")
    parser.add_argument("--data-dir", required=True, help="content dir, for the unit types")
    parser.add_argument("--team", type=int, required=True, help="the team whose base is taken")
    parser.add_argument(
        "--extra-team",
        type=int,
        action="append",
        default=[],
        help="an additional allied team to include under [[bots]] (requires --layout 8v8)",
    )
    parser.add_argument(
        "--layout",
        choices=LAYOUTS,
        default=DEFAULT_LAYOUT,
        help="start-script layout to write ('8v8' by default, or '1v1' for legacy drills)",
    )
    parser.add_argument(
        "--enemy-seat",
        type=int,
        default=None,
        help="enemy 8v8 seat index (default: first --enemy-team when --layout 8v8)",
    )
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
    unit_defs = evaluation_unit_defs(Path(args.data_dir).resolve(), state.game)
    layout = args.layout
    extra_teams = list(args.extra_team)
    if extra_teams and layout != LAYOUT_8V8:
        raise SystemExit('--extra-team requires --layout "8v8"')
    all_bot_teams = [args.team, *extra_teams]
    if len(all_bot_teams) != len(set(all_bot_teams)):
        raise SystemExit("duplicate bot team IDs in --team / --extra-team")
    bot_groups: list[ExtractedTeam] = []
    all_bot_units: list[StateUnit] = []
    for team_id in all_bot_teams:
        units = state.of_team(team_id)
        if not units or team_id not in state.first_unit:
            raise SystemExit(f"team {team_id} has no finished unit at minute {args.minute:g}")
        commander = state.first_unit[team_id]
        all_bot_units.extend(units)
        bot_groups.append(
            ExtractedTeam(
                seat=team_id if layout == LAYOUT_8V8 else None,
                side=side_of(units, f"team {team_id}"),
                start=(commander.x, commander.z),
                units=tuple((unit.name, unit.x, unit.z) for unit in units),
            )
        )
    if args.enemy_second < FIRST_ORDER_SECOND:
        raise SystemExit(f"--enemy-second must be at least {FIRST_ORDER_SECOND}")
    own_army = [unit for unit in all_bot_units if is_fighter(unit, unit_defs)]
    own_value = sum(unit_value(unit_defs.get(unit.name)) for unit in own_army)
    wanted = own_value if args.enemy_value is None else args.enemy_value
    army = enemy_army(state, args.enemy_team, wanted, unit_defs)
    if not army:
        raise SystemExit("the enemy teams have no fighters at that minute")
    first_enemy_team = args.enemy_team[0]
    enemy_commander = state.first_unit.get(first_enemy_team)
    if enemy_commander is None:
        raise SystemExit(f"enemy team {first_enemy_team} has no unit by minute {args.minute:g}")
    army_value = sum(unit_value(unit_defs.get(unit.name)) for unit in army)
    structures = sum(1 for unit in all_bot_units if unit.static)
    primary = bot_groups[0]
    enemy_seat = args.enemy_seat
    if enemy_seat is None and layout == LAYOUT_8V8:
        enemy_seat = first_enemy_team
    team_label = (
        f"teams {', '.join(str(team_id) for team_id in all_bot_teams)}"
        if len(all_bot_teams) > 1
        else f"team {args.team}"
    )
    text = scenario_text(
        description=args.description,
        comment=[
            f"{args.description}.",
            "",
            f"Written by `reason8 eval scenario-from-state` from minute {args.minute:g} of a",
            "game between AIs.",
            (
                f"The bot's {team_label}: {len(all_bot_units)} units, "
                f"{structures} of them structures and"
            ),
            f"{len(own_army)} fighters worth {own_value:,.0f}. The enemy: {len(army)} fighters",
            f"worth {army_value:,.0f}, sent at {args.enemy_second:g} s.",
        ],
        map_name=state.map_name,
        minutes=args.minutes,
        bot_side=primary.side,
        bot_start=primary.start,
        bot_units=primary.units,
        enemy_side=side_of(army, "the enemy's army"),
        enemy_start=(enemy_commander.x, enemy_commander.z),
        enemy_units=[
            (unit.name, x, z)
            for unit, (x, z) in zip(army, block(len(army), tuple(args.enemy_at)), strict=True)
        ],
        order=args.enemy_order,
        second=args.enemy_second,
        path=args.enemy_path,
        layout=layout,
        bot_seat=primary.seat,
        extra_bots=bot_groups[1:],
        enemy_seat=enemy_seat,
    )
    try:
        parse_scenario(args.out.stem, text)
    except ScenarioError as error:
        raise SystemExit(f"the scenario would not play: {error}") from error
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(
        f"{args.out}: {len(all_bot_units)} units of {team_label} ({len(own_army)} fighters worth "
        f"{own_value:,.0f}) against {len(army)} fighters worth {army_value:,.0f}"
    )
    return 0


def _team_section(heading: str, team: ExtractedTeam) -> list[str]:
    lines = ["", heading]
    if team.seat is not None:
        lines.append(f"seat = {team.seat}")
    lines.extend(
        [
            f'side = "{team.side}"',
            f"start = [{team.start[0]:g}, {team.start[1]:g}]",
            *_units_text(team.units),
        ]
    )
    return lines


def _units_text(units: Sequence[tuple[str, float, float]]) -> list[str]:
    return ["units = [", *(f'    ["{name}", {x:g}, {z:g}],' for name, x, z in units), "]"]


def _path_place(text: str) -> tuple[float, float]:
    try:
        x, z = text.split(",")
        return float(x), float(z)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected X,Z, got {text!r}") from None
