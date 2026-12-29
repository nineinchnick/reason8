"""Parse scripted scenario files and render engine start scripts."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass

from reason8.bot.game import FRAMES_PER_MINUTE, SIDES, ai_fields, ai_options
from reason8.evaluation.scenario_measure import BOT_TEAM, ENEMY_TEAM, FRAMES_PER_SECOND
from reason8.game.maps import encode_option

ORDER_KINDS = ("move", "fight", "patrol")
#: The frames the start script turns cheats and god mode on at. The engine carries the two
#: commands out a second later (frame 30 in every game played), and an order given before
#: that is refused, so the first order comes no sooner than `FIRST_ORDER_SECOND`.
CHEAT_FRAME, GOD_MODE_FRAME = 1, 2
FIRST_ORDER_SECOND = 2


@dataclass(frozen=True)
class Order:
    """An order to every unit a team has at `second`: to `x`, `z`, in place of what the
    units were doing or (`queued`) after it."""

    second: float
    kind: str
    x: float
    z: float
    queued: bool


@dataclass(frozen=True)
class ScenarioTeam:
    side: str
    start: tuple[float, float]
    units: tuple[tuple[str, float, float], ...]  # unit type, x, z
    orders: tuple[Order, ...] = ()


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    map_name: str
    minutes: float
    bot: ScenarioTeam
    enemy: ScenarioTeam

    @property
    def frames(self) -> int:
        return round(self.minutes * FRAMES_PER_MINUTE)


class ScenarioError(ValueError):
    """A scenario file that cannot be played, and why."""


def parse_scenario(name: str, text: str) -> Scenario:
    """The scenario of a file's text; `ScenarioError` says what is wrong with it."""
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ScenarioError(str(error)) from error
    map_name, minutes = document.get("map"), document.get("minutes")
    if not isinstance(map_name, str) or not map_name:
        raise ScenarioError("map: the map's name is missing")
    if not isinstance(minutes, int | float) or minutes <= 0:
        raise ScenarioError("minutes: the game time is missing")
    scenario = Scenario(
        name=name,
        description=str(document.get("description", "")),
        map_name=map_name,
        minutes=float(minutes),
        bot=_team(document.get("bot"), "bot"),
        enemy=_team(document.get("enemy"), "enemy"),
    )
    if scenario.bot.orders:
        raise ScenarioError("bot.orders: the bot gives its own orders")
    late = [order.second for order in scenario.enemy.orders if order.second >= minutes * 60]
    if late:
        raise ScenarioError(f"enemy.orders: second {late[0]:g} is after the game's end")
    return scenario


def unit_loadout(scenario: Scenario) -> list[dict]:
    """The scenario's units as the game's "Scenario Loadout" gadget reads them."""
    return [
        {"name": name, "x": x, "y": 0, "z": z, "rot": 0, "team": team}
        for team, scenario_team in ((BOT_TEAM, scenario.bot), (ENEMY_TEAM, scenario.enemy))
        for name, x, z in scenario_team.units
    ]


def orders_setting(scenario: Scenario) -> str:
    """The enemy's orders as the orders widget reads them from its setting."""
    return "|".join(
        f"{round(order.second * FRAMES_PER_SECOND)},{ENEMY_TEAM},{order.kind},"
        f"{order.x:g},{order.z:g},{int(order.queued)}"
        for order in scenario.enemy.orders
    )


def scenario_script(
    scenario: Scenario,
    *,
    game: str,
    ai: str,
    seed: int,
    options: Mapping[str, str] | None = None,
) -> str:
    """The start script: the evaluated AI's team with the scenario's units, the enemy's team
    held by NullAI, and a spectating host in god mode."""
    teams = []
    for team, scenario_team in ((BOT_TEAM, scenario.bot), (ENEMY_TEAM, scenario.enemy)):
        teams.append(
            f"\t[TEAM{team}] {{ Side={scenario_team.side}; Handicap=0; AllyTeam={team}; "
            f"TeamLeader=0; StartPosX={round(scenario_team.start[0])}; "
            f"StartPosZ={round(scenario_team.start[1])}; }}"
        )
    debug_commands = "|".join(
        [
            f"{CHEAT_FRAME}:cheat 1",
            f"{GOD_MODE_FRAME}:godmode 3",
            f"{scenario.frames}:quitforce",
        ]
    )
    return "\n".join(
        [
            "[GAME]",
            "{",
            f"\tMapName={scenario.map_name};",
            f"\tGameType={game};",
            "\tGameStartDelay=0;",
            "\tStartPosType=3;",
            "\tRecordDemo=1;",
            "\tMyPlayerName=Reason8Runner;",
            "\tIsHost=1;",
            f"\tFixedRNGSeed={seed};",
            "\tNumPlayers=1;",
            "\tNumUsers=1;",
            "\tHostIP=127.0.0.1;",
            "\tHostPort=0;",
            "\t[MODOPTIONS]",
            "\t{",
            "\t\tdeathmode=neverend;",
            f"\t\tscenariooptions={encode_option({'unitloadout': unit_loadout(scenario)})};",
            f"\t\tdebugcommands={debug_commands};",
            "\t}",
            "\t[ALLYTEAM0] { NumAllies=0; }",
            "\t[ALLYTEAM1] { NumAllies=0; }",
            *teams,
            f"\t[AI{BOT_TEAM}] {{ Host=0; IsFromDemo=0; Name={ai}; {ai_fields(ai)} "
            f"Team={BOT_TEAM};{ai_options(options or {})} }}",
            f"\t[AI{ENEMY_TEAM}] {{ Host=0; IsFromDemo=0; Name=Scripted; ShortName=NullAI; "
            f"Version=0.1; Team={ENEMY_TEAM}; }}",
            "\t[PLAYER0] { IsFromDemo=0; Name=Reason8Runner; Team=0; Spectator=1; Rank=0; }",
            "}",
            "",
        ]
    )


def _place(value: object, what: str) -> tuple[float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(number, int | float) for number in value)
    ):
        raise ScenarioError(f"{what}: expected [x, z], got {value!r}")
    return float(value[0]), float(value[1])


def _team(document: object, what: str) -> ScenarioTeam:
    if not isinstance(document, dict):
        raise ScenarioError(f"no [{what}] section")
    side = document.get("side")
    if side not in SIDES:
        raise ScenarioError(f"{what}.side: expected one of {', '.join(SIDES)}, got {side!r}")
    units = []
    for unit in document.get("units", []):
        if not isinstance(unit, list) or len(unit) != 3 or not isinstance(unit[0], str):
            raise ScenarioError(f'{what}.units: expected ["unit type", x, z], got {unit!r}')
        units.append((unit[0].lower(), *_place(unit[1:], f"{what}.units {unit[0]}")))
    if not units:
        raise ScenarioError(f"{what}.units is empty")
    orders = []
    for order in document.get("orders", []):
        kind, second, path = order.get("order"), order.get("second"), order.get("path")
        if kind not in ORDER_KINDS:
            raise ScenarioError(f"{what}.orders: order is one of {', '.join(ORDER_KINDS)}")
        if not isinstance(second, int | float) or second < FIRST_ORDER_SECOND:
            raise ScenarioError(
                f"{what}.orders: second must be a number of at least {FIRST_ORDER_SECOND}"
            )
        if not isinstance(path, list) or not path:
            raise ScenarioError(f"{what}.orders: path is a list of [x, z] places")
        for index, place in enumerate(path):
            x, z = _place(place, f"{what}.orders path")
            orders.append(Order(float(second), kind, x, z, queued=index > 0))
    return ScenarioTeam(
        side, _place(document.get("start"), f"{what}.start"), tuple(units), tuple(orders)
    )
