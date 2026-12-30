"""Parse scripted scenario files, resolve 8v8/1v1 seats, and render engine start scripts."""

from __future__ import annotations

import math
import textwrap
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from string import Template

from reason8.bot.game import (
    FRAMES_PER_MINUTE,
    SIDES,
    ai_fields,
    ai_options,
    team_game_layout,
)
from reason8.evaluation.scenario_events import is_finite_number
from reason8.evaluation.scenario_measure import BOT_TEAM, ENEMY_TEAM, FRAMES_PER_SECOND
from reason8.game.maps import Layout, SpawnPoint, encode_option

LAYOUT_8V8 = "8v8"
LAYOUT_1V1 = "1v1"
DEFAULT_LAYOUT = LAYOUT_8V8
LAYOUTS = (LAYOUT_8V8, LAYOUT_1V1)
PLAYERS_PER_SIDE = 8
TEAMS_PER_GAME = 16
ORDER_KINDS = ("move", "fight", "patrol")
#: The frames the start script turns cheats and god mode on at. The engine carries the two
#: commands out a second later (frame 30 in every game played), and an order given before
#: that is refused, so the first order comes no sooner than `FIRST_ORDER_SECOND`.
CHEAT_FRAME, GOD_MODE_FRAME = 1, 2
FIRST_ORDER_SECOND = 2

_TOP_KEYS = frozenset(
    {"description", "map", "minutes", "layout", "bot", "bots", "enemy", "ai_options"}
)
_TEAM_KEYS = frozenset({"side", "start", "units", "seat", "orders"})
_ORDER_KEYS = frozenset({"second", "order", "path"})

_SCRIPT_TEMPLATE = Template(
    textwrap.dedent("""\
        [GAME]
        {
        \tMapName=$map_name;
        \tGameType=$game;
        \tGameStartDelay=0;
        \tStartPosType=3;
        \tRecordDemo=1;
        \tMyPlayerName=Reason8Runner;
        \tIsHost=1;
        \tFixedRNGSeed=$seed;
        \tNumPlayers=1;
        \tNumUsers=1;
        \tHostIP=127.0.0.1;
        \tHostPort=0;
        \t[MODOPTIONS]
        \t{
        \t\tdeathmode=neverend;
        \t\tscenariooptions=$loadout;
        \t\tdebugcommands=$debug_commands;
        \t}
        \t[ALLYTEAM0] { NumAllies=0; }
        \t[ALLYTEAM1] { NumAllies=0; }
        $roster
        \t[PLAYER0] { IsFromDemo=0; Name=Reason8Runner; Team=0; Spectator=1; Rank=0; }
        }
        """)
)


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
    seat: int | None = None


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    map_name: str
    minutes: float
    bot: ScenarioTeam
    enemy: ScenarioTeam
    layout: str = DEFAULT_LAYOUT
    bots: tuple[ScenarioTeam, ...] = ()
    ai_options: tuple[tuple[str, str], ...] = ()

    @property
    def bot_teams(self) -> tuple[ScenarioTeam, ...]:
        return self.bots or (self.bot,)

    @property
    def frames(self) -> int:
        return round(self.minutes * FRAMES_PER_MINUTE)


@dataclass(frozen=True, kw_only=True)
class StartSlot:
    team_id: int
    ally_team: int
    side: str
    x: float
    z: float
    label: str


@dataclass(frozen=True, kw_only=True)
class ResolvedSeats:
    """Resolved team and ally-team assignments for a scenario start script."""

    bot_teams: tuple[tuple[int, ScenarioTeam], ...]
    enemy_team: int
    bot_ally_team: int
    enemy_ally_team: int
    starts: tuple[StartSlot, ...]

    @property
    def bot_team_ids(self) -> tuple[int, ...]:
        return tuple(team_id for team_id, _ in self.bot_teams)


class ScenarioError(ValueError):
    """A scenario file that cannot be played, and why."""


def parse_scenario(name: str, text: str) -> Scenario:
    """The scenario of a file's text; `ScenarioError` says what is wrong with it."""
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ScenarioError(str(error)) from error
    _check_keys(document, _TOP_KEYS, "")
    description = document.get("description", "")
    if not isinstance(description, str):
        raise ScenarioError(f"description: expected string, got {description!r}")
    map_name, minutes = document.get("map"), document.get("minutes")
    if not isinstance(map_name, str) or not map_name:
        raise ScenarioError("map: the map's name is missing")
    if not is_finite_number(minutes) or minutes <= 0:
        raise ScenarioError("minutes: the game time is missing")
    layout = document.get("layout", DEFAULT_LAYOUT)
    if layout not in LAYOUTS:
        raise ScenarioError(f"layout: expected one of {', '.join(LAYOUTS)}, got {layout!r}")
    if "bot" in document and "bots" in document:
        raise ScenarioError("specify either [bot] or [[bots]], not both")
    bot, bots = _parse_bot_teams(document, layout)
    scenario = Scenario(
        name=name,
        description=description,
        map_name=map_name,
        minutes=float(minutes),
        bot=bot,
        enemy=_team(document.get("enemy"), "enemy"),
        layout=layout,
        bots=bots,
        ai_options=_ai_options(document.get("ai_options")),
    )
    for team in scenario.bot_teams:
        if team.orders:
            raise ScenarioError("bot.orders: the bot gives its own orders")
    _validate_declared_seats(scenario)
    late = [order.second for order in scenario.enemy.orders if order.second >= minutes * 60]
    if late:
        raise ScenarioError(f"enemy.orders: second {late[0]:g} is after the game's end")
    return scenario


def resolve_seats(scenario: Scenario, *, map_layout: Layout | None = None) -> ResolvedSeats:
    """Map bot and enemy teams onto engine team IDs and start positions.

    In an ``8v8`` scenario, every slot's ``StartPosX``/``StartPosZ`` comes from the map's
    recommended 8v8 start spot. An explicit ``seat`` binds directly to that spot; when
    ``seat`` is omitted, ``start`` picks the nearest available compatible 8v8 spot. In
    ``1v1``, ``start`` sets ``StartPosX``/``StartPosZ`` directly.
    """
    _validate_declared_seats(scenario)
    if scenario.layout == LAYOUT_1V1:
        return ResolvedSeats(
            bot_teams=((BOT_TEAM, scenario.bot),),
            enemy_team=ENEMY_TEAM,
            bot_ally_team=BOT_TEAM,
            enemy_ally_team=ENEMY_TEAM,
            starts=(
                StartSlot(
                    team_id=BOT_TEAM,
                    ally_team=BOT_TEAM,
                    side=scenario.bot.side,
                    x=scenario.bot.start[0],
                    z=scenario.bot.start[1],
                    label="",
                ),
                StartSlot(
                    team_id=ENEMY_TEAM,
                    ally_team=ENEMY_TEAM,
                    side=scenario.enemy.side,
                    x=scenario.enemy.start[0],
                    z=scenario.enemy.start[1],
                    label="",
                ),
            ),
        )
    layout = map_layout or team_game_layout(scenario.map_name, PLAYERS_PER_SIDE)
    if len(layout.sides) != 2 or any(len(side) != PLAYERS_PER_SIDE for side in layout.sides):
        counts = ", ".join(str(len(side)) for side in layout.sides)
        raise ScenarioError(
            f"{scenario.map_name}: expected 2 sides of {PLAYERS_PER_SIDE} start spots, "
            f"got [{counts}]"
        )
    map_seats = [
        _MapSeat(team_id=ally * PLAYERS_PER_SIDE + index, ally_team=ally, spawn=spot)
        for ally, side in enumerate(layout.sides)
        for index, spot in enumerate(side)
    ]

    used_seats = {team.seat for team in scenario.bot_teams if team.seat is not None}
    bot_ally: int | None = next(iter(used_seats)) // PLAYERS_PER_SIDE if used_seats else None
    if bot_ally is None and scenario.enemy.seat is not None:
        bot_ally = 1 - scenario.enemy.seat // PLAYERS_PER_SIDE

    bot_pairs: list[tuple[int, ScenarioTeam]] = []
    for team in scenario.bot_teams:
        if team.seat is not None:
            bot_pairs.append((team.seat, team))
            continue
        available = [
            seat
            for seat in map_seats
            if seat.team_id not in used_seats and (bot_ally is None or seat.ally_team == bot_ally)
        ]
        if not available:
            raise ScenarioError(f"{scenario.name}: no compatible 8v8 seat left for bot")
        chosen_seat = _nearest_seat(team.start, available)
        used_seats.add(chosen_seat)
        if bot_ally is None:
            bot_ally = chosen_seat // PLAYERS_PER_SIDE
        bot_pairs.append((chosen_seat, team))

    assert bot_ally is not None
    enemy_ally = 1 - bot_ally
    enemy_team = (
        scenario.enemy.seat
        if scenario.enemy.seat is not None
        else _nearest_seat(
            scenario.enemy.start, [seat for seat in map_seats if seat.ally_team == enemy_ally]
        )
    )
    bot_by_seat = dict(bot_pairs)
    starts = tuple(
        StartSlot(
            team_id=seat.team_id,
            ally_team=seat.ally_team,
            side=_seat_side(scenario, bot_by_seat, bot_ally, seat.team_id, seat.ally_team),
            x=seat.spawn.x,
            z=seat.spawn.z,
            label=seat.spawn.id,
        )
        for seat in map_seats
    )
    return ResolvedSeats(
        bot_teams=tuple(bot_pairs),
        enemy_team=enemy_team,
        bot_ally_team=bot_ally,
        enemy_ally_team=enemy_ally,
        starts=starts,
    )


def unit_loadout(scenario: Scenario, seats: ResolvedSeats | None = None) -> list[dict]:
    """The scenario's units as the game's "Scenario Loadout" gadget reads them."""
    resolved = seats or resolve_seats(scenario)
    return [
        {"name": name, "x": x, "y": 0, "z": z, "rot": 0, "team": team}
        for team, scenario_team in (*resolved.bot_teams, (resolved.enemy_team, scenario.enemy))
        for name, x, z in scenario_team.units
    ]


def orders_setting(scenario: Scenario, seats: ResolvedSeats | None = None) -> str:
    """The enemy's orders as the orders widget reads them from its setting."""
    resolved = seats or resolve_seats(scenario)
    return "|".join(
        f"{round(order.second * FRAMES_PER_SECOND)},{resolved.enemy_team},{order.kind},"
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
    map_layout: Layout | None = None,
) -> str:
    """The start script: active AI team(s), scripted enemy NullAI, passive 8v8 NullAI seats
    (at each seat's recommended 8v8 start spot), and a spectating host in god mode."""
    seats = resolve_seats(scenario, map_layout=map_layout)
    bot_ids = set(seats.bot_team_ids)
    team_lines: list[str] = []
    ai_lines: list[str] = []
    for slot in seats.starts:
        team_lines.append(
            f"\t[TEAM{slot.team_id}] {{ Side={slot.side}; Handicap=0; AllyTeam={slot.ally_team}; "
            f"TeamLeader=0; StartPosX={round(slot.x)}; StartPosZ={round(slot.z)}; }}"
        )
        if slot.team_id in bot_ids:
            ai_name = f"{ai}-{slot.label}" if slot.label else ai
            ai_lines.append(
                f"\t[AI{slot.team_id}] {{ Host=0; IsFromDemo=0; Name={ai_name}; {ai_fields(ai)} "
                f"Team={slot.team_id};{ai_options(options or {})} }}"
            )
            continue
        ai_name = "Scripted" if slot.team_id == seats.enemy_team else f"Passive-{slot.label}"
        ai_lines.append(
            f"\t[AI{slot.team_id}] {{ Host=0; IsFromDemo=0; Name={ai_name}; ShortName=NullAI; "
            f"Version=0.1; Team={slot.team_id}; }}"
        )
    debug_commands = f"{CHEAT_FRAME}:cheat 1|{GOD_MODE_FRAME}:godmode 3|{scenario.frames}:quitforce"
    loadout = encode_option({"unitloadout": unit_loadout(scenario, seats)})
    return _SCRIPT_TEMPLATE.substitute(
        map_name=scenario.map_name,
        game=game,
        seed=seed,
        loadout=loadout,
        debug_commands=debug_commands,
        roster="\n".join([*team_lines, *ai_lines]),
    )


@dataclass(frozen=True, kw_only=True)
class _MapSeat:
    team_id: int
    ally_team: int
    spawn: SpawnPoint


def _parse_bot_teams(
    document: Mapping[str, object], layout: str
) -> tuple[ScenarioTeam, tuple[ScenarioTeam, ...]]:
    if "bots" not in document:
        return _team(document.get("bot"), "bot"), ()
    raw_bots = document["bots"]
    if not isinstance(raw_bots, list) or not raw_bots:
        raise ScenarioError("bots: expected a non-empty list of [[bots]] tables")
    bots = tuple(_team(entry, f"bots[{index}]") for index, entry in enumerate(raw_bots))
    if layout == LAYOUT_1V1 and len(bots) > 1:
        raise ScenarioError('[[bots]] with multiple seats requires layout = "8v8"')
    return bots[0], bots


def _team(document: object, what: str) -> ScenarioTeam:
    if not isinstance(document, dict):
        raise ScenarioError(f"no [{what}] section")
    _check_keys(document, _TEAM_KEYS, what)
    side = document.get("side")
    if side not in SIDES:
        raise ScenarioError(f"{what}.side: expected one of {', '.join(SIDES)}, got {side!r}")
    seat = _seat(document.get("seat"), what)
    raw_units = document.get("units", [])
    if not isinstance(raw_units, list):
        raise ScenarioError(f"{what}.units: expected a list of [unit_type, x, z]")
    units = []
    for unit in raw_units:
        if not isinstance(unit, list) or len(unit) != 3 or not isinstance(unit[0], str):
            raise ScenarioError(f'{what}.units: expected ["unit type", x, z], got {unit!r}')
        units.append((unit[0].lower(), *_place(unit[1:], f"{what}.units {unit[0]}")))
    if not units:
        raise ScenarioError(f"{what}.units is empty")
    raw_orders = document.get("orders", [])
    if not isinstance(raw_orders, list):
        raise ScenarioError(f"{what}.orders: expected a list of order tables")
    orders = []
    for order in raw_orders:
        if not isinstance(order, dict):
            raise ScenarioError(f"{what}.orders: expected an order table, got {order!r}")
        _check_keys(order, _ORDER_KEYS, f"{what}.orders")
        kind, second, path = order.get("order"), order.get("second"), order.get("path")
        if kind not in ORDER_KINDS:
            raise ScenarioError(f"{what}.orders: order is one of {', '.join(ORDER_KINDS)}")
        if not is_finite_number(second) or second < FIRST_ORDER_SECOND:
            raise ScenarioError(
                f"{what}.orders: second must be a number of at least {FIRST_ORDER_SECOND}"
            )
        if not isinstance(path, list) or not path:
            raise ScenarioError(f"{what}.orders: path is a list of [x, z] places")
        for index, place in enumerate(path):
            x, z = _place(place, f"{what}.orders path")
            orders.append(Order(float(second), kind, x, z, queued=index > 0))
    return ScenarioTeam(
        side,
        _place(document.get("start"), f"{what}.start"),
        tuple(units),
        tuple(orders),
        seat=seat,
    )


def _check_keys(document: Mapping[str, object], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(document) - allowed)
    if unknown:
        prefix = f"{where}: " if where else ""
        raise ScenarioError(f"{prefix}unknown keys {', '.join(unknown)}")


def _ai_options(document: object) -> tuple[tuple[str, str], ...]:
    if document is None:
        return ()
    if not isinstance(document, dict):
        raise ScenarioError("ai_options: expected a [ai_options] table of string values")
    for key, value in document.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ScenarioError(f"ai_options.{key}: expected string value, got {value!r}")
    return tuple(sorted(document.items()))


def _place(value: object, what: str) -> tuple[float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(is_finite_number(number) for number in value)
    ):
        raise ScenarioError(f"{what}: expected [x, z], got {value!r}")
    return float(value[0]), float(value[1])


def _seat(value: object, what: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or not (0 <= value < TEAMS_PER_GAME):
        raise ScenarioError(
            f"{what}.seat: expected a whole number from 0 to {TEAMS_PER_GAME - 1}, got {value!r}"
        )
    return value


def _validate_declared_seats(scenario: Scenario) -> None:
    if scenario.layout == LAYOUT_1V1:
        if scenario.bot.seat not in (None, BOT_TEAM):
            raise ScenarioError(f"bot.seat: layout '1v1' only allows seat {BOT_TEAM}")
        if scenario.enemy.seat not in (None, ENEMY_TEAM):
            raise ScenarioError(f"enemy.seat: layout '1v1' only allows seat {ENEMY_TEAM}")
        return
    explicit_seats = [team.seat for team in scenario.bot_teams if team.seat is not None]
    if len(explicit_seats) != len(set(explicit_seats)):
        raise ScenarioError("bots: duplicate seat indices")
    bot_allies = {seat // PLAYERS_PER_SIDE for seat in explicit_seats}
    if len(bot_allies) > 1:
        raise ScenarioError("bots: all bot seats must be on the same ally team")
    if scenario.enemy.seat is not None and bot_allies:
        enemy_ally = scenario.enemy.seat // PLAYERS_PER_SIDE
        if enemy_ally in bot_allies:
            raise ScenarioError("enemy.seat: must be on the opposite ally team from the bot")


def _nearest_seat(point: tuple[float, float], candidates: list[_MapSeat]) -> int:
    nearest = min(
        candidates,
        key=lambda seat: (
            math.hypot(seat.spawn.x - point[0], seat.spawn.z - point[1]),
            seat.team_id,
        ),
    )
    return nearest.team_id


def _seat_side(
    scenario: Scenario,
    bot_by_seat: Mapping[int, ScenarioTeam],
    bot_ally: int,
    team_id: int,
    ally_team: int,
) -> str:
    if team_id in bot_by_seat:
        return bot_by_seat[team_id].side
    return scenario.bot.side if ally_team == bot_ally else scenario.enemy.side
