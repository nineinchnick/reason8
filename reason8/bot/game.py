"""Write the start script of a team game between AIs on a map's recommended start positions.

Usage::

    uv run reason8 bot game --map "Supreme Isthmus v2.1" \\
        --game "Beyond All Reason test-32018-ad135b9" --seed 1 --minutes 6 \\
        --out data/runs/team-game/script.txt
    uv run reason8 headless run --data-dir data/bar --run-dir data/runs/team-game \\
        --engine-dir data/bar/engine-variants/reason8 --timeout 900 \\
        data/runs/team-game/script.txt

The openings are per start position, so the AI has to be tried where humans start: in a
game of two teams of `players` (8 by default) on the positions the map list recommends for
that shape (``reason8 maps fetch``). Team ``i`` of the first ally team starts on that side's
``i``-th position, and so on. The first ally team is played by one AI and the second by
another (`--ai` and `--opponent`), each on its own side. The engine places every commander
on its team's start point (``StartPosType=3``).
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from reason8.bot.installed_ais import played_installation
from reason8.game.maps import Layout, load_map_list
from reason8.lua import decode_lua_bytes, load_lua_table

FRAMES_PER_MINUTE = 30 * 60
SIDES = ("Armada", "Cortex", "Legion")
DEATHMODES = ("com", "builders", "killall", "neverend")
BOOL_VALUES = ("0", "1", "false", "true")
OPTION_TEXT = re.compile(r"^[A-Za-z0-9_.\-]+$")
NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+)?")


def ai_fields(short_name: str) -> str:
    """What identifies an AI in the start script; BARb also needs its version."""
    return f"ShortName={short_name};" + (" Version=stable;" if short_name == "BARb" else "")


def ai_options(options: Mapping[str, str]) -> str:
    """The AI's options (its ``AIOptions.lua`` keys) as a section of its start script entry.
    An empty value is written too: the engine gives the AI the menu's default for an option
    that is not in the script."""
    for key, value in options.items():
        if not OPTION_TEXT.match(key) or (value and not OPTION_TEXT.match(value)):
            raise SystemExit(f"bad AI option {key}={value}")
    if not options:
        return ""
    return " [OPTIONS] { " + " ".join(f"{key}={value};" for key, value in options.items()) + " }"


def team_positions(layout: Layout) -> list[tuple[int, str]]:
    """(ally team, position) of each team id of `team_game_script()`, in team order."""
    return [
        (ally_team, spawn_point.id)
        for ally_team, spawn_points in enumerate(layout.sides)
        for spawn_point in spawn_points
    ]


def team_game_script(
    *,
    map_name: str,
    game: str,
    layout: Layout,
    ais: tuple[str, str],
    sides: tuple[str, str],
    seed: int,
    frames: int,
    options: Mapping[str, str] | None = None,
    options_ally_team: int = 0,
    full_game: bool = False,
    deathmode: str | None = None,
) -> str:
    """The start script: one AI team per recommended position, a spectating host.
    `options` are given to the AI of ally team `options_ally_team`, the first by default.
    When `full_game` is True, ``deathmode=com`` (BAR's ranked replay victory rule: commander
    ends) is set instead of ``deathmode=neverend`` unless `deathmode` overrides it; `frames`
    stays as the hard ``quitforce`` time cap."""
    resolved_deathmode = deathmode or ("com" if full_game else "neverend")
    if not OPTION_TEXT.match(resolved_deathmode):
        raise SystemExit(f"bad deathmode {resolved_deathmode!r}")
    teams, ai_sections = [], []
    team_id = 0
    for ally_team, spawn_points in enumerate(layout.sides):
        for spawn_point in spawn_points:
            teams.append(
                f"\t[TEAM{team_id}] {{ Side={sides[ally_team]}; Handicap=0; "
                f"AllyTeam={ally_team}; TeamLeader=0; StartPosX={round(spawn_point.x)}; "
                f"StartPosZ={round(spawn_point.z)}; }}"
            )
            ai_sections.append(
                f"\t[AI{team_id}] {{ Host=0; IsFromDemo=0; Name={ais[ally_team]}-{spawn_point.id}; "
                f"{ai_fields(ais[ally_team])} Team={team_id};"
                f"{ai_options(options or {}) if ally_team == options_ally_team else ''} }}"
            )
            team_id += 1
    ally_teams = [f"\t[ALLYTEAM{index}] {{ NumAllies=0; }}" for index in range(len(layout.sides))]
    mod_options = [
        f"\t\tdeathmode={resolved_deathmode};",
        f"\t\tdebugcommands={frames}:quitforce;",
    ]
    return "\n".join(
        [
            "[GAME]",
            "{",
            f"\tMapName={map_name};",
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
            *mod_options,
            "\t}",
            *ally_teams,
            *teams,
            *ai_sections,
            "\t[PLAYER0] { IsFromDemo=0; Name=Reason8Runner; Team=0; Spectator=1; Rank=0; }",
            "}",
            "",
        ]
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--map", required=True, help="map name, as in the map list")
    parser.add_argument("--game", required=True, help="installed game version, by name")
    parser.add_argument("--players", type=int, default=8, help="players per team")
    parser.add_argument("--ai", default="Reason8", help="the first ally team's AI")
    parser.add_argument("--opponent", default="BARb", help="the second ally team's AI")
    parser.add_argument("--sides", nargs=2, choices=SIDES, default=("Armada", "Cortex"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--minutes", type=float, default=6, help="game time before the end")
    parser.add_argument(
        "--full-game",
        action="store_true",
        default=False,
        help=(
            "use deathmode=com (BAR's ranked replay victory rule: commander ends) "
            "instead of deathmode=neverend (--minutes stays as hard cap)"
        ),
    )
    parser.add_argument(
        "--deathmode",
        choices=DEATHMODES,
        default=None,
        help="override BAR deathmode (default: com with --full-game, neverend otherwise)",
    )
    parser.add_argument(
        "--ai-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "an option of the first ally team's AI, e.g. reaction_delays=off (repeatable); "
            "needs --engine-dir"
        ),
    )
    parser.add_argument(
        "--engine-dir",
        type=Path,
        help="the engine the game will run in, whose AI has to know every --ai-option",
    )
    parser.add_argument("--out", type=Path, required=True, help="where to write the script")


#: Options a game of ours gives the evaluated AI unless told otherwise: the full inputs of
#: every few decisions logged, so that `reason8 bot check` can compare them with the state
#: export. A lobby game leaves the option at its default, off.
CHECKED_OPTIONS = {"log_inputs": "on"}


def parse_options(options: Sequence[str], *, engine_dir: Path | None, ai: str) -> dict[str, str]:
    """``KEY=VALUE`` arguments as a mapping, after `CHECKED_OPTIONS`.

    The engine accepts any key and value without a word, and the AI plays its default for
    one it does not know. So both are checked against the menu of the AI that a game in
    `engine_dir` plays, which also knows the options of a build from another branch. An
    empty value leaves a text option to the AI, as its menu does."""
    parsed = dict(CHECKED_OPTIONS)
    menu = installed_menu(engine_dir, ai) if options else {}
    for option in options:
        key, equals, value = option.partition("=")
        if not equals:
            raise SystemExit(f"--ai-option {option!r}: expected KEY=VALUE")
        if key not in menu:
            raise SystemExit(
                f"--ai-option {option!r}: {ai} in {engine_dir} has no option {key!r}. "
                f"Its options: {', '.join(sorted(menu)) or '(none)'}"
            )
        _check_value(option, value, menu[key])
        parsed[key] = value
    ai_options(parsed)  # refuses now what the start script of a queued game could not hold
    return parsed


def _check_value(option: str, value: str, declared: MenuOption) -> None:
    match declared.kind:
        case "list":
            if value not in declared.values:
                raise SystemExit(
                    f"--ai-option {option!r}: expected one of {', '.join(declared.values)}"
                )
        case "bool":
            if not value:
                raise SystemExit(f"--ai-option {option!r}: only a text option can be empty")
            if value not in BOOL_VALUES:
                raise SystemExit(
                    f"--ai-option {option!r}: expected one of {', '.join(BOOL_VALUES)}"
                )
        case "number":
            if not value:
                raise SystemExit(f"--ai-option {option!r}: only a text option can be empty")
            if not declared.numbers.include(value):
                raise SystemExit(f"--ai-option {option!r}: expected {declared.numbers}")
        case "string":
            return
        case _:
            raise SystemExit(f"--ai-option {option!r}: unsupported option type {declared.kind!r}")


@dataclass(frozen=True)
class NumberRange:
    """The numbers a menu offers: from `least` to `most`, None without a limit, in steps of
    `step` counted from the default, as the engine counts them; 0 for any number."""

    default: Decimal = Decimal(0)
    least: Decimal | None = None
    most: Decimal | None = None
    step: Decimal = Decimal(0)

    def include(self, text: str) -> bool:
        if not NUMBER.fullmatch(text):
            return False
        number = Decimal(text)
        if self.least is not None and number < self.least:
            return False
        if self.most is not None and number > self.most:
            return False
        return not self.step or (number - self.default) % self.step == 0

    def __str__(self) -> str:
        limits = [
            f"{name} {limit}"
            for name, limit in (("at least", self.least), ("at most", self.most))
            if limit is not None
        ]
        if self.step:
            limits.append(f"in steps of {self.step} from {self.default}")
        return " ".join(["a number", *limits])


@dataclass(frozen=True)
class MenuOption:
    """An option in an AI's menu: its type and, for a list, the values it offers or, for a
    number, its range."""

    kind: str | None
    values: tuple[str, ...] = ()
    numbers: NumberRange = NumberRange()


def installed_menu(engine_dir: Path, ai: str) -> dict[str, MenuOption]:
    """The options of the AI `ai` that a game in this engine plays."""
    _, folder = played_installation(engine_dir, ai)
    menu = folder / "AIOptions.lua"
    if not menu.is_file():
        raise SystemExit(f"no AIOptions.lua of {ai} in {folder}: check --engine-dir")
    source = str(menu)
    return menu_options(decode_lua_bytes(menu.read_bytes(), source=source), source=source)


def menu_options(menu: str, *, source: str | None = None) -> dict[str, MenuOption]:
    """The options in the text of an ``AIOptions.lua`` by key, without the headings of its
    sections."""
    return {
        key: MenuOption(
            entry.get("type") if isinstance(entry.get("type"), str) else None,
            _values_offered(entry),
            _numbers_offered(entry, source=source),
        )
        for key, entry in menu_option_entries(menu, source=source).items()
    }


def menu_option_entries(menu: str, *, source: str | None = None) -> dict[str, dict[str, Any]]:
    """Validated option tables of an ``AIOptions.lua`` indexed by key, excluding sections."""
    table = load_lua_table(menu, source=source)
    if table == {}:
        return {}
    if not isinstance(table, list):
        message = "AIOptions.lua must return a list of option tables"
        raise ValueError(f"{source}: {message}" if source else message)
    options: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(table, start=1):
        if not isinstance(entry, dict):
            message = f"AIOptions.lua entry {index} must be a table"
            raise ValueError(f"{source}: {message}" if source else message)
        key = entry.get("key")
        if not isinstance(key, str) or not key:
            message = f"AIOptions.lua entry {index} key must be a non-empty string"
            raise ValueError(f"{source}: {message}" if source else message)
        if entry.get("type") == "section":
            continue
        if key in options:
            message = f"duplicate AIOptions.lua option key {key!r}"
            raise ValueError(f"{source}: {message}" if source else message)
        options[key] = entry
    return options


def _values_offered(entry: Mapping[str, Any]) -> tuple[str, ...]:
    items = entry.get("items")
    if not isinstance(items, list):
        return ()
    return tuple(
        item["key"]
        for item in items
        if isinstance(item, Mapping) and isinstance(item.get("key"), str)
    )


def _numbers_offered(entry: Mapping[str, Any], *, source: str | None = None) -> NumberRange:
    if entry.get("type") != "number":
        return NumberRange()
    names = {"def": "default", "min": "least", "max": "most", "step": "step"}
    option_key = entry.get("key")
    return NumberRange(
        **{
            name: _parse_menu_decimal(entry[key], key, option_key=option_key, source=source)
            for key, name in names.items()
            if key in entry
        }
    )


def _parse_menu_decimal(
    raw: Any, key: str, *, option_key: Any = None, source: str | None
) -> Decimal:
    label = f"option {option_key!r} number field {key!r}" if option_key else f"number field {key!r}"
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        message = f"AIOptions.lua {label} must be numeric, got {raw!r}"
        raise ValueError(f"{source}: {message}" if source else message)
    try:
        if type(raw) is int:
            parsed = Decimal(raw)
        elif isinstance(raw, float):
            # Lua 5.1 numbers are IEEE-754 doubles, so expressions like 0.1 + 0.2 carry
            # binary rounding noise that would break exact Decimal step checks.
            parsed = Decimal(f"{raw:.12g}")
        else:
            parsed = Decimal(raw)
    except InvalidOperation as error:
        message = f"AIOptions.lua {label} must be numeric, got {raw!r}"
        raise ValueError(f"{source}: {message}" if source else message) from error
    if not parsed.is_finite():
        message = f"AIOptions.lua {label} must be finite, got {raw!r}"
        raise ValueError(f"{source}: {message}" if source else message)
    return parsed


def team_game_layout(map_name: str, players: int = 8) -> Layout:
    """The recommended positions of a game of two teams of `players` on the map."""
    metadata = load_map_list().get(map_name)
    if metadata is None or metadata.start_positions is None:
        raise SystemExit(f"no recommended positions for {map_name!r} (reason8 maps fetch)")
    layout = metadata.start_positions.layout_for(2, players)
    if layout is None:
        raise SystemExit(f"{map_name!r} has no positions for two teams of {players}")
    return layout


def run(args: argparse.Namespace) -> int:
    if args.ai_option and args.engine_dir is None:
        raise SystemExit("--ai-option needs --engine-dir, to check it against the installed AI")
    options = parse_options(args.ai_option, engine_dir=args.engine_dir, ai=args.ai)
    layout = team_game_layout(args.map, args.players)
    script = team_game_script(
        map_name=args.map,
        game=args.game,
        layout=layout,
        ais=(args.ai, args.opponent),
        sides=tuple(args.sides),
        seed=args.seed,
        frames=round(args.minutes * FRAMES_PER_MINUTE),
        options=options,
        full_game=args.full_game,
        deathmode=args.deathmode,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(script, encoding="utf-8")
    print(f"{2 * args.players} AI teams on {args.map} -> {args.out}")
    return 0
