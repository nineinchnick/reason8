"""Read the user widgets each player had installed from the replays.

Usage::

    uv run reason8 widgets                             # data/replays -> data/widgets/
    uv run reason8 widgets --since 2026-11-01 --out OUT --jobs 24

Since November 2025 BAR's "Analytics - Widgets" widget (``luaui/Widgets/ana_report_widgets.lua``)
sends, one second into the game, a list of the player's *user* widgets: those installed in
the player's own ``LuaUI/Widgets`` folder, not the ones that ship with the game. It goes out
as a LuaUI message (``NETMSG_LUAMSG``) ``complex-match-event:<base64 JSON>`` with
``eventtype`` ``widgets_report``, so every replay keeps it. A player with no user widgets
sends no report. Each widget has a ``name``, ``author``, ``desc`` (cut at 100 characters),
the MD5 ``hash`` of its file and a ``state``: 1 enabled and running, 0 disabled, -1 enabled
but not running. At most 50 widgets are listed (``truncated`` says when there were more).
The message also holds the player's name, which is not kept.

sdfz-demo-parser drops these messages with the other Lua messages, so they are read
straight from the demo stream. The output, in ``<data dir>/widgets/``:

``replays.parquet``
    One row per replay read: the lobby options that restrict user widgets, the number of
    reports, and the error if the replay could not be read.
``reports.parquet``
    One row per report of a player (spectators' reports are left out): the player and their
    team, the game frame of the report, and the widgets.

The widgets that automate build orders are named in `AUTOMATION_WIDGETS`; see
docs/research/automation-widgets.md.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import gzip
import json
import re
import struct
import sys
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from reason8.paths import data_dir, find_files
from reason8.replays.parse import default_jobs
from reason8.replays.sdfz import DemoError, TdfSection, iter_packets, parse_header, parse_tdf

PACKET_LUAMSG = 50
# id u8, size u16, player u8, script u16, mode u8, then the message
LUAMSG_HEADER = struct.Struct("<BHBHB")
PACKET_CREATE_NEWPLAYER = 75
# id u8, size u16, player u8, spectator u8, team u8, then NUL-terminated name
NEWPLAYER_HEADER = struct.Struct("<BHBBB")
MATCH_EVENT_PREFIX = b"complex-match-event:"
WIDGETS_REPORT = "widgets_report"
_URL_SAFE = bytes.maketrans(b"-_", b"+/")
_DESC_FIELD_BYTES = re.compile(rb'("desc"\s*:\s*")((?:\\.|[^"\\])*)(")', re.DOTALL)

# Engine slot limits (rts/Sim/Misc/GlobalConstants.h).
MAX_PLAYERS = 251
MAX_TEAMS = 255
VALID_WIDGET_STATES = frozenset({-1, 0, 1})
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1

REPLAYS_FILE = "replays.parquet"
REPORTS_FILE = "reports.parquet"
ENABLED = 1  # the widget's state when it is enabled and running

# Lobby options that restrict user widgets (BAR's doc/RestrictedUserWidgets.md):
# `allowuserwidgets` 0 loads none, `allowunitcontrolwidgets` 0 keeps user widgets from
# giving orders, and an anonymous team-colour mode turns user widgets off.
WIDGET_OPTIONS = ("allowuserwidgets", "allowunitcontrolwidgets", "teamcolors_anonymous_mode")


def unit_control_allowed(options: Mapping[str, Any]) -> bool:
    """Whether a game's lobby options let user widgets give orders.

    Both options default to on; the anonymous team-colour modes turn user widgets off.
    """

    def is_on(name: str) -> bool:
        value = options.get(name)
        if value is None:
            return True
        return str(value).strip().lower() not in ("0", "false")

    raw_anonymous = options.get("teamcolors_anonymous_mode")
    anonymous = "disabled" if raw_anonymous is None else str(raw_anonymous).strip().lower()
    return (
        is_on("allowuserwidgets")
        and is_on("allowunitcontrolwidgets")
        and anonymous in ("disabled", "")
    )


# User widgets that give build orders for the player, by the name they report. See
# docs/research/automation-widgets.md for how they were picked.
AUTOMATION_WIDGETS: frozenset[str] = frozenset(
    {
        # take over constructors and build an economy or a build order
        "Build Orders",
        "OP Macro",
        "Economy Assist V2 (Rebuild)",
        "Macro Copilot (Safe)",
        "Build Order Practice Bot",
        "BAR Front Macro",
        "Apex Copilot",
        "EcoPilot Adaptive (experimental)",
        # copy or spread the player's build orders over more constructors
        "Constructors copy queue of Constructors",
        "\N{CLIPBOARD} Copy Queue v2",
        "Build Split",
        "Build Split - alternative",
        # move factory orders to the front of the queue
        "Factory Always-Alt Queue",
    }
)


@dataclass(frozen=True)
class Widget:
    name: str
    author: str | None
    hash: str | None
    state: int
    description: str | None


@dataclass(frozen=True)
class WidgetReport:
    player_id: int
    frame: int | None
    widget_count: int
    truncated: bool
    widgets: tuple[Widget, ...]


def decode_match_event(message: bytes) -> dict[str, Any] | None:
    """The JSON of a ``complex-match-event:`` message, or None for any other message."""
    if not message.startswith(MATCH_EVENT_PREFIX):
        return None
    encoded = message[len(MATCH_EVENT_PREFIX) :].strip()
    encoded += b"=" * (-len(encoded) % 4)
    try:
        # BAR encodes with the standard alphabet; accept the URL-safe one too.
        decoded = base64.b64decode(encoded.translate(_URL_SAFE), validate=True)
        try:
            text = decoded.decode("utf-8")
            recovered = False
        except UnicodeDecodeError:
            # BAR's ana_report_widgets.lua truncates widget descriptions by byte count,
            # which can split a multi-byte UTF-8 character inside "desc". Only recover
            # invalid UTF-8 inside "desc" strings; every other field stays strict UTF-8.
            text = _recover_truncated_desc_utf8(decoded)
            recovered = True
        event = json.loads(text, parse_constant=_reject_json_constant)
    except (binascii.Error, ValueError, UnicodeDecodeError) as error:
        raise DemoError(f"malformed match event: {error}") from error
    if not isinstance(event, dict):
        raise DemoError(f"match event must be a JSON object, got {type(event).__name__}")
    if recovered and event.get("eventtype") != WIDGETS_REPORT:
        raise DemoError("invalid UTF-8 in non-widgets_report match event")
    return event


def widget_report(player_id: int, event: Mapping[str, Any]) -> WidgetReport | None:
    """The report of a ``widgets_report`` event, without the player's name."""
    if event.get("eventtype") != WIDGETS_REPORT:
        return None
    _require_int32(player_id, "player_id", minimum=0)
    raw_widgets = event.get("widgets")
    if not isinstance(raw_widgets, list):
        raise DemoError(
            f"widgets_report 'widgets' must be a list, got {type(raw_widgets).__name__}"
        )
    parsed_widgets = []
    for entry in raw_widgets:
        if not isinstance(entry, dict):
            raise DemoError(f"widget entry must be a dict, got {type(entry).__name__}")
        name = entry.get("name")
        if not isinstance(name, str):
            raise DemoError(f"widget entry 'name' must be a str, got {name!r}")
        state = entry.get("state")
        if (
            isinstance(state, bool)
            or not isinstance(state, int)
            or state not in VALID_WIDGET_STATES
        ):
            raise DemoError(f"widget entry 'state' must be in (-1, 0, 1), got {state!r}")
        parsed_widgets.append(
            Widget(
                name=name,
                author=_require_optional_string(entry.get("author"), "author"),
                hash=_require_optional_string(entry.get("hash"), "hash"),
                state=state,
                description=_require_optional_string(entry.get("desc"), "desc"),
            )
        )
    frame = event.get("frame")
    if frame is not None:
        _require_int32(frame, "frame")
    truncated = event.get("truncated")
    if truncated is None:
        truncated = False
    elif not isinstance(truncated, bool):
        raise DemoError(f"widgets_report 'truncated' must be a bool or None, got {truncated!r}")
    widget_count = event.get("widgetCount")
    if widget_count is None:
        widget_count = len(parsed_widgets)
    else:
        _require_int32(widget_count, "widgetCount", minimum=0)
        if truncated:
            if widget_count < len(parsed_widgets):
                raise DemoError(
                    f"truncated widgets_report has widgetCount={widget_count} < "
                    f"{len(parsed_widgets)} entries"
                )
        elif widget_count != len(parsed_widgets):
            raise DemoError(
                f"widgets_report has widgetCount={widget_count} != {len(parsed_widgets)} entries"
            )
    return WidgetReport(
        player_id=player_id,
        frame=frame,
        widget_count=widget_count,
        truncated=truncated,
        widgets=tuple(parsed_widgets),
    )


def read_widget_reports(data: bytes) -> list[WidgetReport]:
    """The widget reports of an uncompressed demo, in order, spectators' included."""
    reports: list[WidgetReport] = []
    for kind, item in _iter_widget_stream_events(data):
        if kind == "report":
            reports.append(item)
    return reports


def script_teams(script: str) -> dict[int, int]:
    """Engine player id -> engine team id of the players in a start script, spectators left
    out. Follows Recoil's gap-closing enumeration of ``GAME\\PLAYER0..250`` and
    ``GAME\\TEAM0..254``."""
    return _script_roster(parse_tdf(script))[0]


REPLAY_SCHEMA = {
    "replay_file_name": pl.String,
    "allowuserwidgets": pl.String,
    "allowunitcontrolwidgets": pl.String,
    "teamcolors_anonymous_mode": pl.String,
    "reports": pl.Int32,
    "error": pl.String,
}
WIDGET_STRUCT = pl.Struct(
    {
        "name": pl.String,
        "author": pl.String,
        "hash": pl.String,
        "state": pl.Int8,
        "description": pl.String,
    }
)
REPORT_SCHEMA = {
    "replay_file_name": pl.String,
    "player_id": pl.Int32,
    "team_id": pl.Int32,
    "frame": pl.Int32,
    "widget_count": pl.Int32,
    "truncated": pl.Boolean,
    "widgets": pl.List(WIDGET_STRUCT),
}


def read_replay(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The replay row and the report rows of one replay file (players only)."""
    name = Path(path).name
    replay: dict[str, Any] = {"replay_file_name": name, "reports": 0}
    try:
        with gzip.open(path, "rb") as file:
            data = file.read()
        header = parse_header(data)
        parsed_script = parse_tdf(header.script)
        teams, spectators, team_count = _script_roster(parsed_script)
        rows = []
        for kind, item in _iter_widget_stream_events(data):
            if kind == "newplayer":
                player_id, is_spectator, team_id = item
                if is_spectator:
                    spectators.add(player_id)
                    teams.pop(player_id, None)
                else:
                    if team_id < 0 or team_id >= team_count:
                        raise DemoError(
                            f"CREATE_NEWPLAYER player {player_id} references invalid team "
                            f"{team_id} (game has {team_count} teams)"
                        )
                    teams[player_id] = team_id
                    spectators.discard(player_id)
                continue
            report = item
            team_id = teams.get(report.player_id)
            if team_id is None:
                if report.player_id in spectators:
                    continue
                raise DemoError(f"widget report from unknown player id {report.player_id}")
            rows.append(
                {
                    "replay_file_name": name,
                    "player_id": report.player_id,
                    "team_id": team_id,
                    "frame": report.frame,
                    "widget_count": report.widget_count,
                    "truncated": report.truncated,
                    "widgets": [vars(widget) for widget in report.widgets],
                }
            )
    except (OSError, EOFError, DemoError, struct.error) as error:
        replay["error"] = f"{type(error).__name__}: {error}"
        return replay, []
    game = parsed_script.section("game")
    modoptions = game.section("modoptions") if game is not None else None
    for option in WIDGET_OPTIONS:
        raw_value = modoptions.value(option) if modoptions is not None else None
        replay[option] = raw_value.strip() if raw_value and raw_value.strip() else None
    replay["reports"] = len(rows)
    return replay, rows


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"non-standard JSON constant {constant!r}")


def _recover_truncated_desc_utf8(payload: bytes) -> str:
    def fix_desc(match: re.Match[bytes]) -> bytes:
        fixed = match.group(2).decode("utf-8", errors="replace").encode("utf-8")
        return match.group(1) + fixed + match.group(3)

    repaired = _DESC_FIELD_BYTES.sub(fix_desc, payload)
    return repaired.decode("utf-8")


def _require_optional_string(value: Any, label: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise DemoError(f"widget entry {label!r} must be a str or None, got {value!r}")
    return value


def _require_int32(value: Any, label: str, *, minimum: int = _INT32_MIN) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DemoError(f"widgets_report {label!r} must be an int, got {value!r}")
    if value < minimum or value > _INT32_MAX:
        raise DemoError(f"widgets_report {label!r} out of range: {value}")
    return value


def _iter_widget_stream_events(data: bytes) -> list[tuple[str, Any]]:
    events: list[tuple[str, Any]] = []
    for _, packet in iter_packets(data):
        packet_id = packet[0]
        if packet_id == PACKET_CREATE_NEWPLAYER:
            if len(packet) < NEWPLAYER_HEADER.size:
                raise DemoError(f"truncated CREATE_NEWPLAYER packet: {len(packet)} bytes")
            _, size, player_id, spectator, team_id = NEWPLAYER_HEADER.unpack_from(packet)
            if size != len(packet):
                raise DemoError(
                    f"CREATE_NEWPLAYER size mismatch: header {size}, actual {len(packet)}"
                )
            if len(packet) == NEWPLAYER_HEADER.size or packet[-1] != 0:
                raise DemoError("CREATE_NEWPLAYER player name is not NUL-terminated")
            events.append(("newplayer", (player_id, bool(spectator), team_id)))
            continue
        if packet_id != PACKET_LUAMSG:
            continue
        if len(packet) < LUAMSG_HEADER.size:
            raise DemoError(f"truncated LUAMSG packet: {len(packet)} bytes")
        _, size, player_id, _, _ = LUAMSG_HEADER.unpack_from(packet)
        if size != len(packet):
            raise DemoError(f"LUAMSG size mismatch: header {size}, actual {len(packet)}")
        message = bytes(packet[LUAMSG_HEADER.size :])
        event = decode_match_event(message)
        report = widget_report(player_id, event) if event is not None else None
        if report is not None:
            events.append(("report", report))
    return events


def _parse_script_int(value: str, label: str) -> int:
    text = value.strip()
    try:
        return int(text, 10)
    except ValueError as error:
        raise DemoError(f"invalid integer for {label!r} in start script: {value!r}") from error


def _script_roster(root: TdfSection) -> tuple[dict[int, int], set[int], int]:
    game = root.section("game")
    if game is None:
        return {}, set(), 0
    team_remap: dict[int, int] = {}
    for script_team in range(MAX_TEAMS):
        if game.section(f"team{script_team}") is not None:
            team_remap[script_team] = len(team_remap)
    teams: dict[int, int] = {}
    spectators: set[int] = set()
    engine_player_id = 0
    for script_player in range(MAX_PLAYERS):
        section = game.section(f"player{script_player}")
        if section is None:
            continue
        player_id = engine_player_id
        engine_player_id += 1
        raw_spectator = section.value("spectator")
        spectator = (
            0
            if raw_spectator is None or not raw_spectator.strip()
            else _parse_script_int(raw_spectator, "spectator")
        )
        if spectator != 0:
            spectators.add(player_id)
            continue
        raw_team = section.value("team")
        if raw_team is None or not raw_team.strip():
            raise DemoError(f"player{script_player} in start script is missing 'team'")
        script_team = _parse_script_int(raw_team, "team")
        if script_team not in team_remap:
            raise DemoError(
                f"player{script_player} in start script references unknown team {script_team}"
            )
        teams[player_id] = team_remap[script_team]
    return teams, spectators, len(team_remap)


def player_widgets(reports: pl.DataFrame) -> pl.DataFrame:
    """Per replay and team: the enabled user widgets and those that automate build orders.

    A player can send more than one report; a widget counts when any of them has it enabled.
    """
    if reports.is_empty():
        return pl.DataFrame(
            schema={
                "replay_file_name": pl.String,
                "team_id": pl.Int32,
                "widgets": pl.List(pl.String),
                "automation_widgets": pl.List(pl.String),
            }
        )
    return (
        reports.select("replay_file_name", "team_id", "widgets")
        .explode("widgets")
        .unnest("widgets")
        .group_by("replay_file_name", "team_id")
        .agg(pl.col("name").filter(pl.col("state") == ENABLED).unique().sort().alias("widgets"))
        .with_columns(
            pl.col("widgets")
            .list.eval(pl.element().filter(pl.element().is_in(list(AUTOMATION_WIDGETS))))
            .alias("automation_widgets")
        )
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "inputs", nargs="*", type=Path, help=f"files or dirs (default {data_dir() / 'replays'})"
    )
    parser.add_argument("--out", type=Path, default=data_dir() / "widgets")
    parser.add_argument("--jobs", type=int, default=default_jobs(), help="parallel readers")
    parser.add_argument(
        "--since",
        type=date.fromisoformat,
        help="read only the partitions of directories from this date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--until",
        type=date.fromisoformat,
        help="read only the partitions of directories before this date (YYYY-MM-DD)",
    )


def run(args: argparse.Namespace) -> int:
    replays: list[Path] = []
    for input_path in args.inputs or [data_dir() / "replays"]:
        if input_path.is_dir():
            replays += find_files(input_path, "*.sdfz", since=args.since, until=args.until)
        elif input_path.suffix == ".sdfz":
            replays.append(input_path)
    print(f"{len(replays)} replays", file=sys.stderr)
    replay_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for count, (replay, rows) in enumerate(
            pool.map(read_replay, replays, chunksize=16), start=1
        ):
            replay_rows.append(replay)
            report_rows += rows
            if count % 1000 == 0:
                print(f"{count} of {len(replays)} replays read", file=sys.stderr)
    args.out.mkdir(parents=True, exist_ok=True)
    replay_frame = pl.from_dicts(replay_rows, schema=REPLAY_SCHEMA).sort("replay_file_name")
    report_frame = pl.from_dicts(report_rows, schema=REPORT_SCHEMA).sort(
        "replay_file_name", "player_id", "frame"
    )
    replay_frame.write_parquet(args.out / REPLAYS_FILE)
    report_frame.write_parquet(args.out / REPORTS_FILE)
    failed = replay_frame["error"].is_not_null().sum()
    with_reports = (replay_frame["reports"] > 0).sum()
    print(
        f"{replay_frame.height} replays ({failed} unreadable), {with_reports} with reports, "
        f"{report_frame.height} reports of players, in {args.out}",
        file=sys.stderr,
    )
    return 0
