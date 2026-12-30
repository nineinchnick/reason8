"""Parse `.sdfz` replays into the Parquet tables, with the pinned sdfz-demo-parser.

Usage::

    tools/fetch-parser.sh                # once: download the pinned parser binary
    uv run reason8 parse                 # data/replays/**/*.sdfz -> data/tables/date=*/
    uv run reason8 parse --since 2026-11-01 --until 2026-11-08    # the replays of one week
    uv run reason8 parse DIR_OR_FILE ... --out OUT --jobs 24

Each replay becomes one document in memory (`compact`, the shape `reason8.replays.replay.Replay`
reads, see docs/reference/replay-format.md), which is turned into the rows of the tables
(`reason8.replays.tables`) and kept only there: the days of the replays parsed are rewritten in
``<out>/date=YYYY-MM-DD/``, one file per table. Directories are searched at any depth;
``--since`` and ``--until`` read only their partitions. A replay is done when the games table
of its day lists it with the size of its file; the others are parsed, all of them with
``--force``. Every replay tried gets an entry in ``<out>/_index.jsonl``: its status, the error
of one that failed (it is tried again next time), its sizes and the seconds it took.
Default paths are under the data directory (``REASON8_DATA_DIR``, or ``data/`` in the repo).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import polars as pl

from reason8.paths import PARTITION_PREFIX, data_dir, find_files, partition, require_partitioned
from reason8.replays import tables
from reason8.replays.codes import (
    LUAUI_AI_ID,
    MAPDRAW_ACTIONS,
    TEAM_ACTIONS,
    command_record,
    round_number,
    round_numbers,
)
from reason8.replays.replay import FORMAT
from reason8.replays.sdfz import GAME_SPEED, RawCommandPacket, read_command_packets_file

PARSER_VERSION, PARSER_SHA256 = Path(__file__).with_name("parser.pin").read_text().split()
COMMAND_PACKET_NAMES = ("COMMAND", "AICOMMAND", "AICOMMANDS")

# Packet types we ask the parser for. Everything else (frame/sync/ping noise,
# system/log messages, setup text containing names) is dropped at the source.
INCLUDE_PACKETS = [
    "STARTPLAYING",
    "CHAT",
    "COMMAND",
    "SELECT",
    "PAUSE",
    "AICOMMAND",
    "AICOMMANDS",
    "AISHARE",
    "SHARE",
    "SETSHARE",
    "GAMEOVER",
    "MAPDRAW_OLD",
    "MAPDRAW",
    "STARTPOS",
    "PLAYERLEFT",
    "TEAM",
    "QUIT",
    "LUAMSG",  # needed for the UNITDEFS table and the faction picker; not kept
]


class ParseError(Exception):
    pass


def run_parser(parser: Path, replay: Path, *, header_only: bool = False, timeout: float = 600):
    command = [str(parser), str(replay), "--compact"]
    if header_only:
        command.append("--header-only")
    else:
        command += ["--include-packets", ",".join(INCLUDE_PACKETS)]
    process = subprocess.run(command, capture_output=True, timeout=timeout)
    if process.returncode != 0:
        message = (
            process.stderr.decode("utf-8", "replace").strip() or f"exit code {process.returncode}"
        )
        raise ParseError(f"sdfz-demo-parser: {message}")
    return process.stdout


def compact(parsed: dict[str, Any], raw: list[RawCommandPacket], source: dict[str, Any]):
    """Turn sdfz-demo-parser output (plus raw command ids) into our compact document."""
    info = parsed["info"]
    header = parsed["header"]
    packets = parsed.get("packets", [])

    unitdefs: list[str] = []
    for packet in packets:
        packet_data = packet.get("data") or {}
        if packet["name"] == "LUAMSG" and isinstance(packet_data.get("data"), dict):
            if packet_data["data"].get("name") == "UNITDEFS":
                unitdefs = packet_data["data"]["data"]
                break

    start_time = None
    for packet in packets:
        if packet["name"] == "STARTPLAYING" and packet["data"]["countdown"] == 0:
            start_time = packet["fullGameTime"]
            break

    def packet_frame(packet: dict[str, Any]) -> int | None:
        if start_time is None:
            return None
        return round((packet["fullGameTime"] - start_time) * GAME_SPEED)

    player_team = {player["playerId"]: player["teamId"] for player in info.get("players", [])}
    ai_team = {ai["aiId"]: ai["teamId"] for ai in info.get("ais", [])}

    command_packet_count = sum(packet["name"] in COMMAND_PACKET_NAMES for packet in packets)
    if command_packet_count != len(raw):
        raise ParseError(
            f"command packet count mismatch: parser {command_packet_count}, raw reader {len(raw)}"
        )
    raw_packets = iter(raw)

    events: list[dict[str, Any]] = []
    for packet in packets:
        name = packet["name"]
        frame = packet_frame(packet)
        if name in COMMAND_PACKET_NAMES:
            raw_packet = next(raw_packets)
            events.extend(
                _command_events(
                    packet,
                    raw_packet,
                    frame,
                    player_team=player_team,
                    ai_team=ai_team,
                    unitdefs=unitdefs,
                )
            )
            continue
        packet_data = packet.get("data") or {}
        if name == "SELECT":
            events.append(
                {
                    "frame": frame,
                    "type": "select",
                    "player": packet_data["playerNum"],
                    "units": packet_data["selectedUnitIds"],
                }
            )
        elif name == "STARTPLAYING":
            if packet_data["countdown"] == 0:
                events.append({"frame": frame, "type": "start"})
        elif name == "STARTPOS":
            events.append(
                {
                    "frame": frame,
                    "type": "startpos",
                    "player": packet_data["playerNum"],
                    "team": packet_data["teamId"],
                    "ready": packet_data["readyState"],
                    "x": round_number(packet_data["x"]),
                    "z": round_number(packet_data["z"]),
                }
            )
        elif name == "CHAT":
            events.append(
                {
                    "frame": frame,
                    "type": "chat",
                    "player": packet_data["fromId"],
                    "to": packet_data["toId"],
                    "message": packet_data["message"],
                }
            )
        elif name in ("MAPDRAW", "MAPDRAW_OLD"):
            event = {
                "frame": frame,
                "type": "mapdraw",
                "player": packet_data["playerNum"],
                "action": MAPDRAW_ACTIONS.get(
                    packet_data["mapDrawAction"], packet_data["mapDrawAction"]
                ),
                "x": packet_data["x"],
                "z": packet_data["z"],
            }
            for key in ("x2", "z2", "label"):
                if packet_data.get(key) is not None:
                    event[key] = packet_data[key]
            if packet_data.get("fromLua"):
                event["from_lua"] = True
            events.append(event)
        elif name == "SHARE":
            events.append(
                {
                    "frame": frame,
                    "type": "share",
                    "player": packet_data["playerNum"],
                    "to_team": packet_data["shareTeam"],
                    "units": packet_data["shareUnits"],
                    "metal": round_number(packet_data["shareMetal"]),
                    "energy": round_number(packet_data["shareEnergy"]),
                }
            )
        elif name == "SETSHARE":
            events.append(
                {
                    "frame": frame,
                    "type": "setshare",
                    "player": packet_data["playerNum"],
                    "team": packet_data["teamId"],
                    "metal": round_number(packet_data["metalShareFraction"]),
                    "energy": round_number(packet_data["energyShareFraction"]),
                }
            )
        elif name == "AISHARE":
            events.append(
                {
                    "frame": frame,
                    "type": "aishare",
                    "player": packet_data["playerNum"],
                    "ai": packet_data["aiId"],
                    "from_team": packet_data["sourceTeam"],
                    "to_team": packet_data["destTeam"],
                    "metal": round_number(packet_data["metal"]),
                    "energy": round_number(packet_data["energy"]),
                    "units": packet_data["unitIds"],
                }
            )
        elif name == "GAMEOVER":
            events.append(
                {
                    "frame": frame,
                    "type": "gameover",
                    "player": packet_data["playerNum"],
                    "winners": packet_data["winningAllyTeams"],
                }
            )
        elif name == "PLAYERLEFT":
            events.append(
                {
                    "frame": frame,
                    "type": "playerleft",
                    "player": packet_data["playerNum"],
                    "reason": packet_data["reason"],
                }
            )
        elif name == "TEAM":
            events.append(
                {
                    "frame": frame,
                    "type": "team",
                    "player": packet_data["playerNum"],
                    "action": TEAM_ACTIONS.get(packet_data["action"], packet_data["action"]),
                    "param": packet_data["param"],
                }
            )
        elif name == "PAUSE":
            events.append(
                {
                    "frame": frame,
                    "type": "pause",
                    "player": packet_data["playerNum"],
                    "paused": packet_data["paused"],
                }
            )
        elif name == "QUIT":
            events.append({"frame": frame, "type": "quit"})
        elif name == "LUAMSG":
            pass
        else:
            raise ParseError(f"unhandled packet: {name!r}")

    gameover_frame = next((event["frame"] for event in events if event["type"] == "gameover"), None)
    meta = dict(info["meta"])
    meta.update(
        {
            "demoVersion": header["version"],
            "gameTime": header["gameTime"],
            "wallclockTime": header["wallclockTime"],
            "startFrame": 0 if start_time is not None else None,
            "endFrame": gameover_frame,
            "serverMatchId": info.get("hostSettings", {}).get("server_match_id"),
        }
    )

    def pick(record: dict[str, Any], keys: list[str]) -> dict[str, Any]:
        return {key: record[key] for key in keys if key in record}

    player_keys = [
        "playerId",
        "teamId",
        "allyTeamId",
        "name",
        "userId",
        "faction",
        "rank",
        "skill",
        "skillUncertainty",
        "startPos",
    ]
    ai_keys = [
        "aiId",
        "teamId",
        "allyTeamId",
        "name",
        "shortName",
        "version",
        "faction",
        "startPos",
    ]
    return {
        "format": FORMAT,
        "source": source,
        "meta": meta,
        "allyTeams": info.get("allyTeams", []),
        "players": [pick(player, player_keys) for player in info.get("players", [])],
        "ais": [pick(ai, ai_keys) for ai in info.get("ais", [])],
        "spectators": [
            pick(spectator, ["playerId", "name", "userId"])
            for spectator in info.get("spectators", [])
        ],
        "modoptions": info.get("gameSettings", {}),
        "mapoptions": info.get("mapSettings", {}),
        "restrictions": info.get("restrictions", {}),
        "unitdefs": unitdefs,
        "statistics": parsed.get("statistics"),
        "events": events,
    }


def _command_events(
    packet: dict[str, Any],
    raw_packet: RawCommandPacket,
    frame: int | None,
    *,
    player_team: dict[int, int],
    ai_team: dict[int, int],
    unitdefs: list[str],
) -> Iterator[dict[str, Any]]:
    name = packet["name"]
    data = packet.get("data") or {}
    parsed_commands = data["commands"] if name == "AICOMMANDS" else [data["command"]]
    if len(parsed_commands) != len(raw_packet.commands) or any(
        round_numbers(parsed_command["params"]) != round_numbers(raw_command.params)
        for parsed_command, raw_command in zip(parsed_commands, raw_packet.commands, strict=True)
    ):
        raise ParseError(f"command packet mismatch at t={packet['fullGameTime']}")

    player = data["playerNum"]
    base: dict[str, Any] = {"frame": frame, "type": "cmd", "player": player, "via": name}
    if name == "COMMAND":
        team = player_team.get(player)
    else:
        ai_id = data["aiId"]
        base["ai"] = ai_id
        if ai_id == LUAUI_AI_ID:
            team = player_team.get(player)
        else:
            team = data.get("aiTeamId", ai_team.get(ai_id))
    base["team"] = team

    recipients = _command_recipients(name, data, len(parsed_commands))
    for raw_command, units in zip(raw_packet.commands[: len(recipients)], recipients, strict=True):
        event = dict(base)
        if units is not None:
            event["units"] = units
        record = command_record(
            raw_command.cmd_id, raw_command.options, list(raw_command.params), unitdefs
        )
        if not unitdefs and _has_build_command(record):
            raise ParseError("BUILD command without UNITDEFS")
        event.update(record)
        yield event


def _has_build_command(record: dict[str, Any]) -> bool:
    if record.get("cmd") == "BUILD":
        return True
    inner = record.get("inner")
    return isinstance(inner, dict) and _has_build_command(inner)


def _command_recipients(
    name: str, data: dict[str, Any], command_count: int
) -> list[list[int] | None]:
    if name == "COMMAND":
        return [None]  # current selection, see "select" events
    if name == "AICOMMAND":
        return [[data["command"]["unitId"]]]
    unit_ids = data["unitIds"]
    if data["pairwise"]:
        # Recoil applies min(unitCount, commandCount) pairs (rts/Net/NetCommands.cpp).
        pair_count = min(len(unit_ids), command_count)
        return [unit_ids[index : index + 1] for index in range(pair_count)]
    return [unit_ids] * command_count


def default_jobs() -> int:
    """Three quarters of the CPU threads: parsing is CPU-bound, leave room for the rest."""
    return max(1, (os.cpu_count() or 1) * 3 // 4)


def default_parser() -> Path:
    """The pinned parser binary that ``tools/fetch-parser.sh`` downloads into the data directory."""
    return data_dir() / "tools" / f"sdfz-demo-parser-{PARSER_VERSION}" / "sdfz-demo-parser"


def parse_replay(parser: Path, replay: Path) -> tuple[dict[str, Any], int]:
    """Parse one replay. Returns the compact document and the size of the parser's JSON."""
    if parser.parent == Path("."):
        executable = shutil.which(parser.name)
        if executable is None:
            raise FileNotFoundError(f"parser not found on PATH: {parser}")
        parser = Path(executable).absolute()
    stat = parser.stat()
    label = _parser_label(parser, stat.st_dev, stat.st_ino, stat.st_ctime_ns)
    parser_output = run_parser(parser, replay)
    parsed = json.loads(parser_output)
    raw = read_command_packets_file(replay)
    source = {
        "file": replay.name,
        "bytes": replay.stat().st_size,
        "parser": label,
    }
    return compact(parsed, raw, source), len(parser_output)


@lru_cache
def _parser_label(parser: Path, device: int, inode: int, changed_ns: int) -> str:
    # Each worker hashes the executable once unless it changes between replays.
    with parser.open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    if digest == PARSER_SHA256:
        return f"sdfz-demo-parser {PARSER_VERSION}"
    return f"custom {parser.name} sha256:{digest}"


def parse_into(parser: Path, replay: Path, staging: Path) -> dict[str, Any]:
    """Parse one replay and stage its rows (`reason8.replays.tables.stage`); return its entry
    of the index, with the error instead when it fails."""
    entry: dict[str, Any] = {"file": replay.name, "sdfz_bytes": replay.stat().st_size}
    start_time = time.perf_counter()
    try:
        document, parser_json_bytes = parse_replay(parser, replay)
        tables.stage(tables.replay_tables(document, replay.stem), staging, replay.stem)
        meta = document["meta"]
        entry.update(
            status="ok",
            game=meta.get("game"),
            engine=meta.get("engine"),
            map=meta.get("map"),
            gameId=meta.get("gameId"),
            events=len(document["events"]),
            parser_json_bytes=parser_json_bytes,
        )
    except Exception as error:  # record any failure per file, keep going
        entry.update(status="error", error=f"{type(error).__name__}: {error}"[:2000])
        try:  # still try to learn the game version, for failure stats
            meta = json.loads(run_parser(parser, replay, header_only=True))["info"]["meta"]
            entry.update(game=meta.get("game"), engine=meta.get("engine"), map=meta.get("map"))
        except Exception:
            pass
    entry["seconds"] = round(time.perf_counter() - start_time, 3)
    return entry


def find_replays(
    inputs: list[Path], since: date | None = None, until: date | None = None
) -> list[Path]:
    """The replays given and those in the directories given (with ``since`` or ``until``, in
    their date partitions of that range)."""
    found: list[Path] = []
    for input_path in inputs:
        if input_path.is_dir():
            found += find_files(input_path, "*.sdfz", since=since, until=until)
        elif input_path.suffix == ".sdfz":
            found.append(input_path)
    return found


def read_index(directory: Path) -> dict[str, dict[str, Any]]:
    """The index of the replays tried, in a tables directory, by replay file name."""
    path = directory / tables.INDEX_NAME
    if not path.exists():
        return {}
    return parse_index(path.read_text())


def parse_index(text: str) -> dict[str, dict[str, Any]]:
    """Index entries by replay file name, from the text of an index file."""
    entries = (json.loads(line) for line in text.splitlines() if line.strip())
    return {entry["file"]: entry for entry in entries}


def write_index(directory: Path, index: dict[str, dict[str, Any]]) -> None:
    path = directory / tables.INDEX_NAME
    directory.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(index_text(index))
    os.replace(temporary_path, path)


def index_text(index: dict[str, dict[str, Any]]) -> str:
    """The text of an index file: one JSON line per replay, sorted by file name."""
    return "".join(json.dumps(entry) + "\n" for entry in sorted(index.values(), key=_file_key))


def merge_indexes(destination: bytes, source: bytes) -> bytes | None:
    """Entries of both index files, the ``source`` entry winning for a replay in both.

    Returns ``None`` when ``destination`` already holds every entry of the result.
    """
    entries = parse_index(destination.decode())
    merged = entries | parse_index(source.decode())
    return index_text(merged).encode() if merged != entries else None


def _file_key(entry: dict[str, Any]) -> str:
    return entry["file"]


def summarize(entries: list[dict[str, Any]]) -> str:
    succeeded = [entry for entry in entries if entry["status"] == "ok"]
    lines = [f"{len(succeeded)} ok, {len(entries) - len(succeeded)} failed"]
    if succeeded:

        def mean(field_name: str) -> float:
            return sum(entry[field_name] for entry in succeeded) / len(succeeded)

        lines.append(
            f"per replay: {mean('seconds'):.2f} s, sdfz {mean('sdfz_bytes') / 1e6:.2f} MB, "
            f"parser JSON {mean('parser_json_bytes') / 1e6:.1f} MB"
        )
    for title, fields in (
        ("failures per game version", ("game",)),
        ("failures per engine", ("engine",)),
    ):
        lines.append(title + ":")
        for version, (failed_count, replay_count) in failures_by(entries, fields).items():
            lines.append(f"  {' / '.join(version)}: {failed_count}/{replay_count} failed")
    return "\n".join(lines)


def failures_by(
    entries: list[dict[str, Any]], fields: tuple[str, ...]
) -> dict[tuple[str, ...], tuple[int, int]]:
    """``(failed, total)`` replay counts per value of ``fields`` (e.g. ``("engine",)``)."""
    totals: Counter[tuple[str, ...]] = Counter()
    failed: Counter[tuple[str, ...]] = Counter()
    for entry in entries:
        key = tuple(str(entry.get(field_name)) for field_name in fields)
        totals[key] += 1
        if entry["status"] != "ok":
            failed[key] += 1
    return {key: (failed[key], totals[key]) for key in sorted(totals)}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "inputs", nargs="*", type=Path, help=f"files or dirs (default {data_dir() / 'replays'})"
    )
    parser.add_argument("--out", type=Path, default=data_dir() / tables.AREA, help="the tables")
    parser.add_argument("--parser", type=Path, default=default_parser())
    parser.add_argument(
        "--jobs",
        type=int,
        default=default_jobs(),
        help="parallel parses (default: three quarters of the CPU threads)",
    )
    parser.add_argument("--force", action="store_true", help="parse replays already done again")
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


def plan_days(
    replays: list[Path],
    out_dir: Path,
    parser: Path,
    force: bool = False,
    *,
    allow_corrupt: bool = False,
) -> list[tables.DayPlan]:
    """The replays to parse, per day: those the day's tables lack or hold for a replay file
    of another size, or all of them with ``force``. A day whose tables are missing a table
    or of another layout is rebuilt from the replays parsed now; corrupt Parquet tables are
    rebuilt only when `allow_corrupt` is True (complete day inputs)."""
    by_day: dict[str, list[Path]] = defaultdict(list)
    for replay in replays:
        by_day[partition(replay.name).removeprefix(PARTITION_PREFIX)].append(replay)
    plans = []
    for day, day_replays in sorted(by_day.items()):
        partition_dir = out_dir / tables.partition_of(day)
        try:
            stored = tables.stored_replays(partition_dir, day, allow_corrupt=allow_corrupt) or {}
        except pl.exceptions.ComputeError as error:
            raise ParseError(
                f"{day}: corrupt Parquet table in {partition_dir}; remove the corrupt day "
                f"partition before rebuilding ({error})"
            ) from error
        to_parse = [
            replay
            for replay in sorted(day_replays)
            if force or stored.get(replay.stem) != replay.stat().st_size
        ]
        plans.append(tables.DayPlan(day, [(parser, replay) for replay in to_parse], stored))
    return plans


def run(args: argparse.Namespace) -> int:
    if not args.parser.exists():
        print(
            f"parser not found at {args.parser}; run tools/fetch-parser.sh first", file=sys.stderr
        )
        return 2
    input_paths = args.inputs or [data_dir() / "replays"]
    replays = find_replays(input_paths, args.since, args.until)
    args.out.mkdir(parents=True, exist_ok=True)
    require_partitioned(args.out, "*" + tables.SUFFIX)
    plans = plan_days(replays, args.out, args.parser, args.force)
    count = sum(len(plan.tasks) for plan in plans)
    print(f"{len(replays)} replays, {count} to parse", file=sys.stderr)
    index = read_index(args.out)
    results: list[dict[str, Any]] = []

    def record(entry: dict[str, Any]) -> None:
        results.append(entry)
        index[entry["file"]] = entry
        status = entry["status"] if entry["status"] == "ok" else entry["error"]
        print(f"{entry['seconds']:7.2f}s {entry['file']}: {status}", file=sys.stderr)
        if len(results) % 50 == 0:
            write_index(args.out, index)

    days = tables.update_days(plans, args.out, parse_into, jobs=max(1, args.jobs), on_entry=record)
    write_index(args.out, index)
    if results:
        print(summarize(results), file=sys.stderr)
        print(tables.summarize(days), file=sys.stderr)
    return 0
