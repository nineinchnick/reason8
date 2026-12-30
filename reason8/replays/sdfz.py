"""Read a Recoil replay (`.sdfz`) directly: its header and its command packets.

The header says which engine, game version and map a replay needs, without running the
engine (``reason8 header REPLAY`` prints it). Player names are in the embedded start script
and are deliberately not printed.

sdfz-demo-parser (v5.15.1) drops the numeric command id from its JSON output whenever it has
no name for it, which is the case for every BAR custom command (factory quota toggle, area
mex, set target, ...). It also reads the shared command id of `AICOMMANDS` packets as
*unsigned*, so BUILD orders sent by widgets come out unnamed. `read_command_packets()` walks
the demo stream itself and returns the raw ids, so `reason8.replays.parse` can put them back.
Everything else still comes from sdfz-demo-parser.

Layout (rts/System/LoadSave/demofile.h in the engine): a gzip stream holding a packed
little-endian DemoFileHeader, then the start script, then the command stream.
https://github.com/beyond-all-reason/RecoilEngine/blob/master/rts/System/LoadSave/demofile.h
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import struct
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

MAGIC = b"spring demofile\0"
DEMO_VERSION = 5
# magic, version, headerSize, versionString, gameID, unixTime, then 12 ints
HEADER = struct.Struct("<16sii256s16sQ12i")
GAME_SPEED = 30  # simulation frames per game second

PACKET_COMMAND = 11
PACKET_AICOMMAND = 14
PACKET_AICOMMANDS = 15
COMMAND_PACKETS = {PACKET_COMMAND, PACKET_AICOMMAND, PACKET_AICOMMANDS}

_TDF_SECTION_HEADER = re.compile(r"\[([^\]\r\n]+)\]")
_TDF_KEY = re.compile(r"([^\s=]+)[ \t]*=[ \t]*")
_TDF_QUOTED_VALUE = re.compile(r'"([^\n"]*)"[ \t]*;+')
_TDF_UNQUOTED_VALUE = re.compile(r"([^\n;]*);+")


class DemoError(ValueError):
    pass


@dataclass
class TdfSection:
    """One TDF section: child sections and values by lower-cased name (last wins)."""

    entries: dict[str, str | TdfSection] = field(default_factory=dict)

    def section(self, name: str) -> TdfSection | None:
        child = self.entries.get(name.lower())
        return child if isinstance(child, TdfSection) else None

    def value(self, name: str) -> str | None:
        item = self.entries.get(name.lower())
        return item if isinstance(item, str) else None


def parse_tdf(script: str) -> TdfSection:
    """Parse a Recoil TDF start script following ``gamedata/parse_tdf.lua``: keep section
    whitespace, keep sections under different parents apart, honor quoted values, repeated
    semicolons, line boundaries and last-definition-wins semantics."""
    text = script.rstrip("\x00")
    length = len(text)

    def skip_ignored(position: int) -> int:
        while position < length:
            if text[position].isspace():
                position += 1
            elif text.startswith("//", position):
                newline = text.find("\n", position + 2)
                position = length if newline == -1 else newline + 1
            elif text.startswith("/*", position):
                end = text.find("*/", position + 2)
                if end == -1:
                    raise DemoError("unterminated /* comment in start script")
                position = end + 2
            else:
                break
        return position

    def parse_body(position: int, target: TdfSection, *, top: bool) -> int:
        while True:
            position = skip_ignored(position)
            if position >= length:
                if not top:
                    raise DemoError("unterminated section in start script")
                return position
            char = text[position]
            if char == "}":
                if top:
                    raise DemoError("unexpected '}' in start script")
                return position + 1
            if char == "[":
                header = _TDF_SECTION_HEADER.match(text, position)
                if header is None:
                    raise DemoError("malformed or empty section header in start script")
                name = header.group(1).lower()
                position = skip_ignored(header.end())
                if position >= length or text[position] != "{":
                    raise DemoError(f"expected '{{' after [{name}] in start script")
                child = TdfSection()
                position = parse_body(position + 1, child, top=False)
                target.entries[name] = child
                continue
            key_match = _TDF_KEY.match(text, position)
            if key_match is None:
                raise DemoError(
                    f"malformed key in start script near {text[position : position + 30]!r}"
                )
            key = key_match.group(1).lower()
            position = key_match.end()
            val_match = _TDF_QUOTED_VALUE.match(text, position)
            if val_match is None:
                val_match = _TDF_UNQUOTED_VALUE.match(text, position)
            if val_match is None:
                raise DemoError(f"unterminated value for {key!r} in start script")
            target.entries[key] = val_match.group(1)
            position = val_match.end()

    root = TdfSection()
    parse_body(0, root, top=True)
    return root


@dataclass(frozen=True)
class DemoHeader:
    engine_version: str
    game_id: str
    unix_time: int
    game_seconds: int
    wallclock_seconds: int
    num_players: int
    num_teams: int
    game: str
    map: str
    script: str

    @property
    def frames(self) -> int:
        return self.game_seconds * GAME_SPEED

    @property
    def engine_tag(self) -> str:
        """The release tag of the engine: "2026.09.03 BAR" -> "2026.09.03"."""
        return self.engine_version.split()[0] if self.engine_version else ""


def script_value(script: str, key: str) -> str:
    """A direct `key=value;` of the top-level ``[game]`` section of a start script."""
    game = parse_tdf(script).section("game")
    if game is None:
        return ""
    return game.value(key) or ""


def parse_header(raw: bytes) -> DemoHeader:
    fields = _unpack_header(raw)
    _, _, header_size, version_string, game_id, unix_time = fields[:6]
    script_size, _stream_size, game_time, wallclock_time, num_players = fields[6:11]
    num_teams = fields[13]
    script_end = header_size + script_size
    if script_end > len(raw):
        raise DemoError(f"truncated start script: need {script_end} bytes, have {len(raw)}")
    script = raw[header_size:script_end].decode("utf-8", "replace")
    game_section = parse_tdf(script).section("game")
    return DemoHeader(
        engine_version=version_string.split(b"\0", 1)[0].decode("ascii", "replace"),
        game_id=game_id.hex(),
        unix_time=unix_time,
        game_seconds=game_time,
        wallclock_seconds=wallclock_time,
        num_players=num_players,
        num_teams=num_teams,
        game=(game_section.value("gametype") or "") if game_section is not None else "",
        map=(game_section.value("mapname") or "") if game_section is not None else "",
        script=script,
    )


def read_header(path: str | Path, max_script: int = 4 << 20) -> DemoHeader:
    """Read only the start of the file: the header and the start script."""
    with gzip.open(path, "rb") as file:
        header_bytes = file.read(HEADER.size)
        fields = _unpack_header(header_bytes)
        header_size, script_size = fields[2], fields[6]
        if script_size > max_script:
            raise DemoError(f"start script size {script_size} exceeds max_script {max_script}")
        remaining = header_size - HEADER.size + script_size
        rest = file.read(remaining) if remaining else b""
    return parse_header(header_bytes + rest)


@dataclass(frozen=True)
class RawCommand:
    cmd_id: int
    options: int
    params: tuple[float, ...]


@dataclass(frozen=True)
class RawCommandPacket:
    packet_id: int
    commands: tuple[RawCommand, ...]


def iter_packets(data: bytes) -> Iterator[tuple[float, memoryview]]:
    """Every packet of an uncompressed demo, in order: its game time (seconds since the
    demo started) and its bytes, which start with the packet id."""
    stream = _demo_stream(data)
    offset = 0
    end = len(stream)
    while offset + 8 <= end:
        game_time, length = struct.unpack_from("<fI", stream, offset)
        if length == 0:
            raise DemoError(f"zero-length demo packet at offset {offset}")
        packet_end = offset + 8 + length
        if packet_end > end:
            raise DemoError(
                f"truncated demo packet at offset {offset}: length {length}, "
                f"remaining {end - offset - 8}"
            )
        packet = stream[offset + 8 : packet_end]
        offset = packet_end
        yield game_time, packet
    if offset != end:
        raise DemoError(f"trailing partial packet in demo stream: {end - offset} bytes")


def read_command_packets(data: bytes) -> list[RawCommandPacket]:
    """Return every COMMAND/AICOMMAND/AICOMMANDS packet of an uncompressed demo, in order."""
    return [
        _parse_command_packet(packet)
        for _, packet in iter_packets(data)
        if packet[0] in COMMAND_PACKETS
    ]


def read_command_packets_file(path: str | Path) -> list[RawCommandPacket]:
    with gzip.open(path, "rb") as file:
        return read_command_packets(file.read())


def _unpack_header(raw: bytes) -> tuple:
    if len(raw) < HEADER.size:
        if not MAGIC.startswith(raw) and not raw.startswith(MAGIC):
            raise DemoError("not a Recoil demo file (bad magic)")
        raise DemoError("too short to be a demo file")
    fields = HEADER.unpack_from(raw)
    magic, version, header_size = fields[0], fields[1], fields[2]
    script_size = fields[6]
    if magic != MAGIC:
        raise DemoError("not a Recoil demo file (bad magic)")
    if version != DEMO_VERSION:
        raise DemoError(f"unsupported demo version: {version}")
    if header_size < HEADER.size:
        raise DemoError(f"invalid demo header size: {header_size}")
    if script_size < 0:
        raise DemoError(f"negative start script size: {script_size}")
    return fields


def _demo_stream(data: bytes) -> memoryview:
    fields = _unpack_header(data)
    header_size, script_size, stream_size = fields[2], fields[6], fields[7]
    start = header_size + script_size
    if start > len(data):
        raise DemoError(f"truncated start script: need {start} bytes, have {len(data)}")
    if stream_size < 0:
        raise DemoError(f"negative demo stream size: {stream_size}")
    if stream_size == 0:
        # Recoil leaves demoStreamSize == 0 on interrupted recordings: read to EOF.
        return memoryview(data)[start:]
    if start + stream_size > len(data):
        raise DemoError(
            f"truncated demo stream: need {start + stream_size} bytes, have {len(data)}"
        )
    return memoryview(data)[start : start + stream_size]


def _read_floats(buffer: memoryview, offset: int, count: int) -> tuple[float, ...]:
    return struct.unpack_from(f"<{count}f", buffer, offset)


def _parse_command_packet(packet: memoryview) -> RawCommandPacket:
    if len(packet) < 3:
        raise DemoError(f"truncated command packet: {len(packet)} bytes")
    packet_id = packet[0]
    (embedded_size,) = struct.unpack_from("<H", packet, 1)
    if embedded_size != len(packet):
        raise DemoError(
            f"command packet {packet_id} size mismatch: embedded {embedded_size}, "
            f"actual {len(packet)}"
        )
    try:
        if packet_id == PACKET_COMMAND:
            # id u8, size u16, player u8, cmd i32, timeout i32, options u8, nparams u32, floats
            command_id, _timeout, options, param_count = struct.unpack_from("<iiBI", packet, 4)
            offset = 17 + 4 * param_count
            if offset != len(packet):
                raise DemoError(
                    f"COMMAND packet length mismatch: parsed {offset}, actual {len(packet)}"
                )
            commands = (RawCommand(command_id, options, _read_floats(packet, 17, param_count)),)
        elif packet_id == PACKET_AICOMMAND:
            # id u8, size u16, player u8, ai u8, team u8, unit i16, cmd i32, timeout i32,
            # options u8, nparams u32, floats
            command_id, _timeout, options, param_count = struct.unpack_from("<iiBI", packet, 8)
            offset = 21 + 4 * param_count
            if offset != len(packet):
                raise DemoError(
                    f"AICOMMAND packet length mismatch: parsed {offset}, actual {len(packet)}"
                )
            commands = (RawCommand(command_id, options, _read_floats(packet, 21, param_count)),)
        elif packet_id == PACKET_AICOMMANDS:
            # id u8, size u16, player u8, ai u8, pairwise u8, refCmdId i32, refOpts u8,
            # refSize u16, unitCount u16, unitIds u16*n, cmdCount u16, then per command:
            # [id i32 if refCmdId == 0] [opts u8 if refOpts == 0xFF] [size u16 if 0xFFFF] floats
            shared_command_id, shared_options, shared_param_count, unit_count = struct.unpack_from(
                "<iBHH", packet, 6
            )
            offset = 15 + 2 * unit_count
            (command_count,) = struct.unpack_from("<H", packet, offset)
            offset += 2
            command_list = []
            for _ in range(command_count):
                command_id = shared_command_id
                if shared_command_id == 0:
                    (command_id,) = struct.unpack_from("<i", packet, offset)
                    offset += 4
                options = shared_options
                if shared_options == 0xFF:
                    options = packet[offset]
                    offset += 1
                param_count = shared_param_count
                if shared_param_count == 0xFFFF:
                    (param_count,) = struct.unpack_from("<H", packet, offset)
                    offset += 2
                if offset + 4 * param_count > len(packet):
                    raise DemoError(
                        f"truncated AICOMMANDS parameters: need {offset + 4 * param_count}, "
                        f"have {len(packet)}"
                    )
                command_list.append(
                    RawCommand(command_id, options, _read_floats(packet, offset, param_count))
                )
                offset += 4 * param_count
            if offset != len(packet):
                raise DemoError(
                    f"AICOMMANDS packet length mismatch: parsed {offset}, actual {len(packet)}"
                )
            commands = tuple(command_list)
        else:
            raise ValueError(f"not a command packet: {packet_id}")
    except (struct.error, IndexError) as error:
        raise DemoError(f"truncated command packet {packet_id}: {error}") from error
    return RawCommandPacket(packet_id, commands)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("replay", type=Path, help="a replay file (.sdfz)")


def run(args: argparse.Namespace) -> int:
    info = asdict(read_header(args.replay))
    del info["script"]  # holds player names
    print(json.dumps(info, indent=1))
    return 0
