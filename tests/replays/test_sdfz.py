"""Tests for reading the header of a replay (no engine needed)."""

import gzip
import struct

import pytest

from reason8.replays import sdfz
from tests.replays.test_parse import aicommand_packet, aicommands_packet, command_packet
from tests.replays.test_parse import demo_bytes as demo_with_packets

SCRIPT = "[game]\n{\n\tgametype=Some Game test-1-abc;\n\tmapname=Some Map v1;\n}\n"


def demo_bytes(script: str = SCRIPT, engine: bytes = b"2026.09.03", game_seconds: int = 780):
    header = sdfz.HEADER.pack(
        sdfz.MAGIC,
        5,
        sdfz.HEADER.size,
        engine,
        bytes(range(16)),
        1795362080,
        len(script.encode()),  # scriptSize
        0,  # demoStreamSize
        game_seconds,
        928,  # wallclockTime
        14,  # numPlayers
        0,
        0,
        2,  # numTeams
        0,
        0,
        0,
        0,
    )
    return header + script.encode() + b"\x01\x02\x03"


def test_parse_header():
    header = sdfz.parse_header(demo_bytes())
    assert header.engine_version == "2026.09.03"
    assert header.engine_tag == "2026.09.03"
    assert header.game == "Some Game test-1-abc"
    assert header.map == "Some Map v1"
    assert header.game_seconds == 780
    assert header.frames == 780 * 30
    assert header.num_players == 14
    assert header.num_teams == 2
    assert header.game_id == bytes(range(16)).hex()


def test_engine_tag_drops_branch_suffix():
    header = sdfz.parse_header(demo_bytes(engine=b"105.1.1-2590-gb9462a0 BAR105"))
    assert header.engine_tag == "105.1.1-2590-gb9462a0"


def test_read_header_from_gzip(tmp_path):
    path = tmp_path / "replay.sdfz"
    path.write_bytes(gzip.compress(demo_bytes()))
    assert sdfz.read_header(path).map == "Some Map v1"


def test_bad_magic():
    with pytest.raises(sdfz.DemoError):
        sdfz.parse_header(b"x" * 400)


def test_parse_header_validates_version_sizes_and_truncation():
    valid = bytearray(demo_bytes())

    bad_version = bytearray(valid)
    struct.pack_into("<i", bad_version, 16, 4)
    with pytest.raises(sdfz.DemoError, match="unsupported demo version"):
        sdfz.parse_header(bytes(bad_version))

    small_header = bytearray(valid)
    struct.pack_into("<i", small_header, 20, sdfz.HEADER.size - 4)
    with pytest.raises(sdfz.DemoError, match="invalid demo header size"):
        sdfz.parse_header(bytes(small_header))

    neg_script = bytearray(valid)
    struct.pack_into("<i", neg_script, 304, -1)
    with pytest.raises(sdfz.DemoError, match="negative start script size"):
        sdfz.parse_header(bytes(neg_script))

    with pytest.raises(sdfz.DemoError, match="truncated start script"):
        sdfz.parse_header(bytes(valid[: sdfz.HEADER.size + 5]))


def test_parse_header_reads_direct_game_values_only():
    compact_script = "[game]{[modoptions]{mapname=Wrong Map;}gametype=Real Game;mapname=Real Map;}"
    header = sdfz.parse_header(demo_bytes(script=compact_script))
    assert header.game == "Real Game"
    assert header.map == "Real Map"


def test_read_header_distinguishes_oversized_script_from_truncation(tmp_path):
    path = tmp_path / "replay.sdfz"
    path.write_bytes(gzip.compress(demo_bytes()))
    with pytest.raises(sdfz.DemoError, match="exceeds max_script"):
        sdfz.read_header(path, max_script=10)


def test_parse_tdf_follows_recoil_grammar():
    script = """
    [game]
    {
        gametype="Quoted; {Game}";;
        MapName="Test" v2;
        padded=keep space ;
        [player0]
        {
            team="0";;
            old=stale;
        }
        [player0]
        {
            team=1;
        }
    }
    """
    game = sdfz.parse_tdf(script).section("game")
    assert game is not None
    assert game.value("gametype") == "Quoted; {Game}"
    assert game.value("mapname") == '"Test" v2'
    assert game.value("padded") == "keep space "
    player0 = game.section("player0")
    assert player0 is not None
    assert player0.value("team") == "1"
    assert player0.value("old") is None

    for bad in (
        "[game]{[]{}}",
        "[game]{bad key=1;}",
        "[game]{\nteam=0\nspectator=0;\n}",
        "[game]{a=1;} }",
        "[game]{/* unterminated",
    ):
        with pytest.raises(sdfz.DemoError):
            sdfz.parse_tdf(bad)


def test_iter_packets_and_stream_validation():
    with pytest.raises(sdfz.DemoError, match="too short"):
        list(sdfz.iter_packets(b"spring demofile\0" + b"\0" * 10))

    # demo_bytes has stream_size=0 with 3 trailing partial bytes (interrupted recording)
    with pytest.raises(sdfz.DemoError, match="trailing partial packet"):
        list(sdfz.iter_packets(demo_bytes()))

    # stream_size=0 with complete packets through EOF is a valid interrupted recording
    interrupted = bytearray(demo_with_packets([command_packet(-2, 0, [1.0])]))
    struct.pack_into("<i", interrupted, 308, 0)
    assert len(list(sdfz.iter_packets(bytes(interrupted)))) == 1
    with pytest.raises(sdfz.DemoError, match="truncated demo packet"):
        list(sdfz.iter_packets(bytes(interrupted[:-1])))

    # empty stream with no trailing bytes is valid
    assert list(sdfz.iter_packets(demo_with_packets([]))) == []

    # zero-length packet fails loudly
    zero_pkt = demo_with_packets([b""])
    with pytest.raises(sdfz.DemoError, match="zero-length"):
        list(sdfz.iter_packets(zero_pkt))

    # truncated stream
    full = demo_with_packets([command_packet(-2, 0, [1.0])])
    with pytest.raises(sdfz.DemoError, match="truncated demo stream"):
        list(sdfz.iter_packets(full[:-1]))

    # truncated packet inside stream
    bad_packet_stream = bytearray(full)
    stream_start = sdfz.HEADER.size + len(b"[game]{}")
    struct.pack_into("<fI", bad_packet_stream, stream_start, 1.0, 999)
    with pytest.raises(sdfz.DemoError, match="truncated demo packet"):
        list(sdfz.iter_packets(bytes(bad_packet_stream)))

    # trailing partial packet header (< 8 bytes)
    trailing = bytearray(full)
    trailing.extend(b"\x01\x02\x03")
    stream_size_offset = 308
    old_stream_size = struct.unpack_from("<i", trailing, stream_size_offset)[0]
    struct.pack_into("<i", trailing, stream_size_offset, old_stream_size + 3)
    with pytest.raises(sdfz.DemoError, match="trailing partial packet"):
        list(sdfz.iter_packets(bytes(trailing)))


def test_command_packets_validate_embedded_length_and_trailing_bytes():
    for pkt in (
        command_packet(-2, 32, [1.0, 2.0]),
        aicommand_packet(7, 10, 0, [1.0]),
        aicommands_packet([7], -3, [(-3, 0, [1.0, 2.0])]),
    ):
        # embedded u16 length mismatch
        bad_u16 = bytearray(pkt)
        struct.pack_into("<H", bad_u16, 1, len(pkt) + 1)
        with pytest.raises(sdfz.DemoError, match="size mismatch"):
            sdfz.read_command_packets(demo_with_packets([bytes(bad_u16)]))

        # extra trailing byte matching u16 length
        extra = bytearray(pkt) + b"\x00"
        struct.pack_into("<H", extra, 1, len(extra))
        with pytest.raises(sdfz.DemoError, match="length mismatch"):
            sdfz.read_command_packets(demo_with_packets([bytes(extra)]))
