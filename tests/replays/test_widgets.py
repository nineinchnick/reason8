"""Tests for reading the players' widget reports from a demo, on synthetic input."""

import base64
import gzip
import json
import struct

import polars as pl
import pytest

from reason8.replays import widgets
from reason8.replays.sdfz import DemoError
from tests.replays.test_parse import command_packet, demo_bytes

SCRIPT = b"""[game]
{
[player0]
{
team=0;
name=Someone;
spectator=0;
}
[player1]
{
name=Watcher;
spectator=1;
}
[team0]
{
allyteam=0;
teamleader=0;
}
[team1]
{
allyteam=1;
teamleader=2;
}
[player2]
{
team=1;
spectator=0;
}
[modoptions]
{
allowuserwidgets=1;
allowunitcontrolwidgets=0;
teamcolors_anonymous_mode=disabled;
}
}
"""


def widget_entry(name, state=1):
    """A widget as the report lists it."""
    return {"name": name, "author": "someone", "hash": "abc==", "state": state, "desc": "d"}


def stored_widget(name, state=1):
    """A widget as `reports.parquet` keeps it."""
    return {"name": name, "author": "someone", "hash": "abc==", "state": state, "description": "d"}


def report_event(entries, frame=31):
    return {
        "eventtype": "widgets_report",
        "username": "Someone",
        "frame": frame,
        "widgetCount": len(entries),
        "truncated": False,
        "widgets": entries,
    }


def luamsg_packet(player_id, message, script=2000, mode=0, *, declared_size=None):
    size = widgets.LUAMSG_HEADER.size + len(message) if declared_size is None else declared_size
    return struct.pack("<BHBHB", widgets.PACKET_LUAMSG, size, player_id, script, mode) + message


def newplayer_packet(player_id, spectator, team_id, name=b"LateSpec"):
    body = name + b"\x00"
    size = widgets.NEWPLAYER_HEADER.size + len(body)
    return (
        struct.pack("<BHBBB", widgets.PACKET_CREATE_NEWPLAYER, size, player_id, spectator, team_id)
        + body
    )


def match_event(event):
    return widgets.MATCH_EVENT_PREFIX + base64.b64encode(json.dumps(event).encode())


def test_decode_match_event_accepts_both_alphabets_and_missing_padding():
    event = {"eventtype": "x", "text": "??>>"}  # encodes to '+' and '/'
    encoded = base64.b64encode(json.dumps(event).encode())
    assert widgets.decode_match_event(widgets.MATCH_EVENT_PREFIX + encoded) == event
    url_safe = encoded.replace(b"+", b"-").replace(b"/", b"_").rstrip(b"=")
    assert widgets.decode_match_event(widgets.MATCH_EVENT_PREFIX + url_safe) == event
    assert widgets.decode_match_event(b"unitdefs:...") is None
    with pytest.raises(DemoError):
        widgets.decode_match_event(widgets.MATCH_EVENT_PREFIX + b"not json")
    with pytest.raises(DemoError):
        widgets.decode_match_event(
            widgets.MATCH_EVENT_PREFIX + base64.b64encode(b'["not", "an", "object"]')
        )


def test_decode_match_event_tolerates_byte_truncated_utf8_in_desc_only():
    # BAR's ana_report_widgets.lua slices widget descriptions by byte count.
    raw_json = (
        b'{"eventtype":"widgets_report","widgets":[{"name":"W","state":1,"desc":"ok \xd0..."}]}'
    )
    payload = widgets.MATCH_EVENT_PREFIX + base64.b64encode(raw_json)
    decoded = widgets.decode_match_event(payload)
    assert decoded["widgets"][0]["desc"] == "ok \ufffd..."

    bad_name = (
        b'{"eventtype":"widgets_report","widgets":[{"name":"bad \xd0","state":1,"desc":"ok"}]}'
    )
    with pytest.raises(DemoError):
        widgets.decode_match_event(widgets.MATCH_EVENT_PREFIX + base64.b64encode(bad_name))

    bad_const = b'{"eventtype":"widgets_report","frame":NaN,"widgets":[]}'
    with pytest.raises(DemoError):
        widgets.decode_match_event(widgets.MATCH_EVENT_PREFIX + base64.b64encode(bad_const))


def test_widget_report_validates_schema_for_reports_only():
    assert widgets.widget_report(0, {"eventtype": "other", "widgets": "ignored"}) is None
    base = report_event([widget_entry("A")])
    truncated_ok = widgets.widget_report(0, {**base, "truncated": True, "widgetCount": 5})
    assert truncated_ok is not None and truncated_ok.widget_count == 5
    bad_events = [
        {**base, "widgets": "not a list"},
        {**base, "widgets": ["not a dict"]},
        {**base, "widgets": [{"name": 123, "state": 1}]},
        {**base, "widgets": [{"name": "A", "state": True}]},
        {**base, "widgets": [{"name": "A", "state": "1"}]},
        {**base, "widgets": [{"name": "A", "state": 2}]},
        {**base, "widgets": [{**widget_entry("A"), "author": 7}]},
        {**base, "widgets": [{**widget_entry("A"), "hash": False}]},
        {**base, "widgets": [{**widget_entry("A"), "desc": ["x"]}]},
        {**base, "frame": True},
        {**base, "frame": 2**31},
        {**base, "widgetCount": False},
        {**base, "widgetCount": 2},
        {**base, "truncated": True, "widgetCount": 0},
        {**base, "truncated": "no"},
    ]
    for bad in bad_events:
        with pytest.raises(DemoError):
            widgets.widget_report(0, bad)


def test_read_widget_reports_rejects_truncated_and_mismatched_luamsg():
    truncated = bytes([widgets.PACKET_LUAMSG, 4, 0, 0])
    with pytest.raises(DemoError, match="truncated LUAMSG"):
        widgets.read_widget_reports(demo_bytes([truncated]))

    msg = match_event(report_event([widget_entry("A")]))
    undersized = luamsg_packet(0, msg, declared_size=widgets.LUAMSG_HEADER.size + len(msg) - 1)
    with pytest.raises(DemoError, match="LUAMSG size mismatch"):
        widgets.read_widget_reports(demo_bytes([undersized]))

    oversized = luamsg_packet(0, msg, declared_size=widgets.LUAMSG_HEADER.size + len(msg) + 1)
    with pytest.raises(DemoError, match="LUAMSG size mismatch"):
        widgets.read_widget_reports(demo_bytes([oversized]))


def test_read_widget_reports_drops_the_name():
    packets = [
        command_packet(-2, 32, [1.0, 0.0, 2.0, 0.0]),
        luamsg_packet(0, b"some other message"),
        luamsg_packet(0, match_event({"eventtype": "selfd_mass_allowed"})),
        luamsg_packet(0, match_event(report_event([widget_entry("A"), widget_entry("B", 0)]))),
        luamsg_packet(1, match_event(report_event([widget_entry("C")], frame=40))),
    ]
    reports = widgets.read_widget_reports(demo_bytes(packets))
    assert [(report.player_id, report.frame) for report in reports] == [(0, 31), (1, 40)]
    assert reports[0].widget_count == 2
    assert [(widget.name, widget.state) for widget in reports[0].widgets] == [("A", 1), ("B", 0)]
    assert "Someone" not in repr(reports)


def test_script_teams_leaves_out_spectators():
    assert widgets.script_teams(SCRIPT.decode()) == {0: 0, 2: 1}


def test_script_teams_closes_gaps_and_honors_tdf_rules():
    script = """
    [game]
    {
        // comment with [player9] { team=9; }
        [team0] { allyteam=0; }
        [team5] { allyteam=1; }
        [player0]
        {
            name=weird}name{here;
            team="0";;
            spectator=0;
        }
        [player2]
        {
            team=0;
            spectator=2;
        }
        [player5]
        {
            team=5;
            spectator=0;
        }
        [player01]
        {
            team=0;
            spectator=0;
        }
        [player251]
        {
            team=0;
            spectator=0;
        }
        [player 3]
        {
            team=0;
            spectator=0;
        }
        [modoptions]
        {
            [player4]
            {
                team=0;
                spectator=0;
            }
        }
    }
    """
    # player0 -> engine 0 (team0 -> 0), player2 -> engine 1 (spectator=2),
    # player5 -> engine 2 (team5 -> 1); player01/player251/player 3/nested ignored.
    assert widgets.script_teams(script) == {0: 0, 2: 1}
    with pytest.raises(DemoError, match="unknown team"):
        widgets.script_teams("[game]{[team0]{}[player0]{team=9;spectator=0;}}")
    with pytest.raises(DemoError):
        widgets.script_teams("[game] { [player0] { team=0; }")


def test_read_replay(tmp_path):
    packets = [
        newplayer_packet(9, 1, 0),
        luamsg_packet(0, match_event(report_event([widget_entry("A")]))),
        luamsg_packet(1, match_event(report_event([widget_entry("C")]))),  # script spectator
        luamsg_packet(9, match_event(report_event([widget_entry("S")]))),  # late-joining spectator
        luamsg_packet(2, match_event(report_event([widget_entry("D", -1)]))),
    ]
    path = tmp_path / "game.sdfz"
    path.write_bytes(gzip.compress(demo_bytes(packets, script=SCRIPT)))
    replay, rows = widgets.read_replay(path)
    assert replay == {
        "replay_file_name": "game.sdfz",
        "reports": 2,
        "allowuserwidgets": "1",
        "allowunitcontrolwidgets": "0",
        "teamcolors_anonymous_mode": "disabled",
    }
    assert [(row["player_id"], row["team_id"]) for row in rows] == [(0, 0), (2, 1)]
    assert rows[0]["widgets"][0]["name"] == "A"
    frame = pl.from_dicts(rows, schema=widgets.REPORT_SCHEMA)
    assert frame.height == 2


def test_read_replay_records_unreadable_files(tmp_path):
    path = tmp_path / "broken.sdfz"
    path.write_bytes(b"not gzip")
    replay, rows = widgets.read_replay(path)
    assert rows == []
    assert replay["error"]

    bad_event = tmp_path / "bad_event.sdfz"
    packets = [luamsg_packet(0, widgets.MATCH_EVENT_PREFIX + b"not-base64!!!")]
    bad_event.write_bytes(gzip.compress(demo_bytes(packets, script=SCRIPT)))
    replay, rows = widgets.read_replay(bad_event)
    assert rows == []
    assert "DemoError" in replay["error"]

    unknown_player = tmp_path / "unknown_player.sdfz"
    packets = [luamsg_packet(99, match_event(report_event([widget_entry("A")])))]
    unknown_player.write_bytes(gzip.compress(demo_bytes(packets, script=SCRIPT)))
    replay, rows = widgets.read_replay(unknown_player)
    assert rows == []
    assert "unknown player id 99" in replay["error"]

    # Packet 75 arriving AFTER a report for that player cannot retroactively validate it.
    out_of_order = tmp_path / "out_of_order.sdfz"
    packets = [
        luamsg_packet(9, match_event(report_event([widget_entry("A")]))),
        newplayer_packet(9, 1, 0),
    ]
    out_of_order.write_bytes(gzip.compress(demo_bytes(packets, script=SCRIPT)))
    replay, rows = widgets.read_replay(out_of_order)
    assert rows == []
    assert "unknown player id 9" in replay["error"]

    # Non-spectator packet 75 with out-of-range team id is rejected.
    bad_team = tmp_path / "bad_team.sdfz"
    packets = [
        newplayer_packet(9, 0, 254, b"LatePlayer"),
        luamsg_packet(9, match_event(report_event([widget_entry("A")]))),
    ]
    bad_team.write_bytes(gzip.compress(demo_bytes(packets, script=SCRIPT)))
    replay, rows = widgets.read_replay(bad_team)
    assert rows == []
    assert "invalid team 254" in replay["error"]

    # Valid non-spectator packet 75 followed by a report is accepted.
    late_player = tmp_path / "late_player.sdfz"
    packets = [
        newplayer_packet(9, 0, 1, b"LatePlayer"),
        luamsg_packet(9, match_event(report_event([widget_entry("A")]))),
    ]
    late_player.write_bytes(gzip.compress(demo_bytes(packets, script=SCRIPT)))
    replay, rows = widgets.read_replay(late_player)
    assert "error" not in replay
    assert [(row["player_id"], row["team_id"]) for row in rows] == [(9, 1)]


def test_player_widgets_merges_reports_and_keeps_enabled_widgets(monkeypatch):
    monkeypatch.setattr(widgets, "AUTOMATION_WIDGETS", frozenset({"Auto"}))
    reports = pl.from_dicts(
        [
            {
                "replay_file_name": "a.sdfz",
                "player_id": 0,
                "team_id": 0,
                "frame": 31,
                "widget_count": 2,
                "truncated": False,
                "widgets": [stored_widget("Auto", 0), stored_widget("Show")],
            },
            {
                "replay_file_name": "a.sdfz",
                "player_id": 0,
                "team_id": 0,
                "frame": 900,
                "widget_count": 1,
                "truncated": False,
                "widgets": [stored_widget("Auto")],
            },
            {
                "replay_file_name": "a.sdfz",
                "player_id": 3,
                "team_id": 2,
                "frame": 31,
                "widget_count": 1,
                "truncated": False,
                "widgets": [stored_widget("Off", -1)],
            },
        ],
        schema=widgets.REPORT_SCHEMA,
    )
    per_player = player_rows(widgets.player_widgets(reports))
    assert per_player == {
        0: (["Auto", "Show"], ["Auto"]),
        2: ([], []),
    }


def player_rows(frame):
    return {
        row["team_id"]: (row["widgets"], row["automation_widgets"])
        for row in frame.iter_rows(named=True)
    }


def test_unit_control_allowed():
    assert widgets.unit_control_allowed({})
    assert widgets.unit_control_allowed({"allowunitcontrolwidgets": "1"})
    assert widgets.unit_control_allowed(
        {
            "allowuserwidgets": None,
            "allowunitcontrolwidgets": None,
            "teamcolors_anonymous_mode": None,
        }
    )
    assert not widgets.unit_control_allowed({"allowunitcontrolwidgets": "0"})
    assert not widgets.unit_control_allowed({"allowuserwidgets": "0"})
    assert not widgets.unit_control_allowed({"teamcolors_anonymous_mode": "allred"})
