"""The event file of our library and its reader (`reason8.bot.events`), with the engine log
as the fallback (`reason8.bot.engine_log`)."""

import gzip
import json
import re
import shutil

import pytest

from reason8.bot import check, engine_log, events
from reason8.paths import REPO_ROOT

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "events"
EVENT_FILE = FIXTURE / "reason8" / "events" / "2026-12-01_12-00-00_4242_Reason8.jsonl"
INFOLOG = FIXTURE / "infolog.txt"


def native_kinds() -> dict[str, tuple[str, ...]]:
    """The kinds and fields of ``REASON8_EVENT_KINDS`` in the library's header."""
    text = events.NATIVE_HEADER.read_text(encoding="utf-8")
    body = text[text.index("#define REASON8_EVENT_KINDS") : text.index("enum class Kind")]
    body = re.sub(r'"\s*\\\s*\n\s*"', "", body)  # a field list split over lines
    return {
        match.group(1): tuple(match.group(2).split())
        for match in re.finditer(r'KIND\((\w+), "([^"]*)"\)', body)
    }


def test_army_log_keeps_optional_counters_distinct():
    order = (
        "frame 3610: threat 6 sighted (with 4): sends 2 units (7,8) to 2400 4100 by attack-move,"
        " decided at frame 3600, 10 frames after the threat began"
    )
    given = engine_log.army(3, order + "; 2 to the nearest place they reach; 3 from another answer")
    assert given.members == [6, 4]
    assert given.units == [7, 8]
    assert given.command == "attack_move"
    assert (given.frame, given.decided_frame, given.after_frames) == (3610, 3600, 10)
    assert (given.unreachable, given.skipped, given.moved) == (2, 0, 3)


def test_the_reader_knows_the_librarys_kinds_and_fields():
    native = native_kinds()
    assert len(native) > 40
    assert native == events.KINDS
    assert not native.keys() & events.LEGACY_KINDS.keys()


def test_a_file_of_the_fight_rule_keeps_its_fields():
    found = {event.kind: event for event in events.read_file(EVENT_FILE).events}
    held_back = found["ping_held_back"]
    assert (held_back.ping, held_back.fight, held_back.threat_kind) == ("need_help", 6, "economy")
    assert held_back.tally["own_lost"] == 1540
    assert (found["fight_over"].fight, found["fight_over"].big) == (5, True)
    assert found["ping_totals"].fights == 1


def test_the_schema_versions_agree():
    text = events.NATIVE_HEADER.read_text(encoding="utf-8")
    version = re.search(r"constexpr int SCHEMA_VERSION = (\d+);", text)
    assert version is not None and int(version.group(1)) == events.SCHEMA_VERSION


def test_a_file_reads_into_records_of_its_kinds():
    found = events.read_file(EVENT_FILE)
    assert found.short_name == "Reason8"
    first = found.events[0]
    assert type(first).__name__ == "File" and first.pid == 4242
    decision = next(event for event in found.events if event.kind == "decision")
    assert (decision.frame, decision.team, decision.ai) == (90, 1, 0)
    assert decision.unit == 100 and decision.answer == "armmex" and decision.p == 0.6234567
    assert decision.top[1] == ["armsolar", 0.29876]
    # a field the line leaves out is None
    order = next(event for event in found.events if event.kind == "order")
    assert order.target is None and order.place["by"] == "policy"


def test_unknown_kinds_fields_newer_versions_and_a_cut_line_are_left_out():
    found = events.read_file(EVENT_FILE)
    assert found.unknown_kinds == {"map_ping": 1}
    assert found.unknown_fields == {"order.from_a_newer_library": 1}
    assert found.newer_lines == 1  # the line of schema 2
    assert found.bad_lines == 1  # the last line, cut off by a crash
    order = [event for event in found.events if event.kind == "order"][1]
    assert "from_a_newer_library" not in order.fields()
    assert all(event.kind != "order_wait" or event.frame == 400 for event in found.events)


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"ai": None}, "the ai None is not a whole number"),
        ({"team": "0"}, "the team '0' is not a whole number"),
        ({"team": False}, "the team False is not a whole number"),
        ({"frame": 1.5}, "the frame 1.5 is not a whole number"),
        ({"v": "1"}, "the v '1' is not a whole number"),
        ({"v": 0}, "the schema version 0 is unknown"),
        ({"v": 2}, "of the newer schema version 2"),
        ({"kind": 3}, "no kind"),
    ],
)
def test_a_line_without_a_whole_header_is_no_record(changes, problem):
    line = {"v": 1, "frame": 90, "team": 0, "ai": 0, "kind": "general_times"} | changes
    with pytest.raises(ValueError, match=problem):
        events.parse_record(json.dumps(line))


def test_records_round_trip_through_a_file(tmp_path):
    found = events.read_file(EVENT_FILE)
    path = tmp_path / "again.jsonl"
    events.write_file(path, found.events)
    again = events.read_file(path)
    assert again.events == found.events
    assert again.bad_lines == again.newer_lines == 0
    for line in path.read_text(encoding="utf-8").splitlines():
        assert list(json.loads(line))[:5] == ["v", "frame", "team", "ai", "kind"]


def test_make_leaves_out_fields_its_kind_has_not():
    event = events.make("order_wait", 10, 2, 0, unit=5, frames=300, colour="red")
    assert event.fields() == {"unit": 5, "unit_def": None, "builder_kind": None, "frames": 300}


def test_load_prefers_the_event_file_and_falls_back_to_the_engine_log(tmp_path):
    game = events.load(INFOLOG, ("Reason8",))
    assert game.source == "events" and game.paths == [EVENT_FILE]
    only_log = tmp_path / "infolog.txt"
    shutil.copy(INFOLOG, only_log)
    fallback = events.load(only_log, ("Reason8",))
    assert fallback.source == "engine log"
    assert {event.kind for event in fallback.events} >= {"decision", "order", "governor_total"}
    forced = events.load(INFOLOG, ("Reason8",), engine_log=True)
    assert forced.source == "engine log"


@pytest.fixture
def archived(tmp_path):
    """The fixture's run folder with its event file gzipped, as an archived game keeps it."""
    run = shutil.copytree(FIXTURE, tmp_path / "run")
    plain = run / EVENT_FILE.relative_to(FIXTURE)
    gzipped = plain.with_name(plain.name + ".gz")
    gzipped.write_bytes(gzip.compress(plain.read_bytes()))
    plain.unlink()
    return run, gzipped


def test_a_gzipped_event_file_reads_like_the_file(archived):
    run, gzipped = archived
    game = events.load(run / "infolog.txt", ("Reason8",))
    plain = events.load(INFOLOG, ("Reason8",))
    assert (game.source, game.paths) == ("events", [gzipped])
    assert game.events == plain.events
    assert (game.bad_lines, game.newer_lines) == (plain.bad_lines, plain.newer_lines)
    assert events.process_of(gzipped) == "4242"


def test_an_event_file_next_to_its_gzipped_copy_is_read_once(archived):
    run, gzipped = archived
    plain = gzipped.with_suffix("")
    shutil.copy(EVENT_FILE, plain)
    assert events.event_files(run) == [plain]


@pytest.mark.parametrize("damage", ["cut", "scrambled", "not gzip"])
def test_a_damaged_archive_counts_as_a_bad_line(archived, damage):
    _, gzipped = archived
    content = gzipped.read_bytes()
    half = len(content) // 2
    gzipped.write_bytes(
        {
            "cut": content[:half],
            "scrambled": content[:half] + bytes(64) + content[half + 64 :],
            "not gzip": b"no archive",
        }[damage]
    )
    assert events.read_file(gzipped).bad_lines >= 1


LINE = '{"v":1,"frame":1,"team":1,"ai":0,"kind":'
NAMELESS = {
    "empty": "",
    "damaged": LINE[:20],
    "newer": LINE.replace('"v":1', '"v":2') + '"file","short_name":"Reason8"}',
    "unrecognized": LINE + '"map_ping"}',
    "no name": LINE + '"file"}',
    "no text for a name": LINE + '"file","short_name":true}',
}


@pytest.mark.parametrize("gzipped", [False, True])
@pytest.mark.parametrize("content", NAMELESS.values(), ids=NAMELESS)
def test_a_file_that_does_not_say_whose_it_is_fails_the_check(archived, content, gzipped):
    """The engine log next to it holds only summaries, on which no check fails."""
    run, path = archived
    if not gzipped:
        path.unlink()
        path = path.with_suffix("")
    path.write_bytes(gzip.compress(content.encode()) if gzipped else content.encode())
    game = events.load(run / "infolog.txt", ("Reason8",))
    assert (game.source, game.paths, game.nameless) == ("events", [path], 1)
    assert (
        "the event file is not read whole: 1 files do not name the AI that wrote them"
        in check.check_events(game)["errors"]
    )


def test_a_file_of_no_bytes_at_all_fails_the_check(archived):
    run, path = archived
    path.write_bytes(b"")
    game = events.load(run / "infolog.txt", ("Reason8",))
    assert (game.source, game.nameless) == ("events", 1)


def test_the_file_of_another_ai_is_left_out(tmp_path):
    path = tmp_path / EVENT_FILE.name
    events.write_file(path, [events.make("file", short_name="Another")])
    assert events.from_files([path], ("Reason8",)).paths == []


def test_load_keeps_the_teams_asked_for():
    game = events.load(INFOLOG, ("Reason8",), teams={2})
    assert all(event.team < 0 for event in game.events)


def test_the_event_file_and_the_engine_log_give_the_same_check():
    from_events = check.check_infolog(INFOLOG, "Reason8", {1})
    from_log = check.check_infolog(
        INFOLOG, "Reason8", {1}, events.load(INFOLOG, ("Reason8",), engine_log=True)
    )
    assert from_events["source"]["source"] == "events"
    assert from_log["source"]["source"] == "engine log"
    for name in (
        "governor_by_team",
        "reaction_waits_by_team",
        "next_order_by_team",
        "army_by_team",
        "army",
        "pings_by_team",
        "pings",
        "inputs_off_teams",
    ):
        assert from_events[name] == from_log[name], name
    # the lines of the file that no reader of this version takes
    assert from_events["errors"] == [
        "the event file is not read whole: 1 lines are damaged or cut off",
        "the event file is not read whole: 1 lines are of a newer schema than this check knows",
        "the event file is not read whole: this check does not know the kinds {'map_ping': 1}",
        "the event file is not read whole: this check does not know the fields "
        "{'order.from_a_newer_library': 1}",
    ]
    assert from_log["errors"] == []
    assert from_events["next_order_by_team"][1]["towers_on_fight"] == 1
    assert from_events["next_order_by_team"][1]["guards"]["construction"]["guards"] == 1
    assert from_events["pings_by_team"][1]["pings_by_kind"]["held"] == 1
    assert from_events["inputs_off_teams"] == [1]
    team = from_events["next_order_by_team"][1]
    assert team["idle_builders"] == 3 and team["drawn_again"] == 1 and team["carried_out"] == 1
    assert team["own_orders"]["given"] == 3 and team["own_orders"]["waits"] == 1
    assert team["policy"]["spots"] == {"policy": 1, "its_first": 1, "nearest_unseen": 1}
    assert team["extractors"] == {"usual spot": 1, "BARb's metal spot": 0, "other free spot": 1}
    assert team["skill"] == 1500 and team["position"] == "P1"
    assert from_events["army_by_team"][1]["units_sent"] == 2
    assert from_events["governor_by_team"][1]["ok"]
    assert from_events["governor_by_team"][1]["total"]["withdrawn"] == 0
    assert from_events["governor_by_team"][1]["total"]["expired"] == 0
    state = from_events["live_state_by_team"][1][0]
    assert state == from_log["live_state_by_team"][1][0]
    assert state["standing"] == {"armcom": 1, "armmex": 1}


def test_a_game_is_found_among_the_files_of_several(tmp_path):
    directory = tmp_path / events.DIRECTORY
    directory.mkdir(parents=True)
    for name in (
        "2026-12-01_12-00-00_11_Reason8.jsonl",
        "2026-12-01_12-00-00_11_Reason8B.jsonl",  # a second build in the same game
        "2026-12-01_14-00-00_12_Reason8.jsonl",
    ):
        (directory / name).write_text("", encoding="utf-8")
    replay = tmp_path / "2026-12-01_12-00-21-512_Test Map v1_2026.09.03.sdfz"
    found = events.find(tmp_path, replay)
    assert [path.name for path in found] == [
        "2026-12-01_12-00-00_11_Reason8.jsonl",
        "2026-12-01_12-00-00_11_Reason8B.jsonl",
    ]
    assert events.find(tmp_path, tmp_path / "2026-12-02_09-00-00-000_x.sdfz") == []
    assert events.find(tmp_path) == []  # several games and no replay to tell them apart


def test_the_libraries_of_one_game_may_start_in_different_seconds(tmp_path):
    directory = tmp_path / events.DIRECTORY
    directory.mkdir(parents=True)
    names = ["2026-12-01_12-00-59_11_Reason8.jsonl", "2026-12-01_12-01-00_11_Reason8B.jsonl"]
    for name in names:
        (directory / name).write_text("", encoding="utf-8")
    assert [path.name for path in events.find(tmp_path)] == names
    (directory / "2026-12-01_13-00-00_11_Reason8.jsonl").write_text("", encoding="utf-8")
    replay = tmp_path / "2026-12-01_12-01-20-512_Test Map v1_2026.09.03.sdfz"
    assert [path.name for path in events.find(tmp_path, replay)] == names


@pytest.mark.parametrize(
    ("line", "kind", "fields"),
    [
        (
            "frame 1200: armck 7 construction: queued armsolar: build armsolar, a cell near "
            "the builder at 100 200, the policy's place 3, p 0.12; order 2 of the batch",
            "order",
            {"position": 2, "place": {"what": "site", "by": "policy_cell", "pick": "site"}},
        ),
        (
            "frame 50: armlab 3 factory: order 2 of the batch follows armck at -64 0 (no place), "
            "whose stop is 0.1250; the batch ends",
            "batch_follows",
            {"position": 2, "follows": "armck", "dx": -64, "placed": False, "ends": True},
        ),
        (
            "frame 40: armck 7 construction: cannot carry out armmex: the site search budget of "
            "this decision or frame is used up; waits",
            "not_carried_out",
            {"code": "search_refused", "then": "waits"},
        ),
    ],
)
def test_engine_log_lines_become_records(line, kind, fields):
    event = engine_log.next_order(4, line)
    assert event is not None and event.kind == kind and event.team == 4
    for name, value in fields.items():
        if isinstance(value, dict):
            assert {key: getattr(event, name)[key] for key in value} == value
        else:
            assert getattr(event, name) == value


def test_a_record_of_a_builder_gone_counts_under_gone():
    from reason8.bot import next_order

    teams: dict[int, dict] = {}
    for event in events.read_file(EVENT_FILE).events:
        next_order.count_event(teams, event)
    gone = events.make("carried_out", 900, 1, 0, unit=100, answer="armmex", chosen_frame=700)
    next_order.count_event(teams, gone)
    found = next_order.summary(teams[1])
    assert found["carried_out"] == 2
    assert found["own_orders"]["by_builder"]["gone"]["carried_out"] == 1


def test_a_game_without_its_event_file_is_not_checked_and_does_not_fail(tmp_path):
    from reason8.bot.check import NOT_CHECKED, check_infolog

    log = tmp_path / "infolog.txt"
    prefix = "[t=00:00:01.000000][f=-000001] Skirmish AI <Reason8-0.1>: "
    log.write_text(
        "".join(
            prefix + line + "\n"
            for line in (
                "Load script: /engine/AI/Skirmish/Reason8/0.1/script/hard/main.as",
                "Reason8 library: team 1: built for engine 2026.09.03, running in engine "
                "2026.09.03",
                "Reason8 library: team 1: no event file (the AI option event_file)",
                "Reason8 next order: team 1: summary: 40 decisions (the model chose 40, below "
                "threshold 0, nothing possible 0, no answers 0), 38 orders given, 37 carried out, "
                "2 waits; a decision takes 2.7 ms, at most 5.1 ms",
            )
        ),
        encoding="utf-8",
    )
    game = events.load(log, ("Reason8",), teams={1})
    assert game.source == "engine log" and game.without_file
    found = check_infolog(log, "Reason8", {1}, game)
    for name in ("governor_by_team", "next_order_by_team", "army_by_team", "live_state_by_team"):
        assert found[name] == NOT_CHECKED
    assert found["errors"] == []  # no evidence of a problem: nothing fails


def test_a_team_not_checked_does_not_fail_the_replay_check():
    from reason8.bot.check import NOT_CHECKED, check_replay
    from reason8.replays.replay import Replay

    replay = Replay(
        {
            "meta": {},
            "ais": [{"teamId": 1, "shortName": "Reason8", "faction": "Armada"}],
            "events": [],
        }
    )
    (team,) = check_replay(replay, "Reason8", model_orders=NOT_CHECKED)
    assert team["matches"] is None and "error" not in team
    assert team["next_order"] == NOT_CHECKED


def test_the_engine_log_of_a_game_with_its_event_file_is_not_checked_either(tmp_path):
    from reason8.bot.check import SUMMARIES_ONLY, check_infolog

    log = tmp_path / "infolog.txt"
    prefix = "[t=00:00:01.000000][f=-000001] Skirmish AI <Reason8-0.1>: "
    log.write_text(
        "".join(
            prefix + line + "\n"
            for line in (
                "Load script: /engine/AI/Skirmish/Reason8/0.1/script/hard/main.as",
                "Reason8 library: team 1: events to /run/reason8/events/a.jsonl",
                "Reason8 pings: team 1: totals: pings need_help=0 held=2 lost=0; held back "
                "need_help=0 held=0 lost=0; fights over 3, big 1",
            )
        ),
        encoding="utf-8",
    )
    game = events.load(log, ("Reason8",), teams={1}, engine_log=True)
    assert game.summaries_only and not game.without_file
    found = check_infolog(log, "Reason8", {1}, game)
    assert found["pings_by_team"] == SUMMARIES_ONLY and found["governor_by_team"] == SUMMARIES_ONLY
    assert found["errors"] == []  # two pings in the totals and none in the log is no evidence


def test_a_model_record_names_the_state_format_of_its_entities():
    records = [
        events.make("model", 0, 1, 0, role="policy", name="old"),
        events.make("model", 0, 1, 0, role="army", name="new", state_format=8),
        "a line of the engine log",
    ]
    # a record that does not say is of a model of format 7, the 5 s snapshots
    assert events.state_format(records, "policy") == 7
    assert events.state_format(records, "army") == 8
    assert events.state_format([], "army") == 7


def test_legacy_opening_over_parses_from_event_file_and_engine_log(tmp_path):
    event_file = tmp_path / "legacy.jsonl"
    event_file.write_text(
        '{"v":1,"frame":1800,"team":1,"ai":0,"kind":"opening_over","factories":1,"extractors":3}\n',
        encoding="utf-8",
    )
    parsed = events.read_file(event_file)
    assert parsed.unknown_kinds == {}
    assert len(parsed.events) == 1
    assert parsed.events[0] == events.make(
        "opening_over",
        1800,
        1,
        0,
        factories=1,
        extractors=3,
    )
    from_log = engine_log.next_order(
        1, "the opening is over at frame 1800: 1 factories and 3 extractors"
    )
    assert from_log is not None and from_log.kind == "opening_over"
    assert from_log.factories == 1 and from_log.extractors == 3


def test_army_control_totals_make_a_game_invalid_when_a_unit_leaves_the_task():
    records = [
        events.make(
            "control_totals",
            27000,
            2,
            taken=40,
            left=0,
            gone=12,
            held_at_end=28,
            withdrawn=1,
            foreign_orders=0,
            foreign_settings=3,
            move_failed=0,
            gestures=0,
            orders_given=0,
        ),
        events.make(
            "control_totals",
            27000,
            3,
            taken=40,
            left=2,
            gone=0,
            held_at_end=38,
            withdrawn=0,
            foreign_orders=1,
            foreign_settings=0,
            move_failed=4,
            gestures=0,
            orders_given=0,
        ),
    ]
    found = check.check_events(events.GameEvents("events", [], records))
    assert found["control_by_team"][2]["held_at_end"] == 28
    assert found["errors"] == [
        "army control of team 3: 2 units left the task",
        "army control of team 3: 1 orders to its units from elsewhere",
    ]


def test_a_record_written_twice_makes_a_game_invalid():
    records = [
        events.make("control_totals", 27000, 2, left=3, foreign_orders=0),
        events.make("control_totals", 27000, 2, left=0, foreign_orders=0),
        events.make("governor_minute", 1800, 3, minute=1, seen=5),
        events.make("governor_minute", 1800, 3, minute=1, seen=0),
        events.make("governor_total", 27000, 3, seen=5),
        events.make("governor_total", 27000, 3, seen=0),
    ]
    assert check.repeated_records(records) == [
        "team 2: 2 control_totals records, not one",
        "team 3: 2 governor_minute 1 records, not one",
        "team 3: 2 governor_total records, not one",
    ]


def test_the_engine_log_has_a_minute_in_two_records():
    records = [
        events.make("governor_minute", 1800, 3, minute=1, seen=5),
        events.make("governor_minute", 1800, 3, minute=1, action_frames=[10]),
    ]
    assert check.repeated_records(records) == []


def test_a_second_clean_total_does_not_hide_the_first():
    totals = [
        events.make("control_totals", 27000, 2, left=left, foreign_orders=0) for left in (3, 0)
    ]
    found = check.check_events(events.GameEvents("events", [], totals))
    assert "team 2: 2 control_totals records, not one" in found["errors"]


def test_a_game_with_army_control_but_no_totals_is_invalid():
    records = [
        events.make("army_control", 0, 2, mode="general"),
        events.make("army_control", 0, 3, mode="general"),
        events.make(
            "control_totals",
            27000,
            3,
            taken=40,
            left=0,
            gone=0,
            held_at_end=40,
            withdrawn=0,
            foreign_orders=0,
            foreign_settings=0,
            move_failed=0,
            gestures=0,
            orders_given=0,
        ),
    ]
    found = check.check_events(events.GameEvents("events", [], records))
    assert found["errors"] == ["army control of team 2: no totals: the AI did not end cleanly"]


def test_invalid_utf8_in_event_file_is_reported_not_replaced(tmp_path):
    bad_file = tmp_path / "2026-12-01_12-00-00_1_Reason8.jsonl"
    bad_file.write_bytes(
        b'{"v":1,"frame":-1,"team":-1,"ai":-1,"kind":"file","short_name":"Reason8"}\n'
        b'{"v":1,"frame":1,"team":0,"ai":0,"kind":"notice","code":"x","text":"\xff"}\n'
        b'{"v":1,"frame":30,"team":0,"ai":0,"kind":"order_wait","unit":5,"frames":60}\n'
    )
    with pytest.raises(UnicodeDecodeError):
        list(events.read_text_lines(bad_file))
    parsed = events.read_file(bad_file)
    assert parsed.bad_lines == 1
    assert parsed.short_name == "Reason8"
    assert [event.kind for event in parsed.events] == ["file", "order_wait"]
    assert "1 lines are damaged or cut off" in events.unread(parsed)
