"""Tests for `reason8 bot check` (no engine needed)."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from reason8.bot import budget, check, engine_log, events, live_state, policy_inputs
from reason8.replays.replay import BuildOrder


def order(frame: int, unit: str, builder: int, x: float = 0.0, z: float = 0.0) -> BuildOrder:
    return BuildOrder(
        frame=frame,
        team=0,
        player=255,
        unit=unit,
        kind="structure",
        via="AICOMMAND",
        builders=(builder,),
        x=x,
        z=z,
    )


def armada_game() -> list[BuildOrder]:
    """A team's orders as BARb sends them: a commander's structures and a factory's units."""
    commander, factory = 100, 200
    return [
        order(46, "armwin", commander, 10, 10),
        order(598, "armmex", commander, 30, 10),
        order(1059, "armlab", commander, 50, 10),
        order(1700, "armck", factory, 50, 10),
    ]


LOG_PREFIX = "[t=00:00:21.306333][f=-000001] "


def write_log(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "infolog.txt"
    path.write_text("".join(LOG_PREFIX + line + "\n" for line in lines), encoding="utf-8")
    return path


def test_check_infolog_clean(tmp_path):
    log = write_log(
        tmp_path,
        [
            "Skirmish AI <Reason8-0.1>: Load script: /engine/Reason8/0.1/script/hard/main.as",
            "Skirmish AI <Reason8-0.1>: Script: 'void AiLuaMessage(const string& in)' not found!",
            "Skirmish AI <Reason8-0.1>: Reason8 bot: team 0: unit 7 idle, answering in 4 s",
            "Skirmish AI <BARbarIAn-stable>: /x/main.as (1, 1) : ERR  : not ours",
        ],
    )
    result = check.check_infolog(log, "Reason8")
    assert result["versions_loaded"] == ["0.1"]
    assert result["scripts_loaded"] == ["/engine/Reason8/0.1/script/hard/main.as"]
    assert result["reaction_waits_by_team"][0]["waits"] == 1
    assert result["errors"] == []


def test_check_infolog_reaction_waits(tmp_path):
    lines = [
        "team 3: unit 7 idle, answering in 4 s",
        "team 3: unit 9 idle, answering in 35 s",
        "team 5: unit 2 idle, answering in 1 s",
    ]
    log = write_log(tmp_path, [f"Skirmish AI <Reason8-0.1>: Reason8 bot: {x}" for x in lines])
    waits = check.check_infolog(log, "Reason8")["reaction_waits_by_team"]
    assert waits == {
        3: {"waits": 2, "seconds": 39, "longest_seconds": 35},
        5: {"waits": 1, "seconds": 1, "longest_seconds": 1},
    }


def test_check_infolog_compile_error(tmp_path):
    log = write_log(
        tmp_path,
        [
            "Skirmish AI <Reason8-0.1>: Load script: /engine/script/hard/main.as",
            "Skirmish AI <Reason8-0.1>: /engine/script/hard/reason8/state.as (60, 25) : ERR  : "
            "Unexpected token '<identifier>'",
            "Skirmish AI <Reason8-0.1>: Script: Fix compilation errors!",
        ],
    )
    assert len(check.check_infolog(log, "Reason8")["errors"]) == 2


def test_check_infolog_ai_not_loaded(tmp_path):
    log = write_log(tmp_path, ["Error: [FetchSkirmishAILibrary] unknown skirmish AI   specified"])
    errors = check.check_infolog(log, "Reason8")["errors"]
    assert any("unknown skirmish AI" in error for error in errors)
    assert any("no script loaded" in error for error in errors)


def test_check_infolog_governor(tmp_path):
    prefix = "Skirmish AI <Reason8-0.1>: Reason8 governor: team 2: "
    tally = (
        "seen 5, sent at once 3, sent later 1, deferred 2, collapsed 1, dropped {dropped}, "
        "failed 0, actions 2, worst delay 9 frames, held 0"
    )
    lines = [
        "Skirmish AI <Reason8-0.1>: Load script: /engine/Reason8/0.1/script/hard/main.as",
        "Skirmish AI <Reason8-0.1>: Reason8 library: team 2: built for engine 2026.09.03, "
        "running in engine 2026.09.03",
        prefix + "mode defer, band 30-40",
        prefix + "minute 1 (part): " + tally.format(dropped=0),
        prefix + "minute 1 (part) action frames: 25 400",
        prefix + "total to frame 900: " + tally.format(dropped=0),
    ]
    result = check.check_infolog(write_log(tmp_path, lines), "Reason8")
    assert result["governor_by_team"][2]["ok"] and result["errors"] == []
    lines[-3] = prefix + "minute 1 (part): " + tally.format(dropped=1)
    lines[-1] = prefix + "total to frame 900: " + tally.format(dropped=1)
    result = check.check_infolog(write_log(tmp_path, lines), "Reason8")
    assert any("dropped" in error for error in result["errors"])


def test_replay_budget():
    class Events:
        events = [
            {"type": "cmd", "frame": 1, "team": 1, "units": [5, 6, 7]},  # new units: free
            {"type": "cmd", "frame": 30, "team": 1, "units": [5]},
            {"type": "cmd", "frame": 30, "team": 1, "units": [6]},  # the same kind: one action
            {"type": "cmd", "frame": 33, "team": 1, "units": [5]},  # within its 7 frames
            {"type": "cmd", "frame": 40, "team": 1, "units": [7]},
            {"type": "cmd", "frame": 40, "team": 1, "units": [7], "cmd_id": 45},  # another kind
            {"type": "cmd", "frame": 40, "team": 0, "units": [8]},  # another team
            {"type": "cmd", "frame": 60, "team": 1, "units": [7], "cmd_id": 2},  # upkeep
            {"type": "startpos", "frame": 0},
        ]

    result = check.replay_budget(Events(), team=1)
    assert result["commands"] == 7 and result["actions"] == 3
    assert result["windows"]["ok"] and result["windows"]["1 s"]["most"] == 3


class LobbyReplay:
    """A replay of a lobby game that left the AI's faction on random."""

    meta = {"map": "M"}
    ais = [{"teamId": 0, "shortName": "Reason8", "faction": "Random"}]
    events: list[dict] = []

    def __init__(self, orders: list[BuildOrder]):
        self.orders = orders

    def teams(self) -> dict:
        return {}

    def build_orders(self, team: int) -> list[BuildOrder]:
        return [build_order for build_order in self.orders if build_order.team == team]


def test_check_replay_takes_the_side_of_the_first_order_for_a_random_faction():
    replay = LobbyReplay(armada_game())
    (team,) = check.check_replay(replay, "Reason8", model_orders={0: {"idle_builders": 3}})
    assert team["side"] == "armada" and "error" not in team


def test_check_replay_random_faction_without_orders():
    (team,) = check.check_replay(LobbyReplay([]), "Reason8")
    assert team["side"] == "random" and not team["matches"]


def test_check_infolog_model_orders(tmp_path):
    lines = [
        "team 2: frame 25: armcom 18284 commander: model chose armmex 0.40; 2 of 9 possible "
        "of 9 at 10% or more: armwin 0.40 armmex 0.29",
        "team 2: frame 25: armcom 18284: armmex on usual spot 1 of 9, BARb's spot 84 at 1 2",
        "team 2: model orders ended at frame 6450, time: the game is past the opening window "
        "of 480 s; BARb takes over",
    ]
    log = write_log(
        tmp_path, [f"Skirmish AI <Reason8-0.1>: Reason8 next order: {x}" for x in lines]
    )
    result = check.check_infolog(log, "Reason8")
    team = result["next_order_by_team"][2]
    assert team["idle_builders"] == 1 and team["decided_by_model"] == 1
    assert team["ended"]["reason"] == "time"


def test_check_infolog_of_an_ai_under_another_short_name(tmp_path):
    lines = [
        # built before the log carried the short name: logged as Reason8, one of two
        # variants in the game
        "Skirmish AI <Reason8-0.1>: Load script: /engine/Reason8NoSkill/0.1/script/hard/main.as",
        "Skirmish AI <Reason8-0.1>: Reason8 next order: team 2: frame 25: armcom 1 commander: "
        "model chose armmex 0.40; 1 of 9 possible of 9 at 10% or more: armmex 0.40",
        "Skirmish AI <Reason8-0.1>: Reason8 next order: team 3: frame 25: armcom 5 commander: "
        "model chose armwin 0.40; 1 of 9 possible of 9 at 10% or more: armwin 0.40",
        # built since: logged under its short name
        "Skirmish AI <Reason8NoSkill-0.1>: Reason8 next order: team 2: frame 900: armcom 1 "
        "commander: model chose assist 0.40; 1 of 9 possible of 9 at 10% or more: assist 0.40",
    ]
    log = write_log(tmp_path, lines)
    result = check.check_infolog(log, "Reason8NoSkill", {2})
    assert result["scripts_loaded"] == ["/engine/Reason8NoSkill/0.1/script/hard/main.as"]
    assert list(result["next_order_by_team"]) == [2]
    assert result["next_order_by_team"][2]["idle_builders"] == 2
    assert not result["errors"]
    # without the teams of the replay, every Reason8 team's lines count
    assert list(check.check_infolog(log, "Reason8NoSkill")["next_order_by_team"]) == [2, 3]


def test_check_replay_of_a_team_whose_orders_the_model_decided():
    replay = LobbyReplay(armada_game())
    orders = {"idle_builders": 12, "decided_by_model": 10}
    (team,) = check.check_replay(replay, "Reason8", model_orders={0: orders})
    assert team["next_order"] == orders and team["matches"] and "error" not in team
    (silent,) = check.check_replay(replay, "Reason8", model_orders={0: {"idle_builders": 0}})
    assert not silent["matches"]
    (absent,) = check.check_replay(replay, "Reason8")
    assert not absent["matches"] and absent["error"] == "the model decided no order for this team"


def test_check_infolog_log_size_by_team(tmp_path):
    lines = [
        "Skirmish AI <Reason8-0.1>: Reason8 next order: team 2: frame 900: armcom 1 commander: "
        "waits 5 s, then the model decides again",
        "Skirmish AI <Reason8-0.1>: Reason8 next order: team 2: frame 3600: armcom 1 commander: "
        "waits 5 s, then the model decides again",
        "Skirmish AI <Reason8-0.1>: Reason8 bot: team 3: unit 7 idle, answering in 4 s",
    ]
    log = write_log(tmp_path, lines)
    sizes = check.check_infolog(log, "Reason8")["log_size_by_team"]
    team = sizes[2]
    assert team["lines"] == 2 and team["last_frame"] == 3600
    assert team["bytes"] == sum(len(LOG_PREFIX + line + "\n") for line in lines[:2])
    assert team["bytes_per_minute"] == round(team["bytes"] / 2)
    assert sizes[3]["bytes_per_minute"] is None  # no frame named


def test_check_infolog_says_which_teams_logged_no_inputs(tmp_path):
    lines = [
        "Skirmish AI <Reason8-0.1>: Reason8 next order: team 2: the inputs of decisions are not "
        "logged (the AI option log_inputs is off)",
        "Skirmish AI <Reason8-0.1>: Reason8 next order: team 3: the inputs of every few decisions "
        "are logged (the AI option log_inputs)",
    ]
    result = check.check_infolog(write_log(tmp_path, lines), "Reason8")
    assert result["inputs_off_teams"] == [2]
    assert result["notes"] == []  # a note only when a comparison was asked for


def test_check_events_max_decision_ms_gate():
    slow = events.RECORDS["slow_decision"](
        kind="slow_decision",
        frame=3000,
        team=1,
        ai=0,
        unit=55,
        unit_def="armck",
        builder_kind="construction",
        ms=75.4,
        ended_ms=0.1,
        decided_ms=60.0,
        prepared_ms=14.0,
        fell_back_ms=0.0,
        batched_ms=1.0,
        given_ms=0.3,
        search_ms=10.0,
        search_places=8000,
        write_ms=0.1,
        draws=1,
        answer="armwin",
    )
    game = events.GameEvents(source="events", paths=[], events=[slow])

    # Default (no limit): reports slow_decisions without failing
    no_limit = check.check_events(game)
    assert no_limit["errors"] == []
    assert no_limit["next_order_by_team"][1]["slow_decisions"]["count"] == 1
    assert no_limit["next_order_by_team"][1]["slow_decisions"]["max_ms"] == 75.4

    # Threshold at or above max_ms passes
    assert check.check_events(game, max_decision_ms=75.4)["errors"] == []
    assert check.check_events(game, max_decision_ms=100.0)["errors"] == []

    # Threshold below max_ms fails with a diagnostic error
    failed = check.check_events(game, max_decision_ms=50.0)
    assert len(failed["errors"]) == 1
    assert "team 1" in failed["errors"][0]
    assert "75.4 ms" in failed["errors"][0]
    assert "limit 50.0 ms" in failed["errors"][0]

    # CLI argument defaults to None and parses a float threshold
    parser = argparse.ArgumentParser()
    check.add_arguments(parser)
    default_args = parser.parse_args(["game.sdfz", "--infolog", "infolog.txt"])
    assert default_args.max_decision_ms is None
    gated_args = parser.parse_args(
        ["game.sdfz", "--infolog", "infolog.txt", "--max-decision-ms", "50"]
    )
    assert gated_args.max_decision_ms == 50.0


def test_check_events_fails_a_game_whose_army_controller_stopped():
    failed = events.RECORDS["notice"](
        kind="notice",
        frame=5400,
        team=2,
        ai=1,
        code="general_failed",
        text="the general failed; the controller gives no more orders",
    )
    starts = events.RECORDS["notice"](
        kind="notice",
        frame=0,
        team=3,
        ai=2,
        code="inputs_on",
        text="the inputs of decisions are logged",
    )
    game = events.GameEvents(source="events", paths=[], events=[failed, starts])

    assert check.check_events(game)["errors"] == [
        "army of team 2: the general failed; the controller gives no more orders"
    ]


@pytest.mark.parametrize(
    "code", ["general_no_ground", "general_no_spots", "general_no_front", "general_pings_failed"]
)
def test_a_general_without_a_part_of_the_map_or_its_pings_fails(code):
    game = events.GameEvents("events", [], [events.make("notice", 0, 3, code=code, text="lost")])
    assert check.check_events(game)["errors"] == ["army of team 3: lost"]


def test_invalid_worker_retreat_fails_even_without_general_models():
    notice = events.make("notice", 0, 3, code="worker_retreat_invalid", text="invalid bundle")
    game = events.GameEvents("events", [], [notice])
    assert check.check_events(game)["errors"] == ["army of team 3: invalid bundle"]


def test_a_game_with_an_unknown_army_control_fails():
    # BARb commands the army then, whatever the game was to test
    text = "unknown value of the AI option army_control: player"
    notice = events.make("notice", frame=0, team=2, ai=1, code="army_control_unknown", text=text)
    game = events.GameEvents(source="events", paths=[], events=[notice])
    assert check.check_events(game)["errors"] == [f"army of team 2: {text}"]


def test_general_and_retreat_timings_respect_the_decision_limit():
    for kind in ("general_times", "general_retreats"):
        record = events.make(kind, team=2, max_ms=50.1)
        game = events.GameEvents("events", [], [record])
        assert not check.check_events(game)["errors"]
        assert not check.check_events(game, 50.1)["errors"]
        report = check.check_events(game, 50)
        assert report[f"{kind}_by_team"][2]["max_ms"] == 50.1
        assert report["errors"] == [
            f"{kind} of team 2: slowest decision took 50.1 ms (limit 50.0 ms)"
        ]


def test_general_times_from_engine_log():
    summary = engine_log.line_event(
        "Reason8 army general: team 2: totals: 12 decisions, 6 gestures of 19 orders "
        "(4 held by the governor, 2 of them replaced before they were sent); "
        "slowest decision 1.200000 ms"
    )
    assert summary.kind == "general_times"
    assert (summary.team, summary.decisions, summary.gestures, summary.max_ms) == (2, 12, 6, 1.2)


@pytest.fixture
def run_check(monkeypatch, capsys):
    """`check.run` on a game's records, its replay and engine log in order."""
    ais = [{"teamId": team, "shortName": "Reason8"} for team in (0, 1)]
    commands = [
        {"team": team, "type": "cmd", "frame": frame, "units": [team]}
        for frame in range(0, 9000, 90)
        for team in (0, 1)
    ]
    replay = SimpleNamespace(ais=ais, meta={}, events=commands)
    teams = [
        {"team": team, "matches": True, "replay_budget": check.replay_budget(replay, team)}
        for team in (0, 1)
    ]
    monkeypatch.setattr(check, "parse_replay", lambda *_: ({}, None))
    monkeypatch.setattr(check, "Replay", lambda _: replay)
    monkeypatch.setattr(check, "check_replay", lambda *_, **__: teams)
    monkeypatch.setattr(check, "check_loading", lambda *_: {"errors": []})
    parser = argparse.ArgumentParser()
    check.add_arguments(parser)

    def run(game: events.GameEvents, *options: str) -> tuple[int, dict]:
        monkeypatch.setattr(events, "load", lambda *_, **__: game)
        args = ["game.sdfz", "--infolog", "infolog.txt", "--parser", "p", *options]
        code = check.run(parser.parse_args(args))
        return code, json.loads(capsys.readouterr().out)["log"]

    return run


def summaries(code: str) -> events.GameEvents:
    """The engine log of a library that reports through its event file."""
    return events.GameEvents("engine log", [], [events.make("notice", -1, 0, code=code)])


@pytest.mark.parametrize(
    ("code", "reason"),
    [("no_event_file", check.NOT_CHECKED), ("event_file", check.SUMMARIES_ONLY)],
)
@pytest.mark.parametrize(
    ("option", "value", "reported"),
    [
        ("--state", "file", "policy_inputs_by_team"),
        ("--policy", "file", "policy_stops_by_team"),
        ("--general", "folder", None),
        ("--governor", "defer", None),
        ("--max-decision-ms", "0", None),
    ],
)
def test_a_comparison_asked_for_and_not_made_fails(
    run_check, code, reason, option, value, reported
):
    status, log = run_check(summaries(code), option, value)
    assert (status, log["errors"]) == (1, [f"{option}: {reason}"])
    assert reported is None or log[reported] == reason


def test_summaries_alone_pass_when_no_comparison_is_asked_for(run_check):
    code, log = run_check(summaries("no_event_file"))
    assert (code, log["errors"]) == (0, [])


def builders(*, log_inputs: str = "on", **inputs) -> events.GameEvents:
    """A game of one decision, whose inputs are logged unless `log_inputs` is off."""
    decision = {"unit": 7, "builder_kind": "commander", "outcome": "nothing_possible"}
    lines = [
        events.make("start", -1, 0, options={"log_inputs": log_inputs}),
        events.make("governor_mode", -1, 0, mode="off"),
        events.make("model", -1, 0, role="policy"),
        events.make("notice", -1, 0, code=f"inputs_{log_inputs}"),
        events.make("decision", 25, 0, again=False, **decision),
    ]
    if log_inputs == "on":
        builder = {"unit": 7, "unit_def": "armcom", "builder_kind": "commander"}
        lines.append(events.make("inputs", 25, 0, **builder, inputs=inputs))
        nothing = {"centre": [0, 0], "units": [], "features": [], "spots": []}
        lines.append(events.make("entities", 25, 0, unit=7, **nothing))
    return events.GameEvents("events", [], lines)


@pytest.fixture
def state(tmp_path, monkeypatch):
    """--state of a game whose units and inputs would compare as equal."""
    monkeypatch.setattr(policy_inputs, "compare_game", lambda *_, **__: {})
    monkeypatch.setattr(live_state, "compare", lambda *_: {})
    path = tmp_path / "state.jsonl"
    path.write_text("")
    return ["--state", str(path)]


def test_inputs_without_their_definition_fail(run_check, state, tmp_path):
    undefined = ["--inputs", str(tmp_path / "missing.json")]
    code, log = run_check(builders(), *state, *undefined)
    assert code == 1
    assert ["no definition of the inputs" in error for error in log["errors"]] == [True]
    assert log["model_inputs_by_team"].startswith("not checked: no definition")
    code, log = run_check(builders(log_inputs="off"), *state, *undefined)
    assert (code, log["errors"]) == (0, [])


def test_a_policy_to_compare_with_a_game_that_logged_no_inputs_fails(run_check):
    code, log = run_check(builders(log_inputs="off"), "--policy", "policy.r8onnx")
    assert (code, log["errors"]) == (1, ["--policy: teams [0] logged no inputs"])


def test_a_policy_whose_decisions_had_no_batch_passes(run_check):
    code, log = run_check(builders(metal=5.0), "--policy", "policy.r8onnx")
    assert (code, log["errors"], log["policy_stops_by_team"]) == (0, [], {})


@pytest.mark.parametrize("options", [[], ["--policy", "policy.r8onnx"]])
@pytest.mark.parametrize("unit", [[7], {"id": 7}, None, True])
@pytest.mark.parametrize("kind", ["decision", "inputs"])
def test_a_damaged_unit_fails_without_stopping_the_check(run_check, kind, unit, options):
    game = builders(metal=5.0)
    game.events = [
        replace(event, unit=unit) if event.kind == kind else event for event in game.events
    ]
    code, log = run_check(game, *options)
    assert (code, log["errors"]) == (
        1,
        [f"builders of team 0: {kind} at frame 25: the unit is {unit!r}"],
    )


#: A sound value for every field that the counts or the comparisons rely on, with what a
#: damaged record may not have in its place. Null is judged by kind (`NEEDED`).
SOUND = {
    "unit": 7,
    "unit_def": "armck",
    "builder_kind": "builder",
    "answer": "armmex",
    "outcome": "model_chose",
    "reason": "left out",
    "end": "done",
    "command": "build",
    "code": "left_out",
    "why": "not_given",
    "again": False,
    "queued": False,
    "position": 2,
    "chosen_frame": 30,
    "place": {"by": "policy_cell", "rank": 1},
    "inputs": {"metal": 1.0},
}
JUNK = {
    **dict.fromkeys(SOUND, [True, 7.5, [7], {"id": 7}]),
    **dict.fromkeys(["again", "queued"], [1, "false", [7], {"id": 7}]),
    "place": [True, 7.5, "text", [7]],
    "inputs": [True, 7.5, "text", [7]],
}
NEEDED = {
    "decision": ["unit", "builder_kind", "outcome", "answer", "again"],
    "inputs": ["unit", "unit_def", "builder_kind", "inputs"],
    "batch_choice": ["unit", "position"],
    "batch_ended": ["unit", "position"],
    "order": ["unit", "builder_kind", "answer"],
    "order_wait": ["unit"],
    "placed_again": ["unit"],
    "carried_out": ["unit", "answer", "queued"],
    "fell_back": ["unit", "builder_kind", "answer"],
    "not_carried_out": ["unit", "answer", "reason"],
    "order_ended": ["unit", "answer", "end"],
}


def order_record(kind: str, **changes) -> events.Event:
    known = {name: value for name, value in SOUND.items() if name in events.KINDS[kind]}
    return events.make(kind, 30, 0, **known | changes)


def counted(*records: events.Event) -> tuple[list[str], dict]:
    """What is wrong with a team's `records`, and the counts of its orders."""
    found = check.check_events(events.GameEvents("events", [], list(records)))
    errors = [error for error in found["errors"] if error.startswith("builders")]
    return errors, found["next_order_by_team"].get(0)


@pytest.mark.parametrize("kind", NEEDED)
def test_a_damaged_field_of_an_order_is_reported_and_left_out(kind):
    sound = order_record("decision")
    assert counted(sound, order_record(kind))[0] == []
    _, alone = counted(sound)
    # the place of an order placed again is not read
    unread = {"place"} if kind == "placed_again" else set()
    for name in SOUND.keys() & set(events.KINDS[kind]) - unread:
        wrong = JUNK[name] + [None] * (name in NEEDED[kind])
        for value in wrong:
            errors, counts = counted(sound, order_record(kind, **{name: value}))
            assert len(errors) == 1, (name, value)
            assert errors[0].startswith(f"builders of team 0: {kind} at frame 30: ")
            assert counts == alone, (name, value)
        if None not in wrong:
            assert counted(sound, order_record(kind, **{name: None}))[0] == [], name


@pytest.mark.parametrize("by", ["policy", "policy_cell"])
@pytest.mark.parametrize("rank", [None, True, 0, -1, 1.5, "1", [1], {"id": 1}])
def test_a_place_the_policy_ranked_needs_its_rank(by, rank):
    sound = order_record("order", place={"by": by, "rank": 3})
    errors, counts = counted(sound, order_record("order", place={"by": by, "rank": rank}))
    assert errors == [f"builders of team 0: order at frame 30: the place's rank is {rank!r}"]
    assert counts == counted(sound)[1]
    if by == "policy_cell":
        assert counts["policy"]["places"]["median_cell_rank"] == 3


@pytest.mark.parametrize(
    ("place", "problem"),
    [
        ({"by": "nearest_unseen"}, None),
        ({"by": "nearest_unseen", "rank": "1"}, "rank is '1'"),
        ({"by": ["policy_cell"]}, "by is ['policy_cell']"),
        ({"what": {"id": 7}}, "what is {'id': 7}"),
        ({"pick": True}, "pick is True"),
    ],
)
def test_a_place_without_a_rank_is_named_by_texts(place, problem):
    errors, _ = counted(order_record("order", place=place))
    assert [problem in error for error in errors] == ([True] if problem else [])


@pytest.mark.parametrize("position", [0, -2])
def test_an_order_has_a_position_from_1(position):
    (error,) = counted(order_record("order", position=position))[0]
    assert error.endswith(f"the position in the batch is {position}")


def test_queued_orders_as_many_with_an_answer_as_without_are_counted_apart():
    orders = [order_record("order", answer=answer) for answer in (None, "armmex", None, "armsolar")]
    errors, counts = counted(*orders)
    assert errors == ["builders of team 0: order at frame 30: the answer is None"] * 2
    assert counts["policy"]["queued_chosen"] == {"armmex": 1, "armsolar": 1}


@pytest.mark.parametrize("kind", ["inputs", "carried_out"])
def test_a_record_without_a_name_fails_the_comparison_with_the_state(run_check, state, kind):
    """The order history and the builder's type are read from it (`model_inputs`)."""
    name = "unit_def" if kind == "inputs" else "answer"
    game = builders(metal=5.0)
    others = [event for event in game.events if event.kind != kind]
    game.events = [*others, order_record(kind, **{name: None})]
    code, log = run_check(game, *state)
    assert code == 1
    assert f"builders of team 0: {kind} at frame 30: the {name} is None" in log["errors"]


def test_damaged_inputs_fail_without_stopping_the_check(run_check):
    code, log = run_check(builders(metal=True), "--policy", "policy.r8onnx")
    assert (code, log["errors"]) == (
        1,
        ["builders of team 0: inputs at frame 25: the input metal is True"],
    )


def governed(team: int, actions: int = 100, mode: str = "defer") -> list[events.Event]:
    """The governor's records of one team that sent `actions` in its first minutes."""
    frames = [90 * index for index in range(actions)]
    minutes = [
        [frame for frame in frames if frame // 1800 == index]
        for index in range(frames[-1] // 1800 + 1)
    ]
    nothing = dict.fromkeys(events.GOVERNOR_COUNTERS, 0)

    def counted(count: int) -> dict[str, int]:
        return nothing | {"seen": count, "sent_at_once": count, "actions": count}

    return [
        events.make("governor_mode", 0, team, mode=mode, revision=budget.REVISION),
        *(
            events.make(
                "governor_minute",
                1800 * (index + 1),
                team,
                minute=index + 1,
                action_frames=found,
                **counted(len(found)),
            )
            for index, found in enumerate(minutes)
        ),
        events.make("governor_total", frames[-1], team, **counted(actions)),
    ]


def played(*records: list[events.Event]) -> events.GameEvents:
    return events.GameEvents("events", [], [record for found in records for record in found])


def test_a_game_that_kept_its_budget_passes(run_check):
    code, log = run_check(played(governed(0), governed(1)), "--governor", "defer")
    assert (code, log["errors"]) == (0, [])


def test_commands_that_went_around_the_governor_fail(run_check):
    code, log = run_check(played(governed(0), governed(1, 99)))
    assert (code, log["errors"]) == (
        1,
        ["governor of team 1: 99 commands sent, the replay has 100"],
    )


def test_matching_commands_do_not_excuse_a_live_budget_violation(run_check):
    records = governed(0)
    records[1] = replace(records[1], action_frames=[12] * 20)
    code, log = run_check(played(records, governed(1)), "--governor", "defer")
    assert (code, log["errors"]) == (1, ["governor of team 0: over the budget"])


@pytest.mark.parametrize(("frame", "expected"), [(9899, None), (9900, 9900)])
def test_only_a_quit_at_the_scheduled_frame_can_cut_the_replay_short(tmp_path, frame, expected):
    log = write_log(
        tmp_path,
        [
            "Adding debug command, 9900, quitforce",
            f"[f={frame:07d}] Executing debugcommand, quitforce",
        ],
    )
    assert check.check_loading(log, "Reason8")["forced_quit_frame"] == expected


def test_a_game_without_the_budget_fails_only_when_one_was_expected(run_check):
    off = [events.make("governor_mode", 0, 1, mode="off", revision=budget.REVISION)]
    game = played(governed(0), off)
    assert run_check(game)[0] == 0
    code, log = run_check(game, "--governor", "defer")
    assert (code, log["errors"]) == (1, ["governor of team 1: played the mode 'off', not 'defer'"])


def test_a_team_without_a_governor_fails_when_one_was_expected(run_check):
    code, log = run_check(played(governed(0)), "--governor", "defer")
    assert (code, log["errors"]) == (1, ["governor of team 1: played the mode None, not 'defer'"])


def test_a_second_governor_mode_cannot_hide_the_first(run_check):
    off = events.make("governor_mode", 0, 0, mode="off", revision=budget.REVISION)
    game = played([off, *governed(0)], governed(1))
    code, log = run_check(game, "--governor", "defer")
    assert (code, log["errors"]) == (1, ["team 0: 2 governor_mode records, not one"])


def waiting(options, waits: int = 0, *others: events.Event) -> events.GameEvents:
    """A game of team 3, started with `options`, whose units waited `waits` times."""
    return played(
        [events.make("start", -1, 3, options=options)],
        [events.make("reaction_wait", 90, 3, unit=1, frames=60)] * waits,
        list(others),
    )


NO_DELAYS = events.make("notice", -1, 3, code="no_reaction_delays")
ARMY_MODEL = events.make("model", -1, 3, role="army")


@pytest.mark.parametrize(
    ("options", "decisions", "waits", "problem"),
    [
        pytest.param({}, 50, 0, "no unit waited out", id="on by default"),
        pytest.param({"reaction_delays": "on"}, 50, 0, "no unit waited out", id="on"),
        pytest.param({"reaction_delays": "OFF"}, 50, 0, "no unit waited out", id="not the word"),
        pytest.param({"reaction_delays": "off"}, 50, 0, None, id="off"),
        pytest.param({"reaction_delays": "off"}, 50, 3, "3 units waited out", id="off, yet waits"),
        pytest.param({}, 50, 1, None, id="waited"),
        pytest.param({}, 49, 0, None, id="too few decisions to tell"),
        pytest.param({}, None, 0, None, id="a team that decided nothing"),
        pytest.param(None, 0, 0, "no readable reaction_delays", id="no options"),
        pytest.param(["on"], 0, 0, "no readable reaction_delays", id="options of another kind"),
        pytest.param({"reaction_delays": False}, 0, 0, "no readable", id="no text"),
    ],
)
def test_the_waits_have_to_show_the_delays_a_team_was_started_with(
    options, decisions, waits, problem
):
    found = check.wait_problems(
        waiting(options),
        {} if decisions is None else {3: decisions},
        {3: {"waits": waits}} if waits else {},
    )
    assert [problem in error for error in found] == ([True] if problem else [])


@pytest.mark.parametrize(
    ("delays", "records", "problem"),
    [
        ("on", [ARMY_MODEL], None),
        ("on", [NO_DELAYS, ARMY_MODEL], "answers without reaction delays, with the delays on"),
        ("off", [NO_DELAYS, ARMY_MODEL], None),
        ("off", [ARMY_MODEL], "answers with reaction delays, with the delays off"),
        ("off", [], None),
    ],
)
def test_the_army_model_has_to_say_the_delays_it_was_started_with(delays, records, problem):
    found = check.wait_problems(waiting({"reaction_delays": delays}, 0, *records), {}, {})
    assert [problem in error for error in found] == ([True] if problem else [])


def test_a_team_that_decided_needs_a_start_record():
    assert check.wait_problems(played(), {3: 49}, {}) == []
    assert check.wait_problems(played(), {3: 50}, {}) == [
        "team 3: no start record says whether its reaction delays were on"
    ]
    from_the_log = events.GameEvents("engine log", [], [])
    assert check.wait_problems(from_the_log, {3: 50}, {}) == []


@pytest.mark.parametrize("frames", [None, 0, -30, True, 60.0, "60"])
def test_a_wait_of_no_frames_is_an_error_and_no_wait(frames):
    game = waiting({}, 1, events.make("reaction_wait", 120, 3, unit=2, frames=frames))
    found = check.check_events(game)
    assert found["reaction_waits_by_team"][3]["waits"] == 1
    assert "team 3: 1 reaction waits are no whole number of frames above 0" in found["errors"]


def test_a_game_whose_units_never_waited_fails():
    answer = {"builder_kind": "builder", "outcome": "nothing_possible", "again": False}
    decisions = [
        events.make("decision", 30 * index, 3, unit=index, **answer)
        for index in range(check.DECISIONS_WITH_A_WAIT)
    ]
    asked = {"reaction_delays": "on"}
    without_wait = check.check_events(waiting(asked, 0, *decisions))["errors"]
    waited = check.check_events(waiting(asked, 1, *decisions))["errors"]
    assert [error for error in without_wait if error not in waited] == [
        "team 3: no unit waited out a reaction delay in 50 decisions, with the delays on"
    ]
