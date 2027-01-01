"""Tests for how `reason8 bot check` judges a game of the unified player."""

import json
import re
from types import SimpleNamespace

import pytest

from reason8.bot import check, events, unified_player
from reason8.paths import REPO_ROOT

TEAM = 3
PREFIX = f"unified player of team {TEAM}: "
CAPS = {"cap_1s": 8, "cap_10s": 33, "cap_60s_opening": 27, "cap_60s": 68, "cap_5m": 318}


def governed(frames: tuple[int, ...] = (60, 90), **changed) -> list[events.Event]:
    """The governor's records of one command for each click in `frames`, sent at once."""
    zeros = ("sent_later", "deferred", "collapsed", "withdrawn", "expired", "dropped", "failed")
    clicks = len(frames)
    tally = {**dict.fromkeys(zeros, 0), "seen": clicks, "sent_at_once": clicks, "actions": clicks}
    tally |= {"worst_delay": 0, "held": 0, **changed}
    mode = {"mode": "defer", "band": "30-40", "revision": 2}
    return [
        events.make("governor_mode", -1, TEAM, **mode, control="barb"),
        events.make("governor_mode", -1, TEAM, **mode, control="player"),
        events.make("governor_minute", 100, TEAM, minute=1, action_frames=list(frames), **tally),
        events.make("governor_total", 100, TEAM, **tally),
    ]


def decided(action: object = "MOVE", frame: int = 60, **fields) -> events.Event:
    counted = {"action": action, "orders": 1, "given": 1, "decision_ms": 3.5} | fields
    return events.make("unified_decision", frame, TEAM, **counted)


def counted(**changed) -> events.Event:
    """What the player counted: two gestures and three tries at one blocked site."""
    counts = {"decisions": 2, "empty": 3, "orders": 2, "refused": 0, "pauses": 2, "failed_runs": 0}
    return events.make("unified_times", 100, TEAM, **(counts | {"max_ms": 12.5} | changed))


def recorded(
    *extra: events.Event,
    model: dict | None = None,
    governor: list[events.Event] | None = None,
    times: list[events.Event] | None = None,
) -> events.GameEvents:
    """A game in which the network moved units, was refused a building site and stopped them."""
    named = {"tag": "unified_player_v1", "sha256": "ab" * 32, **CAPS, **(model or {})}
    blocked = "the building cannot stand there"
    lines = [
        # BARb's scripts load the policy at the start whoever plays
        events.make("model", -1, TEAM, role="policy"),
        *(governed() if governor is None else governor),
        events.make("unified_model", -1, TEAM, **named),
        decided("MOVE"),
        decided("BUILD_STRUCTURE", 70, orders=0, given=0, nothing=blocked),
        decided("STOP", 90),
        *extra,
        *([counted()] if times is None else times),
    ]
    return events.GameEvents("engine log", [], lines)


def errors_of(game: events.GameEvents, limit: float | None = 50) -> list[str]:
    return check.check_events(game, limit)["errors"]


def test_a_game_of_the_unified_player_passes_and_is_summed_up():
    report = check.check_events(recorded(), 50)
    assert report["errors"] == []
    found = report["unified_player_by_team"][TEAM]
    assert found["decisions"] == 2
    assert found["actions"] == {"MOVE": 1, "STOP": 1}
    assert found["nothing"] == {"the building cannot stand there": 1}
    assert report["unified_times_by_team"][TEAM]["max_ms"] == 12.5


def test_the_check_knows_the_actions_of_the_library():
    header = (REPO_ROOT / "ai" / "native" / "UnifiedContract.h").read_text(encoding="utf-8")
    names = re.findall(r'"(\w+)"', header.split("ACTION_NAMES = {")[1].split("};")[0])
    assert len(names) == 28 and set(names) == unified_player.ACTIONS


def test_a_game_of_the_other_models_has_no_unified_player():
    game = events.GameEvents("engine log", [], [events.make("model", -1, TEAM, role="policy")])
    assert check.check_events(game)["unified_player_by_team"] == {}


def test_a_slow_decision_fails():
    slow = recorded(times=[counted(max_ms=50.1)])
    error = f"unified_times of team {TEAM}: slowest decision took 50.1 ms (limit 50.0 ms)"
    assert errors_of(slow) == [error]
    assert errors_of(slow, limit=None) == []


@pytest.mark.parametrize("limit", [50, None])
@pytest.mark.parametrize("time", [None, True, "12.5", float("nan"), float("inf"), -1.0, 10**400])
def test_a_slowest_decision_without_a_time_fails(time, limit):
    error = f"unified_times of team {TEAM}: slowest decision took {time!r}, no time"
    assert errors_of(recorded(times=[counted(max_ms=time)]), limit) == [error]


def test_a_damaged_time_of_the_general_fails():
    game = events.GameEvents("engine log", [], [events.make("general_times", 9, 0, max_ms="80")])
    assert errors_of(game) == ["general_times of team 0: slowest decision took '80', no time"]


@pytest.mark.parametrize("waited", ["sent_later", "collapsed", "expired", "held"])
def test_a_command_that_waited_for_the_budget_fails(waited):
    game = recorded(governor=governed(seen=3, **{waited: 1}))
    assert errors_of(game) == [f"{PREFIX}commands waited in a queue: {{'{waited}': 1}}"]


def test_a_deferred_command_fails_even_when_nothing_else_tells_of_it():
    error = f"{PREFIX}commands waited in a queue: {{'deferred': 1}}"
    assert errors_of(recorded(governor=governed(deferred=1))) == [error]


def test_commands_the_governor_keeps_from_barb_are_no_queue():
    assert errors_of(recorded(governor=governed(seen=9, withdrawn=7))) == []


@pytest.mark.parametrize("count", [None, True, 0.0, "0", -1])
def test_a_damaged_count_of_deferred_commands_fails(count):
    damaged = {} if count is None else {"deferred": count}
    error = f"{PREFIX}governor totals that are no counts: {{'deferred': {count!r}}}"
    game = recorded(governor=governed(**({"deferred": None} | damaged)))
    assert error in errors_of(game)


def test_a_game_without_records_of_the_governor_fails():
    assert errors_of(recorded(governor=[])) == [PREFIX + "no governor records"]
    assert PREFIX + "no governor totals" in errors_of(recorded(governor=governed()[:-1]))


def test_a_player_without_sole_control_fails():
    barb_only = [governed()[0], *governed()[2:]]
    error = PREFIX + "the governor's records do not say that it alone gave commands"
    assert errors_of(recorded(governor=barb_only)) == [error]
    twice = [governed()[1], *governed()]
    error = f"team {TEAM}: 2 governor_mode player records, not one"
    assert errors_of(recorded(governor=twice)) == [error]


def test_a_player_over_its_own_caps_fails():
    # within the band, over what the network's manifest asks for
    game = recorded(model={"cap_1s": 1}, governor=governed((60, 80, 90)))
    assert errors_of(game) == [PREFIX + "2 actions in 1 s, over its cap of 1"]
    for cap in (None, True, "8"):
        damaged = recorded(model={"cap_1s": cap})
        assert errors_of(damaged) == [f"{PREFIX}a cap of {cap!r} actions in 1 s"]


@pytest.mark.parametrize("kind", ["decision", "army_control", "general_decision", "barb_ordered"])
def test_a_second_player_fails(kind):
    error = f"{PREFIX}1 {kind} records: another model plays too"
    assert error in errors_of(recorded(events.make(kind, 70, TEAM)))


@pytest.mark.parametrize("code", ["unified_player_failed", "unified_player_run_failed"])
def test_a_network_that_cannot_be_played_fails(code):
    notice = events.make("notice", 0, TEAM, code=code, text="no such file")
    game = events.GameEvents("engine log", [], [notice])
    assert errors_of(game) == [PREFIX + "no such file"]


@pytest.mark.parametrize("action", ["TELEPORT", "move", "", None, True, 3, ["MOVE"]])
def test_an_unknown_action_fails(action):
    game = recorded(
        decided(action, 75), governor=governed((60, 75, 90)), times=[counted(decisions=3)]
    )
    assert errors_of(game) == [f"{PREFIX}1 decisions with the unknown action {action!r}"]


@pytest.mark.parametrize("time", [None, True, "3", float("nan"), float("inf"), -1])
def test_a_decision_without_a_time_fails(time):
    game = recorded(
        decided(frame=75, decision_ms=time),
        governor=governed((60, 75, 90)),
        times=[counted(decisions=3)],
    )
    assert errors_of(game) == [f"{PREFIX}1 decisions with the time {time!r}"]


@pytest.mark.parametrize("name", unified_player.COUNTS)
@pytest.mark.parametrize("count", [None, True, 2.0, "2", -1])
def test_a_damaged_total_fails(name, count):
    error = f"{PREFIX}totals that are no counts: {{{name!r}: {count!r}}}"
    assert errors_of(recorded(times=[counted(**{name: count})])) == [error]


def test_missing_totals_decisions_and_repeated_records_fail():
    assert errors_of(recorded(times=[])) == [PREFIX + "no totals: the AI did not end cleanly"]
    missing = recorded(times=[counted(decisions=5)])
    assert errors_of(missing) == [PREFIX + "2 decisions logged of 5"]
    twice = recorded(times=[counted(), counted()])
    assert errors_of(twice) == [f"team {TEAM}: 2 unified_times records, not one"]


def test_failed_runs_and_uncharged_gestures_and_damaged_budget_tallies_fail():
    assert errors_of(recorded(times=[counted(failed_runs=1)])) == [PREFIX + "1 failed network runs"]
    zero_charged = recorded(governor=governed(()))
    assert errors_of(zero_charged) == [
        PREFIX + "2 successful gestures not charged to the governor (frames [60, 90])"
    ]
    masked_by_refused = recorded(
        decided("MOVE", 75, given=0),
        governor=governed((60, 75)),
        times=[counted(decisions=3, refused=1)],
    )
    assert errors_of(masked_by_refused) == [
        PREFIX + "1 successful gestures not charged to the governor (frames [90])"
    ]
    same_frame_twice = recorded(
        decided("MOVE", 60),
        governor=governed((60, 90)),
        times=[counted(decisions=3)],
    )
    assert errors_of(same_frame_twice) == [
        PREFIX + "1 successful gestures not charged to the governor (frames [60])"
    ]
    bad_given = recorded(
        decided("MOVE", 75, given="1"),
        governor=governed((60, 90)),
        times=[counted(decisions=3)],
    )
    assert errors_of(bad_given) == [PREFIX + "1 decisions with the given count '1'"]
    bad_collapsed = recorded(governor=governed(collapsed="0"))
    assert any("invalid governor count collapsed='0'" in e for e in errors_of(bad_collapsed))
    missing_held = governed()
    missing_held[-1] = events.make(
        "governor_total",
        100,
        TEAM,
        **{k: v for k, v in missing_held[-1].fields().items() if k != "held"},
    )
    assert any(
        "invalid governor count held=None" in e for e in errors_of(recorded(governor=missing_held))
    )


def test_tries_without_an_order_are_logged_at_least_once():
    for empty in (1, 100):  # one that is tried again is not logged again
        assert errors_of(recorded(times=[counted(empty=empty)])) == []
    unlogged = recorded(times=[counted(empty=0)])
    assert errors_of(unlogged) == [PREFIX + "1 decisions without an order logged of 0"]


def test_a_game_with_the_budget_off_needs_no_totals_of_it():
    mode = {"mode": "off", "band": "30-40", "revision": 2}
    off = [
        events.make("governor_mode", -1, TEAM, **mode, control=who) for who in ("barb", "player")
    ]
    assert errors_of(recorded(governor=off)) == []


def test_a_number_json_does_not_have_is_refused_from_a_file(tmp_path):
    header = {"v": 1, "frame": 9, "team": TEAM, "ai": 0, "kind": "unified_times"}
    line = json.dumps(header | {"max_ms": float("nan")})
    assert "NaN" in line  # as Python reads it back
    event = events.parse_line(line)
    assert check.slowest_decision_problems(event, 50) != []


@pytest.mark.parametrize("decisions", [0, 2])
def test_a_team_passes_when_the_network_decided(decisions):
    ai = {"teamId": TEAM, "shortName": "Reason8", "faction": "Armada"}
    replay = SimpleNamespace(ais=[ai], events=[], meta={})
    idle = {TEAM: {"idle_builders": 0}}
    (team,) = check.check_replay(replay, "Reason8", idle, {TEAM: {"decisions": decisions}})
    assert team["matches"] is (decisions > 0)
