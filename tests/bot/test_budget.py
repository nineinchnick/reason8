"""Tests for the action budget of ADR 0004 and the governor's log."""

import re

import pytest

from reason8.analysis import apm
from reason8.bot import budget, engine_log
from reason8.bot.events import GOVERNOR_COUNTERS, Event, make
from reason8.paths import REPO_ROOT

NATIVE = REPO_ROOT / "ai" / "native"


def test_bands_are_adr_0004s_table():
    adr = (REPO_ROOT / "docs" / "decisions" / "0004-play-under-human-like-limits.md").read_text(
        encoding="utf-8"
    )
    for band, windows in budget.BANDS.items():
        row = re.search(rf"^\| {re.escape(band)} +\|(.*)\|$", adr, re.M)
        assert row, band
        second, ten, minute, first, five_minutes = (int(cell) for cell in row.group(1).split("|"))
        caps = {window.name: window.cap for window in windows}
        assert caps == {
            "1 s": second,
            "10 s": ten,
            "60 s, first 2 min": first,
            "60 s": minute,
            "5 min": five_minutes,
        }


def test_c_plus_plus_budget_is_the_default_band():
    header = (NATIVE / "Budget.h").read_text(encoding="utf-8")
    body = header.split("Band30To40()")[1].split("};")[0]
    windows = [
        (int(seconds) * {"FRAMES_PER_SECOND": 30, "FRAMES_PER_MINUTE": 1800}[unit], int(cap))
        for seconds, unit, cap in re.findall(r"\{(\d+) \* (\w+), (\d+),", body)
    ]
    windows += [(1800, int(cap)) for cap in re.findall(r"\{FRAMES_PER_MINUTE, (\d+),", body)]
    expected = {(window.frames, window.cap) for window in budget.BANDS[budget.DEFAULT_BAND]}
    assert set(windows) == expected
    assert f"constexpr int BUDGET_REVISION = {budget.REVISION};" in header


def test_c_plus_plus_tells_upkeep_by_the_same_commands():
    header = (NATIVE / "Budget.h").read_text(encoding="utf-8")
    constants = dict(re.findall(r"constexpr int (\w+) = (\d+);", header))
    assert {
        "REMOVE_COMMAND": str(apm.REMOVE_COMMAND),
        "FIGHT_COMMAND": str(apm.FIGHT_COMMAND),
        "BUILD_PRIORITY_COMMAND": str(apm.BUILD_PRIORITY_COMMAND),
        "FIGHT_ON_OPTION": str(apm.META_OPTION),
        "INTERNAL_OPTION": str(apm.INTERNAL_OPTION),
        "SPAM_FRAMES": str(apm.SPAM_FRAMES),
    }.items() <= constants.items()


def counted_commands() -> list[tuple[int, int, int, int, int, bool, bool]]:
    """The rows of the C++ test's table COUNTED_COMMANDS: frame, unit, command id, options,
    the INSERT's options, whether the unit is being built and whether it is an action."""
    source = (NATIVE / "test_budget.cpp").read_text(encoding="utf-8")
    body = source.split("COUNTED_COMMANDS = {")[1].split("\n};")[0]
    rows = re.findall(r"^\t\{(.+?)\},", body, re.M)
    assert len(rows) == body.strip().count("\n") + 1  # one row a line, none missed
    cells = [row.split(", ") for row in rows]
    return [(*map(int, row[:5]), row[5] == "true", row[6] == "true") for row in cells]


def test_people_and_the_bot_are_counted_alike():
    counter = apm.ActionCounter()
    rows = counted_commands()
    for frame, unit, command_id, options, insert_options, being_built, is_action in rows:
        kind = f"{command_id}::{options}:{insert_options or ''}"
        free = {unit} if being_built else frozenset()
        counted = counter.command(frame, [unit], kind, free)
        assert counted == is_action, (command_id, frame)
    assert {row[-1] for row in rows} == {True, False}


def test_most_in_window():
    window = budget.Window("1 s", 30, 2)
    assert budget.most_in_window([0, 10, 30, 45, 60], window) == (2, 10)
    assert budget.most_in_window([], window) == (0, None)
    # a window ending at frame f holds (f - 30, f]: frames 0 and 30 are never together
    assert budget.most_in_window([0, 30, 60], window) == (1, 0)


def test_window_of_the_first_minutes_ends():
    window = budget.Window("60 s, first 2 min", 1800, 1, 3600)
    assert budget.most_in_window([3500, 3599], window)[0] == 2
    assert budget.most_in_window([3500, 3600], window)[0] == 1


def test_windows_kept():
    kept = budget.windows_kept(range(0, 9000, 75))  # 24 a minute
    assert kept["ok"] and kept["5 min"]["most"] == 120
    kept = budget.windows_kept(range(0, 9000, 30))  # one a second: 60 a minute
    assert not kept["ok"]
    assert kept["60 s, first 2 min"]["most"] == 60 and kept["60 s"]["most"] == 60
    assert kept["5 min"]["most"] == 300
    slow = budget.windows_kept(range(3600, 27000, 28))  # 64 a minute: only 5 minutes are over
    over = [name for name, row in slow.items() if name != "ok" and row["most"] > row["cap"]]
    assert over == ["5 min"]


def test_parse_tally():
    text = (
        "seen 89, sent at once 49, sent later 35, deferred 40, collapsed 5, dropped 0, "
        "failed 0, actions 31, worst delay 58 frames, held 0"
    )
    assert engine_log.parse_tally(text) == {
        "seen": 89,
        "sent_at_once": 49,
        "sent_later": 35,
        "deferred": 40,
        "collapsed": 5,
        "dropped": 0,
        "failed": 0,
        "actions": 31,
        "worst_delay": 58,
        "held": 0,
    }


def tally(seen, at_once, later, collapsed, dropped, actions, held, failed=0) -> str:
    return (
        f"seen {seen}, sent at once {at_once}, sent later {later}, deferred {later + held}, "
        f"collapsed {collapsed}, dropped {dropped}, failed {failed}, actions {actions}, "
        f"worst delay 40 frames, held {held}"
    )


def log(minute_1: str, frames_1: str, minute_2: str, frames_2: str, total: str) -> list[str]:
    """Governor lines of team 3 for a game of a bit over a minute."""
    prefix = "Reason8 governor: team 3: "
    return [
        "Reason8 library: team 3: built for engine 2026.09.03, running in engine 2026.09.03",
        prefix + "mode defer, band 30-40",
        prefix + "minute 1: " + minute_1,
        prefix + "minute 1 action frames: " + frames_1,
        prefix + "minute 2 (part): " + minute_2,
        prefix + "minute 2 (part) action frames: " + frames_2,
        prefix + "total to frame 1900: " + total,
        prefix + "commands by topic: 42=12, not governed 0",
    ]


def test_governor_log_of_a_good_game():
    lines = log(
        tally(10, 4, 4, 2, 0, 3, 0),
        "10 100 1000",
        tally(3, 1, 1, 0, 0, 1, 1),
        "1850",
        tally(13, 5, 5, 2, 0, 4, 1),
    )
    checked = budget.governor_log(lines)[3]
    assert checked["ok"], checked["problems"]
    assert checked["mode"] == "defer" and checked["engine_running"] == "2026.09.03"
    assert checked["total"]["held"] == 1
    assert checked["total"]["withdrawn"] == checked["total"]["expired"] == 0  # old log
    assert checked["windows"]["5 min"]["most"] == 4


@pytest.mark.parametrize("outcome", ["withdrawn", "expired"])
def test_unsent_orders_are_accounted_for_in_the_minute_they_leave_the_queue(outcome):
    lines = log(
        tally(3, 1, 0, 0, 0, 1, 2),
        "1799",
        tally(0, 0, 0, 0, 0, 0, 0) + f", {outcome} 2",
        "",
        tally(3, 1, 0, 0, 0, 1, 0) + f", {outcome} 2",
    )
    checked = budget.governor_log(lines)[3]
    assert checked["ok"], checked["problems"]
    assert checked["total"][outcome] == 2
    assert checked["total"]["actions"] == 1
    assert checked["total"]["collapsed"] == checked["total"]["dropped"] == 0

    lines[4] = lines[4].replace(f"{outcome} 2", f"{outcome} 1")
    assert any("add up" in error for error in budget.governor_log(lines)[3]["problems"])


@pytest.mark.parametrize(
    ("total", "frames_2", "problem"),
    [
        (tally(13, 5, 5, 2, 1, 4, 0), "1850", "dropped"),  # one dropped
        (tally(14, 5, 5, 2, 0, 4, 1), "1850", "accounted for"),  # one missing
        (tally(13, 5, 5, 2, 0, 5, 1), "1850", "add up"),  # minutes and total differ
        (tally(13, 5, 5, 2, 0, 4, 1), "1850 1851", "action frames"),
    ],
)
def test_governor_log_problems(total, frames_2, problem):
    lines = log(
        tally(10, 4, 4, 2, 0, 3, 0),
        "10 100 1000",
        tally(3, 1, 1, 0, 0, 1, 1),
        frames_2,
        total,
    )
    checked = budget.governor_log(lines)[3]
    assert not checked["ok"]
    assert any(problem in text for text in checked["problems"]), checked["problems"]


def test_governor_log_over_budget():
    frames = " ".join(str(frame) for frame in range(0, 1800, 30))  # 60 in the first minute
    lines = log(
        tally(60, 60, 0, 0, 0, 60, 0),
        frames,
        tally(0, 0, 0, 0, 0, 0, 0),
        "",
        tally(60, 60, 0, 0, 0, 60, 0),
    )
    checked = budget.governor_log(lines)[3]
    assert "over the budget" in checked["problems"]
    assert checked["windows"]["60 s, first 2 min"]["most"] == 60


def game_events(actions: int, revision: int | None) -> list[Event]:
    """One team's governor records of a first minute with evenly spaced actions."""
    counts = dict.fromkeys(GOVERNOR_COUNTERS, 0)
    counts |= {"seen": actions, "sent_at_once": actions, "actions": actions}
    frames = [index * 1800 // actions for index in range(actions)]
    return [
        make("governor_mode", 0, 3, mode="defer", band="30-40", revision=revision),
        make("governor_minute", 1800, 3, minute=1, action_frames=frames, **counts),
        make("governor_total", 1800, 3, **counts),
    ]


def two_minutes(actions, frames):
    """A team's records of two minutes as the engine log has them: the tally of each with
    so many `actions`, and the list of the frames of its actions in a record of its own."""
    counts = [
        dict.fromkeys(GOVERNOR_COUNTERS, 0) | {"seen": n, "sent_at_once": n, "actions": n}
        for n in actions
    ]
    total = {name: counts[0][name] + counts[1][name] for name in GOVERNOR_COUNTERS}
    records = [make("governor_mode", 0, 3, mode="defer", band="30-40", revision=2)]
    for minute, (tally, logged) in enumerate(zip(counts, frames, strict=True), start=1):
        records.append(make("governor_minute", minute * 1800, 3, minute=minute, **tally))
        records.append(
            make("governor_minute", minute * 1800, 3, minute=minute, action_frames=logged)
        )
    return [*records, make("governor_total", 3600, 3, **total)]


def spread(minute, actions):
    return [(minute - 1) * 1800 + index * 1800 // actions for index in range(actions)]


def test_a_minute_has_its_tally_and_its_frames_in_two_records():
    frames = [[-1, *spread(1, 13)], spread(2, 14)]  # -1: given before the game started
    assert budget.governor_events(two_minutes((14, 14), frames))[3]["problems"] == []


@pytest.mark.parametrize(
    ("actions", "frames", "problems"),
    [
        (
            (28, 0),
            [spread(1, 14), spread(2, 14)],
            [
                "minute 1: 14 action frames logged for 28 actions",
                "minute 2: 14 action frames logged for 0 actions",
            ],
        ),
        (
            (14, 14),
            [spread(2, 14), spread(1, 14)],
            ["minute 1: action frames outside it", "minute 2: action frames outside it"],
        ),
        ((14, 14), [[*spread(1, 13), 1800], spread(2, 14)], ["minute 1: action frames outside it"]),
        ((14, 14), [spread(1, 14), [-1, *spread(2, 13)]], ["minute 2: action frames outside it"]),
    ],
)
def test_the_frames_of_a_minute_have_to_be_the_ones_it_counted(actions, frames, problems):
    checked = budget.governor_events(two_minutes(actions, frames))[3]
    assert checked["windows"]["ok"]  # the budget alone does not show it
    assert checked["problems"] == problems
    assert not checked["ok"]


@pytest.mark.parametrize(
    ("again", "problem"),
    [
        ({"action_frames": []}, "minute 1: 2 lists of action frames, not one"),
        (dict.fromkeys(GOVERNOR_COUNTERS, 0) | {"seen": 0}, "minute 1: 2 tallies, not one"),
    ],
)
def test_a_minute_recorded_twice_is_a_problem(again, problem):
    records = two_minutes((14, 14), [spread(1, 14), spread(2, 14)])
    records.append(make("governor_minute", 1800, 3, minute=1, **again))
    assert problem in budget.governor_events(records)[3]["problems"]


@pytest.mark.parametrize("minute", [0, True])
def test_a_minute_that_is_no_whole_number_from_1_is_a_problem(minute):
    records = two_minutes((14, 14), [spread(1, 14), spread(2, 14)])
    empty = dict.fromkeys(GOVERNOR_COUNTERS, 0)
    records.append(make("governor_minute", 1800, 3, minute=minute, **empty))
    problems = budget.governor_events(records)[3]["problems"]
    assert problems == [f"a minute numbered {minute!r}, not from 1 on"]


def test_an_action_frame_that_is_no_whole_number_is_a_problem():
    records = two_minutes((14, 14), [[True, *spread(1, 13)], spread(2, 14)])
    checked = budget.governor_events(records)[3]
    assert "minute 1: action frames not all whole numbers" in checked["problems"]
    assert not checked["ok"]


@pytest.mark.parametrize("total", [True, False])
def test_an_unknown_governor_mode_is_a_problem(total):
    records = game_events(14, budget.REVISION)
    records[0] = make("governor_mode", 0, 3, mode="bogus", band="30-40", revision=2)
    checked = budget.governor_events(records if total else records[:-1])[3]
    assert checked["problems"] == ["unknown governor mode 'bogus'"]


@pytest.mark.parametrize("revision", [True, 2.0, "2", [2]])
def test_a_budget_revision_that_is_no_whole_number_is_a_problem(revision):
    checked = budget.governor_events(game_events(14, revision))[3]
    assert checked["problems"] == [
        f"a budget revision {revision!r}, no whole number",
        f"unknown budget revision {revision}: not checked",
    ]


@pytest.mark.parametrize("band", ["10-20", ["30-40"]])
def test_a_band_the_revision_did_not_have_is_a_problem(band):
    records = game_events(14, budget.LEGACY_REVISION)
    records[0] = make("governor_mode", 0, 3, mode="defer", band=band, revision=1)
    checked = budget.governor_events(records)[3]
    assert checked["problems"] == [f"unknown band {band!r} of budget revision 1: not checked"]


def test_action_frames_without_a_tally_are_a_problem():
    records = two_minutes((14, 14), [spread(1, 14), spread(2, 14)])
    records.append(make("governor_minute", 5400, 3, minute=3, action_frames=[]))
    problems = budget.governor_events(records)[3]["problems"]
    assert problems == ["minute 3: action frames without a tally"]


@pytest.mark.parametrize(
    ("revision", "actions", "cap", "problems"),
    [
        (None, 30, 40, []),  # a game from before revisions were logged
        (None, 41, 40, ["over the budget"]),
        (1, 30, 40, []),
        (2, 27, 27, []),
        (2, 30, 27, ["over the budget"]),
    ],
)
def test_a_game_is_checked_against_the_caps_it_was_played_under(revision, actions, cap, problems):
    checked = budget.governor_events(game_events(actions, revision))[3]
    assert checked["problems"] == problems
    assert checked["windows"]["60 s, first 2 min"] == {
        "cap": cap,
        "most": actions,
        "at_frame": (actions - 1) * 1800 // actions,
    }


def test_the_first_revisions_caps():
    caps = {window.name: window.cap for window in budget.LEGACY_BANDS[budget.DEFAULT_BAND]}
    assert caps == {"1 s": 14, "10 s": 60, "60 s, first 2 min": 40, "60 s": 90, "5 min": 250}


def test_a_revision_we_do_not_know_is_a_problem():
    checked = budget.governor_events(game_events(1, revision=99))[3]
    assert checked["problems"] == ["unknown budget revision 99: not checked"]
    assert "windows" not in checked


def test_governor_log_engine_mismatch():
    lines = [
        "Reason8 library: team 0: built for engine 2026.09.03, running in engine 2026.07.04",
        "Reason8 governor: team 0: mode off, band 30-40",
    ]
    checked = budget.governor_log(lines)[0]
    assert not checked["ok"]
    assert checked["problems"] == ["library built for engine 2026.09.03, running in 2026.07.04"]


def test_governor_log_without_an_end():
    lines = ["Reason8 governor: team 0: mode defer, band 30-40"]
    assert "no total line" in budget.governor_log(lines)[0]["problems"][0]


def governor_of(actions: int, **fields) -> dict:
    found = {"mode": "defer", "revision": budget.REVISION, "total": {"actions": actions}}
    return found | fields


@pytest.mark.parametrize(
    ("sent", "seen", "fails"),
    [
        pytest.param(1000, 1092, False, id="the most seen in saved games"),
        pytest.param(1000, 1151, True, id="over 15% more"),
        pytest.param(1000, 849, True, id="over 15% fewer"),
        pytest.param(30, 50, False, id="20 apart in a short game"),
        pytest.param(30, 51, True, id="21 apart in a short game"),
        pytest.param(100, 0, True, id="nothing arrived"),
    ],
)
def test_the_replay_has_to_hold_about_the_actions_the_governor_sent(sent, seen, fails):
    problems = budget.replay_problems({3: governor_of(sent)}, {3: seen})
    expected = f"governor of team 3: {sent} actions sent, the replay has {seen}"
    assert problems == [expected] * fails


@pytest.mark.parametrize(
    "governor",
    [
        {"mode": "off", "revision": budget.REVISION},
        {"mode": "defer", "revision": budget.REVISION},
        governor_of(100, revision=budget.LEGACY_REVISION),
    ],
    ids=["switched off", "no total", "counted by an earlier rule"],
)
def test_a_governor_without_a_like_count_is_not_compared_with_the_replay(governor):
    assert budget.replay_problems({3: governor}, {3: 900}) == []
