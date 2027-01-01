"""Tests for the action budget of ADR 0004 and the governor's log."""

import re
from dataclasses import replace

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


def test_c_plus_plus_has_the_same_bands():
    header = (NATIVE / "UnifiedDifficulty.h").read_text(encoding="utf-8")
    rows = header.split("DIFFICULTIES[] = {")[1].split("\n};")[0]
    bands = {}
    for band, caps in re.findall(r'"band_\w+", "([^"]+)", [\d.]+f, ([\d, ]+)', rows):
        second, ten_seconds, opening, minute, five_minutes = map(int, caps.strip(", ").split(", "))
        bands[band] = budget.band_windows(second, ten_seconds, minute, opening, five_minutes)
    assert bands == budget.BANDS
    default = re.search(r"DEFAULT_DIFFICULTY = \*FindDifficulty\(\"band_30_40\"\)", header)
    assert default and budget.DEFAULT_BAND == "30-40"
    revision = f"constexpr int BUDGET_REVISION = {budget.REVISION};"
    assert revision in (NATIVE / "Budget.h").read_text(encoding="utf-8")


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


def compare_replay(records, commands, *, quit_frame=None, state=()):
    return budget.check_replay(
        budget.governor_events(records), commands, {3: records}, quit_frame=quit_frame, state=state
    )


def move(frame, *, queued=False):
    return {
        "type": "cmd",
        "team": 3,
        "frame": frame,
        "cmd_id": 10,
        "units": [5],
        "opts": ["right", "shift"] if queued else ["right"],
    }


def test_replay_grouping_cannot_change_which_commands_arrived():
    records = game_events(24, budget.REVISION)
    for index in (1, 2):
        records[index] = replace(records[index], seen=49, sent_at_once=25, sent_later=24)
    commands = [move(1)]
    for frame in range(50, 1250, 50):
        commands.extend([move(frame), move(frame, queued=True)])
    counter = apm.ActionCounter()
    for command in commands:
        counter.event(command)
    assert len(counter.frames) == 48
    assert compare_replay(records, commands) == ([], [])

    # Neither a duplicate in the same frame nor a missing queued command is free
    # to disappear from the packet count.
    extra = [*commands, commands[-1]]
    assert not counter.event(extra[-1])
    assert compare_replay(records, extra)[0] == [
        "governor of team 3: 49 commands sent, the replay has 50"
    ]
    assert compare_replay(records, commands[:-1])[0] == [
        "governor of team 3: 49 commands sent, the replay has 48"
    ]


def test_a_refused_delayed_send_does_not_reach_the_replay():
    records = game_events(1, budget.REVISION)
    for index in (1, 2):
        records[index] = replace(records[index], seen=3, sent_later=2, failed=1)
    assert compare_replay(records, [move(5), move(10)]) == ([], [])
    assert compare_replay(records, [move(5), move(10), move(15)])[0]


@pytest.mark.parametrize("failed", [None, False, -1, 1])
def test_failure_count_has_to_be_a_whole_subset_of_delayed_sends(failed):
    records = game_events(1, budget.REVISION)
    for index in (1, 2):
        records[index] = replace(records[index], failed=failed)
    assert not budget.governor_events(records)[3]["ok"]


def test_an_ungoverned_command_fails_even_when_the_totals_match():
    records = game_events(1, budget.REVISION)
    records[-1] = replace(records[-1], not_governed=1)
    assert budget.governor_events(records)[3]["problems"] == ["commands outside the governor: 1"]


def test_a_forced_stop_explains_only_sends_still_in_transit():
    records = two_minutes([1, 2], [[5], [1900, 2095]])
    records[3] = replace(records[3], frame=2100, part=True, action_frames=[1900, 2095])
    records.pop(4)
    records[-1] = replace(records[-1], frame=2100)
    commands = [move(30), move(1930)]
    assert compare_replay(records, commands, quit_frame=2100) == (
        [],
        ["governor of team 3: 3 commands sent, the replay has 2 at forced shutdown (frame 2100)"],
    )
    assert compare_replay(records, commands)[0]
    assert compare_replay(records, commands, quit_frame=2099)[0]
    assert compare_replay(records, [move(1930), move(2099)], quit_frame=2100)[0]
    assert compare_replay(records, [move(30)], quit_frame=2100)[0]
    records[3] = replace(records[3], action_frames=[1900, 2000])
    assert compare_replay(records, commands, quit_frame=2100)[0]


@pytest.mark.parametrize("frame", [1800, 3600])
def test_a_quit_on_the_minute_can_cut_off_the_just_closed_minute(frame):
    records = game_events(2, budget.REVISION)
    if frame == 1800:
        records[1] = replace(records[1], part=False, action_frames=[5, frame - 59])
    else:
        records = two_minutes([1, 1], [[5], [frame - 59]])
    records.insert(
        -1,
        make(
            "governor_minute",
            frame,
            3,
            minute=frame // 1800 + 1,
            part=True,
            action_frames=[],
            **dict.fromkeys(GOVERNOR_COUNTERS, 0),
        ),
    )
    assert compare_replay(records, [move(30)], quit_frame=frame)[1]
    if frame == 3600:
        assert compare_replay(records, [move(3500)], quit_frame=frame)[0]


def test_replay_prefixes_follow_minute_numbers_even_when_logged_out_of_order():
    records = two_minutes([1, 2], [[5], [1900, 2000]])
    records[1:5] = records[3:5] + records[1:3]
    records.insert(-1, replace(records[3], frame=3900, minute=3, part=True, action_frames=[3890]))
    records[-1] = replace(records[-1], frame=3900, seen=4, sent_at_once=4, actions=4)
    commands = [move(30), move(1930), move(2030)]
    assert compare_replay(records, commands, quit_frame=3900)[1]
    assert compare_replay(records, [move(30), move(40), move(2030)], quit_frame=3900)[0]


def test_a_charge_alone_cannot_excuse_an_unlogged_group_of_orders():
    records = game_events(1, budget.REVISION)
    for index in (1, 2):
        records[index] = replace(records[index], frame=900, seen=4, sent_at_once=4)
    records[1] = replace(records[1], part=True, action_frames=[855])
    assert compare_replay(records, [move(25)], quit_frame=900)[0]
    records.extend(
        [
            make("control_gesture", 855, 3, given=2),
            make("control_gesture", 856, 3, given=-1),
        ]
    )
    assert compare_replay(records, [move(25)], quit_frame=900)[1]
    records[1] = replace(records[1], action_frames=[840])
    assert compare_replay(records, [move(25)], quit_frame=900)[0]


@pytest.mark.parametrize("outcome", ["withdrawn", "held", "failed"])
@pytest.mark.parametrize("missing", [1, 2, 3, 4])
def test_unsent_settings_neither_hide_a_silent_loss_nor_disprove_late_sends(outcome, missing):
    late = [] if missing == 4 else [2090] * missing
    records = two_minutes([1, len(late)], [[5], late])
    unsent = {outcome: 4}
    if outcome == "failed":
        unsent["sent_later"] = 4
    records[1] = replace(records[1], seen=5, **unsent)
    records[3] = replace(records[3], frame=2100, part=True, seen=missing, sent_at_once=missing)
    records[-1] = replace(
        records[-1],
        frame=2100,
        seen=5 + missing,
        sent_at_once=1 + missing,
        by_topic={"52": 1, "53": 1, "62": 1, "76": 1, "42": 1 + missing},
        **unsent,
    )
    assert budget.governor_events(records)[3]["ok"]
    errors, notes = compare_replay(records, [move(30)], quit_frame=2100)
    assert bool(errors) == (missing == 4)
    assert bool(notes) == (missing < 4)


def test_ambiguous_settings_need_a_late_finish_without_delivered_settings():
    records = game_events(1, budget.REVISION)
    for index in (1, 2):
        records[index] = replace(records[index], frame=900, seen=6, sent_at_once=5, withdrawn=1)
    records[1] = replace(records[1], part=True)
    records[2] = replace(records[2], by_topic={"52": 2, "53": 1, "62": 1, "76": 1, "42": 1})
    finish = {"t": "finished", "f": 855, "team": 3, "u": 5}
    assert compare_replay(records, [move(25)], quit_frame=900, state=[finish])[1]
    for wrong in ({"f": 840}, {"f": 901}, {"team": 4}):
        assert compare_replay(records, [move(25)], quit_frame=900, state=[finish | wrong])[0]
    delivered = move(860) | {"cmd_id": 45}
    assert compare_replay(records, [delivered], quit_frame=900, state=[finish])[0]


def test_upkeep_turret_fight_explains_a_late_missing_fight_only_inside_the_window():
    records = game_events(1, budget.REVISION)
    for index in (1, 2):
        records[index] = replace(records[index], frame=900, seen=2, sent_at_once=2)
    records[1] = replace(records[1], part=True)
    records[2] = replace(records[2], by_topic={"42": 1, "44": 1})
    finish = {"t": "finished", "f": 890, "team": 3, "u": 5}
    # A missing FIGHT with a unit finished in the delivery window is noted, not an error.
    assert compare_replay(records, [move(25)], quit_frame=900, state=[finish])[1]
    # Without a late finish, or with a finish outside the window or another team, it still fails.
    assert compare_replay(records, [move(25)], quit_frame=900)[0]
    for wrong in ({"f": 840}, {"f": 901}, {"team": 4}):
        assert compare_replay(records, [move(25)], quit_frame=900, state=[finish | wrong])[0]
    # If that unit's FIGHT already reached the replay, an unrelated missing command still fails.
    delivered_fight = move(895) | {"cmd_id": 16}
    assert compare_replay(records, [delivered_fight], quit_frame=900, state=[finish])[0]


def test_unified_decision_orders_count_in_forced_shutdown_window():
    records = game_events(1, budget.REVISION)
    for index in (1, 2):
        records[index] = replace(records[index], frame=900, seen=4, sent_at_once=4)
    records[1] = replace(records[1], part=True, action_frames=[855])
    assert compare_replay(records, [move(25)], quit_frame=900)[0]
    records.append(make("unified_decision", 855, 3, given=2))
    assert compare_replay(records, [move(25)], quit_frame=900)[1]


def test_an_unrelated_governor_error_preserves_the_replay_diagnostic():
    records = game_events(2, budget.REVISION)
    records[-1] = replace(records[-1], not_governed=1)
    governor = budget.governor_events(records)
    assert not governor[3]["ok"]
    errors, _ = budget.check_replay(governor, [{}, move(30)], {}, quit_frame=1800)
    assert errors == ["governor of team 3: 2 commands sent, the replay has 1"]
    records[-1] = replace(records[-1], failed=True)
    assert compare_replay(records, [move(30)]) == ([], [])


def test_only_a_whole_set_of_initial_settings_explains_a_gap_without_late_actions():
    records = game_events(1, budget.REVISION)
    for index in (1, 2):
        records[index] = replace(records[index], frame=900, seen=5, sent_at_once=5)
    records[1] = replace(records[1], part=True)
    records[2] = replace(records[2], by_topic={"52": 1, "53": 1, "62": 1, "76": 1, "42": 1})
    assert compare_replay(records, [move(25)], quit_frame=900)[1]
    assert compare_replay(records, [move(25), move(35)], quit_frame=900)[0]
    assert compare_replay(records, [move(25) | {"cmd_id": 50}], quit_frame=900)[0]


@pytest.mark.parametrize(
    "governor",
    [
        {"mode": "off", "revision": budget.REVISION},
        {"mode": "defer", "revision": budget.REVISION},
        {"mode": "defer", "revision": budget.LEGACY_REVISION, "total": {}},
    ],
    ids=["switched off", "no total", "earlier budget"],
)
def test_a_governor_without_a_like_count_is_not_compared_with_the_replay(governor):
    assert budget.check_replay({3: governor}, [move(100)], {}, quit_frame=None) == ([], [])
