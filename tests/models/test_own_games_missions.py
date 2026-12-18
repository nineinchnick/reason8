"""Tests for reading missions from the bot's event lines
(`reason8.army.own_games.missions`)."""

import re

import polars as pl
import pytest

from reason8.army.own_games import missions
from reason8.army.own_games.missions import SIDE, Layout


def cell(column: int, row: int) -> int:
    return row * SIDE + column


def decision(frame: int, orders: list[tuple[int, int]], **fields) -> dict:
    return {"kind": "general_decision", "frame": frame, "team": 3, "orders": orders, **fields}


#: Team 3 starts in the high half of x: its grid's columns are flipped.
STARTS = {3: (9000.0, 500.0)}


def test_the_approximate_target_is_the_cell_most_units_are_sent_to_until_it_moves_away():
    lines = [
        decision(100, [(1, cell(2, 2)), (2, cell(2, 2)), (3, cell(5, 5))]),
        # within a cell of the target: the same mission, and the units count as sent there
        decision(200, [(4, cell(3, 3)), (5, cell(3, 3))]),
        decision(250, []),
        # two cells away: a new mission
        decision(300, [(6, cell(4, 4))]),
    ]
    found = missions.approximate_missions(
        lines, map_x=10240, map_z=10240, starts=STARTS, last_frame=900
    )
    rows = found.missions.select("mission", "start_frame", "end_frame", "target_cell").rows()
    assert rows == [(0, 100, 300, cell(2, 2)), (1, 300, 900, cell(4, 4))]
    sent = found.units.filter(pl.col("mission") == 0)["unit_id"].to_list()
    assert sent == [1, 2, 4, 5]
    assert found.source == "approximate"
    assert set(found.missions["status"]) == {"approximate"}


def test_cells_are_placed_on_the_map_flipped_for_a_start_in_the_high_half():
    # a start at high x flips the columns: grid column 0 is the map's last column
    layout = Layout.of(10240, 10240, start_x=9000, start_z=500)
    assert layout.centre(cell(0, 0)) == (9.5 * 1024, 0.5 * 1024)
    assert layout.centre(cell(9, 1)) == (0.5 * 1024, 1.5 * 1024)


def test_the_most_sent_cell_breaks_ties_by_the_lowest_cell():
    assert missions.most_sent_cell([(1, 7), (2, 5)]) == 5
    assert missions.most_sent_cell([]) is None


TARGET = cell(2, 2)
#: The model's three most likely targets at least 1,500 map units apart, in its order; the
#: player draws the second.
CANDIDATES = [
    {"cell": cell(8, 8), "x": 8704.0, "z": 8704.0, "p": 0.5},
    {"cell": TARGET, "x": 2560.0, "z": 2560.0, "p": 0.3},
    {"cell": cell(0, 9), "x": 512.0, "z": 9728.0, "p": 0.2},
]
HELD_AFTER_CONTACT = missions.HOLD_AFTER_CONTACT_SECONDS * 30
HOLD_LIMIT = missions.HOLD_LIMIT_SECONDS * 30


def models(option="draw", team=3):
    return {"kind": "general_models", "frame": 0, "team": team, "missions": option}


def logged(frame, orders=(), *, change=False, **fields):
    """A decision of the rebuilt general with ``draw``: its main target, not changed unless
    `change`, and no open mission unless `fields` say so."""
    return decision(
        frame,
        list(orders),
        moment=frame - 5,
        main_target={"cell": TARGET, "x": 2560.0, "z": 2560.0},
        target_change=change,
        reorder_p=0.4,
        **{"mission": None, "target_held": False, **fields},
    )


def drawn(frame, mission, **fields):
    return logged(
        frame,
        [(1, TARGET), (2, cell(8, 8))],
        change=True,
        candidates=CANDIDATES,
        first_choice=0,
        drawn=1,
        draw_p=1 / 3,
        mission=mission,
        target_held=True,
        **fields,
    )


def released(mission, draw_frame, contact=None, *, team=3, **fields):
    """The release of a hold as the plan ends it: 30 s after its contact, or 150 s after
    the draw without one."""
    frame = draw_frame + HOLD_LIMIT if contact is None else contact + HELD_AFTER_CONTACT
    return {
        "kind": "general_mission",
        "frame": frame,
        "team": team,
        "mission": mission,
        "reason": "limit" if contact is None else "contact",
        "contact_frame": contact,
        "released_frame": frame,
        **fields,
    }


#: A team with ``draw``: a mission drawn at 100 that meets the enemy at 340 and is released
#: 30 s later, kept by the model after the release and left at 1400.
GAME = [
    models(),
    drawn(100, 0),
    # held: the model's own choice lies elsewhere but the target stays
    logged(200, [(3, TARGET)], change=True, mission=0, target_held=True),
    released(0, 100, contact=340),
    # released, the model keeps its target: the mission goes on
    logged(1300, [(4, TARGET)], mission=0),
    logged(1400, [(5, cell(8, 8))], change=True),
]


def test_a_logged_mission_runs_from_the_draw_past_its_release_to_the_next_target_change():
    found = missions.logged_missions(GAME, last_frame=9000)
    row = found.missions.row(0, named=True)
    assert found.missions.height == 1
    assert (row["mission"], row["start_frame"], row["end_frame"]) == (0, 100, 1400)
    assert (row["status"], row["source"]) == ("complete", "logged")
    assert (row["target_cell"], row["target_x"], row["target_z"]) == (TARGET, 2560.0, 2560.0)
    assert (row["drawn"], row["first_choice"]) == (1, 0)
    assert (row["reason"], row["logged_contact_frame"], row["released_frame"]) == (
        "contact",
        340,
        340 + HELD_AFTER_CONTACT,
    )
    assert row["draw_p"] == pytest.approx(1 / 3)
    assert [candidate["p"] for candidate in row["candidates"]] == [0.5, 0.3, 0.2]
    # the unit sent to another cell by the drawing decision is not sent to the target, nor
    # the one the decision that ends the mission sends
    assert found.units["unit_id"].to_list() == [1, 3, 4]


@pytest.mark.parametrize(
    ("contact", "end"),
    [(None, 100 + HOLD_LIMIT), (None, 300), (340, 340 + HELD_AFTER_CONTACT), (340, 400)],
)
def test_a_mission_the_game_ends_in_is_not_complete(contact, end):
    """The game may end at the hold's end or before it, with contact or without."""
    ended = [
        *GAME[:3],
        released(0, 100, contact, reason="game_end", released_frame=end, frame=end),
    ]
    found = missions.logged_missions(ended, last_frame=end)
    assert found.missions.select("end_frame", "status", "reason").rows() == [
        (end, "game_end", "game_end")
    ]


#: The summaries the library's other parts log when they are released after the general.
SUMMARIES = ("general_retreats", "control_totals", "decision_times", "governor_total")


def test_a_game_that_ends_with_a_mission_open_may_log_the_summaries_after_it():
    ended = [
        *GAME[:3],
        released(0, 100, reason="game_end", released_frame=300, frame=300),
        *({"kind": kind, "frame": 301, "team": 3} for kind in [*SUMMARIES, "a_later_summary"]),
    ]
    found = missions.logged_missions(ended, last_frame=301)
    assert found.missions.select("end_frame", "status").rows() == [(301, "game_end")]


def test_a_draw_in_the_game_s_last_frame_holds():
    ended = [GAME[0], drawn(100, 0), released(0, 100, reason="game_end", released_frame=100)]
    found = missions.logged_missions(ended, last_frame=100)
    assert found.missions.select("start_frame", "status").rows() == [(100, "game_end")]


def test_a_decision_in_the_release_s_frame_is_released_and_may_end_the_mission():
    release = 340 + HELD_AFTER_CONTACT
    lines = [*GAME[:4], logged(release, [(4, cell(8, 8))], change=True)]
    found = missions.logged_missions(lines, last_frame=9000)
    assert found.missions.select("end_frame", "status").rows() == [(release, "complete")]


def test_equal_chances_list_the_lower_cell_first_and_a_chance_may_be_0():
    tied = [
        {**CANDIDATES[1], "p": 0.4},
        {**CANDIDATES[0], "p": 0.4},
        {**CANDIDATES[2], "p": 0.0},
    ]
    assert tied[0]["cell"] < tied[1]["cell"]
    lines = [dict(line) for line in GAME]
    lines[1] = {**lines[1], "candidates": tied, "drawn": 0}
    found = missions.logged_missions(lines, last_frame=9000)
    assert found.missions["drawn"].to_list() == [0]
    lines[1]["candidates"] = [tied[1], tied[0], tied[2]]
    with pytest.raises(ValueError, match="not in the model's order"):
        missions.logged_missions(lines, last_frame=9000)


def test_the_governor_s_held_count_is_not_the_target_held():
    lines = [{**line, "held": 2} if line["kind"] == "general_decision" else line for line in GAME]
    found = missions.logged_missions(lines, last_frame=9000)
    assert found.missions["status"].to_list() == ["complete"]


@pytest.mark.parametrize(("gap", "status"), [(899, "inside_tail"), (900, "game_end")])
def test_a_draw_waits_at_least_the_tail_after_the_mission_before(gap, status):
    assert missions.TAIL_SECONDS * 30 == 900
    again = 1400 + gap
    lines = [*GAME, drawn(again, 1), released(1, again)]
    found = missions.logged_missions(lines, last_frame=9000)
    assert found.missions.select("mission", "status").rows() == [(0, "complete"), (1, status)]


def test_each_team_has_its_own_missions_and_a_team_with_off_none():
    other = [
        models(team=4),
        drawn(150, 0, team=4),
        released(0, 150, team=4),
        logged(150 + HOLD_LIMIT + 10, change=True, team=4),
    ]
    lobby = [
        models("off", team=5),
        decision(100, [], team=5, moment=95, main_target=None, target_change=False, reorder_p=0.1),
    ]
    found = missions.logged_missions([*GAME, *other, *lobby], last_frame=9000)
    assert found.missions.select("team", "mission", "end_frame", "status").rows() == [
        (3, 0, 1400, "complete"),
        (4, 0, 150 + HOLD_LIMIT + 10, "complete"),
    ]


#: A field `edited` leaves out.
LEFT_OUT = object()


def edited(index, **fields):
    """`GAME` with the line at `index` changed: a field `LEFT_OUT` is removed."""

    def edit(lines):
        line = {**lines[index], **fields}
        lines[index] = {key: value for key, value in line.items() if value is not LEFT_OUT}
        return lines

    return edit


def added(index, line):
    def add(lines):
        lines.insert(index, line)
        return lines

    return add


def unordered(lines):
    lines[1] = {**lines[1], "candidates": [CANDIDATES[1], CANDIDATES[0], CANDIDATES[2]]}
    return lines


def close(lines):
    near = {**CANDIDATES[2], "x": 2560.0, "z": 3560.0}
    lines[1] = {**lines[1], "candidates": [*CANDIDATES[:2], near]}
    return lines


#: One wrong game per rule of the contract, and the part of the error that names it.
BROKEN = {
    "no general_models": (lambda lines: lines[1:], "team 3: 0 general_models lines"),
    "an option of no value": (edited(0, missions="on"), "general_models logs missions 'on'"),
    "a hold with off": (edited(0, missions="off"), "with missions 'off'"),
    "no moment": (edited(2, moment=LEFT_OUT), "decision at frame 200: moment None"),
    "a target without a place": (edited(2, main_target={"cell": 1}), "main_target"),
    "a change without a target": (
        edited(2, main_target=None),
        "target_change True with main_target None",
    ),
    "a chance above 1": (edited(2, reorder_p=1.5), "reorder_p 1.5 is no chance"),
    "no target_held with draw": (edited(2, target_held=LEFT_OUT), "logs no target_held"),
    "a draw without its chance": (edited(1, draw_p=LEFT_OUT), "logs only candidates, first_choice"),
    "a first mission not 0": (edited(1, mission=1), "not the team's next mission id, 0"),
    "two candidates": (edited(1, candidates=CANDIDATES[:2]), "drawn among 2 candidates"),
    "a negative chance": (
        edited(1, candidates=[*CANDIDATES[:2], {**CANDIDATES[2], "p": -0.1}]),
        "chance is outside 0 to 1",
    ),
    "candidates out of order": (unordered, "not in the model's order"),
    "candidates close together": (close, "are close"),
    "a drawn index of no candidate": (edited(1, drawn=3), "drawn 3 is no candidate's index"),
    "a certain draw": (edited(1, draw_p=1.0), "draw_p 1.0 is not the even chance"),
    "a target other than the drawn": (
        edited(1, main_target={"cell": cell(8, 8), "x": 8704.0, "z": 8704.0}),
        "is not the drawn candidate",
    ),
    "no release": (lambda lines: lines[:3] + lines[4:], "no general_mission releases it"),
    "two releases": (added(4, released(0, 100, contact=340)), "a second general_mission"),
    "a release of no draw": (added(4, released(5, 100)), "mission 5 has no draw"),
    "a release of another team's mission": (
        added(4, released(0, 100, contact=340, team=4)),
        "team 4: general_mission of mission 0 has no draw",
    ),
    "a release without contact_frame": (
        edited(3, contact_frame=LEFT_OUT),
        "contact_frame None",
    ),
    "a release of no reason": (edited(3, reason="timeout"), "reason 'timeout'"),
    "a release written early": (edited(3, frame=1000), "written before its released_frame"),
    "contact before the draw": (
        edited(3, contact_frame=50, released_frame=50 + HELD_AFTER_CONTACT),
        "are not in order after the draw",
    ),
    "a release later than its contact's": (
        edited(3, released_frame=1250, frame=1250),
        "released at 1250 for contact",
    ),
    "a limit with contact": (edited(3, reason="limit"), "for limit with contact_frame 340"),
    "a draw while a mission is open": (
        edited(2, candidates=CANDIDATES, first_choice=0, drawn=1, draw_p=1 / 3),
        "draws while mission 0 is open",
    ),
    "no mission while held": (edited(2, mission=None), "mission None, not the open 0"),
    "not held before the release": (
        edited(2, target_held=False),
        "target_held False while the target is held",
    ),
    "held after the release": (
        edited(4, target_held=True),
        "target_held True while the target is released",
    ),
    "a mission after its end": (edited(5, mission=0), "mission 0, not the open None"),
    "a decision after the game's end": (
        edited(3, reason="game_end", released_frame=1200, frame=1200),
        "decides after the game_end release",
    ),
    "a game_end release before the team's last line": (
        lambda lines: [
            *lines[:3],
            {
                **lines[3],
                "reason": "game_end",
                "contact_frame": None,
                "released_frame": 300,
                "frame": 300,
            },
            {"kind": "general_inputs", "frame": 360, "team": 3, "moment": 355},
        ],
        "released for game_end at frame 300, but logs general_inputs at frame 360",
    ),
    "a game_end past the hold's end": (
        edited(3, reason="game_end", released_frame=1250, frame=1250),
        "released at 1250 for game_end",
    ),
    "contact after the limit": (
        edited(
            3,
            contact_frame=100 + HOLD_LIMIT + 1,
            released_frame=100 + HOLD_LIMIT + 901,
            frame=100 + HOLD_LIMIT + 901,
        ),
        "within its limit 4600",
    ),
    "no main_target": (edited(4, main_target=LEFT_OUT), "logs no main_target"),
    "a first choice other than the first": (
        edited(1, first_choice=2),
        "first_choice 2 is not the first",
    ),
    "candidates of one cell": (
        edited(1, candidates=[*CANDIDATES[:2], {**CANDIDATES[2], "cell": CANDIDATES[0]["cell"]}]),
        "are not distinct cells of the grid",
    ),
    "a candidate off the grid": (
        edited(1, candidates=[*CANDIDATES[:2], {**CANDIDATES[2], "cell": SIDE * SIDE}]),
        "are not distinct cells of the grid",
    ),
    "a held target that moves": (
        edited(2, main_target={"cell": cell(8, 8), "x": 8704.0, "z": 8704.0}),
        "moves while the target is held",
    ),
    "a target change that does not draw": (
        added(1, logged(50, change=True)),
        "changes target with no mission open and does not draw",
    ),
    "a mission id of no integer": (edited(2, mission=0.0), "mission 0.0, not the open 0"),
}


@pytest.mark.parametrize("name", BROKEN)
def test_a_game_that_breaks_the_logging_contract_is_refused(name):
    edit, message = BROKEN[name]
    lines = edit([dict(line) for line in GAME])
    with pytest.raises(ValueError, match=re.escape(message)):
        missions.logged_missions(lines, last_frame=9000)


def test_each_reader_refuses_the_other_readers_games():
    present = [decision(100, [(1, cell(2, 2))])]
    with pytest.raises(ValueError, match="target_change"):
        missions.logged_missions(present, last_frame=900)
    rebuilt = GAME
    with pytest.raises(ValueError, match="logged_missions"):
        missions.approximate_missions(
            rebuilt, map_x=10240, map_z=10240, starts=STARTS, last_frame=900
        )
