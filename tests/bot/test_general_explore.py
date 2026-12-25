import argparse
import base64
import json
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from reason8.army import general, general_explore
from reason8.bot import check, events, general_inputs, live_state, policy_inputs
from reason8.bot import general_explore as explored

SEED = 11
TEAM = 3
#: The first explored and the first control block of the team's game.
EXPLORED, CONTROL = (
    next(
        index
        for index in range(8)
        if general_explore.draw_block(SEED, TEAM, index).control is control
    )
    for control in (False, True)
)


def moment_of(block: int) -> int:
    return general_explore.FIRST_FRAME + block * general_explore.BLOCK_FRAMES + 900


def started(**fields) -> events.Event:
    return events.make(
        "general_explore",
        team=TEAM,
        **{
            "mode": "blocks",
            "seed": SEED,
            "strengths": list(general_explore.STRENGTHS),
            "block_frames": general_explore.BLOCK_FRAMES,
            "first_frame": general_explore.FIRST_FRAME,
            "end_frame": general_explore.END_FRAME,
            **fields,
        },
    )


def inputs(moment: int) -> tuple[events.Event, np.ndarray]:
    grid = np.zeros((len(general.CHANNELS), general.CELLS), np.float16)
    grid[general.CHANNELS.index("on_map")] = 1
    grid[general.CHANNELS.index("front")] = np.linspace(0, 1, general.CELLS)
    logged = base64.b64encode(grid.tobytes()).decode()
    return events.make("general_inputs", team=TEAM, moment=moment, grid=logged), grid


def decision(block: int) -> events.Event:
    """What the library logs of a raider and a scout at a decision in `block`."""
    moment = moment_of(block)
    drawn = general_explore.draw_block(SEED, TEAM, block)
    plan = np.arange(1, general.CELLS + 1) / np.arange(1, general.CELLS + 1).sum()
    raider = {"class": "raider", "acted": plan.tolist()}
    if not drawn.control:
        maps = general_explore.shift_maps(inputs(moment)[1])
        shifted = general_explore.shifted_shares(plan, maps, drawn.draw)
        raider |= {"acted": shifted.tolist(), "planned": plan.tolist()}
    return events.make(
        "general_decision",
        team=TEAM,
        moment=moment,
        explore_block=block,
        explore_control=drawn.control,
        explore_draw=list(drawn.draw),
        classes=[raider, {"class": "scout", "acted": plan.tolist()}],
    )


def game(*decisions: events.Event) -> list[events.Event]:
    return [started(), *decisions, *(inputs(line.moment)[0] for line in decisions)]


def errors_of(lines: list[events.Event]) -> list[str]:
    return explored.errors(explored.compare_game({TEAM: lines}))


def test_a_game_that_follows_its_seed_passes():
    before = events.make(
        "general_decision", team=TEAM, moment=900, classes=[{"class": "raider", "acted": []}]
    )
    lines = game(before, decision(EXPLORED), decision(CONTROL))
    report = explored.compare_team(lines, TEAM)
    assert (report["decisions"], report["explored"], report["control"]) == (3, 1, 1)
    assert report["plans_compared"] == 1
    assert report["worst_share"] < 1e-9
    assert errors_of(lines) == []


def test_a_game_without_exploration_has_no_report():
    plain = events.make("general_decision", team=TEAM, moment=900, classes=[])
    assert explored.compare_game({TEAM: [plain]}) == {}


def with_raider(**fields) -> Callable[[events.Event], events.Event]:
    def changed(line: events.Event) -> events.Event:
        raider, scout = line.classes
        return replace(line, classes=[raider | fields, scout])

    return changed


def with_classes(classes) -> Callable[[events.Event], events.Event]:
    return lambda line: replace(line, classes=classes)


def with_moved_share(line: events.Event) -> events.Event:
    line.classes[0]["acted"][0] += 2 * explored.TOLERANCE
    return line


def with_shifted_scout(line: events.Event) -> events.Event:
    line.classes[1]["planned"] = line.classes[1]["acted"]
    return line


def without_acted(line: events.Event) -> events.Event:
    del line.classes[0]["acted"]
    return line


def with_kept_raider(line: events.Event) -> events.Event:
    del line.classes[0]["planned"]
    return line


@pytest.mark.parametrize(
    ("block", "spoil", "problem"),
    [
        (EXPLORED, with_moved_share, "from the reference's"),
        (EXPLORED, with_shifted_scout, "'scout'"),
        (EXPLORED, with_kept_raider, "not of ['raider']"),
        (EXPLORED, with_raider(planned=[0.0] * general.CELLS), "from the reference's"),
        (EXPLORED, with_raider(planned=[1.0]), "not a number per cell"),
        (EXPLORED, with_raider(acted=[None] * general.CELLS), "not a number per cell"),
        (EXPLORED, without_acted, "not a number per cell"),
        (EXPLORED, with_classes(5), "not a list of objects"),
        (EXPLORED, with_classes([5]), "not a list of objects"),
        (EXPLORED, with_classes([{"planned": []}]), "not a list of objects"),
        (CONTROL, with_classes([{"class": []}]), "not a list of objects"),
        (EXPLORED, partial(replace, explore_draw=[0.0] * 5), "from the one the seed gives"),
        (EXPLORED, partial(replace, explore_control=True), "the seed gives block"),
        (CONTROL, partial(replace, explore_block=7 - CONTROL), "the seed gives block"),
        (CONTROL, with_shifted_scout, "not of []"),
        (CONTROL, partial(replace, moment=900), "outside the blocks"),
    ],
)
def test_what_differs_from_the_reference_is_an_error(block, spoil, problem):
    (error,) = errors_of(game(spoil(decision(block))))
    assert problem in error
    assert f"team {TEAM}" in error


@pytest.mark.parametrize("block", [EXPLORED, CONTROL])
@pytest.mark.parametrize(
    "draw",
    [None, [], [0.0], 0.0, [0.0] * 4, [0.0] * 6, [0, 0, None, 0, 0], [0, 0, float("nan"), 0, 0]],
)
def test_a_draw_that_is_not_five_numbers_is_an_error(block, draw):
    (error,) = errors_of(game(replace(decision(block), explore_draw=draw)))
    assert "not five numbers" in error


@pytest.mark.parametrize("block", [EXPLORED, CONTROL])
def test_a_team_that_logs_its_inputs_needs_them_at_every_decision_of_a_block(block):
    models = events.make("general_models", team=TEAM, log_inputs=True)
    (error,) = errors_of([models, started(), decision(block)])
    assert "no inputs" in error
    # inputs of another decision show that the team logs them
    (error,) = errors_of([started(), decision(block), inputs(900)[0]])
    assert "no inputs" in error


@pytest.mark.parametrize("bad_grid", ["AAAA", 123, ["AAAA"]])
def test_inputs_cut_short_or_not_text_are_an_error(bad_grid):
    line = decision(EXPLORED)
    grid = events.make("general_inputs", team=TEAM, moment=line.moment, grid=bad_grid)
    (error,) = errors_of([started(), line, grid])
    assert "not a whole grid" in error


def test_without_logged_inputs_only_the_draws_are_compared():
    models = events.make("general_models", team=TEAM, log_inputs=False)
    lines = [models, started(), decision(EXPLORED), decision(CONTROL)]
    report = explored.compare_team(lines, TEAM)
    assert (report["plans_compared"], report["plans_without_inputs"]) == (0, 1)
    assert errors_of(lines) == []
    (error,) = errors_of([models, started(), replace(decision(EXPLORED), explore_draw=[1.0] * 5)])
    assert "from the one the seed gives" in error


@pytest.mark.parametrize(
    ("starts", "problem"),
    [
        ([], "0 general_explore lines"),
        ([started(), started()], "2 general_explore lines"),
        ([started(mode="other")], "mode 'other' is unknown"),
        ([started(block_frames=3600)], "unknown"),
        ([started(seed=None)], "the seed is None"),
        ([started(seed=True)], "the seed is True"),
        ([started(seed=-1)], "the seed is -1"),
        ([started(seed=1 << 32)], f"the seed is {1 << 32}"),
        ([started(seed=[SEED])], "the seed is [11]"),
        ([started(seed={"value": SEED})], "the seed is {'value': 11}"),
        ([started(strengths=[1.0, None, 1.0, 1.0, 1.0])], "not five numbers"),
        ([started(strengths=[0.0, 0.0, 0.0, 0.0, 0.0])], "not positive shifts"),
        ([started(strengths=[-1.0, 1.0, 1.0, 1.0, 1.0])], "not positive shifts"),
    ],
)
def test_a_start_line_the_check_cannot_use_is_an_error(starts, problem):
    (error,) = errors_of([*starts, decision(EXPLORED)])
    assert problem in error


@pytest.fixture
def checked(monkeypatch, tmp_path, capsys):
    """`check.run` on a game's records, its replay and engine log in order."""
    replay = SimpleNamespace(ais=[{"teamId": TEAM, "shortName": "Reason8"}], meta={})
    monkeypatch.setattr(check, "parse_replay", lambda *_: ({}, None))
    monkeypatch.setattr(check, "Replay", lambda _: replay)
    monkeypatch.setattr(check, "check_replay", lambda *_, **__: [{"matches": True}])
    monkeypatch.setattr(check, "check_loading", lambda *_: {"errors": []})
    parser = argparse.ArgumentParser()
    check.add_arguments(parser)
    required = ["game.sdfz", "--infolog", "infolog.txt", "--parser", "parser"]

    def run(lines: list[events.Event], *arguments: str) -> tuple[int, dict]:
        records = events.GameEvents("events", [tmp_path / "events.jsonl"], lines)
        monkeypatch.setattr(events, "load", lambda *_, **__: records)
        code = check.run(parser.parse_args([*required, *arguments]))
        return code, json.loads(capsys.readouterr().out)["log"]

    return run


def test_the_check_of_a_game_compares_what_it_explored(checked):
    code, log = checked(game(decision(EXPLORED), decision(CONTROL)))
    assert (code, log["errors"]) == (0, [])
    assert log["general_explore_by_team"][str(TEAM)]["plans_compared"] == 1

    code, log = checked(game(with_moved_share(decision(EXPLORED))))
    assert code == 1
    assert "from the reference's" in log["errors"][0]


def without_block(line: events.Event) -> events.Event:
    return replace(line, explore_block=None, explore_control=None, explore_draw=None)


@pytest.mark.parametrize(
    "line",
    [decision(EXPLORED), decision(CONTROL), without_block(decision(EXPLORED))],
    ids=["explored", "control", "only a shifted plan"],
)
def test_the_check_fails_decisions_that_explore_in_a_game_without_a_start_line(checked, line):
    code, log = checked([line])
    assert code == 1
    assert "0 general_explore lines" in log["errors"][0]


@pytest.mark.parametrize("kind", ["general_decision", "general_inputs"])
@pytest.mark.parametrize("moment", [None, True, 1.5, "900", [900], -1, 2**31])
@pytest.mark.parametrize("with_state", [False, True])
def test_the_check_reports_a_record_without_a_moment(
    checked, monkeypatch, kind, moment, with_state
):
    compared = []

    def compare_state(lines_by_team, *_, **__):
        compared.extend(
            line.moment
            for line in lines_by_team[TEAM]
            if line.kind in ("general_decision", "general_inputs")
        )
        return {}

    monkeypatch.setattr(general_inputs, "compare_game", compare_state)
    monkeypatch.setattr(policy_inputs, "compare_game", lambda *_, **__: {})
    monkeypatch.setattr(live_state, "compare", lambda *_: {})
    whole = game(decision(EXPLORED), decision(CONTROL))
    spoiled = next(index for index, line in enumerate(whole) if line.kind == kind)
    lines = [*whole[:spoiled], replace(whole[spoiled], moment=moment), *whole[spoiled + 1 :]]

    state = ["--state", "state.jsonl", "--inputs", "none.json"] if with_state else []
    code, log = checked(lines, *state)
    assert code == 1
    assert log["errors"][0] == (
        f"army general of team {TEAM}: 1 records without a frame as their moment, "
        f"the first: {kind} with {moment!r}"
    )
    # the other records are still compared
    readable = [line.moment for index, line in enumerate(whole) if index not in (0, spoiled)]
    assert compared == (readable if with_state else [])
    assert log["general_explore_by_team"][str(TEAM)]["decisions"] == 2 - (
        kind == "general_decision"
    )


def test_the_check_leaves_a_game_without_exploration_alone(checked):
    plain = events.make("general_decision", team=TEAM, moment=30000, classes=[])
    code, log = checked([plain])
    assert (code, log["errors"]) == (0, [])
    assert "general_explore_by_team" not in log


def test_the_check_fails_teams_with_different_seeds(checked):
    code, log = checked([started(), replace(started(), team=TEAM + 1)])
    assert (code, log["errors"]) == (0, [])
    code, log = checked([started(), replace(started(seed=SEED + 1), team=TEAM + 1)])
    assert code == 1
    (error,) = log["errors"]
    assert "one seed" in error
    assert str({TEAM: SEED, TEAM + 1: SEED + 1}) in error


def test_the_check_fails_teams_with_different_strengths(checked):
    other = list(general_explore.STRENGTHS)
    other[0] += 0.5
    code, log = checked([started(), replace(started(strengths=other), team=TEAM + 1)])
    assert code == 1
    (error,) = log["errors"]
    assert "one set of strengths" in error


def test_the_check_fails_a_general_started_with_blocks_that_logged_no_explore_line(checked):
    start = events.make("start", team=TEAM, options={"general_explore": "blocks"})
    models = events.make("general_models", team=TEAM, log_inputs=False)
    code, log = checked([start, models])
    assert code == 1
    assert any("0 general_explore lines" in error for error in log["errors"])

    # without the army general running, the option is unused and does not fail
    _, log = checked([start])
    assert "general_explore_by_team" not in log
    assert not any("general_explore" in error for error in log["errors"])


def test_an_unknown_option_value_fails_the_check():
    notice = events.make(
        "notice", team=TEAM, code="general_explore_unknown", text="unknown value of general_explore"
    )
    checked = check.check_events(events.GameEvents("events", [], [notice]))
    assert checked["errors"] == [f"army of team {TEAM}: unknown value of general_explore"]
