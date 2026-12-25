"""The check of a general's pushes, on games made with the fixture's own network."""

import argparse
import base64
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from reason8.army import focus, general
from reason8.bot import check, events
from reason8.bot import general_focus as focused
from tests.army.test_focus import FIXTURE, NAMES, games

TEAM = 3
CLASSES = ("raider", "assault")
EVEN = [1 / general.CELLS] * general.CELLS


def models(network: focus.Bundled, **fields) -> events.Event:
    return events.make(
        "general_models",
        team=TEAM,
        **{
            "manifest_sha256": network.manifest_sha256,
            "focus_sha256": network.sha256,
            "focus_cut": network.cut,
            "log_inputs": True,
            **fields,
        },
    )


def grid_of(tick: np.ndarray, on_map: np.ndarray) -> np.ndarray:
    grid = np.zeros((len(general.CHANNELS), general.CELLS), np.float16)
    grid[[general.CHANNELS.index(name) for name in NAMES]] = tick.reshape(len(NAMES), -1)
    grid[general.CHANNELS.index("on_map")] = on_map
    return grid


def play(network: focus.Bundled) -> list[events.Event]:
    """What the library logs of the fixture's first game, with a decision between every
    two ticks."""
    played = games()[0]
    lines = [models(network)]
    plan = played.on_map / played.on_map.sum()
    last = focus.NO_PUSH
    for number, tick in enumerate(played.inputs):
        moment = 900 * (number + 1)
        grid = grid_of(tick, played.on_map)
        answer = network.answer(grid.astype(np.float32), last)
        target = answer.likeliest if answer.chance >= network.cut else focus.NO_PUSH
        classes = [
            {"class": name, "acted": plan.tolist()}
            if target == focus.NO_PUSH
            else {
                "class": name,
                "acted": pushed(plan, answer.shifts[index]),
                "unpushed": plan.tolist(),
            }
            for index, name in enumerate(CLASSES)
        ]
        lines += [
            events.make(
                "general_decision",
                team=TEAM,
                moment=moment,
                tick=True,
                focus_last=last,
                focus_chance=answer.chance,
                focus_target=target,
                classes=classes,
            ),
            events.make(
                "general_decision",
                team=TEAM,
                moment=moment + 300,
                tick=False,
                focus_target=target,
                classes=classes,
            ),
            events.make(
                "general_inputs",
                team=TEAM,
                moment=moment,
                grid=base64.b64encode(grid.tobytes()).decode(),
            ),
        ]
        last = target
    return lines


def pushed(plan: np.ndarray, shifts: np.ndarray) -> list[float]:
    moved = plan * np.exp(shifts)
    return (moved / moved.sum()).tolist()


@pytest.fixture(scope="module")
def network() -> focus.Bundled:
    return focus.Bundled(FIXTURE)


@pytest.fixture
def lines(network) -> list[events.Event]:
    return play(network)


def errors_of(lines, bundle=FIXTURE) -> list[str]:
    return focused.errors(focused.compare_game({TEAM: lines}, bundle))


def changed(lines, *, tick: int, between: bool = False, **fields) -> list[events.Event]:
    """The game with some fields of the decision at a tick, or of the one after it."""
    index = 1 + 3 * tick + between
    return [*lines[:index], replace(lines[index], **fields), *lines[index + 1 :]]


def test_a_game_that_follows_its_network_passes(lines):
    report = focused.compare_game({TEAM: lines}, FIXTURE)[TEAM]
    assert report["problems"] == []
    assert (report["ticks"], report["ticks_compared"]) == (6, 6)
    assert report["ticks_pushing"] == 5
    assert report["plans_compared"] == 2 * 2 * 5
    assert report["first_push"] == 900
    assert focused.notes({TEAM: report}) == []


def test_a_general_without_a_focus_has_no_report():
    plain = events.make("general_decision", team=TEAM, moment=900, tick=True, classes=[])
    lines = {TEAM: [events.make("general_models", team=TEAM), plain]}
    assert focused.compare_game(lines) == {}


@pytest.mark.parametrize(
    "plain",
    [
        [events.make("general_models", team=0), events.make("general_decision", team=0)],
        [events.make("general_models", team=0)],
        [events.make("start", team=0, options={"army_control": "general"})],
    ],
)
@pytest.mark.parametrize("others_focus", [False, True])
def test_a_team_that_played_without_the_folders_focus_fails(lines, plain, others_focus):
    game = {0: plain} | ({TEAM: lines} if others_focus else {})
    found = focused.errors(focused.compare_game(game, FIXTURE))
    assert len(found) == 1
    assert "team 0" in found[0]


def test_one_team_without_the_others_focus_fails_without_the_folder(lines):
    game = {0: [events.make("general_models", team=0)], TEAM: lines}
    assert "without a focus" in focused.errors(focused.compare_game(game))[0]


def test_a_team_whose_army_is_barbs_needs_no_focus(lines):
    barbs = [events.make("start", team=0, options={"army_control": "barb"})]
    reports = focused.compare_game({0: barbs, TEAM: lines}, FIXTURE)
    assert list(reports) == [TEAM]


def test_without_the_folder_only_the_memory_is_checked(lines):
    reports = focused.compare_game({TEAM: lines})
    assert focused.errors(reports) == []
    assert "no chance was made again" in focused.notes(reports)[0]


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"tick": 0, "focus_last": 5}, "told 5, not its last target -1"),
        ({"tick": 2, "focus_last": -1}, "told -1, not its last target"),
        ({"tick": 1, "between": True, "focus_target": -1}, "between ticks"),
        ({"tick": 1, "focus_target": -1}, "target -1 at chance"),
        ({"tick": 1, "classes": [{"class": "raider", "acted": EVEN}]}, "before the push"),
    ],
)
def test_a_broken_memory_fails_without_the_folder(lines, change, problem):
    assert problem in errors_of(changed(lines, **change), bundle=None)[0]


def shares(**fields) -> list[dict]:
    return [{"class": "raider", "acted": EVEN, "unpushed": EVEN, **fields}]


@pytest.mark.parametrize("bundle", [None, FIXTURE])
@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"tick": 1, "focus_target": None}, "focus target None"),
        ({"tick": 1, "focus_target": -2}, "focus target -2"),
        ({"tick": 1, "focus_target": general.CELLS}, f"focus target {general.CELLS}"),
        ({"tick": 1, "focus_target": 3.0}, "focus target 3.0"),
        ({"tick": 1, "focus_target": True}, "focus target True"),
        ({"tick": 1, "focus_last": None}, "last target None"),
        ({"tick": 1, "focus_last": -5}, "last target -5"),
        ({"tick": 1, "focus_last": general.CELLS}, f"last target {general.CELLS}"),
        ({"tick": 1, "focus_chance": None}, "chance None"),
        ({"tick": 1, "focus_chance": 1.01}, "chance 1.01"),
        ({"tick": 1, "focus_chance": -0.01}, "chance -0.01"),
        ({"tick": 1, "focus_chance": float("nan")}, "chance nan"),
        ({"tick": 1, "between": True, "focus_target": -9}, "focus target -9"),
        ({"tick": 1, "moment": None}, "moment is None"),
        ({"tick": 1, "moment": True}, "moment is True"),
        ({"tick": 1, "moment": [900]}, "moment is [900]"),
        ({"tick": 1, "moment": 2**31}, f"moment is {2**31}"),
        ({"tick": 1, "classes": None}, "no classes"),
        ({"tick": 1, "classes": [5]}, "a class the general does not place"),
        ({"tick": 1, "classes": shares(**{"class": "tank"})}, "a class the general does not place"),
        ({"tick": 1, "classes": shares(acted=None)}, "acted of raider"),
        ({"tick": 1, "classes": shares(acted=EVEN[1:])}, "acted of raider"),
        ({"tick": 1, "classes": shares(unpushed=[0.0] * general.CELLS)}, "unpushed of raider"),
        ({"tick": 1, "classes": shares(unpushed=[None, *EVEN[1:]])}, "unpushed of raider"),
        ({"tick": 1, "classes": shares(planned=[-1.0, *EVEN[1:]])}, "planned of raider"),
    ],
)
def test_a_decision_with_unreadable_fields_fails_alone(lines, change, problem, bundle):
    report = focused.compare_game({TEAM: changed(lines, **change)}, bundle)[TEAM]
    assert len(report["problems"]) == 1
    assert problem in report["problems"][0]
    assert report["decisions_unchecked"] == 1


@pytest.mark.parametrize("cut", [None, 0, 1.0, float("nan"), "0.5"])
def test_a_cut_that_is_none_fails(network, lines, cut):
    assert "a cut of" in errors_of([models(network, focus_cut=cut), *lines[1:]])[0]


@pytest.mark.parametrize("folder", [[], ["--general", str(FIXTURE)]])
@pytest.mark.parametrize("name", ["focus_sha256", "manifest_sha256"])
@pytest.mark.parametrize("digest", [["a"], {"a": 1}, "", 5])
def test_a_hash_that_is_none_fails_its_team_alone(run_check, network, lines, folder, name, digest):
    second = [replace(line, team=0) for line in lines]
    second[0] = replace(models(network, **{name: digest}), team=0)
    status, log = run_check([*lines, *second], *folder)
    assert status == 1
    (error,) = log["errors"]
    assert f"general focus of team 0: 1 problems, the first: {name} is {digest!r}" in error


def problems_of(lines) -> list[str]:
    return focused.compare_game({TEAM: lines}, FIXTURE)[TEAM]["problems"]


def test_another_chance_fails(lines):
    off = lines[1].focus_chance - 2 * focused.CHANCE_TOLERANCE
    assert "a chance" in problems_of(changed(lines, tick=0, focus_chance=off))[0]


def test_another_plan_fails_with_or_without_inputs(network, lines):
    unmoved = [item | {"acted": item["unpushed"]} for item in lines[1].classes]
    broken = changed(lines, tick=0, classes=unmoved)
    assert "a share of raider" in problems_of(broken)[0]
    broken = [line for line in broken if line.kind != "general_inputs"]
    broken[0] = models(network, log_inputs=False)
    assert "a share of raider" in problems_of(broken)[0]


def aimed(lines, network, target: int, shifts: np.ndarray) -> list[events.Event]:
    """The game with its last push at another cell, the shares moved by `shifts`."""
    classes = [
        item | {"acted": pushed(np.array(item["unpushed"]), shifts[index])}
        for index, item in enumerate(lines[-3].classes)
    ]
    moved = changed(lines, tick=5, focus_target=target, classes=classes)
    return changed(moved, tick=5, between=True, focus_target=target, classes=classes)


def unlikeliest(network, lines) -> int:
    """The cell of the map with the lowest chance at the last tick."""
    grid = focused.decode(lines[-1].grid).reshape(len(general.CHANNELS), general.CELLS)
    chances = network.answer(grid, lines[-3].focus_last).chances
    return int(np.where(chances > 0, chances, np.inf).argmin())


def test_a_wrong_target_hides_no_wrong_share(network, lines):
    target = unlikeliest(network, lines)
    own = aimed(lines, network, target, network.shifts_at(target))
    assert [f"target {target}, not" in problem for problem in problems_of(own)] == [True]

    others = aimed(lines, network, target, network.shifts_at(lines[-3].focus_target))
    found = problems_of(others)
    assert any(f"target {target}, not" in problem for problem in found)
    assert sum("a share of" in problem for problem in found) == 2 * len(CLASSES)


def test_a_tied_target_passes_with_its_own_shares_only(monkeypatch, network, lines):
    monkeypatch.setattr(focused, "TIE_TOLERANCE", 100.0)
    target = unlikeliest(network, lines)
    own = aimed(lines, network, target, network.shifts_at(target))
    report = focused.compare_game({TEAM: own}, FIXTURE)[TEAM]
    assert report["problems"] == []
    assert report["ties"] == 1
    assert report["plans_compared"] == 2 * 2 * 5
    assert "as likely as" in focused.notes({TEAM: report})[0]

    others = aimed(lines, network, target, network.shifts_at(lines[-3].focus_target))
    assert sum("a share of" in problem for problem in problems_of(others)) == 2 * len(CLASSES)


def test_a_focus_that_fails_in_a_game_is_told_and_leaves_the_rest_checked(lines):
    failing = 3
    index = 1 + 3 * failing
    notice = events.make(
        "notice", frame=3600, team=TEAM, code="general_focus_failed", text="it failed"
    )
    alone = [
        replace(line, focus_target=None, focus_last=None, focus_chance=None, classes=shares()[:0])
        if line.kind == "general_decision"
        else line
        for line in lines[index:]
    ]
    report = focused.compare_game({TEAM: [*lines[:index], notice, *alone]}, FIXTURE)[TEAM]
    assert report["problems"] == ["the focus failed at frame 3600, 6 decisions went without it"]
    assert report["failed_at"] == 3600
    assert (report["ticks_compared"], report["decisions_unchecked"]) == (failing, 6)

    still = focused.compare_game({TEAM: [*lines[:index], notice, *lines[index:]]}, FIXTURE)[TEAM]
    assert sum("tells of a focus that had failed" in problem for problem in still["problems"]) == 6


def test_a_tick_without_its_inputs_fails(lines):
    assert "no inputs" in errors_of([line for line in lines if line is not lines[3]])[0]
    none = [line for line in lines if line.kind != "general_inputs"]
    assert len(problems_of(none)) == 6


@pytest.mark.parametrize("grid", ["", "AAAA", "?", None])
def test_unreadable_inputs_fail(lines, grid):
    broken = [replace(line, grid=grid) if line is lines[3] else line for line in lines]
    assert "unreadable inputs" in problems_of(broken)[0]


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"focus_sha256": "0" * 64}, "another focus"),
        ({"manifest_sha256": "0" * 64}, "another manifest"),
        ({"focus_cut": 0.9200001}, "a cut of 0.9200001, not 0.92"),
    ],
)
def test_other_models_than_the_folders_fail(network, lines, fields, problem):
    found = problems_of([models(network, **fields), *lines[1:]])
    assert problem in found[0]


def test_the_cut_is_compared_as_the_library_holds_it(network, lines):
    # what single precision makes of the manifest's 0.92, as `Event::Num` writes it out
    single = float(np.float32(network.cut))
    assert single != network.cut
    assert problems_of([models(network, focus_cut=single), *lines[1:]]) == []


def test_a_focus_that_failed_in_the_game_fails_the_check():
    notice = events.make("notice", team=TEAM, code="general_focus_failed", text="it failed")
    checked = check.check_events(events.GameEvents("events", [], [notice]))
    assert checked["errors"] == [f"army of team {TEAM}: it failed"]


@pytest.fixture
def run_check(monkeypatch, tmp_path, capsys):
    """`reason8 bot check` on the events of a game, without its replay and engine log."""

    def run(lines, *arguments) -> tuple[int, dict]:
        teams = sorted({line.team for line in lines})
        ais = [{"teamId": team, "shortName": "Reason8"} for team in teams]
        monkeypatch.setattr(check, "parse_replay", lambda *_: ({}, None))
        monkeypatch.setattr(check, "Replay", lambda _: SimpleNamespace(ais=ais, meta={}))
        monkeypatch.setattr(check, "check_replay", lambda *_, **__: [{"matches": True}])
        monkeypatch.setattr(check, "check_loading", lambda *_: {"errors": []})
        records = events.GameEvents("events", [tmp_path / "events.jsonl"], lines)
        monkeypatch.setattr(events, "load", lambda *_, **__: records)
        parser = argparse.ArgumentParser()
        check.add_arguments(parser)
        required = ["game.sdfz", "--infolog", "infolog.txt", "--parser", "parser"]
        status = check.run(parser.parse_args([*required, *arguments]))
        return status, json.loads(capsys.readouterr().out)["log"]

    return run


@pytest.mark.parametrize(("folder", "compared"), [([], 0), (["--general", str(FIXTURE)], 6)])
def test_the_check_of_a_game_makes_its_pushes_again(run_check, lines, folder, compared):
    status, log = run_check(lines, *folder)
    assert status == 0
    assert log["general_focus_by_team"][str(TEAM)]["ticks_compared"] == compared
    assert any("no chance was made again" in note for note in log["notes"]) is (compared == 0)


@pytest.mark.parametrize("folder", [[], ["--general", str(FIXTURE)]])
@pytest.mark.parametrize(
    "classes", [5, "raider", [5], [None], [["planned"]], [{}], [{"class": []}]]
)
def test_the_check_of_a_game_reports_unreadable_classes(run_check, lines, folder, classes):
    status, log = run_check(changed(lines, tick=1, classes=classes), *folder)
    assert status == 1
    (error,) = log["errors"]
    assert f"general focus of team {TEAM}: 1 problems" in error


@pytest.mark.parametrize(
    ("name", "other"),
    [("focus_sha256", "0" * 64), ("manifest_sha256", "0" * 64), ("focus_cut", 0.9200001)],
)
def test_teams_with_other_models_fail_without_the_folder(run_check, network, lines, name, other):
    second = [replace(line, team=0) for line in lines]
    assert run_check([*lines, *second])[0] == 0

    second[0] = replace(models(network, **{name: other}), team=0)
    status, log = run_check([*lines, *second])
    assert status == 1
    (error,) = log["errors"]
    assert f"one game has one {name}" in error


def test_a_general_folder_without_a_focus_fails(tmp_path, lines):
    (tmp_path / "manifest.json").write_text('{"channels": {}}')
    assert "folder has none" in errors_of(lines, tmp_path)[0]
