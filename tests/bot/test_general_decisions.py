import argparse
import base64
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from reason8.army import general
from reason8.bot import check, events, general_decisions, general_inputs
from tools import export_army_general as export

BUNDLE = Path(__file__).resolve().parents[1] / "models" / "army_general"
TEAM = 3
REPLAYED = {"team": TEAM, "matches": True, "replay_budget": {"actions": 0}}
GRID = base64.b64encode(
    np.zeros((len(general.CHANNELS), general.CELLS), np.float16).tobytes()
).decode()


ENEMY = [9, 500, -8, 1, 0]
REMEMBERED = [10, 500, 700, 30, 1, 0, 1]
#: What a damaged line may hold in place of a value.
JUNK = (None, True, "text", 1.5, float("nan"), 10**400, 2**31, [], [1], [[1]], {}, {"id": 9})


def lines() -> list[events.Event]:
    return [
        events.make("general_decision", team=TEAM, moment=900, tick=True, kinds=[], classes=[]),
        events.make(
            "general_inputs",
            team=TEAM,
            moment=900,
            grid=GRID,
            enemies=[ENEMY],
            remembered=[REMEMBERED],
        ),
        events.make("ping", team=TEAM, ping="help", x=100, z=200),
    ]


def test_records_the_library_wrote_have_no_problem():
    assert general_decisions.malformed({TEAM: lines()}) == []
    assert general_inputs.bundle_problem(BUNDLE) is None


@pytest.mark.parametrize(
    ("at", "fields", "problem"),
    [
        (0, {"moment": [900]}, "general_decision at moment [900]: the moment is no frame"),
        (0, {"moment": True}, "the moment is no frame"),
        (0, {"tick": None}, "the tick is None"),
        (0, {"kinds": "loss"}, "the kinds are 'loss'"),
        (0, {"kinds": [["loss"]]}, "the kinds are"),
        (0, {"moment": 10**400}, "the moment is no frame"),
        (0, {"moment": -1}, "the moment is no frame"),
        (1, {"moment": None}, "general_inputs at moment None"),
        (1, {"moment": 900.0}, "the moment is no frame"),
        (1, {"remembered": [[1]]}, "remembered holds [1], not a unit"),
        (1, {"remembered": [REMEMBERED, REMEMBERED[:5]]}, "remembered holds [10, 500"),
        (1, {"remembered": {"id": 9}}, "remembered is {'id': 9}, not a list"),
        (1, {"remembered": None}, "remembered is None, not a list"),
        (1, {"enemies": [ENEMY[:4]]}, "enemies holds [9, 500, -8, 1], not a unit"),
        (1, {"enemies": [[*ENEMY, 0]]}, "enemies holds"),
        (1, {"enemies": [[*ENEMY[:4], 2]]}, "enemies holds"),
        (1, {"enemies": 3}, "enemies is 3, not a list"),
        (1, {"enemies": None}, "enemies is None, not a list"),
        (2, {"x": None}, "ping at frame -1: the place is None, 200"),
        (2, {"z": 10**400}, "the place is 100"),
        (1, {"grid": 3}, "the grid is not a number per channel and cell"),
        (1, {"grid": GRID[:-8]}, "the grid is not a number per channel and cell"),
    ],
)
def test_a_damaged_record_is_named_with_its_team(at, fields, problem):
    damaged = lines()
    damaged[at] = replace(damaged[at], **fields)
    (found,) = general_decisions.malformed({TEAM: damaged})
    assert f"general of team {TEAM}" in found
    assert problem in found


@pytest.mark.parametrize(
    "fields",
    [{"enemies": None, "remembered": None}, {"remembered": [REMEMBERED[:6]]}, {"remembered": []}],
)
def test_the_lists_of_older_logs_have_no_problem(fields):
    older = lines()
    older[1] = replace(older[1], **fields)
    assert general_decisions.malformed({TEAM: older}) == []


@pytest.mark.parametrize(("name", "unit"), [("enemies", ENEMY), ("remembered", REMEMBERED)])
def test_a_list_of_enemies_with_anything_else_in_it_is_named(name, unit):
    """Every value of one unit in turn, with anything JSON can hold."""
    whole = lines()[1]
    damaged = [[*unit[:at], junk, *unit[at + 1 :]] for at in range(len(unit)) for junk in JUNK]
    for units in (*([found] for found in damaged), *([junk] for junk in JUNK)):
        assert general_decisions.malformed({TEAM: [replace(whole, **{name: units})]}), units
    for units in JUNK:
        found = general_decisions.malformed({TEAM: [replace(whole, **{name: units})]})
        assert bool(found) == (units != []), units


def test_the_largest_values_without_a_problem_can_be_compared():
    largest = general_decisions.LARGEST
    line = replace(
        lines()[1],
        moment=largest,
        enemies=[[largest, largest, -largest, 1, 0]],
        remembered=[[largest, largest, -largest, largest, 0, 0, 1]],
    )
    assert general_decisions.malformed({TEAM: [line]}) == []
    assert general_inputs.remembered_structures({TEAM: [line]}).height == 1
    assert general_inputs._library_units([line], {largest}, (12, 12)).height == 2


@pytest.mark.parametrize(
    ("values", "found"),
    [
        ([1, 2.5], [1, 2.5]),
        ([1.0, None], None),
        ([1.0, 10**400], None),
        ([1.0, float("inf")], None),
        (["1", "2"], None),
        ([True, False], None),
        ([1.0, True], None),
        ([[1.0], 2.0], None),
        ([1.0], None),
        ({"a": 1}, None),
        (None, None),
    ],
)
def test_only_finite_numbers_of_the_shape_make_an_array(values, found):
    array = general_decisions.finite_array(values, (2,))
    assert (None if array is None else array.tolist()) == found


@pytest.fixture
def checked(monkeypatch, tmp_path, capsys):
    """`check.run` with a state file, the general's folder and a game's records. The
    comparison with the state itself is only noted."""
    compared = []
    replay = SimpleNamespace(
        ais=[{"teamId": TEAM, "allyTeamId": 0, "shortName": "Reason8"}], meta={}, events=[]
    )
    monkeypatch.setattr(check, "parse_replay", lambda *_: ({}, None))
    monkeypatch.setattr(check, "Replay", lambda _: replay)
    monkeypatch.setattr(check, "check_replay", lambda *_, **__: [REPLAYED])
    monkeypatch.setattr(check, "check_loading", lambda *_: {"errors": []})
    monkeypatch.setattr(check.policy_inputs, "compare_game", lambda *_, **__: {})
    monkeypatch.setattr(check, "read_records", lambda *_, **__: [])
    monkeypatch.setattr(check, "load_map_list", dict)
    monkeypatch.setattr(check.inputs_and_answers, "load", lambda _: None)
    monkeypatch.setattr(
        general_inputs, "compare_game", lambda *_, **__: compared.append(True) or {}
    )
    parser = argparse.ArgumentParser()
    check.add_arguments(parser)

    def run(records: list[events.Event], bundle: Path) -> tuple[int, dict, bool]:
        compared.clear()
        args = parser.parse_args(
            ["game.sdfz", "--infolog", "infolog.txt", "--parser", "parser"]
            + ["--state", "state.jsonl", "--inputs", str(tmp_path), "--general", str(bundle)]
        )
        game = events.GameEvents("events", [tmp_path / "events.jsonl"], records)
        monkeypatch.setattr(events, "load", lambda *_, **__: game)
        code = check.run(args)
        return code, json.loads(capsys.readouterr().out)["log"], bool(compared)

    return run


def test_the_inputs_of_whole_records_are_compared_with_the_state(checked):
    digests = {
        f"{name}_sha256": export.file_sha256(BUNDLE / file)
        for name, file in (("general", "general.onnx"), ("manifest", "manifest.json"))
    }
    none = dict.fromkeys(events.KINDS["control_totals"], 0)
    played = [
        events.make("army_control", -1, TEAM, mode="general"),
        events.make("general_models", -1, TEAM, **digests),
        events.make("control_totals", 9000, TEAM, **none),
    ]
    code, log, compared = checked([*played, *lines()], BUNDLE)
    assert (code, log["errors"], compared) == (0, [], True)


def test_damaged_records_are_reported_and_not_compared(checked):
    damaged = [replace(line, moment=[900]) for line in lines()[:2]]
    code, log, compared = checked(damaged, BUNDLE)
    assert (code, compared) == (1, False)
    assert "at moment [900]" in log["errors"][0]
    assert log["general_inputs_by_team"].startswith("not checked: ")


@pytest.mark.parametrize("name", ["enemies", "remembered"])
def test_damaged_lists_of_enemies_are_reported_and_not_compared(checked, name):
    damaged = lines()
    damaged[1] = replace(damaged[1], **{name: [[1]]})
    code, log, compared = checked(damaged, BUNDLE)
    assert (code, compared) == (1, False)
    assert f"{name} holds [1], not a unit" in log["errors"][0]


@pytest.mark.parametrize(
    ("name", "content"),
    [
        *(("manifest.json", content) for content in ("", "{", "[]", "3", "{}", '{"channels": 3}')),
        *(("unit_classes.json", content) for content in ("", "{", "[]", "3", '{"armpw": 3}')),
    ],
)
def test_a_damaged_folder_is_reported_and_not_compared(checked, tmp_path, name, content):
    folder = shutil.copytree(BUNDLE, tmp_path / "bundle")
    (folder / name).write_text(content)
    code, log, compared = checked(lines(), folder)
    assert (code, compared) == (1, False)
    assert "not a general's folder" in log["errors"][0]
