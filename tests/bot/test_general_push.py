import argparse
import base64
import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx.reference import ReferenceEvaluator

from reason8.army import general, general_push
from reason8.bot import check, events
from reason8.bot import general_push as pushed
from tools import export_army_general as export

BUNDLE = Path(__file__).resolve().parents[1] / "models" / "army_general_push"
PLAIN_BUNDLE = BUNDLE.with_name("army_general")
TEAM, ALLY, ENEMY = 3, 4, 9
CUT = 0.8
NONE = general_push.NO_TARGET
#: The fixture's moments, by what the player does when told no last target.
WEAK, BETWEEN, _, STRONG, FIRST_START_ONLY, _ = (
    export.tensor(moment["inputs"])[0].astype(np.float16)
    for moment in json.loads((BUNDLE / "vectors.json").read_text())["general"]
)
NETWORK = ReferenceEvaluator(str(BUNDLE / "general.onnx"))
IDENTITY = {
    "general_sha256": export.file_sha256(BUNDLE / "general.onnx"),
    "manifest_sha256": export.file_sha256(BUNDLE / "manifest.json"),
}
OTHER_SHA256 = "0" * 64
#: What a damaged line may hold in place of a value.
JUNK = (None, True, "text", 10**400, float("nan"), -5, [], [1], [[1]], {}, {"class": []})


def commanded(mode: str = "general") -> events.Event:
    return events.make("army_control", team=TEAM, mode=mode)


def models(**fields) -> events.Event:
    return events.make(
        "general_models",
        team=TEAM,
        **{"push_cut": CUT, "log_inputs": True, **IDENTITY, **fields},
    )


def decision(moment: int, grid: np.ndarray, last: int, *, tick: bool = True) -> list[events.Event]:
    """What the library logs of a decision on `grid` when told `last`."""
    on_map = grid[general.CHANNELS.index("on_map")] > 0
    found = general_push.answer(NETWORK, grid, on_map, last, cut=CUT)
    place = {} if found.target == NONE else {"push_x": found.target * 10.0, "push_z": 512.0}
    line = events.make(
        "general_decision",
        team=TEAM,
        moment=moment,
        tick=tick,
        push_chance=found.chance,
        push_last=last,
        push_target=found.target,
        **place,
        classes=[
            {"class": name, "acted": found.shares[index, 1].tolist()}
            for index, name in enumerate(general.PLACED_CLASSES)
        ],
    )
    logged = base64.b64encode(grid.tobytes()).decode()
    return [line, events.make("general_inputs", team=TEAM, moment=moment, grid=logged)]


def game() -> list[events.Event]:
    """Hold, push at cell 40, keep it on a weaker moment only because it is remembered,
    a decision between two ticks that holds, and the next tick still told of cell 40."""
    return [
        commanded(),
        models(),
        *decision(900, BETWEEN, NONE),
        *decision(1800, STRONG, NONE),
        *decision(2700, BETWEEN, 40),
        *decision(2850, WEAK, 40, tick=False),
        *decision(3600, STRONG, 40),
        *decision(4500, WEAK, 40),
        *decision(5400, BETWEEN, NONE),
        events.make("general_times", team=TEAM, decisions=7),
        events.make(
            "control_totals", team=TEAM, **dict.fromkeys(events.KINDS["control_totals"], 0)
        ),
    ]


def with_models(lines: list[events.Event], **fields) -> list[events.Event]:
    return [replace(line, **fields) if line.kind == "general_models" else line for line in lines]


def without(lines: list[events.Event], kind: str, moment: int | None = None) -> list[events.Event]:
    return [
        line
        for line in lines
        if line.kind != kind or (moment is not None and line.moment != moment)
    ]


def at_moment(lines: list[events.Event], moment: int, other: object) -> list[events.Event]:
    """The logged inputs of `moment` say `other` instead."""
    return [
        replace(line, moment=other)
        if line.kind == "general_inputs" and line.moment == moment
        else line
        for line in lines
    ]


def errors_of(lines: list[events.Event], bundle: Path | None = BUNDLE) -> list[str]:
    return pushed.errors(pushed.compare_game({TEAM: lines}, bundle))


def spoiled(lines: list[events.Event], moment: int, **fields) -> list[events.Event]:
    return [
        replace(line, **fields)
        if line.kind == "general_decision" and line.moment == moment
        else line
        for line in lines
    ]


def test_a_game_that_follows_its_network_passes():
    lines = game()
    report = pushed.compare_game({TEAM: lines}, BUNDLE)[TEAM]
    assert report["problems"] == []
    assert (report["decisions"], report["ticks"], report["compared"]) == (7, 6, 7)
    assert (report["push_ticks"], report["first_push_frame"]) == (3, 1800)
    assert report["places"] == {"400,512": 3}
    assert report["between_ticks_unlike_the_tick"] == 1
    assert max(report["worst_chance"], report["worst_share"]) < 1e-6


def test_a_game_of_a_plain_general_has_no_report():
    lines = [
        events.make("general_models", team=TEAM),
        events.make("general_decision", team=TEAM, moment=900, tick=True, classes=[]),
    ]
    assert pushed.compare_game({TEAM: lines}, PLAIN_BUNDLE) == {}
    assert pushed.compare_game({TEAM: lines}) == {}


@pytest.mark.parametrize(
    ("moment", "fields", "problem"),
    [
        (2700, {"push_last": NONE}, "the last tick's was 40"),
        (3600, {"push_last": NONE}, "the last tick's was 40"),
        (900, {"push_last": 40}, "the last tick's was -1"),
        (1800, {"push_chance": None}, "the push chance is None"),
        (1800, {"push_chance": 1.5}, "the push chance is 1.5"),
        (1800, {"push_chance": 0.7}, "below the cut"),
        (1800, {"push_chance": 0.9}, "the network's file gives"),
        (1800, {"push_target": general.CELLS}, "not two cells"),
        (1800, {"push_target": None}, "not two cells"),
        (1800, {"push_x": None}, "a push without a place"),
        (900, {"push_x": 1.0, "push_z": 1.0}, "a place without a push"),
        (1800, {"push_target": 77}, "the target 77, the network's file gives 40"),
        (900, {"classes": [{"class": "raider", "acted": [1.0]}]}, "not a number per cell"),
        (900, {"classes": [{"class": "raider"}]}, "not a number per cell"),
        (900, {"classes": None}, "not a list"),
        (900, {"classes": {"class": "raider"}}, "not a list"),
        (900, {"classes": ["raider"]}, "not one the general places"),
        (900, {"classes": [{"class": ["raider"]}]}, "not one the general places"),
        (900, {"tick": "yes"}, "the tick is 'yes'"),
    ],
)
def test_what_the_network_did_not_answer_is_an_error(moment, fields, problem):
    (error,) = errors_of(spoiled(game(), moment, **fields))
    assert problem in error
    assert f"team {TEAM}" in error


def test_a_share_away_from_the_networks_is_an_error():
    lines = game()
    lines[4].classes[0]["acted"][0] += 2 * pushed.TOLERANCE
    (error,) = errors_of(lines)
    assert "a share of" in error


def test_a_shifted_plan_is_compared_before_its_shift():
    lines = game()
    raider = lines[4].classes[0]
    raider |= {"planned": raider["acted"], "acted": raider["acted"][::-1]}
    assert errors_of(lines) == []


@pytest.mark.parametrize("bad_grid", ["AAAA", 123])
def test_inputs_cut_short_or_not_text_are_an_error(bad_grid):
    lines = game()
    lines[3] = replace(lines[3], grid=bad_grid)
    (error,) = errors_of(lines)
    assert "does not answer the logged inputs" in error


def test_without_the_folder_or_the_inputs_only_the_memory_is_checked():
    lines = game()
    alone = without(with_models(lines, log_inputs=False), "general_inputs")
    for given, bundle in ((lines, None), (alone, BUNDLE)):
        report = pushed.compare_game({TEAM: given}, bundle)[TEAM]
        assert (report["compared"], report["problems"]) == (0, [])
        assert errors_of(spoiled(given, 3600, push_last=77), bundle)


@pytest.mark.parametrize("bundle", [BUNDLE, None])
@pytest.mark.parametrize(
    ("lines", "problem"),
    [
        (without(game(), "general_inputs"), "7 decisions without their inputs"),
        (without(game(), "general_inputs", 2850), "1 decisions without their inputs"),
        (without(game(), "general_decision", 2850), "6 decisions recorded, the library counted 7"),
        (
            without(without(game(), "general_decision", 2850), "general_times"),
            "1 logged inputs without their decision, the first at frame 2850",
        ),
        (without(game(), "general_times"), "0 general_times records, not one"),
        (
            # the last decision and its inputs are gone too, and the count that would tell
            [
                line
                for line in without(game(), "general_times")
                if line.kind not in ("general_decision", "general_inputs") or line.moment != 5400
            ],
            "0 general_times records, not one",
        ),
        ([*game(), game()[-2]], "2 general_times records, not one"),
        (at_moment(game(), 900, 900.0), "1 decisions without their inputs"),
        (at_moment(game(), 900, 900.0), "1 logged inputs at no frame, the first at 900.0"),
        (at_moment(game(), 900, True), "1 decisions without their inputs"),
        (without(game(), "general_models"), "0 general_models records"),
        ([commanded()], "0 general_models records"),
        (without(game(), "army_control"), "the army_control records are []"),
        ([*game(), *decision(5400, BETWEEN, NONE)], "8 decisions recorded"),
        ([*without(game(), "general_times"), *decision(5400, BETWEEN, NONE)], "at one frame"),
        (with_models(game(), log_inputs=None), "log_inputs is None"),
    ],
)
def test_missing_records_are_an_error(lines, problem, bundle):
    """Seen beside a teammate whose records are whole, as in a game of one general."""
    reports = pushed.compare_game({TEAM: lines, ALLY: game()}, bundle)
    assert reports[ALLY]["problems"] == []
    assert any(problem in found for found in reports[TEAM]["problems"])


def test_a_general_that_never_decided_has_no_count():
    assert errors_of([commanded(), models()]) == []


def test_a_folder_that_pushes_needs_a_game_of_the_general():
    other = [events.make("start", team=TEAM), events.make("notice", team=TEAM)]
    (error,) = errors_of(other)
    assert "the army_control records are []" in error
    assert pushed.compare_game({TEAM: other}) == {}


def test_a_teammate_without_a_general_is_left_out():
    reports = pushed.compare_game({TEAM: game(), ALLY: [commanded("player")]}, BUNDLE)
    assert (list(reports), pushed.errors(reports)) == ([TEAM], [])


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"push_cut": None}, "the push cut None"),
        ({"push_cut": 0.5}, "the folder has 0.8"),
        ({"push_cut": 0.80005}, "the folder has 0.8"),
        ({"general_sha256": OTHER_SHA256}, "played the general_sha256 0000"),
        ({"manifest_sha256": OTHER_SHA256}, "played the manifest_sha256 0000"),
        ({"general_sha256": None}, "the general's general_sha256 is None"),
        ({"manifest_sha256": 3}, "the general's manifest_sha256 is 3"),
    ],
)
@pytest.mark.parametrize("log_inputs", [True, False])
def test_a_general_other_than_the_folders_is_an_error(fields, problem, log_inputs):
    lines = with_models(game(), log_inputs=log_inputs, **fields)
    if not log_inputs:
        lines = without(lines, "general_inputs")
    (error,) = errors_of(lines)
    assert problem in error


@pytest.mark.parametrize(
    ("lines", "bundle", "problem"),
    [
        ([commanded(), models(), models()], BUNDLE, "2 general_models records"),
        ([commanded(), models()], PLAIN_BUNDLE, "the general's folder has no push"),
    ],
)
def test_two_generals_or_a_plain_folder_are_an_error(lines, bundle, problem):
    (error,) = errors_of(lines, bundle)
    assert problem in error


@pytest.mark.parametrize(
    ("name", "value"),
    [("push_cut", 0.7), ("general_sha256", OTHER_SHA256), ("manifest_sha256", OTHER_SHA256)],
)
@pytest.mark.parametrize("log_inputs", [True, False])
def test_teammates_with_other_generals_are_an_error(name, value, log_inputs):
    """Without the folder each team's log is right by itself."""

    def lines(**fields) -> list[events.Event]:
        found = with_models(game(), log_inputs=log_inputs, **fields)
        return found if log_inputs else without(found, "general_inputs")

    reports = pushed.compare_game({TEAM: lines(), ALLY: lines(**{name: value})})
    assert [report["problems"] for report in reports.values()] == [[], []]
    (error,) = pushed.errors(reports)
    assert name.removeprefix("push_") in error
    assert str(value) in error


def test_a_team_that_played_without_the_push_of_its_side_is_an_error():
    plain = [commanded(), models(push_cut=None)]
    reports = pushed.compare_game({TEAM: game(), ALLY: plain})
    (error,) = pushed.errors(reports)
    assert f"team {ALLY}" in error


def test_agreement_counts_the_pushes_of_one_side_at_one_tick():
    sides = {TEAM: 0, ALLY: 0, ENEMY: 1}

    def lines(*places, between: int | None = None) -> list[events.Event]:
        return [
            events.make(
                "general_decision",
                moment=900 * (index + 1),
                tick=index != between,
                push_target=NONE if place is None else 1,
                push_x=place and 100.0,
                push_z=place and 1.0 * place,
            )
            for index, place in enumerate(places)
        ]

    found = pushed.agreement(
        {
            TEAM: lines(1, 1, 1, None, 2, between=4),
            ALLY: lines(1, 2, None, None, 2, between=4),
            ENEMY: lines(2, None, 1, None),
        },
        sides,
    )
    assert found == {
        "ticks": 8,
        "decisions": 12,
        "pushes": 7,
        "ticks_with_a_push": 5,
        "ticks_with_every_deciding_team_pushing": 4,
        "decisions_where_two_pushed": 4,
        "pushes_where_two_pushed": 4,
        "at_the_same_start": 3,
    }


def test_agreement_shows_who_held_while_two_pushed():
    places = {TEAM: (1, None), ALLY: (1, None), ENEMY: (None, 1)}
    found = pushed.agreement(
        {
            team: [
                events.make(
                    "general_decision",
                    moment=900 * index,
                    tick=True,
                    push_target=NONE if place is None else 1,
                    push_x=place and 1.0,
                    push_z=place and 1.0,
                )
                for index, place in enumerate(chosen)
            ]
            for team, chosen in places.items()
        },
        dict.fromkeys(places, 0),
    )
    assert (found["at_the_same_start"], found["pushes_where_two_pushed"]) == (2, 2)
    assert found["decisions_where_two_pushed"] == 3


@pytest.fixture
def checked(monkeypatch, tmp_path, capsys):
    """`check.run` with the general's folder on a game's records."""
    replay = SimpleNamespace(
        ais=[{"teamId": TEAM, "allyTeamId": 0, "shortName": "Reason8"}], meta={}
    )
    monkeypatch.setattr(check, "parse_replay", lambda *_: ({}, None))
    monkeypatch.setattr(check, "Replay", lambda _: replay)
    monkeypatch.setattr(check, "check_replay", lambda *_, **__: [{"matches": True}])
    monkeypatch.setattr(check, "check_loading", lambda *_: {"errors": []})
    parser = argparse.ArgumentParser()
    check.add_arguments(parser)

    def run(lines: list[events.Event], bundle: Path) -> tuple[int, dict]:
        args = parser.parse_args(
            ["game.sdfz", "--infolog", "infolog.txt", "--parser", "p", "--general", str(bundle)]
        )
        records = events.GameEvents("events", [tmp_path / "events.jsonl"], lines)
        monkeypatch.setattr(events, "load", lambda *_, **__: records)
        code = check.run(args)
        return code, json.loads(capsys.readouterr().out)["log"]

    return run


PLAIN_IDENTITY = {
    "general_sha256": export.file_sha256(PLAIN_BUNDLE / "general.onnx"),
    "manifest_sha256": export.file_sha256(PLAIN_BUNDLE / "manifest.json"),
}


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({}, None),
        ({"general_sha256": OTHER_SHA256}, "played the general_sha256 '0000"),
        ({"manifest_sha256": OTHER_SHA256}, "played the manifest_sha256 '0000"),
        ({"manifest_sha256": None}, "played the manifest_sha256 None"),
    ],
)
def test_a_plain_general_has_to_be_the_folders_too(checked, fields, problem):
    (totals,) = (line for line in game() if line.kind == "control_totals")
    played = models(push_cut=None, **PLAIN_IDENTITY | fields)
    code, log = checked([commanded(), played, totals], PLAIN_BUNDLE)
    assert "general_push_by_team" not in log
    found = [error for error in log["errors"] if error.startswith(f"general of team {TEAM}")]
    assert (code, [problem in error for error in found]) == ((1, [True]) if problem else (0, []))


@pytest.mark.parametrize(
    "controllers", [[], ["player"], ["barb"], ["general", "player"], ["general", "general"]]
)
def test_a_plain_general_has_to_command_the_army(checked, controllers):
    (totals,) = (line for line in game() if line.kind == "control_totals")
    played = models(push_cut=None, **PLAIN_IDENTITY)
    code, log = checked([*map(commanded, controllers), played, totals], PLAIN_BUNDLE)
    assert (code, log["errors"]) == (
        1,
        [
            f"general of team {TEAM}: the army_control records are {controllers}, "
            "not one of the general's"
        ],
    )


def test_a_plain_folder_needs_one_general_that_played(checked):
    for lines in ([commanded()], [commanded("barb")], [commanded(), *[models(push_cut=None)] * 2]):
        code, log = checked(lines, PLAIN_BUNDLE)
        assert code == 1
        assert any("general_models records, not one" in error for error in log["errors"])


@pytest.mark.parametrize("manifest", ["{}", '{"general": {"file": "missing.onnx"}}'])
def test_a_plain_folder_without_its_network_is_reported(tmp_path, manifest):
    (tmp_path / "manifest.json").write_text(manifest)
    (error,) = pushed.identity_errors({TEAM: [models()]}, tmp_path)
    assert "the general's folder cannot be used" in error


def test_the_check_of_a_game_compares_its_pushes(checked):
    code, log = checked(game(), BUNDLE)
    assert (code, log["errors"]) == (0, [])
    assert log["general_push_by_team"][str(TEAM)]["push_ticks"] == 3
    assert log["general_push_agreement"]["ticks_with_a_push"] == 3
    code, log = checked(spoiled(game(), 2700, push_last=NONE), BUNDLE)
    assert code == 1
    assert "the last tick's was 40" in log["errors"][0]


def test_the_check_refuses_a_folder_whose_push_the_library_would_refuse(checked, tmp_path):
    folder = shutil.copytree(BUNDLE, tmp_path / "bundle")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["push"]["cut"] = 0.3
    (folder / "manifest.json").write_text(json.dumps(manifest))
    code, log = checked(game(), folder)
    assert code == 1
    assert "its manifest says 0.3" in log["errors"][0]


@pytest.mark.parametrize("kind", ["army_control", *pushed.GENERAL_RECORDS])
def test_a_damaged_record_is_reported_and_never_stops_the_check(checked, kind):
    """Every field of one record in turn, with anything JSON can hold."""
    lines = game()
    at = next(index for index, line in enumerate(lines) if line.kind == kind)
    valid = {"tick": (True,), "log_inputs": (True,), "classes": ([],)}
    needed = {
        "army_control": {"mode"},
        "general_models": {"general_sha256", "manifest_sha256", "push_cut", "log_inputs"},
        "general_decision": {"moment", "tick", "classes", "push_chance", "push_last"}
        | {"push_target"},
        "general_inputs": {"moment", "grid"},
        "general_times": {"decisions"},
    }[kind]
    for name in events.KINDS[kind]:
        for junk in JUNK:
            if junk in valid.get(name, ()):
                continue
            damaged = [*lines[:at], replace(lines[at], **{name: junk}), *lines[at + 1 :]]
            code, log = checked(damaged, BUNDLE)
            if name in needed:
                assert (code, bool(log["errors"])) == (1, True), (name, junk)


@pytest.mark.parametrize("content", ["", "[]", "3", "{", '{"push": {"cut": 0.8}}', '{"push": 1}'])
def test_a_folder_with_a_damaged_manifest_is_reported(checked, tmp_path, content):
    folder = shutil.copytree(BUNDLE, tmp_path / "bundle")
    (folder / "manifest.json").write_text(content)
    code, log = checked(game(), folder)
    assert code == 1
    assert "the general's folder" in log["errors"][0]


@pytest.mark.parametrize("content", [None, b"", b"not a network"])
def test_a_folder_with_a_damaged_network_is_reported(checked, tmp_path, content):
    folder = shutil.copytree(BUNDLE, tmp_path / "bundle")
    if content is None:
        (folder / "general.onnx").unlink()
    else:
        (folder / "general.onnx").write_bytes(content)
    code, log = checked(game(), folder)
    assert code == 1
    assert "general.onnx" in log["errors"][0]


@pytest.mark.parametrize("kind", [onnx.TensorProto.UNDEFINED, 99])
def test_a_folder_whose_cut_cannot_be_decoded_is_reported(checked, tmp_path, kind):
    folder = shutil.copytree(BUNDLE, tmp_path / "bundle")
    path = folder / "general.onnx"
    model = onnx.load(path)
    (cut,) = (value for value in model.graph.initializer if value.name == "cut")
    cut.data_type = kind
    path.write_bytes(model.SerializeToString())
    code, log = checked(game(), folder)
    assert code == 1
    assert "general.onnx: its cut cannot be read" in log["errors"][0]


def break_node(folder: Path, change) -> str:
    """Changes one node of the folder's network; the SHA-256 it then has."""
    path = folder / "general.onnx"
    model = onnx.load(path)
    change(next(node for node in model.graph.node if node.op_type == "Softmax"))
    path.write_bytes(model.SerializeToString())
    return export.file_sha256(path)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda node: setattr(node, "domain", "nowhere"), "general.onnx: cannot be run"),
        (lambda node: setattr(node, "op_type", "Nothing"), "general.onnx: cannot be run"),
        (lambda node: node.input.__setitem__(0, "nowhere"), "the network does not run"),
        (lambda node: node.attribute[0].__setattr__("i", 9), "the network does not run"),
    ],
)
def test_a_folder_whose_network_does_not_run_is_reported(checked, tmp_path, change, problem):
    """Its file reads as a network with the ports and the cut of a pushing general."""
    folder = shutil.copytree(BUNDLE, tmp_path / "bundle")
    sha256 = break_node(folder, change)
    code, log = checked(with_models(game(), general_sha256=sha256), folder)
    assert code == 1
    assert problem in log["errors"][0]
