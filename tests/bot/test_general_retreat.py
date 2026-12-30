"""The learned retreat of the army general, checked from the event file
(`reason8.bot.general_retreat`)."""

import hashlib
import json
import math
from dataclasses import replace

import pytest

from reason8.army.retreat_trees import INPUTS, OBJECTIVE, TREES_FORMAT
from reason8.bot import events
from reason8.bot import general_retreat as retreat

TEAM = 3
#: One split on the health: hurt units die with 0.9, the others with 0.1. A unit of unknown
#: health counts as hurt.
MARGIN = math.log(9)
TREES = {
    "format": TREES_FORMAT,
    "objective": OBJECTIVE,
    "inputs": list(INPUTS),
    "base_margin": 0.0,
    "trees": [
        {
            "feature": [0, -1, -1],
            "threshold": [50.0, 0.0, 0.0],
            "left": [1, -1, -1],
            "right": [2, -1, -1],
            "default_left": [True, False, False],
            "leaf": [0.0, MARGIN, -MARGIN],
        }
    ],
}


@pytest.fixture
def bundle(tmp_path):
    return write_bundle(tmp_path / "army_general")


def write_bundle(folder, *, content: str = json.dumps(TREES), trees: str | None = None, **changes):
    """A general's folder: with `trees`, others than the `content` its manifest names."""
    folder.mkdir()
    entry = {
        "cut": 0.8,
        "inputs": list(INPUTS),
        "trees": {
            "file": "retreat_trees.json",
            "sha256": hashlib.sha256(content.encode()).hexdigest(),
        },
    }
    (folder / "retreat_trees.json").write_text(trees or content)
    (folder / "manifest.json").write_text(json.dumps({"retreat": entry | changes}))
    return folder


def rated(moment: int, health: float | None, risk: float | None) -> events.Event:
    return events.make(
        "general_retreat_inputs",
        moment + 1,
        TEAM,
        moment=moment,
        unit=77,
        risk=risk,
        inputs=[health, *[1.0] * (len(INPUTS) - 1)],
    )


def game(*, asked: str | None = "0.50", **played) -> list[events.Event]:
    """Three hit units, one of them at a half second: two are sent back."""
    cut = {"retreat_cut": 0.5, "retreat_cut_source": "option", "log_inputs": True} | played
    return [
        events.make("start", -1, TEAM, options={"general_retreat_cut": asked}),
        events.make("general_models", -1, TEAM, **cut),
        rated(900, 20.0, 0.9),
        rated(915, 80.0, 0.1),
        rated(960, None, 0.9),
        events.make(
            "general_retreats", 9000, TEAM, started=2, rated=3, cut=cut["retreat_cut"], max_ms=1.0
        ),
    ]


def changed(lines: list[events.Event], kind: str, **fields) -> list[events.Event]:
    """The first record of `kind` says `fields` instead."""
    at = next(index for index, line in enumerate(lines) if line.kind == kind)
    return [*lines[:at], replace(lines[at], **fields), *lines[at + 1 :]]


def errors_of(lines: list[events.Event], bundle=None) -> list[str]:
    return retreat.errors(retreat.compare_game({TEAM: lines}, bundle))


def test_a_healthy_retreat_passes_with_every_risk_evaluated(bundle):
    report = retreat.compare_game({TEAM: game()}, bundle)[TEAM]
    assert report["problems"] == []
    assert (report["rated"], report["evaluated"], report["at_or_above_the_cut"]) == (3, 3, 2)
    assert report["worst_risk"] < 1e-6


def test_without_the_folder_the_risks_are_not_evaluated():
    report = retreat.compare_game({TEAM: game()})[TEAM]
    assert report["problems"] == []
    assert (report["evaluated"], report["worst_risk"]) == (0, None)


@pytest.mark.parametrize(
    ("risk", "problem"),
    [
        (0.9002, "1 risks are not the trees', the first of unit 77 at frame 900"),
        (0.6, "1 risks are not the trees'"),
        (None, "1 rated units cannot be read, the first: unit 77 at frame 900 has the risk None"),
        (True, "has the risk True"),
        (1.5, "has the risk 1.5"),
    ],
)
def test_a_risk_that_is_not_the_trees_fails(bundle, risk, problem):
    (error,) = errors_of(changed(game(), "general_retreat_inputs", risk=risk), bundle)
    assert problem in error


@pytest.mark.parametrize("inputs", [None, [1.0], [True] * len(INPUTS), ["1"] * len(INPUTS)])
def test_a_row_that_is_not_one_number_per_input_fails(bundle, inputs):
    (error,) = errors_of(changed(game(), "general_retreat_inputs", inputs=inputs), bundle)
    assert "1 rated units cannot be read" in error


@pytest.mark.parametrize(
    ("asked", "played", "passes"),
    [
        ("0.50", {"retreat_cut": 0.5, "retreat_cut_source": "option"}, True),
        ("0.50", {"retreat_cut": 0.8, "retreat_cut_source": "manifest"}, False),
        ("0.50", {"retreat_cut": 0.8, "retreat_cut_source": "option"}, False),
        ("", {"retreat_cut": 0.8, "retreat_cut_source": "manifest"}, True),
        (None, {"retreat_cut": 0.8, "retreat_cut_source": "manifest"}, True),
        ("", {"retreat_cut": 0.5, "retreat_cut_source": "manifest"}, False),
        ("", {"retreat_cut": 0.5, "retreat_cut_source": "option"}, False),
        ("", {"retreat_cut": 0.0, "retreat_cut_source": "manifest"}, False),
        ("", {"retreat_cut": True, "retreat_cut_source": "manifest"}, False),
        ("", {"retreat_cut": 0.0, "retreat_cut_source": "off"}, False),
    ],
)
def test_the_cut_in_force_follows_from_the_option_and_the_manifest(bundle, asked, played, passes):
    errors = errors_of(game(asked=asked, **played), bundle)
    assert bool(errors) is not passes
    if errors:
        assert "retreat cut" in errors[0]


def test_a_retreat_turned_off_leaves_no_trace():
    lines = [
        events.make("start", -1, TEAM, options={"general_retreat": "off"}),
        events.make("general_models", -1, TEAM, retreat_cut=0.0, retreat_cut_source="off"),
    ]
    assert errors_of(lines) == []
    assert "rated for a retreat that is off" in errors_of([*lines, rated(900, 20.0, 0.9)])[0]


@pytest.mark.parametrize(
    ("totals", "problem"),
    [
        ({"rated": 4}, "3 rated units logged, the library counted 4"),
        ({"started": 3}, "3 units sent back, 2 were at or above the cut"),
        ({"cut": 0.8}, "ended with the cut 0.8, began with 0.5"),
        ({"rated": None}, "the totals are None rated"),
        ({"started": True}, "True sent back"),
        ({"started": -1}, "3 rated and -1 sent back"),
    ],
)
def test_totals_that_do_not_fit_the_rated_units_fail(totals, problem):
    assert problem in errors_of(changed(game(), "general_retreats", **totals))[0]


def test_more_units_sent_back_than_rated_fail_without_logged_inputs_too():
    lines = [line for line in game(log_inputs=False) if line.kind != "general_retreat_inputs"]
    assert errors_of(changed(lines, "general_retreats", started=3)) == []
    (error,) = errors_of(changed(lines, "general_retreats", started=4))
    assert "3 rated and 4 sent back" in error


@pytest.mark.parametrize("logs", [None, 1, "on"])
def test_a_general_that_does_not_say_whether_it_logs_inputs_fails(logs):
    assert f"log_inputs is {logs!r}" in errors_of(game(log_inputs=logs))[0]


def test_a_row_written_twice_does_not_stand_in_for_a_missing_one():
    lines = game()
    twice = [replace(line, moment=900) if line.moment == 960 else line for line in lines[2:5]]
    (error,) = errors_of([*lines[:2], *twice, lines[5]])
    assert "a unit was rated twice at one frame" in error


def test_a_retreat_without_its_totals_fails():
    lines = [line for line in game() if line.kind != "general_retreats"]
    assert "0 general_retreats records, not one" in errors_of(lines)[0]


def test_a_game_without_logged_inputs_is_checked_on_its_cut_and_totals():
    lines = [line for line in game(log_inputs=False) if line.kind != "general_retreat_inputs"]
    assert errors_of(lines) == []


def test_a_general_from_before_the_learned_retreat_has_no_report(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    models = events.make("general_models", -1, TEAM)
    options = {"army_control": "general"}
    for lines in ([models], [events.make("start", -1, TEAM, options=options), models]):
        assert retreat.compare_game({TEAM: lines}) == {}
        assert retreat.compare_game({TEAM: lines}, tmp_path) == {}


def test_a_team_without_a_general_has_no_report(bundle):
    start = events.make("start", -1, TEAM, options={"general_retreat": "learned"})
    assert retreat.compare_game({TEAM: [start]}, bundle) == {}


@pytest.mark.parametrize("evidence", ["the option", "the folder", "the rated units"])
def test_a_general_whose_cut_is_missing_fails(bundle, evidence):
    models = events.make("general_models", -1, TEAM, log_inputs=True)
    match evidence:
        case "the option":
            start = events.make("start", -1, TEAM, options={"general_retreat": "learned"})
            errors = errors_of([start, models])
        case "the folder":
            errors = errors_of([models], bundle)
        case "the rated units":
            errors = errors_of([models, *game()[2:]])
    assert "retreat cut None from None" in errors[0]


def test_rated_units_without_the_generals_record_fail():
    lines = [line for line in game() if line.kind != "general_models"]
    assert "0 general_models records, not one" in errors_of(lines)[0]


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"trees": "{}"}, "not the ones its manifest names"),
        ({"cut": 0}, "gives the cut 0"),
        ({"cut": None}, "gives the cut None"),
        ({"inputs": ["health"]}, "read other inputs"),
    ],
)
def test_a_folder_whose_retreat_the_library_would_refuse_fails(tmp_path, changes, problem):
    folder = write_bundle(tmp_path / "army_general", **changes)
    assert problem in errors_of(game(), folder)[0]


def test_trees_that_lead_back_to_themselves_do_not_hang_the_check(tmp_path):
    tree = TREES["trees"][0] | {"left": [0, -1, -1]}
    content = json.dumps(TREES | {"trees": [tree]})
    folder = write_bundle(tmp_path / "army_general", content=content)
    assert "tree 0: node 0 leads to the nodes 0 and 2" in errors_of(game(), folder)[0]


@pytest.mark.parametrize("manifest", ["", "[]", "{}", '{"retreat": 1}', '{"retreat": {}}'])
def test_a_folder_with_a_damaged_manifest_fails(tmp_path, manifest):
    (tmp_path / "manifest.json").write_text(manifest)
    assert "the general's folder cannot be used" in errors_of(game(), tmp_path)[0]


@pytest.mark.parametrize("junk", [None, True, "x", -1, 10**400, math.nan, [1], {"a": 1}])
@pytest.mark.parametrize("kind", ["general_models", "general_retreats", "general_retreat_inputs"])
def test_a_damaged_record_never_stops_the_check(bundle, kind, junk):
    for name in events.KINDS[kind]:
        errors_of(changed(game(), kind, **{name: junk}), bundle)


def worker_bundle(folder):
    from reason8.army.retreat_trees import WORKER_MODELS, WORKERS_FORMAT

    def write(name, data):
        content = json.dumps(data).encode()
        (folder / name).write_bytes(content)
        return {"file": name, "sha256": hashlib.sha256(content).hexdigest()}

    cuts = {"commander": 0.9, "ground": 0.4}
    settings = {"format": WORKERS_FORMAT, "models": WORKER_MODELS, "cuts": cuts}
    worker = {"metal": 50, "range": 0, "health": 100, "speed": 50}
    units = {role: worker | {"role": role} for role in cuts}
    classes = {
        "commander": worker | {"class": "commander"},
        "ground": worker | {"class": "builder"},
    }
    models = {
        "commander": TREES | {"name": "commander"},
        "builders": TREES | {"name": "builders", "base_margin": -2 * MARGIN},
    }
    entry = {
        "inputs": list(INPUTS),
        "cut": 0.8,
        "workers": settings,
        "units": write("units.json", {"units": {}, "workers": units}),
        "trees": write("trees.json", TREES | {"workers": models}),
    }
    write("manifest.json", {"retreat": entry, "unit_classes": write("classes.json", classes)})
    return retreat.load_folder(folder)


def shadow(folder, **played):
    lines = game(manifest_sha256=folder.manifest_sha256, **played)
    lines.append(
        events.make("worker_retreat_mode", 0, TEAM, mode="shadow", cuts=folder.worker_cuts)
    )
    for role, index, moment, risk in [("commander", 7, 45, 0.9), ("ground", 8, 60, 0.1)]:
        key = dict(moment=moment, unit=index, role=role, life=10)
        values = [20, None, *([1.0] * 17), index]
        lines.append(events.make("worker_retreat_inputs", moment + 1, TEAM, **key, inputs=values))
        lines.append(
            events.make(
                "worker_retreat_score",
                moment + 1,
                TEAM,
                **key,
                risk=risk,
                cut=folder.worker_cuts[role],
                would_retreat=role == "commander",
            )
        )
    return [*lines, events.make("worker_retreat_totals", 9010, TEAM, rated=2)]


def test_workers_use_their_own_models_and_leave_army_counts_alone(tmp_path):
    folder = worker_bundle(tmp_path)
    assert not folder.problem
    lines = shadow(folder)
    report = retreat.compare_game({TEAM: lines}, tmp_path)[TEAM]
    assert not report["problems"]
    assert report["rated"] == report["evaluated"] == 3
    for role in ("commander", "ground"):
        assert report["workers"][role]["evaluated"] == 1
        assert report["workers"][role]["worst_risk"] < 1e-6
    flipped = changed(lines, "worker_retreat_score", risk=0.89999, would_retreat=False)
    assert "cut disagreement" in errors_of(flipped, tmp_path)[0]
    assert "worker_retreat_mode" in errors_of(game(), tmp_path)[0]


@pytest.mark.parametrize(
    ("kind", "fields"),
    [
        ("general_models", {"manifest_sha256": "wrong"}),
        ("start", {"options": {"general_retreat_cut": "0.5", "log_inputs": "off"}}),
        ("worker_retreat_mode", {"mode": "unknown"}),
        ("worker_retreat_mode", {"cuts": {"ground": 0.5}}),
        ("worker_retreat_inputs", {"life": True}),
        ("worker_retreat_inputs", {"inputs": [1.0] * 20}),
        ("worker_retreat_score", {"life": 11}),
        ("worker_retreat_score", {"role": "ground"}),
        ("worker_retreat_score", {"risk": True}),
        ("worker_retreat_score", {"would_retreat": 1}),
        ("worker_retreat_score", {"moment": 44}),
        ("worker_retreat_totals", {"rated": True}),
    ],
)
def test_bad_worker_records_fail_the_check(tmp_path, kind, fields):
    lines = shadow(worker_bundle(tmp_path))
    assert errors_of(changed(lines, kind, **fields), tmp_path)


def test_live_worker_retreat_needs_a_warning_before_dispatch_and_release_before_work(tmp_path):
    lines = shadow(worker_bundle(tmp_path))
    live = changed(lines, "worker_retreat_mode", mode="live")

    def stage(name, frame):
        return events.make(
            "worker_retreat", frame, TEAM, unit=7, role="commander", life=10, stage=name
        )

    moves = [stage("trigger", 46), stage("sent", 53), stage("clear", 91), stage("work", 115)]
    report = retreat.compare_game({TEAM: live + moves}, tmp_path)[TEAM]
    assert not report["problems"]
    assert report["worker_retreat_mode"] == "live"
    assert report["worker_retreat"] == {"trigger": 1, "sent": 1, "clear": 1, "work": 1}
    assert errors_of(lines + moves, tmp_path)
    assert errors_of(live + moves[1:], tmp_path)
    assert errors_of(live + [stage("trigger", 61)], tmp_path)
    assert errors_of(live + moves[:2] + moves[3:], tmp_path)
    assert errors_of(live + moves + [moves[-1]], tmp_path)


def test_live_worker_orders_do_not_depend_on_input_logging(tmp_path):
    lines = shadow(worker_bundle(tmp_path), log_inputs=False)
    live = changed(lines, "worker_retreat_mode", mode="live")
    quiet = [
        line
        for line in live
        if line.kind
        not in ("worker_retreat_inputs", "worker_retreat_score", "general_retreat_inputs")
    ]
    assert not errors_of(quiet, tmp_path)
    assert errors_of(live, tmp_path)
    assert errors_of(quiet + [events.make("notice", 0, TEAM, code="no_model")], tmp_path)


@pytest.mark.parametrize("outcome", ["lost", "unreachable"])
def test_a_new_retreat_cancels_the_previous_return_to_work(tmp_path, outcome):
    lines = shadow(worker_bundle(tmp_path), log_inputs=False)
    quiet = [
        line
        for line in changed(lines, "worker_retreat_mode", mode="live")
        if line.kind
        not in ("worker_retreat_inputs", "worker_retreat_score", "general_retreat_inputs")
    ]
    stages = ["trigger", "sent", "clear", "trigger", outcome, "work"]
    moves = [
        events.make("worker_retreat", frame, TEAM, unit=7, role="commander", life=10, stage=name)
        for frame, name in enumerate(stages, start=46)
    ]
    assert not errors_of(quiet + moves[:-1], tmp_path)
    assert "unexpected worker retreat stage 'work'" in errors_of(quiet + moves, tmp_path)[0]
