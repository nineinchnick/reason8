import json
from dataclasses import replace

import pytest
import torch

from reason8.analysis.unit_classes import DEFENCE, SCOUT
from reason8.army import general_data
from reason8.army.network import NEGATIVE
from reason8.context import army
from reason8.context.army_loader import CLASS_INDEX
from reason8.context.views_sql import temporary_database
from reason8.headless.tables import expand_queues
from tools.raid_execution import __main__ as experiment
from tools.raid_execution.data import (
    COMMANDS,
    HERE,
    Assignment,
    Contact,
    Example,
    Gesture,
    Scene,
    Unit,
    label,
)
from tools.raid_execution.model import Execution
from tools.raid_execution.score import Evaluation, count, report


@pytest.fixture
def scene():
    assignment = Assignment(
        match=1,
        team=2,
        frame=30,
        objective="scout and raid",
        known_frame=29,
        area=(510, 740),
        members=("4@1", "6@3"),
    )
    scout = Unit(
        key="4@1",
        role=CLASS_INDEX[SCOUT],
        point=(350.0, 390.0),
        health=0.9,
        queue=(("MOVE", (910.0, 700.0)), ("PATROL", (450.0, 380.0))),
    )
    tower = Contact(
        id=9,
        role=CLASS_INDEX[DEFENCE],
        point=(300.0, 400.0),
        sense="sight",
        age=0,
        reach=400.0,
        extractor=False,
    )
    return Scene(
        assignment=assignment,
        size=(1024, 1024),
        army=(
            scout,
            replace(scout, key="6@3", point=(430.0, 380.0), queue=()),
            replace(scout, key="8@27", queue=None),
        ),
        contacts=(
            replace(tower, id=7, sense="memory", age=15),
            tower,
            replace(tower, id=5, sense="radar", role=-1, reach=0.0),
        ),
    )


def packet(seq, targets, params, *, command="MOVE", shift=False):
    return dict(
        gesture_seq=seq,
        targets=targets,
        params=params,
        x=params[0] if len(params) == 3 or (len(params) == 6 and len(targets) == 1) else None,
        z=params[2] if len(params) >= 3 else None,
        command=command,
        shift=shift,
        inserted=False,
    )


def test_one_formation_then_a_shift_waypoint(scene):
    rows = [
        packet(1, [4], [300, 0, 490]),
        packet(1, [6], [480, 0, 500]),
        packet(2, [8], [0, 0, 0]),
        packet(3, [6], [100, 0, 600, 0, 0, 700], shift=True),
    ]
    assert label(scene, rows).gestures == (
        Gesture(command="MOVE", shift=False, destinations={4: (300, 490), 6: (480, 500)}),
        Gesture(command="MOVE", shift=True, destinations={6: (100, 600)}),
    )
    assert label(scene, [rows[2]]) == Example(scene, ())
    assert label(scene, [*rows, packet(4, [4, 8], [0, 0, 0])]).excluded == "mixed selection"
    assert label(scene, [packet(1, [4, 6], [1] * 6)]).excluded == "ambiguous destination"


def test_queue_survives_transfer_and_append_but_not_id_reuse():
    with temporary_database() as db:
        db.execute("""
            set variable last_frame=41;
            create table view_army as
            select frame, 4 as unit_id, 2 as team, 3 as class, 1 as x, 2 as z,
                   1 as health, if(frame<40,11,12) as unit_order
            from (values (25),(29),(40)) t(frame);
            create table units (unit_order int, unit_id int, team int, from_frame int,
                                until_frame int, finished_frame int);
            insert into units values (10,4,3,1,25,5),(11,4,2,25,35,5),(12,4,2,36,null,40);
            create table raw_queues as
            select 'game' as replay, 4 as unit_id, team, frame, change, 0 as dropped,
                   list_transform(points,lambda x: {command:10, params:[x,0,10]}) as orders
            from (values (3,20,'set',[100,200]),(2,26,'drop',[300]),
                         (2,30,'set',[400])) t(team,frame,change,points);
        """)
        queues = expand_queues(db.sql((HERE / "queues.sql").read_text()).pl())
        db.register("queues", queues.to_arrow())
        rows = db.sql((HERE / "inputs.sql").read_text()).fetchall()
        assert [(frame, key) for frame, key, *_ in rows] == [
            (26, "4@25"),
            (30, "4@25"),
            (41, "4@36"),
        ]
        assert [o["params"][0] for o in rows[0][-1]] == [100, 200]
        assert [o["params"][0] for o in rows[1][-1]] == [100, 200, 300]
        assert rows[2][-1] is None


def test_only_moving_units_lose_their_type_after_a_break_before_radar_contact():
    with temporary_database() as db:
        db.execute("""
            set variable radar_type = 0;
            create table moments as select 1 as match_id, 2 as team, 3 as ally_team, 40 as frame;
            create table view_remembered as
            select moments.*, unit_id, moves, 4 as type, 5 as class, 10 as age
            from moments cross join (values (6,true),(7,true),(8,false)) units(unit_id,moves);
            create table sight_lines as
            select match_id, ally_team, unit_id, 10 as from_frame, 20 as until_frame,
                   true as in_sight
            from view_remembered
            union all
            select match_id, ally_team, unit_id, if(unit_id=7,20,21), 30, false
            from view_remembered;
        """)
        db.execute(general_data.MASK_REMEMBERED.read_text())
        rows = db.sql("select unit_id, type, class from view_remembered order by unit_id")
        assert rows.fetchall() == [(6, 0, -1), (7, 4, 5), (8, 4, 5)]


def test_mismatched_unit_life_cannot_issue_orders(scene):
    for members in ((), ("4@0",), ("4@1", "4@1")):
        with pytest.raises(ValueError, match="ready owned lives"):
            replace(scene, assignment=replace(scene.assignment, members=members))


def test_assignment_only_changes_conditioned_scores_and_legal_recipients(scene):
    changed = replace(
        scene,
        assignment=replace(scene.assignment, area=(0, 0), members=("4@1", "8@27")),
    )
    for assigned in (False, True):
        model = Execution(assigned=assigned)
        original = model(scene, 2)
        later = model(changed, 2)
        assert original.units[0, 2] == later.units[0, 1] == NEGATIVE
        assert later.units[0, 2] > NEGATIVE
        if assigned:
            assert not torch.equal(original.mode, later.mode)
            continue
        torch.testing.assert_close(original.mode, later.mode)
        torch.testing.assert_close(original.units[:, 0], later.units[:, 0])
        torch.testing.assert_close(original.anchors, later.anchors)


def test_unknown_area_is_distinct_from_a_reviewed_map_corner(scene):
    unknown = replace(scene, assignment=replace(scene.assignment, area=None))
    corner = replace(scene, assignment=replace(scene.assignment, area=(0, 0)))
    for assigned in (False, True):
        model = Execution(assigned=assigned)
        before = model(unknown, 1)
        after = model(corner, 1)
        if assigned:
            assert not torch.equal(before.mode, after.mode)
        else:
            torch.testing.assert_close(before.mode, after.mode)


@pytest.mark.parametrize("command", ["ATTACK", "UNIT_SET_TARGET"])
def test_only_sight_permits_unit_targets(scene, command):
    model = Execution(assigned=True)
    for params in [[5], [7], [9, 0, 400], [9, 0, 400, 50]]:
        assert (
            label(scene, [packet(1, [4], params, command=command)]).excluded == "no visible target"
        )
    scores = model(scene, 2)
    assert (scores.targets[:, :, [0, 2]] == NEGATIVE).all()
    assert (scores.targets[:, :, 1] > NEGATIVE).all()
    for contacts in ((), (scene.contacts[0], scene.contacts[2])):
        hidden = replace(scene, contacts=contacts)
        assert model(hidden, 1).command[0, COMMANDS.index(command)] == NEGATIVE


def test_queue_order_matters(scene):
    model = Execution(assigned=True)
    scores = model(scene, 2)
    scout = scene.army[0]
    reversed_queue = replace(scout, queue=scout.queue[::-1])
    revised = replace(scene, army=(reversed_queue, *scene.army[1:]))
    assert not torch.equal(model(revised, 2).units, scores.units)


def test_scoring_penalizes_misses_extra_gestures_and_wrong_recipients(scene):
    expected = label(
        scene, [packet(1, [4, 6], [500, 0, 600]), packet(2, [4], [9], command="ATTACK", shift=True)]
    )
    wrong = Gesture(command="MOVE", shift=False, destinations={4: (564, 600), 8: (500, 600)})
    totals = count(expected, (wrong,))
    totals.update(count(Example(scene, ()), (wrong,)))
    scores = report(totals)
    assert scores["outsiders"] == 2
    assert scores["route_recall"] == 0.5
    assert scores["target_recall"] == scores["action_f1"] == scores["exposed_f1"] == 0
    assert scores["correct_queue"] == scores["kept"] == 0
    assert scores["unit_f1"] == pytest.approx(2 / 7)
    correct = report(count(expected, expected.gestures))
    assert correct["action_f1"] == correct["exposed_f1"] == correct["target_recall"] == 1
    assert correct["apm"] == correct["predicted_apm"] == 3600
    assert report(count(Example(scene, ()), ()))["route_recall"] is None


@torch.no_grad()
def test_always_wait_still_scores_steering_without_giving_away_the_orders(scene, monkeypatch):
    model = Execution(assigned=True)
    scores = model(scene, 3)
    scores.mode.copy_(torch.tensor([[0.9, 0.04, 0.06], [0.8, 0.1, 0.1], [0.8, 0.1, 0.1]]).log())
    scores.command[0, COMMANDS.index("ATTACK")] = 20
    scores.units[0, :2] = torch.tensor([-20, 20])
    monkeypatch.setattr(model, "forward", lambda scene, steps: scores)

    attack = packet(1, [6], [9], command="ATTACK", shift=True)
    move = packet(2, [4], [500, 0, 500])
    evaluation = Evaluation()
    for orders in ([], [attack, move], [move]):
        evaluation.add_frame(model, label(scene, orders))
    result = evaluation.report()
    assert result["predicted_actions"] == result["action_f1"] == 0
    assert result["timing"] == {
        "order_frames": 2,
        "wait_frames": 1,
        "misses": 2,
        "false_alarms": 0,
        "mean_act_on_order": pytest.approx(0.1),
        "mean_act_on_wait": pytest.approx(0.1),
    }
    steering = result["steering"]
    assert steering["frames"] == steering["predicted_actions"] == 2
    assert steering["actions"] == 3
    assert steering["target_recall"] == steering["correct_queue"] == 1
    assert steering["route_recall"] == 0
    assert steering["command_match_rate"] == steering["shift_match_rate"] == 1 / 3
    assert steering["unit_f1"] == steering["action_f1"] == 2 / 5
    assert "apm" not in steering


@torch.no_grad()
def test_timing_combines_shift_and_plain_orders_even_when_free_decoding_waits(scene, monkeypatch):
    model = Execution(assigned=True)
    scores = model(scene, 2)
    scores.mode.copy_(torch.tensor([[0.4, 0.3, 0.3], [0.8, 0.1, 0.1]]).log())
    monkeypatch.setattr(model, "forward", lambda scene, steps: scores)
    game = Evaluation()
    game.add_frame(model, Example(scene, ()))
    result = game.report()
    assert result["kept"] == result["timing"]["false_alarms"] == 1
    assert result["timing"]["mean_act_on_wait"] == pytest.approx(0.6)
    assert result["timing"]["mean_act_on_order"] is None
    assert result["steering"] is None
    game.add_frame(model, label(scene, [packet(1, [4], [500, 0, 500])]))
    assert game.report()["timing"]["misses"] == 0


def test_extractor_attacks_are_distinct_from_other_targets_and_runs_without_attacks(scene):
    tower = scene.contacts[1]
    extractor = replace(tower, id=12, extractor=True)
    visible = replace(scene, contacts=(tower, extractor))
    attack = packet(1, [4], [12], command="ATTACK")
    example = label(visible, [attack])
    assert report(count(example, example.gestures))["extractor_target_recall"] == 1
    other = label(visible, [packet(1, [4], [9], command="ATTACK")])
    assert report(count(example, other.gestures))["extractor_target_recall"] == 0
    assert report(count(other, other.gestures))["extractor_target_recall"] is None
    assert report(count(label(visible, []), ()))["extractor_target_recall"] is None


@pytest.mark.parametrize("shift", [False, True])
def test_priority_on_a_visible_extractor_keeps_the_route_and_requires_the_right_command(
    scene, shift
):
    extractor = replace(scene.contacts[1], id=12, extractor=True)
    visible = replace(scene, contacts=(*scene.contacts, extractor))
    focus = packet(1, [4], [12], command="UNIT_SET_TARGET", shift=shift)
    example = label(visible, [focus])
    assert example.gestures == (
        Gesture(command="UNIT_SET_TARGET", shift=shift, destinations={4: 12}),
    )
    correct = count(example, example.gestures)
    assert correct["priority"] == correct["correct_priority"] == 1
    assert correct["queue"] == correct["replace"] == correct["attacks"] == 0
    assert report(correct)["extractor_target_recall"] == 1
    attack = label(visible, [dict(focus, command="ATTACK")])
    for truth, guess in ((example, attack), (attack, example)):
        wrong = report(count(truth, guess.gestures))
        assert wrong["action_f1"] == wrong["target_recall"] == wrong["extractor_target_recall"] == 0


@pytest.mark.parametrize("known", [30, 31, -1, True, 29.5])
def test_evidence_must_precede_the_first_order_in_a_span(scene, known):
    row = dict(vars(scene.assignment), known_frame=known, through_frame=32)
    with pytest.raises(ValueError, match="before frame 30"):
        experiment.read_spans([json.dumps(row)], comparison=True)


def test_spans_only_expand_explicit_members_and_areas(scene):
    row = vars(scene.assignment)
    lines = [
        json.dumps(dict(row, through_frame=31, members=["4@1"], area=None)),
        json.dumps(dict(row, frame=32, through_frame=33)),
        json.dumps(dict(row, frame=35, members=["6@3"], area=None)),
    ]
    spans = experiment.read_spans(lines, comparison=False)
    frames = list(experiment.expand(spans[1]))
    assert [(a.frame, a.members, a.area) for a in frames] == [
        (30, ["4@1"], None),
        (31, ["4@1"], None),
        (32, ["4@1", "6@3"], [510, 740]),
        (33, ["4@1", "6@3"], [510, 740]),
        (35, ["6@3"], None),
    ]
    with pytest.raises(ValueError, match="including waits"):
        experiment.compare({1: [replace(a, area=(510, 740)) for a in frames]})


@pytest.mark.parametrize(("first", "last"), [(0, 1), (3, 2), (1, 1.5), (True, 2), (1, None)])
def test_invalid_spans_fail_before_expansion(scene, first, last):
    line = json.dumps(dict(vars(scene.assignment), frame=first, through_frame=last))
    with pytest.raises(ValueError, match="Invalid frame range"):
        experiment.read_spans([line], comparison=False)


def test_span_end_is_inclusive_and_budget_counts_all_games(scene):
    row = vars(scene.assignment)
    full = json.dumps(dict(row, frame=1, known_frame=0, through_frame=20_000))
    edge = json.dumps(dict(row, frame=20_000))
    with pytest.raises(ValueError, match="Overlapping"):
        experiment.read_spans([full, edge], comparison=False)
    other = json.dumps(dict(row, match=13))
    assert experiment.read_spans([full], comparison=True)
    with pytest.raises(ValueError, match="20,000 frame budget"):
        experiment.read_spans([full, other], comparison=True)


def test_comparison_requires_dense_reviewed_separate_games(scene):
    a = scene.assignment
    for unknown in (
        replace(a, known_frame=None),
        replace(a, objective=None),
        replace(a, objective="destroy eco"),
    ):
        with pytest.raises(ValueError, match="scout and raid"):
            experiment.compare({1: [unknown]})
    with pytest.raises(ValueError, match="including waits"):
        experiment.compare({1: [a, replace(a, frame=32)]})
    with pytest.raises(ValueError, match="separate"):
        experiment.compare({1: [a]})
    with pytest.raises(ValueError, match="two validation games"):
        experiment.compare({1: [a], 13: [replace(a, match=13)]})


def test_moves_alone_stop_comparison_before_reading_training_examples(monkeypatch, scene):
    def fixtures(group):
        assert group[0].match != 1
        if group[0].match == 13:
            return [label(scene, [packet(1, [4], [300, 0, 490])])]
        return [label(scene, [])]

    monkeypatch.setattr(experiment, "read_game", fixtures)
    groups = {m: [replace(scene.assignment, match=m)] for m in (1, 13, 16)}
    with pytest.raises(ValueError, match="direct attacks, queued waypoints, orders in a majority"):
        experiment.compare(groups)


def test_paired_fit_and_free_decode_on_invented_games(monkeypatch, scene):
    def fixtures(group):
        return [
            label(replace(scene, assignment=a), rows)
            for a, rows in zip(
                group,
                [
                    [
                        packet(1, [4], [0, 0, 1024], command="PATROL"),
                        packet(2, [6], [9], command="ATTACK", shift=True),
                        packet(3, [4], [9], command="UNIT_SET_TARGET"),
                    ],
                    [],
                    [],
                    [packet(1, [4], [300, 0, 490]), packet(1, [8], [500, 0, 490])],
                    [packet(1, [4], [300, 0, 490]), packet(1, [4], [500, 0, 490])],
                ],
                strict=True,
            )
        ]

    monkeypatch.setattr(experiment, "read_game", fixtures)
    lines = [
        json.dumps(dict(vars(scene.assignment), match=m, through_frame=34, area=None))
        for m in (1, 13, 16)
    ]
    groups = experiment.read_spans(lines, comparison=True)
    result = experiment.compare({m: list(experiment.expand(spans)) for m, spans in groups.items()})
    assert result["frames"] == {"train": 3, "validation": 6}
    assert result["excluded"]["validation: mixed selection"] == 2
    assert result["excluded"]["validation: repeated recipient"] == 2
    for model in ("without", "assigned"):
        assert sorted(result["games"][model]) == [13, 16]
        assert result["scores"][model]["outsiders"] == 0
        assert result["scores"][model]["timing"]["order_frames"] == 2
        assert result["scores"][model]["timing"]["wait_frames"] == 4
        assert result["games"][model][13]["steering"]["actions"] == 3
        assert result["scores"][model]["steering"]["actions"] == 6
        assert result["scores"][model]["actions"] == 6
        assert result["scores"][model]["priority"] == 2
        assert result["scores"][model]["frames_with_area"] == 0
        assert result["loss"][-1][model]["train"] < result["loss"][0][model]["train"]


def test_missing_evidence_and_off_mission_orders_block_a_pass(scene):
    rows = [packet(1, [4], [300, 0, 490]), packet(2, [4], [9], command="ATTACK", shift=True)]
    replay = label(scene, rows)
    good = report(count(replay, replay.gestures))
    bad = report(count(replay, ()))
    games = {"assigned": {1: good, 2: good}, "without": {1: bad, 2: bad}}
    assert experiment.passes(good, bad, games=games)
    assert not experiment.passes(good, good, games=games)
    assert not experiment.passes(dict(good, outsiders=1), bad, games=games)
    assert not experiment.passes(dict(good, exposed_actions=0), bad, games=games)
    assert not experiment.passes(dict(good, attacks=0), bad, games=games)
    games["assigned"][2] = bad
    assert not experiment.passes(good, bad, games=games)
    games["assigned"][3] = good
    games["without"][3] = bad
    assert experiment.passes(good, bad, games=games)


def test_wrong_shift_destination_blocks_gain_on_other_orders(scene):
    move = packet(1, [4], [300, 0, 490])
    shift = packet(2, [4], [400, 0, 550], shift=True)
    attack = packet(3, [4], [9], command="ATTACK")
    example = label(scene, [move, shift, attack])
    first, queued, target = example.gestures
    wrong = replace(queued, destinations={4: (900, 900)})
    assigned = report(count(example, (first, wrong, target)))
    baseline = report(count(example, (wrong, queued)))
    assert assigned["correct_queue"] == 0 and baseline["correct_queue"] == 1
    assert assigned["action_f1"] > baseline["action_f1"]
    games = {"assigned": {1: assigned, 2: assigned}, "without": {1: baseline, 2: baseline}}
    assert not experiment.passes(assigned, baseline, games=games)
    assert experiment.passes(dict(assigned, correct_queue=1), baseline, games=games)


@torch.no_grad()
@pytest.mark.parametrize("command", ["ATTACK", "UNIT_SET_TARGET"])
def test_decode_keeps_formation_queue_order_and_cannot_target_memory(scene, monkeypatch, command):
    model = Execution(assigned=True)
    scores = model(scene, 3)
    scores.mode.copy_(torch.tensor([[0, 20, 0], [0, 0, 20], [20, 0, 0]]))
    scores.command[0, COMMANDS.index("MOVE")] = 20
    scores.command[1, COMMANDS.index(command)] = 20
    scores.units[:, :2] = torch.tensor([[20, 20], [-20, 20], [0, 0]])
    monkeypatch.setattr(model, "forward", lambda scene, steps: scores)
    move, target = model.predict(scene)
    assert move.command == "MOVE" and not move.shift
    assert move.destinations.keys() == {4, 6}
    assert target == Gesture(command=command, shift=True, destinations={6: 9})

    scores.mode[0, 0] = 40
    assert model.predict(scene) == ()
    assert model.decode(scene, scores, order_due=True) == (move, target)


@torch.no_grad()
def test_verified_departures_with_saved_replays():
    if not (army.dataset_dir() / "games.parquet").exists():
        pytest.skip("Set REASON8_DATA_DIR to the reviewed games cache")
    rovers_and_blitzes = ("29206@1767", "31637@1544", "3490@2427", "6080@1993")
    rascals = ("21328@2844", "29148@3342", "7387@3088")
    assignments = [
        Assignment(
            match=9973535,
            team=2,
            frame=f,
            objective=None,
            area=None,
            members=rovers_and_blitzes if f < 3621 else ("3490@2427",),
        )
        for f in (3024, 3049, 3621)
    ]
    examples = experiment.read_game(assignments)
    examples += experiment.read_game(
        [
            Assignment(match=10272391, team=8, frame=f, objective=None, area=None, members=rascals)
            for f in (4054, 4055, 5435, 7328, 7347)
        ]
    )
    by_frame = {e.scene.assignment.frame: e for e in examples}
    assert any(
        c.id == 352 and c.sense == "memory" and c.extractor for c in by_frame[3024].scene.contacts
    )
    assert len(set(by_frame[3049].gestures[0].destinations.values())) == 4
    assert [g.shift for g in by_frame[3621].gestures] == [False, True]
    assert len(by_frame[4054].gestures[0].destinations) == 3
    assert not by_frame[4055].gestures
    attack = by_frame[5435]
    assert set(attack.gestures[0].destinations.values()) == {19966}
    assert count(attack, attack.gestures)["correct_extractor_targets"] == 3
    assert not any(c.id == 31661 for c in by_frame[7328].scene.contacts)
    assert any(c.id == 31661 and c.sense == "sight" for c in by_frame[7347].scene.contacts)
    for assigned in (False, True):
        model = Execution(assigned=assigned)
        for e in examples:
            assert not e.excluded
            assert all(u.queue is not None for u in e.scene.army if u.id in e.scene.members)
            assert all(g.destinations.keys() <= e.scene.members for g in model.predict(e.scene))


def test_saved_raid_keeps_the_radar_contact_without_its_old_type():
    if not (army.dataset_dir() / "games.parquet").exists():
        pytest.skip("Set REASON8_DATA_DIR to the reviewed games cache")
    assignment = Assignment(
        match=11109924,
        team=1,
        frame=5231,
        objective=None,
        area=None,
        members=("10684@2620",),
    )
    (example,) = experiment.read_game([assignment])
    contact = next(c for c in example.scene.contacts if c.id == 24745)
    assert (contact.sense, contact.age) == ("memory", 520)
    assert (contact.role, contact.reach, contact.extractor) == (-1, 0, False)


def test_saved_extractor_priority_preserves_all_six_move_queues():
    if not (army.dataset_dir() / "games.parquet").exists():
        pytest.skip("Set REASON8_DATA_DIR to the reviewed games cache")
    ticks = ("2028@3194", "22374@1723", "25944@3094", "30439@1798", "30576@1649", "4651@1552")
    before, after = experiment.read_game(
        [
            Assignment(match=11144110, team=14, frame=f, objective=None, area=None, members=ticks)
            for f in (3993, 3994)
        ]
    )
    assert count(before, before.gestures)["correct_extractor_targets"] == 6
    assert before.gestures == (
        Gesture(
            command="UNIT_SET_TARGET",
            shift=False,
            destinations=dict.fromkeys(before.scene.members, 25752),
        ),
    )
    queues = {u.id: u.queue for u in before.scene.army if u.key in ticks}
    assert all(queue[0][0] == "MOVE" for queue in queues.values())
    assert queues == {u.id: u.queue for u in after.scene.army if u.key in ticks}


def test_replay_selection_can_include_a_reinforcement_before_it_is_ready():
    if not (army.dataset_dir() / "games.parquet").exists():
        pytest.skip("Set REASON8_DATA_DIR to the reviewed games cache")
    first = Assignment(
        match=10334018,
        team=10,
        frame=3785,
        known_frame=3780,
        objective="scout and raid",
        area=(6930, 4980),
        members=("10103@2709", "24238@3327", "8029@2863"),
    )
    reinforced = replace(
        first, frame=3804, known_frame=3801, members=(*first.members, "14180@3583")
    )
    earlier, later = experiment.read_game([first, reinforced])
    assert earlier.excluded == "mixed selection"
    assert 14180 not in earlier.scene.members
    assert later.excluded is None
    assert set(later.gestures[0].destinations) == {8029, 10103, 14180, 24238}
    with pytest.raises(ValueError, match="ready owned lives"):
        replace(earlier.scene, assignment=replace(first, members=reinforced.members))
