from dataclasses import replace

import pytest
import torch

from reason8.army import general
from tools.raid_general.choices import (
    Assignment,
    Objective,
    Opportunity,
    RaidGeneral,
    Result,
    outcome,
)
from tools.raid_general.comparison import Review, compare, score
from tools.raid_general.observations import Observation


def opportunity(*, current=None, other_jobs=()):
    grid = torch.zeros(len(general.CHANNELS), general.SIDE, general.SIDE)
    grid[general.CHANNELS.index("on_map"), :6, :8] = 1
    units = {
        "15@1": dict(
            x=1220, z=100, metal=21, health=90, end_x=900, end_z=5100, command=10, depth=2
        ),
        "16@9": dict(
            x=101, z=410, metal=100, health=100, end_x=None, end_z=None, command=None, depth=0
        ),
    }
    units["15@1"]["class"] = "scout"
    units["16@9"]["class"] = "raider"
    view = Observation(grid=grid, units=units, columns=8, rows=6, flips=3)
    return Opportunity(view=view, current=current, other_jobs=frozenset(other_jobs))


RAID = Assignment(objective=Objective.RAID, area=(7010, 4900), members=frozenset({"15@1"}))


def test_scoring_separates_no_scout_from_missed_raid():
    idle = opportunity()
    empty = replace(idle, view=replace(idle.view, units={}))
    scores = score(
        [
            Review(state=idle, answer=RAID, ending=None),
            Review(state=empty, answer=None, ending=None),
        ],
        [None, None],
    )
    assert scores["no_ready_scout"] == scores["decisions"] == scores["missed_launches"] == 1
    assert scores["correct"] == 0


def test_reinforcing_takes_a_unit_from_another_job_then_redirect_keeps_the_group():
    state = opportunity(current=RAID, other_jobs=["16@9"])
    reinforced = replace(RAID, members=frozenset(state.view.units))
    defence = replace(reinforced, objective=Objective.INTERCEPT)
    assert state.change(reinforced) == "reinforce"
    assert opportunity(current=reinforced).change(defence) == "redirect"
    scores = score([Review(state=state, answer=RAID, ending=None)], [reinforced])
    assert scores["diverted_units"] == scores["wrong_roster"] == 1
    assert scores["wrong_area"] == scores["wrong_objective"] == 0


def test_no_future_reinforcements_or_reused_ids():
    with pytest.raises(ValueError, match="Unavailable members"):
        opportunity(current=replace(RAID, members=frozenset(["15@2"])))
    with pytest.raises(ValueError, match="two assignments"):
        opportunity(current=RAID, other_jobs=RAID.members)


def test_outcome_stops_at_first_evidence_and_counts_each_member_once():
    half = [{"joined": ["a", "b", "a"]}, {"destroyed": ["b"]}]
    assert outcome(half) == Result(None, False)
    assert outcome([*half, {"completed": True}, {"destroyed": ["a"]}]) == Result("succeeded", False)
    assert outcome([*half, {"changed_objective": True}]) == Result("aborted", False)
    losses = [*half, {"joined": ["c"]}, {"destroyed": ["c"]}]
    assert outcome(losses) == Result(None, True)
    assert outcome([*losses, {"uncompensated_loss": True}]) == Result("failed", True)
    assert outcome([*half, {"destroyed": ["a"], "completed": True}]) == Result("succeeded", True)
    assert outcome([*half, {"completed": True, "changed_objective": True}]) == Result(None, False)
    with pytest.raises(ValueError, match="Loss before joining"):
        outcome([{"destroyed": ["a"]}])


def test_area_and_roster_are_legal_after_mirroring():
    state = opportunity()
    model = RaidGeneral()
    with torch.no_grad():
        model.choice.weight.zero_()
        model.choice.bias.zero_()
        model.choice.bias[2] = 1
        model.area.weight.zero_()
        model.member[-1].weight.zero_()
        model.member[-1].bias.fill_(-1)
        assignment, _ = model(state)
    assert assignment.area == (7680, 5632)
    assert state.view.cell(*assignment.area) == 0
    assert assignment.members == {"15@1"}
    assert assignment.objective == Objective.RAID


def test_full_answer_trains_each_choice_without_ordering_other_units():
    state = opportunity()
    model = RaidGeneral()
    _, loss = model(state, answer=RAID, supervised=True)
    loss.backward()
    for part in (model.choice, model.area, model.member[-1]):
        assert torch.isfinite(part.bias.grad).all()
        assert part.weight.grad.abs().sum() > 0
    assert state.class_placement(RAID) == {"16@9"}
    assert opportunity(current=RAID).class_placement(None) == {"15@1", "16@9"}


def test_cannot_compare_against_the_training_replay():
    with pytest.raises(ValueError, match="share a replay"):
        compare([{"match": 3}], [{"match": 3}], epochs=1, seed=1)


def test_missing_scout_cannot_turn_into_a_negative_training_example():
    state = opportunity()
    state = replace(state, view=replace(state.view, units={"16@9": state.view.units["16@9"]}))
    assert RaidGeneral()(state, answer=None, supervised=True) == (None, None)


def test_no_orders_to_other_jobs_after_release():
    state = opportunity(current=RAID, other_jobs={"16@9"})
    assert state.class_placement(None) == {"15@1"}
    assert state.class_placement(RAID) == set()


def test_no_changes_baseline_and_learned_decisions_share_the_same_examples(monkeypatch):
    from tools.raid_general import comparison

    def examples(split, rows):
        yield Review(state=opportunity(), answer=RAID, ending="failed")
        yield Review(state=opportunity(), answer=None, ending=None)
        yield Review(state=opportunity(current=RAID), answer=None, ending="succeeded")

    monkeypatch.setattr(comparison, "reviews", examples)
    result = compare([{"match": 1}], [{"match": 2}], epochs=1, seed=1)
    assert result["general"]["decisions"] == result["keep"]["decisions"] == 3
    assert result["keep"]["missed_launches"] == 1
    assert result["keep"]["correct"] == 1
    assert result["keep"]["release_as_continue"] == 1
    assert result["general"]["ending_failed"] == 1
    assert result["general"]["ending_succeeded"] == 1


def test_aircraft_remain_under_class_placement():
    state = opportunity()
    state.view.units["16@9"]["class"] = "fighter"
    with pytest.raises(ValueError, match="ground"):
        state.check(replace(RAID, members=frozenset(state.view.units)))
    assert state.class_placement(RAID) == {"16@9"}


def test_review_does_not_count_each_waypoint_as_an_ending(monkeypatch):
    from tools.raid_general import comparison

    assignment = dict(objective="destroy eco", area=[7010, 4900], members=["15@1"])
    first = dict(match=3, team=0, frame=50, current=None, answer=assignment, other_jobs=[])
    second = dict(
        first,
        frame=60,
        current=assignment,
        answer=None,
        events=[{"joined": ["15@1"]}, {"destroyed": ["15@1"], "completed": True}],
    )

    def observations(split, rows):
        for row in rows:
            yield (3, 0, row["frame"]), opportunity().view

    monkeypatch.setattr(comparison, "observations", observations)
    reviews = list(comparison.reviews("validation", [first, second]))
    counts = score(reviews, [RAID, None])
    assert counts["ending_succeeded"] == counts["majority_lost"] == 1
    assert "ending_unscored" not in counts
    assert counts["correct"] == 2


def test_reinforcements_can_finish_a_raid_after_most_original_scouts_die():
    assert outcome(
        [
            {"joined": ["a", "b", "c"]},
            {"destroyed": ["a", "b"]},
            {"joined": ["d"]},
            {"completed": True},
        ]
    ) == Result("succeeded", True)


def test_same_cell_means_keep_for_both_training_and_scoring():
    state = opportunity(current=RAID)
    nearby = replace(RAID, area=(7011, 4900))
    model = RaidGeneral()
    assert state.change(replace(RAID, area=(200, 100))) == "redirect"
    assert score([Review(state=state, answer=nearby, ending=None)], [RAID])["correct"] == 1
    torch.testing.assert_close(
        model(state, answer=nearby, supervised=True)[1],
        model(state, answer=RAID, supervised=True)[1],
    )


def test_out_of_scope_launch_cannot_count_as_unavailable():
    state = opportunity()
    state = replace(state, view=replace(state.view, units={"16@9": state.view.units["16@9"]}))
    with pytest.raises(ValueError, match="without a ready scout"):
        Review(state=state, answer=replace(RAID, members=frozenset({"16@9"})), ending=None)


def test_later_health_sample_cannot_add_an_earlier_damage_alert():
    import duckdb

    from tools.raid_general.observations import HERE

    with duckdb.connect() as db:
        db.execute("""create table hurt as
            from (values (1,9,'hit',10,20),(1,11,'lost',20,30)) h(team,frame,how,x,z);
            create table threats as
            from (values (1,8,'sighted',0,1,50)) t(team,frame,kind,x,z,enemy_metal)""")
        db.execute((HERE / "evidence.sql").read_text())
        previous = db.sql("from threats order by frame").fetchall()
        assert [r[1] for r in previous] == [8, 9, 11]
        db.execute("""insert into hurt values (1,10,'damaged',1700,30);
            insert into threats values (1,10,'front',1700,30,0)""")
        db.execute((HERE / "evidence.sql").read_text())
        assert db.sql("from threats order by frame").fetchall() == previous
        assert db.sql("select frame from hurt order by frame").fetchall() == [(9,), (11,)]
