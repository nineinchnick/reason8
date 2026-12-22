from dataclasses import replace

import numpy as np
import pytest
import torch

from reason8.army.officer import CELL, FEATURES, Officer, Timing, losses
from reason8.army.officer_direction import measure, opportunities, summarize
from reason8.army.officer_samples import pack
from reason8.army.officer_train import compare_goals, gate


@pytest.fixture
def rows():
    values = {
        name: np.zeros(6, dtype=np.float32)
        for name in (
            "dx dz loss speed range order_x order_z queue_age fx fz friendly hostile reach "
            "sight_age radar_age rx rz power connected ground route commander factory "
            "extractor_damage nx nz next_hp"
        ).split()
    }
    values.update(
        frame=[30, 30, 60, 60, 90, 90],
        task=[2, 2, 2, 2, 3, 3],
        issued=[1, 1, 1, 1, 61, 61],
        gesture=[np.nan, np.nan, 3, 3, 4, 4],
        x=[100, 200] * 3,
        z=[50, 150] * 3,
        health_pct=[100, 50] * 3,
        gx=[1210.25] * 4 + [3095.5] * 2,
        gz=[120] * 6,
        command=[None, None, "MOVE", "MOVE", "FIGHT", "FIGHT"],
        selected=[False, False, True, True, False, True],
        shift=[None, None, True, True, False, False],
        tx=[np.nan, np.nan, 1100, 1300, np.nan, 30],
        tz=[np.nan, np.nan, 50, 150, np.nan, 60],
        death=[False] * 6,
        available=[True] * 6,
    )
    return {key: np.asarray(value) for key, value in values.items()}


def test_formation_reconstructs_both_player_points_and_members(rows):
    replay = pack(rows, training=True)
    state, target = next(replay.batches("cpu"))
    assert state.units.shape == (6, len(FEATURES))
    assert state.precise[:, 0].tolist() == [True, True, False]
    assert target.timing.tolist() == [Timing.KEEP, Timing.RESUME, Timing.STEP]
    assert target.selected.tolist() == rows["selected"].tolist()
    assert target.shift.tolist() == [False, True, False]
    points = (state.center[state.group] + target.point[state.group] + target.correction) * CELL
    torch.testing.assert_close(points[2:4], torch.tensor([[1100.0, 50.0], [1300.0, 150.0]]))
    assert torch.isnan(points[4]).all()
    last, _ = list(replay.batches("cpu", decisions=2))[-1]
    assert last.group.tolist() == [0, 0]


def test_hidden_point_cannot_change_predictions(rows):
    state, _ = next(pack(rows).batches("cpu"))
    assert not state.precise.any()
    model = Officer()
    shifted = replace(state, goal=state.goal + 0.01)
    torch.testing.assert_close(model(state).offset, model(shifted).offset, rtol=0, atol=0)
    precise = replace(state, precise=torch.ones_like(state.precise))
    assert not torch.equal(model(precise).offset, model(replace(precise, goal=shifted.goal)).offset)
    assert precise.goal[0, 0] * CELL == 1210.25


def test_future_changes_never_enter_inputs_or_make_death_a_hold(rows):
    before = pack(rows)
    rows["death"][0] = True
    rows["nx"][:] = 3000
    rows["next_hp"][:] = 2
    rows["tx"][2] = 700
    rows["shift"][2] = False
    after = pack(rows)
    for name, value in before.inputs.items():
        np.testing.assert_array_equal(value, after.inputs[name])
    assert before.labels["timing"][0] == Timing.KEEP
    assert after.labels["timing"][0] == -1
    assert after.labels["death"][0] == 1


def test_no_gesture_has_no_gesture_gradients(rows):
    state, target = next(pack(rows).batches("cpu", decisions=1))
    model = Officer()
    pred = model(state)
    parts = losses(pred, state, target)
    for name in ("command", "selection", "point", "formation", "shift"):
        assert parts[name].item() == 0
    sum(parts.values()).backward()
    assert model.gesture.weight.grad.count_nonzero() == 0
    assert model.timing.weight.grad.count_nonzero() > 0


def test_missing_drag_masks_only_the_unobserved_point(rows):
    rows["tx"][5] = np.nan
    rows["tz"][5] = np.nan
    state, target = list(pack(rows).batches("cpu", decisions=1))[-1]
    model = Officer()
    parts = losses(model(state), state, target)
    assert parts["point"].item() == parts["formation"].item() == 0
    assert parts["command"].item() > 0 and parts["shift"].item() > 0
    sum(parts.values()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_progress_is_scored_against_original_area(rows, monkeypatch):
    state, target = next(pack(rows).batches("cpu"))
    pred = Officer()(state)
    perfect = replace(pred, offset=target.point, correction=target.correction)
    monkeypatch.setattr(
        torch, "randperm", lambda n, device: torch.arange(n - 1, -1, -1, device=device)
    )

    draws = []

    def displaced(shuffled, *, draw, movement_only):
        assert movement_only
        if shuffled is state:
            draws.append(draw)
            return perfect
        torch.testing.assert_close(draw, draws[0])
        assert shuffled.units is state.units
        torch.testing.assert_close(shuffled.goal, state.goal.flip(0))
        return replace(perfect, offset=perfect.offset + 10)

    score = compare_goals(displaced, state, target)
    assert score["observed"] == 3 and score["true_error"] == 0
    assert gate({"a": score}, {"a"})
    assert not gate({"a": score}, {"a", "b"})
    assert not gate({"a": score, "b": dict(score, shuffled_error=0)}, {"a", "b"})


def test_timing_separates_redirection_from_handoff(rows):
    rows["tx"][2:4] = [800, 900]
    rows["command"][4:] = "STOP"
    rows["tx"][4:] = np.nan
    rows["tz"][4:] = np.nan
    assert pack(rows).labels["timing"].tolist() == [Timing.KEEP, Timing.REDIRECT, Timing.YIELD]


def test_selection_loss_ignores_a_stale_recipient(rows):
    rows["available"][4] = False
    state, target = next(pack(rows).batches("cpu"))
    pred = Officer()(state)
    pred.selection.retain_grad()
    losses(pred, state, target)["selection"].backward()
    assert pred.selection.grad[4] == 0
    assert pred.selection.grad[5] != 0


def test_unknown_governor_delay_is_distinct_from_immediate_dispatch(rows):
    rows["governor_delay_frames"] = np.array([np.nan, 0, 15, 0, 0, 0])
    units = pack(rows).inputs["units"]
    np.testing.assert_array_equal(units[:3, FEATURES.index("delay_known")], [0, 1, 1])
    np.testing.assert_array_equal(units[:3, FEATURES.index("governor_delay")], [0, 0, 0.5])


def test_timing_selects_the_whole_gesture_without_changing_forecasts(rows):
    state, target = next(pack(rows).batches("cpu"))
    model = Officer()
    with torch.no_grad():
        model.timing.weight.zero_()
        model.timing.bias.zero_()
    step = model(state, timing=torch.full_like(target.timing, Timing.STEP))
    resume = model(state, draw=torch.full_like(target.timing, 0.7, dtype=torch.float))
    assert torch.all(step.chosen == Timing.STEP)
    assert torch.all(resume.chosen == Timing.RESUME)
    for name in ("command", "shift", "selection", "offset", "correction"):
        assert not torch.equal(getattr(step, name), getattr(resume, name))
    for name in ("timing", "movement", "damage", "death"):
        torch.testing.assert_close(getattr(step, name), getattr(resume, name))
    with pytest.raises(ValueError, match="observed timing"):
        model(state, timing=target.timing, draw=resume.chosen)


def test_screen_has_one_opportunity_per_assignment_and_second():
    frame = np.array([30, 30, 30, 30, 60, 60, 60])
    task = np.array([1, 1, 2, 2, 1, 1, 1])
    timing = np.array(
        [Timing.RESUME, Timing.YIELD, Timing.STEP, Timing.STEP, -1, Timing.KEEP, Timing.REDIRECT]
    )
    np.testing.assert_array_equal(opportunities(frame, task, timing), [1, 2, 6])


def test_direction_scores_sampled_recipients_independently_of_replay_timing(rows):
    rows["loss"][1::2] = 10
    rows["dx"][:] = 1
    state, target = next(pack(rows).batches("cpu"))
    model = Officer()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        # The first and last draws select STEP and RESUME respectively.
        model.gesture.bias.reshape(5, 9)[Timing.STEP, 5] = -1
        model.gesture.bias.reshape(5, 9)[Timing.RESUME, 5] = 1
        model.member[-1].bias[:15].reshape(5, 3)[:, 0] = 1
    metrics = dict(measure(model, state, target, torch.tensor([0.3, float("nan"), 0.7])))
    step = summarize(metrics["sampled_step_fire"])
    assert step["count"] == 1
    assert step["away"] == step["reverse"] == 1
    assert summarize(metrics["sampled_resume_fire"])["away"] == 0
    assert summarize(metrics["human_step_fire"])["count"] == 1
    assert summarize(metrics["same_recipients_fire"])["away"] == 1
    assert summarize(metrics["human_step_fire"][:0]) == {"count": 0}
