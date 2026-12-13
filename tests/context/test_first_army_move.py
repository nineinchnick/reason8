"""The first-order forecast runs on own units with no human command history."""

import torch

from tools.first_army_move import design, distribution, elapsed_only, fit, outcomes, predict, scores
from tools.forecast_army_clock import ROSTER


def test_waits_until_first_move_and_players_who_never_start():
    first, exposed, started = outcomes(torch.tensor([[0, 1, 3, 2], [0, 0, 1, 0]]))
    assert first.int().tolist() == [[0, 0, 1, 0], [0, 0, 0, 0]]
    assert exposed.int().tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    assert started.int().tolist() == [[0, 0, 1, 1], [0, 0, 0, 0]]


def test_distribution_can_leave_probability_on_never_moving():
    rate = torch.tensor([[0.0, 0.5, 0.0, 0.25]])
    cumulative, mass = distribution(rate)
    assert cumulative.tolist() == [[0.0, 0.5, 0.5, 0.625]]
    assert mass.tolist() == [[0.0, 0.5, 0.0, 0.125]]


def test_elapsed_comparison_pauses_when_no_recipient_exists():
    labels = torch.tensor([[2, 0, 0], [0, 2, 0]])
    probabilities = elapsed_only(
        labels, torch.ones_like(labels, dtype=torch.bool), torch.tensor([[True, False, True]])
    )
    assert probabilities.tolist() == [[0.5, 0.0, 1.0]]


def test_training_ignores_later_moves_and_private_command_inputs():
    features = torch.zeros(2, 5, 19 + len(ROSTER))
    features[..., 0] = torch.arange(5) / 100.0
    features[:, 1:, -len(ROSTER) + 1] = 1.0
    values, available = design(features)
    assert available[0].tolist() == [False, True, True, True, True]
    labels = torch.tensor([[0, 0, 2, 0, 0], [0, 0, 0, 3, 0]])
    model = fit(values, labels, available)
    features[..., 1:19] = 10.0
    labels[:, -1] = 2
    new_values, _ = design(features)
    torch.testing.assert_close(values, new_values)
    torch.testing.assert_close(model, fit(new_values, labels, available))
    probability = predict(model, values, available)
    assert (probability[:, 0] == 0).all()


def test_no_moves_or_recipients_in_a_map_slice():
    labels = torch.zeros(1, 6000, dtype=torch.long)
    result = scores(torch.zeros_like(labels, dtype=torch.float64), labels, labels.bool())
    assert result["timeline_error"] == 0
    assert result["interval_loss"] is None
    assert result["within_10"] is None
