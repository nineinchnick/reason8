"""The general's forward tilt and its scale."""

import pytest
import torch

from reason8.army import general_tilt


def _moments():
    front = torch.tensor([[0.0, 0.5, 0.9, 0.0], [0.0, 0.3, 0.7, 1.0]])
    log_shares = torch.log(torch.tensor([[0.7, 0.25, 0.05, 0.0], [0.6, 0.3, 0.05, 0.05]]))
    return log_shares, front


def test_tilt_moves_shares_forward_and_keeps_cells_off_the_map_empty():
    log_shares, front = _moments()

    shares = general_tilt.tilted(log_shares, front, 2.0).exp()

    assert shares.sum(1).tolist() == pytest.approx([1.0, 1.0])
    assert shares[0, 3].item() == 0
    assert torch.allclose(general_tilt.tilted(log_shares, front, 0.0).exp(), log_shares.exp())
    before = general_tilt.enemy_half_share(log_shares, front, 0.0)
    assert before.tolist() == pytest.approx([0.05, 0.10])
    assert (general_tilt.enemy_half_share(log_shares, front, 2.0) > before).all()


def test_calibrated_scale_gives_the_target_at_beta_two():
    log_shares, front = _moments()

    scale = general_tilt.calibrated_scale(log_shares, front, target=0.2)

    share = general_tilt.enemy_half_share(log_shares, front, 2 * scale).mean().item()
    assert share == pytest.approx(0.2, abs=1e-6)
    assert general_tilt.calibrated_scale(log_shares, front, target=0.05) == 0.0
